"""Grill s'mores assets as parametric MJCF: Grill Smart + Miras plate + two tent racks, bamboo
skewer, flat marshmallow, 55 x 45 cracker, chocolate, Zeus teppanyaki turner and its rimmed tray.

Pure Python + ElementTree (no MuJoCo). Every function takes the already-resolved parameter dict (values only; the
provenance of each value lives in ``configs/tasks/smores/scene.yaml``) and adds bodies through the
name-prefixing ``smores.roast_scene._Mjcf`` helper. Visual geoms follow the real shape (group 1, massless, non-colliding);
collision geoms are simple boxes/capsules/cylinders/convex prisms (group 0, invisible duplicates are not needed: the
collision geoms are coloured and visible too unless stated). An offline
export tool (not shipped) wrote each asset as a standalone ``model.xml`` from these same functions.

Frames: the Grill body is world-aligned with its origin at the base centre on the worktop. Skewer, marshmallow and
turner bodies have local +x = handle -> tip (blade front), +z up; in the scene they are yawed 90 deg (+x = world +Y).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from .roast_scene import _Mjcf, _numbers

CHROME = (0.78, 0.80, 0.82, 1)
HEAD = (0.86, 0.87, 0.88, 1)
DARK = (0.10, 0.10, 0.11, 1)
PLATE = (0.16, 0.16, 0.17, 1)
STEEL = (0.70, 0.72, 0.74, 1)
BAMBOO = (0.83, 0.70, 0.47, 1)
MARSH = (0.98, 0.965, 0.91, 1)
CRACKER = (0.69, 0.44, 0.20, 1)
CRACKER_DOT = (0.29, 0.14, 0.045, 1)
CHOC = (0.18, 0.065, 0.025, 1)
WOOD = (0.45, 0.25, 0.14, 1)
TRAY = (0.58, 0.60, 0.62, 1)
GLOW = (1.0, 0.42, 0.12, 1)
VIS = dict(contype="0", conaffinity="0", mass="0", group="1")


def _yaw(deg):
    h = math.radians(deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


def _rx(rad):
    return [math.cos(rad / 2), math.sin(rad / 2), 0.0, 0.0]


def _ry(rad):
    return [math.cos(rad / 2), 0.0, math.sin(rad / 2), 0.0]


def _mesh(root, name, vertices):
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(0, asset)
    if asset.find(f"mesh[@name='{name}']") is None:
        ET.SubElement(asset, "mesh", name=name, vertex=_numbers([c for v in vertices for c in v]))
    return name


def _material(root, name, **attrs):
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(0, asset)
    if asset.find(f"material[@name='{name}']") is None:
        ET.SubElement(asset, "material", name=name, **{k: str(v) for k, v in attrs.items()})
    return name


def _prism(x_pairs, z0, z1):
    """Convex prism from a list of (x, half_width) stations (symmetric in y), z0..z1."""
    pts = []
    for x, hw in x_pairs:
        for y in (-hw, hw):
            for z in (z0, z1):
                pts.append((x, y, z))
    return pts


def grill_geometry(Z, P, R):
    """Derived heights/positions in the Grill local frame (no MJCF). Z, P, R = grill, plate, rack value dicts."""
    seat = Z["seat_z_m"]
    floor_top = seat + P["floor_m"]
    rim_top = seat + P["height_m"]
    apex_z = floor_top + R["apex_height_m"]
    plain_run = math.sqrt(R["plain_face_m"] ** 2 - R["apex_height_m"] ** 2)
    notched_run = math.sqrt(R["notched_face_m"] ** 2 - R["apex_height_m"] ** 2)
    outer = R["outer_foot_y_l_m"]
    apex_y = outer - notched_run
    inner_y = apex_y - plain_run
    head_r = Z["head_diameter_m"] / 2
    zone_lo, zone_hi = floor_top, Z["head_rim_z_m"]
    return dict(seat_z=seat, floor_top_z=floor_top, rim_top_z=rim_top, apex_z=apex_z, apex_y_l=apex_y,
                inner_foot_y_l=inner_y, outer_foot_y_l=outer, plain_run=plain_run, notched_run=notched_run,
                head_radius=head_r, heat_zone=dict(center_l=[0.0, 0.0, (zone_lo + zone_hi) / 2],
                                                   half=[P["inner_m"][0] / 2, P["inner_m"][1] / 2,
                                                         (zone_hi - zone_lo) / 2]))


def add_grill(root, b: _Mjcf, parent, Z, P, R, pos_world):
    """Static Grill Smart with the Miras plate and both tent racks. Returns (body element, geometry dict)."""
    g = grill_geometry(Z, P, R)
    body = b.body(parent, "grill", pos_world)
    glow = _material(root, b.prefix + "grill_glow", emission="0.9", specular="0", shininess="0")
    chrome = _material(root, b.prefix + "grill_chrome", specular="0.6", shininess="0.7", reflectance="0.05")
    pc, (pl, pw, pt) = Z["foot_pad_centre_m"], Z["foot_pad_size_m"]
    arch = Z["leg_arch_top_z_m"]
    body_r = Z["body_diameter_m"] / 2
    z0, z1 = Z["body_z_m"]
    for sx in (-1, 1):
        for sy in (-1, 1):
            ang = math.degrees(math.atan2(sy, sx))
            ux, uy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            dist = pc * math.sqrt(2)
            tag = f"{'n' if sy < 0 else 'f'}{'l' if sx < 0 else 'r'}"
            b.geom(body, f"grill_foot_{tag}", "box", [pl / 2, pw / 2, pt / 2], [ux * dist, uy * dist, pt / 2], DARK,
                   quat=_numbers(_yaw(ang)))
            pts = [(body_r * 0.85, z0 + 0.015), (dist * 0.66, arch - 0.008), (dist - pl * 0.3, pt + 0.004)]
            for k in range(2):
                (d0, h0), (d1, h1) = pts[k], pts[k + 1]
                b.geom(body, f"grill_leg_{tag}_{k}", "capsule", [0.008], color=CHROME, material=chrome,
                       fromto=_numbers([ux * d0, uy * d0, h0, ux * d1, uy * d1, h1]))
    b.geom(body, "grill_body", "cylinder", [body_r, (z1 - z0) / 2], [0, 0, (z0 + z1) / 2], CHROME, material=chrome)
    b.geom(body, "grill_drawer", "box", [0.055, 0.03, 0.018], [0, -0.075, 0.03], DARK, **VIS)
    (ox, oy), (ix, iy), w = P["outer_m"], P["inner_m"], P["wall_m"]
    seat, ft, rt = g["seat_z"], g["floor_top_z"], g["rim_top_z"]
    b.geom(body, "grill_plate_floor_geom", "box", [ox / 2, oy / 2, (ft - seat) / 2], [0, 0, (seat + ft) / 2], PLATE)
    hw = (rt - ft) / 2
    for s in (-1, 1):
        b.geom(body, f"grill_plate_wall_x_{s}", "box", [w / 2, iy / 2 + w, hw], [s * (ix / 2 + w / 2), 0, ft + hw], PLATE)
        b.geom(body, f"grill_plate_wall_y_{s}", "box", [ix / 2, w / 2, hw], [0, s * (iy / 2 + w / 2), ft + hw], PLATE)
        b.geom(body, f"grill_plate_lip_x_{s}", "box", [(ox - ix) / 4, oy / 2, 0.001],
               [s * (ox + ix) / 4, 0, rt - 0.001], PLATE)
        b.geom(body, f"grill_plate_lip_y_{s}", "box", [ix / 2, (oy - iy) / 4, 0.001],
               [0, s * (oy + iy) / 4, rt - 0.001], PLATE)
    for k in range(9):
        y = -iy / 2 + (k + 1) * iy / 10
        b.geom(body, f"grill_plate_ridge_{k}", "box", [ix / 2 - 0.004, 0.0012, 0.0004], [0, y, ft + 0.0004],
               (0.22, 0.22, 0.23, 1), **VIS)
    x0, x1 = R["x_span_m"]
    L, t = x1 - x0, R["sheet_m"]
    for s, tag in ((-1, "near"), (1, "far")):
        oy_, ay_, iy_ = s * g["outer_foot_y_l"], s * g["apex_y_l"], s * g["inner_foot_y_l"]
        for face, (ya, za), (yb, zb) in (("notched", (oy_, ft), (ay_, g["apex_z"])),
                                         ("plain", (ay_, g["apex_z"]), (iy_, ft))):
            ln = math.hypot(yb - ya, zb - za)
            th = math.atan2(zb - za, yb - ya)
            cy, cz = (ya + yb) / 2, (za + zb) / 2
            b.geom(body, f"grill_rack_{tag}_{face}", "box", [L / 2, ln / 2, t / 2], [(x0 + x1) / 2, cy, cz], STEEL,
                   quat=_numbers(_rx(th)))
        r = R["apex_radius_m"]
        b.geom(body, f"grill_rack_{tag}_apex", "capsule", [r], color=STEEL,
               fromto=_numbers([x0, ay_, g["apex_z"] - r, x1, ay_, g["apex_z"] - r]))
        for k in range(int(R["notches"])):
            x = x0 + (k + 0.5) * L / R["notches"]
            b.geom(body, f"grill_rack_{tag}_notch_{k}", "box", [0.004, 0.0035, 0.0006],
                   [x, oy_ - s * 0.0025, ft + 0.004], (0.35, 0.36, 0.37, 1), **VIS)
    nr = Z["neck_diameter_m"] / 2
    poly = Z["neck_polyline_yz_m"]
    for k in range(len(poly) - 1):
        (ya, za), (yb, zb) = poly[k], poly[k + 1]
        b.geom(body, f"grill_neck_{k}", "capsule", [nr], color=CHROME, material=chrome,
               fromto=_numbers([0, ya, za, 0, yb, zb]))
    hr, rim, dome = g["head_radius"], Z["head_rim_z_m"], Z["dome_top_z_m"]
    band = 0.03
    b.geom(body, "grill_head", "cylinder", [hr, band / 2], [0, 0, rim + band / 2], HEAD, material=chrome)
    b.geom(body, "grill_head_dome", "ellipsoid", [hr, hr, dome - rim - band], [0, 0, rim + band], HEAD,
           material=chrome)
    b.geom(body, "grill_head_nub", "cylinder", [0.018, (Z["top_z_m"] - dome) / 2 + 0.004],
           [0, 0, (Z["top_z_m"] + dome) / 2 - 0.004], DARK)
    b.geom(body, "grill_lamp_ring", "cylinder", [hr - 0.004, 0.0006], [0, 0, rim - 0.0004], DARK, **VIS)
    b.geom(body, "grill_lamp_glow", "cylinder", [hr * 0.72, 0.0006], [0, 0, rim - 0.0008], GLOW, material=glow, **VIS)
    (kx0, kx1), (ky0, ky1), (kz0, kz1) = Z["knob_box_x_m"], Z["knob_box_y_m"], Z["knob_box_z_m"]
    b.geom(body, "grill_knob_box", "box", [(kx1 - kx0) / 2, (ky1 - ky0) / 2, (kz1 - kz0) / 2],
           [(kx0 + kx1) / 2, (ky0 + ky1) / 2, (kz0 + kz1) / 2], (0.20, 0.21, 0.22, 1))
    for k, x in enumerate((-0.022, 0.022)):
        b.geom(body, f"grill_knob_dial_{k}", "cylinder", [0.011, 0.005], [x, ky0 - 0.004, (kz0 + kz1) / 2], CHROME,
               quat=_numbers(_rx(math.pi / 2)), **VIS)
    hz = g["heat_zone"]
    ET.SubElement(body, "site", name=b.prefix + "grill_heat_zone", type="box", pos=_numbers(hz["center_l"]),
                  size=_numbers(hz["half"]), rgba="1 0.4 0.1 0", group="5")
    b.site(body, "grill_plate_floor", [0, 0, ft])
    b.site(body, "grill_lamp_center", [0, 0, rim])
    b.site(body, "grill_knob_bottom", [(kx0 + kx1) / 2, (ky0 + ky1) / 2, kz0])
    return body, g


def round_skewer_layout(S, M):
    """Plain round skewer: blunt round end at -L/2, pointed cone at +L/2, no paddle, marshmallow at
    ``marsh_centre_from_rod_centre_m`` (0 = exact centre). Sites: ``grasp`` (blunt end, placing), ``grasp_tip``
    (pointed end, removing a skewer the other party placed), both ``grasp_from_end_m`` from their end. Mass from
    ``mass_per_length_kg_m`` x L when given (so a 48 cm variant only changes ``length_m``)."""
    L, r, cone, g = S["length_m"], S["shaft_diameter_m"] / 2, S["tip_cone_m"], S["grasp_from_end_m"]
    if not (0 < cone < L / 4 and r < g < L / 2 - cone):
        raise ValueError(f"round skewer: cone {cone}, grasp_from_end {g} do not fit a {L} m rod")
    mass = S["mass_per_length_kg_m"] * L if S.get("mass_per_length_kg_m") is not None else S["mass_kg"]
    v_shaft = math.pi * r * r * (L - cone - r) + 2.0 / 3.0 * math.pi * r ** 3
    v_tip = math.pi * r * r * cone / 3
    m_shaft, m_tip = mass * v_shaft / (v_shaft + v_tip), mass * v_tip / (v_shaft + v_tip)
    x_shaft, x_tip = (-L / 2 + L / 2 - cone) / 2, L / 2 - cone + cone / 4
    mount = float(S.get("marsh_centre_from_rod_centre_m", 0.0))
    if abs(mount) + M["size_m"][0] / 2 > L / 2 - g - 0.02:
        raise ValueError("round skewer: the marshmallow reaches a grasp zone")
    grip_len = 2 * g
    return dict(kind="round_pointed", L=L, tip=L / 2, shaft_end=-L / 2 + grip_len, grip_start=-L / 2 + grip_len, r=r,
                grip_len=grip_len, cone=cone, total_mass=mass, com_from_centre=(m_shaft * x_shaft + m_tip * x_tip) / mass,
                mass=dict(shaft=m_shaft, tip=m_tip, transition=0.0, grip=0.0),
                sites=dict(tip=L / 2, mount=mount, grasp=-L / 2 + g, grasp_tip=L / 2 - g, handle_end=-L / 2))


def skewer_layout(S, M):
    """Local x stations of the bamboo skewer (origin at the rod midpoint, +x toward the tip) and its mass split."""
    if S.get("kind") == "round_pointed":
        return round_skewer_layout(S, M)
    L = S["length_m"]
    tip = L / 2
    shaft_end = tip - S["shaft_end_from_tip_m"]
    grip_start = tip - S["grip_start_from_tip_m"]
    r = S["shaft_diameter_m"] / 2
    v_shaft = math.pi * r * r * (S["shaft_end_from_tip_m"] - S["tip_cone_m"]) + math.pi * r * r * S["tip_cone_m"] / 3
    v_trans = (S["grip_start_from_tip_m"] - S["shaft_end_from_tip_m"]) * (2 * r + S["grip_height_m"]) / 2 * \
        (2 * r + S["grip_thickness_m"]) / 2
    grip_len = L - S["grip_start_from_tip_m"]
    v_grip = grip_len * S["grip_height_m"] * S["grip_thickness_m"]
    total = v_shaft + v_trans + v_grip
    m = S["mass_kg"]
    mount = tip - M["top_end_from_tip_m"] - M["size_m"][0] / 2
    return dict(L=L, tip=tip, shaft_end=shaft_end, grip_start=grip_start, r=r, grip_len=grip_len,
                mass=dict(shaft=m * v_shaft / total, transition=m * v_trans / total, grip=m * v_grip / total),
                sites=dict(tip=tip, mount=mount, grasp=-L / 2 + grip_len / 2, handle_end=-L / 2))


def add_round_skewer(b: _Mjcf, parent, name, pos, quat, S, M):
    """Round skewer: one collision capsule from the blunt round end to the cone start, a thin collision capsule
    along the cone, and a visual taper (three shrinking capsules) for the point."""
    k = round_skewer_layout(S, M)
    body = b.body(parent, name, pos, quat=quat, free=True)
    L, r, cone = k["L"], k["r"], k["cone"]
    b.geom(body, name + "_shaft", "capsule", [r], color=BAMBOO, mass=repr(k["mass"]["shaft"]),
           fromto=_numbers([-L / 2 + r, 0, 0, L / 2 - cone, 0, 0]))
    rt = r * 0.5
    b.geom(body, name + "_tip", "capsule", [rt], color=BAMBOO, mass=repr(k["mass"]["tip"]),
           fromto=_numbers([L / 2 - cone, 0, 0, L / 2 - rt, 0, 0]))
    for j, (f0, f1, rr) in enumerate(((0.0, 0.4, 0.85), (0.35, 0.75, 0.6), (0.7, 0.97, 0.32))):
        b.geom(body, f"{name}_tip_vis_{j}", "capsule", [r * rr], color=BAMBOO,
               fromto=_numbers([L / 2 - cone * (1 - f0), 0, 0, L / 2 - cone * (1 - f1), 0, 0]), **VIS)
    for key, x in k["sites"].items():
        b.site(body, f"{name}_{key}", [x, 0, 0])
    return body


def add_skewer(b: _Mjcf, parent, name, pos, quat, S, M):
    if S.get("kind") == "round_pointed":
        return add_round_skewer(b, parent, name, pos, quat, S, M)
    k = skewer_layout(S, M)
    body = b.body(parent, name, pos, quat=quat, free=True)
    r, tip, cone = k["r"], k["tip"], S["tip_cone_m"]
    b.geom(body, name + "_shaft", "capsule", [r], color=BAMBOO, mass=repr(k["mass"]["shaft"]),
           fromto=_numbers([k["shaft_end"], 0, 0, tip - cone, 0, 0]))
    b.geom(body, name + "_tip", "capsule", [r * 0.45], color=BAMBOO, fromto=_numbers([tip - cone, 0, 0, tip - r * 0.45, 0, 0]),
           **VIS)
    tl = k["shaft_end"] - k["grip_start"]
    b.geom(body, name + "_transition", "box", [tl / 2, (2 * r + S["grip_thickness_m"]) / 4, (2 * r + S["grip_height_m"]) / 4],
           [(k["shaft_end"] + k["grip_start"]) / 2, 0, 0], BAMBOO, mass=repr(k["mass"]["transition"]))
    b.geom(body, name + "_grip", "box", [k["grip_len"] / 2, S["grip_thickness_m"] / 2, S["grip_height_m"] / 2],
           [-k["L"] / 2 + k["grip_len"] / 2, 0, 0], BAMBOO, mass=repr(k["mass"]["grip"]))
    for key, x in k["sites"].items():
        b.site(body, f"{name}_{key}", [x, 0, 0])
    return body


def add_marshmallow(b: _Mjcf, parent, name, pos, quat, M):
    body = b.body(parent, name, pos, quat=quat, free=True)
    sx, sy, sz = M["size_m"]
    b.geom(body, name + "_geom", "box", [sx / 2, sy / 2, sz / 2], [0, 0, 0], MARSH, mass=repr(M["mass_kg"]))
    b.site(body, name + "_mount", [0, 0, 0])
    return body


def add_cracker(b: _Mjcf, parent, name, pos, size, mass, free=True, rgba=None, dot_rgba=None):
    body = b.body(parent, name, pos, free=free)
    b.box(body, name + "_geom", [0, 0, 0], size, CRACKER if rgba is None else rgba, mass=repr(mass))
    b.site(body, name + "_center", [0, 0, 0])
    px, py = size[0] * 0.27, size[1] * 0.27
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            b.geom(body, f"{name}_dot_{i}_{j}", "cylinder", [0.001, 0.00015], [i * px, j * py, size[2] / 2 + 0.00015],
                   CRACKER_DOT if dot_rgba is None else dot_rgba, contype="0", conaffinity="0", mass="0")
    return body


def add_chocolate(b: _Mjcf, parent, name, pos, size, mass, free=True, rgba=None):
    body = b.body(parent, name, pos, free=free)
    b.box(body, name + "_geom", [0, 0, 0], size, CHOC if rgba is None else rgba, mass=repr(mass))
    b.site(body, name + "_center", [0, 0, 0])
    for i in (-1, 1):
        b.geom(body, f"{name}_groove_{i}", "box", [0.0006, size[1] / 2 - 0.001, 0.0002],
               [i * size[0] / 6, 0, size[2] / 2 + 0.0002], (0.12, 0.04, 0.015, 1), contype="0", conaffinity="0",
               mass="0")
    sx, sy, sz = size
    b.geom(body, name + "_gloss", "box", [sx / 2 - 0.001, sy / 2 - 0.001, 0.00015], [0, 0, sz / 2 + 0.00045],
           (0.36, 0.17, 0.08, 0), **VIS)
    b.geom(body, name + "_edge", "box", [sx / 2 + 0.0008, sy / 2 + 0.0008, sz / 2 * 0.8], [0, 0, -sz * 0.1],
           (0.20, 0.08, 0.03, 0), **VIS)
    b.geom(body, name + "_spread", "cylinder", [max(sx, sy) / 2, 0.0002], [0, 0, -sz / 2 + 0.0002],
           (0.22, 0.09, 0.035, 0), **VIS)
    return body


def _measured_turner_geometry(T):
    """Measured turner profile. Heights use an explicit, unconfirmed surface datum.

    Horizontal stations are cumulative from the blade front. The wooden length
    is along its axis; its projected length follows from the chosen height datum.
    All density-based masses/COM are estimates, never weighed measurements.
    """
    front=T["blade_length_m"]/2
    rear=front-T["first_bend_from_front_m"]
    second=front-T["second_bend_from_front_m"]
    end=front-T["total_length_m"]
    nt,hh=T["neck_thickness_m"],T["handle_height_m"]
    if T["height_datum"]=="centreline":
        z2=T["second_bend_height_m"]-nt/2
        zend=T["handle_end_height_m"]-hh/2
    elif T["height_datum"]=="steel_underside_then_wood_top":
        z2=T["second_bend_height_m"]
        zend=T["handle_end_height_m"]-hh
        for _ in range(30):
            slope=(zend-z2)/(second-end)
            zend=T["handle_end_height_m"]-hh/math.sqrt(1+slope*slope)
    else:
        raise ValueError("unknown turner height datum")
    phi=math.atan2(zend-z2,second-end)
    c,s=math.cos(phi),math.sin(phi)
    start=end+T["handle_length_m"]*c
    zstart=zend-T["handle_length_m"]*s
    if not front>rear>second>start>end or abs(front-rear-T["blade_length_m"])>1e-8:
        raise ValueError("turner first-bend/second-bend/handle station order is inconsistent")
    fw,rw,nw=T["blade_front_width_m"],T["blade_rear_width_m"],T["neck_width_m"]
    bt=T["blade_thickness_m"]
    segments=[(rear,0.,second,z2,rw,nw),(second,z2,start,zstart,nw,nw)]
    parts=[((fw+rw)/2*T["blade_length_m"]*bt,T["steel_density"],
            (rw+2*fw)/(3*(fw+rw))*T["blade_length_m"]-T["blade_length_m"]/2,bt/2)]
    for x1,z1,x2,z22,w1,w2 in segments:
        length=math.hypot(x2-x1,z22-z1)
        fraction=(w1+2*w2)/(3*(w1+w2))
        parts.append(((w1+w2)/2*length*nt,T["steel_density"],
            x1+(x2-x1)*fraction+(z22-z1)/length*nt/2,
            z1+(z22-z1)*fraction+(x1-x2)/length*nt/2))
    hx,hz=(start+end)/2+s*hh/2,(zstart+zend)/2+c*hh/2
    parts.append((T["handle_length_m"]*T["handle_width_m"]*hh,T["handle_density"],hx,hz))
    mass=sum(v*d for v,d,_,_ in parts)
    def underside(x):
        if x>=rear:
            return 0.
        if x>=second:
            return z2*(rear-x)/(rear-second)
        return z2+(zend-z2)*(second-x)/(second-end)
    def grip_z(x):
        return underside(x)+hh/(2*c)
    return dict(front=front,rear=rear,shoulder_end=rear,neck_flat_end=rear,rise_end=second,
        handle_start=start,handle_end=end,rise=z2,total_length=front-end,mass_kg=mass,
        com_x=sum(v*d*x for v,d,x,z in parts)/mass,
        com_z=sum(v*d*z for v,d,x,z in parts)/mass,
        com_from_front=front-sum(v*d*x for v,d,x,z in parts)/mass,
        underside=underside,grip_z=grip_z,profile_segments=segments,
        handle_phi=phi,handle_center_xyz=[hx,0,hz],handle_axis_xyz=[c,0,-s])


def turner_geometry(T):
    """Stations along the turner (local x, origin = blade centre, +x = blade front; z = 0 at the blade underside),
    volumes/masses/COM, and the underside height function used for the tray rim rule."""
    if "second_bend_from_front_m" in T:
        return _measured_turner_geometry(T)
    bl, bt = T["blade_length_m"], T["blade_thickness_m"]
    front, rear = bl / 2, -bl / 2
    sh = rear - T["shoulder_length_m"]
    nf = sh - T["neck_flat_m"]
    if "first_bend_from_front_m" in T and abs(front - nf - T["first_bend_from_front_m"]) > 1e-8:
        raise ValueError("blade + shoulder + flat neck must preserve measured front-to-first-bend distance")
    nr = nf - T["neck_rise_run_m"]
    he = nr - T["handle_length_m"]
    rise = T["handle_rise_m"]
    nw, nt = T["neck_width_m"], T["neck_thickness_m"]
    fw, rw = T["blade_front_width_m"], T["blade_rear_width_m"]
    rho_s, rho_h = T["steel_density"], T["handle_density"]
    rise_len = math.hypot(T["neck_rise_run_m"], rise)
    parts = [
        ((fw + rw) / 2 * bl * bt, rho_s, (rw + 2 * fw) / (3 * (fw + rw)) * bl - bl / 2),
        ((rw + nw) / 2 * T["shoulder_length_m"] * bt, rho_s, (rear + sh) / 2),
        (T["neck_flat_m"] * nw * nt, rho_s, (sh + nf) / 2),
        (rise_len * nw * nt, rho_s, (nf + nr) / 2),
        (T["handle_length_m"] * T["handle_width_m"] * T["handle_height_m"], rho_h, (nr + he) / 2),
    ]
    mass = sum(v * d for v, d, _ in parts)
    com = sum(v * d * x for v, d, x in parts) / mass

    def underside(x):
        """Height of the turner's lowest surface above the blade underside plane at local x (blade flat)."""
        if x >= nf:
            return 0.0
        if x >= nr:
            return rise * (nf - x) / (nf - nr)
        return rise

    return dict(front=front, rear=rear, shoulder_end=sh, neck_flat_end=nf, rise_end=nr, handle_end=he,
                total_length=front - he, rise=rise, mass_kg=mass, com_x=com, com_from_front=front - com,
                underside=underside)


def add_turner(root, b: _Mjcf, parent, name, pos, quat, T, free=True):
    g = turner_geometry(T)
    body = b.body(parent, name, pos, quat=quat, free=free)
    steel = _material(root, b.prefix + "turner_steel", specular="0.7", shininess="0.8", reflectance="0.08")
    bt, nw, nt = T["blade_thickness_m"], T["neck_width_m"], T["neck_thickness_m"]
    fw, rw = T["blade_front_width_m"], T["blade_rear_width_m"]
    rho = str(T["steel_density"])
    steel_rgba = T.get("steel_rgba", STEEL)
    blade = _mesh(root, b.prefix + "turner_blade_mesh", _prism([(g["front"], fw / 2), (g["rear"], rw / 2)], 0, bt))
    ET.SubElement(body, "geom", name=b.prefix + name + "_blade", type="mesh", mesh=blade, rgba=_numbers(steel_rgba),
                  material=steel, density=rho, friction=".8 .01 .001", solref=".006 1")
    if "profile_segments" in g:
        for index,(x1,z1,x2,z2,w1,w2) in enumerate(g["profile_segments"]):
            phi=math.atan2(z2-z1,x1-x2)
            nx,nz=math.sin(phi),math.cos(phi)
            points=[]
            for depth in (0,nt):
                for x,z,w in ((x1,z1,w1),(x2,z2,w2)):
                    for sign in (-1,1):
                        points.append((x+nx*depth,sign*w/2,z+nz*depth))
            mesh=_mesh(root,b.prefix+f"turner_profile_{index}",points)
            ET.SubElement(body,"geom",name=b.prefix+name+f"_profile_{index}",type="mesh",mesh=mesh,
                rgba=_numbers(steel_rgba),material=steel,density=rho,friction=".8 .01 .001",solref=".006 1")
        phi=g["handle_phi"]
        b.geom(body,name+"_handle","box",[T["handle_length_m"]/2,T["handle_width_m"]/2,T["handle_height_m"]/2],
            g["handle_center_xyz"],T.get("handle_rgba",WOOD),density=str(T["handle_density"]),quat=_numbers(_ry(phi)))
        for k,x in enumerate((g["handle_start"]-.018,g["handle_end"]+.03)):
            b.geom(body,f"{name}_rivet_{k}","cylinder",[.0035,.0004],
                [x,0,g["grip_z"](x)+T["handle_height_m"]/(2*math.cos(phi))+.0003],CHROME,**VIS)
        b.site(body,name+"_blade_center",[0,0,bt])
        b.site(body,name+"_blade_front",[g["front"],0,bt])
        gx=g["handle_end"]+.02
        b.site(body,name+"_grip",[gx,0,g["grip_z"](gx)])
        b.site(body,name+"_handle_center",g["handle_center_xyz"])
        return body,g
    shoulder = _mesh(root, b.prefix + "turner_shoulder_mesh",
                     _prism([(g["rear"] + 1e-4, rw / 2), (g["shoulder_end"], nw / 2)], 0, bt))
    ET.SubElement(body, "geom", name=b.prefix + name + "_shoulder", type="mesh", mesh=shoulder, rgba=_numbers(steel_rgba),
                  material=steel, density=rho, friction=".8 .01 .001", solref=".006 1")
    sh, nf, nr, he = g["shoulder_end"], g["neck_flat_end"], g["rise_end"], g["handle_end"]
    b.geom(body, name + "_neck_flat", "box", [(sh - nf) / 2 + 0.001, nw / 2, nt / 2], [(sh + nf) / 2, 0, nt / 2],
           steel_rgba, material=steel, density=rho)
    run, rise = nf - nr, g["rise"]
    ln = math.hypot(run, rise)
    phi = math.atan2(rise, run)
    nx, nz = math.sin(phi), math.cos(phi)
    b.geom(body, name + "_neck_rise", "box", [ln / 2, nw / 2, nt / 2],
           [(nf + nr) / 2 + nx * nt / 2, 0, rise / 2 + nz * nt / 2], steel_rgba,
           material=steel, density=rho, quat=_numbers(_ry(phi)))
    hl, hwid, hh = T["handle_length_m"], T["handle_width_m"], T["handle_height_m"]
    b.geom(body, name + "_handle", "box", [hl / 2, hwid / 2, hh / 2], [(nr + he) / 2, 0, rise + hh / 2], T.get("handle_rgba", WOOD),
           density=str(T["handle_density"]))
    for k, x in enumerate((nr - 0.018, he + 0.03)):
        b.geom(body, f"{name}_rivet_{k}", "cylinder", [0.0035, 0.0004], [x, 0, rise + hh + 0.0003], CHROME, **VIS)
    b.site(body, name + "_blade_center", [0, 0, bt])
    b.site(body, name + "_blade_front", [g["front"], 0, bt])
    b.site(body, name + "_grip", [he + 0.02, 0, rise + hh / 2])
    b.site(body, name + "_handle_center", [(nr + he) / 2, 0, rise + hh / 2])
    return body, g


def tray_geometry(tray, T, food_stack_to_rod_bottom):
    """Rim rule: rim = turner underside height at the rim with the blade flat on the floor, the contact placed on
    the neck rise where that height is (rod bottom - clearance). Returns rim height and the contact position."""
    g = turner_geometry(T)
    rim = food_stack_to_rod_bottom - tray["rod_clearance_m"]
    if not 0 < rim < g["rise"]:
        raise ValueError(f"tray rim {rim:.4f} must lie inside the neck rise (0, {g['rise']})")
    x_contact = g["neck_flat_end"] - (g["neck_flat_end"] - g["rise_end"]) * rim / g["rise"]
    rim_at_handle = g["rise"]
    return dict(rim_m=rim, contact_from_front_m=g["front"] - x_contact, contact_x_local=x_contact,
                handle_rule_rim_m=rim_at_handle, com_from_front_m=g["com_from_front"],
                com_margin_to_rim_m=(g["front"] - x_contact) - g["com_from_front"], turner=g)


def add_tray(b: _Mjcf, parent, name, center_xyz, size_xy, floor, rim, wall, notch=None, support=None, handle_notch=None):
    """Static rimmed tray: floor + 4 walls (collision boxes); rim height measured above the floor top.

    ``notch`` (alternative b): {x_local_m, width_m, bottom_m} cuts both +-y walls down to ``bottom_m`` above the floor
    where the plated rod crosses. ``support`` (alternative a): {center_local_xy_m, size_xy_m, top_m} a small block
    (part of the tray) whose top carries the turner handle ``top_m`` above the floor."""
    body = b.body(parent, name, center_xyz)
    sx, sy = size_xy
    b.box(body, name + "_floor", [0, 0, floor / 2], [sx, sy, floor], TRAY)
    h = floor + rim
    for s in (-1, 1):
        if handle_notch and s == int(handle_notch['side']):
            gap = float(handle_notch['width_m'])
            if not 0 < gap < sy - 2 * wall:
                raise ValueError('handle opening must fit inside the tray X wall')
            for sign in (-1, 1):
                b.box(body, f"{name}_wall_x_{s}_gap_{sign}",
                      [s * (sx-wall)/2, sign * (sy+gap)/4, h/2], [wall, (sy-gap)/2, h], TRAY)
        else:
            b.box(body, f"{name}_wall_x_{s}", [s * (sx - wall) / 2, 0, h / 2], [wall, sy, h], TRAY)
        y = s * (sy - wall) / 2
        if notch is None:
            b.box(body, f"{name}_wall_y_{s}", [0, y, h / 2], [sx - 2 * wall, wall, h], TRAY)
            continue
        x0, x1 = notch["x_local_m"] - notch["width_m"] / 2, notch["x_local_m"] + notch["width_m"] / 2
        lo, hi = -sx / 2 + wall, sx / 2 - wall
        for k, (a, c) in enumerate(((lo, x0), (x1, hi))):
            b.box(body, f"{name}_wall_y_{s}_{k}", [(a + c) / 2, y, h / 2], [c - a, wall, h], TRAY)
        hb = floor + notch["bottom_m"]
        b.box(body, f"{name}_wall_y_{s}_notch", [(x0 + x1) / 2, y, hb / 2], [x1 - x0, wall, hb], TRAY)
    if support is not None:
        (cx, cy), (wx, wy) = support["center_local_xy_m"], support["size_xy_m"]
        top = floor + support["top_m"]
        b.box(body, f"{name}_handle_support", [cx, cy, top / 2], [wx, wy, top], TRAY)
    b.site(body, name + "_floor_center", [0, 0, floor])
    return body
