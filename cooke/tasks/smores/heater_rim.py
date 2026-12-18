"""Optional party grill rim heater for the flat s'mores scene.

Selected only by the scene config key ``heater_overlay: grill_rim`` (the experiment setting
``task.scene_overlay``); without it ``build_scene`` is unchanged. Runtime counterpart of the static preview
the grill-rim layout proposal (offline, not shipped):

* same body ``<prefix>grill``, centre and Z origin; yaw 90 (product long axis -> world +Y);
* the old device geoms and lamp light are replaced by the grill rim product (visual meshes) plus hidden box
  collision proxies that keep the runtime naming contract (``grill_head*`` / ``grill_knob*`` read by the Human
  overhead clearance and keep-out boxes, ``grill_plate_*`` pan, ``grill_body`` base, ``grill_neck*`` post);
* the 18 rack geoms keep XY/size/orientation and move in Z so their structural upper surface is pan rim + 30 mm
  (= rim->guard 90 mm minus rack->guard 60 mm); the 16 rack-slot sites and every resolved rack-slot coordinate move
  by the same delta, so Human skills reading the scene contract follow automatically;
* the heat-zone site (``grill_heat_zone``) follows the new device: footprint = lamp-head reflector length along
  the product long axis x pan interior depth, height = pan floor top .. lowest guard wire. Roasting rates, stages
  and judgment thresholds (thermal.yaml) are NOT changed.

Product geometry helpers below (``vec`` .. ``make_product``) are copied verbatim from
the offline measured-grill builder sha256 91fd7f9a26297fdc3e6ccc8520f64e7a0c8246a5b3c24551bbf80ada1f4746f4;
parameters ``configs/tasks/smores/grill_rim.json`` sha256
5c97be66ae564f74c8593a314a30a1dbb629b8f1cdea68ef8ec083259ec2130e.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

NAME = "grill_rim"
PARAMS = Path(__file__).resolve().parents[3] / "configs/tasks/smores/grill_rim.json"
PARAMS_SHA256 = "5c97be66ae564f74c8593a314a30a1dbb629b8f1cdea68ef8ec083259ec2130e"
YAW_DEG = 90.0


def vec(s, default):
    return np.array([float(x) for x in (s or default).split()])


def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def fmt(v):
    return " ".join(f"{x:.10g}" for x in v)


def box(parent, name, centre, full_size, color):
    return ET.SubElement(parent, "geom", name=name, type="box", pos=fmt(centre),
                         size=fmt(np.array(full_size)/2), rgba=color, mass="0")


def section(theta, half_y, half_z, exponent):
    """Rounded superellipse; shape exponent is an unmeasured visual parameter."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([half_y*math.copysign(abs(c)**(2/exponent), c),
                     half_z*math.copysign(abs(s)**(2/exponent), s)])


def capped_bar(length, depth, height, end_radius, exponent, segments=96, cap_rings=16):
    """One closed surface: constant rounded section, tangent-continuous end caps."""
    a = length/2-end_radius
    rings = []
    for t in np.linspace(-math.pi/2, 0, cap_rings+1)[1:]:
        rings.append((-a+end_radius*math.sin(t), math.cos(t)))
    for t in np.linspace(0, math.pi/2, cap_rings+1)[:-1]:
        rings.append((a+end_radius*math.sin(t), math.cos(t)))
    vertices = [[-length/2, 0, 0]]
    for x, scale in rings:
        for j in range(segments):
            y, z = section(2*math.pi*j/segments, depth/2, height/2, exponent)*scale
            vertices.append([x, y, z])
    tip = len(vertices)
    vertices.append([length/2, 0, 0])
    faces = []
    for j in range(segments):
        k = (j+1) % segments
        faces.append([0, 1+k, 1+j])
        for r in range(len(rings)-1):
            v, w = 1+r*segments, 1+(r+1)*segments
            faces.extend([[v+j, v+k, w+k], [v+j, w+k, w+j]])
        v = 1+(len(rings)-1)*segments
        faces.append([v+j, v+k, tip])
    return np.asarray(vertices), np.asarray(faces)


def register_mesh(meshes, name, vertices, faces):
    assert name not in meshes, name
    meshes[name] = ET.Element("mesh", name=name, vertex=fmt(vertices.ravel()),
                              face=" ".join(str(int(x)) for x in faces.ravel()), smoothnormal="true")


def rounded_layers(length, depth, layers, radius, samples=12):
    """Closed CCW rounded-rectangle loft; layers are (z, inward offset).

    Flat skirt and a narrowing crown keep the nose from becoming a sphere.
    Dimensions/curvature are visual estimates, not measurements.
    """
    vertices = []
    for z, inset in layers:
        a, b = length/2-inset, depth/2-inset
        r = min(radius, a, b)*0.999
        for cx, cy, start in [(a-r, b-r, 0), (-a+r, b-r, 90),
                               (-a+r, -b+r, 180), (a-r, -b+r, 270)]:
            for t in np.linspace(math.radians(start), math.radians(start+90), samples, endpoint=False):
                vertices.append([cx+r*math.cos(t), cy+r*math.sin(t), z])
    n = samples*4
    bottom, top = len(vertices), len(vertices)+1
    vertices.extend([[0, 0, layers[0][0]], [0, 0, layers[-1][0]]])
    faces = []
    for j in range(n):
        k = (j+1) % n
        faces.append([bottom, k, j])
        for i in range(len(layers)-1):
            a, b = i*n, (i+1)*n
            faces.extend([[a+j, a+k, b+k], [a+j, b+k, b+j]])
        a = (len(layers)-1)*n
        faces.append([top, a+j, a+k])
    return np.asarray(vertices), np.asarray(faces)


def rounded_part(body, meshes, name, centre, size, color, radius=0.009):
    l, d, h = size
    bevel = min(0.002, h/4)
    v, f = rounded_layers(l, d, [(-h/2, bevel), (-h/2+bevel, 0),
                                (h/2-bevel, 0), (h/2, bevel)], radius)
    register_mesh(meshes, name+"_mesh", v, f)
    return mesh_geom(body, name, name+"_mesh", centre, color, True)


def wire_bundle(segments, radius):
    vertices, faces = [], []
    for start, end in segments:
        start, end = np.asarray(start), np.asarray(end)
        direction = end-start
        length = np.linalg.norm(direction)
        x = direction/length
        reference = np.array([0, 0, 1]) if abs(x[2]) < 0.9 else np.array([0, 1, 0])
        y = np.cross(reference, x); y /= np.linalg.norm(y)
        z = np.cross(x, y)
        v, f = capped_bar(length+2*radius, radius*2, radius*2, radius, 2, 12, 3)
        faces.extend(f+len(vertices))
        vertices.extend(v @ np.stack([x, y, z])+(start+end)/2)
    return np.asarray(vertices), np.asarray(faces)


def mesh_geom(parent, name, mesh, pos, color, visual_only=False):
    attrs = dict(name=name, type="mesh", mesh=mesh, pos=fmt(pos), rgba=color, mass="0")
    if visual_only:
        attrs.update(contype="0", conaffinity="0")
    return ET.SubElement(parent, "geom", **attrs)


def pan_reference_z(p):
    """Explicit measurement plane; legacy v2 parameters retain their floor datum."""
    e = p["estimated_replace_after_cold_measurement"]
    plane = p["measured_relative"].get("pan_reference_plane", "pan_floor_top")
    assert plane in ("pan_floor_top", "pan_rim_top"), plane
    offset = (p["user_supplied_not_personally_measured"]["pan_long_depth_height"][2]
              if plane == "pan_rim_top" else e["pan_floor_thickness"])
    return e["pan_seat_z"]+offset


def make_product(p, meshes):
    u = p["user_supplied_not_personally_measured"]
    e = p["estimated_replace_after_cold_measurement"]
    L, D, H = u["overall_long_depth_height"]
    pl, pd, ph = u["pan_long_depth_height"]
    cx, cy = e["pan_centre_local_xy"]
    seat, floor, rim = e["pan_seat_z"], e["pan_floor_thickness"], e["pan_rim_width"]
    b = ET.Element("body", name="party_product")
    ET.SubElement(b, "inertial", pos=fmt([0, 0, H/2]), mass=str(u["mass_kg"]),
                  diaginertia=fmt(np.array([D*D+H*H, L*L+H*H, L*L+D*D])*u["mass_kg"]/12))
    dark, red = "0.055 0.055 0.060 1", "0.31 0.018 0.045 1"
    fh, band = e["foot_height"], e["red_band_height"]
    for i, (sx, sy) in enumerate(itertools.product((-1, 1), repeat=2)):
        box(b, f"party_foot_{i}", [sx*(L/2-e["foot_inset_xy"][0]), sy*(D/2-e["foot_inset_xy"][1]), fh/2], [*e["foot_size_xy"], fh], dark)
    rounded_part(b, meshes, "party_base", [0, 0, (fh+seat-band)/2], [L, D, seat-band-fh], dark)
    rounded_part(b, meshes, "party_red_band", [0, 0, seat-band/2], [L, D, band], red)
    box(b, "party_pan_floor", [cx, cy, seat+floor/2], [pl, pd, floor], "0.10 0.10 0.11 1")
    for s in (-1, 1):
        box(b, f"party_pan_end_{s}", [cx+s*(pl-rim)/2, cy, seat+ph/2], [rim, pd, ph], dark)
        box(b, f"party_pan_side_{s}", [cx, cy+s*(pd-rim)/2, seat+ph/2], [pl-2*rim, rim, ph], dark)
    hl, hd, hh = e["housing_long_depth_height"]
    hx = e["housing_centre_x"]
    shape = e["shape_v1_visual_only"]
    pv, pf = capped_bar(H-seat, *e["post_size_xy"], shape["post_end_radius_m"],
                        shape["post_section_exponent"])
    register_mesh(meshes, "party_post_mesh", pv[:, [1, 2, 0]], pf)
    mesh_geom(b, "party_post", "party_post_mesh", [e["post_centre_x"], 0, (seat+H)/2], red)
    rr = shape["head_end_radius_m"]
    hv, hf = rounded_layers(hl, hd, [(-hh/2, 0), (-hh/2+0.005, 0),
        (-hh/2+0.015, 0.001), (hh/2-0.014, 0.006),
        (hh/2-0.005, 0.015), (hh/2, 0.026)], 0.023)
    register_mesh(meshes, "party_head_mesh", hv, hf)
    mesh_geom(b, "party_head_shell", "party_head_mesh", [hx, 0, H-hh/2], dark)
    profile = [(-hh/2+0.010, 0.0005), (-hh/2+0.015, 0.001),
               (hh/2-0.014, 0.006), (hh/2-0.005, 0.015), (hh/2-0.001, 0.0238)]
    vv, ff = [], []
    ribbon_profile = [(hd/2-inset+0.0003, z) for z, inset in profile]
    ribbon_profile += [(-y, z) for y, z in reversed(ribbon_profile)]
    for y, z in ribbon_profile:
        for dx in (-shape["vent_width_m"]/2, shape["vent_width_m"]/2):
            vv.append([dx, y, z])
    for j in range(len(ribbon_profile)-1):
        if j == len(profile)-1:
            continue
        a = 2*j
        ff.extend([[a, a+2, a+3], [a, a+3, a+1]])
    register_mesh(meshes, "party_vent_ribbon_mesh", np.asarray(vv), np.asarray(ff))
    for i in range(e["slat_count_visual_only"]):
        x = hx-(hl-0.080)/2+(i+0.5)*(hl-0.080)/e["slat_count_visual_only"]
        mesh_geom(b, f"party_vent_visual_{i}", "party_vent_ribbon_mesh",
                  [x, 0, H-hh/2], "0.008 0.008 0.010 1", True)
    rounded_part(b, meshes, "party_red_elbow", [0.146, 0, H-hh/2],
                 [0.058, 0.061, hh], red, 0.018)
    dv, df = capped_bar(0.016, 0.028, 0.028, 0.0015, 2, 32, 4)
    register_mesh(meshes, "party_dial_mesh", dv, df)
    mesh_geom(b, "party_side_dial", "party_dial_mesh", [L/2-0.008+e["dial_overhang_beyond_nominal_base_m"], 0, H-hh/2], red, True)
    rounded_part(b, meshes, "party_reflector_NOT_EMITTER", [hx, 0, H-hh-0.0003],
                 [hl-0.016, hd-0.009, 0.0006], "0.85 0.86 0.88 1", 0.018)
    relative = p["measured_relative"]
    guard_z = pan_reference_z(p)+relative["pan_to_guard_lowest_m"]
    radius = 0.0012
    low, high = guard_z+radius, H-hh-0.0015
    half_l, half_d = (hl-0.032)/2, (hd-0.016)/2
    wires = []
    for y in (-half_d, 0, half_d):
        wires.append(([-half_l, y, low], [half_l, y, low]))
    for x in np.linspace(-half_l, half_l, 15):
        wires.extend([([x, -half_d-0.004, high], [x, -half_d, low]),
                      ([x, -half_d, low], [x, half_d, low]),
                      ([x, half_d, low], [x, half_d+0.004, high])])
    gv, gf = wire_bundle(wires, radius)
    register_mesh(meshes, "party_guard_mesh", gv, gf)
    mesh_geom(b, "party_guard_NOT_EMITTER", "party_guard_mesh", [hx, 0, 0], "0.75 0.77 0.80 1", True)
    return b


def _q_yaw(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def _rack_top_z(geom):
    """Upper z (body frame) of a rack box/capsule geom, with pos/quat or fromto."""
    typ = geom.get("type", "sphere")
    size = vec(geom.get("size"), "0.005")
    if geom.get("fromto"):
        v = vec(geom.get("fromto"), "")
        return float(max(v[2], v[5]) + size[0])
    if typ == "box":
        ext = size
    elif typ in ("capsule", "cylinder"):
        ext = np.array([size[0], size[0], size[1] + (size[0] if typ == "capsule" else 0.0)])
    else:
        raise ValueError(f"unexpected rack geom type {typ}")
    R = rotation(vec(geom.get("quat"), "1 0 0 0"))
    return float(vec(geom.get("pos"), "0 0 0")[2] + np.abs(R[2]) @ ext)


def _shift_z(el, dz):
    if el.get("fromto"):
        v = vec(el.get("fromto"), "")
        v[2] += dz
        v[5] += dz
        el.set("fromto", fmt(v))
    else:
        p = vec(el.get("pos"), "0 0 0")
        p[2] += dz
        el.set("pos", fmt(p))


def _to_body(p):
    """Product local (long axis x) -> Grill body frame (world axes): yaw +90 deg."""
    x, y, z = p
    return np.array([-y, x, z])


def device_geometry(params):
    """Product-derived heights / extents in the product local frame (metres above the worktop)."""
    u = params["user_supplied_not_personally_measured"]
    e = params["estimated_replace_after_cold_measurement"]
    rel = params["measured_relative"]
    L, D, H = u["overall_long_depth_height"]
    pl, pd, ph = u["pan_long_depth_height"]
    rim = pan_reference_z(params)
    guard = rim + rel["pan_to_guard_lowest_m"]
    shell = rim + rel["pan_to_black_shell_lowest_m"]
    rack_above_rim = rel["pan_to_guard_lowest_m"] - rel["rack_top_to_guard_lowest_m"]
    assert abs(rack_above_rim - (rel["pan_to_black_shell_lowest_m"] - rel["rack_top_to_black_shell_lowest_m"])) < 1e-9
    hl, hd, hh = e["housing_long_depth_height"]
    return dict(L=L, D=D, H=H, pan=(pl, pd, ph), pan_centre=e["pan_centre_local_xy"], seat=e["pan_seat_z"],
                floor_top=e["pan_seat_z"] + e["pan_floor_thickness"], rim=rim, guard=guard, shell=shell,
                rack_top=rim + rack_above_rim, pan_rim_width=e["pan_rim_width"],
                housing=(hl, hd, hh), housing_x=e["housing_centre_x"], post_x=e["post_centre_x"],
                post_xy=e["post_size_xy"], dial_x=L / 2 - 0.008 + e["dial_overhang_beyond_nominal_base_m"],
                reflector_long=hl - 0.016)


def apply_overlay(root, resolved, prefix, lamp_light=None):
    """Replace the flat-scene Grill device by grill rim in ``root`` (pre-compile MJCF) and ``resolved`` in place."""
    text = PARAMS.read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == PARAMS_SHA256, "grill rim parameters changed"
    params = json.loads(text)
    assert params["measured_relative"]["pan_reference_plane"] == "pan_rim_top"
    G = device_geometry(params)
    world = root.find("worldbody")
    body = world.find(f"body[@name='{prefix}grill']")
    assert body is not None and body.get("quat") in (None, "1 0 0 0"), "Grill body must be world-aligned"
    racks = [g for g in body.findall("geom") if "_rack_" in (g.get("name") or "")]
    assert len(racks) == 18, len(racks)
    old_top = max(_rack_top_z(g) for g in racks if "_notch_" not in g.get("name"))
    dz = G["rack_top"] - old_top
    for g in racks:
        _shift_z(g, dz)
    removed = []
    for child in list(body):
        if child.tag in ("geom", "light", "body") and child not in racks:
            removed.append(child.get("name"))
            body.remove(child)
    removed_set = set(removed)
    for el in root.iter():
        for key in ("geom", "geom1", "geom2"):
            assert el.get(key) not in removed_set or el.get(key) is None, f"dangling {el.tag}.{key}"
    meshes = {}
    product = make_product(params, meshes)
    q_yaw = _q_yaw(YAW_DEG)
    asset = root.find("asset")
    gloss = prefix + "grill_party_gloss"
    ET.SubElement(asset, "material", name=gloss, specular="0.85", shininess="0.8")
    used = set()
    for g in product.findall("geom"):
        new = copy.deepcopy(g)
        new.set("name", prefix + "grill_visual_" + g.get("name"))
        new.set("pos", fmt(_to_body(vec(g.get("pos"), "0 0 0"))))
        new.set("quat", fmt(_qmul(q_yaw, vec(g.get("quat"), "1 0 0 0"))))
        new.set("contype", "0")
        new.set("conaffinity", "0")
        new.set("group", "1")
        new.set("mass", "0")
        new.set("material", gloss)
        if g.get("mesh"):
            new.set("mesh", prefix + "grill_" + g.get("mesh"))
            used.add(g.get("mesh"))
        body.append(new)
    for name in sorted(used):
        m = copy.deepcopy(meshes[name])
        m.set("name", prefix + "grill_" + name)
        asset.append(m)
    hl, hd, hh = G["housing"]
    pl, pd, ph = G["pan"]
    pcx, pcy = G["pan_centre"]
    w = G["pan_rim_width"]

    def proxy(name, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c, half = _to_body((lo + hi) / 2), np.abs(_to_body((hi - lo) / 2))
        ET.SubElement(body, "geom", name=prefix + name, type="box", pos=fmt(c), size=fmt(half),
                      rgba="0 0 0 0", group="3")
        return dict(name=prefix + name, center_body_m=c.tolist(), half_m=half.tolist())

    proxies = [
        proxy("grill_body", [-G["L"] / 2, -G["D"] / 2, 0.0], [G["L"] / 2, G["D"] / 2, G["seat"]]),
        proxy("grill_plate_floor_geom", [pcx - pl / 2, pcy - pd / 2, G["seat"]], [pcx + pl / 2, pcy + pd / 2, G["floor_top"]]),
        *[proxy(f"grill_plate_wall_x_{s}", [pcx + s * (pl - w) / 2 - w / 2, pcy - pd / 2, G["seat"]],
                [pcx + s * (pl - w) / 2 + w / 2, pcy + pd / 2, G["rim"]]) for s in (-1, 1)],
        *[proxy(f"grill_plate_wall_y_{s}", [pcx - pl / 2 + w, pcy + s * (pd - w) / 2 - w / 2, G["seat"]],
                [pcx + pl / 2 - w, pcy + s * (pd - w) / 2 + w / 2, G["rim"]]) for s in (-1, 1)],
        proxy("grill_neck_post", [G["post_x"] - G["post_xy"][0] / 2, -G["post_xy"][1] / 2, G["seat"]],
              [G["post_x"] + G["post_xy"][0] / 2, G["post_xy"][1] / 2, G["H"] - hh]),
        proxy("grill_head_collision", [G["housing_x"] - hl / 2, -hd / 2, G["guard"]],
              [max(G["housing_x"] + hl / 2, 0.146 + 0.029), hd / 2, G["H"]]),
        proxy("grill_knob_dial_collision", [G["dial_x"] - 0.008, -0.014, G["H"] - hh / 2 - 0.014],
              [G["dial_x"] + 0.008, 0.014, G["H"] - hh / 2 + 0.014]),
    ]
    zone_lo, zone_hi = np.array([G["housing_x"] - G["reflector_long"] / 2, pcy - (pd - 2 * w) / 2, G["floor_top"]]), \
        np.array([G["housing_x"] + G["reflector_long"] / 2, pcy + (pd - 2 * w) / 2, G["guard"]])
    zone_c, zone_half = _to_body((zone_lo + zone_hi) / 2), np.abs(_to_body((zone_hi - zone_lo) / 2))
    anchors = {"grill_heat_zone": (zone_c, dict(size=fmt(zone_half), quat="1 0 0 0")),
               "grill_plate_floor": (_to_body([pcx, pcy, G["floor_top"]]), {}),
               "grill_lamp_center": (_to_body([G["housing_x"], 0.0, G["guard"]]), {}),
               "grill_knob_bottom": (_to_body([G["dial_x"], 0.0, G["H"] - hh / 2 - 0.014]), {})}
    for site in body.findall("site"):
        key = (site.get("name") or "").removeprefix(prefix)
        if key in anchors:
            pos, extra = anchors.pop(key)
            site.set("pos", fmt(pos))
            for k, v in extra.items():
                site.set(k, v)
    assert not anchors, f"missing Grill sites {sorted(anchors)}"
    if lamp_light and lamp_light.get("enabled", False):
        ET.SubElement(body, "light", name=prefix + "grill_lamp_light",
                      pos=fmt(_to_body([G["housing_x"], 0.0, G["guard"] - 0.004])), dir="0 0 -1",
                      directional="false", mode="fixed", diffuse=fmt(lamp_light["diffuse"]),
                      ambient=fmt(lamp_light.get("ambient", [0, 0, 0])),
                      specular=fmt(lamp_light.get("specular", [0, 0, 0])),
                      cutoff=str(float(lamp_light.get("cutoff_deg", 60))),
                      exponent=str(float(lamp_light.get("exponent", 2))),
                      attenuation=fmt(lamp_light.get("attenuation", [1, 0, 0])),
                      castshadow="true" if lamp_light.get("castshadow", False) else "false")
    pattern = re.compile(re.escape(prefix) + r"rack_slot_\d\d_(axis|grasp|mount|tip)")
    moved = [s for s in world.findall("site") if pattern.fullmatch(s.get("name") or "")]
    assert len(moved) == 16, len(moved)
    for s in moved:
        _shift_z(s, dz)

    def shift_slot(d):
        for k, v in d.items():
            if k.endswith("_xyz_m") and isinstance(v, list) and len(v) == 3:
                d[k] = [v[0], v[1], round(float(v[2]) + dz, 9)]
            elif k == "by_placer" and isinstance(v, dict):
                for sub in v.values():
                    shift_slot(sub)

    rack = resolved["rack"]
    for slot in rack["slots"]:
        shift_slot(slot)
    for key in ("apex_z_m", "rod_axis_z_m"):
        if rack.get(key) is not None:
            rack[key] = round(float(rack[key]) + dz, 9)
    z = resolved["grill"]
    if z.get("rack_apex_z_m") is not None:
        z["rack_apex_z_m"] = round(float(z["rack_apex_z_m"]) + dz, 9)
    cx, cy = (float(v) for v in z["center_xy_m"])
    old_zone = copy.deepcopy(z.get("heat_zone_world"))
    z["heat_zone_world"] = dict(center_xyz_m=[cx + float(zone_c[0]), cy + float(zone_c[1]), float(zone_c[2])],
                                half_m=[float(v) for v in zone_half])
    checks = {}
    for slot in rack["slots"]:
        m = np.asarray(slot["mount_xyz_m"], float) - np.array([cx, cy, 0.0])
        inside = bool(np.all(np.abs(m - zone_c) <= zone_half + 1e-9))
        checks[slot["name"] + "_marsh_centre_in_heat_zone"] = inside
        assert inside, (slot["name"], m.tolist(), zone_c.tolist(), zone_half.tolist())
    resolved.setdefault("checks", {})["grill_rim_racked_marshmallow_in_heat_zone"] = dict(ok=True, detail=checks)
    resolved["heater_overlay"] = dict(
        name=NAME, parameters=str(PARAMS.relative_to(PARAMS.parents[3])), parameters_sha256=PARAMS_SHA256,
        yaw_deg=YAW_DEG, rack_z_delta_m=float(dz), old_rack_structural_top_m=float(old_top),
        heights_above_worktop_m=dict(pan_seat=G["seat"], pan_floor_top=G["floor_top"], pan_rim=G["rim"],
                                     rack_structural_top=G["rack_top"], guard_lowest=G["guard"],
                                     black_shell_lowest=G["shell"], overall=G["H"]),
        heat_zone=dict(body_center_m=zone_c.tolist(), half_m=zone_half.tolist(), previous_world=old_zone,
                       basis="lamp-head reflector length x pan interior depth; pan floor top .. lowest guard wire; "
                             "thermal rates/stages unchanged"),
        collision_proxies=proxies, removed_old_device_geoms=len(removed),
        status="user-recalled relative gaps (rim->guard 90 mm, rack->guard 60 mm); absolute heights inferred")
    return resolved["heater_overlay"]
