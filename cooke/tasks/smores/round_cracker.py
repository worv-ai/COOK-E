"""Optional round cracker for the flat s'mores scene.

Selected with the experiment setting ``task.cracker_variant: round`` (scene override ``cracker_variant``);
without it the scene keeps the square 45 x 45 x 4 mm cracker unchanged. It can be combined with
``task.scene_overlay: grill_rim``.

Runtime port of the offline candidate ``round-cracker-v1`` (static
validation): measured diameter 47 mm / thickness 6 mm, a single collision cylinder
(no collision holes or scallops), scallops / bevel / seven punctures / mottling as visual-only detail. Mass 5 g,
friction and solref stay the original food geom's unmeasured assumptions.

Placement follows the candidate's rule: the dish-rim XY stays where the circles do not overlap (measured nearest
neighbour clearance 1.8 mm) and the spawn height rises by the half-thickness increase (+1 mm), so the source
bottom clearance is kept. Everything downstream reads the bounding ``cracker_size_xyz_m`` [D, D, T]; consumers
that need the actual round footprint use ``smores.material_shape`` on the compiled collision cylinder.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from .roast_scene import _numbers

SOURCE = "Round cracker asset, version 1"
VARIANTS = {
    "round": dict(
        diameter_m=0.047, thickness_m=0.006,
        scallop_count=32, scallop_depth_m=0.0003, bevel_m=0.00045, puncture_ring_radius_m=0.0108,
        puncture_radius_m=0.00065,
        rgba=(0.827, 0.624, 0.310, 1.0), mottle_rgba=(0.70, 0.50, 0.24, 1.0), hole_rgba=(0.282, 0.212, 0.125, 1.0),
        rim_items_min_gap_m=0.0015,
    ),
}


def variant(name):
    if name not in VARIANTS:
        raise ValueError(f"unsupported cracker_variant {name!r}; known: {sorted(VARIANTS)}")
    return VARIANTS[name]


def scene_patch(cfg, name):
    """YAML patch merged before ``resolve``: size/thickness, spawn height (+ half-thickness increase), rim gap."""
    p = variant(name)
    food, flat = cfg["food"], cfg["layout"]["flat_layout"]
    old_t = float(food["cracker_size_xyz_m"]["v"][2])
    d, t = p["diameter_m"], p["thickness_m"]
    return dict(
        food=dict(cracker_size_xyz_m=dict(v=[d, d, t], src="user_measured",
                                          ref=f"round cracker diameter {d*1000:.0f} mm / thickness "
                                              f"{t*1000:.0f} mm; bounding [D, D, T] ({SOURCE})")),
        layout=dict(flat_layout=dict(
            cracker_spawn_z_m=round(float(flat["cracker_spawn_z_m"]) + (t - old_t) / 2, 6),
            rim_items_min_gap_m=p["rim_items_min_gap_m"])),
    )


def _mesh(p, segments=96, rings=8):
    """Closed scalloped disc with a top/bottom edge bevel; every vertex inside the nominal cylinder."""
    R, H = p["diameter_m"] / 2, p["thickness_m"] / 2
    sd, bevel, n = p["scallop_depth_m"], p["bevel_m"], p["scallop_count"]
    verts, uvs, faces = [], [], []

    def vertex(x, y, z):
        verts.append((x, y, z))
        uvs.append((x / (2 * R) + .5, y / (2 * R) + .5))
        return len(verts) - 1

    def radius(theta, inset=0.0):
        return R - inset - sd * (1 - math.cos(n * theta)) / 2

    def ring(f, z, inset=0.0):
        return [vertex(f * radius(t, inset) * math.cos(t), f * radius(t, inset) * math.sin(t), z)
                for t in (i * 2 * math.pi / segments for i in range(segments))]

    def band(a, b):
        for i in range(segments):
            j = (i + 1) % segments
            faces.extend([(a[i], b[i], b[j]), (a[i], b[j], a[j])])

    top = vertex(0, 0, H)
    prev = None
    for k in range(1, rings + 1):
        row = ring(k / rings * (1 - bevel / R), H) if k < rings else ring(1.0, H - bevel, bevel)
        if prev is None:
            faces.extend((top, row[i], row[(i + 1) % segments]) for i in range(segments))
        else:
            band(prev, row)
        prev = row
    for row in (ring(1.0, H - 2 * bevel), ring(1.0, -H + 2 * bevel), ring(1.0, -H + bevel, bevel),
                ring(1 - bevel / R, -H)):
        band(prev, row)
        prev = row
    bottom = vertex(0, 0, -H)
    faces.extend((bottom, prev[(i + 1) % segments], prev[i]) for i in range(segments))
    assert max(math.hypot(x, y) for x, y, _ in verts) <= R + 1e-12
    return verts, uvs, faces


def ensure_assets(root, name):
    """One shared inline mesh / builtin texture / material (no external file, so recordings replay anywhere)."""
    p = variant(name)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    if asset.find("mesh[@name='round_cracker_mesh']") is not None:
        return
    verts, uvs, faces = _mesh(p)
    ET.SubElement(asset, "mesh", name="round_cracker_mesh", vertex=" ".join(f"{c:.7f}" for v in verts for c in v),
                  texcoord=" ".join(f"{c:.6f}" for uv in uvs for c in uv),
                  face=" ".join(str(i) for f in faces for i in f))
    ET.SubElement(asset, "texture", name="round_cracker_texture", type="2d", builtin="flat", width="256",
                  height="256", rgb1=_numbers(p["rgba"][:3]), rgb2=_numbers(p["rgba"][:3]), mark="random",
                  random="0.08", markrgb=_numbers(p["mottle_rgba"][:3]))
    ET.SubElement(asset, "material", name="round_cracker_material", texture="round_cracker_texture",
                  specular="0.08", shininess="0.12", rgba="1 1 1 1")


def add_round_cracker(b, root, parent, name, pos, size, mass, variant_name):
    """Same body / joint / site / collision-geom names as the square cracker; collision is one cylinder."""
    p = variant(variant_name)
    R, H = float(size[0]) / 2, float(size[2]) / 2
    if abs(2 * R - p["diameter_m"]) > 1e-9 or abs(2 * H - p["thickness_m"]) > 1e-9 or abs(size[0] - size[1]) > 1e-12:
        raise ValueError(f"round cracker size {size} disagrees with variant {variant_name}")
    ensure_assets(root, variant_name)
    body = b.body(parent, name, pos, free=True)
    b.geom(body, name + "_geom", "cylinder", [R, H], [0, 0, 0], (*p["rgba"][:3], 0), mass=repr(mass), group="3")
    b.site(body, name + "_center", [0, 0, 0])
    ET.SubElement(body, "geom", name=b.prefix + name + "_round_visual", type="mesh", mesh="round_cracker_mesh",
                  material="round_cracker_material", contype="0", conaffinity="0", mass="0", group="1")
    ring = p["puncture_ring_radius_m"]
    holes = [(0.0, 0.0)] + [(ring * math.cos(math.pi / 2 + k * math.pi / 3), ring * math.sin(math.pi / 2 + k * math.pi / 3))
                            for k in range(6)]
    for k, (x, y) in enumerate(holes):
        b.geom(body, f"{name}_hole_{k}", "cylinder", [p["puncture_radius_m"], 0.00008], [x, y, H + 0.00002],
               p["hole_rgba"], contype="0", conaffinity="0", mass="0", group="1")
    return body
