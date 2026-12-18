"""Brushed stainless-steel sauce bowls for the kitchen, built procedurally (object library ``custom``).

Two kinds, based on the source shapes:

- ``handle_*``: a camp-style sauce bowl (4restaurant.com.au "304 stainless steel sauce bowls with hollow handle"):
  flat base, straight flared wall, rolled rim, a round-wire loop handle riveted to the wall at two points and angled
  up a little. ``handle_13cm`` has the listing's size: 13 cm across, 5 cm deep, 9.5 cm base, 19.5 cm with the handle;
  ``handle_10cm`` is the same bowl scaled.
- ``dip_*``: small round dip bowls without a handle (the Amazon photo): flat base, wall curving up to a vertical rolled
  rim; 7, 9 and 11 cm across.
- ``shallow_*``: shallow, wide dipping dishes: flat floor, a low wall flaring out to the rolled
  rim; 10, 12, 14 and 16 cm across, 2-2.4 cm deep.

Each is ``assets/custom_objects/sauce_bowl/<instance>/`` with ``model.xml`` (Objaverse layout, so
objaverse_objects.prepare_objaverse_object builds it; asset id ``custom/sauce_bowl/<instance>``), a visual mesh with
UVs and a brushed texture (circular brush lines on the bowl, lengthwise on the wire), and collision from primitives:
a cylinder base, rings of thin boxes along the wall (3 mm thick, sealed so sauce, a spoon or food stay inside) and
capsules along the handle wire. The body origin is the centre of the bowl's box; ``meta.json`` gives sizes and mass.

  ~/miniconda3/envs/xr-robotics/bin/python scripts/tools/make_sauce_bowls.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

REPO_DIR = Path(__file__).resolve().parents[2]
OUT = REPO_DIR / "assets" / "custom_objects" / "sauce_bowl"
SEGMENTS = 96
WALL = 0.0008
COLLISION_WALL = 0.003
WALL_BOXES = 24
STEEL = dict(rgba="0.86 0.87 0.88 1", specular="0.9", shininess="0.8", reflectance="0.12")

BOWLS = {
    "handle_13cm": ("handle", 0.130, 0.050, 0.095, 0.195, 0.085),
    "handle_10cm": ("handle", 0.100, 0.0385, 0.073, 0.150, 0.050),
    "dip_7cm": ("dip", 0.070, 0.032, 0.040, None, 0.030),
    "dip_9cm": ("dip", 0.090, 0.040, 0.050, None, 0.045),
    "dip_11cm": ("dip", 0.110, 0.048, 0.062, None, 0.065),
    "shallow_10cm": ("shallow", 0.100, 0.020, 0.066, None, 0.045),
    "shallow_12cm": ("shallow", 0.120, 0.022, 0.082, None, 0.060),
    "shallow_14cm": ("shallow", 0.140, 0.024, 0.098, None, 0.080),
    "shallow_16cm": ("shallow", 0.160, 0.022, 0.118, None, 0.095),
}


def _bead(r_rim: float, z_top: float, radius: float, n: int = 10) -> list[tuple[float, float]]:
    """The rolled rim: a half circle from the outer wall over the top to the inner side."""
    cx, cz = r_rim - radius, z_top - radius
    return [(cx + radius * math.cos(a), cz + radius * math.sin(a)) for a in np.linspace(0.0, math.pi, n)]


def outer_profile(kind: str, rim_d: float, depth: float, base_d: float) -> list[tuple[float, float]]:
    """(r, z) from the base centre up the outside to the rim (z = 0 at the bottom)."""
    R, rb = rim_d / 2, base_d / 2
    bead = 0.0016 * rim_d / 0.13 + 0.0008
    points = [(0.0, 0.0)]
    if kind == "handle":
        fillet = 0.12 * depth
        corner = rb - fillet * 0.4
        for a in np.linspace(0, math.pi / 2, 7):
            points.append((corner + fillet * math.sin(a) * 0.4, fillet * (1 - math.cos(a))))
        for s in np.linspace(0, 1, 8)[1:]:
            points[-1][0] if s == 0 else None
            points.append(
                (corner + 0.4 * fillet + (R - bead - corner - 0.4 * fillet) * s, fillet + (depth - fillet - bead) * s)
            )
    elif kind == "shallow":
        a_r, b_z = R - bead - rb, depth - bead
        for t in np.linspace(0, 1, 16)[1:]:
            points.append((rb + a_r * t, b_z * t**1.6))
    else:
        a_r, b_z = R - bead - rb, depth - bead
        for t in np.linspace(0, math.pi / 2, 16):
            points.append((rb + a_r * math.sin(t), b_z - b_z * math.cos(t)))
    points += _bead(R, depth, bead)
    return points


def _offset_inward(points, thickness):
    """The inside surface: the outer profile moved ``thickness`` along its inward normals (axis point kept on axis)."""
    pts = np.asarray(points, float)
    out = []
    for i, (r, z) in enumerate(pts):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        tangent = (b - a) / max(np.linalg.norm(b - a), 1e-12)
        normal = np.array([-tangent[1], tangent[0]])
        p = np.array([r, z]) + thickness * normal
        out.append((max(p[0], 0.0) if r > 0 else 0.0, p[1]))
    return out


def revolve(profile, segments: int = SEGMENTS):
    """Vertices, triangles and UVs (u around, v along the profile) of a closed profile turned about z."""
    profile = np.asarray(profile, float)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    v_coord = length / length[-1]
    verts, uvs, faces = [], [], []
    rows = []
    for i, (r, z) in enumerate(profile):
        row = []
        for j in range(segments + 1):
            a = 2 * math.pi * j / segments
            row.append(len(verts))
            verts.append((r * math.cos(a), r * math.sin(a), z))
            uvs.append((j / segments, v_coord[i]))
        rows.append(row)
    for i in range(len(profile) - 1):
        for j in range(segments):
            a, b, c, d = rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]
            if profile[i][0] > 1e-9:
                faces.append((a, b, c))
            if profile[i + 1][0] > 1e-9:
                faces.append((a, c, d))
    return np.asarray(verts), np.asarray(faces), np.asarray(uvs)


def bowl_surface(kind, rim_d, depth, base_d):
    """The bowl as one closed sheet: outside up, over the rolled rim, inside down."""
    outer = outer_profile(kind, rim_d, depth, base_d)
    rim = outer[-1]
    inner = _offset_inward(outer[:-10], WALL)
    profile = outer + [rim] + list(reversed(inner))[1:]
    profile = [
        p
        for k, p in enumerate(profile)
        if k == 0 or np.hypot(p[0] - profile[k - 1][0], p[1] - profile[k - 1][1]) > 1e-7
    ]
    if profile[-1][0] > 0:
        profile.append((0.0, profile[-1][1]))
    return revolve(profile), outer


def _radius_at(outer, z):
    """The outside radius of the wall at height z."""
    for (r0, z0), (r1, z1) in zip(outer, outer[1:]):
        if z0 <= z <= z1 and z1 > z0:
            return r0 + (r1 - r0) * (z - z0) / (z1 - z0)
    return outer[-1][0]


def handle_path(outer, rim_d, depth, overall, wire):
    """Centre line of the wire loop: from one rivet out along +x, round the loop end, back to the other rivet."""
    z_rivet = 0.72 * depth
    r_rivet = _radius_at(outer, z_rivet) + wire
    spread = math.radians(32)
    end_x = overall - rim_d / 2 - wire
    half_gap = 0.17 * rim_d
    loop_r = half_gap
    rise = math.tan(math.radians(12))
    pts = []
    start = np.array([r_rivet * math.cos(spread), r_rivet * math.sin(spread), z_rivet])
    knee_x = rim_d / 2 + 0.012
    for t in np.linspace(0, 1, 12):
        x = start[0] + (knee_x - start[0]) * t
        y = start[1] + (half_gap - start[1]) * (3 * t**2 - 2 * t**3)
        pts.append((x, y, z_rivet + (x - start[0]) * rise))
    for x in np.linspace(knee_x, end_x - loop_r, 14)[1:]:
        pts.append((x, half_gap, z_rivet + (x - start[0]) * rise))
    cx = end_x - loop_r
    for a in np.linspace(math.pi / 2, -math.pi / 2, 21)[1:-1]:
        x = cx + loop_r * math.cos(a)
        pts.append((x, loop_r * math.sin(a), z_rivet + (x - start[0]) * rise))
    mirrored = [(x, -y, z) for x, y, z in reversed(pts)]
    return np.asarray(pts + mirrored), start


def sweep_tube(path, radius, sides: int = 14):
    """A closed-ended tube of ``radius`` along ``path`` (parallel-transport frames); vertices, faces, UVs."""
    path = np.asarray(path, float)
    tangents = np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    normal = np.cross(tangents[0], [0.0, 0.0, 1.0])
    if np.linalg.norm(normal) < 1e-6:
        normal = np.cross(tangents[0], [1.0, 0.0, 0.0])
    normal /= np.linalg.norm(normal)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    verts, uvs, faces, rings = [], [], [], []
    for i, (p, t) in enumerate(zip(path, tangents)):
        normal = normal - np.dot(normal, t) * t
        normal /= np.linalg.norm(normal)
        binormal = np.cross(t, normal)
        ring = []
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides
            ring.append(len(verts))
            verts.append(p + radius * (math.cos(a) * normal + math.sin(a) * binormal))
            uvs.append((length[i] / length[-1] * 8 % 1.0, k / sides))
        rings.append(ring)
    for i in range(len(path) - 1):
        for k in range(sides):
            a, b, c, d = rings[i][k], rings[i][k + 1], rings[i + 1][k + 1], rings[i + 1][k]
            faces += [(a, b, c), (a, c, d)]
    for end, flip in ((0, True), (len(path) - 1, False)):
        centre = len(verts)
        verts.append(path[end])
        uvs.append((0.5, 0.5))
        for k in range(sides):
            a, b = rings[end][k], rings[end][k + 1]
            faces.append((centre, b, a) if flip else (centre, a, b))
    return np.asarray(verts), np.asarray(faces), np.asarray(uvs)


def rivet(centre, outward, radius=0.0042, height=0.0022, sides=20):
    """A domed rivet head on the wall, pointing ``outward``."""
    outward = np.asarray(outward, float) / np.linalg.norm(outward)
    u = np.cross(outward, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    w = np.cross(outward, u)
    verts, uvs, faces = [np.asarray(centre) - 0.0005 * outward], [(0.5, 0.5)], []
    rings = []
    for level, (r, h) in enumerate(((radius, 0.0), (radius * 0.85, height * 0.6), (radius * 0.45, height))):
        ring = []
        for k in range(sides):
            a = 2 * math.pi * k / sides
            ring.append(len(verts))
            verts.append(np.asarray(centre) + h * outward + r * (math.cos(a) * u + math.sin(a) * w))
            uvs.append((k / sides, level / 3))
        rings.append(ring)
    top = len(verts)
    verts.append(np.asarray(centre) + height * 1.05 * outward)
    uvs.append((0.5, 1.0))
    for k in range(sides):
        k2 = (k + 1) % sides
        faces.append((0, rings[0][k2], rings[0][k]))
        for lo, hi in ((rings[0], rings[1]), (rings[1], rings[2])):
            faces += [(lo[k], lo[k2], hi[k2]), (lo[k], hi[k2], hi[k])]
        faces.append((rings[2][k], rings[2][k2], top))
    return np.asarray(verts), np.asarray(faces), np.asarray(uvs)


def wall_boxes(outer, rings: int):
    """Collision boxes along the outside wall: ``rings`` bands of WALL_BOXES boxes, their outer faces on the wall."""
    pts = np.asarray(outer[:-6], float)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    start = np.searchsorted(pts[:, 0], pts[:, 0].max() * 0.0)
    base_end = next(i for i, (r, z) in enumerate(pts) if z > 1e-4) - 1
    marks = np.linspace(length[base_end], length[-1], rings + 1)
    boxes = []
    for a_s, b_s in zip(marks, marks[1:]):
        a = np.array([np.interp(a_s, length, pts[:, 0]), np.interp(a_s, length, pts[:, 1])])
        b = np.array([np.interp(b_s, length, pts[:, 0]), np.interp(b_s, length, pts[:, 1])])
        mid, seg = (a + b) / 2, b - a
        along = np.linalg.norm(seg)
        tangent = seg / along
        inward = np.array([-tangent[1], tangent[0]])
        centre_rz = mid + inward * COLLISION_WALL / 2
        r = centre_rz[0]
        width = 2 * math.pi * max(r, 1e-3) / WALL_BOXES * 1.12
        for k in range(WALL_BOXES):
            phi = 2 * math.pi * (k + 0.5) / WALL_BOXES
            radial = np.array([math.cos(phi), math.sin(phi), 0.0])
            tang = np.array([-math.sin(phi), math.cos(phi), 0.0])
            z_axis = tangent[0] * radial + np.array([0, 0, tangent[1]])
            x_axis = np.cross(tang, z_axis)
            rotation = np.column_stack((x_axis, tang, z_axis))
            pos = r * radial + np.array([0, 0, centre_rz[1]])
            boxes.append((pos, rotation, (COLLISION_WALL / 2, width / 2, along / 2 + 0.0008)))
    _ = start
    return boxes


def _quat(rotation):
    import mujoco

    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rotation, float).ravel())
    return q


def brushed_texture(path: Path, size: int = 512, seed: int = 0):
    """Brushed steel: fine streaks along u (around the bowl, along the wire), a soft sheen."""
    rng = np.random.default_rng(seed)
    streak = rng.normal(0, 1, size)
    streak = np.convolve(streak, np.ones(3) / 3, mode="same")
    fine = rng.normal(0, 1, (size, size)) * 0.25
    tone = 0.80 + 0.035 * streak[:, None] + 0.012 * fine
    tone = np.clip(tone, 0, 1)
    rgb = np.stack([tone * 0.985, tone * 0.99, tone], axis=-1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)


def write_obj(path, verts, faces, uvs):
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in uvs]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


def _interior(kind, rim_d, depth, base_d, centre) -> dict:
    """The inside surface as a cone: floor height and radius, rim height and radius (model frame, metres)."""
    bead = 0.0016 * rim_d / 0.13 + 0.0008
    return dict(
        floor_z=round(WALL - float(centre[2]), 5),
        top_z=round(depth - bead - float(centre[2]), 5),
        floor_r=round(base_d / 2 - WALL - (0.004 if kind != "handle" else 0.002), 5),
        top_r=round(rim_d / 2 - bead - WALL, 5),
    )


def build(instance: str, kind, rim_d, depth, base_d, overall, mass):
    folder = OUT / instance
    (folder / "visual").mkdir(parents=True, exist_ok=True)
    (bv, bf, buv), outer = bowl_surface(kind, rim_d, depth, base_d)
    parts = [(bv, bf, buv)]
    capsules = []
    wire = 0.0024 * rim_d / 0.13
    if kind == "handle":
        path, start = handle_path(outer, rim_d, depth, overall, wire)
        parts.append(sweep_tube(path, wire))
        for p in (path[0], path[-1]):
            outward = np.array([p[0], p[1], 0.0])
            r = _radius_at(outer, p[2])
            parts.append(rivet(np.array([*(outward[:2] / np.linalg.norm(outward[:2]) * r), p[2]]), outward))
        step = max(len(path) // 16, 1)
        nodes = path[::step]
        if not np.allclose(nodes[-1], path[-1]):
            nodes = np.vstack([nodes, path[-1]])
        capsules = [(a, b, wire * 1.15) for a, b in zip(nodes, nodes[1:])]
    verts = np.concatenate([p[0] for p in parts])
    offset = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    faces = np.concatenate([p[1] + o for p, o in zip(parts, offset)])
    uvs = np.concatenate([p[2] for p in parts])
    lo, hi = verts.min(0), verts.max(0)
    centre = (lo + hi) / 2
    write_obj(folder / "visual" / "bowl.obj", verts - centre, faces, uvs)
    brushed_texture(folder / "visual" / "brushed.png", seed=len(instance))
    root = ET.Element("mujoco", model=f"sauce_bowl_{instance}")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="2d", name="brushed", file="visual/brushed.png")
    ET.SubElement(asset, "material", name="steel", texture="brushed", **STEEL)
    ET.SubElement(asset, "mesh", name="bowl", file="visual/bowl.obj", inertia="shell")
    default = ET.SubElement(root, "default")
    region = ET.SubElement(default, "default", {"class": "region"})
    ET.SubElement(region, "geom", group="1", conaffinity="0", contype="0", rgba="0 1 0 0")
    collision = ET.SubElement(default, "default", {"class": "collision"})
    ET.SubElement(collision, "geom", group="0", rgba="0.5 0 0 0.5", density="1000.0")
    body = ET.SubElement(ET.SubElement(ET.SubElement(root, "worldbody"), "body"), "body", name="object")
    ET.SubElement(
        body, "geom", type="mesh", mesh="bowl", material="steel", contype="0", conaffinity="0", group="1", density="0"
    )
    half = (hi - lo) / 2
    ET.SubElement(
        body,
        "geom",
        {"class": "region"},
        name="reg_bbox",
        type="box",
        pos="0 0 0",
        size=" ".join(f"{h:.5f}" for h in half),
    )
    fmt = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
    base_r = base_d / 2 * 0.98
    ET.SubElement(
        body,
        "geom",
        {"class": "collision"},
        type="cylinder",
        size=f"{base_r:.5f} 0.0015",
        pos=fmt(np.array([0, 0, 0.0015]) - centre),
    )
    for pos, rotation, size in wall_boxes(outer, rings=2 if kind == "handle" else 3):
        ET.SubElement(
            body,
            "geom",
            {"class": "collision"},
            type="box",
            size=fmt(size),
            pos=fmt(pos - centre),
            quat=fmt(_quat(rotation)),
        )
    for a, b, r in capsules:
        ET.SubElement(
            body,
            "geom",
            {"class": "collision"},
            type="capsule",
            size=f"{r:.5f}",
            fromto=fmt(np.r_[a - centre, b - centre]),
        )
    ET.indent(root, space="  ")
    (folder / "model.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")
    meta = dict(
        id=f"custom/sauce_bowl/{instance}",
        names=(
            ["shallow sauce dish", "dip dish", "stainless steel saucer"]
            if kind == "shallow"
            else ["sauce bowl" + (" with handle" if kind == "handle" else ""), "dip bowl", "stainless steel bowl"]
        ),
        kind=kind,
        rim_diameter_m=rim_d,
        depth_m=depth,
        base_diameter_m=base_d,
        length_with_handle_m=overall,
        mass=mass,
        size_m=[round(float(v), 4) for v in hi - lo],
        interior=_interior(kind, rim_d, depth, base_d, centre),
        made_by="scripts/tools/make_sauce_bowls.py",
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    return folder


def main():
    for instance, spec in BOWLS.items():
        print("wrote", build(instance, *spec).relative_to(REPO_DIR))


if __name__ == "__main__":
    main()
