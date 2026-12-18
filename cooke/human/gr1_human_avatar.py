"""Textured human avatar for GR1 in the Viser browser viewer.

The avatar is the CC0 MakeHuman body, eyes, garments, and hair that
``scripts/tools/build_gr1_human_avatar.py`` packs into ``assets/fourier/gr1_human_avatar``.
Its vertices are skinned to GR1 bodies, but Viser 1.1 cannot texture a skinned
mesh, so each piece is cut into rigid parts by dominant bone. Every part is
uploaded once as a textured GLB under the viewer's per-body frame, and the pose
updates the viewer already publishes move it with the robot, including the
mobile base. Shoulders and elbows are cut where the skin weights hand over and
each side is closed by a cap and a textured ball under the skin, so bending them
neither opens the limb nor swings shared triangles out as flaps. Other joints use optional overlap rings, which duplicate
the triangles on either side of the joint into both parts to hide gaps.

Frames: bundle vertices are in the GR1 ``base`` frame at the bind pose (every
GR1 joint at zero). Parts are re-expressed in their body's local frame using the
runtime model, so the bundle works with any base placement or added tools.
Quaternions follow MuJoCo's ``(w, x, y, z)`` order throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np

from cooke.utils.path_utils import ASSET_PATH

DEFAULT_AVATAR_DIR = Path(ASSET_PATH) / "fourier" / "gr1_human_avatar"
BUNDLE_FILE = "avatar.npz"
DEX_BUNDLE_FILE = "avatar_dex.npz"
DEX_PALM_BODY = "lh_palm"
PIECES = ("body", "eyes", "upper", "lower", "footwear", "hair")
GRIPPER_BONE_BODIES = {"left": "left_eef", "right": "right_eef"}
GR1_ROOT_BODY = "base"
BALL_JOINTS = ("l_upper_arm_pitch", "r_upper_arm_pitch", "l_lower_arm_pitch", "r_lower_arm_pitch")
SHADOW_PREFIXES = ("lh_", "rh_")
BALL_SMALL = 0.015
BALL_SECTION_PERCENTILE = 10
BALL_SCALE = 0.95
BALL_CHILD_SCALE = 0.97
BALL_UV_SPREAD = 0.06
ROUGHNESS = {"body": 0.6, "eyes": 0.25, "upper": 0.9, "lower": 0.9, "footwear": 0.7, "hair": 0.8}
VISER_ENVIRONMENTS = (
    "apartment",
    "city",
    "dawn",
    "forest",
    "lobby",
    "night",
    "park",
    "studio",
    "sunset",
    "warehouse",
)


@dataclass
class AvatarPiece:
    """One textured surface of the bundle, skinned to GR1 bone tokens."""

    name: str
    vertices: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    bone_names: list[str]
    bone_index: np.ndarray
    bone_weight: np.ndarray
    texture: Path
    double_sided: bool
    normal: Path | None = None
    alpha_mask: bool = False


def has_dex_hands(directory: Path | str, model: mujoco.MjModel | None = None) -> bool:
    """Whether the bundle can skin dexterous fingers (and, given a model, whether that model has them)."""
    if model is not None and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, DEX_PALM_BODY) < 0:
        return False
    return (Path(directory) / DEX_BUNDLE_FILE).is_file()


def load_avatar_bundle(
    directory: Path | str = DEFAULT_AVATAR_DIR, bundle_file: str = BUNDLE_FILE
) -> dict[str, AvatarPiece]:
    """Read a packed avatar; see scripts/tools/build_gr1_human_avatar.py and build_rocketbox_avatar.py for the layout.

    Every ``<piece>_vertices`` key defines a piece; ``<piece>_normal`` and ``<piece>_alpha_mask`` are optional.
    """
    directory = Path(directory)
    bundle_path = directory / bundle_file
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Human avatar bundle not found: {bundle_path}. Build it with scripts/tools/build_gr1_human_avatar.py"
        )
    pieces = {}
    with np.load(bundle_path) as bundle:
        names = [key[: -len("_vertices")] for key in bundle.files if key.endswith("_vertices")]
        for name in sorted(names, key=lambda n: (PIECES.index(n) if n in PIECES else len(PIECES), n)):
            texture = directory / "textures" / str(bundle[f"{name}_texture"])
            if not texture.is_file():
                raise FileNotFoundError(f"Human avatar texture missing: {texture}")
            normal = directory / "textures" / str(bundle[f"{name}_normal"]) if f"{name}_normal" in bundle else None
            pieces[name] = AvatarPiece(
                name=name,
                vertices=np.asarray(bundle[f"{name}_vertices"], dtype=np.float64),
                uv=np.asarray(bundle[f"{name}_uv"], dtype=np.float64),
                faces=np.asarray(bundle[f"{name}_faces"], dtype=np.int64),
                bone_names=[str(b) for b in bundle[f"{name}_bone_names"]],
                bone_index=np.asarray(bundle[f"{name}_bone_index"], dtype=np.int64),
                bone_weight=np.asarray(bundle[f"{name}_bone_weight"], dtype=np.float64),
                texture=texture,
                double_sided=bool(bundle[f"{name}_double_sided"]),
                normal=normal if normal is None or normal.is_file() else None,
                alpha_mask=bool(bundle[f"{name}_alpha_mask"]) if f"{name}_alpha_mask" in bundle else False,
            )
    if not pieces:
        raise ValueError(f"Human avatar bundle has no pieces: {bundle_path}")
    return pieces


def resolve_bone(token: str, model: mujoco.MjModel) -> str:
    """Map a bundle bone token to a body name that exists in ``model``."""
    if token.startswith("robot:"):
        name = token.split(":", 1)[1]
    elif token.startswith("gripper:"):
        _, side, _ = token.split(":", 2)
        if side not in GRIPPER_BONE_BODIES:
            raise ValueError(f"Unknown hand side in avatar bone token: {token}")
        name = GRIPPER_BONE_BODIES[side]
    else:
        name = token
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
        raise ValueError(f"Avatar bone {token!r} needs body {name!r}, which the MuJoCo model does not define")
    return name


def split_rigid_parts(
    piece: AvatarPiece,
    body_of_bone: Iterable[str],
    overlap: int = 1,
    no_overlap: Iterable[str] = (),
    pivots: dict[tuple[str, str], np.ndarray] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Cut a skinned piece into rigid parts, one per body, by dominant blend weight.

    Each triangle goes to the body with the largest summed weight over its three
    corners. ``overlap`` then grows every part by that many rings of neighboring
    triangles across its boundary, duplicating them so joints stay covered when
    the rigid parts rotate apart. Triangles of ``no_overlap`` bodies are never
    duplicated, in either direction: on a low-poly finger one ring is a whole
    phalanx, which would stick out straight as soon as the joint bends. A
    triangle of such a part that reaches onto a neighboring body would swing
    out as a shard instead, so that corner is moved to ``pivots[(part body,
    corner body)]``, the joint between the two, which is fixed in both frames:
    the segment closes as a cone into the joint. Returns
    ``{body: (vertices, uv, faces)}`` with faces re-indexed into the part's own
    vertex arrays.
    """
    if overlap < 0:
        raise ValueError("overlap must be zero or positive")
    body_of_bone = list(body_of_bone)
    if len(body_of_bone) != len(piece.bone_names):
        raise ValueError("body_of_bone must align with the piece's bone names")
    bodies = sorted(set(body_of_bone))
    body_slot = np.array([bodies.index(b) for b in body_of_bone])
    faces = piece.faces
    corner_slot = body_slot[piece.bone_index[faces]]
    corner_weight = piece.bone_weight[faces]
    face_weight = np.zeros((len(faces), len(bodies)))
    np.add.at(
        face_weight,
        (np.broadcast_to(np.arange(len(faces))[:, None, None], corner_slot.shape), corner_slot),
        corner_weight,
    )
    assigned = face_weight.argmax(axis=1)
    no_overlap = set(no_overlap)
    exclusive_slots = [slot for slot, body in enumerate(bodies) if body in no_overlap]
    exclusive = np.isin(assigned, exclusive_slots)
    vertex_body = None
    if exclusive_slots and pivots:
        vertex_weight = np.zeros((len(piece.vertices), len(bodies)))
        rows = np.broadcast_to(np.arange(len(piece.vertices))[:, None], piece.bone_index.shape)
        np.add.at(vertex_weight, (rows, body_slot[piece.bone_index]), piece.bone_weight)
        vertex_body = vertex_weight.argmax(axis=1)

    parts = {}
    for slot, body in enumerate(bodies):
        selected = assigned == slot
        if not selected.any():
            continue
        for _ in range(0 if body in no_overlap else overlap):
            touched = np.unique(faces[selected])
            selected = selected | (np.isin(faces, touched).any(axis=1) & ~exclusive)
        part_faces = faces[selected]
        used, local = np.unique(part_faces, return_inverse=True)
        vertices = piece.vertices[used].copy()
        if vertex_body is not None:
            for row, vertex in enumerate(used):
                pivot = pivots.get((body, bodies[vertex_body[vertex]]))
                if pivot is not None:
                    vertices[row] = pivot
        parts[body] = (vertices, piece.uv[used], local.reshape(-1, 3))
    return parts


def joint_cap(vertices: np.ndarray, uv: np.ndarray, faces: np.ndarray, rings: int = 5, segments: int = 8):
    """Append a skin-coloured ball at a part's origin (its joint), just inside the limb there.

    Rigid finger segments open a gap on the outside of a bent joint; a ball on the child segment closes it like a
    knuckle. Every corner of the ball shares the UV of the nearest skin vertex, so it takes that texel's colour.
    """
    distance = np.linalg.norm(vertices, axis=1)
    skin = distance > 1e-6
    if not skin.any():
        return vertices, uv, faces
    nearest = np.flatnonzero(skin)[np.argsort(distance[skin])[:2]]
    radius = 0.95 * float(distance[nearest].mean())
    polar = np.linspace(0.0, np.pi, rings + 1)[1:-1]
    around = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    ball = [[0.0, 0.0, radius]]
    ball += [
        [radius * np.sin(t) * np.cos(a), radius * np.sin(t) * np.sin(a), radius * np.cos(t)]
        for t in polar
        for a in around
    ]
    ball += [[0.0, 0.0, -radius]]
    ring = lambda r, k: 1 + r * segments + k % segments
    last = len(ball) - 1
    triangles = [[0, ring(0, k), ring(0, k + 1)] for k in range(segments)]
    for r in range(len(polar) - 1):
        for k in range(segments):
            triangles += [
                [ring(r, k), ring(r + 1, k), ring(r + 1, k + 1)],
                [ring(r, k), ring(r + 1, k + 1), ring(r, k + 1)],
            ]
    triangles += [[last, ring(len(polar) - 1, k + 1), ring(len(polar) - 1, k)] for k in range(segments)]
    return (
        np.vstack([vertices, np.array(ball)]),
        np.vstack([uv, np.repeat(uv[nearest[:1]], len(ball), axis=0)]),
        np.vstack([faces, np.array(triangles) + len(vertices)]),
    )


def crop_texture(image, uv: np.ndarray, margin: int = 2):
    """Crop an atlas to the box a part uses and remap its UVs into the crop.

    UVs use the OBJ convention (v = 0 at the bottom row). Cropping keeps the
    browser payload proportional to the visible skin instead of shipping the
    whole atlas once per body part.
    """
    width, height = image.size
    u0 = int(np.clip(np.floor(uv[:, 0].min() * width) - margin, 0, width - 1))
    u1 = int(np.clip(np.ceil(uv[:, 0].max() * width) + margin, u0 + 1, width))
    y0 = int(np.clip(np.floor((1.0 - uv[:, 1].max()) * height) - margin, 0, height - 1))
    y1 = int(np.clip(np.ceil((1.0 - uv[:, 1].min()) * height) + margin, y0 + 1, height))
    crop = image.crop((u0, y0, u1, y1))
    remapped = np.empty_like(uv)
    remapped[:, 0] = (uv[:, 0] * width - u0) / (u1 - u0)
    remapped[:, 1] = (uv[:, 1] * height - (height - y1)) / (y1 - y0)
    return crop, remapped


def bind_body_poses(model: mujoco.MjModel) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Body poses relative to GR1's root at the bind pose (all hinge and slide joints at zero)."""
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            data.qpos[model.jnt_qposadr[joint_id]] = 0.0
    mujoco.mj_kinematics(model, data)
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GR1_ROOT_BODY)
    if root < 0:
        raise ValueError(f"The MuJoCo model has no GR1 root body named {GR1_ROOT_BODY!r}")
    root_rotation = data.xmat[root].reshape(3, 3)
    root_position = data.xpos[root]
    poses = {}
    for body_id in range(model.nbody):
        rotation = root_rotation.T @ data.xmat[body_id].reshape(3, 3)
        position = root_rotation.T @ (data.xpos[body_id] - root_position)
        poses[body_id] = position, rotation
    return poses


@lru_cache(maxsize=8)
def body_bounds(model, assets):
    """Body-local skin envelopes for stance clearance, excluding arms and hands.

    Reuse the avatar's rigid-part assignment without loading textures or GLBs.
    The small GR1 collision primitives do not enclose the visible human pelvis.
    """
    from scipy.spatial import ConvexHull

    poses = bind_body_poses(model)
    bounds = {}
    for piece in load_avatar_bundle(assets).values():
        names = [resolve_bone(token, model) for token in piece.bone_names]
        for name, (vertices, _, _) in split_rigid_parts(piece, names).items():
            if not any(token in name for token in ("whole_body", "torso_", "head_", "thigh_", "shank_", "foot_")):
                continue
            bid = model.body(name).id
            position, rotation = poses[bid]
            bounds.setdefault(bid, []).append((vertices - position) @ rotation)
    ids = np.array(sorted(bounds), dtype=int)
    hulls = []
    for bid in ids:
        hull = ConvexHull(np.concatenate(bounds[bid]))
        triangles = hull.points[hull.simplices]
        edges = (triangles - np.roll(triangles, 1, axis=1)).reshape(-1, 3)
        edges /= np.linalg.norm(edges, axis=1, keepdims=True)
        hulls.append((hull.points[hull.vertices], np.unique(hull.equations[:, :3], axis=0), edges))
    return ids, hulls


def body_fixture_gaps(bounds, positions, rotations, low, high, margin=0.005):
    """Convex skin / fixture-box separation in metres; negative means overlap.

    All inputs share a frame. AABB broad phase precedes the separating-axis
    test, so a lifted knee's enclosing box cannot reject a clear lateral step.
    """
    ids, hulls = bounds
    gaps = np.full((len(ids), len(low)), np.inf)
    for i, (vertices, normals, edges) in enumerate(hulls):
        R = rotations[i]
        points = vertices @ R.T + positions[i]
        broad = np.maximum(low - points.max(0), points.min(0) - high).max(axis=1)
        near = np.flatnonzero(broad < margin)
        gaps[i] = broad
        if not len(near):
            continue
        crossed = np.cross((edges @ R.T)[:, None], np.eye(3)[None]).reshape(-1, 3)
        length = np.linalg.norm(crossed, axis=1)
        crossed = crossed[length > 1e-8] / length[length > 1e-8, None]
        axes = np.concatenate((np.eye(3), normals @ R.T, crossed))
        axes = np.unique(np.round(axes, 8), axis=0)
        projected = points @ axes.T
        centres = (low[near] + high[near]) / 2 @ axes.T
        half = (high[near] - low[near]) / 2 @ np.abs(axes).T
        gaps[i, near] = np.maximum(centres - half - projected.max(0), projected.min(0) - centres - half).max(1)
    return gaps


def descendant_body_ids(model: mujoco.MjModel, root: int) -> set[int]:
    """The body and everything attached below it."""
    ids = set()
    for body_id in range(model.nbody):
        ancestor = body_id
        while ancestor > 0 and ancestor != root:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor == root:
            ids.add(body_id)
    return ids


def _dominant_bodies(piece: AvatarPiece, body_of_bone: list[str]) -> np.ndarray:
    """The body with the largest summed blend weight, per vertex."""
    bodies = sorted(set(body_of_bone))
    slot = np.array([bodies.index(body) for body in body_of_bone])
    weight = np.zeros((len(piece.vertices), len(bodies)))
    rows = np.broadcast_to(np.arange(len(piece.vertices))[:, None], piece.bone_index.shape)
    np.add.at(weight, (rows, slot[piece.bone_index]), piece.bone_weight)
    return np.array(bodies, dtype=object)[weight.argmax(axis=1)]


def _moving_weight(piece: AvatarPiece, body_of_bone: list[str], moving_bodies: list[str]) -> np.ndarray:
    """Per vertex, the blend weight on the moving side of a joint."""
    on_moving = np.isin(np.array(body_of_bone, dtype=object), moving_bodies)
    return (piece.bone_weight * on_moving[piece.bone_index]).sum(axis=1)


def split_along(piece: AvatarPiece, height: np.ndarray):
    """Cut the piece where the per-vertex ``height`` crosses zero, interpolating the crossing inside each face.

    Each side gets its own copy of the new vertices (interpolated UV, blend weights of the corner on that side), so
    the sides no longer share an edge. Returns the cut piece, per vertex whether it is on the positive side, and per
    side the cut edges ``(S, 2)`` wound so that ``(edge, centre)`` triangles close that side's opening.
    """
    vertices, uv, faces = piece.vertices, piece.uv, piece.faces
    positive = height > 0
    crossing = positive[faces].any(axis=1) & ~positive[faces].all(axis=1)
    points, point_uv, source, cache = [], [], [], {}

    def on_cut(a: int, b: int) -> int:
        if (a, b) not in cache:
            t = height[a] / (height[a] - height[b])
            cache[(a, b)] = len(vertices) + len(points)
            points.append(vertices[a] + t * (vertices[b] - vertices[a]))
            point_uv.append(uv[a] + t * (uv[b] - uv[a]))
            source.append(a)
        return cache[(a, b)]

    split, edges = [], {True: [], False: []}
    for face in faces[crossing]:
        side = positive[face]
        a, b, c = np.roll(face, -int(np.flatnonzero(side != (side.sum() >= 2))[0]))
        ab_a, ac_a, ab_b, ac_b = on_cut(a, b), on_cut(a, c), on_cut(b, a), on_cut(c, a)
        split += [[a, ab_a, ac_a], [ab_b, b, c], [ab_b, c, ac_b]]
        edges[bool(positive[a])].append([ac_a, ab_a])
        edges[not positive[a]].append([ab_b, ac_b])
    source = np.concatenate([np.arange(len(vertices)), np.array(source, dtype=np.int64)])
    cut = replace(
        piece,
        vertices=np.vstack([vertices, np.reshape(points, (-1, 3))]),
        uv=np.vstack([uv, np.reshape(point_uv, (-1, 2))]),
        faces=np.vstack([faces[~crossing], np.reshape(np.array(split, dtype=np.int64), (-1, 3))]),
        bone_index=piece.bone_index[source],
        bone_weight=piece.bone_weight[source],
    )
    return cut, positive[source], {k: np.reshape(v, (-1, 2)).astype(np.int64) for k, v in edges.items()}


def uv_sphere(radius: float, rings: int = 12, segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Sphere about the origin with outward-facing triangles: ``(vertices, faces)``."""
    polar = np.linspace(0.0, np.pi, rings + 1)[1:-1]
    around = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    rows = [[0.0, 0.0, 1.0]]
    rows += [[np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)] for t in polar for a in around]
    rows += [[0.0, 0.0, -1.0]]
    ring = lambda r, k: 1 + r * segments + k % segments
    last = len(rows) - 1
    faces = [[0, ring(0, k), ring(0, k + 1)] for k in range(segments)]
    for r in range(len(polar) - 1):
        for k in range(segments):
            faces += [
                [ring(r, k), ring(r + 1, k), ring(r + 1, k + 1)],
                [ring(r, k), ring(r + 1, k + 1), ring(r, k + 1)],
            ]
    faces += [[last, ring(len(polar) - 1, k + 1), ring(len(polar) - 1, k)] for k in range(segments)]
    return radius * np.array(rows), np.array(faces, dtype=np.int64)


def _one_hot(piece: AvatarPiece, rows: np.ndarray, token: int) -> tuple[np.ndarray, np.ndarray]:
    """Blend rows for ``rows`` vertices set fully to bone ``token``."""
    index = np.zeros((len(rows), piece.bone_index.shape[1]), dtype=piece.bone_index.dtype)
    weight = np.zeros((len(rows), piece.bone_weight.shape[1]))
    index[:, 0], weight[:, 0] = token, 1.0
    return index, weight


def distance_to_triangles(point: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Distance from ``point`` to each triangle ``(F, 3, 3)``, including its interior and edges."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, point - a
    normal = np.cross(ab, ac)
    area = np.einsum("ij,ij->i", normal, normal)
    v = np.einsum("ij,ij->i", np.cross(ap, ac), normal) / np.maximum(area, 1e-30)
    w = np.einsum("ij,ij->i", np.cross(ab, ap), normal) / np.maximum(area, 1e-30)
    inside = (v >= 0) & (w >= 0) & (v + w <= 1) & (area > 1e-30)
    plane = np.abs(np.einsum("ij,ij->i", ap, normal)) / np.sqrt(np.maximum(area, 1e-30))

    def segment(p0, p1):
        step = p1 - p0
        t = np.clip(
            np.einsum("ij,ij->i", point - p0, step) / np.maximum(np.einsum("ij,ij->i", step, step), 1e-30), 0, 1
        )
        return np.linalg.norm(point - (p0 + t[:, None] * step), axis=1)

    edges = np.minimum(np.minimum(segment(a, b), segment(b, c)), segment(c, a))
    return np.where(inside, plane, edges)


def _textured_ball(center: np.ndarray, radius: float, points: np.ndarray, point_uv: np.ndarray):
    """A ball whose corners take the UV of the nearest surface point: ``(vertices, uv, faces)``."""
    vertices, faces = uv_sphere(radius, *((6, 10) if radius < BALL_SMALL else (10, 20)))
    vertices = vertices + center
    uv = point_uv[np.linalg.norm(vertices[:, None] - points[None], axis=2).argmin(axis=1)]
    corners = uv[faces]
    smeared = np.flatnonzero(np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2).max(axis=1) > BALL_UV_SPREAD)
    extra = faces[smeared].ravel()
    faces[smeared] = len(vertices) + np.arange(len(extra)).reshape(-1, 3)
    return (
        np.vstack([vertices, vertices[extra]]),
        np.vstack([uv, np.repeat(uv[extra[::3]], 3, axis=0)]),
        faces,
    )


def _cap(piece: AvatarPiece, edges: np.ndarray, center: np.ndarray):
    """Fan the opening's edges to ``center``; each slice takes its rim texel: ``(vertices, uv, faces)``."""
    vertices = np.concatenate([piece.vertices[edges], np.broadcast_to(center, (len(edges), 1, 3))], axis=1).reshape(
        -1, 3
    )
    uv = np.repeat(piece.uv[edges[:, 0]], 3, axis=0)
    return vertices, uv, np.arange(len(vertices)).reshape(-1, 3)


def _append(piece: AvatarPiece, vertices, uv, faces, token: int) -> AvatarPiece:
    """Add geometry riding fully on bone ``token``."""
    bone_index, bone_weight = _one_hot(piece, np.arange(len(vertices)), token)
    return replace(
        piece,
        vertices=np.vstack([piece.vertices, vertices]),
        uv=np.vstack([piece.uv, uv]),
        faces=np.vstack([piece.faces, faces + len(piece.vertices)]),
        bone_index=np.vstack([piece.bone_index, bone_index]),
        bone_weight=np.vstack([piece.bone_weight, bone_weight]),
    )


def cut_ball_joints(
    pieces: dict[str, AvatarPiece],
    model: mujoco.MjModel,
    joints: Iterable[str] | None = None,
) -> dict[str, AvatarPiece]:
    """Cut each joint's seam where the skin weights hand over and close both sides with a cap and an inner ball.

    ``joints`` defaults to the shoulders, the elbows and every Shadow finger joint the model has. The cut follows the
    line where the moving side's blend weight crosses one half, interpolated inside each face, so it is a closed
    loop around the limb and the surface is kept as it is. Vertices on a side but weighted most to a body of the
    other join the part next to the joint on their side.
    Each side ends in a flat cap and a ball slightly narrower than the cut, textured from the surface around it:
    hidden under the skin at rest, it fills the gap a bent joint opens.
    """
    pieces = dict(pieces)
    skin_triangles = np.concatenate([piece.vertices[piece.faces] for piece in pieces.values() if not piece.alpha_mask])
    if joints is None:
        joints = BALL_JOINTS + tuple(
            model.body(i).name
            for i in range(model.nbody)
            if model.body(i).name.startswith(SHADOW_PREFIXES)
            and model.body(model.body_parentid[i]).name.startswith(SHADOW_PREFIXES)
        )
    for root in joints:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root) < 0:
            continue
        moving_bodies = [model.body(i).name for i in descendant_body_ids(model, model.body(root).id)]
        bodies = {name: [resolve_bone(token, model) for token in piece.bone_names] for name, piece in pieces.items()}
        ring = []
        for name, piece in pieces.items():
            side = _moving_weight(piece, bodies[name], moving_bodies)[piece.faces] > 0.5
            ring.append(piece.vertices[np.unique(piece.faces[side.any(axis=1) & ~side.all(axis=1)])])
        ring = np.vstack(ring)
        if not len(ring):
            continue
        center = ring.mean(axis=0)
        openings, section = {}, None
        tokens = {}
        for name, piece in pieces.items():
            body_of_bone = bodies[name]
            weight = _moving_weight(piece, body_of_bone, moving_bodies)
            side = weight[piece.faces] > 0.5
            if not (side.any(axis=1) & ~side.all(axis=1)).any():
                continue
            piece, moving, edges = split_along(piece, _moving_weight(piece, body_of_bone, moving_bodies) - 0.5)
            dominant = _dominant_bodies(piece, body_of_bone)
            dominant_moving = np.isin(dominant, moving_bodies)
            rim = np.unique(np.vstack(list(edges.values())))
            token = {}
            for is_moving, opening in edges.items():
                candidates = np.unique(opening)
                candidates = candidates[dominant_moving[candidates] == is_moving]
                if len(candidates):
                    names, counts = np.unique(dominant[candidates].astype(str), return_counts=True)
                    token[is_moving] = body_of_bone.index(names[counts.argmax()])
            if len(token) < 2:
                continue
            bone_index, bone_weight = piece.bone_index.copy(), piece.bone_weight.copy()
            for is_moving, bone in token.items():
                stray = np.flatnonzero((moving == is_moving) & (dominant_moving != is_moving))
                bone_index[stray], bone_weight[stray] = _one_hot(piece, stray, bone)
            pieces[name] = replace(piece, bone_index=bone_index, bone_weight=bone_weight)
            openings[name], tokens[name] = edges, token
            distance = float(np.linalg.norm(piece.vertices[rim] - center, axis=1).mean())
            if not piece.alpha_mask and (section is None or distance > section[0]):
                close = np.linalg.norm(piece.vertices - center, axis=1) < 1.5 * distance
                section = (distance, name, piece.vertices[rim], piece.vertices[close], piece.uv[close])
        if section is None:
            continue
        _, ball_piece, rim, points, point_uv = section
        middle = rim.mean(axis=0)
        skin = distance_to_triangles(middle, skin_triangles).min()
        ball = BALL_SCALE * min(np.percentile(np.linalg.norm(rim - middle, axis=1), BALL_SECTION_PERCENTILE), skin)
        for name, edges in openings.items():
            for is_moving, opening in edges.items():
                if len(opening):
                    pieces[name] = _append(pieces[name], *_cap(pieces[name], opening, middle), tokens[name][is_moving])
        for is_moving, scale in ((False, 1.0), (True, BALL_CHILD_SCALE)):
            ball_mesh = _textured_ball(middle, scale * ball, points, point_uv)
            pieces[ball_piece] = _append(pieces[ball_piece], *ball_mesh, tokens[ball_piece][is_moving])
    return pieces


def skinned_render_model(
    model: mujoco.MjModel,
    xml_path: Path | str | None,
    assets: Path | str = DEFAULT_AVATAR_DIR,
    texture_size: int = 1024,
    *,
    second: mujoco.MjModel | None = None,
    spec: mujoco.MjSpec | None = None,
) -> mujoco.MjModel:
    """A copy of the scene for MuJoCo's own renderer that wears the avatar as **skinned** meshes.

    :meth:`Gr1HumanAvatar.render_model` cuts every piece into rigid parts (Viser cannot texture a skinned mesh), so a
    bent waist opens a jagged seam round the sweater and the shoulders show their filler balls. MuJoCo's renderer
    blends skins itself (``<skin>``: linear blend skinning on the bundle's own bone weights), so here every piece is
    one deforming textured surface, bound to the GR1 bodies at the bind pose (all joints zero), the dexterous fingers
    included when the model has Shadow hands and the bundle is skinned to them. No body, joint or geom is added
    (skins are visual only), so every state array of ``model`` applies unchanged; GR1's own geoms are hidden.

    AvatarView.sync / WristSkinCorrection.update uses stored canonical wrist metadata to preserve wrist volume.
    Direct native renderer calls must invoke that update helper explicitly after kinematics.

    ``second``: a two-person scene (two_human): the second person's own view of it, where he is the canonical GR1 and
    body ids equal ``model``'s (his bodies are ``model``'s ``other__*``), as the rigid pair render models take it; he
    wears the avatar too. ``spec``: the scene already loaded (e.g. from a recorded XML string) instead of ``xml_path``.
    """
    import tempfile

    spec = spec if spec is not None else mujoco.MjSpec.from_file(str(xml_path))
    with tempfile.TemporaryDirectory() as folder:
        _add_avatar_skins(spec, model, assets, texture_size, Path(folder))
        if second is not None:
            _add_avatar_skins(spec, second, assets, texture_size, Path(folder), "avatar_b_", target=model)
        render = spec.compile()
    if (render.nq, render.nbody, render.nmocap) != (model.nq, model.nbody, model.nmocap):
        raise ValueError("Avatar render model does not match the physics model")
    roots = [render.body(GR1_ROOT_BODY).id]
    if second is not None:
        roots.append(second.body(GR1_ROOT_BODY).id)
    hidden_bodies = set().union(*(descendant_body_ids(render, root) for root in roots))
    hidden = np.isin(render.geom_bodyid, list(hidden_bodies))
    render.geom_rgba[hidden, 3] = 0
    return render


def _add_avatar_skins(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    assets: Path | str,
    texture_size: int,
    folder: Path,
    prefix: str = "avatar_",
    target: mujoco.MjModel | None = None,
) -> None:
    """Add one person's avatar pieces to ``spec`` as skins bound to ``model``'s GR1 bodies. With ``target`` (the model
    ``spec`` compiles to, same body ids) the bodies are named as in ``target`` and the first person's ``avatar_*``
    textures and materials are reused."""
    from PIL import Image

    dex = has_dex_hands(assets, model)
    pieces = load_avatar_bundle(assets, DEX_BUNDLE_FILE if dex else BUNDLE_FILE)
    poses = bind_body_poses(model)
    for name, piece in pieces.items():
        atlas = Image.open(piece.texture)
        faces = piece.faces
        if piece.alpha_mask:
            mask = np.asarray(atlas.convert("RGBA"))[:, :, 3]
            center = piece.uv[faces].mean(axis=1)
            column = np.clip((center[:, 0] * mask.shape[1]).astype(int), 0, mask.shape[1] - 1)
            row = np.clip(((1 - center[:, 1]) * mask.shape[0]).astype(int), 0, mask.shape[0] - 1)
            faces = faces[mask[row, column] > 127]
        used, index = np.unique(faces, return_inverse=True)
        if len(used) < 4:
            continue
        if target is None:
            atlas = atlas.convert("RGB")
            atlas.thumbnail((texture_size, texture_size))
            atlas.save(folder / f"{name}.png")
            spec.add_texture(
                name=f"avatar_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(folder / f"{name}.png")
            )
            material = spec.add_material(name=f"avatar_{name}", specular=0.1, shininess=0.1)
            textures = list(material.textures)
            textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"avatar_{name}"
            material.textures = textures
        vertices, uv = piece.vertices[used], piece.uv[used]
        bone_index, bone_weight = piece.bone_index[used], piece.bone_weight[used]
        body_of_bone = [resolve_bone(token, model) for token in piece.bone_names]
        weights: dict[str, np.ndarray] = {}
        for k in range(bone_index.shape[1]):
            for token in np.unique(bone_index[:, k]):
                rows = (bone_index[:, k] == token) & (bone_weight[:, k] > 0)
                if rows.any():
                    w = weights.setdefault(body_of_bone[token], np.zeros(len(vertices)))
                    w[rows] += bone_weight[rows, k]
        total = sum(weights.values())
        skin = spec.add_skin(name=f"{prefix}{name}", material=f"avatar_{name}", group=1)
        skin.vert = vertices.ravel().tolist()
        skin.texcoord = np.column_stack((uv[:, 0], 1 - uv[:, 1])).ravel().tolist()
        skin.face = index.reshape(-1, 3).ravel().astype(int).tolist()
        bodies, bindpos, bindquat, vertid, vertweight = [], [], [], [], []
        for body, w in weights.items():
            rows = np.flatnonzero(w > 1e-6)
            position, rotation = poses[model.body(body).id]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            bodies.append(body if target is None else target.body(model.body(body).id).name)
            bindpos += position.tolist()
            bindquat += quat.tolist()
            vertid.append(rows.astype(int).tolist())
            vertweight.append((w[rows] / np.maximum(total[rows], 1e-9)).tolist())
        skin.bodyname = bodies
        skin.bindpos = bindpos
        skin.bindquat = bindquat
        skin.vertid = vertid
        skin.vertweight = vertweight
        from cooke.human.avatar_wrist_skin import add_wrist_metadata

        add_wrist_metadata(spec, f"{prefix}{name}", vertices, list(weights), vertid, vertweight)


class Gr1HumanAvatar:
    """Build textured rigid parts for GR1 once, then attach them to any number of viewers."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        assets: Path | str = DEFAULT_AVATAR_DIR,
        hands: str = "human",
        show_robot: bool = False,
        overlap: int = 1,
        texture_size: int = 2048,
        ball_joints: bool = True,
    ) -> None:
        if hands not in ("human", "gripper"):
            raise ValueError("hands must be 'human' or 'gripper'")
        if not 256 <= texture_size <= 4096:
            raise ValueError("texture_size must be between 256 and 4096")
        self.model = model
        self.hands = hands
        self.show_robot = show_robot
        self.dex_hands = hands == "human" and has_dex_hands(assets, model)
        poses = bind_body_poses(model)
        self.pieces = load_avatar_bundle(assets, DEX_BUNDLE_FILE if self.dex_hands else BUNDLE_FILE)
        if ball_joints:
            self.pieces = cut_ball_joints(self.pieces, model)
        hand_bodies = set(GRIPPER_BONE_BODIES.values())

        parts_by_body: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for piece in self.pieces.values():
            body_of_bone = [resolve_bone(token, model) for token in piece.bone_names]
            fingers = [b for b in body_of_bone if b[:3] in ("lh_", "rh_") and not b.endswith("palm")]
            pivots = {}
            for finger in set() if ball_joints else set(fingers):
                ancestor = model.body(finger).parentid[0]
                while ancestor > 0:
                    name = model.body(ancestor).name
                    pivots[(finger, name)] = pivots[(name, finger)] = poses[model.body(finger).id][0]
                    if not name[:3] in ("lh_", "rh_"):
                        break
                    ancestor = model.body(ancestor).parentid[0]
            split = split_rigid_parts(piece, body_of_bone, overlap, fingers, pivots)
            for body, (vertices, uv, faces) in split.items():
                if hands == "gripper" and body in hand_bodies:
                    continue
                position, rotation = poses[model.body(body).id]
                local = (vertices - position) @ rotation
                if not ball_joints and body in fingers and not body.endswith("knuckle"):
                    local, uv, faces = joint_cap(local, uv, faces)
                parts_by_body.setdefault(body, {})[piece.name] = (local, uv, faces)
        self.parts: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
            model.body(body).id: parts for body, parts in parts_by_body.items()
        }
        self.part_glbs: dict[int, bytes] = {
            body_id: self._build_glb(parts, texture_size) for body_id, parts in self.parts.items()
        }
        self.part_bodies = sorted(parts_by_body)

        root = model.body(GR1_ROOT_BODY).id
        self._robot_body_ids = descendant_body_ids(model, root)
        if hands == "gripper":
            for body in hand_bodies:
                self._robot_body_ids -= descendant_body_ids(model, model.body(body).id)
        self._views: list = []
        self._show_avatar = True

    @property
    def hidden_body_ids(self) -> frozenset[int]:
        """GR1 bodies whose own meshes the viewer should start hidden."""
        return frozenset() if self.show_robot else frozenset(self._robot_body_ids)

    def mirror_geoms(self) -> list:
        """The same parts as body-local textured meshes for the Isaac Sim mirror (full atlases, no cropping)."""
        from cooke.runtime.isaac_mirror_viewer import MirrorGeom

        geoms = []
        for body_id, parts in self.parts.items():
            for piece_name, (vertices, uv, faces) in parts.items():
                geoms.append(
                    MirrorGeom(
                        name=f"avatar_{piece_name}_{self.model.body(body_id).name}",
                        body=body_id,
                        vertices=vertices,
                        faces=faces,
                        uv=uv,
                        texture=self.pieces[piece_name].texture,
                        normal=self.pieces[piece_name].normal,
                        alpha_mask=self.pieces[piece_name].alpha_mask,
                    )
                )
        return geoms

    def render_model(self, xml_path: Path | str, texture_size: int = 1024) -> mujoco.MjModel:
        """A copy of the scene for MuJoCo's own renderer (episode RGB) that wears the avatar.

        Only visual, massless geoms, meshes and textures are added, so every state array of the physics model
        (qpos, mocap, ...) applies unchanged. MuJoCo has no cutout alpha: masked pieces keep their opaque faces only.
        """

        import tempfile

        from PIL import Image

        spec = mujoco.MjSpec.from_file(str(xml_path))
        with tempfile.TemporaryDirectory() as folder:
            alpha = {}
            for name, piece in self.pieces.items():
                atlas = Image.open(piece.texture)
                if piece.alpha_mask:
                    alpha[name] = np.asarray(atlas.convert("RGBA"))[:, :, 3]
                atlas = atlas.convert("RGB")
                atlas.thumbnail((texture_size, texture_size))
                atlas.save(Path(folder) / f"{name}.png")
                spec.add_texture(
                    name=f"avatar_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(Path(folder) / f"{name}.png")
                )
                material = spec.add_material(name=f"avatar_{name}", specular=0.1, shininess=0.1)
                textures = list(material.textures)
                textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"avatar_{name}"
                material.textures = textures
            for body_id, parts in self.parts.items():
                body = spec.body(self.model.body(body_id).name)
                for name, (vertices, uv, faces) in parts.items():
                    if name in alpha:
                        mask = alpha[name]
                        center = uv[faces].mean(axis=1)
                        column = np.clip((center[:, 0] * mask.shape[1]).astype(int), 0, mask.shape[1] - 1)
                        row = np.clip(((1 - center[:, 1]) * mask.shape[0]).astype(int), 0, mask.shape[0] - 1)
                        faces = faces[mask[row, column] > 127]
                    if len(faces) == 0:
                        continue
                    used, index = np.unique(faces, return_inverse=True)
                    if len(used) < 4:
                        continue
                    mesh = f"avatar_{name}_{body.name}"
                    spec.add_mesh(
                        name=mesh,
                        uservert=vertices[used].ravel(),
                        userface=index.reshape(-1, 3).ravel(),
                        usertexcoord=np.column_stack((uv[used, 0], 1 - uv[used, 1])).ravel(),
                        inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                    )
                    body.add_geom(
                        name=mesh,
                        type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=mesh,
                        material=f"avatar_{name}",
                        contype=0,
                        conaffinity=0,
                        group=1,
                        mass=0,
                    )
            model = spec.compile()
        if (model.nq, model.nbody, model.nmocap) != (self.model.nq, self.model.nbody, self.model.nmocap):
            raise ValueError("Avatar render model does not match the physics model")
        added = np.array([model.geom(i).name.startswith("avatar_") for i in range(model.ngeom)])
        hidden = np.isin(model.geom_bodyid, list(self.hidden_body_ids)) & ~added
        model.geom_rgba[hidden, 3] = 0
        return model

    def _build_glb(self, parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], texture_size: int) -> bytes:
        import trimesh
        from PIL import Image

        meshes = {}
        for piece_name, (vertices, uv, faces) in parts.items():
            piece = self.pieces[piece_name]
            atlas = Image.open(piece.texture).convert("RGBA" if piece.alpha_mask else "RGB")
            atlas.thumbnail((texture_size, texture_size))
            image, part_uv = crop_texture(atlas, uv)
            if piece.alpha_mask:
                image.format = "PNG"
            else:
                image.format = "JPEG"
            normal = None
            if piece.normal is not None:
                normal_atlas = Image.open(piece.normal).convert("RGB")
                normal_atlas = normal_atlas.resize(atlas.size)
                normal, _ = crop_texture(normal_atlas, uv)
                normal.format = "JPEG"
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=image,
                baseColorFactor=np.array([1.0, 1.0, 1.0, 1.0]),
                metallicFactor=0.0,
                roughnessFactor=ROUGHNESS.get(piece_name, 0.8),
                normalTexture=normal,
                doubleSided=piece.double_sided or piece.alpha_mask,
                alphaMode="MASK" if piece.alpha_mask else None,
                alphaCutoff=0.5 if piece.alpha_mask else None,
            )
            meshes[piece_name] = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                visual=trimesh.visual.texture.TextureVisuals(uv=part_uv, material=material),
                process=False,
            )
        return trimesh.Scene(meshes).export(file_type="glb")

    def attach(self, viewer) -> None:
        """Mount the parts in one ``ViserMujocoViewer``; use as a scene decorator so every camera view gets them."""
        handles = []
        for body_id, glb in self.part_glbs.items():
            frame = viewer.body_frame(body_id)
            handles.append(viewer.server.scene.add_glb(f"{frame.name}/human_avatar", glb, visible=self._show_avatar))
        self._views.append((viewer, handles))
        if not getattr(viewer, "is_camera_view", False):
            self._add_gui(viewer)

    def _add_gui(self, viewer) -> None:
        with viewer.server.gui.add_folder("Human avatar", expand_by_default=False):
            viewer.server.gui.add_markdown(
                f"{len(self.part_glbs)} rigid textured parts follow GR1's bodies "
                f"({'human hands' if self.hands == 'human' else 'robot tools'})."
            )
            show_human = viewer.server.gui.add_checkbox("Show human", initial_value=True)
            show_robot = viewer.server.gui.add_checkbox("Show GR1 meshes", initial_value=self.show_robot)

            @show_human.on_update
            def _(_):
                self.set_avatar_visible(show_human.value)

            @show_robot.on_update
            def _(_):
                self.set_robot_visible(show_robot.value)

    def set_avatar_visible(self, visible: bool) -> None:
        self._show_avatar = visible
        for _, handles in self._views:
            for handle in handles:
                handle.visible = visible

    def set_robot_visible(self, visible: bool) -> None:
        self.show_robot = visible
        for viewer, _ in self._views:
            viewer.set_body_geoms_visible(self._robot_body_ids, visible)
