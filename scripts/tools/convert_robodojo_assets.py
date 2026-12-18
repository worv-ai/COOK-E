"""Convert RoboDojo's object assets (USD/USDZ, HF dataset RoboDojo-Benchmark/RoboDojo) into this repo's object libraries.

Output (``assets/robodojo_objects/``, gitignored), laid out like RoboCasa's Objaverse objects so the kitchen loads them
with the same code (objaverse_objects.prepare_objaverse_object, robocasa_fixtures.prepare_fixture):

- ``objects/<category>/<category>_<n>/``: RoboDojo's Rigid, Clutter and Geometry models, asset id
  ``robodojo/<category>/<category>_<n>`` (``--layout-edit`` library "robodojo"). A Geometry model (a fixed prop in
  RoboDojo: the toast rack, baskets, stands) is also listed as a fixture with the same id.
- ``fixtures/<category>/<category>_<n>/``: RoboDojo's Articulation models (toasters, laptops, buttons, the egg holder)
  with their hinge and slide joints, fixture asset ``robodojo/<category>/<category>_<n>``.

Each folder holds ``model.xml``, ``visual/visual_<k>.obj`` + ``visual/texture_<k>.png`` (one per material),
``collision/collision_<k>.obj`` and ``meta.json`` (the RoboDojo source, its names, mass and friction, sizes).
``<n>`` numbers a category's models across RoboDojo's kinds in the order Rigid, Clutter, Geometry (``cup_0..2`` are
Rigid/cup/00000..00002, ``cup_3..6`` Clutter/cup/00000..00003); ``index.json`` maps every id to its source.

- Frames: metres, z up, the model in RoboDojo's resting orientation (metadata ``active.place.up``) with its origin at
  the centre of its visual bounding box.
- Visual meshes: the visible render meshes (export_layout_assets.usd_parts: GeomSubset materials, UsdPreviewSurface and
  MDL base colours), merged per material, welded and decimated with Blender (UVs kept) to at most ``--visual-faces``
  triangles; base-colour textures as PNG of at most ``--tex-size`` px (MuJoCo loads PNG only).
- Collision: CoACD convex decomposition of the welded visual mesh (decimated to ``--collision-input-faces`` first); an
  articulation's own convex pieces (its ``collisions`` meshes) are kept. Every piece is capped at 64 vertices, and a
  piece that fills 95 % of its oriented box is written as that box (a slab or a book stays flat on a surface where a
  dense mesh piece rocks and sinks into it; a thin slab at 90 %), one round about an axis filling 93 % of its cylinder a
  cylinder. ``--fix-collision`` applies this to converted models in place.
- Joints (articulations): UsdPhysics revolute -> hinge, prismatic -> slide, in the child body's frame; limits kept
  (degrees -> radians), the joint's recorded state as MuJoCo's ``ref`` (the file's pose); a joint drive's
  stiffness and damping become the joint's spring and damping (an "acceleration" drive's gains times the part's inertia
  about the joint, its mass for a slide, at the fixture loader's density); fixed joints weld bodies; parts PhysX never
  collides (joined by a joint, or all of them when the articulation's self-collisions are off) get contact excludes.

Skipped: Dynamic (conveyor belts), Fluid (particle liquids) and Garment (cloth) models: not rigid bodies.

Downloads one model at a time into ``<out>/.download`` and deletes it after conversion (``--keep-source`` keeps it);
the whole set is about 12.6 GB to download. Converted models are skipped on a rerun unless ``--force``.

Run in the xr-robotics env (pxr, coacd, bpy, trimesh, mujoco, Pillow):
  ~/miniconda3/envs/xr-robotics/bin/python scripts/tools/convert_robodojo_assets.py [--workers 12] \
      [--only Geometry/bread_shelf,Articulation/toaster/00000] [--limit N]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
import traceback
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ID = "RoboDojo-Benchmark/RoboDojo"
REMOTE_ROOT = "Assets/Object/RoboDojo"
OUT_DIR = REPO_DIR / "assets" / "robodojo_objects"
OBJECT_KINDS = ("Rigid", "Clutter", "Geometry")
FIXTURE_KINDS = ("Articulation",)
SKIPPED_KINDS = ("Dynamic", "Fluid", "Garment")
LICENSE_NOTE = (
    "RoboDojo asset (HF dataset RoboDojo-Benchmark/RoboDojo); RoboDojo's README: non-commercial research, education "
    "and evaluation only"
)


def _get(url: str, retries: int = 4) -> tuple[bytes, dict]:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cooke"})) as r:
                return r.read(), dict(r.headers)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def remote_files(kind: str) -> list[dict]:
    """Every file under Assets/Object/RoboDojo/<kind> on the hub (path, size), via the tree API's pages."""
    url = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main/{REMOTE_ROOT}/{kind}?recursive=true&expand=false"
    files = []
    while url:
        body, headers = _get(url)
        files += [e for e in json.loads(body) if e.get("type") == "file"]
        link = headers.get("Link") or headers.get("link") or ""
        url = next((p.split(";")[0].strip()[1:-1] for p in link.split(",") if 'rel="next"' in p), None)
    return files


def remote_models() -> list[dict]:
    """[{kind, category, index, files: [path, ...], bytes}] for every convertible model, plus the skipped ones."""
    models = {}
    for kind in (*OBJECT_KINDS, *FIXTURE_KINDS, *SKIPPED_KINDS):
        for entry in remote_files(kind):
            parts = entry["path"].split("/")
            if len(parts) < 7:
                continue
            key = (kind, parts[4], parts[5])
            model = models.setdefault(key, dict(kind=kind, category=parts[4], index=parts[5], files=[], bytes=0))
            model["files"].append(entry["path"])
            model["bytes"] += int(entry.get("size") or 0)
    return [models[k] for k in sorted(models)]


def download(model: dict, dest: Path) -> Path:
    """The model's files under ``dest`` (same relative layout as on the hub); returns the model folder."""
    for path in model["files"]:
        target = dest / path
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{urllib.parse.quote(path)}"
        data, _ = _get(url)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(target)
    return dest / REMOTE_ROOT / model["kind"] / model["category"] / model["index"]


def assign_ids(models: list[dict]) -> None:
    """``<category>_<n>``: objects numbered per category in the order Rigid, Clutter, Geometry; fixtures per category."""
    counters: dict[tuple[str, str], int] = {}
    order = {k: i for i, k in enumerate((*OBJECT_KINDS, *FIXTURE_KINDS, *SKIPPED_KINDS))}
    for model in sorted(models, key=lambda m: (m["category"], order[m["kind"]], m["index"])):
        group = "fixtures" if model["kind"] in FIXTURE_KINDS else "objects"
        if model["kind"] in SKIPPED_KINDS:
            group = "skipped"
        n = counters.get((group, model["category"]), 0)
        counters[(group, model["category"])] = n + 1
        model["group"] = group
        model["instance"] = f"{model['category']}_{n}"
        model["id"] = f"robodojo/{model['category']}/{model['instance']}"


def weld(positions: np.ndarray, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """(unique vertices, triangle indices) of a triangle soup (3 corners per triangle), merged within ``tol``."""
    keys = np.round(positions / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return positions[first], inverse.reshape(-1, 3)


def _bpy():
    import bpy  # noqa: PLC0415 (Blender as a module: slow to import, only in the workers)

    return bpy


def decimate(verts: np.ndarray, tris: np.ndarray, target: int, uvs=None, mats=None):
    """Blender collapse decimation of a welded mesh to about ``target`` triangles, UVs (per corner) and per-triangle
    material indices carried along; ``uvs`` (n, 3, 2). Returns (verts, tris, uvs (n, 3, 2) or None, mats or None)."""
    if len(tris) <= target:
        return verts, tris, uvs, mats
    bpy = _bpy()
    mesh = bpy.data.meshes.new("m")
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(3 * len(tris))
    mesh.loops.foreach_set("vertex_index", tris.astype(np.int32).ravel())
    mesh.polygons.add(len(tris))
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * len(tris), 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(tris), 3, np.int32))
    if mats is not None:
        mesh.polygons.foreach_set("material_index", mats.astype(np.int32))
    if uvs is not None:
        layer = mesh.uv_layers.new(name="uv")
        layer.data.foreach_set("uv", uvs.astype(np.float32).ravel())
    mesh.update()
    mesh.validate(clean_customdata=False)
    obj = bpy.data.objects.new("o", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("d", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(target / len(tris), 1e-4)
    mod.use_collapse_triangulate = True
    depsgraph = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    out.calc_loop_triangles()
    nv, nt = len(out.vertices), len(out.loop_triangles)
    v = np.zeros(nv * 3, np.float32)
    out.vertices.foreach_get("co", v)
    t = np.zeros(nt * 3, np.int32)
    out.loop_triangles.foreach_get("vertices", t)
    loops = np.zeros(nt * 3, np.int32)
    out.loop_triangles.foreach_get("loops", loops)
    new_uvs = new_mats = None
    if uvs is not None and out.uv_layers:
        lu = np.zeros(len(out.loops) * 2, np.float32)
        out.uv_layers[0].data.foreach_get("uv", lu)
        new_uvs = lu.reshape(-1, 2)[loops].reshape(-1, 3, 2).astype(np.float64)
    if mats is not None:
        new_mats = np.zeros(nt, np.int32)
        out.loop_triangles.foreach_get("material_index", new_mats)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    bpy.data.meshes.remove(out)
    return v.reshape(-1, 3).astype(np.float64), t.reshape(-1, 3).astype(np.int64), new_uvs, new_mats


def write_obj(path: Path, verts: np.ndarray, tris: np.ndarray, uvs: np.ndarray | None = None) -> None:
    """OBJ with only the used vertices; ``uvs`` per corner (n, 3, 2), deduplicated, OBJ's bottom-origin v (MuJoCo
    flips it on load, like RoboCasa's own OBJs)."""
    used, remap = np.unique(tris.ravel(), return_inverse=True)
    v = verts[used]
    f = remap.reshape(-1, 3) + 1
    lines = [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in v]
    if uvs is None:
        lines += [f"f {a} {b} {c}" for a, b, c in f]
    else:
        uv_unique, uv_index = np.unique(np.round(uvs.reshape(-1, 2), 6), axis=0, return_inverse=True)
        t = uv_index.reshape(-1, 3) + 1
        lines += [f"vt {a:.6f} {b:.6f}" for a, b in uv_unique]
        lines += [f"f {a}/{x} {b}/{y} {c}/{z}" for (a, b, c), (x, y, z) in zip(f, t)]
    path.write_text("\n".join(lines) + "\n")


def save_texture(data: bytes, path: Path, max_px: int) -> None:
    from PIL import Image

    im = Image.open(io.BytesIO(data))
    im.load()
    im = im.convert("RGB")
    if max(im.size) > max_px:
        s = max_px / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    im.save(path, "PNG", optimize=True)


def convex_pieces(verts: np.ndarray, tris: np.ndarray, args) -> list[tuple[np.ndarray, np.ndarray]]:
    """CoACD pieces of a welded mesh (decimated first); one convex hull if CoACD fails or returns nothing."""
    import coacd
    import trimesh

    v, t, _, _ = decimate(verts, tris, args.collision_input_faces)
    pieces = []
    try:
        coacd.set_log_level("error")
        result = coacd.run_coacd(
            coacd.Mesh(v, t),
            threshold=args.coacd_threshold,
            max_convex_hull=args.max_hulls,
            preprocess_mode="auto",
            preprocess_resolution=40,
            resolution=1000,
            mcts_nodes=15,
            mcts_iterations=100,
            mcts_max_depth=2,
            decimate=True,
            max_ch_vertex=MAX_HULL_VERTICES,
            seed=0,
        )
        pieces = [(np.asarray(pv, float), np.asarray(pt, np.int64)) for pv, pt in result if len(pt) >= 4]
    except Exception as exc:  # noqa: BLE001 - fall back to one hull
        print(f"  CoACD failed ({exc}); one convex hull instead", flush=True)
    if not pieces:
        hull = trimesh.Trimesh(verts, tris, process=False).convex_hull
        pieces = [(np.asarray(hull.vertices), np.asarray(hull.faces))]
    return pieces


def hull_of(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    import trimesh

    try:
        hull = trimesh.convex.convex_hull(points)
    except Exception:  # noqa: BLE001 - flat or degenerate piece
        return None
    if len(hull.faces) < 4 or hull.volume <= 1e-12:
        return None
    return np.asarray(hull.vertices), np.asarray(hull.faces)


class Visual:
    """Triangles of one body grouped by material: positions (n, 3, 3), uvs (n, 3, 2) or None, material index."""

    def __init__(self):
        self.materials: list[dict] = []
        self._keys: dict = {}
        self.positions, self.uvs, self.mats = [], [], []

    def add(self, positions: np.ndarray, uvs, color, image) -> None:
        textured = image is not None and uvs is not None
        key = (hashlib.sha1(image).hexdigest() if textured else None, tuple(np.round(color, 4)))
        if key not in self._keys:
            self._keys[key] = len(self.materials)
            self.materials.append(dict(color=[float(c) for c in color], image=image if textured else None))
        n = len(positions) // 3
        self.positions.append(positions.reshape(-1, 3, 3))
        self.uvs.append(uvs.reshape(-1, 3, 2) if textured else np.zeros((n, 3, 2)))
        self.mats.append(np.full(n, self._keys[key], np.int32))

    def arrays(self):
        return np.concatenate(self.positions), np.concatenate(self.uvs), np.concatenate(self.mats)


def write_visuals(folder: Path, visual: Visual, prefix: str, args, asset: ET.Element) -> list[dict]:
    """Decimate and write one body's visual meshes and textures; add their asset entries; return geom specs."""
    positions, uvs, mats = visual.arrays()
    verts, tris = weld(positions.reshape(-1, 3))
    verts, tris, uvs, mats = decimate(verts, tris, args.visual_faces, uvs.reshape(-1, 3, 2), mats)
    if uvs is None:
        uvs = np.zeros((len(tris), 3, 2))
    geoms = []
    (folder / "visual").mkdir(exist_ok=True)
    for k, material in enumerate(visual.materials):
        mask = mats == k
        if len(np.unique(tris[mask])) < 4:
            continue
        name = f"{prefix}visual_{k}"
        textured = material["image"] is not None
        write_obj(folder / "visual" / f"{name}.obj", verts, tris[mask], uvs[mask] if textured else None)
        ET.SubElement(asset, "mesh", name=name, file=f"visual/{name}.obj", inertia="shell")
        color = material["color"]
        if textured:
            save_texture(material["image"], folder / "visual" / f"{prefix}texture_{k}.png", args.tex_size)
            ET.SubElement(asset, "texture", type="2d", name=f"{prefix}tex_{k}", file=f"visual/{prefix}texture_{k}.png")
            ET.SubElement(
                asset,
                "material",
                name=f"{prefix}mat_{k}",
                texture=f"{prefix}tex_{k}",
                rgba=" ".join(f"{c:.4g}" for c in color),
                specular="0.3",
                shininess="0.3",
            )
        else:
            rgba = " ".join(f"{c:.4g}" for c in color)
            ET.SubElement(asset, "material", name=f"{prefix}mat_{k}", rgba=rgba, specular="0.3", shininess="0.3")
        geoms.append(dict(mesh=name, material=f"{prefix}mat_{k}"))
    return geoms


MAX_HULL_VERTICES = 64
BOX_FILL = 0.95


def _capped_hull(v, f):
    """The piece's convex hull with at most MAX_HULL_VERTICES vertices (a farthest-point subset of its vertices)."""
    import trimesh

    hull = trimesh.convex.convex_hull(np.asarray(v, float))
    points = np.asarray(hull.vertices)
    if len(points) <= MAX_HULL_VERTICES:
        return hull
    chosen = [int(np.argmax(points[:, 0]))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < MAX_HULL_VERTICES:
        k = int(np.argmax(distance))
        chosen.append(k)
        distance = np.minimum(distance, np.linalg.norm(points - points[k], axis=1))
    return trimesh.convex.convex_hull(points[chosen])


SLAB_BOX_FILL = 0.9
CYLINDER_FILL = 0.93


def collision_geom(hull) -> dict | None:
    """A primitive for a piece that nearly fills its oriented box (a slab, a book) or its cylinder (a disc, a can):
    MuJoCo's box and cylinder contacts keep it flat on a surface where a mesh piece can rock on three contact points
    and sink into it. None: write the piece as a mesh."""
    import mujoco

    box = hull.bounding_box_oriented
    if box.volume <= 0:
        return None
    transform, extents = box.primitive.transform, np.asarray(box.primitive.extents, float)
    fill = hull.volume / box.volume
    order = np.sort(extents)
    slab = order[0] <= 0.3 * order[1]
    rotation = np.ascontiguousarray(transform[:3, :3])
    centre = " ".join(f"{v:.6f}" for v in transform[:3, 3])
    if fill >= BOX_FILL or (slab and fill >= SLAB_BOX_FILL):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        return dict(
            type="box",
            size=" ".join(f"{max(e / 2, 5e-4):.6f}" for e in extents),
            pos=centre,
            quat=" ".join(f"{v:.6f}" for v in quat),
        )
    for axis in range(3):
        a, b = (extents[k] for k in range(3) if k != axis)
        if abs(a - b) > 0.1 * max(a, b):
            continue
        radius, half = (a + b) / 4, extents[axis] / 2
        if hull.volume / (math.pi * radius**2 * 2 * half) < CYLINDER_FILL:
            continue
        columns = [k for k in range(3) if k != axis] + [axis]
        frame = rotation[:, columns]
        if np.linalg.det(frame) < 0:
            frame[:, 0] *= -1
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(frame).ravel())
        return dict(
            type="cylinder",
            size=f"{max(radius, 5e-4):.6f} {max(half, 5e-4):.6f}",
            pos=centre,
            quat=" ".join(f"{v:.6f}" for v in quat),
        )
    return None


def write_collisions(folder: Path, pieces, prefix: str, asset: ET.Element) -> list[dict]:
    """Collision geoms (attribute dicts, class collision) for convex pieces: a box where a piece is box-like, else a
    mesh of its hull capped at MAX_HULL_VERTICES vertices (``collision/<prefix>collision_<k>.obj``)."""
    (folder / "collision").mkdir(exist_ok=True)
    geoms = []
    for k, (v, t) in enumerate(pieces):
        hull = _capped_hull(v, t)
        box = collision_geom(hull)
        if box is not None:
            geoms.append(box)
            continue
        name = f"{prefix}collision_{k}"
        write_obj(folder / "collision" / f"{name}.obj", np.asarray(hull.vertices), np.asarray(hull.faces))
        ET.SubElement(asset, "mesh", name=name, file=f"collision/{name}.obj")
        geoms.append(dict(type="mesh", mesh=name))
    return geoms


def _defaults(root: ET.Element) -> None:
    default = ET.SubElement(root, "default")
    region = ET.SubElement(default, "default", {"class": "region"})
    ET.SubElement(region, "geom", group="1", conaffinity="0", contype="0", rgba="0 1 0 0")
    collision = ET.SubElement(default, "default", {"class": "collision"})
    ET.SubElement(collision, "geom", group="0", rgba="0.5 0 0 0.5", density="1000.0")


def _visual_geom(body: ET.Element, spec: dict) -> None:
    ET.SubElement(
        body, "geom", type="mesh", mesh=spec["mesh"], material=spec["material"], contype="0", conaffinity="0",
        group="1", density="0",
    )  # fmt: skip


def _write_xml(root: ET.Element, path: Path) -> None:
    ET.indent(root, space="  ")
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")


def _meta(model: dict, folder: Path) -> dict:
    """RoboDojo's metadata.json physics and description.json names for meta.json."""
    meta = dict(
        id=model["id"],
        source=f"{REMOTE_ROOT}/{model['kind']}/{model['category']}/{model['index']}",
        kind=model["kind"],
        license=LICENSE_NOTE,
    )
    md = folder / "metadata.json"
    if md.is_file():
        data = json.loads(md.read_text())
        physics = data.get("physics") or {}
        meta.update(uuid=data.get("uuid"), mass=physics.get("mass"), friction=physics.get("friction"))
    desc = folder / "description.json"
    if desc.is_file():
        caption = (json.loads(desc.read_text()).get("caption") or {}) if desc.stat().st_size else {}
        meta["names"] = caption.get("name") or []
        meta["caption"] = {k: v for k, v in caption.items() if k != "name"}
    return meta


def convert_object(model: dict, src: Path, out: Path, args) -> dict:
    """A rigid model (Rigid, Clutter, Geometry) -> objects/<category>/<instance>/."""
    from export_layout_assets import rest_parts, usd_parts  # noqa: PLC0415

    from cooke.kitchen.layout_assets import rest_quat_wxyz, usd_file  # noqa: PLC0415

    usd = usd_file(src)
    if usd is None:
        raise FileNotFoundError(f"no object.usd(z) in {src}")
    parts = [p for p in rest_parts(usd_parts(usd), rest_quat_wxyz(src)) if len(p.positions)]
    if not parts:
        raise ValueError("no visible meshes")
    lo = np.min([p.positions.min(0) for p in parts], 0)
    hi = np.max([p.positions.max(0) for p in parts], 0)
    centre = (lo + hi) / 2
    visual = Visual()
    source_tris = 0
    for p in parts:
        visual.add(p.positions - centre, p.uvs, p.color, p.image)
        source_tris += len(p.positions) // 3
    root = ET.Element("mujoco", model=model["instance"])
    asset = ET.SubElement(root, "asset")
    geoms = write_visuals(out, visual, "", args, asset)
    positions, _, _ = visual.arrays()
    verts, tris = weld(positions.reshape(-1, 3))
    pieces = convex_pieces(verts, tris, args)
    hulls = write_collisions(out, pieces, "", asset)
    _defaults(root)
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(ET.SubElement(world, "body"), "body", name="object")
    for spec in geoms:
        _visual_geom(body, spec)
    half = (hi - lo) / 2
    ET.SubElement(
        body, "geom", {"class": "region"}, name="reg_bbox", type="box", pos="0 0 0",
        size=" ".join(f"{max(h, 1e-4):.6f}" for h in half),
    )  # fmt: skip
    for spec in hulls:
        ET.SubElement(body, "geom", {**spec, "class": "collision"})
    _write_xml(root, out / "model.xml")
    return dict(
        size_m=[round(float(v), 4) for v in hi - lo],
        source_triangles=int(source_tris),
        visual_triangles=int(sum(len(o.read_text().split("\nf ")) - 1 for o in (out / "visual").glob("*.obj"))),
        materials=len(geoms),
        textured=any(m["image"] is not None for m in visual.materials),
        collision_hulls=len(hulls),
    )


def _rigid(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) column-convention rotation (scale and shear removed) and translation of a USD row-vector 4x4."""
    A = np.asarray(M, float).T
    u, _, vt = np.linalg.svd(A[:3, :3])
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R, A[:3, 3].copy()


def _quat_wxyz(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


def convert_articulation(model: dict, src: Path, out: Path, args) -> dict:
    """An Articulation model -> fixtures/<category>/<instance>/: one MuJoCo body per rigid body, joints between them."""
    from export_layout_assets import Part, bound_material, material_props, usd_parts  # noqa: F401, PLC0415
    from pxr import Usd, UsdGeom, UsdPhysics  # noqa: PLC0415
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    from cooke.kitchen.layout_assets import is_collision, rest_quat_wxyz, rotation, usd_file

    usd = usd_file(src)
    if usd is None:
        raise FileNotFoundError(f"no object.usd(z) in {src}")
    stage = Usd.Stage.Open(str(usd))
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rest = rotation(rest_quat_wxyz(src)).as_matrix()
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not bodies:
        raise ValueError("no rigid bodies")
    body_paths = [b.GetPath() for b in bodies]

    def owner(prim):
        path = prim.GetPath()
        best = None
        for bp in body_paths:
            if path.HasPrefix(bp) and (best is None or len(bp.pathString) > len(best.pathString)):
                best = bp
        return best

    frames = {}
    for b in bodies:
        R, t = _rigid(np.asarray(cache.GetLocalToWorldTransform(b), float))
        frames[b.GetPath()] = (rest @ R, rest @ (t * mpu))

    from cooke.kitchen.layout_assets import visible_meshes  # noqa: PLC0415

    mesh_prims = [prim for prim, _ in visible_meshes(stage)]
    parts = usd_parts(usd)
    visuals = {bp: Visual() for bp in body_paths}
    k = 0
    for prim in mesh_prims:
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
        if not len(counts) or not len(mesh.GetPointsAttr().Get() or []):
            continue
        n_tris = int(np.maximum(counts - 2, 0).sum())
        got = 0
        bp = owner(prim) or body_paths[0]
        while got < n_tris and k < len(parts):
            p = parts[k]
            k += 1
            got += len(p.positions) // 3
            pos = p.positions @ rest.T
            visuals[bp].add(pos, p.uvs, p.color, p.image)
    collisions = {bp: [] for bp in body_paths}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not is_collision(prim):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], float).reshape(-1, 3)
        if len(points) < 4:
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(prim), float)
        world = (np.c_[points, np.ones(len(points))] @ M)[:, :3] * mpu
        collisions[owner(prim) or body_paths[0]].append(world @ rest.T)

    allpts = np.concatenate([v.arrays()[0].reshape(-1, 3) for v in visuals.values() if v.positions])
    lo, hi = allpts.min(0), allpts.max(0)
    centre = (lo + hi) / 2
    frames = {bp: (R, t - centre) for bp, (R, t) in frames.items()}
    for v in visuals.values():
        v.positions = [p - centre for p in v.positions]
    collisions = {bp: [pts - centre for pts in pieces] for bp, pieces in collisions.items()}

    joints = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        b0 = [str(p) for p in j.GetBody0Rel().GetTargets()]
        b1 = [str(p) for p in j.GetBody1Rel().GetTargets()]
        joints.append((prim, b0[0] if b0 else None, b1[0] if b1 else None))
    parent, joint_of = {}, {}
    for prim, b0, b1 in joints:
        if b0 is None or b1 is None:
            continue
        parent[b1] = b0
        joint_of[b1] = prim
    roots = [bp for bp in body_paths if str(bp) not in parent]
    root_body = next((bp for bp in roots), body_paths[0])

    xml = ET.Element("mujoco", model=model["instance"])
    ET.SubElement(xml, "compiler", angle="radian")
    asset = ET.SubElement(xml, "asset")
    _defaults(xml)
    world = ET.SubElement(xml, "worldbody")
    stats = dict(joints=[], materials=0, collision_hulls=0, textured=False, source_triangles=0)
    elements = {}

    def emit(bp, parent_el, parent_frame):
        R, t = frames[bp]
        if parent_frame is None:
            pos, quat = t, _quat_wxyz(R)
        else:
            Rp, tp = parent_frame
            pos, quat = Rp.T @ (t - tp), _quat_wxyz(Rp.T @ R)
        name = bp.name
        el = ET.SubElement(
            parent_el, "body", name=name, pos=" ".join(f"{v:.6f}" for v in pos), quat=" ".join(f"{v:.6f}" for v in quat)
        )
        elements[bp] = el
        visual = visuals[bp]
        if visual.positions:
            positions, uvs, mats = visual.arrays()
            stats["source_triangles"] += len(positions)
            local = Visual()
            local.materials, local._keys = visual.materials, visual._keys
            local.positions = [((positions.reshape(-1, 3) - t) @ R).reshape(-1, 3, 3)]
            local.uvs, local.mats = [uvs], [mats]
            for spec in write_visuals(out, local, f"{name}_", args, asset):
                _visual_geom(el, spec)
                stats["materials"] += 1
            stats["textured"] |= any(m["image"] is not None for m in visual.materials)
        pieces = [h for h in (hull_of((pts - t) @ R) for pts in collisions[bp]) if h is not None]
        if not pieces and visual.positions:
            positions, _, _ = visual.arrays()
            v, tr = weld(((positions.reshape(-1, 3) - t) @ R))
            pieces = convex_pieces(v, tr, args)
        for spec in write_collisions(out, pieces, f"{name}_", asset):
            ET.SubElement(el, "geom", {**spec, "class": "collision"})
            stats["collision_hulls"] += 1
        jprim = joint_of.get(str(bp))
        if jprim is not None and parent_frame is not None:
            add_joint(el, jprim, bp, R, t, pieces)
        for child in [b for b in body_paths if parent.get(str(b)) == str(bp)]:
            emit(child, el, (R, t))

    def add_joint(el, jprim, bp, R, t, pieces):
        kind = jprim.GetTypeName()
        if kind not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            return
        j = UsdPhysics.Joint(jprim)
        M1 = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(bp)), float)
        R1, t1 = _rigid(M1)
        local_pos = np.asarray(j.GetLocalPos1Attr().Get() or (0, 0, 0), float)
        q = j.GetLocalRot1Attr().Get()
        Rq = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix() if q is not None else np.eye(3)
        axis_token = jprim.GetAttribute("physics:axis").Get() or "X"
        axis_local = Rq @ np.eye(3)["XYZ".index(str(axis_token))]
        anchor_world = rest @ (((np.r_[local_pos, 1.0] @ M1)[:3]) * mpu) - centre
        axis_world = rest @ (R1 @ axis_local)
        anchor = R.T @ (anchor_world - t)
        axis = R.T @ axis_world
        lower = jprim.GetAttribute("physics:lowerLimit").Get()
        upper = jprim.GetAttribute("physics:upperLimit").Get()
        revolute = kind == "PhysicsRevoluteJoint"
        attrs = dict(
            name=jprim.GetName(),
            type="hinge" if revolute else "slide",
            pos=" ".join(f"{v:.6f}" for v in anchor),
            axis=" ".join(f"{v:.6f}" for v in axis / np.linalg.norm(axis)),
        )
        limited = lower is not None and upper is not None and np.isfinite(lower) and np.isfinite(upper)
        if limited:
            lo_, hi_ = (np.radians(lower), np.radians(upper)) if revolute else (lower * mpu, upper * mpu)
            attrs.update(limited="true", range=f"{lo_:.6f} {hi_:.6f}")
        drive = "angular" if revolute else "linear"
        state = jprim.GetAttribute(f"state:{drive}:physics:position").Get()
        if state:
            attrs["ref"] = f"{np.radians(state) if revolute else state * mpu:.6g}"
        stiffness = jprim.GetAttribute(f"drive:{drive}:physics:stiffness").Get()
        damping = jprim.GetAttribute(f"drive:{drive}:physics:damping").Get()
        dtype = jprim.GetAttribute(f"drive:{drive}:physics:type").Get()
        target = jprim.GetAttribute(f"drive:{drive}:physics:targetPosition").Get() or 0.0
        gain = _part_inertia(pieces, anchor, axis / np.linalg.norm(axis), revolute) if dtype == "acceleration" else 1.0
        if stiffness:
            attrs["stiffness"] = f"{float(stiffness) * gain:.6g}"
            attrs["springref"] = f"{np.radians(target) if revolute else target * mpu:.6g}"
        if damping:
            attrs["damping"] = f"{float(damping) * gain:.6g}"
        ET.SubElement(el, "joint", **attrs)
        stats["joints"].append(
            dict(
                name=attrs["name"],
                type=attrs["type"],
                range=attrs.get("range"),
                ref=attrs.get("ref"),
                stiffness=attrs.get("stiffness"),
                damping=attrs.get("damping"),
            )
        )

    emit(root_body, world, None)
    for bp in body_paths:
        if bp not in elements:
            emit(bp, elements[root_body], frames[root_body])
    selfcollide = True
    for prim in stage.Traverse():
        value = prim.GetAttribute("physxArticulation:enabledSelfCollisions").Get() if prim.IsValid() else None
        if value is not None:
            selfcollide = bool(value)
    pairs = set()
    if not selfcollide:
        names_ = [bp.name for bp in body_paths]
        pairs |= {(a, b) for i, a in enumerate(names_) for b in names_[i + 1 :]}
    for prim, b0, b1 in joints:
        if b0 is None or b1 is None:
            continue
        enabled = UsdPhysics.Joint(prim).GetCollisionEnabledAttr().Get()
        if not enabled:
            pairs.add(tuple(sorted((Path(b0).name, Path(b1).name))))
    if pairs:
        contact = ET.SubElement(xml, "contact")
        for a, b in sorted(pairs):
            ET.SubElement(contact, "exclude", body1=a, body2=b)
    stats["contact_excludes"] = len(pairs)
    _write_xml(xml, out / "model.xml")
    stats["size_m"] = [round(float(v), 4) for v in hi - lo]
    stats["visual_triangles"] = int(sum(len(o.read_text().split("\nf ")) - 1 for o in (out / "visual").glob("*.obj")))
    return stats


PART_DENSITY = 300.0


def _part_inertia(pieces, anchor, axis, revolute: bool) -> float:
    """A part's inertia about a hinge's axis through ``anchor`` (kg m^2), or its mass for a slide (kg), from its convex
    collision pieces at PART_DENSITY (body frame); the loader's 0.02 kg / 2e-5 kg m^2 for a part without pieces."""
    import trimesh

    total = 0.0
    for v, f in pieces:
        mesh = trimesh.Trimesh(np.asarray(v, float), np.asarray(f, np.int64), process=True)
        if not mesh.is_volume:
            mesh = mesh.convex_hull
        mesh.density = PART_DENSITY
        if not revolute:
            total += abs(mesh.volume) * PART_DENSITY
            continue
        offset = mesh.center_mass - np.asarray(anchor, float)
        perpendicular = offset - np.dot(offset, axis) * axis
        total += float(axis @ mesh.moment_inertia @ axis) + abs(mesh.mass) * float(perpendicular @ perpendicular)
    return total if total > 0 else (2e-5 if revolute else 0.02)


def validate(out: Path, fixture: bool) -> None:
    """Compile the model as the kitchen will (fixture loader or object loader)."""
    import mujoco

    mujoco.MjModel.from_xml_path(str(out / "model.xml"))
    if fixture:
        from cooke.kitchen.robocasa_fixtures import prepare_fixture

        prepare_fixture(f"{out.parent.name}/{out.name}", root=out.parent.parent, prefix="check_")
    else:
        from cooke.kitchen.objaverse_objects import prepare_objaverse_object

        prepare_objaverse_object(str(out / "model.xml"), prefix="check_")


def fix_collision(folder: Path) -> dict:
    """Rewrite a converted model's collision meshes as write_collisions makes them now (vertex cap, boxes), in place,
    without converting it again; the geoms keep their bodies and order. Returns counts."""
    import trimesh

    path = folder / "model.xml"
    root = ET.parse(path).getroot()
    asset = root.find("asset")
    meshes = {m.get("name"): m for m in asset.findall("mesh")}
    boxes = capped = 0
    for body in root.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("class") != "collision" or geom.get("type", "mesh") != "mesh":
                continue
            mesh = meshes[geom.get("mesh")]
            source = folder / mesh.get("file")
            loaded = trimesh.load(source, force="mesh", process=False)
            hull = _capped_hull(loaded.vertices, loaded.faces)
            box = collision_geom(hull)
            if box is not None:
                geom.attrib.pop("mesh")
                geom.attrib.update(box)
                asset.remove(mesh)
                source.unlink()
                boxes += 1
            elif len(loaded.vertices) > MAX_HULL_VERTICES:
                write_obj(source, np.asarray(hull.vertices), np.asarray(hull.faces))
                capped += 1
    _write_xml(root, path)
    return dict(boxes=boxes, capped=capped)


def _fix_job(folder: str) -> tuple[str, dict | str]:
    try:
        return folder, fix_collision(Path(folder))
    except Exception as exc:  # noqa: BLE001
        return folder, f"{type(exc).__name__}: {exc}"


def convert(model: dict, args_dict: dict) -> dict:
    """Worker: download, convert, validate, clean up. Returns the index entry."""
    args = argparse.Namespace(**args_dict)
    out_root = Path(args.out)
    group = model["group"]
    out = out_root / group / model["category"] / model["instance"]
    entry = dict(id=model["id"], group=group, source=f"{model['kind']}/{model['category']}/{model['index']}")
    if (out / "meta.json").is_file() and not args.force:
        return dict(entry, status="exists", **json.loads((out / "meta.json").read_text()).get("stats", {}))
    t0 = time.time()
    download_root = out_root / ".download"
    src = None
    try:
        src = download(model, download_root)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        fixture = model["kind"] in FIXTURE_KINDS
        stats = convert_articulation(model, src, out, args) if fixture else convert_object(model, src, out, args)
        validate(out, fixture)
        meta = _meta(model, src)
        meta["stats"] = stats
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        return dict(entry, status="ok", seconds=round(time.time() - t0, 1), **stats)
    except Exception as exc:  # noqa: BLE001 - record and continue
        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
        return dict(entry, status="failed", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-1500:])
    finally:
        if src is not None and not args.keep_source:
            shutil.rmtree(src, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", default="", help="comma list of Kind[/category[/index]] prefixes")
    parser.add_argument("--limit", type=int, default=0, help="convert at most N models (testing)")
    parser.add_argument("--tex-size", type=int, default=1024, help="max texture side (px)")
    parser.add_argument("--visual-faces", type=int, default=40000, help="max visual triangles per body")
    parser.add_argument("--collision-input-faces", type=int, default=8000, help="mesh size handed to CoACD")
    parser.add_argument("--coacd-threshold", type=float, default=0.06)
    parser.add_argument("--max-hulls", type=int, default=24)
    parser.add_argument("--keep-source", action="store_true", help="keep the downloaded USD files")
    parser.add_argument("--force", action="store_true", help="convert again even if converted")
    parser.add_argument("--min-free-gb", type=float, default=3.0, help="stop starting new models below this free disk")
    parser.add_argument(
        "--fix-collision",
        action="store_true",
        help="only rewrite the converted models' collision pieces (vertex cap, boxes) in place, no download",
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.fix_collision:
        folders = sorted(str(p.parent) for p in out.glob("*/*/*/model.xml"))
        totals = dict(models=0, boxes=0, capped=0, failed=0)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for folder, result in pool.map(_fix_job, folders, chunksize=8):
                totals["models"] += 1
                if isinstance(result, str):
                    totals["failed"] += 1
                    print(f"FAILED {folder}: {result}")
                else:
                    totals["boxes"] += result["boxes"]
                    totals["capped"] += result["capped"]
        print(f"collision rewritten: {totals}")
        return
    listing = out / "remote_listing.json"
    if listing.is_file():
        models = json.loads(listing.read_text())
    else:
        models = remote_models()
        listing.write_text(json.dumps(models))
    assign_ids(models)
    only = [p for p in args.only.split(",") if p]
    jobs = [m for m in models if m["group"] != "skipped"]
    if only:
        jobs = [m for m in jobs if any(f"{m['kind']}/{m['category']}/{m['index']}".startswith(p) for p in only)]
    if args.limit:
        jobs = jobs[: args.limit]
    total_gb = sum(m["bytes"] for m in jobs) / 1e9
    print(f"{len(jobs)} models to convert ({total_gb:.2f} GB to download); skipped kinds: {', '.join(SKIPPED_KINDS)}")
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {}
    for m in models:
        if m["group"] == "skipped":
            index[m["id"]] = dict(
                id=m["id"], group="skipped", source=f"{m['kind']}/{m['category']}/{m['index']}", status="skipped"
            )
    args_dict = vars(args)
    done = 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futures = {}
        queue = list(jobs)
        while queue or futures:
            while queue and len(futures) < args.workers * 2:
                free_gb = shutil.disk_usage(out).free / 1e9
                if free_gb < args.min_free_gb:
                    print(f"STOP: {free_gb:.1f} GB free < --min-free-gb {args.min_free_gb}", flush=True)
                    queue.clear()
                    break
                m = queue.pop(0)
                futures[pool.submit(convert, m, args_dict)] = m
            if not futures:
                break
            for future in as_completed(list(futures)):
                m = futures.pop(future)
                try:
                    entry = future.result()
                except Exception as exc:  # noqa: BLE001 - a crashed worker
                    entry = dict(id=m["id"], group=m["group"], status="failed", error=f"worker: {exc}")
                index[entry["id"]] = entry
                done += 1
                info = entry.get("error") or (
                    f"{entry.get('source_triangles', '?')} -> {entry.get('visual_triangles', '?')} tris, "
                    f"{entry.get('collision_hulls', '?')} hulls, {entry.get('seconds', '')} s"
                )
                print(f"[{done}/{len(jobs)}] {entry['status']:7s} {entry['id']:45s} {info}", flush=True)
                index_path.write_text(json.dumps(index, indent=1, sort_keys=True))
                break
    ok = sum(1 for e in index.values() if e["status"] in ("ok", "exists"))
    failed = [e for e in index.values() if e["status"] == "failed"]
    print(f"done: {ok} converted, {len(failed)} failed; index {index_path}")
    for e in failed:
        print(f"  FAILED {e['id']}: {e.get('error')}")


if __name__ == "__main__":
    main()
