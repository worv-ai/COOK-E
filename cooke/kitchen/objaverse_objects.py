"""Load local RoboCasa rigid objects (Objaverse, AI-generated, Lightwheel) into a MuJoCo grasping scene."""

from copy import deepcopy
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.kitchen.kitchen_dependencies import robocasa_root
from cooke.utils.path_utils import ASSET_PATH

_ROBOCASA_ROOT = robocasa_root()
DEFAULT_OBJECT_ROOT = _ROBOCASA_ROOT / "robocasa/models/assets/objects/objaverse"
ROBODOJO_ROOT = Path(ASSET_PATH).resolve() / "robodojo_objects"
OBJECT_LIBRARIES = {
    "objaverse": DEFAULT_OBJECT_ROOT,
    "aigen": _ROBOCASA_ROOT / "robocasa/models/assets/objects/aigen_objs",
    "lightwheel": _ROBOCASA_ROOT / "robocasa/models/assets/objects/lightwheel",
    "robodojo": ROBODOJO_ROOT / "objects",
    "custom": Path(ASSET_PATH).resolve() / "custom_objects",
}
DEFAULT_FIXTURE_ROOT = _ROBOCASA_ROOT / "robocasa/models/assets/fixtures"
LOCAL_LIBRARIES = {"habit": Path(ASSET_PATH).resolve() / "habit_objects"}
PANDA_OBJECTS = (
    "carrot/carrot_0",
    "lemon/lemon_2",
    "donut/donut_0",
    "spoon/spoon_0",
    "sponge/sponge_0",
    "boxed_drink/boxed_drink_0",
)
POLYHAVEN_ROOT = Path(ASSET_PATH).resolve() / "polyhaven"
OBJECT_SETS = {
    "grasp-variety": (
        "knife/knife_0",
        "banana/banana_3",
        "apple/apple_0",
        "alcohol/alcohol_0",
        "mug/mug_0",
        "can/can_0",
    ),
    "polyhaven": tuple(
        str(POLYHAVEN_ROOT / name)
        for name in ("food_apple_01", "lemon", "food_avocado_01", "food_kiwi_01", "yellow_onion", "food_lime_01")
    ),
}


def resolve_object_set(objects: tuple[str, ...], object_set: str | None) -> tuple[str, ...]:
    """Select an explicit list or a named, reproducible set of local assets."""
    if object_set is None:
        return objects
    if objects:
        raise ValueError("Use either --objects or --object-set, not both")
    if object_set not in OBJECT_SETS:
        raise ValueError(f"Unknown object set {object_set!r}; choose one of {', '.join(OBJECT_SETS)}")
    if object_set == "polyhaven" and not POLYHAVEN_ROOT.is_dir():
        raise FileNotFoundError(
            f"Poly Haven objects are not downloaded ({POLYHAVEN_ROOT}); run scripts/tools/fetch_polyhaven_objects.py"
        )
    return OBJECT_SETS[object_set]


RENDER_LOD_FACES = 60000
RENDER_LOD_USED: dict[str, str] = {}
LOD_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "cooke/mesh_lod"
_LOD_BYTES_PER_FACE = 40


def _read_obj(payload: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    """(vertices, triangles) of an OBJ (polygons fan-triangulated; texture coordinates and normals dropped)."""
    verts, faces = [], []
    with io.TextIOWrapper(io.BytesIO(payload)) as f:
        for line in f:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                faces.extend((idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1))
    if not verts or not faces:
        return None
    return np.asarray(verts, float), np.asarray(faces, np.int64)


def _cluster_decimate(v: np.ndarray, f: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering on a grid grown until at most ``target`` triangles remain (cluster centroid vertices)."""
    lo = v.min(axis=0)
    cell = float(np.linalg.norm(v.max(axis=0) - lo)) / 500.0
    for _ in range(20):
        _, inv = np.unique(np.floor((v - lo) / cell).astype(np.int64), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        g = inv[f]
        g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]
        _, first = np.unique(np.sort(g, axis=1), axis=0, return_index=True)
        g = g[np.sort(first)]
        if len(g) <= target:
            break
        cell *= 1.3
    n = int(inv.max()) + 1
    centroid = np.zeros((n, 3))
    np.add.at(centroid, inv, v)
    centroid /= np.bincount(inv, minlength=n)[:, None]
    used = np.unique(g)
    remap = np.full(n, -1, np.int64)
    remap[used] = np.arange(len(used))
    return centroid[used], remap[g]


def _note_lod(source: Path, copy: Path, faces: str | None) -> None:
    if str(source) not in RENDER_LOD_USED:
        what = faces or "cached copy"
        print(
            f"Objaverse render LOD: {source.parent.parent.name}/{source.stem} drawn from a simplified mesh ({what}, "
            f"{copy})"
        )
    RENDER_LOD_USED[str(source)] = str(copy)


def render_lod_mesh(file: str | Path, max_faces: int = RENDER_LOD_FACES, textured: bool = False) -> str:
    """Path of the mesh file to load for ``file``: a cached clustered copy for a huge untextured OBJ, else ``file``."""
    path = Path(file)
    try:
        if textured or max_faces <= 0 or path.suffix.lower() != ".obj" or "collision" in path.parts:
            return str(file)
        st = path.stat()
        if st.st_size < _LOD_BYTES_PER_FACE * max_faces:
            return str(file)
        payload = path.read_bytes()
        out = LOD_CACHE / f"lod-v1-{max_faces}-{hashlib.sha256(payload).hexdigest()}.obj"
        if out.is_file():
            _note_lod(path, out, None)
            return str(out)
        mesh = _read_obj(payload)
        if mesh is None or len(mesh[1]) <= max_faces:
            return str(file)
        v, f = _cluster_decimate(*mesh, max_faces)
        LOD_CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=LOD_CACHE, delete=False) as fh:
            tmp = Path(fh.name)
            try:
                fh.write("".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v))
                fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))
                fh.flush()
                tmp.replace(out)
            finally:
                tmp.unlink(missing_ok=True)
        _note_lod(path, out, f"{len(mesh[1])} -> {len(f)} faces")
        return str(out)
    except (OSError, ValueError) as exc:
        print(f"Objaverse render LOD skipped for {path}: {exc}")
        return str(file)


def _collision_bounds(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = []
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[i]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start : start + count]
        else:
            centre, half = model.geom_aabb[i, :3], model.geom_aabb[i, 3:]
            signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
            vertices = centre + signs * half
        points.append(vertices @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
    if not points:
        raise ValueError("Object has no collision geometry; cannot use it for grasping")
    vertices = np.concatenate(points)
    return vertices.min(axis=0), vertices.max(axis=0)


def add_objaverse_objects(
    scene: ET.Element,
    objects: tuple[str, ...],
    root: Path = DEFAULT_OBJECT_ROOT,
    scale: float = 1.0,
    mass: float = 0.15,
    *,
    positions: list[tuple[float, float]] | None = None,
    surface_height: float = 0.0,
) -> None:
    """Add a table and free objects. Identifiers are category/instance or XML paths.

    Retain source visual meshes/UV textures and convex collision decomposition.
    Normalize each object's mass (kg) because overlapping source collision hulls
    otherwise yield inflated inertia. No attachments or artificial grasp constraints.
    """
    if not objects:
        return
    if positions is None and len(objects) > 6:
        raise ValueError("Use up to six objects so they fit on the GR1 work table")
    world = scene.find("worldbody")
    add_table = positions is None
    positions = positions if positions is not None else [(0.46, -0.20), (0.46, 0.20), (0.68, -0.20), (0.68, 0.20)]
    if add_table and len(objects) > 4:
        positions = [(x, y) for x in (0.43, 0.65) for y in (-0.30, 0.30, 0.0)]
    if len(objects) > len(positions):
        raise ValueError(f"Only {len(positions)} object positions fit the selected surface")
    table = ET.Element("body", name="grasp_table", pos=".55 0 -.035")
    ET.SubElement(
        table,
        "geom",
        name="grasp_table_top",
        type="box",
        size=".3 .55 .035",
        rgba=".55 .38 .22 1",
        friction="1 .005 .0001",
    )
    for x in (-0.24, 0.24):
        for y in (-0.49, 0.49):
            ET.SubElement(table, "geom", type="box", pos=f"{x} {y} -.465", size=".025 .025 .465", rgba=".22 .24 .27 1")
    if add_table:
        world.append(table)
    occupied = []
    for index, identifier in enumerate(objects):
        source, low, high = prepare_objaverse_object(identifier, root, scale, mass, prefix=f"obj{index}_")
        if high[0] - low[0] > 0.20 or high[1] - low[1] > 0.28 or high[2] - low[2] > 0.30:
            raise ValueError(f"{identifier} is too large for this table layout; reduce --object-scale")
        xy = np.array(positions[index])
        half_size = (high[:2] - low[:2]) / 2
        for other_xy, other_half, other_name in occupied:
            if np.all(np.abs(xy - other_xy) < half_size + other_half + 0.01):
                raise ValueError(
                    f"{identifier} is too close to {other_name}; reduce --object-scale or select fewer objects"
                )
        occupied.append((xy, half_size, identifier))
        x, y = positions[index]
        center = (low + high) / 2
        insert_objaverse_body(
            scene, source, f"obj{index}", (x - center[0], y - center[1], surface_height + 0.003 - low[2])
        )
        print(f"Object {index}: {identifier}, size {np.round(high - low, 3)} m, mass {mass:g} kg")


def object_library(identifier: str) -> tuple[str, str]:
    """(library, id within it) of an asset id: ``lightwheel/mayonnaise/Mayonnaise001`` -> ("lightwheel",
    "mayonnaise/Mayonnaise001"); an id without a library prefix (``knife/knife_6``, a path) -> ("objaverse", id)."""
    head, sep, rest = str(identifier).partition("/")
    if sep and rest and (head in OBJECT_LIBRARIES or head in LOCAL_LIBRARIES):
        return head, rest
    return "objaverse", str(identifier)


def asset_category(identifier: str) -> str:
    """The object category of an asset id, without its library prefix (``lightwheel/mayonnaise/...`` -> mayonnaise)."""
    return object_library(identifier)[1].split("/")[0]


def objaverse_model_path(identifier: str, root: Path = DEFAULT_OBJECT_ROOT) -> Path:
    """``category/instance`` (under ``root``), ``aigen/...``, ``lightwheel/...``, ``custom/...`` or ``robodojo/...``
    (OBJECT_LIBRARIES), an instance directory or an XML path -> the object's model.xml."""
    library, identifier = object_library(identifier)
    if library != "objaverse":
        root = LOCAL_LIBRARIES[library] if library in LOCAL_LIBRARIES else OBJECT_LIBRARIES[library]
    path = Path(identifier).expanduser()
    if not path.is_absolute():
        path = Path(root).expanduser() / path
    if path.is_dir():
        path /= "model.xml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Object model not found: {path}. Use category/instance, e.g. apple/apple_0 (Objaverse), "
            "aigen/ham/ham_3, lightwheel/mayonnaise/Mayonnaise001 or custom/bread_shelf/bread_shelf_0."
        )
    return path


def object_catalog(libraries: tuple[str, ...] = tuple(OBJECT_LIBRARIES)) -> dict[str, list[str]]:
    """Every library's objects as {category id: [instance, ...]}, with ``f"{category id}/{instance}"`` the asset id:
    Objaverse categories bare (``knife``), the others prefixed (``aigen/ham``, ``lightwheel/mayonnaise``,
    ``custom/bread_shelf``). A
    Lightwheel part model one folder below its object (a jar's lid) is listed as ``<instance>/<part>``."""
    natural = lambda name: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]
    catalog = {}
    for library in libraries:
        root = Path(OBJECT_LIBRARIES[library]).expanduser()
        for category in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else ():
            instances = []
            for folder in (p for p in category.iterdir() if (p / "model.xml").is_file()):
                instances.append(folder.name)
                instances += [f"{folder.name}/{p.name}" for p in folder.iterdir() if (p / "model.xml").is_file()]
            if instances:
                key = category.name if library == "objaverse" else f"{library}/{category.name}"
                catalog[key] = sorted(instances, key=natural)
    return catalog


def _geoms_in_model_order(body: ET.Element) -> list[ET.Element]:
    """The geoms of ``body`` in MuJoCo's compiled order: a body's own geoms, then its child bodies' (depth first).
    XML order differs when a body lists geoms after a child body, as many multi-part Lightwheel objects do."""
    geoms = [child for child in body if child.tag == "geom"]
    for child in body:
        if child.tag == "body":
            geoms += _geoms_in_model_order(child)
    return geoms


def _adapt_library_mjcf(source: ET.Element, folder: Path) -> None:
    """Make an AI-generated or Lightwheel model.xml load like an Objaverse one (a no-op on an Objaverse model).

    - Lightwheel files set ``<compiler angle="radian"/>``, ``<option>`` and an empty ``<actuator/>``: the angle unit
      only matters for euler/axisangle attributes, which these objects do not use, so the compiler goes (with any
      other compiler setting it is kept and prepare_objaverse_object refuses the file); options and an empty actuator
      section do not belong in an object.
    - AI-generated files carry an unused material whose texture is an absolute path on its author's machine; a
      texture whose file is missing is dropped with the materials using it, when no geom uses those materials.
    - Lightwheel's spawn and region helper geoms (group 0/1, some half-transparent) and marker sites would show in
      renders; they are made invisible (alpha 0) but kept.
    """
    compiler = source.find("compiler")
    if compiler is not None and set(compiler.attrib) <= {"angle"}:
        if not any(node.get("euler") or node.get("axisangle") for node in source.iter()):
            source.remove(compiler)
    for node in source.findall("option"):
        source.remove(node)
    for node in source.findall("actuator"):
        if not len(node):
            source.remove(node)
    asset = source.find("asset")
    if asset is not None:
        used = {geom.get("material") for geom in source.iter("geom")}
        for texture in asset.findall("texture"):
            if not texture.get("file") or (folder / texture.get("file")).is_file():
                continue
            users = [m for m in asset.findall("material") if m.get("texture") == texture.get("name")]
            if any(m.get("name") in used for m in users):
                continue
            asset.remove(texture)
            for material in users:
                asset.remove(material)
    for geom in source.find("worldbody").iter("geom") if source.find("worldbody") is not None else ():
        helper = geom.get("class") in ("spawn", "region") or (geom.get("name") or "").startswith("reg_")
        if helper:
            geom.set("rgba", "0 0 0 0")
    for site in source.iter("site"):
        site.set("rgba", "0 0 0 0")


def prepare_objaverse_object(
    identifier: str, root: Path = DEFAULT_OBJECT_ROOT, scale: float = 1.0, mass: float = 0.15, *, prefix: str,
    rolling: float | None = None,
) -> tuple[ET.Element, np.ndarray, np.ndarray]:
    """Read, scale, weigh and namespace one object; return its MJCF root and collision bounds in its own frame.

    Retain source visual meshes/UV textures and convex collision decomposition. Normalize the object's mass (kg)
    because overlapping source collision hulls otherwise yield inflated inertia. Every asset, class, body and site
    name gets ``prefix``, so repeated instances of the same source object stay unique.

    ``rolling``: the object's rolling resistance (m, MuJoCo's third friction coefficient; a layout's ``rolling``).
    Every collision hull gets condim 4 with no rolling resistance (a convex hull's facets stop it anyway); a round
    object built from cylinders (a sauce bottle) rolls on and on with the 1e-4 default: knocked off the worktop it
    crossed 1.9 m of kitchen floor (a perturbed Kitchen Cleanup run). With ``rolling`` its hulls get condim 6 and
    that coefficient (a few mm for a soft plastic bottle on tile).
    """
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(mass) or mass <= 0:
        raise ValueError("Object scale and mass must be finite and positive")
    if rolling is not None and (not np.isfinite(rolling) or rolling <= 0):
        raise ValueError("Object rolling resistance must be finite and positive")
    library = object_library(identifier)[0]
    path = objaverse_model_path(identifier, root)
    source = ET.parse(path).getroot()
    if library != "objaverse":
        _adapt_library_mjcf(source, path.parent)
    if source.find("include") is not None or source.find("compiler") is not None:
        raise ValueError(f"Object must be a self-contained RoboCasa MJCF: {path}")
    hinged = library in LOCAL_LIBRARIES and all(j.get("type", "hinge") == "hinge" for j in source.iter("joint"))
    if (any(source.iter("joint")) and not hinged) or any(source.iter("freejoint")):
        raise ValueError(f"Only rigid objects are supported: {path}")
    if source.find("worldbody") is None or source.find("asset") is None:
        raise ValueError(f"Missing object geometry or assets: {path}")
    textured_materials = {m.get("name") for m in source.iter("material") if m.get("texture")}
    textured_meshes = {g.get("mesh") for g in source.iter("geom") if g.get("material") in textured_materials}
    for k, geom in enumerate(source.find("worldbody").iter("geom")):
        if not geom.get("name"):
            geom.set("name", f"{path.parent.name}_g{k}")
    for node in source.iter():
        if node.get("file"):
            node.set("file", str((path.parent / node.get("file")).resolve()))
            if node.tag == "mesh":
                node.set("file", render_lod_mesh(node.get("file"), textured=node.get("name") in textured_meshes))
        for attr in ("pos", "size"):
            if node.tag in ("body", "geom", "site") and node.get(attr):
                node.set(attr, " ".join(str(float(v) * scale) for v in node.get(attr).split()))
        if node.tag == "mesh":
            node.set("scale", " ".join(str(float(v) * scale) for v in node.get("scale", "1 1 1").split()))
    compiled = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    low, high = _collision_bounds(compiled)
    geoms = list(source.find("worldbody").iter("geom"))
    if library != "objaverse":
        geoms = _geoms_in_model_order(source.find("worldbody"))
    for geom, i in zip(geoms, range(compiled.ngeom)):
        collision = bool(compiled.geom_contype[i] or compiled.geom_conaffinity[i])
        geom.set("contype", "1" if collision else "0")
        geom.set("conaffinity", "1" if collision else "0")
        geom.set("density", "1000" if collision else "0")
        geom.attrib.pop("mass", None)
        if collision:
            geom.set("group", "3")
            geom.set("condim", "4")
            geom.set("friction", "1 .005 .0001")
            geom.set("solref", ".01 1")
            if rolling is not None:
                geom.set("condim", "6")
                geom.set("friction", f"1 .005 {rolling:g}")
    physical = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    density = 1000 * mass / physical.body_mass.sum()
    for geom in source.find("worldbody").iter("geom"):
        if geom.get("contype") == "1":
            geom.set("density", str(density))
    for node in source.iter():
        for attr in ("name", "class", "childclass", "mesh", "material", "texture"):
            if node.get(attr):
                node.set(attr, prefix + node.get(attr))
    return source, low, high


def insert_objaverse_body(
    scene: ET.Element, source: ET.Element, name: str, pos, quat=(1.0, 0.0, 0.0, 0.0), free: bool = True
):
    """Append a prepared object to ``scene`` as body ``name``, free (joint ``<name>_free``) or fixed; return it."""
    world, asset, defaults = scene.find("worldbody"), scene.find("asset"), scene.find("default")
    if asset is None:
        asset = ET.SubElement(scene, "asset")
    if defaults is None and source.find("default") is not None:
        defaults = ET.SubElement(scene, "default")
    asset.extend(deepcopy(list(source.find("asset"))))
    if source.find("default") is not None:
        defaults.extend(deepcopy(list(source.find("default"))))
    body = ET.SubElement(
        world,
        "body",
        name=name,
        pos=" ".join(str(float(v)) for v in pos),
        quat=" ".join(str(float(v)) for v in quat),
    )
    if free:
        ET.SubElement(body, "freejoint", name=f"{name}_free")
    body.extend(deepcopy(list(source.find("worldbody"))))
    return body
