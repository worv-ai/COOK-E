"""RoboDojo object assets as the layout editor places them: resting orientation and height above the table.

The layout editor (the web page the kitchen layouts were drawn in) records each object as category, instance, the
point on the table under it (x, y, table height z) and a yaw. Both its "Isaac assets" view (GLBs written by
scripts/tools/export_layout_assets.py) and the Isaac render (scripts/tools/render_layout.py) turn that into a
RoboDojo pose the same way:

  orientation  yaw about world z  *  the asset's resting orientation (metadata.json active.place.up.orientation, the
               converter's drop test; identity when the asset has none)
  position     (x, y, z + lift), lift = -(lowest point of the visible mesh once rested), so the object sits on z

Needs only pxr (usd-core in xr-robotics, Isaac's own pxr in the RoboDojo env) and numpy.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO_DIR = Path(__file__).resolve().parents[2]
RD_OBJECTS = REPO_DIR / "third_party" / "RoboDojo" / "Assets" / "Object" / "RoboDojo"
KINDS = ("Rigid", "Geometry", "Articulation", "Sliceable")


def usd_file(folder: Path) -> Path | None:
    for name in ("object.usdz", "object.usd"):
        if (folder / name).is_file():
            return folder / name
    return None


REST_OVERRIDES = {
    "camera_stand": [0.7071068, -0.7071068, 0.0, 0.0],
}


def rest_quat_wxyz(folder: Path) -> np.ndarray:
    """The asset's resting orientation (w, x, y, z), identity when its metadata has none."""
    if folder.parent.name in REST_OVERRIDES:
        return np.asarray(REST_OVERRIDES[folder.parent.name], float)
    path = folder / "metadata.json"
    if path.is_file():
        meta = json.loads(path.read_text())
        up = ((meta.get("active") or {}).get("place") or {}).get("up") if isinstance(meta.get("active"), dict) else None
        if up and up.get("orientation"):
            q = np.asarray(up["orientation"], float)
            return q / np.linalg.norm(q)
    return np.array([1.0, 0.0, 0.0, 0.0])


def rotation(quat_wxyz) -> Rotation:
    w, x, y, z = quat_wxyz
    return Rotation.from_quat([x, y, z, w])


def is_collision(prim) -> bool:
    return any(
        part.lower().startswith("collision") or part.lower() == "colliders"
        for part in prim.GetPath().pathString.split("/")
    )


def visible_meshes(stage):
    """The visible render meshes of an asset stage: (prim, 4x4 local-to-world as numpy, row-vector convention)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or is_collision(prim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if imageable.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        yield prim, np.asarray(cache.GetLocalToWorldTransform(prim), float)


def mesh_points(folder: Path) -> np.ndarray:
    """All visible mesh points of an asset in its own frame (metres)."""
    if (folder / "pieces.npz").is_file():
        arrays = np.load(folder / "pieces.npz")
        return np.concatenate([arrays[k] for k in arrays.files if "_v" in k or "_capv" in k])
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_file(folder)))
    scale = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    chunks = []
    for prim, M in visible_meshes(stage):
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], float).reshape(-1, 3)
        if len(points):
            chunks.append((np.c_[points, np.ones(len(points))] @ M)[:, :3] * scale)
    return np.concatenate(chunks) if chunks else np.zeros((1, 3))


def resting_lift(folder: Path, quat_wxyz=None) -> float:
    """Height of the asset's origin above the surface it rests on, in its resting orientation."""
    q = rest_quat_wxyz(folder) if quat_wxyz is None else quat_wxyz
    points = rotation(q).apply(mesh_points(folder))
    return float(-points[:, 2].min())


def placed_pose(folder: Path, x: float, y: float, z: float, yaw_deg: float) -> tuple[list, list]:
    """RoboDojo default_pos and default_ori (w, x, y, z) for an editor object record."""
    rest = rest_quat_wxyz(folder)
    x_, y_, z_, w_ = (Rotation.from_euler("z", yaw_deg, degrees=True) * rotation(rest)).as_quat()
    return [float(x), float(y), float(z) + resting_lift(folder, rest)], [float(w_), float(x_), float(y_), float(z_)]


