"""Export RoboDojo's assets as small GLBs for the layout editor's "Isaac assets" view.

Every object instance under third_party/RoboDojo/Assets/Object/RoboDojo/<Kind>/<category>/<id>/ (USD/USDZ meshes and
their base-colour textures; the pre-cut vegetables' pieces.npz), the ARX X5 arm in its start pose (all joints 0,
gripper open, Assets/Robots/x5/X5A.urdf + meshes), the human avatar in its rest pose (the Rocketbox avatar exported for
Isaac, ~/.cache/cooke/motion_human/avatar_Male_Adult_01) and RoboDojo's room (Simple_Room_nolight at
the scene's 0.5 scale), plus the table's wood texture.

Frames: each GLB is in three.js axes (x, z, -y of RoboDojo's world, the editor's toThree) with metres kept. Objects are
rested as layout_assets.placed_pose rests them (resting orientation applied, lowest point at y = 0, the asset origin
on the vertical axis), so the editor puts a GLB at the object's (x, y, table height) and turns it by the yaw.
Meshes are decimated with gltfpack (meshoptimizer, npm package "gltfpack"), textures shrunk to JPEG.

Run in the xr-robotics env (pxr from usd-core, trimesh, Pillow):
  ~/miniconda3/envs/xr-robotics/bin/python scripts/tools/export_layout_assets.py --out <dir> --gltfpack <path>
"""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR))

from cooke.kitchen.layout_assets import (  # noqa: E402
    KINDS,
    RD_OBJECTS,
    rest_quat_wxyz,
    rotation,
    usd_file,
    visible_meshes,
)

RD_ASSETS = REPO_DIR / "third_party" / "RoboDojo" / "Assets"
AVATAR = Path.home() / ".cache" / "cooke/motion_human/avatar_Male_Adult_01"
TO_THREE = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


class Part:
    """Triangles in world metres with per-corner UVs and normals and one material."""

    def __init__(self, positions, uvs, normals, color=(1, 1, 1, 1), image=None, metallic=0.0, roughness=0.6):
        self.positions = np.asarray(positions, np.float64).reshape(-1, 3)
        self.uvs = None if uvs is None else np.asarray(uvs, np.float64).reshape(-1, 2)
        self.normals = None if normals is None else np.asarray(normals, np.float64).reshape(-1, 3)
        self.color, self.image, self.metallic, self.roughness = list(color), image, metallic, roughness
        self.alpha_mask = False


def auto_normals(positions: np.ndarray, crease_deg: float = 40.0) -> np.ndarray:
    """Per-corner normals smoothed across faces that share a welded vertex and meet at less than ``crease_deg``."""
    tris = positions.reshape(-1, 3, 3)
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    _, pid = np.unique(np.round(positions / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    pid = pid.reshape(-1)
    face = np.repeat(np.arange(len(tris)), 3)
    order = np.argsort(pid, kind="stable")
    sp = pid[order]
    starts = np.searchsorted(sp, sp, side="left")
    ends = np.searchsorted(sp, sp, side="right")
    deg = ends - starts
    cos_crease = np.cos(np.radians(crease_deg))
    acc = np.zeros((len(order), 3))
    own = unit[face[order]]
    for j in range(int(deg.max())):
        valid = j < deg
        nb = face[order[np.minimum(starts + j, len(order) - 1)]]
        keep = valid & ((unit[nb] * own).sum(1) >= cos_crease)
        acc[keep] += fn[nb[keep]]
    out = np.zeros_like(acc)
    out[order] = acc
    bad = np.linalg.norm(out, axis=1) < 1e-20
    out[bad] = unit[face[bad]]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def read_asset_bytes(asset) -> bytes | None:
    """Bytes of an Sdf.AssetPath (inside a usdz package or on disk)."""
    resolved = getattr(asset, "resolvedPath", "") or ""
    if not resolved:
        return None
    if "[" in resolved and resolved.endswith("]"):
        package, inner = resolved[:-1].split("[", 1)
        with zipfile.ZipFile(package) as z:
            return z.read(inner)
    return Path(resolved).read_bytes() if Path(resolved).is_file() else None


def bound_material(prim):
    from pxr import UsdShade

    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if material:
        return material
    p = prim
    while p and p.GetPath().pathString != "/":
        rel = p.GetRelationship("material:binding")
        if rel and rel.GetTargets():
            target = prim.GetStage().GetPrimAtPath(rel.GetTargets()[0])
            if target:
                return UsdShade.Material(target)
        p = p.GetParent()
    return None


def material_props(material) -> dict:
    """Base colour (factor and texture bytes), metallic, roughness from UsdPreviewSurface or OmniPBR / gltf pbr MDL."""
    from pxr import Usd, UsdShade

    props = dict(color=[1.0, 1.0, 1.0, 1.0], image=None, metallic=0.0, roughness=0.6, uv_scale=(1.0, 1.0))
    if material is None:
        props["color"] = [0.75, 0.75, 0.75, 1.0]
        return props
    shaders = [UsdShade.Shader(p) for p in Usd.PrimRange(material.GetPrim()) if p.IsA(UsdShade.Shader)]

    def value(shader, name):
        inp = shader.GetInput(name)
        return inp.Get() if inp and not inp.HasConnectedSource() else None

    for sh in shaders:
        if sh.GetIdAttr().Get() == "UsdPreviewSurface":
            inp = sh.GetInput("diffuseColor")
            if inp and inp.HasConnectedSource():
                src = inp.GetConnectedSource()[0]
                tex = UsdShade.Shader(src.GetPrim())
                f = tex.GetInput("file")
                if f and f.Get():
                    props["image"] = read_asset_bytes(f.Get())
            elif inp and inp.Get() is not None:
                props["color"][:3] = list(inp.Get())
            opacity = value(sh, "opacity")
            if opacity is not None and float(opacity) < 0.99:
                props["color"][3] = max(float(opacity), 0.15)
            for key, name in (("metallic", "metallic"), ("roughness", "roughness")):
                v = value(sh, name)
                if v is not None:
                    props[key] = float(v)
            return props
    for sh in shaders:
        name = sh.GetPrim().GetName().lower()
        asset = sh.GetSourceAsset("mdl") if sh.GetImplementationSource() == "sourceAsset" else None
        if asset and "glass" in asset.path.lower():
            props["color"] = [0.9, 0.95, 1.0, 0.25]
        for key in ("diffuse_color_constant", "base_color_factor", "diffuse_tint"):
            v = value(sh, key)
            if v is not None and key != "diffuse_tint":
                props["color"][:3] = list(v)
        for key in ("diffuse_texture", "albedo_texture"):
            v = value(sh, key)
            if v and v.path:
                props["image"] = read_asset_bytes(v)
        if any(k in name for k in ("basecolor", "albedo", "diffuse")):
            v = value(sh, "texture")
            if v and v.path:
                props["image"] = read_asset_bytes(v)
        v = value(sh, "albedo_brightness")
        if v is not None:
            props["color"][:3] = [c * float(v) for c in props["color"][:3]]
        v = value(sh, "texture_scale")
        if v is not None:
            props["uv_scale"] = (float(v[0]), float(v[1]))
        for key in ("metallic_constant", "metallic_factor"):
            v = value(sh, key)
            if v is not None:
                props["metallic"] = float(v)
        for key in ("reflection_roughness_constant", "roughness_factor"):
            v = value(sh, key)
            if v is not None:
                props["roughness"] = float(v)
    return props


def uv_primvar(prim):
    from pxr import Sdf, UsdGeom

    api = UsdGeom.PrimvarsAPI(prim)
    best = None
    for pv in api.GetPrimvars():
        tn = pv.GetTypeName()
        if tn in (
            Sdf.ValueTypeNames.TexCoord2fArray,
            Sdf.ValueTypeNames.Float2Array,
            Sdf.ValueTypeNames.TexCoord2dArray,
        ):
            name = pv.GetPrimvarName()
            if best is None or name in ("st", "uv", "st0", "UVMap", "map1"):
                best = pv
    return best


def usd_parts(path: Path) -> list[Part]:
    from pxr import Usd, UsdGeom, UsdShade  # noqa: F401

    stage = Usd.Stage.Open(str(path))
    scale = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    parts, cache = [], {}
    for prim, M in visible_meshes(stage):
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], float).reshape(-1, 3)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
        if not len(points) or not len(counts):
            continue
        world = (np.c_[points, np.ones(len(points))] @ M)[:, :3] * scale
        flip = np.linalg.det(M[:3, :3]) < 0
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            flip = not flip
        offsets = np.r_[0, np.cumsum(counts)[:-1]]
        tri_face = np.repeat(np.arange(len(counts)), np.maximum(counts - 2, 0))
        k = np.concatenate([np.arange(1, c - 1) for c in counts if c >= 3]) if len(tri_face) else np.zeros(0, int)
        corners = np.stack([offsets[tri_face], offsets[tri_face] + k, offsets[tri_face] + k + 1], 1)
        if flip:
            corners = corners[:, [0, 2, 1]]
        uv = None
        pv = uv_primvar(prim)
        if pv is not None:
            data = pv.ComputeFlattened()
            if data is not None:
                data = np.asarray(data, float).reshape(-1, 2)
                interp = pv.GetInterpolation()
                if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(data) == len(points):
                    uv = data[indices[corners]]
                elif interp == UsdGeom.Tokens.faceVarying and len(data) == len(indices):
                    uv = data[corners]
        normals = None
        n_attr = mesh.GetNormalsAttr().Get()
        soup = len(points) == len(indices) and len(np.unique(points.round(7), axis=0)) < 0.6 * len(points)
        if n_attr is not None and len(n_attr) and not soup:
            n = np.asarray(n_attr, float).reshape(-1, 3)
            interp = mesh.GetNormalsInterpolation()
            R = np.linalg.inv(M[:3, :3]).T
            if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(n) == len(points):
                normals = n[indices[corners]] @ R
            elif interp == UsdGeom.Tokens.faceVarying and len(n) == len(indices):
                normals = n[corners] @ R
            if normals is not None and flip:
                pass
        groups = []
        subsets = UsdGeom.Subset.GetGeomSubsets(UsdGeom.Imageable(prim), elementType="face", familyName="materialBind")
        covered = np.zeros(len(counts), bool)
        for s in subsets:
            faces = np.asarray(s.GetIndicesAttr().Get() or [], int)
            covered[faces] = True
            groups.append((np.isin(tri_face, faces), bound_material(s.GetPrim())))
        groups.append((~covered[tri_face], bound_material(prim)))
        for mask, material in groups:
            if not mask.any():
                continue
            key = material.GetPath().pathString if material else None
            if key not in cache:
                cache[key] = material_props(material)
            props = cache[key]
            c = corners[mask]
            pos = world[indices[c]].reshape(-1, 3)
            part = Part(
                pos,
                None if uv is None else uv[mask].reshape(-1, 2) * np.asarray(props["uv_scale"]),
                None if normals is None else normals[mask].reshape(-1, 3),
                props["color"],
                props["image"] if uv is not None else None,
                props["metallic"],
                props["roughness"],
            )
            parts.append(part)
    return parts


def encode_image(data: bytes, max_px: int) -> tuple[bytes, str, bool]:
    """(bytes, mime, has_alpha): shrunk to ``max_px``, JPEG unless the alpha channel is used."""
    im = Image.open(io.BytesIO(data))
    im.load()
    alpha = im.mode in ("RGBA", "LA") and np.asarray(im.getchannel("A")).min() < 250
    im = im.convert("RGBA" if alpha else "RGB")
    if max(im.size) > max_px:
        s = max_px / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    buf = io.BytesIO()
    if alpha:
        im.save(buf, "PNG", optimize=True)
        return buf.getvalue(), "image/png", True
    im.save(buf, "JPEG", quality=82, optimize=True)
    return buf.getvalue(), "image/jpeg", False


def write_glb(parts: list[Part], out: Path, max_tex: int = 512, double_sided: bool = True) -> None:
    """Indexed glTF 2.0 binary, one primitive per part, positions/normals already in three.js axes."""
    blob = bytearray()
    views, accessors, materials, textures, images, prims = [], [], [], [], [], []
    image_index = {}

    def add_view(data: bytes, target=None) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, kind: str, ctype: int, target, minmax=False) -> int:
        acc = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype, "count": len(arr), "type": kind}
        if minmax:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    for part in parts:
        if not len(part.positions):
            continue
        pos = part.positions @ TO_THREE.T
        nrm = part.normals @ TO_THREE.T if part.normals is not None else None
        if nrm is None or not np.isfinite(nrm).all():
            nrm = auto_normals(pos)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
        uv = None
        if part.uvs is not None and part.image is not None:
            uv = np.c_[part.uvs[:, 0], 1.0 - part.uvs[:, 1]]
        key = np.c_[
            np.round(pos / 1e-7), np.round(nrm * 1e4), np.round(uv * 1e5) if uv is not None else np.zeros((len(pos), 0))
        ]
        _, first, inverse = np.unique(key.astype(np.int64), axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        attrs = {
            "POSITION": add_accessor(pos[first].astype(np.float32), "VEC3", 5126, 34962, minmax=True),
            "NORMAL": add_accessor(nrm[first].astype(np.float32), "VEC3", 5126, 34962),
        }
        if uv is not None:
            attrs["TEXCOORD_0"] = add_accessor(uv[first].astype(np.float32), "VEC2", 5126, 34962)
        idx = add_accessor(inverse.astype(np.uint32), "SCALAR", 5125, 34963)
        mat = {
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(c) for c in part.color[:4]],
                "metallicFactor": float(min(part.metallic, 1.0)),
                "roughnessFactor": float(min(max(part.roughness, 0.05), 1.0)),
            },
            "doubleSided": double_sided,
        }
        if uv is not None:
            img_key = hashlib.sha1(part.image).hexdigest()
            if img_key not in image_index:
                data, mime, alpha = encode_image(part.image, max_tex)
                images.append({"bufferView": add_view(data), "mimeType": mime})
                textures.append({"source": len(images) - 1})
                image_index[img_key] = (len(textures) - 1, alpha)
            tex, alpha = image_index[img_key]
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex}
            if alpha or part.alpha_mask:
                mat["alphaMode"], mat["alphaCutoff"] = "MASK", 0.5
        if part.color[3] < 0.99 and "alphaMode" not in mat:
            mat["alphaMode"] = "BLEND"
        materials.append(mat)
        prims.append({"attributes": attrs, "indices": idx, "material": len(materials) - 1})
    gltf = {
        "asset": {"version": "2.0", "generator": "export_layout_assets.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": out.stem}],
        "meshes": [{"primitives": prims}],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if images:
        gltf["images"], gltf["textures"] = images, textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        for t in textures:
            t["sampler"] = 0
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    with open(out, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


def simplify(raw: Path, out: Path, gltfpack: str, tris: int, target: int) -> None:
    """Decimate with gltfpack (attribute-aware quadric simplification) and quantise the vertex streams
    (KHR_mesh_quantization + KHR_texture_transform, both read by three r128's GLTFLoader)."""
    ratio = min(1.0, target / max(tris, 1))
    cmd = [gltfpack, "-i", str(raw), "-o", str(out)]
    if ratio < 0.999:
        cmd += ["-si", f"{ratio:.4f}"] + (["-sa"] if ratio < 0.25 else [])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def rest_parts(parts: list[Part], quat_wxyz) -> list[Part]:
    """Rotate into the resting orientation and drop the lowest point to z = 0 (origin kept on the vertical axis)."""
    R = rotation(quat_wxyz).as_matrix()
    for p in parts:
        p.positions = p.positions @ R.T
        if p.normals is not None:
            p.normals = p.normals @ R.T
    low = min(p.positions[:, 2].min() for p in parts if len(p.positions))
    for p in parts:
        p.positions[:, 2] -= low
    return parts


def sliceable_parts(folder: Path) -> list[Part]:
    meta = json.loads((folder / "meta.json").read_text())
    arrays = np.load(folder / "pieces.npz")
    images = [(folder / t).read_bytes() for t in meta["textures"]]
    parts = []
    for k, piece in enumerate(meta["pieces"]):
        for i in range(piece["parts"]):
            if f"p{k}_v{i}" not in arrays.files:
                continue
            v, f = arrays[f"p{k}_v{i}"], arrays[f"p{k}_f{i}"]
            uv = arrays[f"p{k}_uv{i}"][f].reshape(-1, 2) if f"p{k}_uv{i}" in arrays.files else None
            parts.append(Part(v[f].reshape(-1, 3), uv, None, image=images[i] if uv is not None else None))
        for c in range(piece["caps"]):
            v, f = arrays[f"p{k}_capv{c}"], arrays[f"p{k}_capf{c}"]
            parts.append(Part(v[f].reshape(-1, 3), None, None, color=list(meta["flesh_rgb"]) + [1.0]))
    return parts


ARM_COLORS = {
    "base_link": 0.06,
    "link1": 0.06,
    "link2": 0.06,
    "link3": 0.86,
    "link4": 0.06,
    "link5": 0.06,
    "link6": 0.06,
    "link7": 0.06,
    "link8": 0.06,
    "camera_base": 0.35,
    "camera": 0.08,
}
ARM_START = {"joint7": 0.044, "joint8": 0.044}


def _rpy(rpy) -> np.ndarray:
    return Rotation.from_euler("xyz", rpy).as_matrix()


def arm_parts() -> list[Part]:
    import trimesh

    urdf = RD_ASSETS / "Robots" / "x5" / "X5A.urdf"
    root = ET.parse(urdf).getroot()
    T = {"base_link": np.eye(4)}
    joints = root.findall("joint")
    pending = list(joints)
    while pending:
        for j in list(pending):
            parent, child = j.find("parent").get("link"), j.find("child").get("link")
            if parent not in T:
                continue
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0").split())] if o is not None else [0, 0, 0]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0").split())] if o is not None else [0, 0, 0]
            A = np.eye(4)
            A[:3, :3], A[:3, 3] = _rpy(rpy), xyz
            q = ARM_START.get(j.get("name"), 0.0)
            axis_el = j.find("axis")
            axis = np.array([float(v) for v in axis_el.get("xyz").split()]) if axis_el is not None else np.zeros(3)
            Q = np.eye(4)
            if j.get("type") == "prismatic":
                Q[:3, 3] = axis * q
            elif j.get("type") in ("revolute", "continuous"):
                Q[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
            T[child] = T[parent] @ A @ Q
            pending.remove(j)
    parts = []
    for link in root.findall("link"):
        name = link.get("name")
        vis = link.find("visual")
        if vis is None or name not in T:
            continue
        o = vis.find("origin")
        V = np.eye(4)
        if o is not None:
            V[:3, :3] = _rpy([float(v) for v in o.get("rpy", "0 0 0").split()])
            V[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        mesh_file = urdf.parent / vis.find("geometry/mesh").get("filename")
        loaded = trimesh.load(mesh_file, force="mesh")
        if mesh_file.suffix.lower() == ".glb":
            loaded.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        M = T[name] @ V
        v = (np.c_[loaded.vertices, np.ones(len(loaded.vertices))] @ M.T)[:, :3]
        g = ARM_COLORS.get(name, 0.1)
        parts.append(Part(v[loaded.faces].reshape(-1, 3), None, None, color=[g, g, g, 1.0], roughness=0.45))
    return parts


def avatar_parts() -> list[Part]:
    meta = json.loads((AVATAR / "parts.json").read_text())
    meshes = np.load(AVATAR / "meshes.npz")
    parts = []
    for i, piece in enumerate(meta["skin_pieces"]):
        v, f, uv = meshes[f"sv{i}"], meshes[f"sf{i}"], meshes[f"suv{i}"]
        image = (AVATAR / piece["texture"]).read_bytes()
        if piece["alpha_mask"]:
            image = encode_image(image, 512)[0]
        p = Part(v[f].reshape(-1, 3), uv[f].reshape(-1, 2), None, image=image)
        p.roughness, p.alpha_mask = 0.8, bool(piece["alpha_mask"])
        parts.append(p)
    low = min(p.positions[:, 2].min() for p in parts)
    for p in parts:
        p.positions[:, 2] -= low
    return parts


def room_parts() -> list[Part]:
    parts = usd_parts(RD_ASSETS / "Room" / "Simple_Room_nolight" / "simple_room_nolight.usd")
    for p in parts:
        p.positions = p.positions * 0.5
    return parts


def glb_to_web(glb: Path) -> list[Path]:
    """Rewrite a GLB as files a claude.ai artifact serves: <name>.json (glTF with its geometry buffer as a base64 data
    URI) and its pictures as <name>_<k>.jpg/.png beside it. three's GLTFLoader reads the JSON the same way."""
    data = glb.read_bytes()
    js_len = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + js_len])
    blob = data[20 + js_len + 8 :]
    image_views = {img["bufferView"] for img in gltf.get("images", []) if "bufferView" in img}
    written, remap, out = [], {}, bytearray()
    for i, view in enumerate(gltf["bufferViews"]):
        if i in image_views:
            continue
        while len(out) % 4:
            out.append(0)
        chunk = blob[view.get("byteOffset", 0) : view.get("byteOffset", 0) + view["byteLength"]]
        remap[i] = dict(view, byteOffset=len(out))
        out.extend(chunk)
    for k, img in enumerate(gltf.get("images", [])):
        if "bufferView" not in img:
            continue
        view = gltf["bufferViews"][img["bufferView"]]
        ext = ".png" if img.get("mimeType") == "image/png" else ".jpg"
        path = glb.with_name(f"{glb.stem}_{k}{ext}")
        path.write_bytes(blob[view.get("byteOffset", 0) : view.get("byteOffset", 0) + view["byteLength"]])
        written.append(path)
        gltf["images"][k] = {"uri": path.name}
    order = sorted(remap)
    index = {old: new for new, old in enumerate(order)}
    gltf["bufferViews"] = [remap[i] for i in order]
    for acc in gltf.get("accessors", []):
        if "bufferView" in acc:
            acc["bufferView"] = index[acc["bufferView"]]
    gltf["buffers"] = [
        {"byteLength": len(out), "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(out)).decode()}
    ]
    target = glb.with_suffix(".json")
    target.write_text(json.dumps(gltf, separators=(",", ":")))
    return [target] + written


def export(
    name: str, parts: list[Part], out_dir: Path, gltfpack: str, target: int, max_tex: int, manifest: dict, **info
):
    parts = [p for p in parts if len(p.positions)]
    tris = sum(len(p.positions) // 3 for p in parts)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.glb"
        write_glb(parts, raw, max_tex=max_tex)
        final = out_dir / f"{name}.glb"
        simplify(raw, final, gltfpack, tris, target)
    lo = np.min([p.positions.min(0) for p in parts], 0)
    hi = np.max([p.positions.max(0) for p in parts], 0)
    manifest[name] = dict(
        file=f"{out_dir.name}/{name}.glb",
        bytes=final.stat().st_size,
        source_tris=int(tris),
        textured=any(p.image is not None and p.uvs is not None for p in parts),
        bbox_min=[round(float(v), 4) for v in lo],
        bbox_max=[round(float(v), 4) for v in hi],
        **info,
    )
    print(f"{name:32s} {tris:7d} tris -> {final.stat().st_size / 1024:7.1f} KB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="folder for <name>.glb files and manifest.json")
    parser.add_argument("--gltfpack", required=True, help="gltfpack executable (npm i gltfpack)")
    parser.add_argument("--target-tris", type=int, default=9000, help="per object after decimation")
    parser.add_argument("--max-tex", type=int, default=512, help="object texture size (px)")
    parser.add_argument("--only", default="", help="comma list of names (e.g. bowl_00001,x5,human) to export")
    parser.add_argument(
        "--web",
        action="store_true",
        help="also write each GLB as .json + pictures (claude.ai artifacts do not serve .glb); the manifest points there",
    )
    args = parser.parse_args()
    out = Path(args.out).resolve()
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    only = set(filter(None, args.only.split(",")))
    jobs = []
    for kind in KINDS:
        for folder in sorted((RD_OBJECTS / kind).glob("*/*")):
            if folder.is_dir():
                jobs.append((f"{folder.parent.name}_{folder.name}", kind, folder))
    for name, kind, folder in jobs:
        if only and name not in only:
            continue
        try:
            if kind == "Sliceable":
                parts = rest_parts(sliceable_parts(folder), [1.0, 0, 0, 0])
            else:
                path = usd_file(folder)
                if path is None:
                    continue
                parts = rest_parts(usd_parts(path), rest_quat_wxyz(folder))
            target = args.target_tris * (2 if kind in ("Articulation", "Geometry") else 1)
            export(name, parts, assets, args.gltfpack, target, args.max_tex, manifest, kind=kind)
        except Exception as exc:
            print(f"{name}: FAILED {type(exc).__name__}: {exc}", flush=True)
    if not only or "x5" in only:
        export("x5", arm_parts(), assets, args.gltfpack, 24000, args.max_tex, manifest, kind="robot")
    if (not only or "human" in only) and AVATAR.is_dir():
        export("human", avatar_parts(), assets, args.gltfpack, 12000, 1024, manifest, kind="human")
    if not only or "room" in only:
        export("room", room_parts(), assets, args.gltfpack, 30000, 1024, manifest, kind="room")
    if not only or "table_wood" in only:
        data, _, _ = encode_image(
            (RD_ASSETS / "Material" / "material_0122" / "Mahogany_Planks_BaseColor.png").read_bytes(), 1024
        )
        (assets / "table_wood.jpg").write_bytes(data)
        manifest["table_wood"] = dict(file="assets/table_wood.jpg", bytes=len(data), kind="texture")
    if not only or "studio_env" in only:
        import cv2

        hdr = cv2.imread(
            str(RD_ASSETS / "Background" / "brown_photostudio_02_4k.hdr"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR
        )
        hdr = cv2.resize(hdr, (1024, 512), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
        ldr = np.clip((hdr / (1.0 + hdr)) ** (1 / 2.2) * 255.0, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(ldr).save(buf, "JPEG", quality=85)
        (assets / "studio_env.jpg").write_bytes(buf.getvalue())
        manifest["studio_env"] = dict(file="assets/studio_env.jpg", bytes=len(buf.getvalue()), kind="texture")
    if args.web:
        for name, entry in manifest.items():
            glb = out / entry["file"].replace(".json", ".glb")
            if glb.suffix == ".glb" and glb.is_file() and (not only or name in only):
                files = glb_to_web(glb)
                entry["file"] = f"assets/{files[0].name}"
                entry["web_files"] = [f"assets/{f.name}" for f in files]
                entry["bytes"] = sum(f.stat().st_size for f in files)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    total = sum(v["bytes"] for v in manifest.values())
    print(f"{len(manifest)} files, {total / 1e6:.2f} MB -> {out}")


if __name__ == "__main__":
    main()
