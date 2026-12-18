"""Export a MuJoCo scene for Isaac Sim: geometry is written once, then only body poses change.

Used by the optional offline Isaac renderer (``scripts/tools/render_episode.py --renderer isaac``; the default is
plain MuJoCo). Isaac Sim runs in its own Python, so the renderer is a separate process. MuJoCo keeps doing the
physics; Isaac does none. The scene goes over as files in a content-addressed cache directory.
:class:`IsaacMirrorViewer` can also stream body poses as UDP datagrams to a live Isaac view (the same split as
ViserMujocoViewer's upload-once / pose-only updates); that live receiver is not part of this release.
"""

import hashlib
import json
import os
import shutil
import socket
import struct
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from cooke.runtime.render_materials import DEFAULT_TEXTURE_SIZE, geom_names, material_maps, pbr_material, subsurface_for


def geom_mesh(model: mujoco.MjModel, geom_id: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Return vertices/faces in the compiled geom frame (meters), or None for a plane."""
    import trimesh

    kind = model.geom_type[geom_id]
    size = model.geom_size[geom_id]
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        return None
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        va, vn = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        fa, fn = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
        return model.mesh_vert[va : va + vn].copy(), model.mesh_face[fa : fa + fn].copy()
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.apply_scale(size)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=24)
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[12, 12])
    else:
        raise ValueError(f"Unsupported MuJoCo geom type {kind}")
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32)


def textured_geom_mesh(model, geom_id, vertices, faces, *, texture_size=DEFAULT_TEXTURE_SIZE, pbr=True):
    """Preserve MuJoCo mesh UV seams and 2D textures in a GLB-ready mesh.

    MuJoCo indexes positions and UVs separately. Expand face corners before
    exporting so a shared vertex can have different UVs on either side of a seam.
    Procedural/cube textures continue to use the plain material-color fallback.
    With ``pbr`` the material's normal, occlusion/roughness/metallic and emissive
    layers travel along (see render_materials); textures are capped at
    ``texture_size`` pixels per edge for the browser payload.
    """
    import trimesh

    material = model.geom_matid[geom_id]
    kind = int(model.geom_type[geom_id])
    if material < 0 or kind not in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX):
        return None
    maps = material_maps(model, material, texture_size=texture_size, pbr=pbr)
    if maps is None:
        return None
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        uv_start = model.mesh_texcoordadr[mesh_id]
        if uv_start < 0:
            return None
        face_start = model.mesh_faceadr[mesh_id]
        uv_indices = model.mesh_facetexcoord[face_start : face_start + len(faces)].reshape(-1)
        if np.any(uv_indices < 0):
            return None
        uv = model.mesh_texcoord[uv_start + uv_indices].copy()
        uv[:, 1] = 1.0 - uv[:, 1]
    else:
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        uv_faces = []
        for triangle, axis in zip(triangles, np.argmax(np.abs(normals), axis=1)):
            axes = [i for i in range(3) if i != axis]
            coords = triangle[:, axes].copy()
            if not model.mat_texuniform[material]:
                coords /= 2 * model.geom_size[geom_id, axes]
            uv_faces.append(coords + 0.5)
        uv = np.concatenate(uv_faces)
    uv *= model.mat_texrepeat[material]
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=pbr_material(maps))
    return trimesh.Trimesh(
        vertices=vertices[faces.reshape(-1)],
        faces=np.arange(faces.size).reshape(-1, 3),
        visual=visual,
        process=False,
    )


@dataclass
class MirrorGeom:
    """A textured mesh that is not a MuJoCo geom but should follow a body in the mirror (e.g. the human avatar).

    vertices are in the body's frame; uv (per vertex, OBJ convention: v = 0 at the image bottom) and texture
    (an image file path) are optional. rgba tints a texture or colors an untextured mesh.
    """

    name: str
    body: int
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None = None
    texture: Path | None = None
    rgba: tuple = (1.0, 1.0, 1.0, 1.0)
    normal: Path | None = None
    alpha_mask: bool = False


def extra_geoms_hash(extra_geoms: Sequence[MirrorGeom], hidden_body_ids=()) -> bytes:
    """Digest of the non-MuJoCo meshes and hidden bodies, so their changes re-export the scene."""
    digest = hashlib.sha1(np.array(sorted(int(b) for b in hidden_body_ids), dtype=np.int64).tobytes())
    for geom in extra_geoms:
        digest.update(geom.name.encode())
        digest.update(np.int64(geom.body).tobytes())
        for array in (geom.vertices, geom.faces, geom.uv):
            if array is not None:
                digest.update(np.ascontiguousarray(array).tobytes())
        digest.update(np.asarray(geom.rgba, dtype=np.float64).tobytes())
        digest.update(b"alpha" if geom.alpha_mask else b"opaque")
        for path in (geom.texture, geom.normal):
            if path is not None:
                digest.update(Path(path).read_bytes())
    return digest.digest()


DEFAULT_MIRROR_PORT = 5556
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "cooke/isaac_mirror"
POSE_MAGIC = b"XRMP"
POSE_HEADER = struct.Struct("<4s16sII")
POSE_CHUNK = 2000
FORMAT_VERSION = 3
KEEP_SCENES = 3
SMOOTH_ANGLE_COS = np.cos(np.deg2rad(40.0))


def scene_hash(model: mujoco.MjModel, extra: bytes = b"") -> str:
    """Hash of everything the exported scene depends on, so an unchanged scene is exported once."""
    digest = hashlib.sha1(f"v{FORMAT_VERSION}".encode())
    digest.update(extra)
    for name in (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
        "geom_group",
        "geom_rgba",
        "geom_matid",
        "geom_dataid",
        "mat_rgba",
        "mat_texid",
        "mat_texrepeat",
        "mat_texuniform",
        "mesh_vert",
        "mesh_face",
        "mesh_texcoord",
        "body_pos",
        "body_quat",
        "body_parentid",
        "body_weldid",
        "body_mocapid",
        "tex_data" if hasattr(model, "tex_data") else "tex_rgb",
    ):
        digest.update(np.ascontiguousarray(getattr(model, name)).tobytes())
    return digest.hexdigest()


def _corner_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per-face-corner normals: smooth across shallow edges, flat across sharp ones (box corners stay crisp)."""
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    face_normals = np.nan_to_num(np.asarray(mesh.face_normals))
    corner = np.nan_to_num(np.asarray(mesh.vertex_normals))[faces]
    sharp = np.einsum("fcd,fd->fc", corner, face_normals) < SMOOTH_ANGLE_COS
    corner[sharp] = np.broadcast_to(face_normals[:, None, :], corner.shape)[sharp]
    return corner.reshape(-1, 3).astype(np.float32)


def export_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    out_dir: Path,
    extra_geoms: Sequence[MirrorGeom] = (),
    hidden_body_ids=(),
    *,
    pbr: bool = True,
    texture_size: int = DEFAULT_TEXTURE_SIZE,
    subsurface: bool = False,
    dynamic_geom_ids=(),
) -> None:
    """Write scene.json, meshes.npz and the textures for every visible geom.

    Body poses are taken from data: final for static bodies, a starting point for the streamed ones.
    Geoms of hidden bodies are left out; extra_geoms are appended with ids after MuJoCo's own geoms.
    With ``pbr`` each material's normal/occlusion-roughness-metallic/emissive layers are written next to
    its color texture; ``subsurface`` tags food geoms (by name) with scattering parameters for OmniSurface.
    ``dynamic_geom_ids`` are geoms whose colour, offset or size a replay changes per frame (hot-dog indicators, pour
    rope and beads): exported even while invisible (alpha 0) and tagged ``"dynamic": true``, meshed at their current
    ``geom_size`` (the replay scales relative to it).
    """
    hidden_body_ids = {int(b) for b in hidden_body_ids}
    dynamic_geom_ids = {int(g) for g in dynamic_geom_ids}
    arrays, geoms, textures = {}, [], {}

    def save_map(material_id: int, role: str, image) -> str:
        key = (int(material_id), role)
        if key not in textures:
            lossless = role != "color" or image.mode != "RGB"
            file_name = f"mat_{material_id}_{role}." + ("png" if lossless else "jpg")
            image.save(out_dir / file_name)
            textures[key] = file_name
        return textures[key]

    for geom_id in range(model.ngeom):
        if model.geom_group[geom_id] > 2 or int(model.geom_bodyid[geom_id]) in hidden_body_ids:
            continue
        rgba = model.geom_rgba[geom_id].copy()
        material_id = model.geom_matid[geom_id]
        if material_id >= 0:
            rgba = model.mat_rgba[material_id].copy()
        dynamic = geom_id in dynamic_geom_ids
        if (rgba[3] <= 0 or model.geom_rgba[geom_id, 3] <= 0) and not dynamic:
            continue
        try:
            mesh = geom_mesh(model, geom_id)
            if mesh is None:
                size = model.geom_size[geom_id]
                half = np.array([size[0] or 10.0, size[1] or 10.0])
                vertices = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
                vertices[:, :2] *= half
                faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
                textured = None
            else:
                vertices, faces = mesh
                textured = textured_geom_mesh(model, geom_id, vertices, faces, texture_size=texture_size, pbr=pbr)
        except ValueError as exc:
            warnings.warn(f"Skipping geom {geom_id}: {exc}", stacklevel=2)
            continue
        faces = np.asarray(faces, dtype=np.uint32).reshape(-1, 3)
        preset = subsurface_for(*geom_names(model, geom_id)) if subsurface else None
        entry = {
            "id": geom_id,
            "body": int(model.geom_bodyid[geom_id]),
            "pos": model.geom_pos[geom_id].tolist(),
            "quat": model.geom_quat[geom_id].tolist(),
            "rgba": [float(v) for v in rgba],
            "texture": None,
            "maps": {},
            "roughness": None,
            "metallic": None,
            "subsurface": None if preset is None else preset.as_dict(),
        }
        if dynamic:
            entry["dynamic"] = True
        arrays[f"v{geom_id}"] = np.asarray(vertices, dtype=np.float32)
        arrays[f"f{geom_id}"] = faces
        arrays[f"n{geom_id}"] = _corner_normals(vertices, faces)
        if textured is not None:
            pbr_material = textured.visual.material
            entry["texture"] = save_map(material_id, "color", pbr_material.baseColorTexture)
            for role, image in (
                ("normal", pbr_material.normalTexture),
                ("orm", pbr_material.metallicRoughnessTexture),
                ("emissive", pbr_material.emissiveTexture),
            ):
                if image is not None:
                    entry["maps"][role] = save_map(material_id, role, image)
            entry["roughness"] = float(pbr_material.roughnessFactor)
            entry["metallic"] = float(pbr_material.metallicFactor)
            arrays[f"uv{geom_id}"] = np.asarray(textured.visual.uv, dtype=np.float32)
        geoms.append(entry)
    extra_textures = {}
    for offset, extra in enumerate(extra_geoms):
        geom_id = int(model.ngeom) + offset
        vertices = np.asarray(extra.vertices, dtype=np.float32)
        faces = np.asarray(extra.faces, dtype=np.uint32).reshape(-1, 3)
        entry = {
            "id": geom_id,
            "body": int(extra.body),
            "pos": [0.0, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "rgba": [float(v) for v in extra.rgba],
            "texture": None,
            "name": extra.name,
            "maps": {},
            "roughness": None,
            "metallic": None,
            "subsurface": None,
            "alpha_mask": bool(extra.alpha_mask),
        }
        arrays[f"v{geom_id}"] = vertices
        arrays[f"f{geom_id}"] = faces
        arrays[f"n{geom_id}"] = _corner_normals(vertices, faces)

        def copied(path: Path) -> str:
            path = Path(path)
            if path not in extra_textures:
                file_name = f"extra_{len(extra_textures)}{path.suffix.lower()}"
                shutil.copyfile(path, out_dir / file_name)
                extra_textures[path] = file_name
            return extra_textures[path]

        if extra.texture is not None and extra.uv is not None:
            entry["texture"] = copied(extra.texture)
            if extra.normal is not None and pbr:
                entry["maps"]["normal"] = copied(extra.normal)
            arrays[f"uv{geom_id}"] = np.asarray(extra.uv, dtype=np.float32)[faces.reshape(-1)]
        geoms.append(entry)
    np.savez(out_dir / "meshes.npz", **arrays)

    used = sorted({g["body"] for g in geoms})
    moving = [b for b in used if model.body_weldid[b] != 0 or model.body_mocapid[b] >= 0]
    kitchen = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hri_kitchen") >= 0
    eye = [-1.8, -2.2, 1.5] if kitchen else (model.stat.center + np.array([1.6, -1.6, 0.8])).tolist()
    target = [1.3, 0.0, 0.0] if kitchen else model.stat.center.tolist()
    scene = {
        "version": FORMAT_VERSION if any(g.get("dynamic") for g in geoms) else 2,
        "bodies": [
            {
                "id": b,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "",
                "pos": data.xpos[b].tolist(),
                "quat": data.xquat[b].tolist(),
            }
            for b in used
        ],
        "moving": moving,
        "geoms": geoms,
        "camera": {"eye": eye, "target": target},
    }
    (out_dir / "scene.json").write_text(json.dumps(scene))


class IsaacMirrorViewer:
    """Publish MuJoCo body poses to a live Isaac Sim view (receiver not in this release), capped apart from control."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        port: int = DEFAULT_MIRROR_PORT,
        fps: float = 60.0,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        extra_geoms: Sequence[MirrorGeom] = (),
        hidden_body_ids=(),
        pbr: bool = True,
        texture_size: int = DEFAULT_TEXTURE_SIZE,
        subsurface: bool = False,
    ) -> None:
        """extra_geoms follow their bodies like geoms (see MirrorGeom); hidden_body_ids drop those bodies' geoms.

        pbr, texture_size and subsurface select the material detail exported for Isaac (see render_materials).
        """
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Isaac mirror FPS must be finite and positive")
        if not 1 <= port <= 65535:
            raise ValueError("Isaac mirror port must be between 1 and 65535")
        if not 64 <= int(texture_size) <= 8192:
            raise ValueError("texture_size must be between 64 and 8192")
        self.model, self.data = model, data
        self.period = 1.0 / fps
        self._next_publish = 0.0
        self._next_announce = 0.0
        self._ready = False
        extra_geoms, hidden_body_ids = tuple(extra_geoms), frozenset(int(b) for b in hidden_body_ids)
        extra = extra_geoms_hash(extra_geoms, hidden_body_ids) if extra_geoms or hidden_body_ids else b""
        extra += f"pbr={bool(pbr)} texture_size={int(texture_size)} subsurface={bool(subsurface)}".encode()
        self.hash = scene_hash(model, extra)
        self.scene_dir = Path(cache_dir) / self.hash
        if not (self.scene_dir / "scene.json").is_file():
            print(f"Isaac mirror: exporting scene geometry to {self.scene_dir} ...", flush=True)
            staging = self.scene_dir.with_name(f"{self.hash}.tmp{os.getpid()}")
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            try:
                mujoco.mj_kinematics(model, data)
                export_scene(
                    model,
                    data,
                    staging,
                    extra_geoms,
                    hidden_body_ids,
                    pbr=pbr,
                    texture_size=texture_size,
                    subsurface=subsurface,
                )
                shutil.rmtree(self.scene_dir, ignore_errors=True)
                staging.rename(self.scene_dir)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            scenes = sorted(
                (d for d in Path(cache_dir).iterdir() if (d / "scene.json").is_file()),
                key=lambda d: d.stat().st_mtime,
            )
            for stale in scenes[:-KEEP_SCENES]:
                shutil.rmtree(stale, ignore_errors=True)
        scene = json.loads((self.scene_dir / "scene.json").read_text())
        self._moving = np.array(scene["moving"], dtype=np.int64)
        self._announce = json.dumps({"type": "scene", "dir": str(self.scene_dir), "hash": self.hash}).encode()
        self._addr = ("127.0.0.1", port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        print(
            f"Isaac mirror: streaming {len(self._moving)} moving bodies to udp://127.0.0.1:{port} "
            f"({len(scene['geoms'])} geoms; the mirror loads the scene on first contact)",
            flush=True,
        )
        self.sync(force=True)

    def sync(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now < self._next_publish:
            return
        self._next_publish = now + self.period
        try:
            if now >= self._next_announce:
                self._next_announce = now + 1.0
                self._sock.sendto(self._announce, self._addr)
            self._poll_status()
            mujoco.mj_kinematics(self.model, self.data)
            poses = np.hstack([self.data.xpos[self._moving], self.data.xquat[self._moving]]).astype("<f4")
            tag = self.hash[:16].encode()
            for start in range(0, len(poses), POSE_CHUNK):
                chunk = poses[start : start + POSE_CHUNK]
                self._sock.sendto(POSE_HEADER.pack(POSE_MAGIC, tag, start, len(chunk)) + chunk.tobytes(), self._addr)
        except OSError:
            pass

    def _poll_status(self) -> None:
        for _ in range(16):
            try:
                message = json.loads(self._sock.recv(65535).decode())
            except (BlockingIOError, ConnectionError, ValueError):
                return
            if isinstance(message, dict) and message.get("hash") == self.hash:
                if message.get("type") == "ready" and not self._ready:
                    self._ready = True
                    print("Isaac mirror: scene loaded in Isaac Sim; open the WebRTC client to view it.", flush=True)
                elif message.get("type") == "error":
                    print(f"Isaac mirror: {message.get('message')}", flush=True)

    def close(self) -> None:
        self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()
