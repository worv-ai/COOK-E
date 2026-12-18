"""Scene look of the offline Isaac Sim episode render (``render_episode.py --renderer isaac --isaac-look studio``).

The ``classic`` look is the plain stage: an untextured dome at 600 plus one distant light per MuJoCo light.
``studio`` borrows RoboDojo's scene content (RoboDojo lights its Isaac tables with a textured Poly Haven dome and PBR
table/floor materials, and randomizes lights per episode):

- a textured dome light from a CC0 Poly Haven HDRI (``brown_photostudio_02`` by default, RoboDojo's own), visible
  through the kitchen's open sides and top;
- surface materials for the big kitchen surfaces, classified by MuJoCo material/texture name: roughness and
  metallic per class and a tangent-space normal map derived from each surface's own colour texture (RoboCasa
  kitchen textures are colour only, and a derived map lines up with the colour, unlike a stock brick/wood map);
- the RTX features RoboDojo turns on (reflections, translucency, indirect diffuse, ambient occlusion) and an
  exposure in EV;
- with a seed, a deterministic per-episode lighting variant: HDRI from a pool, dome rotation and intensity, and
  the colour temperature and strength of the MuJoCo key lights.

``robodojo`` rebuilds RoboDojo's own Isaac stage around the recorded scene (:func:`robodojo_stage`), so a scene on
RoboDojo's table (configs/kitchens/table.yaml) renders like RoboDojo's Isaac videos: its dome light (the brown_photostudio_02 4k HDRI at
1000, unrotated), its room (Simple_Room_nolight at scale 0.5, with the room's own RectLight) and ground cube in place
of the MuJoCo room, its mahogany table material, no MuJoCo key lights, and the RTX settings of its "quality" render
mode. The assets are read from third_party/RoboDojo by path. A scene without RoboDojo's table keeps its MuJoCo room and
key lights and only gets the dome and the RTX settings.

Everything here runs in the teleop env while the job is prepared; the Isaac script only reads ``job["look"]``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shutil
import urllib.request
import zlib

import numpy as np

from cooke.utils.path_utils import ASSET_PATH

LOOKS = ("classic", "studio", "robodojo")
DEFAULT_HDRI = "brown_photostudio_02"
HDRI_POOL = ("brown_photostudio_02", "lebombo", "lythwood_room", "studio_small_08", "comfy_cafe")
HDRI_ROOT = Path(ASSET_PATH).resolve() / "polyhaven" / "hdri"
POLYHAVEN_API = "https://api.polyhaven.com"
USER_AGENT = "cooke/1.0 (Poly Haven CC0 HDRI fetch)"


@dataclass(frozen=True)
class SurfacePreset:
    """Material values of one surface class; ``normal_strength`` 0 writes no normal map."""

    roughness: float
    metallic: float = 0.0
    normal_strength: float = 0.0


SURFACE_PRESETS = {
    "counter": SurfacePreset(roughness=0.22, normal_strength=0.6),
    "cabinet": SurfacePreset(roughness=0.5, normal_strength=1.0),
    "metal": SurfacePreset(roughness=0.3, metallic=1.0),
    "floor": SurfacePreset(roughness=0.55, normal_strength=2.0),
    "wall": SurfacePreset(roughness=0.85, normal_strength=3.0),
}


def classify_surface(material: str | None, texture: str | None) -> str | None:
    """Surface class of a kitchen geom from its MuJoCo material and colour texture names, or None (left alone)."""
    material, texture = (material or "").lower(), (texture or "").lower()
    if not material.startswith("kitchen_"):
        return None
    if "metals/" in texture or "handle" in material:
        return "metal"
    if "counter_top" in material or re.search(r"marble|granite", texture):
        return "counter"
    if "floor" in material:
        return "floor"
    if "wall" in material:
        return "wall"
    if re.search(r"cabinet|shelves|shelf|drawer|door|level\d", material):
        return "cabinet"
    return None


def height_normal_map(image, strength: float, blur: float = 1.0):
    """A tangent-space normal map (OpenGL, green up, as PIL RGB) from an image's luminance read as height.

    Darker texels (mortar, grain, grout) sit lower. ``strength`` scales the slopes; a flat image gives (128, 128, 255).
    """
    from PIL import Image, ImageFilter

    gray = image.convert("L")
    if blur > 0:
        gray = gray.filter(ImageFilter.GaussianBlur(blur))
    height = np.asarray(gray, dtype=np.float32) / 255.0
    d_col = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    d_row = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    scale = float(strength) * height.shape[1] / 64.0
    normal = np.stack([-d_col * scale, d_row * scale, np.ones_like(height)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return Image.fromarray(np.round((normal * 0.5 + 0.5) * 255.0).astype(np.uint8), "RGB")


def surface_overrides(model, scene_dir, out_dir) -> dict[str, dict]:
    """Per exported geom id (str): roughness, metallic and an optional normal map path for the classified surfaces.

    Normal maps are derived once per colour texture and strength into ``out_dir``; geoms whose export already has a
    normal map keep it.
    """
    import mujoco
    from PIL import Image

    scene_dir, out_dir = Path(scene_dir), Path(out_dir)
    scene = json.loads((scene_dir / "scene.json").read_text())
    overrides, written = {}, {}
    for geom in scene["geoms"]:
        if geom.get("dynamic"):
            continue
        material_id = int(model.geom_matid[geom["id"]])
        if material_id < 0:
            continue
        slots = model.mat_texid[material_id]
        texture_id = int(slots[1]) if np.ndim(slots) else int(slots)
        texture = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, texture_id) if texture_id >= 0 else None
        surface = classify_surface(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, material_id), texture)
        if surface is None:
            continue
        preset = SURFACE_PRESETS[surface]
        entry = {"surface": surface, "roughness": preset.roughness, "metallic": preset.metallic}
        color = geom.get("texture")
        if preset.normal_strength > 0 and color and "normal" not in (geom.get("maps") or {}):
            key = (color, preset.normal_strength)
            if key not in written:
                target = out_dir / f"{Path(color).stem}_normal_{preset.normal_strength:g}.png"
                if not target.is_file():
                    out_dir.mkdir(parents=True, exist_ok=True)
                    height_normal_map(Image.open(scene_dir / color), preset.normal_strength).save(
                        target, compress_level=1
                    )
                written[key] = str(target.resolve())
            entry["normal"] = written[key]
        overrides[str(geom["id"])] = entry
    return overrides


def fetch_hdri(name: str, resolution: str = "2k", root: Path = HDRI_ROOT) -> Path:
    """Local path of a Poly Haven HDRI (``<root>/<name>_<resolution>.hdr``), downloaded on first use.

    ``name`` may also be a path to an existing .hdr/.exr file, which is returned as is.
    """
    as_path = Path(name).expanduser()
    if as_path.suffix.lower() in (".hdr", ".exr"):
        if not as_path.is_file():
            raise FileNotFoundError(f"HDRI file not found: {as_path}")
        return as_path.resolve()
    target = Path(root) / f"{name}_{resolution}.hdr"
    if target.is_file():
        return target
    request = urllib.request.Request(f"{POLYHAVEN_API}/files/{name}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        files = json.load(response)
    try:
        url = files["hdri"][resolution]["hdr"]["url"]
    except KeyError:
        raise ValueError(f"Poly Haven has no {resolution} .hdr for {name!r}") from None
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response, open(partial, "wb") as handle:
        shutil.copyfileobj(response, handle)
    partial.rename(target)
    return target


@dataclass(frozen=True)
class Lighting:
    """Lighting of one render: dome HDRI, dome intensity/rotation, and the MuJoCo key lights' scale and colour."""

    hdri: str
    dome_intensity: float
    dome_rotation: float
    key_scale: float
    key_temperature: float | None


def lighting_variant(
    seed: int | None,
    episode: str,
    *,
    hdri: str | None = None,
    dome_intensity: float = 1000.0,
    pool: tuple[str, ...] = HDRI_POOL,
) -> Lighting:
    """The studio lighting of an episode. Without a seed the fixed default; with one a variant drawn from
    (seed, episode name), so every episode differs but a rerun renders the same. An explicit ``hdri`` is kept."""
    if seed is None:
        return Lighting(hdri or DEFAULT_HDRI, float(dome_intensity), 0.0, 1.0, None)
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(Path(episode).name.encode())])
    choice = str(pool[int(rng.integers(len(pool)))])
    return Lighting(
        hdri=hdri or choice,
        dome_intensity=round(float(dome_intensity * rng.uniform(0.7, 1.3)), 4),
        dome_rotation=round(float(rng.uniform(0.0, 360.0)), 2),
        key_scale=round(float(rng.uniform(0.5, 1.2)), 4),
        key_temperature=round(float(rng.uniform(3500.0, 7000.0)), 1),
    )


ROBODOJO_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "RoboDojo"
ROBODOJO_ASSETS = ROBODOJO_ROOT / "Assets"
ROBODOJO_HDRI = ROBODOJO_ASSETS / "Background" / "brown_photostudio_02_4k.hdr"
ROBODOJO_DOME_INTENSITY = 1000.0
ROBODOJO_ROOM = ROBODOJO_ASSETS / "Room" / "Simple_Room_nolight" / "simple_room_nolight.usd"
ROBODOJO_ROOM_SCALE = 0.5
ROBODOJO_GROUND_MDL = ROBODOJO_ASSETS / "Material" / "material_0564" / "Wood_Tiles_Fineline.mdl"
ROBODOJO_GROUND_SIZE = (7.0, 7.0, 0.1)
ROBODOJO_GROUND_TOP = ROBODOJO_GROUND_SIZE[2] / 2 * (1.0 - ROBODOJO_GROUND_SIZE[2] / 2)
ROBODOJO_TABLE_MDL = ROBODOJO_ASSETS / "Material" / "material_0122" / "Mahogany_Planks.mdl"
ROBODOJO_TABLE_TINT = 0.25
ROBODOJO_TABLE_CENTER = (0.0, -0.05, 0.925)
ROBODOJO_TABLE_HALF = (0.7, 0.55, 0.025)
ROBODOJO_RTX = {
    "/rtx/translucency/enabled": True,
    "/rtx/reflections/enabled": True,
    "/rtx/reflections/denoiser/enabled": True,
    "/rtx/directLighting/sampledLighting/enabled": True,
    "/rtx/sceneDb/ambientLightIntensity": 1.0,
    "/rtx/shadows/enabled": True,
    "/rtx/indirectDiffuse/enabled": True,
    "/rtx/indirectDiffuse/denoiser/enabled": True,
    "/rtx/ambientOcclusion/enabled": True,
    "/rtx/ambientOcclusion/denoiserMode": 0,
    "/rtx/raytracing/subpixel/mode": 1,
    "/rtx/raytracing/cached/enabled": True,
    "/rtx-transient/dlssg/enabled": False,
    "/rtx-transient/dldenoiser/enabled": True,
    "/rtx/post/dlss/execMode": 2,
}
ROBODOJO_RT_SUBFRAMES = 64
ROBODOJO_OFFLINE_RTX = {"/rtx-transient/dldenoiser/enabled": False}
KITCHEN_BODY = "hri_kitchen"
ROOM_BODY = re.compile(r"^kitchen_\w+_room_main$")


def room_geoms(model) -> list[int]:
    """Visible geoms (groups 0-2) of the kitchen room: the bodies RoboCasa builds from the layout's ``room:`` group
    (floor and walls, ``kitchen_<name>_room_main``)."""
    import mujoco

    found = []
    for geom in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])) or ""
        if model.geom_group[geom] <= 2 and ROOM_BODY.match(body):
            found.append(geom)
    return found


def robodojo_table(model, data) -> tuple[list[int], tuple | None]:
    """(geom ids, kitchen frame) of RoboDojo's table in a compiled kitchen whose kitchen frame is RoboDojo's world
    (configs/kitchens/table.yaml): counter-top geoms textured through the layout's ``counter_tops`` (material ``kitchen_*_top_look``, or
    that name plus hri_kitchen.COUNTER_COLOR_SUFFIX when a scenario colours the table) with RoboDojo's Table size at its
    centre, in the kitchen body's frame. The frame is (pos xyz, quat wxyz) of the kitchen body; ([], None) when the
    scene has no such table."""
    import mujoco

    from cooke.kitchen.hri_kitchen import COUNTER_COLOR_SUFFIX

    kitchen = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, KITCHEN_BODY)
    if kitchen < 0:
        return [], None
    origin, rotation = data.xpos[kitchen], data.xmat[kitchen].reshape(3, 3)
    found = []
    for geom in range(model.ngeom):
        material = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, int(model.geom_matid[geom])) or ""
        if not (
            material.startswith("kitchen_") and material.endswith(("_top_look", "_top_look" + COUNTER_COLOR_SUFFIX))
        ):
            continue
        if int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            continue
        centre = rotation.T @ (data.geom_xpos[geom] - origin)
        axes = rotation.T @ data.geom_xmat[geom].reshape(3, 3)
        half = np.abs(axes) @ model.geom_size[geom]
        if np.allclose(centre, ROBODOJO_TABLE_CENTER, atol=0.02) and np.allclose(half, ROBODOJO_TABLE_HALF, atol=0.02):
            found.append(geom)
    if not found:
        return [], None
    return found, (data.xpos[kitchen].tolist(), data.xquat[kitchen].tolist())


def robodojo_table_material(model, geom: int) -> dict | None:
    """``mdl_geoms`` entry of a RoboDojo table geom: RoboDojo's mahogany MDL; for a table a scenario coloured
    (hri_kitchen.scenario_colored) the scenario's colour wins: a tint (texture kept) multiplies the MDL's diffuse_tint
    as MuJoCo multiplies the texture, a plain colour (texture dropped) gets None (the exported plain colour stays)."""
    import mujoco

    from cooke.kitchen.hri_kitchen import scenario_colored

    entry = {"mdl": str(ROBODOJO_TABLE_MDL), "material": ROBODOJO_TABLE_MDL.stem, "name": "robodojo_table"}
    material = int(model.geom_matid[geom])
    if not scenario_colored(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, material)):
        return entry
    slots = model.mat_texid[material]
    if (int(slots[1]) if np.ndim(slots) else int(slots)) < 0:
        return None
    rgb = [round(float(v) * ROBODOJO_TABLE_TINT, 6) for v in model.mat_rgba[material][:3]]
    return dict(entry, name=f"robodojo_table_tint{geom}", inputs={"diffuse_tint": rgb})


def _compose(frame, local) -> list[float]:
    """World (x, y, z, qw, qx, qy, qz) of a pose given in ``frame`` ((pos, quat wxyz)); ``local`` is (pos, quat)."""
    import mujoco

    pos, quat = np.asarray(frame[0], float), np.asarray(frame[1], float)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    world = pos + rotation.reshape(3, 3) @ np.asarray(local[0], float)
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, quat, np.asarray(local[1], float))
    return [*world.tolist(), *out.tolist()]


def robodojo_stage(model) -> dict:
    """``look["stage"]`` of the robodojo look: what replaces the MuJoCo scene's room and table finish.

    With RoboDojo's table found (:func:`robodojo_table`): ``hide_geoms`` (the MuJoCo room), ``mdl_geoms`` (table geom
    id -> RoboDojo's table MDL, :func:`robodojo_table_material`), ``references`` (RoboDojo's room USD at its layout pose and scale, mapped from
    RoboDojo's world = the kitchen frame into the MuJoCo world) and ``ground`` (RoboDojo's ground cube and MDL).
    Without it, or without the RoboDojo assets: {} (the MuJoCo room stays)."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    tables, frame = robodojo_table(model, data)
    needed = (ROBODOJO_ROOM, ROBODOJO_GROUND_MDL, ROBODOJO_TABLE_MDL)
    if frame is None or not all(path.is_file() for path in needed):
        return {}
    identity = (1.0, 0.0, 0.0, 0.0)
    thickness, drop = ROBODOJO_GROUND_SIZE[2], ROBODOJO_GROUND_TOP
    return {
        "frame": [*frame[0], *frame[1]],
        "hide_geoms": room_geoms(model),
        "mdl_geoms": {str(g): entry for g in tables if (entry := robodojo_table_material(model, g)) is not None},
        "references": [
            {
                "name": "robodojo_room",
                "usd": str(ROBODOJO_ROOM),
                "pose": _compose(frame, ((0.0, 0.0, -drop), identity)),
                "scale": [ROBODOJO_ROOM_SCALE] * 3,
            }
        ],
        "ground": {
            "name": "robodojo_ground",
            "mdl": str(ROBODOJO_GROUND_MDL),
            "material": ROBODOJO_GROUND_MDL.stem,
            "pose": _compose(frame, ((0.0, 0.0, -thickness / 2), identity)),
            "size": list(ROBODOJO_GROUND_SIZE),
        },
    }


def robodojo_look(model, exposure: float = 0.0) -> dict:
    """``job["look"]`` of the robodojo look (see the module docstring)."""
    stage = robodojo_stage(model)
    if not ROBODOJO_HDRI.is_file():
        raise FileNotFoundError(f"RoboDojo's background HDRI is missing: {ROBODOJO_HDRI}")
    lighting = Lighting(str(ROBODOJO_HDRI), ROBODOJO_DOME_INTENSITY, 0.0, 0.0 if stage else 1.0, None)
    return {
        "name": "robodojo",
        "seed": None,
        "lighting": asdict(lighting),
        "hdri_path": str(ROBODOJO_HDRI),
        "hdri_background": True,
        "exposure": float(exposure),
        "surfaces": {},
        "rtx": dict(ROBODOJO_RTX),
        "rt_subframes": ROBODOJO_RT_SUBFRAMES,
        "offline_rtx": dict(ROBODOJO_OFFLINE_RTX),
        "stage": stage,
    }


def look_spec(
    look: str,
    model,
    scene_dir,
    out_dir,
    episode: str,
    *,
    hdri: str | None = None,
    hdri_intensity: float = 1000.0,
    exposure: float = 0.0,
    seed: int | None = None,
    hdri_background: bool = True,
) -> dict:
    """``job["look"]`` for the Isaac script: {} for classic, else HDRI path, lights, RTX features, surfaces. The
    robodojo look is RoboDojo's fixed stage (:func:`robodojo_look`): ``hdri``, ``hdri_intensity``, ``seed`` and
    ``hdri_background`` do not apply to it."""
    if look not in LOOKS:
        raise ValueError(f"look must be one of {LOOKS}")
    if look == "classic":
        return {}
    if look == "robodojo":
        return robodojo_look(model, exposure)
    lighting = lighting_variant(seed, episode, hdri=hdri, dome_intensity=hdri_intensity)
    return {
        "name": look,
        "seed": seed,
        "lighting": asdict(lighting),
        "hdri_path": str(fetch_hdri(lighting.hdri)),
        "hdri_background": bool(hdri_background),
        "exposure": float(exposure),
        "surfaces": surface_overrides(model, scene_dir, Path(out_dir) / "look"),
    }


def look_label(look: str, seed: int | None) -> str:
    """Suffix of the render label: '' for classic, '+studio', '+studio/s<seed>' or '+robodojo' (no variants)."""
    if look == "classic":
        return ""
    return f"+{look}" + ("" if seed is None or look == "robodojo" else f"/s{seed}")
