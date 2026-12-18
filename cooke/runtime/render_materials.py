"""Material data shared by the Viser and Isaac Sim exporters: PBR texture layers and food subsurface parameters.

MuJoCo 3.2.5+ lets an MJCF material carry several textures through ``<material><layer texture=... role=...>``
(roles rgb, normal, occlusion, roughness, metallic, orm, emissive). MuJoCo's own renderer ignores everything but
the color layer; the Viser (three.js) and Isaac Sim viewers consume the full set through this module, so a
scanned or Poly Haven asset keeps its normal, roughness and metallic detail. Subsurface parameters have no MJCF
representation; they are matched by geom, material or mesh name against the food registry below.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass

import mujoco
import numpy as np

ROLE = mujoco.mjtTextureRole
LEGACY_ROUGHNESS = 0.7
LEGACY_METALLIC = 0.0
DEFAULT_TEXTURE_SIZE = 1024


@dataclass
class MaterialMaps:
    """Texture maps of one MuJoCo material, resized for upload, in glTF packing."""

    base_color: object
    rgba: np.ndarray
    roughness: float
    metallic: float
    normal: object | None = None
    orm: object | None = None
    emissive: object | None = None

    @property
    def has_pbr_layers(self) -> bool:
        return any(image is not None for image in (self.normal, self.orm, self.emissive))


def texture_image(model: mujoco.MjModel, texture_id: int):
    """A MuJoCo 2D texture as a PIL image (L, RGB or RGBA)."""
    from PIL import Image

    height, width = int(model.tex_height[texture_id]), int(model.tex_width[texture_id])
    channels = int(model.tex_nchannel[texture_id]) if hasattr(model, "tex_nchannel") else 3
    start = model.tex_adr[texture_id]
    pixels = model.tex_data if hasattr(model, "tex_data") else model.tex_rgb
    pixels = pixels[start : start + height * width * channels].reshape(height, width, channels)
    return Image.fromarray(pixels[:, :, 0] if channels == 1 else pixels)


def role_texture(model: mujoco.MjModel, material_id: int, role) -> int:
    """Texture id bound to a material role, or -1; only 2D textures count."""
    slots = model.mat_texid[material_id]
    if np.ndim(slots):
        texture = int(slots[int(role)])
    else:
        texture = int(slots) if role == ROLE.mjTEXROLE_RGB else -1
    if texture < 0 or model.tex_type[texture] != mujoco.mjtTexture.mjTEXTURE_2D:
        return -1
    return texture


def material_maps(
    model: mujoco.MjModel, material_id: int, *, texture_size: int = DEFAULT_TEXTURE_SIZE, pbr: bool = True
) -> MaterialMaps | None:
    """Collect a material's color texture and, with ``pbr``, its normal/occlusion/roughness/metallic/emissive layers.

    Returns None when the material has no 2D color texture (callers then use the flat material color).
    """
    from PIL import Image

    color = role_texture(model, material_id, ROLE.mjTEXROLE_RGB)
    if color < 0:
        color = role_texture(model, material_id, ROLE.mjTEXROLE_RGBA)
    if color < 0:
        return None

    def fitted(texture: int):
        image = texture_image(model, texture)
        image.thumbnail((texture_size, texture_size))
        return image

    def scalar(value: float, texture_present: bool, legacy: float) -> float:
        if value >= 0:
            return float(value)
        return 1.0 if texture_present else legacy

    maps = MaterialMaps(
        base_color=fitted(color),
        rgba=np.asarray(model.mat_rgba[material_id], dtype=float),
        roughness=LEGACY_ROUGHNESS,
        metallic=LEGACY_METALLIC,
    )
    roughness_value = float(model.mat_roughness[material_id]) if hasattr(model, "mat_roughness") else -1.0
    metallic_value = float(model.mat_metallic[material_id]) if hasattr(model, "mat_metallic") else -1.0
    if not pbr:
        return maps
    normal = role_texture(model, material_id, ROLE.mjTEXROLE_NORMAL)
    if normal >= 0:
        maps.normal = fitted(normal).convert("RGB")
    emissive = role_texture(model, material_id, ROLE.mjTEXROLE_EMISSIVE)
    if emissive >= 0:
        maps.emissive = fitted(emissive).convert("RGB")
    orm = role_texture(model, material_id, ROLE.mjTEXROLE_ORM)
    channels = {
        name: role_texture(model, material_id, role)
        for name, role in (
            ("occlusion", ROLE.mjTEXROLE_OCCLUSION),
            ("roughness", ROLE.mjTEXROLE_ROUGHNESS),
            ("metallic", ROLE.mjTEXROLE_METALLIC),
        )
    }
    has_roughness_map = orm >= 0 or channels["roughness"] >= 0
    has_metallic_map = orm >= 0 or channels["metallic"] >= 0
    if orm >= 0:
        maps.orm = fitted(orm).convert("RGB")
    elif any(texture >= 0 for texture in channels.values()):
        size = None
        planes = {}
        for name, texture in channels.items():
            if texture >= 0:
                planes[name] = fitted(texture).convert("L")
                size = planes[name].size if size is None else size
        for name in channels:
            if name not in planes:
                planes[name] = Image.new("L", size, 255)
            elif planes[name].size != size:
                planes[name] = planes[name].resize(size)
        maps.orm = Image.merge("RGB", (planes["occlusion"], planes["roughness"], planes["metallic"]))
    maps.roughness = scalar(roughness_value, has_roughness_map, LEGACY_ROUGHNESS)
    maps.metallic = scalar(metallic_value, has_metallic_map, LEGACY_METALLIC)
    return maps


def pbr_material(maps: MaterialMaps, *, double_sided: bool = False):
    """A trimesh PBR material carrying every map, ready for GLB export."""
    import trimesh

    base = maps.base_color
    if base.mode == "RGB":
        base.format = "JPEG"
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=base,
        baseColorFactor=maps.rgba,
        metallicFactor=maps.metallic,
        roughnessFactor=maps.roughness,
        normalTexture=maps.normal,
        metallicRoughnessTexture=maps.orm,
        occlusionTexture=maps.orm,
        emissiveTexture=maps.emissive,
        emissiveFactor=np.array([1.0, 1.0, 1.0]) if maps.emissive is not None else None,
        doubleSided=double_sided,
    )


@dataclass(frozen=True)
class Subsurface:
    """Food subsurface scattering, in Isaac's OmniSurface terms plus a three.js translucency approximation."""

    scattering_color: tuple
    transmission_color: tuple
    scale: float
    weight: float
    transmission: float
    thickness: float
    attenuation_distance: float

    def as_dict(self) -> dict:
        return {
            "scattering_color": list(self.scattering_color),
            "transmission_color": list(self.transmission_color),
            "scale": self.scale,
            "weight": self.weight,
            "transmission": self.transmission,
            "thickness": self.thickness,
            "attenuation_distance": self.attenuation_distance,
        }


MEAT = Subsurface((0.85, 0.28, 0.22), (0.95, 0.55, 0.45), 0.6, 0.7, 0.12, 0.02, 0.01)
PRODUCE = Subsurface((0.9, 0.75, 0.35), (0.95, 0.85, 0.5), 0.4, 0.5, 0.08, 0.02, 0.008)
BAKED = Subsurface((0.95, 0.8, 0.55), (0.98, 0.9, 0.7), 0.8, 0.5, 0.05, 0.02, 0.01)
DAIRY = Subsurface((0.98, 0.95, 0.8), (1.0, 0.98, 0.9), 1.0, 0.6, 0.1, 0.02, 0.012)

FOOD_SUBSURFACE = (
    (re.compile(r"ribs|rib_rack|meat|steak|beef|chicken|fish|hot_?dog|sausage", re.IGNORECASE), MEAT),
    (
        re.compile(
            r"apple|banana|lemon|lime|kiwi|pear|pomegranate|avocado|onion|potato|ginger|lychee|orange|tomato|"
            r"peach|mango|tangerine|carrot|cucumber|corn|garlic|mushroom|squash|eggplant|pepper|broccoli|grape",
            re.IGNORECASE,
        ),
        PRODUCE,
    ),
    (re.compile(r"cake|croissant|bread|bun|bagel|baguette|donut|cupcake|waffle|cookie", re.IGNORECASE), BAKED),
    (re.compile(r"cheese|butter|milk|egg\b|tofu", re.IGNORECASE), DAIRY),
)


def subsurface_for(*names: str | None) -> Subsurface | None:
    """The food subsurface preset whose pattern matches any of the given names, or None."""
    for name in names:
        if not name:
            continue
        for pattern, preset in FOOD_SUBSURFACE:
            if pattern.search(name):
                return preset
    return None


def geom_names(model: mujoco.MjModel, geom_id: int) -> tuple[str, ...]:
    """Geom, material and mesh names that identify what a geom depicts."""
    names = [model.geom(geom_id).name]
    material_id = int(model.geom_matid[geom_id])
    if material_id >= 0:
        names.append(model.material(material_id).name)
    if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH:
        names.append(model.mesh(int(model.geom_dataid[geom_id])).name)
    return tuple(names)


def add_subsurface_extensions(glb: bytes, subsurface: Subsurface, ior: float = 1.4) -> bytes:
    """Give every material in a GLB the glTF transmission/volume/ior extensions three.js turns into translucency."""
    magic, _, _ = struct.unpack_from("<4sII", glb, 0)
    if magic != b"glTF":
        raise ValueError("not a binary glTF payload")
    json_length, json_type = struct.unpack_from("<II", glb, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("first GLB chunk is not JSON")
    document = json.loads(glb[20 : 20 + json_length])
    rest = glb[20 + json_length :]
    used = set(document.get("extensionsUsed", []))
    for material in document.get("materials", []):
        extensions = material.setdefault("extensions", {})
        extensions["KHR_materials_transmission"] = {"transmissionFactor": subsurface.transmission}
        extensions["KHR_materials_volume"] = {
            "thicknessFactor": subsurface.thickness,
            "attenuationColor": list(subsurface.scattering_color),
            "attenuationDistance": subsurface.attenuation_distance,
        }
        extensions["KHR_materials_ior"] = {"ior": ior}
        used.update(("KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"))
    document["extensionsUsed"] = sorted(used)
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    body = struct.pack("<II", len(encoded), json_type) + encoded + rest
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body
