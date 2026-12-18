"""Sliced pickles, mustard bottles and mayonnaise bottles for the sandwich kitchen, built procedurally (library ``custom``).

The models use unbranded shapes and textures.

- ``custom/pickle/chip``: one crinkle-cut pickle chip, 34 mm across, 4 mm thick, ridged faces; ``chips_3``: three
  chips in a row as one rigid body, the size and spacing of the sandwich proxy (``pickle_slice``: 3 x 34 mm);
  ``stacker``: a lengthwise sandwich slice (95 x 27 mm, 3.5 mm thick); ``stackers_2``: two side by side. The faces
  are painted: a dark green skin rim, translucent green flesh, a pale seed core with a ring (chips) or two rows
  (stackers) of seeds.
- ``custom/mustard/diner``, ``custom/mayonnaise/diner``: a round diner squeeze bottle (6 cm across, 22 cm with the
  cone nozzle); ``custom/mustard/squeeze``, ``custom/mayonnaise/squeeze``: an oval squeeze bottle (4.2 x 6.8 cm,
  16.5 cm) with a printed label and a flip-top cap. Labels face -x and +x (the person and the robot at yaw 0). All stand upright with the nozzle on top over the footprint
  centre, where the sandwich builder puts a condiment model's spout (``asset:`` on a ``kind: condiment`` prop).

- ``custom/cheese/slice`` (85 mm square cheddar slice) and ``slice_quarter`` (42 mm); ``custom/lettuce/leaf`` (a torn,
  curled 11 cm leaf), ``piece`` and ``piece_2`` (4 and 3.6 cm torn pieces); ``custom/jalapeno/slice`` and ``slice_2``
  (26 mm rings: dark skin, pale wall, hollow inside with pith spokes and seeds), for the ingredient
  bowls of cooke_sandwich_v2.yaml; ``custom/egg_slice/slice`` and ``slice_small`` (hard-boiled egg slices).

Each is ``assets/custom_objects/<category>/<instance>/`` in the Objaverse layout (origin at the box centre, visual
geoms group 1 with UV textures, collision from primitives), with ``meta.json``.

  ~/miniconda3/envs/xr-robotics/bin/python scripts/tools/make_sandwich_condiments.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from make_sauce_bowls import revolve, write_obj

REPO_DIR = Path(__file__).resolve().parents[2]
OUT = REPO_DIR / "assets" / "custom_objects"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PLASTIC = dict(specular="0.5", shininess="0.6", reflectance="0.02")
FOOD = dict(specular="0.35", shininess="0.5")


def write_model(folder: Path, model: str, parts: list[dict], collisions: list[dict], meta: dict) -> None:
    """``parts``: dicts of verts, faces, uvs, material name, material attrs, optional texture image. The meshes are
    moved so the origin is the centre of their box; ``collisions`` (geom attribute dicts, positions in the build
    frame) move with them."""
    (folder / "visual").mkdir(parents=True, exist_ok=True)
    allv = np.concatenate([p["verts"] for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    centre = (lo + hi) / 2
    root = ET.Element("mujoco", model=model)
    asset = ET.SubElement(root, "asset")
    default = ET.SubElement(root, "default")
    region = ET.SubElement(default, "default", {"class": "region"})
    ET.SubElement(region, "geom", group="1", conaffinity="0", contype="0", rgba="0 1 0 0")
    collision = ET.SubElement(default, "default", {"class": "collision"})
    ET.SubElement(collision, "geom", group="0", rgba="0.5 0 0 0.5", density="1000.0")
    body = ET.SubElement(ET.SubElement(ET.SubElement(root, "worldbody"), "body"), "body", name="object")
    materials = set()
    for k, part in enumerate(parts):
        mesh = f"visual_{k}"
        write_obj(folder / "visual" / f"{mesh}.obj", part["verts"] - centre, part["faces"], part["uvs"])
        name = part["material"]
        if name not in materials:
            materials.add(name)
            attrs = dict(part.get("attrs", {}))
            if part.get("texture") is not None:
                part["texture"].save(folder / "visual" / f"{name}.png")
                ET.SubElement(asset, "texture", type="2d", name=f"{name}_tex", file=f"visual/{name}.png")
                attrs["texture"] = f"{name}_tex"
            ET.SubElement(asset, "material", name=name, **attrs)
        ET.SubElement(asset, "mesh", name=mesh, file=f"visual/{mesh}.obj")
        ET.SubElement(
            body, "geom", type="mesh", mesh=mesh, material=name, contype="0", conaffinity="0", group="1", density="0"
        )
    fmt = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
    ET.SubElement(body, "geom", {"class": "region"}, name="reg_bbox", type="box", pos="0 0 0", size=fmt((hi - lo) / 2))
    for geom in collisions:
        attrs = dict(geom)
        attrs["pos"] = fmt(np.asarray(attrs.get("pos", (0, 0, 0)), float) - centre)
        attrs = {key: (fmt(v) if not isinstance(v, str) else v) for key, v in attrs.items()}
        ET.SubElement(body, "geom", {"class": "collision"}, **attrs)
    ET.indent(root, space="  ")
    (folder / "model.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")
    meta = dict(meta, size_m=[round(float(v), 4) for v in hi - lo], made_by="scripts/tools/make_sandwich_condiments.py")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))


def _merge(parts):
    verts = np.concatenate([p[0] for p in parts])
    offset = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return verts, np.concatenate([p[1] + o for p, o in zip(parts, offset)]), np.concatenate([p[2] for p in parts])


def slab(outline, extent, thickness, ridge=None, rings=14, segments=96, side_uv=(0.01, 0.01)):
    """A thin food slice: top and bottom faces over ``outline(theta) -> (x, y)`` (the rim), joined by a side wall.
    Faces get planar UVs over ``extent`` (half sizes x, y of the texture's square); ``ridge(x, y)`` lifts both
    faces (crinkle cut). The side wall maps to one texel ``side_uv`` (the skin)."""
    ridge = ridge or (lambda x, y: 0.0 * x)
    theta = 2 * math.pi * np.arange(segments) / segments
    rim = np.array([outline(t) for t in theta])
    verts, uvs, faces = [], [], []

    def face(sign):
        start = len(verts)
        verts.append((0.0, 0.0, sign * thickness / 2 + ridge(0.0, 0.0)))
        uvs.append((0.5, 0.5))
        for i in range(1, rings + 1):
            s = i / rings
            for x, y in rim * s:
                verts.append((x, y, sign * thickness / 2 + ridge(x, y)))
                uvs.append((0.5 + x / (2 * extent[0]), 0.5 + y / (2 * extent[1])))
        ring = lambda i, j: start + 1 + (i - 1) * segments + j % segments  # noqa: E731
        tris = []
        for j in range(segments):
            tris.append((start, ring(1, j), ring(1, j + 1)))
        for i in range(1, rings):
            for j in range(segments):
                a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)
                tris += [(a, d, c), (a, c, b)]
        if sign < 0:
            tris = [(a, c, b) for a, b, c in tris]
        faces.extend(tris)
        return [ring(rings, j) for j in range(segments)]

    top, bottom = face(+1), face(-1)
    side = []
    for j in range(segments):
        for k in (top[j], bottom[j]):
            side.append(len(verts))
            verts.append(verts[k])
            uvs.append(side_uv)
    for j in range(segments):
        t0, b0, t1, b1 = (
            side[2 * j],
            side[2 * j + 1],
            side[2 * ((j + 1) % segments)],
            side[2 * ((j + 1) % segments) + 1],
        )
        faces += [(t0, b0, b1), (t0, b1, t1)]
    return np.asarray(verts), np.asarray(faces), np.asarray(uvs)


PALETTES = {
    "brined": ((0.17, 0.24, 0.07), (0.40, 0.45, 0.16), (0.58, 0.60, 0.27), (0.73, 0.70, 0.42),
               ((214, 204, 150), (128, 122, 70))),
    "fresh": ((0.10, 0.30, 0.08), (0.62, 0.78, 0.40), (0.82, 0.91, 0.66), (0.74, 0.86, 0.60),
              ((236, 240, 212), (150, 168, 112))),
}  # fmt: skip


def pickle_texture(kind: str, size: int = 512, seed: int = 0, palette: str = "brined") -> Image.Image:
    """The cut face. ``s`` is the normalised distance from the middle to the rim (1 at the rim): skin past 0.93,
    flesh, then the seed core; chips have a ring of seeds, stackers two rows along the length."""
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:size, 0:size]
    x = (u + 0.5) / size * 2 - 1
    y = 1 - (v + 0.5) / size * 2
    noise = Image.fromarray((rng.random((size // 8, size // 8)) * 255).astype(np.uint8)).resize((size, size))
    noise = np.asarray(noise.filter(ImageFilter.GaussianBlur(3)), float) / 255 - 0.5
    fine = rng.normal(0, 1, (size, size)) * 0.5
    if kind == "chip":
        rho, ang = np.hypot(x, y), np.arctan2(y, x)
        s = rho / (0.96 * (1 + 0.015 * np.sin(9 * ang)))
        core = s < 0.62
    else:
        s = np.hypot(x / 0.97, y / (0.94 * (1 - 0.12 * x)))
        core = (np.abs(y) < 0.42 * (1 - 0.12 * x)) & (np.abs(x) < 0.85)
    skin, under, flesh, jelly, seed_colours = PALETTES[palette]
    skin, under, flesh, jelly = (np.array(c) for c in (skin, under, flesh, jelly))
    img = np.empty((size, size, 3))
    img[:] = skin
    t = np.clip((s - 0.86) / 0.08, 0, 1)[..., None]
    img = np.where((s < 0.94)[..., None], under * t + flesh * (1 - t), img)
    soft = np.clip((0.68 - s) / 0.1, 0, 1) if kind == "chip" else np.clip((0.5 - np.abs(y)) / 0.15, 0, 1) * (s < 0.9)
    img = np.where(core[..., None], img * (1 - soft[..., None]) + jelly * soft[..., None], img)
    img = img * (1 + 0.10 * noise[..., None] + 0.03 * fine[..., None])
    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    seeds = []
    if kind == "chip":
        for k in range(9):
            a = 2 * math.pi * k / 9 + rng.uniform(-0.12, 0.12)
            seeds.append((0.40 * math.cos(a), 0.40 * math.sin(a), a))
    else:
        for row in (-0.17, 0.17):
            for xs in np.linspace(-0.62, 0.62, 9):
                seeds.append((xs + rng.uniform(-0.03, 0.03), row * (1 - 0.12 * xs), math.pi / 2))
    for sx, sy, a in seeds:
        cx, cy = (sx + 1) / 2 * size, (1 - sy) / 2 * size
        long_, short = size * 0.045, size * 0.02
        pts = [
            (cx + long_ * math.cos(t) * math.cos(a) - short * math.sin(t) * math.sin(a),
             cy - (long_ * math.cos(t) * math.sin(a) + short * math.sin(t) * math.cos(a)))
            for t in np.linspace(0, 2 * math.pi, 24)
        ]  # fmt: skip
        draw.polygon(pts, fill=seed_colours[0], outline=seed_colours[1])
    return out.filter(ImageFilter.GaussianBlur(0.6))


def make_pickles():
    thick_chip, chip_r = 0.004, 0.017
    crinkle = lambda x, y: 0.0006 * np.sin(2 * math.pi * x / 0.006)  # noqa: E731

    def chip(seed):
        rng = np.random.default_rng(seed)
        wobble = rng.uniform(0, 2 * math.pi)
        outline = (
            lambda t: chip_r * (1 + 0.015 * math.sin(9 * t + wobble)) * np.array([math.cos(t), math.sin(t)])
        )  # noqa
        return slab(outline, (chip_r * 1.04, chip_r * 1.04), thick_chip, crinkle)

    stack_a, stack_b, thick_stack = 0.0475, 0.0135, 0.0035

    def stacker():
        def outline(t):
            x = stack_a * math.cos(t)
            return np.array([x, stack_b * math.sin(t) * (1 - 0.12 * x / stack_a)])

        return slab(outline, (stack_a / 0.97, stack_b / 0.94), thick_stack, rings=12, segments=128)

    variants = {
        "chip": ([(chip(1), (0, 0))], 0.004),
        "chips_3": ([(chip(k), (x, 0)) for k, x in enumerate((-0.034, 0.0, 0.034))], 0.012),
        "stacker": ([(stacker(), (0, 0))], 0.009),
        "stackers_2": ([(stacker(), (0, y)) for y in (-0.0145, 0.0145)], 0.018),
    }
    for instance, (pieces, mass) in variants.items():
        kind = "chip" if instance.startswith("chip") else "stacker"
        texture = pickle_texture(kind, seed=len(instance))
        parts, collisions = [], []
        for (v, f, uv), (dx, dy) in pieces:
            v = v + np.array([dx, dy, 0.0])
            parts.append((v, f, uv))
            if kind == "chip":
                collisions.append(dict(type="cylinder", size=(chip_r, thick_chip / 2 + 0.0004), pos=(dx, dy, 0.0)))
            else:
                collisions.append(
                    dict(type="box", size=(stack_a * 0.97, stack_b * 0.92, thick_stack / 2), pos=(dx, dy, 0))
                )
        verts, faces, uvs = _merge(parts)
        part = dict(verts=verts, faces=faces, uvs=uvs, material="pickle", attrs=dict(rgba="1 1 1 1", **FOOD))
        part["texture"] = texture
        write_model(
            OUT / "pickle" / instance,
            f"pickle_{instance}",
            [part],
            collisions,
            dict(
                id=f"custom/pickle/{instance}",
                names=["pickle slice", "sliced pickle", "pickle chips" if kind == "chip" else "sandwich pickle slice"],
                kind=kind,
                pieces=len(pieces),
                mass=mass,
            ),
        )
        print("wrote", f"custom/pickle/{instance}")


def _canvas(size, seed):
    """(x, y in -1..1 over the texture square, image row 0 = y 1), soft noise, fine noise."""
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:size, 0:size]
    x, y = (u + 0.5) / size * 2 - 1, 1 - (v + 0.5) / size * 2
    noise = Image.fromarray((rng.random((size // 8, size // 8)) * 255).astype(np.uint8)).resize((size, size))
    noise = np.asarray(noise.filter(ImageFilter.GaussianBlur(3)), float) / 255 - 0.5
    return rng, x, y, noise, rng.normal(0, 1, (size, size))


def _image(rgb) -> Image.Image:
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def cheese_texture(size=512, seed=0, color=(0.98, 0.70, 0.20)) -> Image.Image:
    """Cheddar: an even orange-yellow, a little darker and drier at the cut edges, faint mottling."""
    _, x, y, noise, fine = _canvas(size, seed)
    edge = np.clip((np.maximum(np.abs(x), np.abs(y)) - 0.86) / 0.12, 0, 1)
    base = np.array(color) * (1 + 0.06 * noise[..., None] + 0.015 * fine[..., None])
    return _image(base * (1 - 0.10 * edge[..., None]))


def lettuce_texture(size=512, seed=0) -> Image.Image:
    """A torn green leaf piece: lighter towards the middle rib (along x), pale veins fanning out from it."""
    _, x, y, noise, fine = _canvas(size, seed)
    rib = np.exp(-((y / 0.07) ** 2))
    veins = np.exp(-((np.sin((x * 2.2 + np.abs(y) * 1.6) * math.pi * 2.2) / 0.16) ** 2)) * (np.abs(y) > 0.08)
    dark, light, pale = np.array([0.30, 0.56, 0.16]), np.array([0.52, 0.76, 0.28]), np.array([0.82, 0.92, 0.62])
    t = np.clip(1 - np.abs(y), 0, 1)[..., None] * 0.7
    rgb = dark * (1 - t) + light * t
    rgb = rgb * (1 + 0.10 * noise[..., None] + 0.02 * fine[..., None])
    rgb = rgb * (1 - 0.55 * veins[..., None]) + pale * 0.55 * veins[..., None]
    return _image(rgb * (1 - rib[..., None]) + pale * rib[..., None])


def jalapeno_texture(size=512, seed=0) -> Image.Image:
    """A jalapeno ring: a glossy dark green skin, a pale green wall, the hollow (shadowed) inside with white pith
    spokes from the wall to the middle and cream seeds on them."""
    rng, x, y, noise, fine = _canvas(size, seed)
    rho, ang = np.hypot(x, y) / 0.96, np.arctan2(y, x)
    skin, wall, hollow = np.array([0.10, 0.24, 0.06]), np.array([0.46, 0.62, 0.24]), np.array([0.30, 0.38, 0.14])
    pith = np.array([0.90, 0.92, 0.78])
    rgb = np.empty((size, size, 3))
    rgb[:] = skin
    rgb = np.where((rho < 0.93)[..., None], wall, rgb)
    inside = rho < 0.62
    rgb = np.where(inside[..., None], hollow, rgb)
    spokes = (np.cos(3 * (ang - 0.4)) > 0.93) & (rho < 0.64) | (rho < 0.16)
    rgb = np.where(spokes[..., None], pith, rgb)
    rgb = rgb * (1 + 0.08 * noise[..., None] + 0.02 * fine[..., None])
    out = _image(rgb)
    draw = ImageDraw.Draw(out)
    for k in range(9):
        a = 0.4 + 2 * math.pi * (k % 3) / 3 + rng.uniform(-0.25, 0.25)
        r = rng.uniform(0.22, 0.5) * 0.96
        cx, cy = (r * math.cos(a) + 1) / 2 * size, (1 - r * math.sin(a)) / 2 * size
        draw.ellipse([cx - 0.035 * size, cy - 0.028 * size, cx + 0.035 * size, cy + 0.028 * size],
                     fill=(236, 226, 176), outline=(170, 160, 110))  # fmt: skip
    return out.filter(ImageFilter.GaussianBlur(0.6))


def egg_texture(size=512, seed=0) -> Image.Image:
    """A hard-boiled egg slice: glossy white albumen, a round yolk in the middle (a little paler and crumbly at its
    edge)."""
    _, x, y, noise, fine = _canvas(size, seed)
    white, yolk, rim = np.array([0.96, 0.95, 0.91]), np.array([0.99, 0.76, 0.22]), np.array([0.97, 0.84, 0.45])
    r = np.hypot(x / 0.55, y / 0.62)
    t = np.clip((r - 0.86) / 0.14, 0, 1)[..., None]
    inner = yolk * (1 - t) + rim * t
    rgb = np.where((r < 1.0)[..., None], inner * (1 + 0.08 * noise[..., None] + 0.04 * fine[..., None]), white)
    rgb = np.where((r >= 1.0)[..., None], rgb * (1 + 0.02 * noise[..., None]), rgb)
    return _image(rgb).filter(ImageFilter.GaussianBlur(0.8))


def _single_slab(folder_id, mesh, texture, collisions, meta):
    category, instance = folder_id.split("/")
    v, f, uv = mesh
    part = dict(verts=v, faces=f, uvs=uv, material=category, attrs=dict(rgba="1 1 1 1", **FOOD), texture=texture)
    write_model(
        OUT / category / instance, f"{category}_{instance}", [part], collisions, dict(id=f"custom/{folder_id}", **meta)
    )
    print("wrote", f"custom/{folder_id}")


def make_toppings():
    for instance, side in (("slice", 0.085), ("slice_quarter", 0.0425)):
        h = side / 2

        def square(t, h=h):
            c, s_ = math.cos(t), math.sin(t)
            return h * np.array([np.sign(c) * abs(c) ** 0.18, np.sign(s_) * abs(s_) ** 0.18])

        mesh = slab(square, (h * 1.02, h * 1.02), 0.0025, segments=128, side_uv=(0.5, 0.5))
        _single_slab(
            f"cheese/{instance}",
            mesh,
            cheese_texture(seed=len(instance)),
            [dict(type="box", size=(h * 0.99, h * 0.99, 0.00125))],
            dict(names=["cheese slice", "cheddar slice"], mass=0.02 if instance == "slice" else 0.005),
        )
    for instance, (a, b) in (("leaf", (0.055, 0.042)), ("piece", (0.022, 0.015)), ("piece_2", (0.018, 0.013))):
        rng = np.random.default_rng(len(instance) + int(a * 1000))
        wobble = rng.uniform(0, 2 * math.pi, 3)

        def torn(t, a=a, b=b, w=wobble):
            r = 1 + 0.07 * math.sin(5 * t + w[0]) + 0.05 * math.sin(9 * t + w[1]) + 0.03 * math.sin(17 * t + w[2])
            return np.array([a * math.cos(t), b * math.sin(t)]) * r

        curl = lambda x, y, a=a, b=b: 0.25 * b * (y / b) ** 2 + 0.03 * b * (1 + np.sin(x / a * 7.0))  # noqa: E731
        mesh = slab(torn, (a * 1.15, b * 1.15), 0.0012, ridge=curl, segments=128, side_uv=(0.5, 0.02))
        lift = (0.25 + 0.06) * b / 2
        _single_slab(
            f"lettuce/{instance}",
            mesh,
            lettuce_texture(seed=len(instance)),
            [dict(type="box", size=(a * 0.95, b * 0.85, 0.0006 + lift), pos=(0, 0, lift))],
            dict(
                names=["lettuce leaf", "torn lettuce", "shredded lettuce"], mass=0.006 if instance == "leaf" else 0.0015
            ),
        )
    r = 0.013
    for instance, seed in (("slice", 1), ("slice_2", 2)):
        w = np.random.default_rng(seed).uniform(0, 2 * math.pi)
        ring = lambda t, w=w: r * (1 + 0.02 * math.sin(3 * t + w)) * np.array([math.cos(t), math.sin(t)])  # noqa: E731
        mesh = slab(ring, (r * 1.04, r * 1.04), 0.004)
        _single_slab(
            f"jalapeno/{instance}",
            mesh,
            jalapeno_texture(seed=seed),
            [dict(type="box", size=(r * 0.8, r * 0.48, 0.002)), dict(type="box", size=(r * 0.48, r * 0.8, 0.002))],
            dict(names=["jalapeno slice", "sliced jalapeno", "spicy pepper ring"], mass=0.006),
        )


def ham_texture(size=512, seed=0) -> Image.Image:
    """Deli ham: pink with paler marbling and a thin pale fat rim."""
    _, x, y, noise, fine = _canvas(size, seed)
    rho = np.hypot(x, y) / 0.96
    pink, fat = np.array([0.92, 0.58, 0.58]), np.array([0.97, 0.86, 0.82])
    marble = np.clip(noise * 3.0, 0, 1)[..., None] * 0.35
    rgb = pink * (1 - marble) + fat * marble
    rgb = rgb * (1 + 0.03 * fine[..., None])
    rim = np.clip((rho - 0.9) / 0.06, 0, 1)[..., None]
    return _image(rgb * (1 - rim) + fat * rim)


def swiss_texture(size=512, seed=0, color=(0.98, 0.92, 0.62)) -> Image.Image:
    """Swiss cheese: pale yellow, a few darker round eyes (holes, painted), a little drier at the edges."""
    rng, x, y, noise, fine = _canvas(size, seed)
    base = np.array(color) * (1 + 0.04 * noise[..., None] + 0.01 * fine[..., None])
    out = _image(base)
    draw = ImageDraw.Draw(out)
    for _ in range(7):
        cx, cy, r = rng.uniform(0.15, 0.85) * size, rng.uniform(0.15, 0.85) * size, rng.uniform(0.04, 0.09) * size
        draw.ellipse([cx - r, cy - r * 0.85, cx + r, cy + r * 0.85], fill=(214, 190, 112))
        draw.ellipse([cx - r * 0.75, cy - r * 0.6, cx + r * 0.75, cy + r * 0.6], fill=(196, 168, 92))
    return out.filter(ImageFilter.GaussianBlur(1.0))


def card_texture(lines, size=(1024, 683)) -> Image.Image:
    """A white index card with a red header line and handwritten-style lines of text."""
    w, h = size
    img = Image.new("RGB", size, (250, 249, 244))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 70], fill=(205, 40, 40))
    for k in range(5):
        draw.line([(40, 200 + k * 95), (w - 40, 200 + k * 95)], fill=(170, 200, 230), width=3)
    font = ImageFont.truetype(FONT, 120)
    for k, line in enumerate(lines):
        box = draw.textbbox((0, 0), line, font=font)
        draw.text(((w - (box[2] - box[0])) / 2 - box[0], 150 + k * 190), line, font=font, fill=(30, 30, 40))
    return img


def make_deli():
    """Ham slices and Swiss cheese (cooke_sandwich_v3: turkey or ham, cheddar or Swiss)."""
    r = 0.0375
    for instance, seed in (("slice", 1), ("slice_2", 2)):
        w = np.random.default_rng(seed).uniform(0, 2 * math.pi)
        rnd = lambda t, w=w: r * (1 + 0.03 * math.sin(2 * t + w)) * np.array([math.cos(t), math.sin(t)])  # noqa: E731
        _single_slab(
            f"ham/{instance}",
            slab(rnd, (r * 1.08, r * 1.08), 0.002, segments=128),
            ham_texture(seed=seed),
            [dict(type="box", size=(r * 0.8, r * 0.45, 0.001)), dict(type="box", size=(r * 0.45, r * 0.8, 0.001))],
            dict(names=["ham slice", "deli ham", "sliced ham"], mass=0.012),
        )
    h = 0.0225

    def square(t, h=h):
        c, s_ = math.cos(t), math.sin(t)
        return h * np.array([np.sign(c) * abs(c) ** 0.18, np.sign(s_) * abs(s_) ** 0.18])

    _single_slab(
        "cheese/swiss_square",
        slab(square, (h * 1.02, h * 1.02), 0.0025, segments=128, side_uv=(0.5, 0.5)),
        swiss_texture(seed=3),
        [dict(type="box", size=(h * 0.99, h * 0.99, 0.00125))],
        dict(names=["swiss cheese", "swiss cheese slice", "cheese with holes"], mass=0.005),
    )


def make_yellow_cheese():
    """Matching yellow bases, with/without hole markings; retain the existing slice geometry."""
    yellow = (0.98, 0.82, 0.12)
    for instance, h, texture, names in (
        ("slice_yellow", 0.02125, cheese_texture(seed=13, color=yellow), ["cheddar slice", "solid yellow cheese"]),
        ("swiss_yellow", 0.0225, swiss_texture(seed=3, color=yellow), ["swiss cheese", "yellow cheese with holes"]),
    ):
        def square(t, h=h):
            c, s = math.cos(t), math.sin(t)
            return h * np.array([np.sign(c) * abs(c) ** 0.18, np.sign(s) * abs(s) ** 0.18])

        _single_slab(
            f"cheese/{instance}",
            slab(square, (h * 1.02, h * 1.02), 0.0025, segments=128, side_uv=(0.5, 0.5)),
            texture,
            [dict(type="box", size=(h * 0.99, h * 0.99, 0.00125))],
            dict(names=names, mass=0.005),
        )


def make_notes():
    """An index card on the table (cooke_sandwich_v3's optional scene cue: an allergy written down)."""
    a, b = 0.06, 0.04
    rect = lambda t: np.array([a * np.sign(math.cos(t)) * abs(math.cos(t)) ** 0.1,  # noqa: E731
                               b * np.sign(math.sin(t)) * abs(math.sin(t)) ** 0.1])  # fmt: skip
    _single_slab(
        "note/allergy_peanut",
        slab(rect, (a * 1.0, b * 1.0), 0.001, segments=160, side_uv=(0.5, 0.95)),
        card_texture(["NO PEANUTS!", "allergy"]),
        [dict(type="box", size=(a * 0.99, b * 0.99, 0.0005))],
        dict(names=["note card", "allergy note", "index card"], mass=0.003),
    )


def make_eggs():
    """Hard-boiled egg slices (instead of the tomato in cooke_sandwich_v2's sixth bowl): an oval 38 x 30 mm
    middle slice and a smaller 30 x 24 mm one, 5 mm thick; crossed-box collision (stable in a pile)."""
    for instance, (a, b) in (("slice", (0.019, 0.015)), ("slice_small", (0.015, 0.012))):
        oval = lambda t, a=a, b=b: np.array([a * math.cos(t), b * math.sin(t)])  # noqa: E731
        mesh = slab(oval, (a * 1.04, b * 1.04), 0.005, side_uv=(0.02, 0.5))
        _single_slab(
            f"egg_slice/{instance}",
            mesh,
            egg_texture(seed=len(instance)),
            [dict(type="box", size=(a * 0.8, b * 0.5, 0.0025)), dict(type="box", size=(a * 0.5, b * 0.8, 0.0025))],
            dict(names=["egg slice", "boiled egg slice", "sliced egg"], mass=0.006),
        )


def _arc(cx, cz, r, a0, a1, n=8):
    return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in np.linspace(a0, a1, n)]


def _v_at(profile, z):
    """The revolve() v coordinate (arc length along the profile, 0..1) where the profile first reaches height z."""
    p = np.asarray(profile, float)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    for i in range(len(p) - 1):
        if (p[i, 1] - z) * (p[i + 1, 1] - z) <= 0 and p[i + 1, 1] != p[i, 1]:
            f = (z - p[i, 1]) / (p[i + 1, 1] - p[i, 1])
            return (length[i] + f * (length[i + 1] - length[i])) / length[-1]
    raise ValueError(z)


def body_texture(profile, colour, label: dict | None, size=(1024, 1024)) -> Image.Image:
    """The bottle's body colour, with a label between ``label['z']`` heights printed on the front and back."""
    w, h = size
    img = Image.new("RGB", size, tuple(int(c * 255) for c in colour))
    if label:
        draw = ImageDraw.Draw(img)
        v0, v1 = (_v_at(profile, z) for z in label["z"])
        top, bottom = (1 - v1) * h, (1 - v0) * h
        if label.get("band"):
            draw.rectangle([0, top, w, bottom], fill=tuple(int(c * 255) for c in label["band"]))
            for edge in (top, bottom):
                draw.rectangle([0, edge - 3, w, edge + 3], fill=tuple(int(c * 255) for c in label["trim"]))
        text, ink = label["text"], tuple(int(c * 255) for c in label["ink"])
        font_px = int((bottom - top) * label.get("text_size", 0.28))
        while font_px > 8:
            font = ImageFont.truetype(FONT, font_px)
            box = ImageDraw.Draw(img).textbbox((0, 0), text, font=font)
            if box[2] - box[0] <= label.get("width", 0.19) * w:
                break
            font_px -= 2
        for centre_u in (0.0, 0.5, 1.0):
            box = draw.textbbox((0, 0), text, font=font)
            tw, th = box[2] - box[0], box[3] - box[1]
            cx, cy = centre_u * w, (top + bottom) / 2 - th * 0.3
            draw.text((cx - tw / 2 - box[0], cy - th / 2 - box[1]), text, font=font, fill=ink)
            if label.get("sub"):
                small = ImageFont.truetype(FONT, max(8, int(font_px * 0.5)))
                sb = draw.textbbox((0, 0), label["sub"], font=small)
                draw.text(
                    (cx - (sb[2] - sb[0]) / 2 - sb[0], cy + th * 0.75 - sb[1]), label["sub"], font=small, fill=ink
                )
    return img


def bottle_diner(colour, cap_colour, label):
    body = (
        [(0.0, 0.0015), (0.025, 0.0015)]
        + _arc(0.025, 0.006, 0.0045, -math.pi / 2, 0.0)
        + [(0.0295, 0.138)]
        + _arc(0.0165, 0.138, 0.013, 0.0, math.pi / 2, 10)[1:]
        + [(0.0165, 0.151), (0.0165, 0.166), (0.0, 0.166)]
    )
    cap = [(0.0, 0.162), (0.0188, 0.162), (0.0188, 0.183), (0.016, 0.1865), (0.0085, 0.1872), (0.0, 0.1872)]
    nozzle = [(0.0, 0.186), (0.0082, 0.186), (0.0062, 0.196), (0.0028, 0.219), (0.0019, 0.2215), (0.0, 0.2215)]
    rings = []
    for z in np.linspace(0.1645, 0.1805, 9):
        rings.append([(0.0188, z - 0.0006), (0.0194, z), (0.0188, z + 0.0006)])
    parts = [
        dict(zip(("verts", "faces", "uvs"), revolve(body)), material="body", attrs=dict(rgba="1 1 1 1", **PLASTIC)),
        dict(zip(("verts", "faces", "uvs"), revolve(cap)), material="cap", attrs=dict(rgba=cap_colour, **PLASTIC)),
        dict(zip(("verts", "faces", "uvs"), revolve(nozzle)), material="cap", attrs=dict(rgba=cap_colour, **PLASTIC)),
    ]
    for r in rings:
        parts.append(dict(zip(("verts", "faces", "uvs"), revolve(r)), material="cap", attrs=dict(rgba=cap_colour)))
    parts[0]["texture"] = body_texture(body, colour, label)
    collisions = [
        dict(type="cylinder", size=(0.0295, (0.138 - 0.0015) / 2), pos=(0, 0, (0.138 + 0.0015) / 2)),
        dict(type="cylinder", size=(0.022, 0.0065), pos=(0, 0, 0.1445)),
        dict(type="cylinder", size=(0.0188, (0.1872 - 0.151) / 2), pos=(0, 0, (0.1872 + 0.151) / 2)),
        dict(type="cylinder", size=(0.005, (0.2215 - 0.186) / 2), pos=(0, 0, (0.2215 + 0.186) / 2)),
    ]
    return parts, collisions


def bottle_squeeze(colour, cap_colour, label, ratio=0.62):
    body = (
        [(0.0, 0.0015), (0.028, 0.0015)]
        + _arc(0.028, 0.008, 0.0065, -math.pi / 2, 0.0)
        + [(0.0345, 0.060), (0.0335, 0.104)]
        + _arc(0.0155, 0.104, 0.018, 0.0, math.pi / 2, 12)[1:]
        + [(0.0155, 0.124), (0.0155, 0.138), (0.0, 0.138)]
    )
    cap = (
        [(0.0, 0.133), (0.0185, 0.133), (0.0185, 0.150)]
        + _arc(0.0135, 0.150, 0.005, 0.0, math.pi / 2, 6)[1:]
        + [(0.0, 0.155)]
    )
    lid = [(0.0, 0.1545), (0.0075, 0.1545), (0.0072, 0.161)] + _arc(0.0047, 0.161, 0.0025, 0.0, math.pi / 2, 5)[1:]
    lid += [(0.0, 0.1635)]
    dark = " ".join(f"{float(c) * 0.82:.3f}" for c in cap_colour.split()[:3]) + " 1"
    parts = [
        dict(zip(("verts", "faces", "uvs"), revolve(body)), material="body", attrs=dict(rgba="1 1 1 1", **PLASTIC)),
        dict(zip(("verts", "faces", "uvs"), revolve(cap)), material="cap", attrs=dict(rgba=cap_colour, **PLASTIC)),
        dict(zip(("verts", "faces", "uvs"), revolve(lid)), material="lid", attrs=dict(rgba=dark, **PLASTIC)),
    ]
    parts[0]["texture"] = body_texture(body, colour, label)
    for p in parts[:1]:
        p["verts"] = p["verts"] * np.array([ratio, 1.0, 1.0])
    half_x = 0.0345 * ratio
    core = 0.0345 - half_x
    z_mid, half_z = (0.104 + 0.0015) / 2, (0.104 - 0.0015) / 2
    collisions = [
        dict(type="box", size=(half_x, core, half_z), pos=(0, 0, z_mid)),
        dict(type="cylinder", size=(half_x, half_z), pos=(0, -core, z_mid)),
        dict(type="cylinder", size=(half_x, half_z), pos=(0, core, z_mid)),
        dict(type="box", size=(0.024 * ratio, 0.024, 0.0075), pos=(0, 0, 0.1115)),
        dict(type="cylinder", size=(0.0185, (0.155 - 0.119) / 2), pos=(0, 0, (0.155 + 0.119) / 2)),
        dict(type="cylinder", size=(0.0075, 0.0045), pos=(0, 0, 0.159)),
    ]
    return parts, collisions


BOTTLES = {
    ("hot_sauce", "diner"): (
        bottle_diner,
        (0.78, 0.10, 0.08),
        "0.15 0.45 0.15 1",
        dict(z=(0.050, 0.118), text="HOT SAUCE", ink=(0.99, 0.92, 0.25), text_size=0.30, width=0.25),
    ),
    ("mustard", "diner"): (
        bottle_diner,
        (0.96, 0.76, 0.09),
        "0.93 0.72 0.08 1",
        dict(z=(0.050, 0.118), text="MUSTARD", ink=(0.45, 0.27, 0.05), text_size=0.30, width=0.25),
    ),
    ("mayonnaise", "diner"): (
        bottle_diner,
        (0.95, 0.94, 0.89),
        "0.96 0.96 0.94 1",
        dict(z=(0.050, 0.118), text="MAYO", ink=(0.30, 0.40, 0.55), text_size=0.34, width=0.25),
    ),
    ("mustard", "squeeze"): (
        bottle_squeeze,
        (0.97, 0.78, 0.07),
        "0.62 0.22 0.10 1",
        dict(z=(0.030, 0.092), text="MUSTARD", sub="CLASSIC YELLOW", band=(0.99, 0.97, 0.90),
             trim=(0.62, 0.22, 0.10), ink=(0.62, 0.22, 0.10), width=0.22),  # fmt: skip
    ),
    ("mayonnaise", "squeeze"): (
        bottle_squeeze,
        (0.96, 0.94, 0.86),
        "0.97 0.97 0.95 1",
        dict(z=(0.030, 0.092), text="MAYONNAISE", sub="REAL EGG", band=(0.16, 0.44, 0.40),
             trim=(0.88, 0.75, 0.30), ink=(0.98, 0.96, 0.88), text_size=0.22, width=0.22),  # fmt: skip
    ),
}


def make_bottles():
    for (category, instance), (builder, colour, cap, label) in BOTTLES.items():
        parts, collisions = builder(colour, cap, label)
        write_model(
            OUT / category / instance,
            f"{category}_{instance}",
            parts,
            collisions,
            dict(
                id=f"custom/{category}/{instance}",
                names=[f"{category} bottle", f"{category} squeeze bottle", "condiment bottle"],
                kind=instance,
                mass=0.11,
                spout="top centre",
            ),
        )
        print("wrote", f"custom/{category}/{instance}")


PLAIN_BOTTLES = {
    "red_plain_a": dict(sauce="ketchup", pour_rgb=[0.62, 0.05, 0.03]),
    "red_plain_b": dict(sauce="hot_sauce", pour_rgb=[0.72, 0.10, 0.04]),
}


def make_plain_bottles():
    _, colour, cap, _ = BOTTLES[("hot_sauce", "diner")]
    for instance, content in PLAIN_BOTTLES.items():
        parts, collisions = bottle_diner(colour, cap, None)
        write_model(
            OUT / "sauce_bottle" / instance,
            f"sauce_bottle_{instance}",
            parts,
            collisions,
            dict(
                id=f"custom/sauce_bottle/{instance}",
                names=["red squeeze bottle", "condiment bottle"],
                kind="diner",
                mass=0.11,
                spout="top centre",
                **content,
            ),
        )
        print("wrote", f"custom/sauce_bottle/{instance}")


def make_cucumbers():
    """``custom/cucumber/slice``: a raw cucumber slice (cooke_sandwich_v9-2): the pickle chip's shape and seed ring, flat
    (no crinkle), fresh colours. effects/cut.py scales it to the whole cucumber it is cut from."""
    thick, r = 0.004, 0.017
    outline = lambda t: r * np.array([math.cos(t), math.sin(t)])  # noqa: E731
    mesh = slab(outline, (r * 1.04, r * 1.04), thick)
    texture = pickle_texture("chip", seed=11, palette="fresh")
    collisions = [dict(type="cylinder", size=(r, thick / 2 + 0.0004), pos=(0, 0, 0))]
    _single_slab("cucumber/slice", mesh, texture, collisions, dict(names=["cucumber slice"], mass=0.006))


BUILDERS = dict(pickles=lambda: make_pickles(), bottles=lambda: make_bottles(), plain_bottles=lambda: make_plain_bottles(),
                toppings=lambda: make_toppings(), eggs=lambda: make_eggs(), deli=lambda: make_deli(),
                notes=lambda: make_notes(), cucumbers=lambda: make_cucumbers(),
                yellow_cheese=lambda: make_yellow_cheese())  # fmt: skip


def main():
    """Build every family, or only the ones named on the command line (e.g. ``cucumbers``)."""
    import sys

    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            BUILDERS[name]()
        return
    make_pickles()
    make_bottles()
    make_plain_bottles()
    make_toppings()
    make_eggs()
    make_deli()
    make_yellow_cheese()
    make_notes()
    make_cucumbers()


if __name__ == "__main__":
    main()
