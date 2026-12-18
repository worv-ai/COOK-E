"""Selectable ingredient-mat layouts for the flat s'mores scene.

Selected by the experiment setting ``task.scene_layout`` (scene override ``mat_layout``); without it the scene keeps
the dish layout (R5BXp35) unchanged. A layout is the layout config of a validated offline candidate (same data,
prose fields reworded), stored in ``configs/tasks/smores/mat_layout.json`` and pinned by
SHA-256. Every coordinate below is read
from that file; this module only turns it into scene-config overrides (merged before ``resolve``) and builds the mats.

``ingredient_mats`` uses the following scene settings.

* party grill rim heater and the round cracker (47 x 6 mm) - both selected here, the existing overlays;
* one large taupe mat (39 x 19.5 cm) per side carrying 3 crackers + 3 chocolates lying flat (no dishes);
* N = 3 s'mores, each bottom cracker + chocolate + toasted marshmallow (the recipe option top_cracker: false);
* Human skewer board moved to the config's ``human_stock.new_center_xy_m`` with 3 loaded rods (3 lanes, 90 mm pitch);
* central plating board unchanged, 3 plating lanes from ``assembly.target_lanes_y_m``;
* Robot stock / rig, rack (4 positions) and table unchanged.

The Human put-down (discard) lanes are not part of the layout config: the R5BXp35 lanes would lie across the moved
Human skewer board, so this layout states its own provisional lanes (``human_discard`` below).
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

LAYOUTS = {
    "ingredient_mats": dict(
        config="configs/tasks/smores/mat_layout.json",
        sha256="6e72b1951e76630dd7688c28c3f63c91e1b500224098122091219314a69ed67e",
        source="Ingredient-mat layout, scene SHA-256 dd95e918918b01d85250643ba378f26fbdf414b1fff25f8041fb6c90f4b3199b",
        heater_overlay="grill_rim",
        cracker_variant="round",
        supply_offsets_m=[-0.09, 0.0, 0.09],
        mat=dict(corner_radius_m=0.020, base_thickness_m=0.001, rim_width_m=0.002, rim_rise_m=0.001,
                 rgba=[0.698039215686, 0.654901960784, 0.6, 1.0], friction=[1.0, 0.005, 0.0001], condim=4,
                 solref=[0.006, 1.0]),
        human_discard=dict(rod_axis_xy=[0.0, 1.0], lanes_xy_m=[[0.65, -0.40], [0.71, -0.40]],
                           center_xy_m=[0.68, -0.40], size_xy_m=[0.145, 0.10]),
    ),
}


def spec(name):
    if name not in LAYOUTS:
        raise ValueError(f"unsupported mat_layout {name!r}; known: {sorted(LAYOUTS)}")
    return LAYOUTS[name]


def load(name):
    """The pinned layout config (exact copy of the candidate's layout-config.json)."""
    s = spec(name)
    path = ROOT / s["config"]
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != s["sha256"]:
        raise ValueError(f"{path}: sha256 {digest} != pinned {s['sha256']}")
    return json.loads(data)


def _close(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def scene_patch(cfg, name):
    """Scene-config overrides merged before ``resolve`` (counts, supply board/lanes, plating lanes, mats, put-down)."""
    s, L = spec(name), load(name)
    prefix = cfg["object_prefix"]
    F = cfg["layout"]["flat_layout"]
    asm, hs = L["assembly"], L["human_stock"]
    n = int(asm["smores_total"])
    lanes = list(hs["lanes"])
    offsets = [float(v) for v in s["supply_offsets_m"]]
    if not (len(lanes) == n == len(offsets)):
        raise ValueError(f"{name}: {len(lanes)} Human stock lanes, {len(offsets)} lane offsets, N = {n}")
    if not _close(F["supply_boards_xy_m"]["robot"], L["robot_stock"]["board_center_xy_m"]):
        raise ValueError(f"{name}: Robot stock {L['robot_stock']['board_center_xy_m']} != scene "
                         f"{F['supply_boards_xy_m']['robot']}")
    if not _close(F["flat_board"]["center_xy_m"], asm["board_center_xy_m"]):
        raise ValueError(f"{name}: plating board {asm['board_center_xy_m']} != scene {F['flat_board']['center_xy_m']}")
    if not _close(F["supply_boards_xy_m"]["human"], hs["original_center_xy_m"]):
        raise ValueError(f"{name}: Human stock origin {hs['original_center_xy_m']} != scene "
                         f"{F['supply_boards_xy_m']['human']}")
    if float(asm["rod_length_m"]) != float(cfg["skewer"]["length_m"]["v"]):
        raise ValueError(f"{name}: rod length {asm['rod_length_m']} != scene {cfg['skewer']['length_m']['v']}")
    for key, want in (("heater_overlay", s["heater_overlay"]), ("cracker_variant", s["cracker_variant"])):
        if cfg.get(key) not in (None, want):
            raise ValueError(f"{name} needs {key} {want!r}, not {cfg.get(key)!r}")
    bx = float(asm["board_center_xy_m"][0])
    mats, items = {}, {}
    for m in L["mats"]:
        side = m["side"]
        if side in mats or float(m.get("yaw_rad", 0.0)) != 0.0:
            raise ValueError(f"{name}: one unrotated mat per side ({m['body']})")
        mats[side] = dict(name=f"{side}_ingredient_mat", layout_body=m["body"], center_xy_m=list(m["center_xy_m"]),
                          size_xy_m=list(m["size_xy_m"]), **s["mat"])
    for f in L["foods"]:
        body = f["body"]
        if not body.startswith(prefix):
            raise ValueError(f"{name}: food {body} outside the object prefix {prefix}")
        support = next(m for m in L["mats"] if m["body"] == f["support_body"])
        if support["side"] != f["side"]:
            raise ValueError(f"{name}: {body} on the other side's mat")
        items.setdefault(f["side"], []).append(dict(name=body[len(prefix):], kind=f["kind"], xy_m=list(f["xy_m"]),
                                                    quat_wxyz=list(f["quat"]), layout_body=body))
    old_rows = list(cfg["layout"]["plating"]["rows_x_m"])
    holder = cfg["layout"]["holder"]
    return dict(
        heater_overlay=s["heater_overlay"], cracker_variant=s["cracker_variant"],
        counts=dict(
            target_count=dict(v=n, src="authored", ref=f"{name}: assembly.smores_total (3 s'mores)"),
            supply_per_side=dict(v=len(lanes), src="authored", ref=f"{name}: human_stock.lanes {lanes}")),
        layout=dict(
            holder=dict(human_x_m=list(holder["human_x_m"])[:n], robot_x_m=list(holder["robot_x_m"])[:n]),
            plating=dict(rows_x_m=old_rows[:n]),
            flat_layout=dict(
                supply_boards_xy_m=dict(human=list(hs["new_center_xy_m"])),
                supply_x_offsets_m=offsets,
                plating_slots_xy_m=[[bx, float(y)] for y in asm["target_lanes_y_m"]],
                ingredient_arrangement="mats",
                ingredient_mats=mats,
                mat_items=items,
                discard_regions=dict(human=dict(s["human_discard"])),
                mat_layout=dict(id=name, config=s["config"], sha256=s["sha256"], source=s["source"],
                                candidate_id=L.get("candidate_id"), smores_total=n,
                                recipe=list(asm["smore_recipe"]), top_cracker=bool(asm["top_cracker"]),
                                human_discard_provisional=True))),
    )


def inside_rounded_rect(px, py, hx, hy, r):
    """Point (relative to the centre) inside a rounded rectangle of half extents hx, hy and corner radius r."""
    dx, dy = max(abs(px) - (hx - r), 0.0), max(abs(py) - (hy - r), 0.0)
    return abs(px) <= hx and abs(py) <= hy and dx * dx + dy * dy <= r * r


def place_on_mats(out, F, n, check):
    """Resolve the mats and put every layout food flat on its own mat (replaces the dish placement)."""
    by_name = {src["name"]: src for src in out["sources"]}
    out["ingredient_dishes"], out["ingredient_mats"], retained = [], [], []
    for side in ("human", "robot"):
        m = F["ingredient_mats"][side]
        (cx, cy), (sx, sy) = m["center_xy_m"], m["size_xy_m"]
        top = float(m["base_thickness_m"])
        rim = float(m["rim_width_m"])
        mat = dict(name=m["name"], source_side=side, kind="mat", center_xyz_m=[float(cx), float(cy), 0.0],
                   size_xyz_m=[float(sx), float(sy), top], corner_radius_m=float(m["corner_radius_m"]),
                   rim_width_m=rim, rim_rise_m=float(m["rim_rise_m"]), rgba=list(m["rgba"]),
                   friction=list(m["friction"]), condim=int(m["condim"]), solref=list(m["solref"]),
                   layout_body=m["layout_body"])
        out["ingredient_mats"].append(mat)
        kinds = Counter()
        placed = []
        for k, it in enumerate(F["mat_items"][side]):
            src = by_name.get(it["name"])
            check(f"mat_{side}_{it['name']}_exists", src is not None and src["kind"] == it["kind"]
                  and src["source_side"] == side, f"layout food {it['layout_body']} is a {side} {it['kind']} source")
            if [round(float(v), 9) for v in it["quat_wxyz"]] != [1.0, 0.0, 0.0, 0.0]:
                raise ValueError(f"mat layout food {it['name']}: only the unrotated pose is supported")
            size = [float(v) for v in src["size_xyz_m"]]
            x, y = (float(v) for v in it["xy_m"])
            hx, hy = size[0] / 2, size[1] / 2
            check(f"mat_{side}_{it['name']}_on_mat", all(
                inside_rounded_rect(x + ex * hx - cx, y + ey * hy - cy, sx / 2 - rim, sy / 2 - rim,
                                    float(m["corner_radius_m"]) - rim) for ex in (-1, 1) for ey in (-1, 1)),
                f"{it['name']} footprint ({x:.4f}, {y:.4f}) +- ({hx:.4f}, {hy:.4f}) inside the {m['name']} rim")
            src.update(source_container=m["name"], stack_index=0, stack_layer=0, source_cell=k + 1,
                       source_stack_id=f"{m['name']}_{k + 1:02d}", blocked_by_initial=[],
                       center_xyz_m=[x, y, round(top + size[2] / 2, 9)], quat_wxyz=[1.0, 0.0, 0.0, 0.0],
                       placement="mat_flat", layout_body=it["layout_body"])
            kinds[src["kind"]] += 1
            placed.append((src, max(hx, hy) if src["kind"] == "cracker" else math.hypot(hx, hy)))
            retained.append(src)
        check(f"mat_{side}_inventory", kinds["cracker"] == n and kinds["chocolate"] == n,
              f"{dict(kinds)} on the {side} mat: one cracker and one chocolate per s'more, N = {n}")
        for i, (a, ra) in enumerate(placed):
            for b_, rb in placed[i + 1:]:
                gap = math.dist(a["center_xyz_m"][:2], b_["center_xyz_m"][:2]) - ra - rb
                check(f"mat_{side}_{a['name']}_{b_['name']}_clear", gap >= 0.005, f"{gap:.4f} m bounding-circle gap")
    out["sources"] = retained
    out["ingredient_inventory_per_side"] = dict(cracker=n, chocolate=n, spare_servings=0,
                                                decision=F["mat_layout"]["id"] + " (one cracker per s'more, no top)")
    out["mat_layout"] = dict(F["mat_layout"])


def points(w, h, r):
    """Rounded-rectangle outline (verbatim rule of the candidate builder build_candidate.py)."""
    ps = []
    for cx, cy, a in [(w/2-r, h/2-r, 0), (-w/2+r, h/2-r, math.pi/2), (-w/2+r, -h/2+r, math.pi), (w/2-r, -h/2+r, 3*math.pi/2)]:
        for i in range(9):
            theta = a + (math.pi / 2) * i / 8
            p = (cx + r * math.cos(theta), cy + r * math.sin(theta))
            if not ps or math.dist(p, ps[-1]) > 1e-10:
                ps.append(p)
    if math.dist(ps[0], ps[-1]) < 1e-10:
        ps.pop()
    return ps


def _fmt(v):
    return " ".join(f"{float(x):.12g}" for x in v)


def _mesh(asset, name, outline, z0, z1):
    verts = [(x, y, z) for z in (z0, z1) for x, y in outline]
    ET.SubElement(asset, "mesh", name=name, vertex=_fmt([c for v in verts for c in v]))


def add_mats(root, b, world, resolved, surface):
    """Fixed rigid mats: one convex base slab plus one convex quad per rim segment (the candidate's construction)."""
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    bodies = []
    for mat in resolved.get("ingredient_mats", []):
        (sx, sy, base), r = mat["size_xyz_m"], float(mat["corner_radius_m"])
        rim, rise = float(mat["rim_width_m"]), float(mat["rim_rise_m"])
        outer = points(sx, sy, r)
        inner = points(sx - 2 * rim, sy - 2 * rim, r - rim)
        if len(outer) != len(inner):
            raise ValueError("mat rim outlines must have the same vertex count")
        meshes = [(b.prefix + mat["name"] + "_base_mesh", outer, 0.0, base)]
        if rise > 0:
            for i in range(len(outer)):
                j = (i + 1) % len(outer)
                meshes.append((b.prefix + f"{mat['name']}_rim_{i:02d}_mesh", [outer[i], outer[j], inner[j], inner[i]],
                               base, base + rise))
        c = mat["center_xyz_m"]
        body = b.body(world, mat["name"], [c[0], c[1], surface + c[2]])
        for mname, outline, z0, z1 in meshes:
            _mesh(asset, mname, outline, z0, z1)
            ET.SubElement(body, "geom", name=mname[:-len("_mesh")], type="mesh", mesh=mname, rgba=_fmt(mat["rgba"]),
                          contype="1", conaffinity="1", group="1", mass="0", friction=_fmt(mat["friction"]),
                          condim=str(int(mat["condim"])), solref=_fmt(mat["solref"]))
        b.site(body, mat["name"] + "_top", [0, 0, base])
        bodies.append(body)
    return bodies
