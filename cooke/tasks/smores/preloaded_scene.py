"""Preloaded, retained-skewer s'mores scene; baseline marsh roasting is unchanged.

All poses are metres, world Z up, WXYZ quaternions. Positions in the resolved
manifest are relative to the worktop until ``build_scene`` records its world Z.
The initial rod/food connection is a passive native weld and contact exclusion,
identical for every future actor. This models preloading outside the episode;
no runtime success flags or body pose corrections are supplied by this module.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from . import roast_scene as base
from .common import scene_path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENARIO = ROOT / "configs/scenarios/smores_preloaded_v3.yaml"


def _resolve_shared_boards(resolved, spec):
    """Read this asset's authored collision box without requiring a simulator.

    Native import below independently verifies these bounds. Keep the board
    centres and the old reserved footprint; update every height to the mesh's
    actual support surface rather than floating a thinner board in the air.
    """
    from cooke.kitchen.kitchen_dependencies import robocasa_root

    library = robocasa_root()
    path = library / "robocasa/models/assets/objects/objaverse" / spec["asset"] / "model.xml"
    source = ET.parse(path).getroot()
    collider = source.find("./worldbody/body/body/geom[@type='box'][@group='0']")
    if collider is None:
        raise ValueError(f"Expected the board13 source collision box: {path}")
    scale = float(spec["scale"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Board scale must be finite and positive")
    half = [float(v) * scale for v in collider.get("size").split()]
    offset = [float(v) * scale for v in collider.get("pos", "0 0 0").split()]
    low, high = ([p - h for p, h in zip(offset, half)], [p + h for p, h in zip(offset, half)])
    size = [2 * h for h in half]
    for side in ("human", "robot"):
        board = resolved["sides"][side]["board"]
        reserved = list(board["size_xyz_m"])
        if any(size[i] > reserved[i] + 1e-6 for i in (0, 1)):
            raise ValueError("Shared board exceeds the approved footprint")
        board.update(
            size_xyz_m=size,
            top_xyz_m=[*board["center_xy_m"], size[2]],
            footprint=dict(center_xy_m=board["center_xy_m"], size_xyz_m=size, z_m=[0, size[2]]),
            asset=spec["asset"], scale=scale, collision_low_m=low, collision_high_m=high,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            reserved_size_xyz_m=reserved,
        )


def _apply_shared_kitchen_assets(root, resolved):
    from cooke.kitchen.hri_kitchen import apply_counter_colors
    from cooke.kitchen.objaverse_objects import prepare_objaverse_object, insert_objaverse_body

    spec = resolved["smores"].get("shared_kitchen_assets")
    if not spec:
        return
    apply_counter_colors(root, spec["counter_tops"])
    surface = resolved["worktop_world_z_m"]
    world, prefix = root.find("worldbody"), resolved["prefix"]
    for side in ("human", "robot"):
        board = resolved["sides"][side]["board"]
        name = prefix + side + "_board"
        previous = world.find(f"body[@name='{name}']")
        if previous is None:
            raise ValueError(f"Missing procedural board to replace: {name}")
        source, low, high = prepare_objaverse_object(
            board["asset"], scale=board["scale"], prefix=name + "_asset_"
        )
        if any(abs(float(a) - b) > 1e-7 for a, b in zip(low, board["collision_low_m"])) or any(
            abs(float(a) - b) > 1e-7 for a, b in zip(high, board["collision_high_m"])
        ):
            raise ValueError("Resolved and native board bounds disagree")
        world.remove(previous)
        xy = board["center_xy_m"]
        pos = [xy[0] - (low[0] + high[0]) / 2, xy[1] - (low[1] + high[1]) / 2, surface - low[2]]
        insert_objaverse_body(root, source, name, pos, free=False)
        root.find(f".//site[@name='{prefix + side}_board_top']").set(
            "pos", base._numbers([*xy, surface + board["size_xyz_m"][2]])
        )


def load_scene_config(path=DEFAULT_SCENARIO, **_kwargs):
    """Resolve the shared scene and all source/assembly poses without MuJoCo."""
    path = scene_path(path, DEFAULT_SCENARIO)
    raw = yaml.safe_load(path.read_text())
    if raw.get("schema") != "smores_preloaded_scene/1":
        raise ValueError("expected smores_preloaded_scene/1")
    cfg = base.load_scene_config(ROOT / raw["base_scene"], variant=raw["base_variant"])
    base._merge(cfg, deepcopy(raw.get("patch", {})))
    resolved = base.resolve(cfg)
    cfg["name"] = raw["name"]
    cfg["conditions"] = raw["conditions"]
    cfg["smores"] = deepcopy(raw["smores"])
    resolved["source"] = dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sm = raw["smores"]
    if sm.get("shared_kitchen_assets"):
        _resolve_shared_boards(resolved, sm["shared_kitchen_assets"]["board"])
    local = resolved["skewer"]["local_sites_x_m"]
    for rod, food in zip(resolved["skewers"], resolved["marshmallows"]):
        ah = resolved["sides"][rod["side"]]["holder"]["axis_xy"]
        c = rod["center_xyz_m"]
        food["center_xyz_m"] = base._r([c[0] + ah[0] * local["mount"], c[1] + ah[1] * local["mount"], c[2]])
        food["source"] = rod["slot"]
    for weld in resolved["welds"]:
        weld["active"] = True
    tray = resolved["sides"]["human"]["tray"]
    grid = sm["source_grid"]
    rows, cols = grid["rows"], grid["columns"]
    pitch_x, pitch_y = grid["pitch_xy_m"]
    cells = [
        [
            tray["center_xy_m"][0] + grid["origin_offset_xy_m"][0] + i * pitch_x,
            tray["center_xy_m"][1] + grid["origin_offset_xy_m"][1] + j * pitch_y,
        ]
        for i in range(rows)
        for j in range(cols)
    ]
    cracker, choc = sm["cracker_size_xyz_m"], sm["chocolate_size_xyz_m"]
    floor, gap = tray["floor_m"], sm["source_layer_gap_m"]
    sources = []
    n = sm["target_count"]
    stack_cfg = sm["ingredient_stacks"]
    layers = int(stack_cfg["layers"])
    cracker_names = [f"{role}_{k:02d}" for k in range(1, n + 1) for role in ("cracker_bottom", "cracker_top")]
    cracker_names += [f"cracker_spare_{k:02d}" for k in range(1, stack_cfg["cracker_stacks"] * layers - len(cracker_names) + 1)]
    chocolate_names = [f"chocolate_{k:02d}" for k in range(1, n + 1)]
    chocolate_names += [f"chocolate_spare_{k:02d}" for k in range(1, stack_cfg["chocolate_stacks"] * layers - len(chocolate_names) + 1)]
    for kind, names, count, cell_offset, size in (
        ("cracker", cracker_names, stack_cfg["cracker_stacks"], 0, cracker),
        ("chocolate", chocolate_names, stack_cfg["chocolate_stacks"], stack_cfg["cracker_stacks"], choc),
    ):
        for stack in range(count):
            block = names[stack * layers:(stack + 1) * layers]
            xy = cells[cell_offset + stack]
            for order, name in enumerate(block):
                layer = layers - 1 - order
                role = name.rsplit("_", 1)[0]
                sources.append(dict(name=name, kind=kind, role=role, index=int(name.rsplit("_", 1)[1]),
                                    size_xyz_m=size, mass_kg=sm[kind + "_mass_kg"],
                                    center_xyz_m=base._r([*xy, floor + size[2] / 2 + layer * (size[2] + gap)]),
                                    source_cell=cell_offset + stack + 1, stack_layer=layer,
                                    source_stack_id=f"human_{kind}_stack_{stack + 1:02d}",
                                    blocked_by_initial=block[:order], role_hint_only=True,
                                    bottom_residual_not_required=layer == 0))
    far_tray = resolved["sides"]["robot"]["tray"]
    alternatives = []
    for src in sources:
        src["source_side"] = "human"
        alt = deepcopy(src)
        alt["name"] = "robot_" + src["name"]
        alt["source_side"] = "robot"
        alt["source_stack_id"] = alt["source_stack_id"].replace("human_", "robot_", 1)
        alt["blocked_by_initial"] = ["robot_" + name for name in src["blocked_by_initial"]]
        alt["center_xyz_m"] = base._r(
            [
                src["center_xyz_m"][0] + far_tray["center_xy_m"][0] - tray["center_xy_m"][0],
                src["center_xyz_m"][1] + far_tray["center_xy_m"][1] - tray["center_xy_m"][1],
                src["center_xyz_m"][2],
            ]
        )
        alternatives.append(alt)
    sources.extend(alternatives)
    height = resolved["marshmallow"]["height_m"]
    for slot in resolved["plating_slots"]:
        xy = slot["mount_xyz_m"][:2]
        bottom_z = resolved["plating"]["top_m"] + cracker[2] / 2
        choc_z = bottom_z + cracker[2] / 2 + choc[2] / 2
        food_z = choc_z + choc[2] / 2 + height / 2
        slot.update(
            bottom_cracker_xyz_m=base._r([*xy, bottom_z]),
            chocolate_xyz_m=base._r([*xy, choc_z]),
            top_cracker_xyz_m=base._r([*xy, food_z + height / 2 + cracker[2] / 2]),
        )
        for key in ("mount_xyz_m", "skewer_center_xyz_m", "grasp_xyz_m", "handle_end_xyz_m"):
            slot[key][2] = base._r(food_z)
    resolved["smores"] = dict(
        schema="smores_preloaded_manifest/1",
        target_count=n,
        reserve_count=sm["reserve_count"],
        supply_per_side=resolved["counts"]["supply_per_side"],
        total_loaded_count=len(resolved["skewers"]),
        reserve_per_side=sm["reserve_count"],
        total_reserve_count=sm["reserve_count"] * len(sm["supply_sides"]),
        supply_layout="original_v4n_two_holders_positions_and_counts_preserved",
        initial_loaded=[
            dict(
                index=i + 1,
                side=r["side"],
                k=int(r["name"].rsplit("_", 1)[1]),
                m=int(m["name"].rsplit("_", 1)[1]),
                skewer=r["name"],
                marshmallow=m["name"],
                weld=resolved["welds"][i]["name"],
                local_food_center_x_m=local["mount"],
                initial_rod_center_xyz_m=r["center_xyz_m"],
                initial_food_center_xyz_m=m["center_xyz_m"],
                spare=int(r["name"].rsplit("_", 1)[1]) > n,
            )
            for i, (r, m) in enumerate(zip(resolved["skewers"], resolved["marshmallows"]))
        ],
        sources=sources,
        assembly_slots=resolved["plating_slots"],
        food_size_provenance="authored_provisional_not_product_measurements",
        own_rod_food_contact="excluded_only_for_matching_initial_pair",
        preload_constraint="passive_native_weld_all_actors_identical",
        source_stack_order="role-neutral stock: select exposed upper layers; bottom residuals need not be picked",
        ingredient_inventory_per_side=dict(cracker=24, chocolate=12, easy_upper_cracker=18, easy_upper_chocolate=9,
                                           cracker_stacks=6, chocolate_stacks=3, layers=4,
                                           tray_size_xy_m=tray["size_xyz_m"][:2], tray_width_increase_m=.020,
                                           pitch_xy_m=grid["pitch_xy_m"], cracker_edge_gaps_xy_m=[.015, .035],
                                           preferred_grasp_approach="along world Y, wider 35 mm inter-stack gap",
                                           bottom_layer_pick_required=False, added_riser=False),
        final_assembly_location="shared_final_serving_tray",
        roast_shape=dict(
            physical_diameter_m=0.032,
            physical_height_m=0.030,
            visual_swell_from_start=1.0,
            baseline_visual_swell=1.2,
            thermal_time_heat_colour="unchanged_baseline",
            rationale="No visual-only food expansion through adjacent physical cookie/chocolate; never reset after retrieval",
        ),
        axis_world=[*resolved["axis_xy"], 0.0],
    )
    resolved["smores"]["materials"] = [dict(x, source_xyz_m=x["center_xyz_m"]) for x in sources]
    resolved["smores"]["loaded"] = [
        dict(side=x["side"], k=x["k"], m=x["m"]) for x in resolved["smores"]["initial_loaded"]
    ]
    for slot in resolved["plating_slots"]:
        slot["bottom_xyz_m"] = slot["bottom_cracker_xyz_m"]
        slot["top_xyz_m"] = slot["top_cracker_xyz_m"]
    supports = []
    for column in range(1, resolved["plating"]["columns"] + 1):
        slot = next(s for s in resolved["plating_slots"] if s["column"] == column)
        rod = slot["skewer_center_xyz_m"]
        xy = base._add(rod[:2], resolved["axis_xy"], -0.15)
        xy[0] = resolved["plating"]["center_xy_m"][0]
        top = rod[2] - resolved["skewer"]["radius_m"]
        floor = resolved["plating"]["top_m"]
        supports.append(
            dict(
                name=f"assembly_handle_support_{column:02d}",
                center_xyz_m=base._r([*xy, (floor + top) / 2]),
                size_xyz_m=[resolved["plating"]["footprint"]["size_xyz_m"][0] - 0.012, 0.010, base._r(top - floor)],
                top_m=base._r(top),
                rod_local_contact_x_m=-0.15,
                distance_from_grasp_center_m=0.04,
            )
        )
    resolved["smores"]["handle_supports"] = supports
    if sm.get("shared_kitchen_assets"):
        resolved["smores"]["shared_kitchen_assets"] = deepcopy(sm["shared_kitchen_assets"])
    geometry = {
        key: resolved[key]
        for key in ("table", "heater", "rack", "plating", "sides", "skewers", "marshmallows", "plating_slots", "smores")
    }
    resolved["smores"]["layout_sha256"] = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()
    cfg["marsh"]["resolved"] = resolved
    return cfg


def reach_targets(resolved):
    """Every manipulation point, shared by all actors; independent of role."""
    out = []
    for side in ("human", "robot"):
        for s in resolved["sides"][side]["holder"]["slots"]:
            out.append(
                dict(
                    id=s["name"] + "_grasp",
                    group="loaded_holder_" + side,
                    xyz_m=s["grasp_xyz_m"],
                    rod=True,
                    source_side=side,
                )
            )
    for s in resolved["rack"]["slots"]:
        out.append(dict(id=s["name"] + "_grasp", group="rack", xyz_m=s["grasp_xyz_m"], rod=True))
    for s in resolved["plating_slots"]:
        out.append(dict(id=s["name"] + "_grasp", group="assembly_rod", xyz_m=s["grasp_xyz_m"], rod=True))
        for key in ("bottom_cracker", "chocolate", "top_cracker"):
            out.append(dict(id=s["name"] + "_" + key, group="assembly_food", xyz_m=s[key + "_xyz_m"], rod=False))
    for src in resolved["smores"]["sources"]:
        out.append(
            dict(
                id=src["name"],
                group="ingredient_source_" + src["source_side"],
                xyz_m=src["center_xyz_m"],
                rod=False,
                source_side=src["source_side"],
            )
        )
    out.append(
        dict(
            id="human_board_top",
            group="temporary_rest_or_discard",
            xyz_m=resolved["sides"]["human"]["board"]["top_xyz_m"],
            rod=False,
        )
    )
    return out


def _postprocess(root, resolved, surface):
    prefix = resolved["prefix"]
    world = root.find("worldbody")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for loaded in resolved["smores"]["initial_loaded"]:
        body = root.find(f".//body[@name='{prefix + loaded['marshmallow']}']")
        xyz = loaded["initial_food_center_xyz_m"]
        body.set("pos", base._numbers([xyz[0], xyz[1], surface + xyz[2] + 0.0005]))
        weld = root.find(f".//weld[@name='{prefix + loaded['weld']}']")
        weld.set("active", "true")
        weld.set(
            "relpose", base._numbers([loaded["local_food_center_x_m"], 0, 0, math.sqrt(0.5), 0, 0, -math.sqrt(0.5)])
        )
        ET.SubElement(
            contact,
            "exclude",
            name=prefix + f"preloaded_pair_{loaded['index']:02d}",
            body1=prefix + loaded["skewer"],
            body2=prefix + loaded["marshmallow"],
        )
    b = base._Mjcf(prefix)
    for support in resolved["smores"]["handle_supports"]:
        xyz = support["center_xyz_m"]
        body = b.body(world, support["name"], [xyz[0], xyz[1], surface + xyz[2]])
        b.box(body, support["name"] + "_geom", [0, 0, 0], support["size_xyz_m"], (0.48, 0.36, 0.24, 1))
    for src in resolved["smores"]["sources"]:
        xyz = src["center_xyz_m"]
        body = b.body(world, src["name"], [xyz[0], xyz[1], surface + xyz[2]], free=True)
        color = (0.69, 0.44, 0.20, 1) if src["kind"] == "cracker" else (0.18, 0.065, 0.025, 1)
        b.box(body, src["name"] + "_geom", [0, 0, 0], src["size_xyz_m"], color, mass=src["mass_kg"])
        b.site(body, src["name"] + "_center", [0, 0, 0])
        if src["kind"] == "cracker":
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    b.geom(
                        body,
                        src["name"] + f"_dot_{i}_{j}",
                        "cylinder",
                        [0.001, 0.00015],
                        [i * 0.012, j * 0.012, src["size_xyz_m"][2] / 2 + 0.00015],
                        (0.29, 0.14, 0.045, 1),
                        contype=0,
                        conaffinity=0,
                        mass=0,
                    )
    for slot in resolved["plating_slots"]:
        center = slot["mount_xyz_m"]
        half = 0.025
        for axis in (0, 1):
            for sign in (-1, 1):
                a, z = center.copy(), surface + resolved["plating"]["top_m"] + 0.0003
                b_ = center.copy()
                a[axis] += sign * half
                b_[axis] += sign * half
                a[1 - axis] -= half
                b_[1 - axis] += half
                b.geom(
                    world,
                    f"{slot['name']}_guide_{axis}_{sign}",
                    "capsule",
                    [0.0005],
                    color=(0.20, 0.32, 0.45, 0.65),
                    fromto=base._numbers([a[0], a[1], z, b_[0], b_[1], z]),
                    contype=0,
                    conaffinity=0,
                    mass=0,
                )
        for name, xyz in ((slot["name"], slot["mount_xyz_m"]), (slot["name"] + "_grasp", slot["grasp_xyz_m"])):
            site = root.find(f".//site[@name='{prefix + name}']")
            if site is not None:
                site.set("pos", base._numbers([xyz[0], xyz[1], surface + xyz[2]]))


def build_scene(scenario=DEFAULT_SCENARIO, out=None, **kwargs):
    """Build XML plus resolved YAML and JSON manifest; return the XML Path.

    Keyword arguments robocasa_root/kitchen_python/panda_model match smores.roast_scene.
    ``out`` is a directory or .xml path. HH uses the very same object XML and
    may replace only its idle robot embodiment in a separately recorded adapter.
    """
    import mujoco
    from .doneness import custom_text_to_data

    cfg = load_scene_config(scenario)
    resolved = cfg["marsh"]["resolved"]
    output = Path(out).resolve()
    if output.suffix != ".xml":
        output = output / "scene.xml"
    output.parent.mkdir(parents=True, exist_ok=True)
    base_config = deepcopy(cfg)
    base_config["name"] = "smores_roast"
    base_config["marsh"].pop("resolved", None)
    base_config["marsh"]["default_variant"] = None
    config_path = output.parent / "base-marsh-input.yaml"
    config_path.write_text(yaml.safe_dump(base_config, sort_keys=False))
    base_path = base.build_scene(config_path, output.parent / "base-scene.xml", **kwargs)
    root = ET.parse(base_path).getroot()
    custom_text_to_data(root)
    base_model = mujoco.MjModel.from_xml_path(str(base_path))
    surface = float(base_model.site(base.BASE_WORKTOP_SITE).pos[2])
    home_q = {
        base_model.joint(i)
        .name: base_model.key("home")
        .qpos[
            int(base_model.jnt_qposadr[i]) : int(base_model.jnt_qposadr[i])
            + ({0: 7, 1: 4}.get(int(base_model.jnt_type[i]), 1))
        ]
        .copy()
        for i in range(base_model.njnt)
    }
    home_ctrl = base_model.key("home").ctrl.copy()
    _postprocess(root, resolved, surface)
    resolved["worktop_world_z_m"] = surface
    _apply_shared_kitchen_assets(root, resolved)
    for node in list(root.findall("keyframe")):
        root.remove(node)
    compiled = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    q = compiled.qpos0.copy()
    food_bodies = {resolved["prefix"] + m["name"] for m in resolved["marshmallows"]}
    for i in range(compiled.njnt):
        j = compiled.joint(i)
        if j.name in home_q and compiled.body(int(compiled.jnt_bodyid[i])).name not in food_bodies:
            adr = int(compiled.jnt_qposadr[i])
            q[adr : adr + len(home_q[j.name])] = home_q[j.name]
    keys = ET.SubElement(root, "keyframe")
    ET.SubElement(keys, "key", name="home", qpos=base._numbers(q), ctrl=base._numbers(home_ctrl))
    compiled = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    mujoco.mj_saveLastXML(str(output), compiled)
    saved = ET.parse(output)
    if custom_text_to_data(saved.getroot()):
        saved.write(output, encoding="unicode")
    resolved["worktop_world_z_m"] = surface
    resolved["smores"]["physics_scene_path"] = str(output)
    output.with_suffix(".resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    output.with_suffix(".manifest.json").write_text(json.dumps(resolved["smores"], indent=2) + "\n")
    return output
