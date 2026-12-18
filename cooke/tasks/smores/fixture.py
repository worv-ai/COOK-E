"""Shared native smores fixture. Metres, world Z up, quaternions WXYZ.

Equipment is an authored approximation; rack height and food mechanics are
explicit experimental parameters. No thermal transition or task success is
implemented here. All conditions use exactly the same scene and idle YAM.
"""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
PREFIX = "prop_"


def _numbers(values):
    return " ".join(str(float(value)) for value in values)


def _site(body, name, pos):
    return ET.SubElement(body, "site", name=PREFIX + name, pos=_numbers(pos), size=".002", rgba="0 0 0 0")


def _geom(body, name, kind, size, pos=(0, 0, 0), color=(.65, .68, .7, 1), **attrs):
    return ET.SubElement(body, "geom", name=PREFIX + name, type=kind, size=_numbers(size),
                         pos=_numbers(pos), rgba=_numbers(color), friction=".8 .01 .001", solref=".006 1",
                         **{key: str(value) for key, value in attrs.items()})


def _body(parent, name, pos, free=False):
    body = ET.SubElement(parent, "body", name=PREFIX + name, pos=_numbers(pos))
    if free:
        ET.SubElement(body, "freejoint", name=PREFIX + name + "_free")
    return body


def _detail(body, name, kind, size, pos=(0, 0, 0), color=(.65, .68, .7, 1), **attrs):
    """Pure appearance: no mass, inertia contribution, or collision response."""
    return _geom(body, name, kind, size, pos, color,
                 contype="0", conaffinity="0", mass="0", **attrs)


def _ingredient_details(body, name, kind, size):
    x, y, z = np.asarray(size) / 2
    if kind.startswith("cookie_"):
        toasted = [.43, .235, .095, 1]
        for sign in (-1, 1):
            _detail(body, name+f"_edge_x_{sign}", "box", [.00012, y, .00065],
                    [sign*(x+.0001), 0, z-.0008], toasted)
            _detail(body, name+f"_edge_y_{sign}", "box", [x, .00012, .00065],
                    [0, sign*(y+.0001), z-.0008], toasted)
        for row in range(3):
            for col in range(3):
                _detail(body, name+f"_baked_dot_{row}_{col}", "cylinder", [.001, .0001],
                        [(col-1)*.016, (row-1)*.016, z+.00005], toasted)
        _detail(body, name+"_score", "box", [.00035, y-.004, .00006],
                [0, 0, z+.00005], [.57, .33, .13, 1])
    else:
        for row in range(3):
            for col in range(2):
                _detail(body, name+f"_segment_{row}_{col}", "box",
                        [x/2-.0008, y/3-.0008, .00025],
                        [(col-.5)*x, (row-1)*2*y/3, z+.0001], [.29, .12, .060, 1])


def _resolve_supply_trays(s):
    """Resolve measured floor frames and heights relative to the worktop."""
    trays = s.get("supply_trays")
    if trays is None:
        return
    measured = trays["measurement"]
    low, high = np.asarray(measured["collision_low_m"]), np.asarray(measured["collision_high_m"])
    floor_rect = np.asarray(measured["floor_rectangle_xy_m"], dtype=float)
    if (low.shape != (3,) or high.shape != (3,) or floor_rect.shape != (2, 2)
            or not np.all(np.isfinite(np.r_[low, high, floor_rect.ravel(), measured["floor_z_m"]]))
            or np.any(high <= low) or np.any(floor_rect[1] <= floor_rect[0])
            or not low[2] < measured["floor_z_m"] < high[2]):
        raise ValueError("Invalid measured supply tray collision floor")
    for key in ("marshmallow", "stacks"):
        if key not in trays:
            continue
        entry = trays[key]
        scale, yaw = float(entry["scale"]), np.deg2rad(float(entry["yaw_deg"]))
        center = np.asarray(entry["floor_center_xy_m"], dtype=float)
        if scale <= 0 or center.shape != (2,) or not np.all(np.isfinite(np.r_[scale, yaw, center])):
            raise ValueError("Invalid supply tray transform")
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        origin = center - rotation @ (floor_rect.mean(axis=0) * scale)
        entry["asset_origin_xyz_m"] = [*origin.tolist(), float(-low[2] * scale)]
        entry["quat_wxyz"] = [float(np.cos(yaw/2)), 0., 0., float(np.sin(yaw/2))]
        entry["floor_top_m"] = float((measured["floor_z_m"] - low[2]) * scale)
        entry["floor_size_local_m"] = ((floor_rect[1]-floor_rect[0])*scale).tolist()


def _add_supply_trays(root, s, surface, object_root=None):
    """Insert existing native collision hulls; fail if measurement no longer matches."""
    from cooke.kitchen.objaverse_objects import prepare_objaverse_object, insert_objaverse_body
    trays = s["supply_trays"]
    measured = trays["measurement"]
    for key in ("marshmallow", "stacks"):
        if key not in trays:
            continue
        entry = trays[key]
        kwargs = {} if object_root is None else dict(root=Path(object_root))
        source, low, high = prepare_objaverse_object(trays["asset"], scale=entry["scale"], mass=.3,
            prefix=PREFIX+"supply_"+key+"_asset_", **kwargs)
        for actual, expected in ((low, measured["collision_low_m"]), (high, measured["collision_high_m"])):
            if not np.allclose(actual, np.asarray(expected)*entry["scale"], atol=1e-7, rtol=0):
                raise ValueError("Supply tray geometry differs from measured asset; remeasure before use")
        pos = np.asarray(entry["asset_origin_xyz_m"]) + [0, 0, surface]
        insert_objaverse_body(root, source, PREFIX+"supply_"+key+"_tray", pos,
                             quat=entry["quat_wxyz"], free=False)
        _site(root.find("worldbody"), "supply_"+key+"_floor_center",
              [*entry["floor_center_xy_m"], surface+entry["floor_top_m"]])


def load_scene_config(path: Path) -> dict:
    """Resolve immutable IDs and site contracts without loading MuJoCo."""
    config = deepcopy(yaml.safe_load(Path(path).read_text()))
    if config.get("name") != "smores":
        raise ValueError("Expected name: smores")
    s = config["smores"]
    _resolve_supply_trays(s)
    g = s["geometry"]
    grid = s["layout"].get("marshmallow_supply_grid")
    if grid is not None and (any(type(grid.get(key)) is not int or grid[key] <= 0 for key in ("columns", "rows"))
                             or grid["columns"] * grid["rows"] != s["marshmallow_count"]):
        raise ValueError("Marshmallow supply grid must contain every distinct item exactly once")
    preloaded = s.get("task_variant") == "smores_preloaded_v2"
    if s["physical_slot_count"] != 6 or s["skewer_count"] != (12 if preloaded else 6):
        raise ValueError("Equipment requires six heater slots and the variant's authored rod count")
    if preloaded and s["marshmallow_count"] != 12:
        raise ValueError("Preloaded variant requires twelve distinct rod-food pairs")
    if s["marshmallow_count"] < s["target_count"]:
        raise ValueError("Insufficient marshmallows for the authored goal")
    if not 0 < g["rack_opening_m"] < g["rack_length_m"] / 6:
        raise ValueError("Rack notches overlap")
    if not g["skewer_length_m"] > g["rack_separation_m"]:
        raise ValueError("Skewers must span both rails")
    grid=s["layout"].get("serving_grid",dict(columns=2,rows=4,pitch_m=[.075,.075]))
    if grid["columns"]*grid["rows"] != s["target_count"]:
        raise ValueError("The serving grid must have one distinct site per target")
    s["layout"]["serving_grid"]=grid
    s["skewers"] = [dict(name=f"skewer_{i:03d}",
        grasp_human=PREFIX + f"skewer_{i:03d}_grasp_human",
        grasp_robot=PREFIX + f"skewer_{i:03d}_grasp_robot",
        heated_center=PREFIX + f"skewer_{i:03d}_heated_center",
        mount_site=PREFIX + f"skewer_{i:03d}_marshmallow_mount",
        mount_weld=PREFIX + f"skewer_{i:03d}_marshmallow_weld",
        axis_local=[1., 0., 0.], mount_local_m=[0., 0., 0.]) for i in range(1, s["skewer_count"] + 1)]
    if preloaded:
        used = []
        for group in s["staging_groups"]:
            ids = group["pair_ids"]
            for index, number in enumerate(ids):
                number = int(number)
                used.append(number)
                item = s["skewers"][number-1]
                item.update(staging_group=group["id"],
                    supply_role="normal" if number <= s["target_count"] else "reserve",
                    staging_support_geoms=[PREFIX+f"staging_rail_geom_{group['id']}_{side}" for side in ("human", "robot")],
                    staging_center_xyz_m=[group["center_xy_m"][0], group["center_xy_m"][1]+(index-(len(ids)-1)/2)*group["pitch_m"], group["shaft_center_height_m"]],
                    initial_marshmallow=f"marshmallow_{number:03d}")
        if sorted(used) != list(range(1, 13)):
            raise ValueError("Staging groups must partition all twelve pair IDs")
    s["marshmallows"] = [dict(name=f"marshmallow_{i:03d}",
        geom=PREFIX + f"marshmallow_{i:03d}_visual",
        deformed_visual_geom=PREFIX + f"marshmallow_{i:03d}_deformed_visual",
        mount_site=PREFIX + f"marshmallow_{i:03d}_mount",
        source_site=PREFIX + f"marshmallow_source_{i:03d}") for i in range(1, s["marshmallow_count"] + 1)]
    s["rack_slots"] = [dict(name=f"heat_slot_{i:02d}", center=PREFIX + f"heat_slot_{i:02d}_center",
        human_contact=PREFIX + f"rack_human_slot_{i:02d}", robot_contact=PREFIX + f"rack_robot_slot_{i:02d}",
        y_offset_m=(i - 3.5) * .05) for i in range(1, 7)]
    s["heater"] = dict(name="heater", power_button_site=PREFIX + "heater_power_button",
        power_button_geom=PREFIX + "heater_power_button_geom", power_button_joint=PREFIX + "heater_power_button_slide",
        indicator_geom=PREFIX + "heater_indicator", press_normal=s["button"]["press_normal"],
        travel_m=s["button"]["travel_m"], physical_capacity=6,
        heat_region_site=PREFIX + "heated_region", heat_half_extents_m=[.09, .175, .045],
        heat_center_local_m=[0., 0., g["heater_size_m"][2] + .03])
    s["surfaces"] = {
        "assembly": dict(name="assembly_board", xy_m=s["layout"]["assembly_xy_m"],
                         size_m=s["layout"].get("assembly_size_m",[.20,.20]), top_m=.018),
        "serving": dict(name="serving_tray", xy_m=s["layout"]["serving_xy_m"],
                        size_m=s["layout"].get("serving_size_m",[.17,.31]), top_m=.012),
        "discard": dict(name="discard_tray", xy_m=s["layout"]["discard_xy_m"], size_m=[.12, .16], top_m=.012),
    }
    s["assembly_slots"] = [dict(name="assembly_slot_01", site=PREFIX + "assembly_slot_01",
        top_press=PREFIX + "assembly_slot_01_top_press", withdrawal_axis=[1., 0., 0.],
        top_cookie_staging_center=PREFIX + "assembly_slot_01_top_cookie_staging",
        withdrawal_distance_m=g["skewer_length_m"] / 2 + g["marshmallow_length_m"] / 2 + .02)]
    if preloaded:
        del s["surfaces"]["assembly"]
        s["assembly_slots"] = []
        for station in s["assembly_stations"]:
            sid = station["id"]
            s["surfaces"]["assembly_"+sid] = dict(name=station["board"], xy_m=station["center_xy_m"], size_m=station["size_m"], top_m=station["top_m"])
            s["assembly_slots"].append(dict(name=station["site"], site=PREFIX+station["site"],
                top_press=PREFIX+station["top_press_site"], withdrawal_axis=station["withdrawal_axis"],
                top_cookie_staging_center=PREFIX+station["top_staging_site"],
                withdrawal_distance_m=g["skewer_length_m"]/2+g["marshmallow_length_m"]/2+.02))
    s["serving_slots"] = [PREFIX + f"serving_slot_{i:02d}" for i in range(1, s["target_count"] + 1)]
    s["mechanics"] = dict(threading="rigid pre-bored collision channel approximates deformable piercing",
        attachment="six initially inactive welds; runtime must observe threading before assignment",
        thermal="visual state proxy only; no automatic cook or rotation")
    if preloaded:
        s["mechanics"]["attachment"] = "twelve initially active same-ID cold welds; authored initial condition, not observed threading"
    return config


def _rack(world, side, center, g, surface):
    x = center[0] + (-1 if side == "human" else 1) * g["rack_separation_m"] / 2
    z = surface + g["heater_size_m"][2] + .004
    rail = _body(world, "rack_" + side, [x, center[1], z])
    height, length, opening, depth = (g[k] for k in ("rack_height_m", "rack_length_m", "rack_opening_m", "rack_notch_depth_m"))
    _geom(rail, "rack_" + side + "_foot", "box", [.015, length / 2, .001])
    _geom(rail, "rack_" + side + "_web", "box", [.001, length / 2, (height - depth) / 2], [0, 0, (height - depth) / 2])
    for i in range(6):
        y = (i - 2.5) * .05
        for sign in (-1, 1):
            _geom(rail, f"rack_{side}_notch_{i+1}_{sign}", "capsule", [.001],
                  fromto=_numbers([0, y, height-depth, 0, y+sign*opening/2, height]))
        _site(rail, f"rack_{side}_slot_{i+1:02d}", [0, y, height-depth+g["skewer_radius_m"]])
        if i < 5:
            _geom(rail, f"rack_{side}_crest_{i}", "box", [.001, (.05-opening)/2, depth/2],
                  [0, y+.025, height-depth/2])


def add_smores_props(root, config, surface, *, presentation_details=True, object_root=None):
    """Add native physics objects and named measurement sites to the shared room."""
    world = root.find("worldbody")
    s, g = config["smores"], config["smores"]["geometry"]
    layout = s["layout"]
    trays = s.get("supply_trays", {})
    if trays:
        _add_supply_trays(root, s, surface, object_root)
    marsh_floor = surface + trays.get("marshmallow", {}).get("floor_top_m", 0.)
    stack_floor = surface + trays.get("stacks", {}).get("floor_top_m", 0.)
    hx, hy = layout["heater_xy_m"]
    heater = _body(world, "heater", [hx, hy, surface])
    _site(heater, "heated_region", s["heater"]["heat_center_local_m"])
    sx, sy, sz = g["heater_size_m"]
    _geom(heater, "heater_body", "box", [sx/2, sy/2, sz/2], [0, 0, sz/2], [.87, .85, .75, 1])
    _geom(heater, "heater_black_pan", "box", [sx/2-.008, sy/2-.008, .003], [0, 0, sz], [.07, .075, .07, 1])
    for i in range(15):
        y = (i-7) * g["grate_size_m"][1]/14
        _geom(heater, f"heater_grate_{i}", "capsule", [.0012], fromto=_numbers([-.09,y,sz+.004,.09,y,sz+.004]))
    for y in (-.175, .175):
        _geom(heater, "heater_grate_edge_"+str(y), "capsule", [.0015], fromto=_numbers([-.09,y,sz+.004,.09,y,sz+.004]))
    _geom(heater, "heater_drip_tray", "box", [.105, .205, .002], [0,0,.006], [.6,.63,.65,1])
    if presentation_details:
        for sign in (-1, 1):
            for index in range(9):
                _detail(heater, f"heater_vent_{sign}_{index}", "box", [.00015, .009, .002],
                        [sign*(sx/2+.0001), (index-4)*.032, .029], [.16,.17,.16,1])
        for x in (-.091, .091):
            for y in (-.191, .191):
                _detail(heater, f"heater_screw_{x}_{y}", "cylinder", [.002,.00015],
                        [x,y,sz+.0001], [.42,.44,.45,1])
    for x in (-.08,.08):
        for y in (-.17,.17):
            _geom(heater, f"heater_foot_{x}_{y}", "cylinder", [.012,.005], [x,y,.005], [.04,.04,.04,1])
    button = _body(heater, "heater_power_button_body", s["button"]["local_pos_m"])
    ET.SubElement(button, "joint", name=PREFIX+"heater_power_button_slide", type="slide", axis="0 1 0",
                  range="0 .004", limited="true", stiffness="80", damping="1")
    _geom(button, "heater_power_button_geom", "box", [.016,.005,.012], color=[.12,.14,.13,1], mass=".01")
    _site(button, "heater_power_button", [0,-.005,0])
    _geom(heater, "heater_indicator", "sphere", [.004], [-.035,-.202,.065], [.15,.18,.12,1], contype="0", conaffinity="0")
    for side in ("human", "robot"):
        _rack(world, side, [hx, hy], g, surface)
    rail_z = surface + sz + .004 + g["rack_height_m"] - g["rack_notch_depth_m"] + g["skewer_radius_m"]
    for slot in s["rack_slots"]:
        _site(world, slot["name"]+"_center", [hx, hy+slot["y_offset_m"], rail_z])
    tx, ty = layout["skewer_staging_xy_m"]
    staging_pitch = layout.get("skewer_staging_pitch_m", .021)
    staging_length = layout.get("skewer_staging_rail_length_m", .13)
    staging_top = layout.get("skewer_staging_rail_top_m", .024)
    staging_height = layout.get("skewer_staging_center_height_m", .027)
    preloaded = s.get("task_variant") == "smores_preloaded_v2"
    if not preloaded and staging_length < 5 * staging_pitch + 2 * g["skewer_radius_m"]:
        raise ValueError("All six staged rods must fit both support rails")
    if staging_height < staging_top + g["skewer_radius_m"]:
        raise ValueError("Staged rod initial center must clear rail tops")
    if preloaded:
        for group in s["staging_groups"]:
            gx, gy = group["center_xy_m"]
            top, length = group["rail_top_m"], group["rail_length_m"]
            if length < (len(group["pair_ids"])-1)*group["pitch_m"]+2*g["skewer_radius_m"]:
                raise ValueError("Staging group does not fit its support rails")
            if group["shaft_center_height_m"] < top+g["skewer_radius_m"]:
                raise ValueError("Loaded shaft must initially clear its support rails")
            for side, sign in (("human", -1), ("robot", 1)):
                name = f"staging_rail_{group['id']}_{side}"
                holder = _body(world, name, [gx+sign*group["support_separation_m"]/2, gy, surface+top/2])
                _geom(holder, f"staging_rail_geom_{group['id']}_{side}", "box", [.008, length/2, top/2], color=[.35,.25,.16,1])
    else:
        for x in (-.18,.18):
            holder = _body(world, "staging_rail_"+str(x), [tx+x,ty,surface+staging_top/2])
            _geom(holder, "staging_rail_geom_"+str(x), "box", [.008,staging_length/2,staging_top/2], color=[.35,.25,.16,1])
    for i, item in enumerate(s["skewers"]):
        y = ty+(i-2.5)*staging_pitch
        pos = np.asarray(item["staging_center_xyz_m"])+[0,0,surface] if preloaded else [tx,y,surface+staging_height]
        body = _body(world, item["name"], pos, True)
        _geom(body, item["name"]+"_shaft", "capsule", [g["skewer_radius_m"]],
              fromto=_numbers([-g["skewer_length_m"]/2,0,0,g["skewer_length_m"]/2,0,0]), mass=".022")
        for side, sign in (("human",-1),("robot",1)):
            _site(body, item["name"]+"_grasp_"+side, [sign*g["skewer_grasp_offset_m"],0,0])
        for suffix in ("heated_center", "marshmallow_mount"):
            _site(body, item["name"]+"_"+suffix, [0,0,0])
        _site(body, item["name"]+"_tip_human", [-g["skewer_length_m"]/2,0,0])
        _site(body, item["name"]+"_tip_robot", [g["skewer_length_m"]/2,0,0])
        _site(world, f"staging_slot_{i+1:02d}", pos)
    mx,my = layout.get("marshmallow_supply_xy_m", [0., 0.])
    radius, half = g["marshmallow_radius_m"], g["marshmallow_length_m"]/2
    pitch = layout.get("marshmallow_supply_pitch_m", [.045, .043])
    supply_grid = layout.get("marshmallow_supply_grid", dict(columns=3, rows=4))
    columns, rows = supply_grid["columns"], supply_grid["rows"]
    for i,item in enumerate(s["marshmallows"]):
        pos = [mx+(i%columns-(columns-1)/2)*pitch[0],
               my+(i//columns-(rows-1)/2)*pitch[1],marsh_floor+radius+.001]
        if preloaded:
            pos = np.asarray(s["skewers"][i]["staging_center_xyz_m"])+[0,0,surface]
        body = _body(world,item["name"],pos,True)
        _geom(body,item["name"]+"_visual","cylinder",[radius,half], color=[.98,.965,.91,1],
              quat=".70710678 0 .70710678 0",contype="0",conaffinity="0",mass="0")
        _geom(body,item["name"]+"_deformed_visual","ellipsoid",[half*1.25,radius*1.25,radius*.45],
              color=[.12,.055,.025,0],contype="0",conaffinity="0",mass="0")
        bore=.0032
        for sign in (-1,1):
            _geom(body,item["name"]+f"_wall_y_{sign}","box",[half,(radius-bore)/2,radius],
                  [0,sign*(radius+bore)/2,0],color=[.98,.965,.91,0],mass=".002")
            _geom(body,item["name"]+f"_wall_z_{sign}","box",[half,bore,(radius-bore)/2],
                  [0,0,sign*(radius+bore)/2],color=[.98,.965,.91,0],mass=".001")
        _site(body,item["name"]+"_mount",[0,0,0])
        _site(world,f"marshmallow_source_{i+1:03d}",pos)
    for kind,xy,size,color in (("cookie_bottom",layout["cookie_supply_xy_m"],g["cookie_size_m"],[.69,.43,.19,1]),
                              ("cookie_top",layout.get("top_cookie_supply_xy_m",[layout["cookie_supply_xy_m"][0]+.085,layout["cookie_supply_xy_m"][1]]),g["cookie_size_m"],[.74,.49,.23,1]),
                              ("chocolate",layout["chocolate_supply_xy_m"],g["chocolate_size_m"],[.20,.075,.035,1])):
        for i in range(s["target_count"]):
            name=f"{kind}_{i+1:03d}"
            body=_body(world,name,[*xy,stack_floor+(i+.5)*(size[2]+.0003)],True)
            _geom(body,name+"_geom","box",[v/2 for v in size],color=color,mass=".012")
            if presentation_details:
                _ingredient_details(body,name,kind,size)
            _site(body,name+"_grasp",[0,0,size[2]/2])
    for key,entry in s["surfaces"].items():
        board=_body(world,entry["name"],[*entry["xy_m"],surface+entry["top_m"]/2])
        _geom(board,entry["name"]+"_geom","box",[entry["size_m"][0]/2,entry["size_m"][1]/2,entry["top_m"]/2],
              color=[.58,.39,.22,1] if key.startswith("assembly") else [.81,.84,.82,1])
        if presentation_details:
            x,y=np.asarray(entry["size_m"])/2
            z=entry["top_m"]/2
            if key.startswith("assembly"):
                for index in range(5):
                    _detail(board,f"{key}_grain_{index}","box",[.00015,y-.006,.00005],
                            [(index-2)*.032,0,z+.00005],[.48,.31,.17,1])
            else:
                for sign in (-1,1):
                    _detail(board,f"{key}_rim_x_{sign}","box",[.0015,y,.001],
                            [sign*(x-.002),0,z],[.94,.95,.92,1])
                    _detail(board,f"{key}_rim_y_{sign}","box",[x,.0015,.001],
                            [0,sign*(y-.002),z],[.94,.95,.92,1])
        entry["world_top_z_m"]=surface+entry["top_m"]
    stations = s["assembly_stations"] if preloaded else [dict(id="",site="assembly_slot_01",top_press_site="assembly_slot_01_top_press",top_staging_site="assembly_slot_01_top_cookie_staging",top_cookie_staging_offset_m=layout.get("top_cookie_staging_offset_m",[.06,-.06]))]
    for station in stations:
        a=s["surfaces"]["assembly"+("_"+station["id"] if preloaded else "")]
        _site(world,station["site"],[*a["xy_m"],a["world_top_z_m"]])
        _site(world,station["top_press_site"],[*a["xy_m"],a["world_top_z_m"]+.054])
        offset=station["top_cookie_staging_offset_m"]
        _site(world,station["top_staging_site"],[a["xy_m"][0]+offset[0],a["xy_m"][1]+offset[1],
              a["world_top_z_m"]+g["cookie_size_m"][2]/2+.002])
        if preloaded:
            station["world_top_z_m"] = a["world_top_z_m"]
    sv=s["surfaces"]["serving"]
    grid=layout["serving_grid"]
    for i in range(s["target_count"]):
        _site(world,f"serving_slot_{i+1:02d}",[
            sv["xy_m"][0]+(i%grid["columns"]-(grid["columns"]-1)/2)*grid["pitch_m"][0],
            sv["xy_m"][1]+(i//grid["columns"]-(grid["rows"]-1)/2)*grid["pitch_m"][1],sv["world_top_z_m"]])
    ds=s["surfaces"]["discard"]
    _site(world,"discard_zone",[*ds["xy_m"],ds["world_top_z_m"]])
    equality=root.find("equality")
    if equality is None:
        equality=ET.SubElement(root,"equality")
    for i,item in enumerate(s["skewers"]):
        ET.SubElement(equality,"weld",name=item["mount_weld"],body1=PREFIX+item["name"],
                      body2=PREFIX+s["marshmallows"][i]["name"],active="true" if preloaded else "false",solref=".004 1")


@contextmanager
def _empty_base_scenario():
    from cooke.kitchen.scene_layout import active_base, active_layout, use_layout
    previous=active_base("scene") or active_layout("scene")
    with TemporaryDirectory(prefix="smores_base_") as directory:
        path=Path(directory)/"base.yaml"
        path.write_text(yaml.safe_dump(dict(name="scene",layout="table.yaml",kitchen=dict(arm="yam",base="fixed"),objects={})))
        try:
            use_layout("scene",path)
            yield
        finally:
            use_layout("scene",previous)


def build_scene(scenario: Path, out: Path, *, robocasa_root=None, kitchen_python=None, panda_model=None) -> Path:
    """Persist a native scene and resolved geometry contract; retain home by joint name."""
    import mujoco
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    config=load_scene_config(scenario)
    output=Path(out).resolve()
    if output.suffix!=".xml":
        output=output/"scene.xml"
    output.parent.mkdir(parents=True,exist_ok=True)
    with _empty_base_scenario(), gr1_scene_with_tools(str(ROOT/"assets/fourier/gr1_robosuite/scene_gr1.xml"),"dex",
        scenario="scene",kitchen_layout=ROOT/"configs/kitchens/table.yaml",kitchen_robot="yam",gr1_base="mobile",
        robocasa_root=robocasa_root,kitchen_python=kitchen_python,panda_model=panda_model) as (path,_):
        base=mujoco.MjModel.from_xml_path(str(path))
        root=ET.parse(path).getroot()
        for name in ("geom_left_A1_col", "geom_right_A1_col"):
            geom=root.find(f".//geom[@name='{name}']")
            if geom is not None:
                rgba=geom.get("rgba", "1 1 1 1").split()
                geom.set("rgba", " ".join(rgba[:3]+["0"]))
        surface=float(base.site(PREFIX+"worktop").pos[2])
        for keys in list(root.findall("keyframe")):
            root.remove(keys)
        object_root = None if robocasa_root is None else Path(robocasa_root)/"robocasa/models/assets/objects/objaverse"
        add_smores_props(root,config,surface,object_root=object_root)
        compiled=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        qpos=compiled.qpos0.copy()
        for index in range(base.njnt):
            old=base.joint(index)
            new=compiled.joint(old.name)
            width=7 if int(old.type[0])==0 else (4 if int(old.type[0])==1 else 1)
            qpos[new.qposadr[0]:new.qposadr[0]+width]=base.key("home").qpos[old.qposadr[0]:old.qposadr[0]+width]
        keys=ET.SubElement(root,"keyframe")
        ET.SubElement(keys,"key",name="home",qpos=_numbers(qpos),ctrl=_numbers(base.key("home").ctrl))
        compiled=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        mujoco.mj_saveLastXML(str(output),compiled)
    mujoco.MjModel.from_xml_path(str(output))
    config["smores"]["worktop_world_z_m"]=surface
    config["resolved_dependencies"]={key:str(Path(value).resolve()) if value is not None else "repository_default"
        for key,value in dict(robocasa_root=robocasa_root,kitchen_python=kitchen_python,panda_model=panda_model).items()}
    output.with_suffix(".resolved.yaml").write_text(yaml.safe_dump(config,sort_keys=False))
    return output
