"""Measured envelopes, with explicit estimated contact geometry (metres).

No placement, policy, success or heat parameters live here. Polygonal rounded shells
are convex wall segments, never a solid hull closing the bowl opening.
"""
from __future__ import annotations

from copy import deepcopy
import math
import xml.etree.ElementTree as ET

from . import assets as za
from .roast_scene import _numbers


def values(entries):
    return {key: entry["v"] for key, entry in entries.items()}


def catalog(cfg):
    """Keep ranges and their epistemic status in the scene's resolved manifest."""
    result = deepcopy(cfg.get("real_objects", {}))
    for name, entries in result.items():
        for key, entry in entries.items():
            if entry.get("src") not in ("user_measured", "estimated", "derived", "photo_scaled", "authored"):
                raise ValueError(f"real_objects.{name}.{key}: missing provenance")
            if "v" not in entry or not entry.get("ref"):
                raise ValueError(f"real_objects.{name}.{key}: missing value/reference")
            if entry["src"] == "estimated" and "sensitivity" not in entry:
                raise ValueError(f"real_objects.{name}.{key}: estimated needs sensitivity")
    return result


def supply_region(source, resolved):
    """Exact authored source dish (or ingredient mat) when available; legacy single-tray fallback."""
    container = source.get("source_container")
    if container is not None:
        matches = [dish for dish in resolved.get("ingredient_dishes", []) + resolved.get("ingredient_mats", [])
                   if dish["name"] == container]
        if len(matches) != 1:
            raise ValueError(f"source {source['name']}: unknown or duplicate dish {container}")
        dish = matches[0]
        return dict(center_xy_m=dish["center_xyz_m"][:2], size_xyz_m=dish["size_xyz_m"])
    return resolved["sides"][source["source_side"]]["tray"]


def return_region(slot, tray):
    """Slot-specific authored blade return region inside one physical shared tray.

    This only supplies the geometry to the existing return checks. Floor contact,
    release, velocity, angle and dwell checks remain with the runtime unchanged.
    """
    region = slot.get("return_region")
    if region is None:
        return tray["center_xyz_m"], [v-2*tray["wall_m"] for v in tray["size_xy_m"]]
    if len(region["size_xy_m"]) != 2 or min(region["size_xy_m"]) <= 0:
        raise ValueError("slot return region needs two positive inside dimensions")
    return region["center_xyz_m"], region["size_xy_m"]


def supply_pose(food_xy, board_xy, board, skewer, marshmallow, grip_height_m, tip_cone_m=.01, tip_clearance_m=0):
    """Non-penetrating initial guess from estimated geometry, NOT a settled pose.

    Account for the forward shaft capsule and visible tip as well as the board.
    Initial food clearance may be positive; native settling must report actual
    food/table contacts rather than silently assuming that the food rests there.
    Native contact/COM/settle must still establish actual stable support.
    """
    fy = food_xy[1]
    front_y = board_xy[1] + board["size_xyz_m"][1]/2
    top = board["size_xyz_m"][2]
    mount = skewer["sites"]["mount"]
    length, radius = skewer["L"], skewer["r"]
    half_food, half_height = marshmallow["size_m"][0]/2, marshmallow["size_m"][2]/2
    grip_half_height = grip_height_m / 2
    grip_front = skewer["grip_start"]

    def vertical(theta):
        c,s=math.cos(theta),math.sin(theta)
        food=half_height*c+half_food*s
        shaft_low=food+(mount-(length/2-tip_cone_m))*s-radius
        visible_tip_low=food+(mount-(length/2-radius*.45))*s-radius*.45
        lift=max(0.,tip_clearance_m-shaft_low,tip_clearance_m-visible_tip_low)
        return food+lift,lift,shaft_low+lift,visible_tip_low+lift

    def clearance(theta):
        c, s = math.cos(theta), math.sin(theta)
        food_z,_,_,_ = vertical(theta)
        rod_z = food_z+mount*s
        shaft_axis_z = food_z+(fy-front_y)*math.tan(theta)
        shaft_clear = shaft_axis_z-radius-top
        grip_low_y = fy+(grip_front-mount)*c-grip_half_height*s
        grip_high_y = fy+(-length/2-mount)*c+grip_half_height*s
        overlaps = max(grip_low_y,grip_high_y) >= board_xy[1]-board["size_xyz_m"][1]/2
        overlaps &= min(grip_low_y,grip_high_y) <= front_y
        grip_clear = rod_z-grip_front*s-grip_half_height*c-top if overlaps else float("inf")
        return min(shaft_clear,grip_clear)

    lower, upper = 0.0, math.radians(15)
    if clearance(upper) < 0:
        raise ValueError("supply board initial support has no <=15 degree non-penetrating guess")
    for _ in range(50):
        mid = (lower+upper)/2
        if clearance(mid) >= .0001:
            upper = mid
        else:
            lower = mid
    angle = upper
    c, s = math.cos(angle), math.sin(angle)
    food_z,lift,shaft_low,visible_tip_low = vertical(angle)
    centre = [food_xy[0], fy-mount*c, food_z+mount*s]
    half = angle/2
    q = [math.sqrt(.5)*math.cos(half), -math.sqrt(.5)*math.sin(half),
         math.sqrt(.5)*math.sin(half), math.sqrt(.5)*math.cos(half)]
    def site(local_x):
        return [centre[0],centre[1]+local_x*c,centre[2]-local_x*s]
    return dict(center_xyz_m=centre, mount_xyz_m=[*food_xy,food_z], quat_wxyz=q,
                pitch_deg=math.degrees(angle), grasp_xyz_m=site(skewer["sites"]["grasp"]),
                axis_xyz=[0,c,-s],
                initial_food_table_clearance_m=lift,initial_forward_shaft_clearance_m=shaft_low,
                initial_visible_tip_clearance_m=visible_tip_low,
                tip_xyz_m=site(length/2), handle_end_xyz_m=site(-length/2))


def assembly_axes(yaw_deg, pitch_deg, support_normal):
    """Author a rod direction and upward face from geometry, not goal tolerances."""
    yaw,pitch=math.radians(yaw_deg),math.radians(pitch_deg)
    axis=[math.cos(yaw)*math.cos(pitch),math.sin(yaw)*math.cos(pitch),-math.sin(pitch)]
    dot=sum(a*n for a,n in zip(axis,support_normal))
    denominator=math.sqrt(max(0,1-dot*dot))
    if denominator<1e-8:
        raise ValueError("assembly rod cannot be parallel to support normal")
    up=[(n-a*dot)/denominator for a,n in zip(axis,support_normal)]
    return axis,up,abs(dot),denominator


def apply_layout(cfg, resolved, skewer, slot_builder):
    """Apply coordinator-authored XY only after an explicit prototype contract."""
    layout = cfg["layout"]["real_layout"]
    profile = catalog(cfg)
    tray = values(profile["plating_tray"])
    dish = values(profile["ingredient_dish"])
    board = values(profile["skewer_board"])
    food = values(cfg["food"])
    marsh = values(cfg["marshmallow"])
    cr, ch, mz = food["cracker_size_xyz_m"], food["chocolate_size_xyz_m"], marsh["size_m"][2]
    servings=resolved["counts"]["target"]+layout["inventory_spare_servings_per_side"]["v"]
    retained=[]
    for side in ("human","robot"):
        for kind,count in (("cracker",2*servings),("chocolate",servings)):
            candidates=[s for s in resolved["sources"] if s["source_side"]==side and s["kind"]==kind]
            if len(candidates)<count:
                raise ValueError("authored ingredient inventory cannot satisfy the approved serving count")
            retained.extend(candidates[:count])
    resolved["sources"]=retained
    resolved["ingredient_inventory_per_side"]=dict(cracker=2*servings,chocolate=servings,
        spare_servings=layout["inventory_spare_servings_per_side"]["v"],decision="N per side")
    resolved["real_layout_contract"] = deepcopy(layout["contract"])
    resolved["real_layout_inputs"] = deepcopy(layout)
    resolved["legacy_scaffold_checks"] = resolved["checks"]
    retained_checks={"rack_slot_count","marsh_between_apexes","marsh_inside_heat_zone","rack_marsh_gap",
        "on_table_grip_clears_worktop","human_holder_count","robot_holder_count","rack_com_between_apexes",
        "plate_clears_grill_feet","turner_total_length","hold_blade_above_racked_marsh","hold_inside_heat_zone"}
    resolved["checks"] = {key:value for key,value in resolved["legacy_scaffold_checks"].items() if key in retained_checks}
    resolved["ingredient_dishes"], resolved["skewer_boards"] = [], []
    supply_count = resolved["counts"]["supply_per_side"]
    offsets = layout["supply_x_offsets_m"]["task2" if resolved.get("turners") else "task1"]
    if len(offsets) != supply_count:
        raise ValueError("measured supply indices must preserve the existing per-side supply count")
    for side in ("human","robot"):
        side_layout = layout["sides"][side]
        bxy = side_layout["supply_board_xy_m"]
        resolved["skewer_boards"].append(dict(name=f"{side}_supply_board",center_xyz_m=[*bxy,0],yaw_deg=0))
        if "personal_board_xy_m" in side_layout:
            bd = resolved["sides"][side]["board"]
            xy = side_layout["personal_board_xy_m"]
            bd.update(center_xy_m=xy, top_xyz_m=[*xy,bd["size_xyz_m"][2]])
            bd["footprint"]["center_xy_m"] = xy
        groups=layout.get("ingredient_dish_groups",["cracker","chocolate"])
        if groups!=["cracker","chocolate"] or len(side_layout["dish_centers_xy_m"])!=2:
            raise ValueError("the measured layout requires exactly one cracker and one chocolate dish per side")
        ordinal={"cracker":0,"chocolate":0}
        for group_index,(kind, xy) in enumerate(zip(groups, side_layout["dish_centers_xy_m"])):
            count=groups.count(kind)
            ordinal[kind]+=1
            name = f"{side}_{kind}_dish"+(f"_{ordinal[kind]:02d}" if count>1 else "")
            resolved["ingredient_dishes"].append(dict(name=name,source_side=side,kind=kind,
                center_xyz_m=[*xy,0],size_xyz_m=dish["size_xyz_m"]))
            all_sources = [s for s in resolved["sources"] if s["source_side"]==side and s["kind"]==kind]
            if len(all_sources)%count:
                raise ValueError("balanced dish groups must preserve every original ingredient")
            chunk=len(all_sources)//count
            sources=all_sources[(ordinal[kind]-1)*chunk:ordinal[kind]*chunk]
            size = food[kind+"_size_xyz_m"]
            for order, source in enumerate(sources):
                layer = len(sources)-1-order
                source.update(source_container=name,stack_index=ordinal[kind]-1,stack_layer=layer,source_cell=group_index+1,
                    source_stack_id=f"{side}_{kind}_stack_{ordinal[kind]:02d}",blocked_by_initial=[s["name"] for s in sources[:order]],
                    center_xyz_m=[*xy,dish["floor_m"]+layout["ingredient_spawn_clearance_m"]["v"]+size[2]/2+layer*(size[2]+cfg["layout"]["ingredient_stacks"]["layer_gap_m"])])
        holder = resolved["sides"][side]["holder"]
        new_slots = []
        for i, dx in enumerate(offsets):
            fy = layout["supply_food_y_m"]
            pose = supply_pose([bxy[0]+dx,fy],bxy,board,skewer,marsh,cfg["skewer"]["grip_height_m"]["v"],
                cfg["skewer"]["tip_cone_m"]["v"],layout["supply_tip_spawn_clearance_m"]["v"])
            old = holder["slots"][i]
            slot = dict(name=old["name"], index=i+1, skewer_center_xyz_m=pose["center_xyz_m"],
                        grasp_xyz_m=pose["grasp_xyz_m"],tip_xyz_m=pose["tip_xyz_m"],mount_xyz_m=pose["mount_xyz_m"],
                        support_initial_pitch_deg=pose["pitch_deg"])
            slot["initial_clearances_m"]={key:pose[key] for key in ("initial_food_table_clearance_m",
                "initial_forward_shaft_clearance_m","initial_visible_tip_clearance_m")}
            slot["axis_xyz"] = pose["axis_xyz"]
            new_slots.append(slot)
            sname, mname = f"{side}_skewer_{i+1:02d}", f"{side}_marshmallow_{i+1:02d}"
            next(s for s in resolved["skewers"] if s["name"]==sname).update(
                center_xyz_m=pose["center_xyz_m"],quat_wxyz=pose["quat_wxyz"],support_initial_pitch_deg=pose["pitch_deg"],
                initial_clearances_m=dict(slot["initial_clearances_m"]))
            next(s for s in resolved["marshmallows"] if s["name"]==mname).update(
                center_xyz_m=pose["mount_xyz_m"],quat_wxyz=pose["quat_wxyz"])
        holder.update(slots=new_slots,style="measured_board",rails=[],rest_from_tip_m=[],
                      center_xy_m=[bxy[0],sum(s["skewer_center_xyz_m"][1] for s in new_slots)/len(new_slots)],
                      pitch_m=abs(new_slots[1]["skewer_center_xyz_m"][0]-new_slots[0]["skewer_center_xyz_m"][0]))
    centre = layout["plating_center_xy_m"]
    floor = tray["floor_m"]
    size = tray["size_xyz_m"]
    slots = []
    if resolved.get("turners"):
        params = values(cfg["turner"])
        geometry = za.turner_geometry(params)
        local_grip=geometry["handle_end"]+.02
        grip_height=geometry.get("grip_z",lambda x:geometry["rise"]+params["handle_height_m"]/2)(local_grip)
        resolved["turner"]["grip_local_xyz_m"]=[local_grip,0,grip_height]
        resolved["turner"]["handle_axis_local_xyz"]=geometry.get("handle_axis_xyz",[1,0,0])
        resolved["turner"]["mass_status"]="density-based estimate; not weighed"
        resolved["turner"]["com_z_m"]=geometry.get("com_z")
        resolved["turner"]["height_datum_status"]=params.get("height_datum","legacy")
        for hold in resolved["turner_holds"].values():
            hx,hy,hz=hold["body_origin_xyz_m"]
            hd=hold["handle_dir_x"]
            hold["grip_xyz_m"]=[hx-hd*local_grip,hy,hz+grip_height]
            hold["handle_top_z_m"]=hz+params.get("handle_end_height_m",geometry["rise"]+params["handle_height_m"])
        angle = math.radians(layout["turner_initial_pitch_deg"]["v"])
        origin_z = floor+geometry["front"]*math.sin(angle)+.0002
        shared_name = "assembly_tray_01"
        resolved["plating"] = dict(kind="trays",top_m=floor,rows=2,columns=2,trays=[dict(
            name=shared_name,profile="plating_tray",center_xyz_m=[*centre,0],size_xy_m=size[:2],floor_m=floor,
            rim_m=size[2]-floor,wall_m=tray["wall_m"],yaw_deg=0)])
        turners = []
        for i, entry in enumerate(layout["task2_slots"]):
            bx,by = entry["blade_center_xy_m"]
            x,y = entry["food_center_xy_m"]
            yaw = entry["turner_yaw_deg"]
            yr = math.radians(yaw)
            normal=[math.cos(yr)*math.sin(angle),math.sin(yr)*math.sin(angle),math.cos(angle)]
            pitch=layout["task2_assembly_pitch_deg"]["v"][i]
            axis3,up,along,vertical=assembly_axes(entry["rod_yaw_deg"],pitch,normal)
            support_half=along*marsh["size_m"][0]/2+vertical*mz/2
            stack=cr[2]+ch[2]+support_half
            blade_xy=[x-normal[0]*stack,y-normal[1]*stack]
            local_forward=(blade_xy[0]-bx)*math.cos(yr)+(blade_xy[1]-by)*math.sin(yr)
            blade_z=origin_z-local_forward*math.tan(angle)+params["blade_thickness_m"]/math.cos(angle)
            food_z=blade_z+normal[2]*stack
            axis_angle = math.radians(entry["rod_yaw_deg"])
            axis = [round(math.cos(axis_angle),8),round(math.sin(axis_angle),8)]
            slot = slot_builder(i,i%2,i//2,x,y,blade_z+normal[2]*cr[2]/2,blade_z+normal[2]*(cr[2]+ch[2]/2),
                                food_z,food_z+up[2]*(mz/2+cr[2]/2),skewer,skewer["L"],axis_xy=axis,axis_xyz=axis3)
            slot["skewer_up_xyz"]=up
            slot["bottom_cracker_xyz_m"]=[blade_xy[j]+normal[j]*cr[2]/2 for j in (0,1)]+[blade_z+normal[2]*cr[2]/2]
            slot["chocolate_xyz_m"]=[blade_xy[j]+normal[j]*(cr[2]+ch[2]/2) for j in (0,1)]+[blade_z+normal[2]*(cr[2]+ch[2]/2)]
            slot["top_cracker_xyz_m"]=[v+u*(mz/2+cr[2]/2) for v,u in zip([x,y,food_z],up)]
            name = f"turner_{i+1:02d}"
            local_grip = geometry["handle_end"]+.02
            gx = bx+math.cos(yr)*local_grip*math.cos(angle)+normal[0]*grip_height
            gy = by+math.sin(yr)*local_grip*math.cos(angle)+normal[1]*grip_height
            gz = origin_z-local_grip*math.sin(angle)+grip_height*math.cos(angle)
            region = dict(center_xyz_m=[bx,by,0],size_xy_m=layout["turner_return_region_size_xy_m"])
            affordance_side = "human" if bx < centre[0] else "robot"
            slot.update(tray=shared_name,turner=name,turner_handle_side=affordance_side,turner_handle_dir_x=0,
                turner_axis_xyz=[math.cos(yr)*math.cos(angle),math.sin(yr)*math.cos(angle),-math.sin(angle)],
                turner_blade_center_xyz_m=[bx+normal[0]*params["blade_thickness_m"],by+normal[1]*params["blade_thickness_m"],origin_z+normal[2]*params["blade_thickness_m"]],
                turner_grip_xyz_m=[gx,gy,gz],return_region=region)
            slots.append(slot)
            q = [math.cos(yr/2)*math.cos(angle/2),-math.sin(yr/2)*math.sin(angle/2),
                 math.cos(yr/2)*math.sin(angle/2),math.sin(yr/2)*math.cos(angle/2)]
            turners.append(dict(name=name,center_xyz_m=[bx,by,origin_z],yaw_deg=yaw,quat_wxyz=q,
                                tray=shared_name,slot=slot["name"],handle_side=affordance_side))
        resolved["turners"] = turners
    else:
        for i,entry in enumerate(layout["task1_slots"]):
            x,y = entry["food_center_xy_m"]
            yaw = math.radians(entry["rod_yaw_deg"])
            axis3,up,along,vertical=assembly_axes(entry["rod_yaw_deg"],layout["task1_assembly_pitch_deg"]["v"],[0,0,1])
            food_z=floor+cr[2]+ch[2]+along*marsh["size_m"][0]/2+vertical*mz/2
            slot=slot_builder(i,i%3,i//3,x,y,floor+cr[2]/2,floor+cr[2]+ch[2]/2,
                food_z,food_z+up[2]*(mz/2+cr[2]/2),skewer,skewer["L"],
                axis_xy=[round(math.cos(yaw),8),round(math.sin(yaw),8)],axis_xyz=axis3)
            slot["skewer_up_xyz"]=up
            slot["top_cracker_xyz_m"]=[v+u*(mz/2+cr[2]/2) for v,u in zip([x,y,food_z],up)]
            slots.append(slot)
        resolved["plating"] = dict(kind="plate",profile="plating_tray",top_m=floor,rim_m=size[2]-floor,
            center_xy_m=centre,rows=3,columns=2,x_m=[centre[0]-size[0]/2,centre[0]+size[0]/2],
            y_m=[centre[1]-size[1]/2,centre[1]+size[1]/2],
            footprint=dict(center_xy_m=centre,size_xyz_m=size),yaw_deg=0)
    if len(slots) != resolved["counts"]["target"]:
        raise ValueError("measured layout must preserve target and plating slot counts")
    resolved["plating_slots"] = slots
    resolved["checks"]["measured_count_preserved"] = dict(ok=True,detail="N6/N4 unchanged; ingredient N servings and loaded-skewer N per side")
    resolved["validation_status"] = "prototype: native settle and loaded path gates open; estimated support parameters"


def _rounded_ring(size, radius, samples=4):
    hx, hy = size[0] / 2, size[1] / 2
    if not 0 < radius < min(hx, hy):
        raise ValueError("corner radius must fit inside the rounded rectangle")
    points = []
    for cx, cy, start in ((hx-radius, hy-radius, 0), (-hx+radius, hy-radius, 90),
                          (-hx+radius, -hy+radius, 180), (hx-radius, -hy+radius, 270)):
        for j in range(samples + 1):
            angle = math.radians(start + j * 90 / samples)
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return points


def _prism(points, lower, upper):
    return [[x, y, z] for z in (lower, upper) for x, y in points]


def _mesh_geom(root, b, body, name, vertices, rgba, **attrs):
    mesh = za._mesh(root, b.prefix + name + "_mesh", vertices)
    return ET.SubElement(body, "geom", name=b.prefix + name, type="mesh", mesh=mesh,
                         rgba=_numbers(rgba), friction=".8 .01 .001", solref=".006 1", **attrs)


def add_shell(root, b, parent, name, pos, params, quat=None):
    """Fixed flared rounded tray/dish; height is TOTAL outside height, not rim above floor.

    flat_size_xy_m is an estimated outside bottom footprint. The usable inside
    bottom is smaller by wall thickness. All contacts are provisional.
    """
    outer = params["size_xyz_m"]
    flat = params["flat_size_xy_m"]
    wall, floor = params["wall_m"], params["floor_m"]
    radius = params["corner_radius_m"]
    if not (0 < floor < outer[2] and all(2*wall < flat[i] < outer[i] for i in (0, 1))):
        raise ValueError("shell floor/wall/flat footprint must fit the measured envelope")
    bottom_r = min(radius * min(flat[i]/outer[i] for i in (0, 1)), min(flat)/3)
    bot = _rounded_ring(flat, bottom_r)
    top = _rounded_ring(outer[:2], radius)
    inner_bot = _rounded_ring([s - 2*wall for s in flat], bottom_r-wall)
    inner_top = _rounded_ring([s - 2*wall for s in outer[:2]], radius-wall)
    body = b.body(parent, name, pos, quat=quat)
    rgba = params["rgba"]
    material = za._material(root, b.prefix + name + "_material", specular="0.6", shininess="0.7")
    _mesh_geom(root, b, body, name + "_floor", _prism(bot, 0, floor), rgba, material=material)
    for i in range(len(top)):
        j = (i+1) % len(top)
        vertices = [[*bot[k], 0] for k in (i, j)] + [[*inner_bot[k], floor] for k in (i, j)]
        vertices += [[*top[k], outer[2]] for k in (i, j)] + [[*inner_top[k], outer[2]] for k in (i, j)]
        _mesh_geom(root, b, body, f"{name}_wall_{i:02d}", vertices, rgba, material=material)
    b.site(body, name + "_floor_center", [0, 0, floor])
    return body


def add_board(root, b, parent, name, pos, params, quat=None):
    sx, sy, height = params["size_xyz_m"]
    c = params["corner_cut_m"]
    if not 0 < c < min(sx, sy)/2:
        raise ValueError("corner cut must fit inside the board")
    hx, hy = sx/2, sy/2
    points = [(hx-c,hy),(-hx+c,hy),(-hx,hy-c),(-hx,-hy+c),
              (-hx+c,-hy),(hx-c,-hy),(hx,-hy+c),(hx,hy-c)]
    body = b.body(parent, name, pos, quat=quat)
    _mesh_geom(root, b, body, name + "_geom", _prism(points, 0, height), params["rgba"])
    b.site(body, name + "_top", [0, 0, height])
    return body


