"""Shared Grill s'mores scene for ``smores_base`` and ``smores_choco``.

``configs/tasks/smores/scene.yaml`` is the single source of the dimensions (each with src/ref) and of the
authored layout. ``load_scene_config`` / ``resolve`` are pure Python (stdlib + PyYAML); ``build_scene`` writes the
native MJCF on the table kitchen with the GR1 and the fixed dual YAM (same kitchen path as ``smores.roast_scene``).

Kept from v3 (``smores_preloaded_v3``): object prefix ``prop_``, passive preload weld + own-pair contact exclude,
cutting_board_13 boards and white counter, two ingredient trays with role-neutral cracker/chocolate stacks, the v4n
shared discard tray. Replaced: heater -> Grill Smart + Miras plate + two tent racks (K = 4, centre free), steel rod
+ cylinder -> bamboo skewer + flat marshmallow, 45 mm -> 55 x 45 mm crackers, plating -> A1 reduced plate (6 slots).
Variant ``choco_turner``: six rimmed trays (one per slot) with a teppanyaki turner each replace the plate.

Metres, world Z up, WXYZ. Positions in ``resolved`` are relative to the worktop (z) until ``build_scene`` records
``worktop_world_z_m``. Grill heat visuals: ``smores.heat.add_grill_visual_geoms`` is applied to every marshmallow
before compilation.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from . import roast_scene as base
from .common import scene_path
from . import assets as za
from . import heater_device as grill_device
from . import real_objects as real
from . import layout as fl

from cooke.kitchen.scene_layout import kitchen_file

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENARIO = ROOT / "configs/scenarios/smores_base.yaml"
SOURCES = ("product_spec", "user_measured", "photo_scaled", "estimated", "derived", "authored")
YAW_Y = 90.0


def _vals(section, label, prov):
    out = {}
    for key, entry in section.items():
        if not isinstance(entry, dict) or "v" not in entry or entry.get("src") not in SOURCES:
            raise ValueError(f"{label}.{key}: needs v and src in {SOURCES}")
        out[key] = entry["v"]
        prov[f"{label}.{key}"] = deepcopy(entry)
    return out


def _merge(dst, patch):
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict) and "v" not in v:
            _merge(dst[k], v)
        else:
            dst[k] = deepcopy(v)


r = base._r


def head_group_low_points(Z):
    """Bottom z (worktop frame) of each lamp-head part, from the smores.assets / smores.heater_device construction."""
    rim, dome = float(Z["head_rim_z_m"]), float(Z["dome_top_z_m"])
    band = 0.03
    kd = Z["knob_dial_collision"]
    return dict(shade_rim=rim, lamp_ring=rim - 0.001, dome_collision=(rim + band) - (dome - rim - band),
                knob_housing=float(Z["knob_box_z_m"][0]), knob_dial=float(kd["z_m"]) - float(kd["radius_m"]))


def _raise_lamp_head(cfg):
    """Raise the whole lamp-head group so the visible SHADE RIM (``head_rim_z_m``, lowest point of the
    shade) sits ``head_clearance_above_rack_apex_m`` above the rack apex (12.7 cm measured to the shade
    rim). Shade, dome, nub, lamp ring/glow and lamp light follow ``head_rim_z_m``; the knob housing, dial collision and
    the neck's upper points (graded from the root) move by the same delta, so the knob housing / dome collision bottom
    stays 6 mm below the rim. Idempotent per cfg."""
    Zc = cfg["grill"]
    entry = Zc.get("head_clearance_above_rack_apex_m")
    if not entry or entry.get("applied_delta_m") is not None:
        return None
    vals = lambda sec: {k: v["v"] for k, v in cfg[sec].items()}  # noqa: E731
    Z = vals("grill")
    apex = za.grill_geometry(Z, vals("plate"), vals("rack"))["apex_z"]
    rim0 = float(Z["head_rim_z_m"])
    lowest0 = min(head_group_low_points(Z).values())
    delta = float(entry["v"]) - (rim0 - apex)
    root_z = float(Z["neck_polyline_yz_m"][0][1])
    for key in ("head_rim_z_m", "dome_top_z_m", "top_z_m"):
        Zc[key] = dict(Zc[key], v=float(Z[key]) + delta, raised_m=delta)
    Zc["knob_box_z_m"] = dict(Zc["knob_box_z_m"], v=[float(z) + delta for z in Z["knob_box_z_m"]], raised_m=delta)
    dial = dict(Z["knob_dial_collision"], z_m=float(Z["knob_dial_collision"]["z_m"]) + delta)
    Zc["knob_dial_collision"] = dict(Zc["knob_dial_collision"], v=dial, raised_m=delta)
    grade = lambda z: min(1.0, max(0.0, (z - root_z) / (rim0 - root_z)))  # noqa: E731
    Zc["neck_polyline_yz_m"] = dict(Zc["neck_polyline_yz_m"], raised_m=delta,
                                    v=[[float(y), float(z) + delta * grade(float(z))] for y, z in Z["neck_polyline_yz_m"]])
    entry["applied_delta_m"] = delta
    entry["rim_above_apex_before_m"] = rim0 - apex
    entry["lowest_above_apex_before_m"] = lowest0 - apex
    return delta


def resolve(cfg: dict, variant: str | None) -> dict:
    prov = {}
    if variant in ("choco_turner", "choco_turner_split"):
        _merge(cfg, deepcopy(cfg["variants"][variant].get("patch", {})))
    measured=cfg["layout"].get("real_layout",{})
    if measured.get("enabled") and (variant or "base") in measured.get("enabled_variants",[]):
        cfg["grill"]["centre_xy_m"].update(v=list(measured["grill_center_xy_m"]),src="authored",ref="measured-layout candidate: neck inside worktop; unloaded geometry only, reach deferred")
        if variant=="choco_turner":
            cfg["variants"][variant]["hold"]["blade_centre_xy_m"]=list(measured["grill_center_xy_m"])
        centre=measured["plating_center_xy_m"]
        tray=cfg["real_objects"]["plating_tray"]
        size=tray["size_xyz_m"]["v"]
        cfg["layout"]["plating"].update(x_m=[centre[0]-size[0]/2,centre[0]+size[0]/2],
            y_m=[centre[1]-size[1]/2,centre[1]+size[1]/2],floor_m=tray["floor_m"]["v"],
            rim_m=size[2]-tray["floor_m"]["v"])
        spare=measured["supply_spares_per_side"]["v"]
        cfg["counts"]["spares_per_side"].update(v=spare,src="authored",ref="measured layout: N per side without spare loaded skewers")
        cfg["counts"]["supply_per_side"].update(v=cfg["counts"]["target_count"]["v"]+spare,src="derived",ref="N plus zero spares")
        offsets=measured["supply_x_offsets_m"]["task2" if variant=="choco_turner" else "task1"]
        for side in ("human","robot"):
            bx=measured["sides"][side]["supply_board_xy_m"][0]
            cfg["layout"]["holder"][side+"_x_m"]=[bx+offset for offset in offsets]
    _raise_lamp_head(cfg)
    counts = _vals(cfg["counts"], "counts", prov)
    Z = _vals(cfg["grill"], "grill", prov)
    P = _vals(cfg["plate"], "plate", prov)
    R = _vals(cfg["rack"], "rack", prov)
    S = _vals(cfg["skewer"], "skewer", prov)
    M = _vals(cfg["marshmallow"], "marshmallow", prov)
    F = _vals(cfg["food"], "food", prov)
    lay = cfg["layout"]
    prefix = cfg["object_prefix"]
    n, spares, k_rack = int(counts["target_count"]), int(counts["spares_per_side"]), int(counts["rack_slots"])
    choco = variant in ("choco_turner", "choco_turner_split")
    flat = variant == "flat"
    if variant not in (None, "choco_turner", "choco_turner_split", "flat"):
        raise ValueError(f"unknown variant {variant!r}; YAML lists {sorted(cfg.get('variants', {}))}")
    checks = {}

    def check(name, ok, detail):
        checks[name] = dict(ok=bool(ok), detail=detail)
        if not ok:
            raise ValueError(f"layout check {name} failed: {detail}")

    cx, cy = Z["centre_xy_m"]
    g = za.grill_geometry(Z, P, R)
    sk = za.skewer_layout(S, M)
    L, rod_r = sk["L"], sk["r"]
    rod_z = g["apex_z"] + rod_r
    far_apex_y, near_apex_y = cy + g["apex_y_l"], cy - g["apex_y_l"]
    tip_y = far_apex_y + lay["rack_tip_overhang_m"]
    centre_y = tip_y - L / 2
    rack_slots = []
    xs = [float(x) for x in lay["rack_slot_x_m"]]
    check("rack_slot_count", len(xs) == k_rack, f"{len(xs)} == {k_rack}")
    for i, x in enumerate(xs):
        rack_slots.append(dict(
            name=f"rack_slot_{i + 1:02d}", index=i + 1,
            axis_xyz_m=r([x, cy, rod_z]), skewer_center_xyz_m=r([x, centre_y, rod_z]),
            tip_xyz_m=r([x, tip_y, rod_z]), mount_xyz_m=r([x, centre_y + sk["sites"]["mount"], rod_z]),
            grasp_xyz_m=r([x, centre_y + sk["sites"]["grasp"], rod_z]),
            handle_end_xyz_m=r([x, centre_y - L / 2, rod_z])))
    mx, my, mz = M["size_m"]
    mount_y = centre_y + sk["sites"]["mount"]
    lcheck = (lambda name, ok, detail: checks.__setitem__(name, dict(ok=bool(ok), detail=detail, skipped="flat: re-checked in grill_flat_layout"))) if flat else check
    lcheck("marsh_between_apexes", near_apex_y < mount_y - mx / 2 and mount_y + mx / 2 < far_apex_y,
          f"marsh y [{mount_y - mx / 2:.4f},{mount_y + mx / 2:.4f}] inside apexes [{near_apex_y:.4f},{far_apex_y:.4f}]")
    lcheck("marsh_inside_heat_zone", abs(mount_y - cy) + mx / 2 <= P["inner_m"][1] / 2 and rod_z + mz / 2 < Z["head_rim_z_m"],
          "marsh inside the plate-interior footprint and under the lamp")
    gaps = [b_ - a_ - my for a_, b_ in zip(xs, xs[1:])]
    check("rack_marsh_gap", min(gaps) > 0.01, f"min gap {min(gaps):.4f}")
    grill_out = dict(
        center_xy_m=[cx, cy], geometry={k: (r(v) if isinstance(v, (int, float)) else v) for k, v in g.items()},
        heat_zone_world=dict(center_xyz_m=r([cx, cy, g["heat_zone"]["center_l"][2]]), half_m=r(g["heat_zone"]["half"])),
        rack_apex_y_m=r([near_apex_y, far_apex_y]), rack_apex_z_m=r(g["apex_z"]),
        head=dict(center_xy_m=[cx, cy], radius_m=g["head_radius"], rim_z_m=Z["head_rim_z_m"]),
        knob_box=_knob_aabb(Z, cx, cy), head_yaw_deg=Z.get("head_yaw_deg", 0.0),
        centre_free_x_m=lay["rack_centre_free_x_m"])
    H = lay["holder"]
    supply = int(counts.get("supply_per_side", n + spares))
    sides = {}
    on_table = H.get("style", "rails") == "on_table"
    rest = [] if on_table else H["rest_from_tip_m"]
    mz_half = M["size_m"][2] / 2
    rail_h = (mz_half - rod_r) if on_table else H["rail_height_m"]
    if on_table:
        check("on_table_grip_clears_worktop", mz_half - S["grip_height_m"] / 2 >= 0,
              f"grip plate bottom {mz_half - S['grip_height_m'] / 2:.4f} above the worktop when the marshmallow lies flat")
    for side in ("human", "robot"):
        hx = [float(v) for v in H[f"{side}_x_m"]]
        check(f"{side}_holder_count", len(hx) == supply, f"{len(hx)} == {supply}")
        c_y = H["tip_y_m"] - L / 2
        slots = [dict(name=f"{side}_skewer_slot_{k + 1:02d}", index=k + 1,
                      skewer_center_xyz_m=r([x, c_y, rail_h + rod_r]),
                      grasp_xyz_m=r([x, c_y + sk["sites"]["grasp"], rail_h + rod_r]),
                      tip_xyz_m=r([x, H["tip_y_m"], rail_h + rod_r]),
                      mount_xyz_m=r([x, c_y + sk["sites"]["mount"], rail_h + rod_r])) for k, x in enumerate(hx)]
        rails = []
        for j, d in enumerate(rest):
            yy = H["tip_y_m"] - d
            rails.append(dict(name=f"{side}_holder_rail_{j + 1}", center_xy_m=r([(hx[0] + hx[-1]) / 2, yy]),
                              size_xyz_m=r([hx[-1] - hx[0] + 0.02, H["rail_width_m"], rail_h])))
        bxy = lay["boards"][side]
        bsize = lay["boards"]["size_xyz_m"]
        T = lay["ingredient_trays"]
        txy = T[side]
        tsize = [*T["size_xyz_m"], T["floor_m"] + T["rim_m"]]
        sides[side] = dict(
            holder=dict(center_xy_m=r([(hx[0] + hx[-1]) / 2, c_y]), pitch_m=r(hx[1] - hx[0]), axis_xy=[0.0, 1.0],
                        rail_height_m=rail_h, rails=rails, slots=slots, rest_from_tip_m=rest,
                        style="on_table" if on_table else "rails"),
            board=dict(center_xy_m=bxy, size_xyz_m=bsize, top_xyz_m=[*bxy, bsize[2]],
                       footprint=dict(center_xy_m=bxy, size_xyz_m=bsize, z_m=[0, bsize[2]])),
            tray=dict(center_xy_m=txy, size_xyz_m=tsize, floor_m=T["floor_m"], rim_m=T["rim_m"], wall_m=T["wall_m"]))
        check(f"{side}_holder_rest_clears_marsh",
              all(d + 0.008 < M["top_end_from_tip_m"] or d - 0.008 > M["top_end_from_tip_m"] + mx for d in rest),
              f"rails at {rest} from the tip vs marsh {M['top_end_from_tip_m']}+{mx}")
    k = sk
    m_parts = k["mass"]
    if "com_from_centre" in k:
        S["mass_kg"] = k["total_mass"]
        com_x = (k["total_mass"] * k["com_from_centre"] + M["mass_kg"] * k["sites"]["mount"]) / (k["total_mass"] + M["mass_kg"])
    else:
        xs_parts = dict(shaft=(k["tip"] - S["tip_cone_m"] + k["shaft_end"]) / 2, transition=(k["shaft_end"] + k["grip_start"]) / 2,
                        grip=-L / 2 + k["grip_len"] / 2)
        com_x = (sum(m_parts[p] * xs_parts[p] for p in m_parts) + M["mass_kg"] * k["sites"]["mount"]) / (S["mass_kg"] + M["mass_kg"])
    loaded_com_from_tip = k["tip"] - com_x
    if rest:
        check("holder_com_between_rails", min(rest) < loaded_com_from_tip < max(rest),
              f"loaded COM {loaded_com_from_tip:.4f} from tip between {rest}")
    lcheck("rack_com_between_apexes", lay["rack_tip_overhang_m"] < loaded_com_from_tip < lay["rack_tip_overhang_m"] + (far_apex_y - near_apex_y),
          f"loaded COM {loaded_com_from_tip:.4f} from tip between apexes")
    D = lay["discard_tray"]
    discard = dict(center_xy_m=D["center_xy_m"], size_xyz_m=D["size_xyz_m"], wall_m=D["wall_m"],
                   drop_xyz_m=r([*D["center_xy_m"], D["size_xyz_m"][2] + 0.05]))
    cr, ch = F["cracker_size_xyz_m"], F["chocolate_size_xyz_m"]
    out = dict(schema="smores_resolved/1", prefix=prefix, variant=variant or "base",
               real_objects=real.catalog(cfg),
               task_id="smores_choco" if choco else "smores_base",
               axis="+Y", axis_xy=[0.0, 1.0], across_xy=[1.0, 0.0],
               table=dict(center_xy_m=lay["table_center_xy_m"], size_xy_m=lay["table_size_xy_m"]),
               bands=lay["bands_x_m"], grill=grill_out,
               rack=dict(slots=rack_slots, apex_z_m=r(g["apex_z"]), rod_axis_z_m=r(rod_z), centre_free_x_m=lay["rack_centre_free_x_m"]),
               sides=sides, discard=discard,
               skewer=dict(length_m=L, radius_m=rod_r, handle_m=k["grip_len"], mass_kg=S["mass_kg"],
                           local_sites_x_m={kk: r(v) for kk, v in k["sites"].items()}, mass_split_kg={kk: r(v, 7) for kk, v in m_parts.items()},
                           loaded_com_from_tip_m=r(loaded_com_from_tip)),
               marshmallow=dict(size_m=M["size_m"], mass_kg=M["mass_kg"], height_m=mz),
               food=dict(cracker_size_xyz_m=cr, chocolate_size_xyz_m=ch, cracker_mass_kg=F["cracker_mass_kg"],
                         chocolate_mass_kg=F["chocolate_mass_kg"]))
    slots = []
    if not choco:
        Pl = lay["plating"]
        floor = Pl["floor_m"]
        rows, cols = Pl["rows_x_m"], Pl["cols_marsh_y_m"]
        check("plating_slot_count", len(rows) * len(cols) == n, f"{len(rows)}x{len(cols)} == {n}")
        for kk in range(n):
            j, i = divmod(kk, len(rows))
            x, y = rows[i], cols[j]
            bottom_z = floor + cr[2] / 2
            choc_z = floor + cr[2] + ch[2] / 2
            food_z = floor + cr[2] + ch[2] + mz / 2
            top_z = food_z + mz / 2 + cr[2] / 2
            slots.append(_slot(kk, i, j, x, y, bottom_z, choc_z, food_z, top_z, sk, L))
        out["plating"] = dict(kind="plate", x_m=Pl["x_m"], y_m=Pl["y_m"], top_m=floor, rim_m=Pl["rim_m"],
                              center_xy_m=r([sum(Pl["x_m"]) / 2, sum(Pl["y_m"]) / 2]),
                              footprint=dict(center_xy_m=r([sum(Pl["x_m"]) / 2, sum(Pl["y_m"]) / 2]),
                                             size_xyz_m=r([Pl["x_m"][1] - Pl["x_m"][0], Pl["y_m"][1] - Pl["y_m"][0], floor + Pl["rim_m"]])),
                              rows=len(rows), columns=len(cols))
        check("plate_clears_grill_feet", Pl["y_m"][1] < cy - Z["foot_pad_centre_m"] - 0.02,
              f"plate +Y end {Pl['y_m'][1]} < front feet")
    else:
        V = cfg["variants"][variant]
        Tn = _vals(cfg["turner"], "turner", prov)
        Tr = _vals(V["tray"], f"variants.{variant}.tray", prov)
        tg = za.turner_geometry(Tn)
        check("turner_total_length", abs(tg["total_length"] - Tn["total_length_m"]) < 0.002,
              f"derived {tg['total_length']:.4f} vs {Tn['total_length_m']}")
        floor = Tr["floor_m"]
        stack_to_rod_bottom = Tn["blade_thickness_m"] + cr[2] + ch[2] + mz / 2 - rod_r
        tray_g = za.tray_geometry(Tr, Tn, stack_to_rod_bottom)
        wall = Tr["wall_m"]
        sx, sy = Tr["size_xy_m"]
        rows, dirs, cols = V["rows_x_m"], V["rows_handle_dir_x"], V["cols_marsh_y_m"]
        check("tray_slot_count", len(rows) * len(cols) == n, f"{len(rows)}x{len(cols)} == {n}")
        check("turner_com_ahead_of_rim", tray_g["com_margin_to_rim_m"] > 0.005,
              f"COM margin {tray_g['com_margin_to_rim_m']:.4f}")
        style = V.get("tray_style", "neck_rim")
        alt = V.get("tray_alternatives", {})
        rim, support, notch = tray_g["rim_m"], None, None
        contact = tray_g["contact_from_front_m"]
        if style == "low_rim_support":
            rim = alt.get("low_rim_m", 0.009)
            contact = alt.get("low_rim_wall_from_front_m", 0.129)
            support = dict(from_front_m=alt.get("support_from_front_m", 0.165), size_xy_m=[0.02, 0.02], top_m=tg["rise"])
        elif style == "notched":
            rim = tg["rise"]
            contact = alt.get("notched_wall_from_front_m", 0.160)
            notch = dict(width_m=alt.get("notch_width_m", 0.012), bottom_m=stack_to_rod_bottom - Tr["rod_clearance_m"])
        elif style == "none":
            floor = 0.0
        elif style != "neck_rim":
            raise ValueError(f"unknown tray_style {style!r}")
        check("rim_below_rod", rim < stack_to_rod_bottom or notch is not None, f"rim {rim} < rod bottom {stack_to_rod_bottom}")
        tray_g.update(style=style, rim_m=rim, wall_from_front_m=contact, support=support, notch=notch,
                      rod_bottom_above_floor_m=stack_to_rod_bottom)
        trays, turners = [], []
        blade_z = floor + 0.0
        bl = Tn["blade_length_m"]
        for kk in range(n):
            j, i = divmod(kk, len(rows))
            x, hd = rows[i], int(dirs[i])
            y = cols[j] + V.get("rows_y_offset_m", [0.] * len(rows))[i]
            wall_in = x + hd * (sx / 2 - wall)
            front = wall_in - hd * contact
            bc = front + hd * bl / 2
            if "rows_blade_center_x_m" in V:
                bc = V["rows_blade_center_x_m"][i]
                front = bc - hd * bl / 2
            handle_gap = float(V.get("rows_handle_notch_width_m", [0.] * len(rows))[i])
            check(f"tray_{kk + 1}_handle_rim", tg["underside"](-hd * (wall_in-bc)) >= rim-1e-8 or
                  handle_gap >= Tn["neck_width_m"] + .004,
                  "neck clears the original rim or an authored handle-side opening")
            far_in = x - hd * (sx / 2 - wall)
            check(f"tray_{kk + 1}_blade_inside", (far_in - front) * (-hd) > 0.002, "blade front inside the far wall")
            check(f"tray_{kk + 1}_blade_width", Tn["blade_front_width_m"] / 2 < sy / 2 - wall, "blade inside the side walls")
            bottom_z = blade_z + Tn["blade_thickness_m"] + cr[2] / 2
            choc_z = bottom_z + cr[2] / 2 + ch[2] / 2
            food_z = choc_z + ch[2] / 2 + mz / 2
            top_z = food_z + mz / 2 + cr[2] / 2
            slot = _slot(kk, i, j, bc, y, bottom_z, choc_z, food_z, top_z, sk, L)
            tname, trname = turner_name(kk), f"assembly_tray_{kk + 1:02d}"
            grip_d = -(tg["handle_end"] + 0.02)
            side = "human" if hd < 0 else "robot"
            slot.update(tray=trname, turner=tname, turner_handle_side=side, turner_handle_dir_x=hd,
                        turner_blade_center_xyz_m=r([bc, y, blade_z + Tn["blade_thickness_m"]]),
                        turner_grip_xyz_m=r([bc + hd * grip_d, y, blade_z + tg["rise"] + Tn["handle_height_m"] / 2]))
            slots.append(slot)
            if style != "none":
                trays.append(dict(name=trname, center_xyz_m=r([x, y, 0.0]), size_xy_m=[sx, sy], floor_m=floor,
                                  rim_m=r(rim), wall_m=wall, style=style, handle_dir_x=hd,
                                  handle_notch=dict(side=hd, width_m=handle_gap) if handle_gap else None,
                                  notch=None if notch is None else dict(notch, axis="y_walls", x_local_m=r(bc - x)),
                                  support=None if support is None else dict(
                                      support, center_local_xy_m=r([front + hd * support["from_front_m"] - x, 0.0]))))
            turners.append(dict(name=tname, center_xyz_m=r([bc, y, blade_z + 0.0002]), yaw_deg=0.0 if hd < 0 else 180.0,
                                tray=trname, slot=slot["name"], handle_side=side))
        out["plating"] = dict(kind="trays", trays=trays, top_m=floor, rows=len(rows), columns=len(cols))
        out["turners"] = turners
        out["turner"] = dict(params=Tn, mass_kg=r(tg["mass_kg"], 4), com_from_front_m=r(tg["com_from_front"]),
                             total_length_m=r(tg["total_length"]),
                             stations_local_x_m={kk: r(tg[kk]) for kk in ("front", "rear", "shoulder_end", "neck_flat_end", "rise_end", "handle_end")},
                             grip_local_x_m=r(tg["handle_end"] + 0.02),
                             frame="body origin = blade centre at the blade underside, +x = blade front, z up")
        out["tray"] = {kk: (r(v) if isinstance(v, float) else v) for kk, v in tray_g.items() if kk != "turner"}
        hold = V["hold"]
        hx, hy = hold["blade_centre_xy_m"]
        hz = hold["blade_bottom_z_m"]
        holds = {}
        for side, hd in (("human_side", -1), ("robot_side", 1)):
            grip_x = hx + hd * -(tg["handle_end"] + 0.02)
            holds[side] = dict(
                handle_dir_x=hd, yaw_deg=0.0 if hd < 0 else 180.0, slot_x_m=lay["rack_centre_free_x_m"],
                body_origin_xyz_m=r([hx, hy, hz]), blade_center_xyz_m=r([hx, hy, hz + Tn["blade_thickness_m"]]),
                blade_bottom_z_m=hz, grip_xyz_m=r([grip_x, hy, hz + tg["rise"] + Tn["handle_height_m"] / 2]),
                handle_x_m=r(sorted([hx + hd * -tg["handle_end"], hx + hd * -tg["rise_end"]])),
                handle_top_z_m=r(hz + tg["rise"] + Tn["handle_height_m"]),
                chocolate_top_z_m=r(hz + Tn["blade_thickness_m"] + cr[2] + ch[2]),
                gap_blade_to_racked_marsh_top_m=r(hz - (rod_z + mz / 2)),
                gap_food_top_to_lamp_rim_m=r(Z["head_rim_z_m"] - (hz + Tn["blade_thickness_m"] + cr[2] + ch[2])),
                grip_outside_head_radius_m=r(abs(grip_x - cx) - g["head_radius"]))
        out["turner_holds"] = holds
        check("hold_blade_above_racked_marsh", hz - (rod_z + mz / 2) > 0.01, "")
        check("hold_inside_heat_zone", hz + Tn["blade_thickness_m"] + cr[2] + ch[2] < Z["head_rim_z_m"], "")
    out["plating_slots"] = slots
    skewers, marsh, welds = [], [], []
    for side in ("human", "robot"):
        for s in sides[side]["holder"]["slots"]:
            kk = s["index"]
            skewers.append(dict(name=f"{side}_skewer_{kk:02d}", side=side, slot=s["name"],
                                center_xyz_m=s["skewer_center_xyz_m"], yaw_deg=YAW_Y, spare=kk > supply - spares))
            marsh.append(dict(name=f"{side}_marshmallow_{kk:02d}", side=side, source=s["name"],
                              center_xyz_m=s["mount_xyz_m"], yaw_deg=YAW_Y))
            welds.append(dict(name=f"{side}_mount_weld_{kk:02d}", body1=f"{side}_skewer_{kk:02d}",
                              body2=f"{side}_marshmallow_{kk:02d}", active=True, relpose_x_m=k["sites"]["mount"]))
    out.update(skewers=skewers, marshmallows=marsh, welds=welds)
    out["sources"] = _sources(lay, sides, F, n)
    out["checks"], out["provenance"] = checks, prov
    out["counts"] = dict(target=n, spares_per_side=spares, supply_per_side=supply, rack_slots=k_rack,
                         plating_slots=len(slots), loaded_total=len(skewers))
    measured_layout = lay.get("real_layout", {})
    if measured_layout.get("enabled") and (variant or "base") in measured_layout.get("enabled_variants", []):
        real.apply_layout(cfg, out, sk, _slot)
    if flat:
        fl.apply(cfg, out, sk, _slot)
    return out


def turner_name(kk):
    return f"turner_{kk + 1:02d}"


def _slot(kk, i, j, x, y, bottom_z, choc_z, food_z, top_z, sk, L, axis_xy=(0.0, 1.0), axis_xyz=None):
    """Assembly targets in an explicit rod direction; default keeps the historical +Y contract.

    This describes geometry only. Skills must separately consume the authored yaw;
    publishing a rotated target does not establish a feasible rotation/carry path.
    """
    ax, ay = axis_xy
    if abs(ax * ax + ay * ay - 1.0) > 1e-8:
        raise ValueError("slot rod axis must be a unit XY vector")
    direction = [ax,ay,0] if axis_xyz is None else list(axis_xyz)
    if abs(sum(v*v for v in direction)-1) > 1e-8:
        raise ValueError("slot rod axis must be a unit XYZ vector")
    mount = sk["sites"]["mount"]
    centre = [v-d*mount for v,d in zip([x,y,food_z],direction)]
    point = lambda offset: r([v+d*offset for v,d in zip(centre,direction)],8 if axis_xyz is not None else 5)
    return dict(name=f"plating_slot_{kk + 1:02d}", index=kk + 1, row=i + 1, column=j + 1,
                skewer_axis_xy=list(axis_xy), skewer_yaw_deg=math.degrees(math.atan2(ay, ax)),
                skewer_axis_xyz=direction,
                mount_xyz_m=point(mount), skewer_center_xyz_m=point(0),
                grasp_xyz_m=point(sk["sites"]["grasp"]), handle_end_xyz_m=point(-L / 2),
                tip_xyz_m=point(L / 2),
                bottom_cracker_xyz_m=r([x, y, bottom_z]), chocolate_xyz_m=r([x, y, choc_z]),
                top_cracker_xyz_m=r([x, y, top_z]))


def _sources(lay, sides, F, n):
    grid, st = lay["source_grid"], lay["ingredient_stacks"]
    layers = int(st["layers"])
    cr, ch = F["cracker_size_xyz_m"], F["chocolate_size_xyz_m"]
    cn = [f"{role}_{k:02d}" for k in range(1, n + 1) for role in ("cracker_bottom", "cracker_top")]
    cn += [f"cracker_spare_{k:02d}" for k in range(1, st["cracker_stacks"] * layers - len(cn) + 1)]
    chn = [f"chocolate_{k:02d}" for k in range(1, n + 1)]
    chn += [f"chocolate_spare_{k:02d}" for k in range(1, st["chocolate_stacks"] * layers - len(chn) + 1)]
    out = []
    for side in ("human", "robot"):
        tray = sides[side]["tray"]
        cells = [[tray["center_xy_m"][0] + grid["origin_offset_xy_m"][0] + i * grid["pitch_xy_m"][0],
                  tray["center_xy_m"][1] + grid["origin_offset_xy_m"][1] + j * grid["pitch_xy_m"][1]]
                 for i in range(grid["rows"]) for j in range(grid["columns"])]
        for kind, names, count, off, size in (("cracker", cn, st["cracker_stacks"], 0, cr),
                                               ("chocolate", chn, st["chocolate_stacks"], st["cracker_stacks"], ch)):
            for stack in range(count):
                block = names[stack * layers:(stack + 1) * layers]
                xy = cells[off + stack]
                for order, name in enumerate(block):
                    layer = layers - 1 - order
                    full = name if side == "human" else "robot_" + name
                    out.append(dict(name=full, kind=kind, role=name.rsplit("_", 1)[0], index=int(name.rsplit("_", 1)[1]),
                                    size_xyz_m=size, mass_kg=F[kind + "_mass_kg"], source_side=side,
                                    center_xyz_m=r([*xy, tray["floor_m"] + size[2] / 2 + layer * (size[2] + st["layer_gap_m"])]),
                                    source_cell=off + stack + 1, stack_layer=layer,
                                    source_stack_id=f"{side}_{kind}_stack_{stack + 1:02d}",
                                    blocked_by_initial=[(b_ if side == "human" else "robot_" + b_) for b_ in block[:order]],
                                    role_hint_only=True))
    return out


def load_scene_config(path=DEFAULT_SCENARIO, variant: str | None = None, overrides: dict | None = None) -> dict:
    path = scene_path(path, DEFAULT_SCENARIO)
    text = path.read_text()
    cfg = yaml.safe_load(text)
    if overrides:
        _merge(cfg, overrides)
    if cfg.get("schema") != "smores_scene/1":
        raise ValueError("expected schema smores_scene/1")
    mat_layout = cfg.get("mat_layout")
    if mat_layout:
        from .mat_layout import scene_patch as mat_patch
        _merge(cfg, mat_patch(cfg, mat_layout))
    cracker_variant = cfg.get("cracker_variant")
    if cracker_variant:
        from .round_cracker import scene_patch
        _merge(cfg, scene_patch(cfg, cracker_variant))
    resolved = resolve(cfg, variant)
    if cracker_variant:
        resolved["cracker_variant"] = cracker_variant
    resolved["source"] = dict(path=str(path.resolve()), sha256=hashlib.sha256(text.encode()).hexdigest(),
                              variant=variant or "base", overrides=overrides)
    cfg["resolved"] = resolved
    return cfg


def reach_targets(resolved):
    """Every manipulation point (z relative to the worktop) for the reach probes; role-neutral."""
    out = []
    for side in ("human", "robot"):
        for s in resolved["sides"][side]["holder"]["slots"]:
            out.append(dict(id=s["name"] + "_grasp", group=f"holder_{side}", xyz_m=s["grasp_xyz_m"], rod=True,
                            axis=s.get("axis_xyz", [0,1,0])))
    for s in resolved["rack"]["slots"]:
        out.append(dict(id=s["name"] + "_grasp", group="rack", xyz_m=s["grasp_xyz_m"], rod=True,axis=[0,1,0]))
    for s in resolved["plating_slots"]:
        out.append(dict(id=s["name"] + "_grasp", group="assembly_rod", xyz_m=s["grasp_xyz_m"], rod=True,
                        axis=s.get("skewer_axis_xyz", [*s.get("skewer_axis_xy", [0,1]),0])))
        for key in ("bottom_cracker", "chocolate", "top_cracker"):
            out.append(dict(id=f"{s['name']}_{key}", group="assembly_food", xyz_m=s[key + "_xyz_m"], rod=False))
        if "turner_grip_xyz_m" in s:
            out.append(dict(id=f"{s['name']}_turner_grip", group="turner_grip_in_tray", xyz_m=s["turner_grip_xyz_m"], axis=s.get("turner_axis_xyz", [1,0,0]),
                            rod=True))
            out.append(dict(id=f"{s['name']}_tray_blade", group="tray_inside", xyz_m=s["turner_blade_center_xyz_m"],
                            rod=False))
    for side, hold in (resolved.get("turner_holds") or {}).items():
        out.append(dict(id=f"turner_hold_{side}_grip", group="turner_hold", xyz_m=hold["grip_xyz_m"], rod=True, axis=[1, 0, 0]))
    stack_tops = {}
    for src in resolved["sources"]:
        key = src["source_stack_id"]
        stack_tops[key] = max(stack_tops.get(key,-1),src["stack_layer"])
    for src in resolved["sources"]:
        if src["stack_layer"] == stack_tops[src["source_stack_id"]]:
            out.append(dict(id=src["name"], group=f"ingredient_{src['source_side']}", xyz_m=src["center_xyz_m"], rod=False))
    return out


def add_props(root, resolved, cfg, surface):
    world = root.find("worldbody")
    b = base._Mjcf(resolved["prefix"])
    vals = lambda sec: {k: v["v"] for k, v in cfg[sec].items()}  # noqa: E731
    Z, P, R, S, M = (vals(s) for s in ("grill", "plate", "rack", "skewer", "marshmallow"))
    cx, cy = Z["centre_xy_m"]
    zbody, _ = grill_device.add_grill(root, b, world, Z, P, R, [cx, cy, surface])
    kd = Z["knob_dial_collision"]
    b.geom(zbody, "grill_knob_dial_collision", "cylinder", [kd["radius_m"], (kd["y_m"][1] - kd["y_m"][0]) / 2],
           [0, sum(kd["y_m"]) / 2, kd["z_m"]], (0, 0, 0, 0), quat=base._numbers(za._rx(math.pi / 2)), group="3")
    _turn_head(zbody, b.prefix, Z.get("head_yaw_deg", 0.0))
    flat = resolved.get("flat")
    if flat:
        fl.turn_plate(zbody, b.prefix, float(flat["plate_yaw_deg"]))
        fl.add_lamp_light(zbody, b.prefix, Z, flat.get("lamp_light"))
    for s in resolved["rack"]["slots"]:
        for key in ("axis", "grasp", "mount", "tip"):
            xyz = s[key + "_xyz_m"]
            b.site(world, f"{s['name']}_{key}", [xyz[0], xyz[1], surface + xyz[2]])
    lay = cfg["layout"]["holder"]
    sep_t, sep_h = lay["separator_m"]
    for side in ("human", "robot"):
        Hd = resolved["sides"][side]["holder"]
        xs = [s["skewer_center_xyz_m"][0] for s in Hd["slots"]]
        cuts = [xs[0] - Hd["pitch_m"] / 2] + [x + Hd["pitch_m"] / 2 for x in xs]
        for rail in Hd["rails"]:
            body = b.body(world, rail["name"], [*rail["center_xy_m"], surface])
            size = rail["size_xyz_m"]
            b.box(body, rail["name"] + "_geom", [0, 0, size[2] / 2], size, (.35, .25, .16, 1))
            for gidx, x in enumerate(cuts):
                b.box(body, f"{rail['name']}_sep_{gidx:02d}", [x - rail["center_xy_m"][0], 0, size[2] + sep_h / 2],
                      [sep_t, size[1], sep_h], (.35, .25, .16, 1))
        for s in Hd["slots"]:
            xyz = s["grasp_xyz_m"]
            b.site(world, s["name"] + "_grasp", [xyz[0], xyz[1], surface + xyz[2]])
        Bd = resolved["sides"][side]["board"]
        if not Bd.get("removed"):
            board = b.body(world, f"{side}_board", [*Bd["center_xy_m"], surface])
            b.box(board, f"{side}_board_geom", [0, 0, Bd["size_xyz_m"][2] / 2], Bd["size_xyz_m"], base.BOARD)
            b.site(world, f"{side}_board_top", [*Bd["center_xy_m"], surface + Bd["size_xyz_m"][2]])
        if not resolved.get("ingredient_dishes") and not resolved.get("ingredient_mats"):
            T = resolved["sides"][side]["tray"]
            base._open_box(b, world, f"{side}_ingredient_tray", T["center_xy_m"], T["size_xyz_m"], T["floor_m"],
                           T["wall_m"], surface, base.TRAY)
    for dish in resolved.get("ingredient_dishes", []):
        params = real.values(cfg["real_objects"]["ingredient_dish"])
        c = dish["center_xyz_m"]
        real.add_shell(root, b, world, dish["name"], [c[0], c[1], surface + c[2]], params)
    if resolved.get("ingredient_mats"):
        from .mat_layout import add_mats
        add_mats(root, b, world, resolved, surface)
    for board in resolved.get("skewer_boards", []):
        params = real.values(cfg["real_objects"]["skewer_board"])
        c = board["center_xyz_m"]
        real.add_board(root, b, world, board["name"], [c[0], c[1], surface + c[2]], params,
                       quat=base._yaw_quat(board.get("yaw_deg", 0.0)))
    D = resolved["discard"]
    if flat:
        fl.add_putdown_zones(b, world, resolved, surface)
    else:
        base._open_box(b, world, "discard_tray", D["center_xy_m"], D["size_xyz_m"], D["wall_m"], D["wall_m"], surface,
                       (.30, .32, .33, 1))
        b.site(world, "discard_drop", [D["drop_xyz_m"][0], D["drop_xyz_m"][1], surface + D["drop_xyz_m"][2]])
    Pl = resolved["plating"]
    if Pl["kind"] == "plate":
        fp = Pl["footprint"]
        if Pl.get("profile") == "flat_board":
            fl.add_flat_board(root, b, world, resolved, cfg, surface)
        elif Pl.get("profile") == "plating_tray":
            real.add_shell(root, b, world, "plating_tray", [*fp["center_xy_m"], surface],
                           real.values(cfg["real_objects"]["plating_tray"]),
                           quat=base._yaw_quat(Pl.get("yaw_deg", 0.0)))
        else:
            base._open_box(b, world, "plating_tray", fp["center_xy_m"], fp["size_xyz_m"], Pl["top_m"], 0.004, surface,
                           base.TRAY)
    else:
        Tn = {k: v["v"] for k, v in cfg["turner"].items()}
        for t in Pl["trays"]:
            c = t["center_xyz_m"]
            if t.get("profile") == "plating_tray":
                real.add_shell(root, b, world, t["name"], [c[0], c[1], surface + c[2]],
                               real.values(cfg["real_objects"]["plating_tray"]),
                               quat=base._yaw_quat(t.get("yaw_deg", 0.0)))
            else:
                za.add_tray(b, world, t["name"], [c[0], c[1], surface], t["size_xy_m"], t["floor_m"], t["rim_m"], t["wall_m"],
                            notch=t.get("notch"), support=t.get("support"), handle_notch=t.get("handle_notch"))
        for t in resolved["turners"]:
            c = t["center_xyz_m"]
            za.add_turner(root, b, world, t["name"], [c[0], c[1], surface + c[2]],
                          t.get("quat_wxyz", base._yaw_quat(t["yaw_deg"])), Tn)
        for side, hold in resolved["turner_holds"].items():
            for key in ("blade_center", "grip"):
                xyz = hold[key + "_xyz_m"]
                b.site(world, f"turner_hold_{side}_{key}", [xyz[0], xyz[1], surface + xyz[2]])
    for s in resolved["plating_slots"]:
        for key, site in (("mount", s["name"]), ("grasp", s["name"] + "_grasp"), ("bottom_cracker", s["name"] + "_bottom"),
                          ("top_cracker", s["name"] + "_top")):
            xyz = s[key + "_xyz_m"]
            b.site(world, site, [xyz[0], xyz[1], surface + xyz[2]])
        if flat:
            continue
        x, y = s["mount_xyz_m"][:2]
        z = surface + resolved["plating"]["top_m"] + (0.0003 if Pl["kind"] == "plate" else 0.0)
        if Pl["kind"] == "plate":
            hx_, hy_ = 0.0275, 0.0325
            for sx in (-1, 1):
                b.geom(world, f"{s['name']}_guide_x_{sx}", "capsule", [0.0005], color=(0.20, 0.32, 0.45, 0.65),
                       fromto=base._numbers([x + sx * hx_, y - hy_, z, x + sx * hx_, y + hy_, z]),
                       contype=0, conaffinity=0, mass=0)
                b.geom(world, f"{s['name']}_guide_y_{sx}", "capsule", [0.0005], color=(0.20, 0.32, 0.45, 0.65),
                       fromto=base._numbers([x - hx_, y + sx * hy_, z, x + hx_, y + sx * hy_, z]),
                       contype=0, conaffinity=0, mass=0)
    q = base._yaw_quat(YAW_Y)
    for it in resolved["skewers"]:
        c = it["center_xyz_m"]
        za.add_skewer(b, world, it["name"], [c[0], c[1], surface + c[2] + 0.0005], it.get("quat_wxyz", q), S, M)
    for it in resolved["marshmallows"]:
        c = it["center_xyz_m"]
        za.add_marshmallow(b, world, it["name"], [c[0], c[1], surface + c[2] + 0.0005], it.get("quat_wxyz", q), M)
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    weld_solimp = (cfg["skewer"].get("mount_weld_solimp") or {}).get("v")
    weld_extra = {} if weld_solimp is None else dict(solimp=base._numbers(weld_solimp))
    for idx, w in enumerate(resolved["welds"]):
        ET.SubElement(equality, "weld", name=b.prefix + w["name"], body1=b.prefix + w["body1"], body2=b.prefix + w["body2"],
                      active="true", solref=".004 1", relpose=base._numbers([w["relpose_x_m"], 0, 0, 1, 0, 0, 0]),
                      **weld_extra)
        ET.SubElement(contact, "exclude", name=b.prefix + f"preloaded_pair_{idx + 1:02d}", body1=b.prefix + w["body1"],
                      body2=b.prefix + w["body2"])
    for src in resolved["sources"]:
        c = src["center_xyz_m"]
        pos = [c[0], c[1], surface + c[2]]
        if src["kind"] == "cracker" and cfg.get("cracker_variant"):
            from .round_cracker import add_round_cracker
            body = add_round_cracker(b, root, world, src["name"], pos, src["size_xyz_m"], src["mass_kg"],
                                     cfg["cracker_variant"])
        elif src["kind"] == "cracker":
            body = za.add_cracker(b, world, src["name"], pos, src["size_xyz_m"], src["mass_kg"],
                           rgba=cfg["food"].get("cracker_rgba", {}).get("v"),
                           dot_rgba=cfg["food"].get("cracker_dot_rgba", {}).get("v"))
        else:
            body = za.add_chocolate(b, world, src["name"], pos, src["size_xyz_m"], src["mass_kg"],
                             rgba=cfg["food"].get("chocolate_rgba", {}).get("v"))
        fl.place_source_body(body, src)
    _rolling_contacts(root, resolved["prefix"], cfg["skewer"]["rolling_friction_m"]["v"])


def build_scene(scenario=DEFAULT_SCENARIO, out=None, *, variant=None, robocasa_root=None, kitchen_python=None,
                panda_model=None, heat_visuals=True, overrides=None):
    """Write scene.xml + scene.resolved.yaml + scene.manifest.json; return the XML path."""
    import mujoco

    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.tasks.smores.doneness import custom_text_to_data
    from cooke.tasks.smores.fixture import _empty_base_scenario

    from . import preloaded_scene as v3

    cfg = load_scene_config(scenario, variant, overrides)
    resolved = cfg["resolved"]
    output = Path(out).resolve()
    if output.suffix != ".xml":
        output = output / "scene.xml"
    output.parent.mkdir(parents=True, exist_ok=True)
    kitchen = cfg["layout"]["shared_kitchen_assets"]
    resolved["smores"] = dict(shared_kitchen_assets=deepcopy(kitchen))
    v3._resolve_shared_boards(resolved, kitchen["board"])
    base_ctx = _empty_base_scenario() if kitchen_file(cfg["kitchen_layout"]) == kitchen_file("table.yaml") else \
        _empty_grill_base(cfg["kitchen_layout"], cfg["kitchen"]["arm"])
    with base_ctx, gr1_scene_with_tools(
        str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"), "dex", scenario="scene",
        kitchen_layout=kitchen_file(cfg["kitchen_layout"]), kitchen_robot=cfg["kitchen"]["arm"],
        gr1_base="mobile", robocasa_root=robocasa_root, kitchen_python=kitchen_python, panda_model=panda_model,
    ) as (path, _):
        basemodel = mujoco.MjModel.from_xml_path(str(path))
        root = ET.parse(path).getroot()
        custom_text_to_data(root)
        for name in ("geom_left_A1_col", "geom_right_A1_col"):
            geom = root.find(f".//geom[@name='{name}']")
            if geom is not None:
                geom.set("rgba", " ".join(geom.get("rgba", "1 1 1 1").split()[:3] + ["0"]))
        if resolved.get("flat"):
            for body in root.iter("body"):
                if (body.get("name") or "").endswith(("left_target", "right_target")) and body.get("mocap") == "true":
                    for geom in body.findall("geom"):
                        geom.set("rgba", " ".join(geom.get("rgba", "1 1 1 1").split()[:3] + ["0"]))
        surface = float(basemodel.site(base.BASE_WORKTOP_SITE).pos[2])
        for keys in list(root.findall("keyframe")):
            root.remove(keys)
        resolved["worktop_world_z_m"] = surface
        add_props(root, resolved, cfg, surface)
        overlay = cfg.get("heater_overlay")
        if overlay:
            if overlay != "grill_rim" or not resolved.get("flat"):
                raise ValueError(f"unsupported heater_overlay {overlay!r} (flat variant only)")
            from .heater_rim import apply_overlay
            apply_overlay(root, resolved, resolved["prefix"], (resolved["flat"] or {}).get("lamp_light"))
        if any(s["board"].get("removed") for s in resolved["sides"].values()):
            from cooke.kitchen.hri_kitchen import apply_counter_colors
            apply_counter_colors(root, kitchen["counter_tops"])
        else:
            v3._apply_shared_kitchen_assets(root, resolved)
        if cfg["layout"].get("continuous_worktop"):
            resolved["continuous_worktop"] = _continuous_worktop(root, basemodel, cfg, surface)
        heat_manifest = None
        if heat_visuals:
            from cooke.tasks.smores.heat import add_grill_visual_geoms, load_grill_params
            params = load_grill_params(ROOT / "configs/tasks/smores/engine/thermal.yaml")
            heat_manifest = add_grill_visual_geoms(
                root, [resolved["prefix"] + m["name"] for m in resolved["marshmallows"]], params)
        compiled = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        qpos = compiled.qpos0.copy()
        home = basemodel.key("home")
        for index in range(basemodel.njnt):
            old = basemodel.joint(index)
            new = compiled.joint(old.name)
            width = {0: 7, 1: 4}.get(int(old.type[0]), 1)
            qpos[new.qposadr[0]:new.qposadr[0] + width] = home.qpos[old.qposadr[0]:old.qposadr[0] + width]
        keys = ET.SubElement(root, "keyframe")
        ET.SubElement(keys, "key", name="home", qpos=base._numbers(qpos), ctrl=base._numbers(home.ctrl))
        compiled = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        mujoco.mj_saveLastXML(str(output), compiled)
    saved = ET.parse(output)
    if custom_text_to_data(saved.getroot()):
        saved.write(output, encoding="unicode")
    mujoco.MjModel.from_xml_path(str(output))
    resolved["heat_visuals"] = None if heat_manifest is None else dict(
        items=len(heat_manifest.get("items", {})), skipped=heat_manifest.get("skipped"),
        park_welds=len(heat_manifest.get("park_welds", [])))
    resolved["physics_scene_path"] = str(output)
    geometry = {k: resolved[k] for k in ("grill", "rack", "plating", "sides", "skewers", "marshmallows", "plating_slots")}
    if "continuous_worktop" in resolved:
        geometry["continuous_worktop"] = resolved["continuous_worktop"]
    resolved["layout_sha256"] = hashlib.sha256(json.dumps(geometry, sort_keys=True, default=str).encode()).hexdigest()
    output.with_suffix(".resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    manifest = {k: v for k, v in resolved.items() if k not in ("provenance",)}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    return output


def _continuous_worktop(root, basemodel, cfg, surface):
    """Integral coplanar mount wings on the S'mores kitchen's single continuous physical core slab.

    The core fills the entire depth, including the former seam. These two short
    wings preserve the wider original mount footprint; they share the counter's
    fixed body and collision parameters. No mask, task pose or Robot state edits.
    """
    import mujoco
    import numpy as np

    spec = cfg["layout"]["continuous_worktop"]
    if kitchen_file(cfg["kitchen_layout"]) != ROOT / "configs/tasks/smores/kitchen.yaml":
        raise ValueError("continuous worktop is authored for the S'mores kitchen only")
    candidates = [g for g in root.iter("geom") if "preparation_counter_island_top" in g.get("name", "")
                  and g.get("contype", "1") != "0"]
    if len(candidates) != 3:
        raise ValueError(f"expected three physical core-top segments, found {len(candidates)}")
    reference = candidates[0]
    gid = basemodel.geom(reference.get("name")).id
    parents = {child: parent for parent in root.iter() for child in parent}
    parent = parents[reference]
    if any(parents[g] is not parent for g in candidates):
        raise ValueError("continuous core segments must share one counter body")
    for geom in candidates[1:]:
        other = basemodel.geom(geom.get("name")).id
        for values in (basemodel.geom_contype, basemodel.geom_conaffinity, basemodel.geom_condim,
                       basemodel.geom_friction, basemodel.geom_solref, basemodel.geom_solimp):
            if not np.array_equal(values[gid], values[other]):
                raise ValueError("core-top contact parameters differ between segments")
    if parent.tag not in ("body", "worldbody"):
        raise ValueError("continuous top must belong to a fixed body")
    bid = basemodel.body(parent.get("name")).id if parent.tag == "body" else 0
    cursor = bid
    while cursor:
        if int(basemodel.body_jntnum[cursor]):
            raise ValueError("continuous top cannot be on an articulated body")
        cursor = int(basemodel.body_parentid[cursor])
    scratch = mujoco.MjData(basemodel)
    mujoco.mj_forward(basemodel, scratch)
    rotation = scratch.xmat[bid].reshape(3, 3)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, rotation.T.reshape(9))
    thickness = float(spec["top_thickness_m"])
    wings = []
    for wing in spec["integral_mount_wings"]:
        world = np.array([*wing["center_xy_m"], surface - thickness / 2])
        attrs = {k: reference.get(k) for k in ("contype", "conaffinity", "friction", "condim", "solref", "solimp", "margin", "gap")
                 if reference.get(k) is not None}
        attrs.update(contype=str(int(basemodel.geom_contype[gid])), conaffinity=str(int(basemodel.geom_conaffinity[gid])),
                     friction=base._numbers(basemodel.geom_friction[gid]), condim=str(int(basemodel.geom_condim[gid])),
                     solref=base._numbers(basemodel.geom_solref[gid]), solimp=base._numbers(basemodel.geom_solimp[gid]),
                     margin=str(float(basemodel.geom_margin[gid])), gap=str(float(basemodel.geom_gap[gid])))
        attrs.update(name="kitchen_preparation_counter_island_integral_" + wing["name"], type="box",
                     pos=base._numbers(rotation.T @ (world - scratch.xpos[bid])),
                     quat=base._numbers(quaternion), size=base._numbers([v / 2 for v in [*wing["size_xy_m"], thickness]]),
                     rgba="1 1 1 1", group="1")
        ET.SubElement(parent, "geom", **attrs)
        wings.append(dict(wing, center_world_xyz_m=world.tolist(), physical=True))
    return dict(spec, integral_mount_wings=wings, core_body=parent.get("name", "world"),
                top_world_z_m=surface, one_continuous_core=True, separate_robot_frame=False)


@contextmanager
def _empty_grill_base(layout, arm):
    """``smores.fixture._empty_base_scenario`` (an empty 'scene' scenario, no props) on the scenario's own kitchen layout
    (layout070, the real station); that helper is fixed to the table kitchen."""
    from tempfile import TemporaryDirectory

    from cooke.kitchen.scene_layout import active_base, active_layout, use_layout

    previous = active_base("scene") or active_layout("scene")
    with TemporaryDirectory(prefix="smores_base_") as directory:
        path = Path(directory) / "base.yaml"
        path.write_text(yaml.safe_dump(dict(name="scene", layout=layout, kitchen=dict(arm=arm, base="fixed"), objects={})))
        try:
            use_layout("scene", path)
            yield
        finally:
            use_layout("scene", previous)


def _rolling_contacts(root, prefix, rolling):
    """condim 6 with a small rolling friction on rod <-> rack / holder-rail contacts (S.rolling_friction_m)."""
    fr = f".8 .01 {rolling!r}"
    for g in root.iter("geom"):
        n = g.get("name") or ""
        if not n.startswith(prefix) or g.get("contype") == "0":
            continue
        rod = "_skewer_" in n and any(n.endswith(s) for s in ("_shaft", "_grip", "_transition"))
        fixture = n.startswith(prefix + "grill_rack_") or "_holder_rail_" in n
        if rod or fixture:
            g.set("condim", "6")
            g.set("friction", fr)


def _knob_aabb(Z, cx, cy):
    """World AABB (z rel. worktop) of the knob housing box + dial after the head yaw."""
    a = math.radians(Z.get("head_yaw_deg", 0.0))
    xs, ys = Z["knob_box_x_m"], [min(Z["knob_box_y_m"][0], Z["knob_dial_collision"]["y_m"][0]), Z["knob_box_y_m"][1]]
    pts = [(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)) for x in xs for y in ys]
    return dict(x_m=r([cx + min(p[0] for p in pts), cx + max(p[0] for p in pts)]),
                y_m=r([cy + min(p[1] for p in pts), cy + max(p[1] for p in pts)]), z_m=Z["knob_box_z_m"],
                note="housing box + dial, rotated by head_yaw_deg about the head axis")


def _turn_head(zbody, prefix, yaw_deg):
    """Lamp-head swivel (product: upper part turns left/right): rotate every knob/badge geom and the knob site about
    the head's vertical axis (= Grill body origin). Head shell and vents are rotationally symmetric; the neck stays."""
    if not yaw_deg:
        return
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    qz = [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]

    def rot(p):
        return [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]

    def qmul(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]

    for el in list(zbody.findall("geom")) + list(zbody.findall("site")):
        n = (el.get("name") or "").removeprefix(prefix)
        if "knob" not in n and "badge" not in n:
            continue
        if el.get("fromto"):
            v = [float(t) for t in el.get("fromto").split()]
            el.set("fromto", base._numbers(rot(v[:3]) + rot(v[3:])))
            continue
        el.set("pos", base._numbers(rot([float(t) for t in (el.get("pos") or "0 0 0").split()])))
        if el.tag == "geom":
            q = [float(t) for t in (el.get("quat") or "1 0 0 0").split()]
            el.set("quat", base._numbers(qmul(qz, q)))
