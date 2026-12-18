"""Configurable native scene for the marshmallow-roasting task (the S'mores scene's base layer).

Metres, world Z up, quaternions WXYZ. World = GR1 world: +X from the human toward the robot, +Y the human's left. Unlike ``smores.fixture`` (six slots, six rods, world-X rods and the ``prop_`` prefix
hard-coded) every count, the rod axis and the object prefix come from the YAML.

Two layers:

* :func:`load_scene_config` / :func:`resolve` are pure Python (stdlib + PyYAML, no numpy, no MuJoCo). They validate
  the YAML and compute every position the floorplan, the builder and the reach tables use, with z relative to the
  worktop.
* :func:`add_marsh_props` / :func:`build_scene` turn the resolved layout into native MJCF bodies on the table kitchen
  kitchen with the GR1 and the fixed dual YAM (reusing ``smores.fixture``'s empty base scenario).

Physics status: equipment is primitive geometry with honest collision (V-notched rack, holder separators, tray rims,
discard walls). Marshmallows are solid cylinders; the robot insertion/withdrawal model replaces their
collision later. Human-side welds exist (inactive) for the kinematic skewering approximation; the robot has
none. No thermal state is implemented here.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import yaml

from cooke.kitchen.scene_layout import kitchen_file

ROOT = Path(__file__).resolve().parents[3]
PROVENANCE = ("user_provided", "retailer", "estimated", "authored")
SIDES = ("human", "robot")
BASE_WORKTOP_SITE = "prop_worktop"
AXES = {(1, 0): "+X", (-1, 0): "-X", (0, 1): "+Y", (0, -1): "-Y"}
LONG_AXES = {"world_x": (1.0, 0.0), "world_y": (0.0, 1.0)}


def _add(p, q, s=1.0):
    return [p[0] + s * q[0], p[1] + s * q[1]]


def _dot(p, q):
    return p[0] * q[0] + p[1] * q[1]


def _dist(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))


def _r(values, digits=5):
    if isinstance(values, (list, tuple)):
        return [_r(v, digits) for v in values]
    return round(float(values), digits)


def _box_from_axes(center, across, along, a, p, z_low, z_high):
    """World-aligned XY bounds of a box sized ``across`` (along p) x ``along`` (along a)."""
    ex = abs(p[0]) * across / 2 + abs(a[0]) * along / 2
    ey = abs(p[1]) * across / 2 + abs(a[1]) * along / 2
    return dict(center_xy_m=_r(center), size_xyz_m=_r([2 * ex, 2 * ey, z_high - z_low]), z_m=_r([z_low, z_high]))


def _entries(section, label):
    values, provenance = {}, {}
    for key, entry in section.items():
        if not isinstance(entry, dict) or "v" not in entry or entry.get("src") not in PROVENANCE:
            raise ValueError(f"{label}.{key}: needs v and src in {PROVENANCE}")
        values[key] = entry["v"]
        provenance[key] = dict(v=entry["v"], src=entry["src"], ref=entry.get("ref", ""))
    return values, provenance


def resolve(config: dict) -> dict:
    """Validate ``config['marsh']`` and return every derived position (z relative to the worktop)."""
    m = config["marsh"]
    d, provenance = _entries(m["dims"], "dims")
    actors, actor_prov = _entries(m["actors"], "actors")
    provenance.update({"actor." + k: v for k, v in actor_prov.items()})
    layout = m["layout"]
    if layout.get("provenance") not in PROVENANCE:
        raise ValueError("layout.provenance must be a provenance tag")
    prefix = m["object_prefix"]
    if not re.fullmatch(r"[a-z][a-z0-9_]*_", prefix):
        raise ValueError("object_prefix must be lower snake case ending in '_'")
    axis = tuple(int(v) for v in m["skewer_axis_world"])
    if len(axis) != 3 or axis[2] != 0 or axis[:2] not in AXES:
        raise ValueError("skewer_axis_world must be one of +/-X, +/-Y (horizontal)")
    a = [float(axis[0]), float(axis[1])]
    p = [a[1], -a[0]]
    counts = m["counts"]
    n_max, spares = int(counts["n_max"]), int(counts["spares_per_side"])
    if n_max <= 0 or spares < 0:
        raise ValueError("n_max must be positive and spares non-negative")
    supply = n_max + spares
    L, r, handle = d["skewer_length_m"], d["skewer_diameter_m"] / 2, d["skewer_handle_length_m"]
    mr, mh, swell = d["marshmallow_diameter_m"] / 2, d["marshmallow_height_m"], d["marshmallow_roast_swell"]
    warnings, checks = [], {}

    def check(name, ok, detail):
        checks[name] = dict(ok=bool(ok), detail=detail)
        if not ok:
            raise ValueError(f"layout check {name} failed: {detail}")

    heater = layout["heater"]
    u = list(LONG_AXES[heater["long_axis"]])
    check("heater_long_axis_perpendicular_to_rods", abs(_dot(u, a)) < 1e-9, f"u={u} a={a}")
    hc = [float(v) for v in heater["center_xy_m"]]
    body, pan, grate = d["heater_body_lwh_m"], d["grill_pan_lwh_m"], d["grate_lwh_m"]
    z_body, z_pan = body[2], body[2] + pan[2]
    z_grate = z_pan + grate[2]
    n_notch, pitch = int(d["rack_notches_per_rail"]), d["rack_notch_pitch_m"]
    rack_len, opening, depth = d["rack_length_m"], d["rack_notch_opening_m"], d["rack_notch_depth_m"]
    rack_h, sheet, sep = d["rack_height_m"], d["rack_sheet_m"], d["rack_rail_separation_m"]
    check("notches_fit_rail", (n_notch - 1) * pitch + opening < rack_len, f"{n_notch}x{pitch}+{opening}<{rack_len}")
    check("notches_do_not_overlap", opening < pitch, f"{opening}<{pitch}")
    check("rails_inside_grate", sep + sheet < grate[1] and rack_len <= grate[0], f"sep {sep} grate {grate}")
    half_angle = math.atan((opening / 2) / depth)
    axis_z = z_grate + rack_h - depth + r / math.sin(half_angle)
    tip_off = sep / 2 + d["skewer_tip_overhang_m"]
    tip_to_mount = d["skewer_tip_overhang_m"] + sheet / 2 + d["mount_gap_to_rail_m"] + mr
    check("tip_over_heater", tip_off <= body[1] / 2, f"tip {tip_off:.4f} <= half width {body[1] / 2}")
    roasted_inner = tip_off - tip_to_mount - mr * swell
    check("roasted_food_between_rails", roasted_inner > -sep / 2 + sheet / 2,
          f"food inner edge {roasted_inner:.4f} > inner rail {-sep / 2:.4f}")
    check("roasted_food_clears_outer_rail", tip_off - tip_to_mount + mr * swell < sep / 2 - sheet / 2,
          f"food outer edge {tip_off - tip_to_mount + mr * swell:.4f} < outer rail {sep / 2:.4f}")
    handle_top = tip_off - L + handle
    check("grip_outside_heater", handle_top < -body[1] / 2, f"grip ends {handle_top:.4f} < edge {-body[1] / 2}")
    rack_slots = []
    for i in range(n_notch):
        base = _add(hc, u, (i - (n_notch - 1) / 2) * pitch)
        rack_slots.append(dict(
            name=f"rack_slot_{i + 1:02d}", index=i + 1,
            axis_xyz_m=_r([*base, axis_z]),
            skewer_center_xyz_m=_r([*_add(base, a, tip_off - L / 2), axis_z]),
            tip_xyz_m=_r([*_add(base, a, tip_off), axis_z]),
            mount_xyz_m=_r([*_add(base, a, tip_off - tip_to_mount), axis_z]),
            grasp_xyz_m=_r([*_add(base, a, tip_off - L + handle / 2), axis_z]),
            handle_end_xyz_m=_r([*_add(base, a, tip_off - L), axis_z])))
    heater_out = dict(center_xy_m=_r(hc), long_axis_xy=u, yaw_deg=_r(math.degrees(math.atan2(u[1], u[0]))),
                      body_top_m=z_body, pan_top_m=z_pan, grate_top_m=z_grate, rack_axis_z_m=_r(axis_z),
                      footprint=_box_from_axes(hc, body[1], body[0], u, a, 0.0, z_body),
                      heat_center_xyz_m=_r([*hc, z_pan]))

    plating = layout["plating"]
    pc = [float(v) for v in plating["center_xy_m"]]
    p_across, p_along, p_floor = d["plating_size_m"]
    cols = int(counts["plating_columns"])
    rows = math.ceil(n_max / cols)
    row_pitch = d["plating_row_pitch_m"]
    check("plating_rows_fit", (rows - 1) * row_pitch + 2 * mr * swell < p_across,
          f"{rows} rows x {row_pitch} in {p_across}")
    tip0 = p_along / 2 - d["plating_tip_margin_m"]
    col_tips = [tip0 - j * (L + d["plating_column_gap_m"]) for j in range(cols)]
    check("plating_columns_fit", col_tips[-1] - L >= -p_along / 2 + 0.005,
          f"last handle end {col_tips[-1] - L:.4f} >= {-p_along / 2 + 0.005:.4f}")
    plate_top = p_floor
    plate_axis_z = plate_top + mh / 2
    plating_slots = []
    for k in range(n_max):
        j, i = divmod(k, rows)
        base = _add(pc, p, (i - (rows - 1) / 2) * row_pitch)
        tip = col_tips[j]
        plating_slots.append(dict(
            name=f"plating_slot_{k + 1:02d}", index=k + 1, row=i + 1, column=j + 1,
            mount_xyz_m=_r([*_add(base, a, tip - tip_to_mount), plate_axis_z]),
            skewer_center_xyz_m=_r([*_add(base, a, tip - L / 2), plate_axis_z]),
            grasp_xyz_m=_r([*_add(base, a, tip - L + handle / 2), plate_axis_z]),
            handle_end_xyz_m=_r([*_add(base, a, tip - L), plate_axis_z])))
    notch_across = [_dot(s["axis_xyz_m"][:2], p) for s in rack_slots]
    row_across = {round(_dot(slot["mount_xyz_m"][:2], p), 6) for slot in plating_slots}
    rows_aligned = all(min(abs(x - n) for n in notch_across) < 1e-4 for x in row_across)
    plating_out = dict(center_xy_m=_r(pc), rows=rows, columns=cols, row_pitch_m=row_pitch, top_m=plate_top,
                       rim_m=d["plating_rim_m"], rows_aligned_with_rack=rows_aligned,
                       footprint=_box_from_axes(pc, p_across, p_along, a, p, 0.0, plate_top + d["plating_rim_m"]))
    if not rows_aligned:
        warnings.append("plating rows are not aligned with the rack notches across the rods")

    disc = layout["discard"]
    discard_out = None
    if disc is not None:
        dc = [float(v) for v in disc["center_xy_m"]]
        dsize = d["discard_size_xyz_m"]
        discard_out = dict(center_xy_m=_r(dc), size_xyz_m=dsize, wall_m=d["discard_wall_m"],
                           drop_xyz_m=_r([*dc, dsize[2] + 0.05]),
                           footprint=dict(center_xy_m=_r(dc), size_xyz_m=dsize, z_m=[0.0, dsize[2]]))

    hp, stagger = d["holder_pitch_m"], d["holder_stagger_m"]
    rail_h, rail_w = d["holder_rail_height_m"], d["holder_rail_width_m"]
    offsets = d["holder_rail_offsets_m"]

    def holder_spec(side):
        """Per-side holder (v4): pitch_m / stagger_m / axis_world (grip -> tip) override the shared dims."""
        hs = layout["sides"][side]["holder"]
        hp_s, st_s = float(hs.get("pitch_m", hp)), float(hs.get("stagger_m", stagger))
        ax = hs.get("axis_world")
        if ax is None:
            ah = list(a)
        else:
            ax = tuple(int(v) for v in ax)
            if len(ax) != 3 or ax[2] != 0 or ax[:2] not in AXES:
                raise ValueError(f"sides.{side}.holder.axis_world must be one of +/-X, +/-Y")
            ah = [float(ax[0]), float(ax[1])]
        ph = [ah[1], -ah[0]]
        offs = [float(o) for o in hs.get("rail_offsets_m", offsets)]
        check(f"{side}_holder_com_between_rails", min(offs) < -st_s < max(offs) and min(offs) < 0 < max(offs),
              f"rails {offs} vs rod COM at 0 and {-st_s}")
        check(f"{side}_holder_rails_under_both_rod_sets",
              all(-L / 2 - st_s < o < L / 2 - st_s and -L / 2 < o < L / 2 for o in offs), f"rails {offs}")
        check(f"{side}_holder_stagger_within_grip", st_s <= handle, f"stagger {st_s} <= grip {handle}")
        return hp_s, st_s, ah, ph, offs

    tray_pitch = d["tray_pitch_m"]
    t_rows, t_cols = (int(v) for v in d["tray_rows_cols"])
    t_margin, t_rim, t_floor = d["tray_margin_rim_floor_m"]
    check("tray_holds_supply", t_rows * t_cols >= supply, f"{t_rows}x{t_cols} >= {supply}")
    check("tray_cells_fit_food", tray_pitch > 2 * mr, f"pitch {tray_pitch} > {2 * mr}")
    sides = {}
    for side in SIDES:
        s = layout["sides"][side]
        hcen = [float(v) for v in s["holder"]["center_xy_m"]]
        hp_s, st_s, ah, ph, offs = holder_spec(side)
        rail_len = (supply - 1) * hp_s + 2 * 0.01
        holder_slots = []
        for k in range(supply):
            protrude = st_s > 0 and k % 2 == 1
            centre = _add(_add(hcen, ph, (k - (supply - 1) / 2) * hp_s), ah, -st_s if protrude else 0.0)
            grasp_off = -L / 2 + (st_s / 2 if protrude else handle / 2)
            holder_slots.append(dict(
                name=f"{side}_skewer_slot_{k + 1:02d}", index=k + 1, protruding=protrude,
                skewer_center_xyz_m=_r([*centre, rail_h + r]),
                grasp_xyz_m=_r([*_add(centre, ah, grasp_off), rail_h + r]),
                tip_xyz_m=_r([*_add(centre, ah, L / 2), rail_h + r])))
        rails = [dict(name=f"{side}_holder_rail_{n + 1}",
                      **_box_from_axes(_add(hcen, ah, o), rail_len, rail_w, ah, ph, 0.0, rail_h))
                 for n, o in enumerate(offs)]
        env_lo = min(-L / 2 - (st_s if supply > 1 and st_s > 0 else 0.0), -L / 2)
        rods_env = _box_from_axes(_add(hcen, ah, (env_lo + L / 2) / 2), (supply - 1) * hp_s + 2 * r,
                                  L / 2 - env_lo, ah, ph, 0.0, rail_h + 2 * r)
        bcen = [float(v) for v in s["board"]["center_xy_m"]]
        bsize = d["board_size_xyz_m"]
        tcen = [float(v) for v in s["tray"]["center_xy_m"]]
        tsize = [t_rows * tray_pitch + 2 * t_margin, t_cols * tray_pitch + 2 * t_margin, t_floor + t_rim]
        cells = []
        for k in range(supply):
            row, col = divmod(k, t_cols)
            xy = [tcen[0] + (row - (t_rows - 1) / 2) * tray_pitch, tcen[1] + (col - (t_cols - 1) / 2) * tray_pitch]
            cells.append(dict(name=f"{side}_marshmallow_source_{k + 1:02d}", index=k + 1,
                              xyz_m=_r([*xy, t_floor + mh / 2])))
        sides[side] = dict(
            holder=dict(center_xy_m=_r(hcen), pitch_m=hp_s, stagger_m=st_s, rail_height_m=rail_h, rails=rails,
                        slots=holder_slots, axis_xy=ah, across_xy=ph, rods_envelope=rods_env),
            board=dict(center_xy_m=_r(bcen), size_xyz_m=bsize, top_xyz_m=_r([*bcen, bsize[2]]),
                       footprint=dict(center_xy_m=_r(bcen), size_xyz_m=bsize, z_m=[0.0, bsize[2]])),
            tray=dict(center_xy_m=_r(tcen), size_xyz_m=_r(tsize), floor_m=t_floor, rim_m=t_rim, cells=cells,
                      footprint=dict(center_xy_m=_r(tcen), size_xyz_m=_r(tsize), z_m=[0.0, t_floor + t_rim])))

    robot_holder = layout["sides"]["robot"]["holder"]
    if robot_holder.get("style", "horizontal") == "upright":
        sides["robot"]["holder"] = upright_holder(robot_holder, supply, L, r, actors["yam_base_xy_m"])
    elif robot_holder.get("style", "horizontal") != "horizontal":
        raise ValueError("layout.sides.robot.holder.style must be horizontal or upright")

    table_c = [float(v) for v in layout["table_center_xy_m"]]
    tdx, tdy = d["table_size_xy_m"]
    table = dict(center_xy_m=table_c, size_xy_m=[tdx, tdy],
                 x_m=_r([table_c[0] - tdx / 2, table_c[0] + tdx / 2]),
                 y_m=_r([table_c[1] - tdy / 2, table_c[1] + tdy / 2]))
    bands = {k: [float(v) for v in layout["bands_x_m"][k]] for k in ("human", "shared", "robot")}
    check("bands_cover_table", abs(bands["human"][0] - table["x_m"][0]) < 1e-6
          and abs(bands["robot"][1] - table["x_m"][1]) < 1e-6
          and bands["human"][1] == bands["shared"][0] and bands["shared"][1] == bands["robot"][0], str(bands))
    footprints = [("heater", "shared", heater_out["footprint"]), ("plating", "shared", plating_out["footprint"])]
    if discard_out is not None:
        footprints.append(("discard", "shared", discard_out["footprint"]))
    for side in SIDES:
        S = sides[side]
        footprints += [(rail["name"], side, rail) for rail in S["holder"]["rails"]]
        footprints += [(f"{side}_holder_rods", side, S["holder"]["rods_envelope"])]
        footprints += [(f"{side}_board", side, S["board"]["footprint"]), (f"{side}_tray", side, S["tray"]["footprint"])]

    def bounds(fp):
        (cx, cy), (sx, sy) = fp["center_xy_m"], fp["size_xyz_m"][:2]
        return cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2

    for name, band, fp in footprints:
        x0, x1, y0, y1 = bounds(fp)
        inside_table = table["x_m"][0] <= x0 and x1 <= table["x_m"][1] and table["y_m"][0] <= y0 and y1 <= table["y_m"][1]
        check(f"{name}_on_table", inside_table, f"x[{x0:.3f},{x1:.3f}] y[{y0:.3f},{y1:.3f}]")
        lo, hi = bands[band]
        if not (lo - 1e-6 <= x0 and x1 <= hi + 1e-6):
            warnings.append(f"{name} x[{x0:.4f},{x1:.4f}] leaves its {band} band [{lo},{hi}]")
    for i, (n1, _, f1) in enumerate(footprints):
        for n2, _, f2 in footprints[i + 1:]:
            if any(n1.startswith(f"{s}_holder") and n2.startswith(f"{s}_holder") for s in SIDES):
                continue
            a0, a1, b0, b1 = bounds(f1)
            c0, c1, e0, e1 = bounds(f2)
            gap = max(c0 - a1, a0 - c1, e0 - b1, b0 - e1)
            check(f"no_overlap_{n1}_{n2}", gap > 0, f"gap {gap:.4f}")

    yam_partial = d["yam_jaw_partial_m"] / 2 + d["yam_finger_thickness_m"]
    yam_open = d["yam_jaw_open_m"] / 2 + d["yam_finger_thickness_m"]
    pinch = d["human_pinch_width_m"] / 2
    rh = sides["robot"]["holder"]
    robot_zone = (2 * rh["pitch_m"]) if rh["stagger_m"] > 0 else rh["pitch_m"]
    rack_handle_end_along = _dot(rack_slots[0]["handle_end_xyz_m"][:2], a)
    plate_tip_along = _dot(pc, a) + tip0
    plate_high_along, plate_low_along = _dot(pc, a) + p_along / 2, _dot(pc, a) - p_along / 2
    heater_low_along = _dot(hc, a) - body[1] / 2
    gap_heater, gap_discard = heater_low_along - plate_high_along, None
    if discard_out is not None:
        disc_edge_along = _dot(dc, a) + (abs(a[0]) * dsize[0] + abs(a[1]) * dsize[1]) / 2
        gap_discard = plate_low_along - disc_edge_along
        p_half_across = p_across / 2
        d_half_across = (abs(p[0]) * dsize[0] + abs(p[1]) * dsize[1]) / 2
        bin_borders = abs(_dot(dc, p) - _dot(pc, p)) < p_half_across + d_half_across
        if not bin_borders:
            gap_discard = None
    check("plating_between_heater_and_bin", gap_heater > 0 and (gap_discard is None or gap_discard > 0),
          f"heater gap {gap_heater:.4f}, bin gap {gap_discard}")
    if plating.get("equal_side_gaps", False):
        if gap_discard is None:
            raise ValueError("layout check plating_equal_side_gaps: the bin does not border the plating")
        check("plating_equal_side_gaps", abs(gap_heater - gap_discard) <= 0.001,
              f"heater->plating {gap_heater:.4f} vs plating->bin {gap_discard:.4f} (footprints, along the rods)")
    rod_bottom = axis_z - r
    clearances = {
        "heater_to_plating_gap_m": gap_heater,
        "plating_to_discard_gap_m": gap_discard,
        "rack_grip_overhang_over_plating_m": plate_high_along - rack_handle_end_along,
        "rack_grip_end_to_plated_tip_m": rack_handle_end_along - plate_tip_along,
        "rack_rod_above_plating_rim_m": rod_bottom - (p_floor + d["plating_rim_m"]),
        "rack_rod_above_plated_food_m": rod_bottom - (p_floor + mh),
        "rack_shaft_gap_m": pitch - 2 * r,
        "rack_food_gap_raw_m": pitch - 2 * mr,
        "rack_food_gap_roasted_m": pitch - 2 * mr * swell,
        "rack_yam_partial_jaw_to_neighbor_rod_m": pitch - r - yam_partial,
        "rack_yam_open_jaw_to_neighbor_rod_m": pitch - r - yam_open,
        "rack_human_pinch_to_neighbor_rod_m": pitch - r - pinch,
        "rack_grasp_to_heater_edge_m": abs(tip_off - L + handle / 2) - body[1] / 2,
        "food_bottom_above_pan_m": axis_z - mh / 2 - z_pan,
        "holder_protruding_yam_partial_jaw_clear_m": 2 * hp - r - yam_partial,
        "holder_normal_yam_partial_jaw_clear_before_protruding_taken_m": hp - r - yam_partial,
        "holder_normal_yam_partial_jaw_clear_after_protruding_taken_m": 2 * hp - r - yam_partial,
        "holder_clean_grasp_zone_m": stagger,
        "robot_holder_grip_zone_pitch_m": robot_zone,
        "robot_holder_partly_open_jaw_to_neighbor_rod_m": robot_zone - r - (0.025 / 2 + d["yam_finger_thickness_m"]),
        "tray_food_gap_m": tray_pitch - 2 * mr,
    }
    clearances = {k: (None if v is None else _r(v)) for k, v in clearances.items()}
    if clearances["robot_holder_grip_zone_pitch_m"] < 0.04:
        warnings.append("robot holder: grip zones closer than 40 mm (partly open jaw + pads drag neighbours)")
    if clearances["holder_normal_yam_partial_jaw_clear_before_protruding_taken_m"] < 0:
        warnings.append("holder: normal rods are gripper-blocked until the neighbouring protruding rods are taken "
                        "(take protruding slots first)")
    if clearances["rack_grip_end_to_plated_tip_m"] < 0.01:
        warnings.append("plating: column-A tips reach under the rack grip ends (plan view); a rod lowered onto the "
                        "plate can clip a racked rod above")
    if clearances["rack_yam_open_jaw_to_neighbor_rod_m"] < 0.005:
        warnings.append("rack: a fully open YAM jaw nearly touches the neighbouring rod; approach partially open")

    skewers, marshmallows, welds = [], [], []
    for side in SIDES:
        ah = sides[side]["holder"]["axis_xy"]
        yaw = math.degrees(math.atan2(ah[1], ah[0]))
        for slot, cell in zip(sides[side]["holder"]["slots"], sides[side]["tray"]["cells"]):
            k = slot["index"]
            skewers.append(dict(name=f"{side}_skewer_{k:02d}", side=side, slot=slot["name"],
                                center_xyz_m=slot["skewer_center_xyz_m"], yaw_deg=_r(yaw)))
            if slot.get("upright"):
                skewers[-1].update(yaw_deg=None, quat_wxyz=[0.70710678, 0.0, 0.70710678, 0.0], upright=True)
            marshmallows.append(dict(name=f"{side}_marshmallow_{k:02d}", side=side, source=cell["name"],
                                     center_xyz_m=cell["xyz_m"]))
            if (side == "human" and counts.get("human_mount_welds", False)) or (
                side == "robot" and counts.get("robot_band_human_welds", False)
            ):
                welds.append(dict(name=f"{side}_mount_weld_{k:02d}", body1=f"{side}_skewer_{k:02d}",
                                  body2=f"{side}_marshmallow_{k:02d}", active=False))
    skewer_sites = dict(tip=L / 2, mount=L / 2 - tip_to_mount, grasp=-L / 2 + handle / 2, handle_end=-L / 2)
    return dict(
        schema="marsh_resolved/1", prefix=prefix, axis=AXES[axis[:2]], axis_xy=a, across_xy=p,
        frame=m["frame"], counts=dict(n_max=n_max, spares_per_side=spares, supply_per_side=supply,
                                      rack_slots=n_notch, plating_slots=n_max),
        actors=dict(human_pelvis_home_xy_m=actors["human_pelvis_home_xy_m"], yam_base_xy_m=actors["yam_base_xy_m"]),
        table=table, bands=bands, heater=heater_out, rack=dict(
            notches=n_notch, pitch_m=pitch, length_m=rack_len, height_m=rack_h, notch_depth_m=depth,
            opening_m=opening, separation_m=sep, sheet_m=sheet, foot_m=d["rack_foot_m"],
            rail_offsets_along_axis_m=[-sep / 2, sep / 2], slots=rack_slots),
        plating=plating_out, plating_slots=plating_slots, discard=discard_out, sides=sides,
        skewer=dict(length_m=L, radius_m=r, handle_m=handle, tip_to_mount_m=_r(tip_to_mount),
                    mass_kg=d["skewer_mass_kg"], local_sites_x_m={k: _r(v) for k, v in skewer_sites.items()}),
        marshmallow=dict(radius_m=mr, height_m=mh, mass_kg=d["marshmallow_mass_kg"], roast_swell=swell),
        skewers=skewers, marshmallows=marshmallows, welds=welds, clearances=clearances,
        checks=checks, warnings=warnings, dims=d, provenance=provenance)


UPRIGHT_DEFAULTS = dict(pitch_m=0.035, grid=[4, 4], hole_m=0.007, depth_m=0.10, floor_m=0.01, margin_m=0.0175,
                        grasp_below_top_m=0.04, drop_nearest_base=2)


def upright_holder(spec: dict, supply: int, L: float, r: float, bases_xy) -> dict:
    """Robot-side upright holder (feasibility; ``layout.sides.robot.holder.style: upright``): a block with
    a square hole grid (``pitch_m``, ``grid`` rows x cols along world x, y), each blind hole ``hole_m`` wide and
    ``depth_m`` deep above a ``floor_m`` floor; rods stand handle up, tip on the hole floor (free bodies, no weld).
    The ``drop_nearest_base`` cells nearest a YAM base are left without a hole (grid cells - supply of them)."""
    s = dict(UPRIGHT_DEFAULTS, **{k: v for k, v in spec.items() if k in UPRIGHT_DEFAULTS})
    pitch, (nx, ny) = float(s["pitch_m"]), (int(v) for v in s["grid"])
    hole, depth, floor = float(s["hole_m"]), float(s["depth_m"]), float(s["floor_m"])
    if hole <= 2 * r or hole >= pitch:
        raise ValueError(f"upright holder: hole {hole} must exceed the rod {2 * r} and stay below the pitch {pitch}")
    c = [float(v) for v in spec["center_xy_m"]]
    cells = [[c[0] + (i - (nx - 1) / 2) * pitch, c[1] + (j - (ny - 1) / 2) * pitch] for i in range(nx) for j in range(ny)]

    def base_distance(xy):
        return min(_dist(xy, b) for b in bases_xy)

    drop = max(int(s["drop_nearest_base"]), len(cells) - supply)
    keep = sorted(sorted(cells, key=base_distance)[drop:], key=lambda xy: (xy[0], xy[1]))
    if len(keep) < supply:
        raise ValueError(f"upright holder: {len(keep)} holes < supply {supply}")
    keep = keep[:supply]
    size = [nx * pitch + 2 * float(s["margin_m"]) - pitch, ny * pitch + 2 * float(s["margin_m"]) - pitch]
    top = floor + depth
    slots = []
    for k, xy in enumerate(keep):
        slots.append(dict(
            name=f"robot_skewer_slot_{k + 1:02d}", index=k + 1, protruding=False, upright=True,
            hole_xy_m=_r(xy), skewer_center_xyz_m=_r([*xy, floor + L / 2]),
            grasp_xyz_m=_r([*xy, floor + L - float(s["grasp_below_top_m"])]),
            handle_top_xyz_m=_r([*xy, floor + L]), tip_xyz_m=_r([*xy, floor]),
            base_distance_m=_r(base_distance(xy))))
    block = dict(name="robot_holder_block", center_xy_m=_r(c), size_xyz_m=_r([*size, top]), z_m=[0.0, _r(top)])
    return dict(style="upright", center_xy_m=_r(c), pitch_m=pitch, grid=[nx, ny], hole_m=hole, depth_m=depth,
                floor_m=floor, top_m=_r(top), rail_height_m=_r(top), rails=[block], block=block, slots=slots,
                cells_without_hole=[_r(xy) for xy in cells if xy not in keep])


def add_upright_holder(b, world, holder: dict, surface: float, color) -> None:
    """The block as boxes around a blind square hole grid (cells are world-aligned)."""
    blk = holder["block"]
    (cx, cy), (sx, sy, top) = blk["center_xy_m"], blk["size_xyz_m"]
    w, floor = holder["hole_m"], holder["floor_m"]
    body = b.body(world, "robot_holder_block", [cx, cy, surface])
    b.box(body, "robot_holder_block_floor", [0, 0, floor / 2], [sx, sy, floor], color)
    xs = sorted({round(s["hole_xy_m"][0] - cx, 6) for s in holder["slots"]})
    ys_all = sorted({round(row[1] - cy, 6) for row in [s["hole_xy_m"] for s in holder["slots"]]})
    holes = {(round(s["hole_xy_m"][0] - cx, 6), round(s["hole_xy_m"][1] - cy, 6)) for s in holder["slots"]}
    h, zc = top - floor, floor + (top - floor) / 2
    edges = [-sx / 2] + [v for x in xs for v in (x - w / 2, x + w / 2)] + [sx / 2]
    for k in range(0, len(edges), 2):
        x0, x1 = edges[k], edges[k + 1]
        b.box(body, f"robot_holder_block_strip_{k // 2}", [(x0 + x1) / 2, 0, zc], [x1 - x0, sy, h], color)
    for i, x in enumerate(xs):
        cuts = [y for y in ys_all if (x, y) in holes]
        yedges = [-sy / 2] + [v for y in cuts for v in (y - w / 2, y + w / 2)] + [sy / 2]
        for k in range(0, len(yedges), 2):
            y0, y1 = yedges[k], yedges[k + 1]
            if y1 - y0 > 1e-6:
                b.box(body, f"robot_holder_block_col{i}_{k // 2}", [x, (y0 + y1) / 2, zc], [w, y1 - y0, h], color)


def apply_robot_candidate(config: dict, name: str) -> None:
    """Replace the robot band (holder/board/tray) by ``layout.robot_band_candidates[name]`` (layout studies)."""
    layout = config["marsh"]["layout"]
    candidates = layout.get("robot_band_candidates") or {}
    if name not in candidates:
        raise ValueError(f"unknown robot band candidate {name!r}; YAML lists {sorted(candidates)}")
    layout["sides"]["robot"] = {key: deepcopy(candidates[name][key]) for key in ("holder", "board", "tray")}


def _merge(base: dict, patch: dict) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict) and "v" not in value:
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)


def apply_variant(config: dict, name: str) -> None:
    """Deep-merge ``marsh.layout_variants[name]`` into ``marsh`` (layout studies, v4). A dims entry ({v, src, ref})
    and any list are replaced whole; other mappings merge key by key."""
    variants = config["marsh"].get("layout_variants") or {}
    if name not in variants:
        raise ValueError(f"unknown layout variant {name!r}; YAML lists {sorted(variants)}")
    patch = {k: v for k, v in variants[name].items() if k != "note"}
    _merge(config["marsh"], patch)
    config["marsh"]["layout"]["revision"] = f"{config['marsh']['layout'].get('revision', 'v1')}+{name}"


def load_scene_config(path: Path, robot_candidate: str | None = None, variant: str | None = None,
                      robot_holder_style: str | None = None, robot_band_welds: bool = False) -> dict:
    """Read the YAML, resolve it and attach ``config['marsh']['resolved']`` (no MuJoCo, no numpy).

    ``variant`` None selects ``marsh.default_variant`` (the adopted layout; not with a v3 ``robot_candidate``);
    ``"v3"`` selects the base layout without any variant.
    ``robot_band_welds`` (Human+Human variant): a second human works the robot band, so
    the robot-band supply gets the same inactive kinematic mount welds as the human band (human only).
    """
    text = Path(path).read_text()
    config = deepcopy(yaml.safe_load(text))
    if config.get("name") != "smores_roast" or config.get("schema") != "smores_roast_scene/1":
        raise ValueError("Expected name: smores_roast, schema: smores_roast_scene/1")
    if variant is None and robot_candidate is None:
        variant = config["marsh"].get("default_variant")
    effective = variant or "v3"
    if variant == "v3":
        variant = None
    if robot_candidate is not None:
        apply_robot_candidate(config, robot_candidate)
    if variant is not None:
        apply_variant(config, variant)
    if robot_band_welds:
        config["marsh"]["counts"]["robot_band_human_welds"] = True
    if robot_holder_style is not None:
        config["marsh"]["layout"]["sides"]["robot"]["holder"]["style"] = robot_holder_style
    config["marsh"]["resolved"] = resolve(config)
    config["marsh"]["resolved"]["source"] = dict(path=str(Path(path).resolve()),
                                                 sha256=hashlib.sha256(text.encode()).hexdigest(),
                                                 robot_candidate=robot_candidate, variant=effective)
    return config


def reach_targets(resolved: dict) -> list[dict]:
    """Every place an agent works at, with its site name and resolved position (z relative to the worktop)."""
    out = []
    for slot in resolved["rack"]["slots"]:
        out.append(dict(id=slot["name"] + "_grasp", group="rack", agents=["human", "robot"],
                        site=slot["name"] + "_grasp", xyz_m=slot["grasp_xyz_m"]))
    for slot in resolved["plating_slots"]:
        out.append(dict(id=slot["name"] + "_grasp", group="plating", agents=["human", "robot"],
                        site=slot["name"] + "_grasp", xyz_m=slot["grasp_xyz_m"]))
    if resolved["discard"] is not None:
        out.append(dict(id="discard_drop", group="discard", agents=["human", "robot"], site="discard_drop",
                        xyz_m=resolved["discard"]["drop_xyz_m"]))
    for side in SIDES:
        S = resolved["sides"][side]
        for slot in S["holder"]["slots"]:
            out.append(dict(id=slot["name"] + "_grasp", group=f"{side}_holder", agents=[side],
                            site=slot["name"] + "_grasp", xyz_m=slot["grasp_xyz_m"]))
        out.append(dict(id=f"{side}_board_top", group=f"{side}_board", agents=[side], site=f"{side}_board_top",
                        xyz_m=S["board"]["top_xyz_m"]))
        for cell in S["tray"]["cells"]:
            out.append(dict(id=cell["name"], group=f"{side}_tray", agents=[side], site=cell["name"],
                            xyz_m=cell["xyz_m"]))
    return out


def reach_table(resolved: dict, yam_bases_xyz=None, human_pelvis_xy=None, positions=None) -> list[dict]:
    """IK-free base-to-target distances. Not an IK result: true IK endpoint checks are a separate step.

    YAM: horizontal and 3D distance from the nearer base origin (z = worktop unless given); status ``ok`` /
    ``tight`` (within reach_margin of yam_reach) / ``out`` by horizontal distance, ``near_base`` flagged.
    Human: walks along the table edge, so the lateral offset is free; forward = target x - stance x (shoulder above
    the target's side), status ``comfort`` (<= comfort reach) / ``extended`` (x <= 0.8375) / ``out``.
    ``positions`` (site -> xyz world-relative-to-worktop) overrides resolved positions (render uses model sites).
    """
    d = resolved["dims"]
    bases = yam_bases_xyz or [[*xy, 0.0] for xy in resolved["actors"]["yam_base_xy_m"]]
    pelvis = human_pelvis_xy or resolved["actors"]["human_pelvis_home_xy_m"]
    reach, margin, near = d["yam_reach_m"], d["reach_margin_m"], d["near_base_m"]
    comfort, max_x, stance_x = d["human_comfort_reach_m"], d["human_validated_max_x_m"], d["human_stance_x_m"]
    forward = resolved["frame"]["sketch_up_world_xy"]
    rows = []
    for target in reach_targets(resolved):
        xyz = (positions or {}).get(target["site"], target["xyz_m"])
        row = dict(id=target["id"], group=target["group"], xyz_m=_r(xyz))
        if "robot" in target["agents"]:
            options = []
            for index, base in enumerate(bases):
                options.append((_dist(base[:2], xyz[:2]), _dist(base, xyz), index))
            horiz, full, index = min(options)
            status = "out" if horiz > reach else ("tight" if horiz > reach - margin else "ok")
            row["robot"] = dict(arm_index=index, base_xy_m=_r(bases[index][:2]), horizontal_m=_r(horiz),
                                distance_3d_m=_r(full), margin_m=_r(reach - horiz), status=status,
                                near_base=horiz < near)
        if "human" in target["agents"]:
            fwd = _dot(xyz[:2], forward) - stance_x
            status = "comfort" if fwd <= comfort else ("extended" if _dot(xyz[:2], forward) <= max_x else "out")
            row["human"] = dict(forward_from_stance_m=_r(fwd), from_home_pelvis_m=_r(_dist(pelvis, xyz[:2])),
                                margin_to_validated_x_m=_r(max_x - _dot(xyz[:2], forward)), status=status)
        rows.append(row)
    return rows


def _numbers(values):
    return " ".join(repr(float(v)) for v in values)


def _yaw_quat(deg):
    half = math.radians(deg) / 2
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


class _Mjcf:
    """Name-prefixed MJCF helpers (the prefix comes from the YAML, not a module constant)."""

    def __init__(self, prefix):
        self.prefix = prefix

    def body(self, parent, name, pos, quat=None, free=False):
        attrs = dict(name=self.prefix + name, pos=_numbers(pos))
        if quat is not None:
            attrs["quat"] = _numbers(quat)
        body = ET.SubElement(parent, "body", **attrs)
        if free:
            ET.SubElement(body, "freejoint", name=self.prefix + name + "_free")
        return body

    def geom(self, body, name, kind, size, pos=(0, 0, 0), color=(0.65, 0.68, 0.7, 1), **attrs):
        return ET.SubElement(body, "geom", name=self.prefix + name, type=kind, size=_numbers(size),
                             pos=_numbers(pos), rgba=_numbers(color), friction=".8 .01 .001", solref=".006 1",
                             **{k: str(v) for k, v in attrs.items()})

    def box(self, body, name, center, size, color, **attrs):
        return self.geom(body, name, "box", [s / 2 for s in size], center, color, **attrs)

    def site(self, body, name, pos):
        return ET.SubElement(body, "site", name=self.prefix + name, pos=_numbers(pos), size=".002", rgba="0 0 0 0")


STEEL, DARK, CREAM, WOOD, BOARD, TRAY = (.72, .74, .76, 1), (.07, .075, .07, 1), (.87, .85, .75, 1), \
    (.55, .36, .18, 1), (.62, .43, .25, 1), (.85, .87, .86, 1)
MARSH = (.98, .965, .91, 1)


def _open_box(b, parent, name, center_xy, size, floor, wall, surface, color):
    """A floor plate plus four walls; ``size`` world-aligned [x, y, z] outer, z from the worktop."""
    body = b.body(parent, name, [*center_xy, surface])
    sx, sy, sz = size
    b.box(body, name + "_floor", [0, 0, floor / 2], [sx, sy, floor], color)
    for sign in (-1, 1):
        b.box(body, f"{name}_wall_x_{sign}", [sign * (sx - wall) / 2, 0, sz / 2], [wall, sy, sz], color)
        b.box(body, f"{name}_wall_y_{sign}", [0, sign * (sy - wall) / 2, sz / 2], [sx - 2 * wall, wall, sz], color)
    return body


def add_marsh_props(root: ET.Element, resolved: dict, surface: float) -> None:
    """Add the resolved equipment, supplies and named sites to an MJCF tree whose worktop is at ``surface``."""
    world = root.find("worldbody")
    b = _Mjcf(resolved["prefix"])
    d, rack = resolved["dims"], resolved["rack"]
    H = resolved["heater"]
    a, p = resolved["axis_xy"], resolved["across_xy"]

    heater = b.body(world, "heater", [*H["center_xy_m"], surface], quat=_yaw_quat(H["yaw_deg"]))
    u = H["long_axis_xy"]
    across_sign = 1.0 if abs((-u[1]) * a[0] + u[0] * a[1] - 1.0) < 1e-9 else -1.0
    L_, W_, Hb = d["heater_body_lwh_m"]
    b.box(heater, "heater_body", [0, 0, Hb / 2], [L_, W_, Hb], CREAM)
    pl, pw, ph = d["grill_pan_lwh_m"]
    t = d["pan_wall_m"]
    b.box(heater, "heater_pan_floor", [0, 0, Hb + t / 2], [pl, pw, t], DARK)
    for sign in (-1, 1):
        b.box(heater, f"heater_pan_rim_x_{sign}", [sign * (pl - t) / 2, 0, Hb + ph / 2], [t, pw, ph], DARK)
        b.box(heater, f"heater_pan_rim_y_{sign}", [0, sign * (pw - t) / 2, Hb + ph / 2], [pl - 2 * t, t, ph], DARK)
    gl, gw, gh = d["grate_lwh_m"]
    z_pan, z_grate = H["pan_top_m"], H["grate_top_m"]
    wire = 0.0015
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box(heater, f"heater_grate_leg_{sx}_{sy}", [sx * (gl / 2 - 0.004), sy * (gw / 2 - 0.004),
                  z_pan + gh / 2], [0.006, 0.006, gh], STEEL)
    for sy in (-1, 1):
        b.geom(heater, f"heater_grate_side_{sy}", "capsule", [wire],
               fromto=_numbers([-gl / 2, sy * gw / 2, z_grate - wire, gl / 2, sy * gw / 2, z_grate - wire]),
               color=STEEL)
    n_wires = int(round(gl / 0.025)) + 1
    for i in range(n_wires):
        x = -gl / 2 + i * gl / (n_wires - 1)
        b.geom(heater, f"heater_grate_wire_{i:02d}", "capsule", [wire],
               fromto=_numbers([x, -gw / 2, z_grate - wire, x, gw / 2, z_grate - wire]), color=STEEL)
    b.site(heater, "heated_region", [0, 0, z_pan])
    h, depth, opening, sheet = rack["height_m"], rack["notch_depth_m"], rack["opening_m"], rack["sheet_m"]
    length, pitch, n = rack["length_m"], rack["pitch_m"], rack["notches"]
    foot = rack["foot_m"]
    notch_x = [(i - (n - 1) / 2) * pitch for i in range(n)]
    for k, y_rail in enumerate(off * across_sign for off in rack["rail_offsets_along_axis_m"]):
        tag = f"rack_{k + 1}"
        inward = -1.0 if y_rail > 0 else 1.0
        b.box(heater, tag + "_foot", [0, y_rail + inward * foot / 2, z_grate + sheet / 2], [length, foot, sheet], STEEL)
        b.box(heater, tag + "_web", [0, y_rail, z_grate + (h - depth) / 2], [length, sheet, h - depth], STEEL)
        edges = [-length / 2] + [x for nx in notch_x for x in (nx - opening / 2, nx + opening / 2)] + [length / 2]
        for j in range(0, len(edges), 2):
            x0, x1 = edges[j], edges[j + 1]
            if x1 - x0 > 1e-6:
                b.box(heater, f"{tag}_crest_{j // 2}", [(x0 + x1) / 2, y_rail, z_grate + h - depth / 2],
                      [x1 - x0, sheet, depth], STEEL)
        for i, nx in enumerate(notch_x):
            for sign in (-1, 1):
                b.geom(heater, f"{tag}_notch_{i + 1}_{sign}", "capsule", [sheet / 2], color=STEEL,
                       fromto=_numbers([nx, y_rail, z_grate + h - depth, nx + sign * opening / 2, y_rail, z_grate + h]))
    for slot in rack["slots"]:
        for key in ("axis", "grasp", "mount", "tip"):
            xyz = slot[key + "_xyz_m"]
            b.site(world, f"{slot['name']}_{key}", [xyz[0], xyz[1], surface + xyz[2]])

    P = resolved["plating"]
    fp = P["footprint"]
    _open_box(b, world, "plating_tray", fp["center_xy_m"], [*fp["size_xyz_m"][:2], P["top_m"] + P["rim_m"]],
              P["top_m"], 0.004, surface, TRAY)
    for slot in resolved["plating_slots"]:
        for key in ("mount", "grasp"):
            xyz = slot[key + "_xyz_m"]
            b.site(world, f"{slot['name']}_{key}" if key == "grasp" else slot["name"],
                   [xyz[0], xyz[1], surface + xyz[2]])
    D = resolved["discard"]
    if D is not None:
        _open_box(b, world, "discard_bin", D["center_xy_m"], D["size_xyz_m"], D["wall_m"], D["wall_m"], surface,
                  (.30, .32, .33, 1))
        b.site(world, "discard_drop", [D["drop_xyz_m"][0], D["drop_xyz_m"][1], surface + D["drop_xyz_m"][2]])

    sk, mm = resolved["skewer"], resolved["marshmallow"]
    sep_t, sep_h = d["holder_separator_m"]
    for side in SIDES:
        S = resolved["sides"][side]
        Hd = S["holder"]
        if Hd.get("style") == "upright":
            add_upright_holder(b, world, Hd, surface, (.35, .25, .16, 1))
        for rail in ([] if Hd.get("style") == "upright" else Hd["rails"]):
            body = b.body(world, rail["name"], [*rail["center_xy_m"], surface])
            size = rail["size_xyz_m"]
            b.box(body, rail["name"] + "_geom", [0, 0, size[2] / 2], size, (.35, .25, .16, 1))
            slots = Hd["slots"]
            ha, hp_ = Hd["axis_xy"], Hd["across_xy"]
            gaps = [_add(slots[0]["skewer_center_xyz_m"][:2], hp_, -Hd["pitch_m"] / 2)]
            gaps += [_add(s["skewer_center_xyz_m"][:2], hp_, Hd["pitch_m"] / 2) for s in slots]
            rail_along = _dot(rail["center_xy_m"], ha)
            for g, xy in enumerate(gaps):
                xy = _add(xy, ha, rail_along - _dot(xy, ha))
                local = [xy[0] - rail["center_xy_m"][0], xy[1] - rail["center_xy_m"][1]]
                ssize = [abs(hp_[0]) * sep_t + abs(ha[0]) * d["holder_rail_width_m"],
                         abs(hp_[1]) * sep_t + abs(ha[1]) * d["holder_rail_width_m"], sep_h]
                b.box(body, f"{rail['name']}_sep_{g:02d}", [*local, size[2] + sep_h / 2], ssize, (.35, .25, .16, 1))
        Bd = S["board"]
        board = b.body(world, f"{side}_board", [*Bd["center_xy_m"], surface])
        b.box(board, f"{side}_board_geom", [0, 0, Bd["size_xyz_m"][2] / 2], Bd["size_xyz_m"], BOARD)
        b.site(world, f"{side}_board_top", [*Bd["center_xy_m"], surface + Bd["size_xyz_m"][2]])
        T = S["tray"]
        _open_box(b, world, f"{side}_marshmallow_tray", T["center_xy_m"], T["size_xyz_m"], T["floor_m"], 0.004,
                  surface, TRAY)
        for slot in Hd["slots"]:
            xyz = slot["grasp_xyz_m"]
            b.site(world, slot["name"] + "_grasp", [xyz[0], xyz[1], surface + xyz[2]])
        for cell in T["cells"]:
            b.site(world, cell["name"], [cell["xyz_m"][0], cell["xyz_m"][1], surface + cell["xyz_m"][2]])

    L, r, handle = sk["length_m"], sk["radius_m"], sk["handle_m"]
    shaft_mass = sk["mass_kg"] * (L - handle) / L
    for item in resolved["skewers"]:
        c = item["center_xyz_m"]
        quat = item.get("quat_wxyz") or _yaw_quat(item["yaw_deg"])
        body = b.body(world, item["name"], [c[0], c[1], surface + c[2] + 0.0005], quat=quat,
                      free=True)
        b.geom(body, item["name"] + "_shaft", "capsule", [r], color=STEEL, mass=repr(shaft_mass),
               fromto=_numbers([-L / 2 + handle, 0, 0, L / 2 - r, 0, 0]))
        b.geom(body, item["name"] + "_grip", "capsule", [r], color=WOOD, mass=repr(sk["mass_kg"] - shaft_mass),
               fromto=_numbers([-L / 2 + r, 0, 0, -L / 2 + handle, 0, 0]))
        for key, x in sk["local_sites_x_m"].items():
            b.site(body, f"{item['name']}_{key}", [x, 0, 0])
    for item in resolved["marshmallows"]:
        c = item["center_xyz_m"]
        body = b.body(world, item["name"], [c[0], c[1], surface + c[2] + 0.0005], free=True)
        b.geom(body, item["name"] + "_geom", "cylinder", [mm["radius_m"], mm["height_m"] / 2], color=MARSH,
               mass=repr(mm["mass_kg"]))
        b.site(body, item["name"] + "_mount", [0, 0, 0])
    if resolved["welds"]:
        equality = root.find("equality")
        if equality is None:
            equality = ET.SubElement(root, "equality")
        for weld in resolved["welds"]:
            ET.SubElement(equality, "weld", name=b.prefix + weld["name"], body1=b.prefix + weld["body1"],
                          body2=b.prefix + weld["body2"], active="false", solref=".004 1")


def build_scene(scenario: Path, out: Path, *, robocasa_root=None, kitchen_python=None, panda_model=None,
                robot_candidate: str | None = None, variant: str | None = None,
                robot_holder_style: str | None = None, robot_band_welds: bool = False) -> Path:
    """Persist the native scene (``scene.xml``) and ``scene.resolved.yaml``; keep GR1/YAM home by joint name."""
    import mujoco

    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.tasks.smores.doneness import add_doneness_visual_geoms
    from cooke.tasks.smores.fixture import _empty_base_scenario

    config = load_scene_config(scenario, robot_candidate, variant, robot_holder_style,
                               robot_band_welds=robot_band_welds)
    resolved = config["marsh"]["resolved"]
    output = Path(out).resolve()
    if output.suffix != ".xml":
        output = output / "scene.xml"
    output.parent.mkdir(parents=True, exist_ok=True)
    with _empty_base_scenario(), gr1_scene_with_tools(
        str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"), "dex", scenario="scene",
        kitchen_layout=kitchen_file(config["layout"]), kitchen_robot=config["kitchen"]["arm"],
        gr1_base="mobile", robocasa_root=robocasa_root, kitchen_python=kitchen_python, panda_model=panda_model,
    ) as (path, _):
        base = mujoco.MjModel.from_xml_path(str(path))
        root = ET.parse(path).getroot()
        for name in ("geom_left_A1_col", "geom_right_A1_col"):
            geom = root.find(f".//geom[@name='{name}']")
            if geom is not None:
                geom.set("rgba", " ".join(geom.get("rgba", "1 1 1 1").split()[:3] + ["0"]))
        surface = float(base.site(BASE_WORKTOP_SITE).pos[2])
        for keys in list(root.findall("keyframe")):
            root.remove(keys)
        add_marsh_props(root, resolved, surface)
        add_doneness_visual_geoms(root, resolved, surface)
        compiled = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        qpos = compiled.qpos0.copy()
        home = base.key("home")
        for index in range(base.njnt):
            old = base.joint(index)
            new = compiled.joint(old.name)
            width = {0: 7, 1: 4}.get(int(old.type[0]), 1)
            qpos[new.qposadr[0]:new.qposadr[0] + width] = home.qpos[old.qposadr[0]:old.qposadr[0] + width]
        keys = ET.SubElement(root, "keyframe")
        ET.SubElement(keys, "key", name="home", qpos=_numbers(qpos), ctrl=_numbers(home.ctrl))
        compiled = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        mujoco.mj_saveLastXML(str(output), compiled)
    mujoco.MjModel.from_xml_path(str(output))
    resolved["worktop_world_z_m"] = surface
    resolved["resolved_dependencies"] = {
        key: str(Path(value).resolve()) if value is not None else "repository_default"
        for key, value in dict(robocasa_root=robocasa_root, kitchen_python=kitchen_python,
                               panda_model=panda_model).items()}
    output.with_suffix(".resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return output
