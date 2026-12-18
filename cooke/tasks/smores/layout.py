"""FLAT4 flat-board layout for ``smores_flat``.

The FLAT4 floorplan is authored in
``configs/tasks/smores/scene.yaml`` ``layout.flat_layout``. This module only turns that placement into
the resolved layout (pure Python) and adds the few native elements the flat variant needs (MJCF, before compile):

* the grill plate, both racks and the heat-zone site are generated already turned about the head axis
  (``turn_plate``). FLAT4 turned them inside a compiled model, which needed ``geom_sameframe = 0`` and a disabled
  mid-phase; generating them turned avoids both work-arounds (checked by the rack settle gate);
* rack rods lie along X with the grip toward the robot; supply and plating rods keep +Y;
* the flat plating board (``flat_board``: upside-down plating tray stand-in or a box), three dishes per side with
  rim crackers (cross) and pinwheel chocolates, put-down zones instead of a bin (one invisible
  region between the supply boards, no tape);
* a warm lamp light under the head (visual only).

No policy, success or heat parameter lives here.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from . import assets as za
from . import real_objects as real
from .roast_scene import _numbers

PLATE_KEYS = ("_plate_", "_rack_")
SITE_KEYS = ("heat_zone",)


def _r(v, d=6):
    if isinstance(v, (list, tuple)):
        return [_r(x, d) for x in v]
    return round(float(v), d)


def _rot2(deg, x, y):
    a = math.radians(deg)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


def _qmul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def yaw_quat(deg):
    h = math.radians(deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


def _quat_from_axes(x, y, z):
    """Rotation matrix with columns x, y, z -> WXYZ quaternion."""
    m = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    i = max(range(3), key=lambda k: m[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + m[i][i] - m[j][j] - m[k][k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (m[k][j] - m[j][k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (m[j][i] + m[i][j]) / s
    q[1 + k] = (m[k][i] + m[i][k]) / s
    return q


def edge_bridge_pose(x, board_xy, board, sk, M, marsh_side, food_past_edge_m, clearance_m=0.0):
    """Supply (LAYOUT40 C1/C2): round rod along Y lying across one long edge of the skewer board (the fulcrum),
    marshmallow ``food_past_edge_m`` beyond that edge in the air, shaft just behind the tip cone on the worktop, blunt
    end raised over / past the board. ``marsh_side`` 'inner' = marshmallow and tip toward +Y. Initial guess (rod
    tangent to the edge corner, lifted by ``clearance_m``); native settle is the gate."""
    top, hy = float(board["size_xyz_m"][2]), float(board["size_xyz_m"][1]) / 2
    sgn = 1.0 if marsh_side == "inner" else -1.0
    edge_y = float(board_xy[1]) + sgn * hy
    L, r, cone, mount = sk["L"], sk["r"], sk.get("cone", 0.01), sk["sites"]["mount"]
    m = food_past_edge_m
    to_tip = L / 2 - mount

    def f(th):
        return top + r / math.cos(th) - m * math.tan(th) - (to_tip - cone) * math.sin(th) - r * math.cos(th)
    lo, hi = 0.0, 0.3
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    th = (lo + hi) / 2
    c, s = math.cos(th), math.sin(th)
    mx, mz = M["size_m"][0], M["size_m"][2]
    food = [x, edge_y + sgn * m, top + r / c - m * math.tan(th) + clearance_m]
    d = [0.0, sgn * c, -s]
    zax = [0.0, sgn * s, c]
    yax = [zax[1] * d[2] - zax[2] * d[1], zax[2] * d[0] - zax[0] * d[2], zax[0] * d[1] - zax[1] * d[0]]
    centre = [p - dd * mount for p, dd in zip(food, d)]
    at = lambda u: _r([p + dd * u for p, dd in zip(centre, d)])  # noqa: E731
    sites = sk["sites"]
    out = dict(center_xyz_m=_r(centre), mount_xyz_m=_r(food), quat_wxyz=_r(_quat_from_axes(d, yax, zax)),
               pitch_deg=math.degrees(th), axis_xyz=_r(d), tip_xyz_m=at(L / 2), handle_end_xyz_m=at(-L / 2),
               grasp_xyz_m=at(sites["grasp"]), fulcrum_edge_y_m=edge_y,
               marsh_lowest_z_m=food[2] - mz / 2 * c - mx / 2 * s,
               marsh_to_board_side_m=m - (mx / 2 * c + mz / 2 * s))
    if "grasp_tip" in sites:
        out["grasp_tip_xyz_m"] = at(sites["grasp_tip"])
    return out


def on_board_pose(x, board_xy, board, sk, M, clearance_m=0.0, food_xy=None, blunt_dir_xy=(0.0, -1.0)):
    """Supply: the marshmallow (rod centre) rests wide face down on the skewer board
    top, centred across the board's short axis; the level rod lies across the board, both ends past the long edges.
    Default (unturned board): rod along Y, blunt end toward -Y (outer table edge), tip +Y, marshmallow at
    (x, board y). ``food_xy`` (marshmallow centre) and ``blunt_dir_xy`` (unit XY direction of the blunt end; the
    rod lies along it) for turned boards. Only the marshmallow touches the board (rod underside = board top + half the
    marshmallow thickness - rod radius)."""
    top = float(board["size_xyz_m"][2])
    L, r, mount = sk["L"], sk["r"], sk["sites"]["mount"]
    mz = M["size_m"][2]
    fx, fy = (float(x), float(board_xy[1])) if food_xy is None else (float(food_xy[0]), float(food_xy[1]))
    food = [fx, fy, top + mz / 2 + clearance_m]
    bx_, by_ = (float(v) for v in blunt_dir_xy)
    if abs(bx_ * bx_ + by_ * by_ - 1.0) > 1e-9:
        raise ValueError(f"supply blunt_dir_xy must be a unit XY vector, not {blunt_dir_xy}")
    d = [-bx_, -by_, 0.0]
    zax = [0.0, 0.0, 1.0]
    yax = [-d[1], d[0], 0.0]
    centre = [p - dd * mount for p, dd in zip(food, d)]
    at = lambda u: _r([p + dd * u for p, dd in zip(centre, d)])  # noqa: E731
    sites = sk["sites"]
    hy = float(board["size_xyz_m"][1]) / 2
    out = dict(center_xyz_m=_r(centre), mount_xyz_m=_r(food), quat_wxyz=_r(_quat_from_axes(d, yax, zax)),
               pitch_deg=0.0, axis_xyz=_r(d), tip_xyz_m=at(L / 2), handle_end_xyz_m=at(-L / 2),
               grasp_xyz_m=at(sites["grasp"]), marsh_lowest_z_m=food[2] - mz / 2,
               rod_underside_above_board_m=food[2] - r - top, rod_underside_z_m=food[2] - r,
               overhang_each_side_m=L / 2 - abs(mount) - hy,
               marsh_inside_board_y_m=hy - M["size_m"][0] / 2)
    if "grasp_tip" in sites:
        out["grasp_tip_xyz_m"] = at(sites["grasp_tip"])
    return out


def putdown_lanes(region, marsh_width_m):
    """Lane x centres (rods laid along Y, one per lane) at ``lane_pitch_m`` across the region, centred in it."""
    cx, w = float(region["center_xy_m"][0]), float(region["size_xy_m"][0])
    pitch = float(region["lane_pitch_m"])
    n = int(math.floor((w - marsh_width_m) / pitch + 1e-9)) + 1
    return [_r(cx + (k - (n - 1) / 2) * pitch) for k in range(n)]


def apply(cfg, out, sk, slot_builder):
    """Replace the legacy placement in ``out`` (resolved layout) by the FLAT4 placement."""
    F = cfg["layout"]["flat_layout"]
    vals = lambda sec: {k: v["v"] for k, v in cfg[sec].items()}  # noqa: E731
    Z, P, R, M, food = vals("grill"), vals("plate"), vals("rack"), vals("marshmallow"), vals("food")
    g = za.grill_geometry(Z, P, R)
    cx, cy = (float(v) for v in F["grill_center_xy_m"])
    if [round(cx, 6), round(cy, 6)] != [round(float(v), 6) for v in Z["centre_xy_m"]]:
        raise ValueError("grill.centre_xy_m must equal layout.flat_layout.grill_center_xy_m")
    checks = out["checks"]

    def check(name, ok, detail):
        checks[name] = dict(ok=bool(ok), detail=detail)
        if not ok:
            raise ValueError(f"flat layout check {name} failed: {detail}")

    L, rod_r = sk["L"], sk["r"]
    mx, my, mz = M["size_m"]
    cr, ch = food["cracker_size_xyz_m"], food["chocolate_size_xyz_m"]
    choco = bool(F.get("chocolate_enabled", True))
    yaw = float(F["plate_yaw_deg"])
    check("plate_quarter_turn", abs(abs(yaw) - 90.0) < 1e-9, f"plate yaw {yaw} (racks along Y)")
    ax, ay = (float(v) for v in F["rack_axis_xy"])
    check("rack_axis_along_x", ay == 0.0 and abs(ax) == 1.0, f"rack rods along X (axis {ax}, {ay})")
    rod_z = g["apex_z"] + rod_r
    human_apex_x, robot_apex_x = cx - g["apex_y_l"], cx + g["apex_y_l"]
    centred = "rack_food_x_offset_m" in F
    if centred:
        food_x = cx + float(F["rack_food_x_offset_m"])
        centre_x = food_x - ax * sk["sites"]["mount"]
    else:
        centre_x = human_apex_x - float(cfg["layout"]["rack_tip_overhang_m"]) - ax * L / 2
    tip_x = centre_x + ax * L / 2
    by_placer_axis = {k: [float(v[0]), float(v[1])] for k, v in (F.get("rack_axis_by_placer") or {}).items()}
    slots = []
    for i, dy in enumerate(F["rack_offsets_y_m"]):
        y = cy + float(dy)

        def pts(axx, y=y):
            c = (centre_x + ax * sk["sites"]["mount"]) - axx * sk["sites"]["mount"]
            at = lambda s: _r([c + axx * s, y, rod_z])  # noqa: E731  point at local x s along the rack rod
            out_ = dict(skewer_center_xyz_m=at(0.0), tip_xyz_m=at(sk["sites"]["tip"]), mount_xyz_m=at(sk["sites"]["mount"]),
                        grasp_xyz_m=at(sk["sites"]["grasp"]), handle_end_xyz_m=at(-L / 2), axis_xyz=[axx, 0.0, 0.0])
            if "grasp_tip" in sk["sites"]:
                out_["grasp_tip_xyz_m"] = at(sk["sites"]["grasp_tip"])
            return out_
        slot = dict(name=f"rack_slot_{i + 1:02d}", index=i + 1, axis_xyz_m=_r([cx, y, rod_z]), **pts(ax))
        if by_placer_axis:
            slot["by_placer"] = {k: pts(v[0]) for k, v in by_placer_axis.items()}
        slots.append(slot)
    mount_x = centre_x + ax * sk["sites"]["mount"]
    check("flat_marsh_between_apexes", human_apex_x < mount_x - mx / 2 and mount_x + mx / 2 < robot_apex_x,
          f"marsh x [{mount_x - mx / 2:.4f},{mount_x + mx / 2:.4f}] inside apexes [{human_apex_x:.4f},{robot_apex_x:.4f}]")
    half_x, half_y = P["inner_m"][1] / 2, P["inner_m"][0] / 2
    ys = [s["axis_xyz_m"][1] for s in slots]
    check("flat_marsh_inside_heat_zone", abs(mount_x - cx) + mx / 2 <= half_x
          and max(abs(y - cy) for y in ys) + my / 2 <= half_y and rod_z + mz / 2 < Z["head_rim_z_m"],
          "every racked marshmallow inside the turned plate interior and under the lamp")
    gaps = [b - a - my for a, b in zip(ys, ys[1:])]
    check("flat_rack_marsh_gap", min(gaps) > 0.01, f"min gap {min(gaps):.4f}")
    com_x = tip_x - ax * out["skewer"]["loaded_com_from_tip_m"]
    check("flat_rack_com_between_apexes", human_apex_x < com_x < robot_apex_x, f"loaded COM x {com_x:.4f}")
    if centred:
        poses = [p for s in slots for p in (s, *s.get("by_placer", {}).values())]
        hand_x = [p[k][0] for p in poses for k in ("grasp_xyz_m", "grasp_tip_xyz_m") if k in p]
        margin = min(abs(x - cx) for x in hand_x) - g["head_radius"]
        check("flat_rack_grasp_outside_head", margin > 0.02, f"min grasp {margin:.4f} m outside the lamp head radius")
    out["rack"].update(slots=slots, centre_free_x_m=None, axis_xyz=[ax, ay, 0.0], line_axis_xy=[0.0, 1.0],
                       apex_x_m=_r([human_apex_x, robot_apex_x]))
    z = out["grill"]
    z.update(center_xy_m=[cx, cy], plate_yaw_deg=yaw,
             heat_zone_world=dict(center_xyz_m=_r([cx, cy, g["heat_zone"]["center_l"][2]]),
                                  half_m=_r([half_x, half_y, g["heat_zone"]["half"][2]])),
             rack_apex_x_m=_r([human_apex_x, robot_apex_x]), rack_apex_y_m=None)
    out["across_xy"] = [0.0, 1.0]
    out["axis_xy"] = [0.0, 1.0]
    out["rack_axis_xy"] = [ax, ay]
    board = real.values(cfg["real_objects"]["skewer_board"])
    out["skewer_boards"] = []
    supply = out["counts"]["supply_per_side"]
    offsets = [float(v) for v in F["supply_x_offsets_m"]]
    check("flat_supply_count", len(offsets) == supply, f"{len(offsets)} == {supply}")
    for side in ("human", "robot"):
        bxy = [float(v) for v in F["supply_boards_xy_m"][side]]
        byaw = float((F.get("supply_board_yaw_deg") or {}).get(side, 0.0))
        long_ax = (math.cos(math.radians(byaw)), math.sin(math.radians(byaw)))
        blunt = [float(v) for v in (F.get("supply_blunt_dir_xy") or {}).get(side, [0.0, -1.0])]
        if byaw != 0.0 and F.get("supply_arrangement") != "on_board":
            raise ValueError("a turned supply board (supply_board_yaw_deg) needs supply_arrangement on_board")
        check(f"flat_supply_{side}_rods_across_board", abs(blunt[0] * long_ax[0] + blunt[1] * long_ax[1]) < 1e-9,
              f"blunt end {blunt} perpendicular to the board long axis {_r(list(long_ax))}")
        out["skewer_boards"].append(dict(name=f"{side}_supply_board", center_xyz_m=[*bxy, 0.0], yaw_deg=byaw))
        holder = out["sides"][side]["holder"]
        new = []
        for i, dx in enumerate(offsets):
            if F.get("supply_arrangement") == "on_board":
                fxy = [bxy[0] + dx * long_ax[0], bxy[1] + dx * long_ax[1]]
                pose = on_board_pose(fxy[0], bxy, board, sk, M, float(F["supply_tip_spawn_clearance_m"]),
                                     food_xy=fxy, blunt_dir_xy=blunt)
                hx = float(board["size_xyz_m"][0]) / 2
                check(f"flat_supply_{side}_{i + 1}_on_board", pose["rod_underside_above_board_m"] > 0.002
                      and pose["overhang_each_side_m"] > 0.05 and pose["marsh_inside_board_y_m"] > 0.01
                      and abs(dx) + my / 2 <= hx - 0.005,
                      f"rod {pose['rod_underside_above_board_m']:.4f} over the board, ends "
                      f"{pose['overhang_each_side_m']:.4f} past the long edges, marshmallow "
                      f"{pose['marsh_inside_board_y_m']:.4f} inside the long edges")
            elif F.get("supply_arrangement") == "edge_bridge":
                pose = edge_bridge_pose(bxy[0] + dx, bxy, board, sk, M, F["supply_marsh_side"],
                                        float(F["supply_food_past_edge_m"]), float(F["supply_tip_spawn_clearance_m"]))
                check(f"flat_supply_{side}_{i + 1}_marsh_free", pose["marsh_lowest_z_m"] > 0.002
                      and pose["marsh_to_board_side_m"] > 0.005,
                      f"marsh {pose['marsh_lowest_z_m']:.4f} above the table, {pose['marsh_to_board_side_m']:.4f} from the board")
            else:
                pose = real.supply_pose([bxy[0] + dx, float(F["supply_food_y_m"])], bxy, board, sk, M,
                                        cfg["skewer"]["grip_height_m"]["v"], cfg["skewer"]["tip_cone_m"]["v"],
                                        float(F["supply_tip_spawn_clearance_m"]))
            old = holder["slots"][i]
            slot = dict(name=old["name"], index=i + 1, skewer_center_xyz_m=pose["center_xyz_m"],
                        grasp_xyz_m=pose["grasp_xyz_m"], tip_xyz_m=pose["tip_xyz_m"], mount_xyz_m=pose["mount_xyz_m"],
                        support_initial_pitch_deg=pose["pitch_deg"], axis_xyz=pose["axis_xyz"])
            for key in ("grasp_tip_xyz_m", "handle_end_xyz_m", "marsh_lowest_z_m", "marsh_to_board_side_m",
                        "rod_underside_z_m", "overhang_each_side_m"):
                if key in pose:
                    slot[key] = pose[key]
            new.append(slot)
            sname, mname = f"{side}_skewer_{i + 1:02d}", f"{side}_marshmallow_{i + 1:02d}"
            next(s for s in out["skewers"] if s["name"] == sname).update(
                center_xyz_m=pose["center_xyz_m"], quat_wxyz=pose["quat_wxyz"], support_initial_pitch_deg=pose["pitch_deg"])
            next(s for s in out["marshmallows"] if s["name"] == mname).update(
                center_xyz_m=pose["mount_xyz_m"], quat_wxyz=pose["quat_wxyz"])
        holder.update(slots=new, style="measured_board", rails=[], rest_from_tip_m=[],
                      center_xy_m=_r([sum(s["skewer_center_xyz_m"][0] for s in new) / len(new),
                                      sum(s["skewer_center_xyz_m"][1] for s in new) / len(new)]),
                      pitch_m=_r(math.dist(new[1]["skewer_center_xyz_m"][:2], new[0]["skewer_center_xyz_m"][:2])),
                      axis_xy=_r(new[0]["axis_xyz"][:2]), board_yaw_deg=byaw, blunt_dir_xy=blunt)
        bd = out["sides"][side]["board"]
        if F.get("personal_boards_xy_m") is None:
            bd.update(removed=True, note="no personal cutting board; legacy footprint kept for compat readers")
        else:
            xy = [float(v) for v in F["personal_boards_xy_m"][side]]
            bd.update(center_xy_m=xy, top_xyz_m=[*xy, bd["size_xyz_m"][2]])
            bd["footprint"]["center_xy_m"] = xy
    n = out["counts"]["target"]
    if F.get("ingredient_arrangement", "dishes") == "mats":
        from .mat_layout import place_on_mats
        place_on_mats(out, F, n, check)
    else:
        _place_on_dishes(cfg, out, F, cr, ch, check)
    fb = F["flat_board"]
    bx, by = (float(v) for v in fb["center_xy_m"])
    if fb["kind"] == "inverted_tray":
        tray = real.values(cfg["real_objects"]["plating_tray"])
        outer, top, flat = tray["size_xyz_m"][:2], float(tray["size_xyz_m"][2]), tray["flat_size_xy_m"]
    elif fb["kind"] == "box":
        outer, top = fb["size_xyz_m"][:2], float(fb["size_xyz_m"][2])
        flat = outer
    else:
        raise ValueError(f"unknown flat_board.kind {fb['kind']!r}")
    fb_yaw = float(fb.get("yaw_deg", 0.0))
    check("flat_board_quarter_turns", abs(fb_yaw / 90.0 - round(fb_yaw / 90.0)) < 1e-9
          and (fb_yaw == 0.0 or fb["kind"] == "box"), f"flat_board.yaw_deg {fb_yaw} (box only, multiple of 90)")
    if round(fb_yaw / 90.0) % 2:
        outer, flat = [outer[1], outer[0]], [flat[1], flat[0]]
    pitch = float(F["plating_pitch_deg"]["v"])
    pax = [float(v) for v in F["plating_axis_xy"]]
    check("flat_plating_axis_x_or_y", abs(abs(pax[0]) + abs(pax[1]) - 1.0) < 1e-9, f"plating rod axis {pax} along X or Y")
    rod_yaw = math.degrees(math.atan2(pax[1], pax[0]))
    axis3, up, along, vertical = real.assembly_axes(rod_yaw, pitch, [0.0, 0.0, 1.0])
    fy = by + float(F["plating_food_offset_y_m"])
    if F.get("plating_slots_xy_m"):
        slot_xy = [[float(v) for v in xy] for xy in F["plating_slots_xy_m"]]
    else:
        slot_xy = [[float(x), fy] for x in F["plating_rows_x_m"]]
    check("flat_plating_slot_count", len(slot_xy) == n, f"{len(slot_xy)} == {n}")
    stack = cr[2] + (ch[2] if choco else 0.0)
    food_z = top + stack + along * mx / 2 + vertical * mz / 2
    by_placer = {k: [float(v[0]), float(v[1])] for k, v in (F.get("plating_axis_by_placer") or {}).items()}
    pslots = []
    for i, (x, y) in enumerate(slot_xy):
        slot = slot_builder(i, i, 0, x, y, top + cr[2] / 2, top + cr[2] + ch[2] / 2, food_z,
                            food_z + up[2] * (mz / 2 + cr[2] / 2), sk, L, axis_xy=pax, axis_xyz=axis3)
        slot["skewer_up_xyz"] = up
        slot["top_cracker_xyz_m"] = _r([v + u * (mz / 2 + cr[2] / 2) for v, u in zip([x, y, food_z], up)])
        slot["chocolate_layer"] = choco
        if by_placer:
            slot["axis_by_placer_xy"] = by_placer
        pslots.append(slot)
    for a, b_ in zip(slot_xy, slot_xy[1:]):
        check("flat_row_pitch", math.dist(a, b_) >= max(cr[0], my) + 0.01, f"pitch {math.dist(a, b_):.4f}")
    along_x = abs(pax[0]) > 0.5
    hx_ = max(cr[0], mx if along_x else my) / 2
    hy_ = max(cr[1], my if along_x else mx) / 2
    check("flat_food_on_flat_top", all(abs(x - bx) + hx_ <= flat[0] / 2 + 1e-9 and abs(y - by) + hy_ <= flat[1] / 2 + 1e-9
                                       for x, y in slot_xy), "every stack footprint on the flat top")
    if abs(pitch) < 1e-9:
        check("flat_plated_rod_clears_board", food_z - rod_r - top > 0.005,
              f"level rod underside {food_z - rod_r - top:.4f} m above the board top")
    out["plating_slots"] = pslots
    out["plating"] = dict(kind="plate", profile="flat_board", board_kind=fb["kind"], top_m=top, rim_m=0.0,
                          center_xy_m=[bx, by], x_m=_r([bx - outer[0] / 2, bx + outer[0] / 2]),
                          y_m=_r([by - outer[1] / 2, by + outer[1] / 2]), flat_top_xy_m=_r(flat),
                          footprint=dict(center_xy_m=[bx, by], size_xyz_m=_r([*outer, top])), rows=n, columns=1,
                          yaw_deg=fb_yaw, rod_axis_xy=pax, pitch_deg=pitch, support_geom="flat_board_floor",
                          box=dict(size_xyz_m=fb.get("size_xyz_m"), rgba=fb.get("rgba")))
    if F.get("discard_regions"):
        zones = {}
        hy_tab = float(cfg["layout"]["table_size_xy_m"][1]) / 2
        for side in ("human", "robot"):
            D_ = F["discard_regions"][side]
            ax_ = [float(v) for v in D_["rod_axis_xy"]]
            lanes_xy = [_r([float(v) for v in xy]) for xy in D_["lanes_xy_m"]]
            c_, s_ = [float(v) for v in D_["center_xy_m"]], [float(v) for v in D_["size_xy_m"]]
            check(f"flat_discard_{side}_axis", ax_ in ([1.0, 0.0], [0.0, 1.0]), f"discard rod axis {ax_} along X or Y")
            check(f"flat_discard_{side}_lanes_in_region", lanes_xy and all(
                abs(p[0] - c_[0]) <= s_[0] / 2 + 1e-9 and abs(p[1] - c_[1]) <= s_[1] / 2 + 1e-9 for p in lanes_xy),
                f"lanes {lanes_xy} inside the region {c_} +- {[v / 2 for v in s_]}")
            for a, b_ in zip(lanes_xy, lanes_xy[1:]):
                check(f"flat_discard_{side}_lane_pitch", math.dist(a, b_) >= my + 0.01, f"lane pitch {math.dist(a, b_):.4f}")
            ends = [[p[0] + k * ax_[0] * L / 2, p[1] + k * ax_[1] * L / 2] for p in lanes_xy for k in (-1, 1)]
            zone = dict(name=f"{side}_putdown_region", side=side, center_xy_m=_r(c_), size_xyz_m=_r([*s_, 0.0]),
                        visible=False, rod_axis_xy=ax_, lanes_xy_m=lanes_xy, lane_pitch_m=float(F["putdown_region"]["lane_pitch_m"])
                        if F.get("putdown_region") else 0.06, drop_xyz_m=_r([*lanes_xy[0], 0.03]),
                        rod_end_past_table_y_m=_r(max(0.0, max(abs(e[1]) for e in ends) - hy_tab)), decision="put-down")
            if ax_ == [0.0, 1.0]:
                xs_ = [p[0] for p in lanes_xy]
                check(f"flat_discard_{side}_one_lay_line", len({p[1] for p in lanes_xy}) == 1, "rods along Y share lay_y")
                zone.update(lanes_x_m=xs_, lane_order_x_m=xs_ if side == "human" else xs_[::-1], lay_y_m=lanes_xy[0][1])
            else:
                ys_ = [p[1] for p in lanes_xy]
                check(f"flat_discard_{side}_one_lay_line", len({p[0] for p in lanes_xy}) == 1, "rods along X share lay_x")
                zone.update(lanes_y_m=ys_, lay_x_m=lanes_xy[0][0])
            zones[side] = zone
        out["putdown_region"] = None
    elif F.get("putdown_region"):
        R_ = F["putdown_region"]
        bh, br = (out["skewer_boards"][0]["center_xyz_m"], out["skewer_boards"][1]["center_xyz_m"])
        bhx = float(board["size_xyz_m"][0]) / 2
        margin = float(R_["board_margin_m"])
        x0, x1 = float(bh[0]) + bhx + margin, float(br[0]) - bhx - margin
        cy_, sy_ = float(R_["center_y_m"]), float(R_["size_y_m"])
        region = dict(name="putdown_region", center_xy_m=_r([(x0 + x1) / 2, cy_]), size_xy_m=_r([x1 - x0, sy_]),
                      lane_pitch_m=float(R_["lane_pitch_m"]))
        lanes = putdown_lanes(region, my)
        check("flat_putdown_lanes", len(lanes) >= 4 and lanes[0] - my / 2 >= x0 and lanes[-1] + my / 2 <= x1,
              f"{len(lanes)} lanes {lanes} inside x [{x0:.4f}, {x1:.4f}]")
        plated_y = min(min(s["handle_end_xyz_m"][1], s["tip_xyz_m"][1]) for s in pslots)
        laid_y = [cy_ - L / 2, cy_ + L / 2]
        table_y0 = float(cfg["layout"]["table_center_xy_m"][1]) - float(cfg["layout"]["table_size_xy_m"][1]) / 2
        checks["flat_putdown_rods_clear"] = dict(
            ok=bool(plated_y - laid_y[1] > 0.02 and laid_y[0] - table_y0 > 0.02), enforced=False,
            detail=f"laid rod y {_r(laid_y)}, plated rods from y {plated_y:.4f}, table edge {table_y0:.4f}")
        base = dict(region, size_xyz_m=_r([x1 - x0, sy_, 0.0]), lanes_x_m=lanes, lay_y_m=cy_, visible=False)
        zones = {side: dict(base, side=side, lane_order_x_m=lanes if side == "human" else lanes[::-1],
                            drop_xyz_m=_r([(lanes if side == "human" else lanes[::-1])[0], cy_, 0.03]))
                 for side in ("human", "robot")}
        out["putdown_region"] = base
    else:
        P_ = F["putdown_zones"]
        zones = {side: dict(name=f"{side}_putdown_zone", side=side, center_xy_m=[float(v) for v in P_[side]],
                            size_xyz_m=[float(P_["size_xy_m"][0]), float(P_["size_xy_m"][1]), 0.0],
                            drop_xyz_m=_r([*P_[side], 0.03]), visible=True) for side in ("human", "robot")}
    out["putdown_zones"] = zones
    out["discard"] = dict(zones["human"], wall_m=0.0, note="flat: the human put-down region (per side near "
                          "the own board, or one region between the supply boards); see putdown_zones")
    out["flat"] = dict(contract=F["contract"], chocolate_enabled=choco, plate_yaw_deg=yaw,
                       rack_axis_xy=[ax, ay], plating_axis_xy=pax, flat_board_kind=fb["kind"],
                       lamp_light=cfg["layout"].get("lamp_light"),
                       cracker_inward_m=F["cracker_inward_m"])
    out["real_layout_contract"] = dict(F["contract"])
    out["task_id"] = "smores_flat"
    out["validation_status"] = f"{F['contract']['id']} layout; checked by native gates"


def _place_on_dishes(cfg, out, F, cr, ch, check):
    """Dish placement (the default ingredient arrangement of ``apply``)."""
    dish = real.values(cfg["real_objects"]["ingredient_dish"])
    n = out["counts"]["target"]
    out["ingredient_dishes"], retained = [], []
    r_in = float(F["cracker_rim_radius_m"]) - float(F["cracker_inward_m"]["v"])
    gap = float(F["chocolate_pinwheel_gap_m"])
    square = ch[0] + ch[1] + gap
    c0 = (-(square / 2 - ch[0] / 2), -(square / 2 - ch[1] / 2))
    choc_z = dish["floor_m"] + float(F["ingredient_spawn_clearance_m"]) + ch[2] / 2
    choc_mode = str(F.get("chocolate_arrangement", "pinwheel"))
    if choc_mode == "rim_cross":
        r_ch = float(F["cracker_rim_radius_m"]) - float(F["chocolate_rim_inward_m"]["v"])
        rim_z = float(dish["size_xyz_m"][2])
        check("flat_chocolate_rim_half_outside", abs(r_ch - float(F["cracker_rim_radius_m"])) < ch[0] / 4,
              f"chocolate centre {r_ch:.4f} m from the dish centre, rim line {float(F['cracker_rim_radius_m']):.4f}")
        check("flat_chocolate_rim_spawn_above_rim", float(F["chocolate_rim_spawn_z_m"]) - ch[2] / 2 > rim_z,
              f"spawn underside {float(F['chocolate_rim_spawn_z_m']) - ch[2] / 2:.4f} above rim {rim_z:.4f}")
    elif choc_mode == "pinwheel":
        check("flat_pinwheel_inside_flat", square / 2 <= dish["flat_size_xy_m"][0] / 2,
              f"pinwheel half {square / 2:.4f} <= dish flat half {dish['flat_size_xy_m'][0] / 2:.4f}")
    else:
        raise ValueError(f"chocolate_arrangement must be rim_cross or pinwheel, not {choc_mode!r}")
    for side in ("human", "robot"):
        srcs = [s for s in out["sources"] if s["source_side"] == side]
        crackers = [s for s in srcs if s["kind"] == "cracker"][:2 * n]
        chocolates = [s for s in srcs if s["kind"] == "chocolate"][:n]
        if len(crackers) < 2 * n or len(chocolates) < n:
            raise ValueError("ingredient inventory cannot hold 2N crackers and N chocolates per side")
        dishes = F["dishes"][side]
        cracker_dishes = sorted(k for k in dishes if k.startswith("cracker"))
        per = -(-2 * n // len(cracker_dishes))
        check(f"flat_{side}_rim_capacity", per <= 4, f"{per} crackers per dish (four rim sides)")
        for key in ("chocolate", *cracker_dishes):
            xy = [float(v) for v in dishes[key]]
            kind = "chocolate" if key == "chocolate" else "cracker"
            name = f"{side}_{key}_dish" if kind == "chocolate" else f"{side}_cracker_dish_{key.split('_')[1]}"
            out["ingredient_dishes"].append(dict(name=name, source_side=side, kind=kind, center_xyz_m=[*xy, 0.0],
                                                 size_xyz_m=dish["size_xyz_m"]))
            if kind == "chocolate" and choc_mode == "rim_cross":
                items = [(chocolates[k], _rot2(90 * k, r_ch, 0.0), 90.0 * k, float(F["chocolate_rim_spawn_z_m"]))
                         for k in range(len(chocolates))]
            elif kind == "chocolate":
                items = [(chocolates[k], _rot2(90 * k, *c0), 90.0 * k, choc_z) for k in range(len(chocolates))]
            else:
                j = cracker_dishes.index(key)
                items = [(c, _rot2(90 * k, r_in, 0.0), 0.0, float(F["cracker_spawn_z_m"]))
                         for k, c in enumerate(crackers[j * per:(j + 1) * per])]
            for k, (src, (dx, dy), yaw_deg, zz) in enumerate(items):
                src.update(source_container=name, stack_index=0, stack_layer=0, source_cell=k + 1,
                           source_stack_id=f"{name}_{k + 1:02d}", blocked_by_initial=[],
                           center_xyz_m=_r([xy[0] + dx, xy[1] + dy, zz]), quat_wxyz=_r(yaw_quat(yaw_deg)),
                           placement="dish_rim_cross" if kind == "cracker" or choc_mode == "rim_cross" else "dish_pinwheel")
                retained.append(src)
    reach = dict(cracker=r_in + cr[0] / 2, chocolate=(r_ch + ch[0] / 2) if choc_mode == "rim_cross" else dish["size_xyz_m"][0] / 2)
    min_gap = float(F.get("rim_items_min_gap_m", 0.002))
    for side in ("human", "robot"):
        ds = [(k, [float(v) for v in xy]) for k, xy in F["dishes"][side].items()]
        for i, (ka, a) in enumerate(ds):
            for kb, b_ in ds[i + 1:]:
                ra, rb = (reach["chocolate" if k == "chocolate" else "cracker"] for k in (ka, kb))
                dx, dy = abs(a[0] - b_[0]), abs(a[1] - b_[1])
                check(f"flat_{side}_{ka}_{kb}_rim_items_clear", max(dx, dy) - (ra + rb) >= min_gap,
                      f"dish centres {dx:.4f} / {dy:.4f} apart, facing rim items reach {ra:.4f} + {rb:.4f}")
    out["sources"] = retained
    out["ingredient_inventory_per_side"] = dict(cracker=2 * n, chocolate=n, spare_servings=0, decision="N per side")


def turn_plate(zbody, prefix, yaw_deg):
    """Generate the grill plate, both racks and the heat-zone site turned about the Grill (= head) axis."""
    turned = []
    for el in list(zbody.findall("geom")) + list(zbody.findall("site")):
        n = (el.get("name") or "").removeprefix(prefix)
        keys = PLATE_KEYS if el.tag == "geom" else SITE_KEYS
        if not any(k in n for k in keys):
            continue
        if el.get("fromto"):
            v = [float(t) for t in el.get("fromto").split()]
            el.set("fromto", _numbers([*_rot2(yaw_deg, v[0], v[1]), v[2], *_rot2(yaw_deg, v[3], v[4]), v[5]]))
        else:
            p = [float(t) for t in (el.get("pos") or "0 0 0").split()]
            el.set("pos", _numbers([*_rot2(yaw_deg, p[0], p[1]), p[2]]))
            q = [float(t) for t in (el.get("quat") or "1 0 0 0").split()]
            el.set("quat", _numbers(_qmul(yaw_quat(yaw_deg), q)))
        turned.append(n)
    return turned


def add_lamp_light(zbody, prefix, Z, light):
    """Visual only: warm downward spot light inside the lamp head; no shadow by default."""
    if not light or not light.get("enabled", False):
        return None
    attrs = dict(name=prefix + "grill_lamp_light", pos=_numbers([0.0, 0.0, float(Z["head_rim_z_m"]) - 0.004]),
                 dir="0 0 -1", directional="false", mode="fixed",
                 diffuse=_numbers(light["diffuse"]), ambient=_numbers(light.get("ambient", [0, 0, 0])),
                 specular=_numbers(light.get("specular", [0, 0, 0])), cutoff=str(float(light.get("cutoff_deg", 60))),
                 exponent=str(float(light.get("exponent", 2))),
                 attenuation=_numbers(light.get("attenuation", [1, 0, 0])),
                 castshadow="true" if light.get("castshadow", False) else "false")
    return ET.SubElement(zbody, "light", **attrs)


def add_flat_board(root, b, world, resolved, cfg, surface):
    Pl = resolved["plating"]
    x, y = Pl["center_xy_m"]
    if Pl["board_kind"] == "inverted_tray":
        params = real.values(cfg["real_objects"]["plating_tray"])
        top = float(params["size_xyz_m"][2])
        return real.add_shell(root, b, world, "flat_board", [x, y, surface + top], params, quat=[0.0, 1.0, 0.0, 0.0])
    size = Pl["box"]["size_xyz_m"]
    yaw = float(Pl.get("yaw_deg") or 0.0)
    body = b.body(world, "flat_board", [x, y, surface], quat=yaw_quat(yaw) if yaw else None)
    b.box(body, "flat_board_floor", [0, 0, size[2] / 2], size, tuple(Pl["box"]["rgba"] or (0.62, 0.45, 0.30, 1)))
    b.site(body, "flat_board_top", [0, 0, size[2]])
    return body


def add_putdown_zones(b, world, resolved, surface):
    """Tape outline on the worktop (massless, non-colliding, visual group 1). The put-down region between the
    supply boards is invisible (``visible: False``): nothing is added to the model; it lives in the resolved layout."""
    for zone in resolved["putdown_zones"].values():
        if not zone.get("visible", True):
            continue
        x, y = zone["center_xy_m"]
        sx, sy = zone["size_xyz_m"][:2]
        body = b.body(world, zone["name"], [x, y, surface])
        z = 0.0004
        for k, (p0, p1) in enumerate((((-sx / 2, -sy / 2), (sx / 2, -sy / 2)), ((sx / 2, -sy / 2), (sx / 2, sy / 2)),
                                       ((sx / 2, sy / 2), (-sx / 2, sy / 2)), ((-sx / 2, sy / 2), (-sx / 2, -sy / 2)))):
            b.geom(body, f"{zone['name']}_tape_{k}", "capsule", [0.004], color=(0.93, 0.62, 0.12, 1),
                   fromto=_numbers([*p0, z, *p1, z]), contype="0", conaffinity="0", mass="0", group="1")
        b.site(body, zone["name"] + "_center", [0, 0, 0.0])


def place_source_body(body, src):
    if src.get("quat_wxyz") is not None:
        body.set("quat", _numbers(src["quat_wxyz"]))
    return body
