"""Scripted coverage of every named bowl piece with the opt-in natural human.

Launch through the project detached runner. A case physically picks up its skewer,
then attempts each requested piece without resetting or repositioning objects.
The JSON distinguishes a retained insertion from a clean action and episode.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import signal
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FRUIT_PERSON_NATURAL_REACH", "1")
os.environ.setdefault("FRUIT_PERSON_THREAD_LOCAL", "1")
os.environ.setdefault("FRUIT_PERSON_GRASP_FIXES", "1")
os.environ.setdefault("FRUIT_PICK_FIRST_NATURAL", "1")
os.environ.setdefault("FRUIT_PLAN_DEADLINE_S", "20")

from cooke.utils.path_utils import link_or_copy  # noqa: E402
from scripts.run.fruit_skewer.skills_world import Recorder, World  # noqa: E402
from cooke.tasks.fruit_skewer import skills as fs  # noqa: E402
from scripts.run.fruit_skewer.actor_clearance import ActorClearance, internal_wrist_contact  # noqa: E402


SERVING_HALVES = {
    "a": ("strawberry", "grape_green", "grape_red", "banana"),
    "b": ("pineapple", "melon", "kiwi", "olive_green"),
}


def serving_piece_ids(half):
    """Complementary diagnostic stock, independent of benchmark recipe sampling."""
    return [f"{kind}_{index}" for kind in SERVING_HALVES[half] for index in range(1, 5)]


def serving_skewer_numbers():
    """Holder skewers used by a serving half, in order (opt-in FRUIT_SERVING_SKEWERS="3,4,5,6"; default 1-4)."""
    text = os.environ.get("FRUIT_SERVING_SKEWERS", "")
    numbers = [int(v) for v in text.split(",") if v.strip()] if text else [1, 2, 3, 4]
    if len(numbers) != 4 or len(set(numbers)) != 4 or not all(1 <= n <= 8 for n in numbers):
        raise ValueError("FRUIT_SERVING_SKEWERS needs four distinct holder skewers 1..8")
    return numbers


def final_serving_checks(scene, human, assignments):
    """Recheck every served stick after the final settle, including earlier sticks."""
    checks = {}
    for index in serving_skewer_numbers():
        stick = f"skewer_{index}"
        expected = assignments.get(stick, [])
        ok, message = fs.check_serve(scene, human, dict(item=stick, before=expected))
        pierced = all(scene.pierced_by(piece) == stick for piece in expected)
        checks[stick] = dict(ok=bool(ok and pierced and len(expected) == 4),
                             result=message, pieces=list(expected), all_physically_pierced=pierced)
    return checks


@contextmanager
def preserve_on_termination():
    """Let the existing interruption cleanup close videos on detached timeouts."""
    def terminate(signum, frame):
        raise KeyboardInterrupt("detached experiment termination")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def piece_outcomes(requested, rows, picked, retained):
    """Keep physical execution, clean actions and final retention separate."""
    outcomes = {}
    for piece in requested:
        action = next((r for r in rows if r.get("requested_piece") == piece), None)
        refusal = next((r for r in rows if not r.get("requested_piece")
                        and piece in r.get("candidate_pieces", []) and not r["ok"]), None)
        outcomes[piece] = dict(picked=piece in picked, retained=piece in retained,
                               clean_action=bool(action and action["ok"]),
                               executed=bool(action and action.get("t_start") is not None),
                               result=(action or refusal or {}).get("result", "not attempted"))
    return outcomes


PRACTICAL_DEPTH_MM = 3.0
PRACTICAL_CONTACT_RULE = (
    "practical_v1 (scripted person only): a piece is not clean for a disturbance (knocked or moved "
    "object), any contact with the robot (human or carried object), human/robot overlap, any human contact deeper "
    "than 3 mm, or the fruit not retained/pierced. Ignored below 3 mm: hand grazes of bowl rims and neighbouring "
    "pieces, same-hand anatomical pairs, the held skewer or its fruit brushing his own body, other shallow "
    "self/fixture contacts. Every raw contact row is kept; strict fields are unchanged.")


def practical_class(row, *, robot_geom_names=(), carried=()):
    """Classify one raw human contact row under the practical rule ("violation:..." or "ignored:...")."""
    if row.get("robot_contact") or row.get("obstacle") in robot_geom_names:
        return "violation:robot_contact"
    if float(row.get("depth_mm", 0.)) > PRACTICAL_DEPTH_MM:
        return "violation:deeper_than_3mm"
    if row.get("anatomical"):
        return "ignored:same_hand_anatomical"
    obstacle = str(row.get("obstacle", ""))
    if row.get("carried") or any(obstacle.startswith(f"{fs.PREFIX}{name}") for name in carried):
        return "ignored:held_skewer_or_fruit_brush"
    if row.get("hand_geom") and ("bowl" in obstacle or (row.get("object") and not str(row["object"]).startswith("skewer"))):
        return "ignored:hand_graze_bowl_or_piece"
    return "ignored:shallow_other"


def share_models(states: Path, shared: Path) -> None:
    """Replace this run's compiled .mjb files by hard links to byte-identical copies in ``shared``."""
    shared.mkdir(parents=True, exist_ok=True)
    for path in sorted(states.glob("*.mjb")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        keep = shared / f"{digest}.mjb"
        if not keep.exists():
            link_or_copy(path, keep)
        elif keep.stat().st_ino != path.stat().st_ino:
            temporary = path.with_suffix(".mjb.link")
            link_or_copy(keep, temporary)
            temporary.replace(path)


def clean_episode(completed, requested, retained, rows, collision_free, contacts, *, expected_rows=None):
    """Final retention after settling is required even if each action passed."""
    return bool(completed and set(retained) == set(requested)
                and len(rows) == (len(requested) + 1 if expected_rows is None else expected_rows)
                and all(row["ok"] for row in rows)
                and collision_free and not contacts)


def thread_observation(scene, human, info):
    """Read-only geometry for distinguishing alignment drift from stack sliding."""
    piece, stick = info.get("item"), info.get("skewer")
    if piece not in scene.pieces or stick not in scene.skewers:
        return None
    centre, axis, tip, _ = scene.stick(stick)
    point, channel = scene.plug_pose(piece)
    rel = point - centre
    axial = float(rel @ axis)
    held = fs.held_skewer(scene, human)
    grip = fs.measured_pinch(human, held[1]) if held and held[0] == stick else None
    grip_axial = None if grip is None else float((grip - centre) @ axis)
    return dict(
        piece=piece, skewer=stick, piece_world=point.tolist(), channel_world=channel.tolist(),
        stick_axis_world=axis.tolist(), tip_world=(centre + tip * axis).tolist(),
        lateral_mm=1000 * float(np.linalg.norm(rel - axial * axis)),
        axial_gap_mm=1000 * (axial - tip - scene.half_len(piece)),
        grip_world=None if grip is None else grip.tolist(),
        loaded=[dict(piece=name, axial_from_grip_mm=(None if grip_axial is None else
                     1000 * (float((scene.plug_pose(name)[0] - centre) @ axis) - grip_axial)))
                for name in scene.on(stick)],
    )


def run_case(kind: str, out: Path, pieces: list[str] | None, video: bool, seed: int, order: str = "planned", prefix: list[str] | None = None, serving_half: str | None = None):
    out.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), ROOT / "cooke/tasks/fruit_skewer/skills.py",
                    ROOT / "cooke/tasks/fruit_skewer/motion_settings.py",
                    ROOT / "cooke/tasks/fruit_skewer/scene_queries.py",
                    ROOT / "cooke/tasks/fruit_skewer/fruit_human.py",
                    ROOT / "cooke/tasks/fruit_skewer/grasp_search.py",
                    ROOT / "cooke/tasks/fruit_skewer/pick_plans.py",
                    ROOT / "cooke/tasks/fruit_skewer/thread_plan.py",
                    ROOT / "cooke/tasks/fruit_skewer/transfer_plans.py",
                    ROOT / "cooke/tasks/fruit_skewer/grasp_clearance.py",
                    ROOT / "cooke/tasks/fruit_skewer/person_assistance.py",
                    ROOT / "cooke/human/natural_human.py",
                    ROOT / "cooke/human/bowl_pinch.py",
                    ROOT / "cooke/human/human_retarget.py",
                    ROOT / "scripts/run/fruit_skewer/actor_clearance.py"]
    scenario = Path(os.environ["FRUIT_SCENARIO"])
    provenance = {"flags": {k: v for k, v in os.environ.items() if k.startswith("FRUIT_")},
                  "scenario_sha256": hashlib.sha256(scenario.read_bytes()).hexdigest(),
                  "jitter_seed": seed, "piece_order": order, "piece_prefix": prefix or [],
                  "serving_half": serving_half, "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                        for p in source_paths}}
    for p in source_paths:
        (out / p.name).write_bytes(p.read_bytes())
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    record_states = os.environ.get("FRUIT_RECORD_STATES") == "1"
    w = World(avatar=video or record_states)
    w.reset(jitter_seed=seed)
    state_rec = None
    if record_states:
        from cooke.runtime.episode_runtime import Recorder as StateRecorder

        state_rec = StateRecorder(out, w.model)
        render = w.view.model if getattr(w, "view", None) is not None else None
        state_rec.save_model(render if render is not None and render.nq == w.model.nq else None)
        shared = os.environ.get("FRUIT_STATES_SHARED_MODELS")
        if shared:
            share_models(out / "states", Path(shared))
        if os.environ.get("FRUIT_STATES_COMPRESS_MODELS") == "1":
            import subprocess

            for path in sorted((out / "states").glob("*.mjb")):
                subprocess.run(["zstd", "-q", "-3", "--rm", str(path)], check=True)
        state_rec.state(w.data)
        engine_rows = []
        engine_t0 = float(w.data.time)
        goal = list(SERVING_HALVES[serving_half]) if serving_half else [kind]
        (out / "episode.json").write_text(json.dumps(dict(
            human_model="scripted person" + (" · fixed station" if fs.THREAD_STATION else ""), n_people=1,
            condition="person alone (scripted coverage diagnostic)", serving_half=serving_half), indent=2) + "\n")
    sc, h = w.skills.scene, w.skills.human
    actor_clearance = ActorClearance(w.model)
    requested = serving_piece_ids(serving_half) if serving_half else pieces or sorted(sc.bowl_pieces(kind))
    assignments = {}
    prefix = prefix or []
    if len(set(prefix)) != len(prefix) or not set(prefix) <= set(requested):
        raise ValueError("prefix must contain distinct requested pieces")
    if any(n not in (sc.pieces if serving_half else sc.bowl_pieces(kind)) for n in requested):
        raise ValueError(f"requested pieces are not in the {kind} bowl: {requested}")
    rec = Recorder(w, out / "natural_pick_and_thread.mp4", f"{kind} | natural motion | normal speed") if video else None
    if rec:
        rec.cam = (1.25, 120.0, -25.0)
        w.recorder = rec
    rows, trace, disturbances = [], [], []
    last_plan_report = [0.]

    def planning_progress(**state):
        now = time.monotonic()
        if now - last_plan_report[0] >= 5.:
            (out / "progress.json").write_text(json.dumps(dict(
                sim_s=float(w.data.time), phase="PLANNING: " + state["stage"],
                completed=len(rows), planning=state, updated_wall_s=time.time())))
            last_plan_report[0] = now

    h.fruit_plan_progress = planning_progress
    picked, noted_knocks = set(), set()
    contacts = {}
    torso_contacts = {}
    unintended_contacts = {}
    raw_unintended_contacts = {}
    anatomical_contacts = {}
    action_contacts = set()
    action_practical = {}
    robot_object_contacts = {}
    robot_geoms = set(map(int, getattr(actor_clearance, "robot", ())))
    diagnosed_grasps = set()
    object_geoms = {int(g): n for n in sc.items for g in sc.geoms(n)}
    hand_geoms = {int(g): side for side in "lr" for g in h.hand_geoms[side]}
    geom_names = {g: (w.model.geom(g).name or w.model.body(int(w.model.geom_bodyid[g])).name or str(g))
                  for g in range(w.model.ngeom)}
    torso_geoms = {g for g in range(w.model.ngeom)
                   if (w.model.body(int(w.model.geom_bodyid[g])).name or "").startswith("torso_")
                   or w.model.body(int(w.model.geom_bodyid[g])).name == "base"}
    human_geoms = set(map(int, actor_clearance.human))

    def connected(a, b):
        """Adjacent anatomical links can overlap at their shared joint."""
        ba, bb = int(w.model.geom_bodyid[a]), int(w.model.geom_bodyid[b])
        for _ in range(3):
            if ba == bb:
                return True
            ba = int(w.model.body_parentid[ba])
        ba, bb = int(w.model.geom_bodyid[a]), int(w.model.geom_bodyid[b])
        for _ in range(3):
            if ba == bb:
                return True
            bb = int(w.model.body_parentid[bb])
        return False
    last_flush = [0.0]
    started = time.monotonic()
    completed = False

    def snapshot():
        intended_sticks = ({piece: stick for stick, stack in assignments.items() for piece in stack}
                           if serving_half else {piece: "skewer_3" for piece in requested})
        inserted = [n for n in requested if n in intended_sticks
                    and sc.pierced_by(n) == intended_sticks[n] and n in sc.on(intended_sticks[n])]
        serving_checks = final_serving_checks(sc, h, assignments) if serving_half else {}
        support = getattr(h, "axial_support", None)
        guide = getattr(h, "tip_guide", None)
        result = dict(human_assistance=dict(pose=fs.ASSIST_POSE,
                      pose_fallback=fs.ASSIST_POSE_FALLBACK,
                      approach_ik=fs.ASSIST_APPROACH_IK,
                      foot_spacing=fs.ASSIST_FOOT_SPACING,
                      pose_fallback_attempts=getattr(h, "assisted_pose_fallback_attempts", 0),
                      tip_orientation=fs.ASSIST_TIP_ORIENTATION,
                      thread_fingers=fs.ASSIST_THREAD_FINGERS,
                      tip_guide=None if guide is None else guide.report(),
                      axial=None if support is None else support.report()),
                      kind=kind, completed=completed, requested=requested, rows=rows, retained=inserted, picked=sorted(picked),
                      piece_outcomes=piece_outcomes(requested, rows, picked, inserted),
                      disturbances=disturbances, hand_contacts=list(contacts.values()),
                      torso_contacts=list(torso_contacts.values()),
                      unintended_contacts=list(unintended_contacts.values()),
                      raw_unintended_contacts=list(raw_unintended_contacts.values()),
                      anatomical_contacts=list(anatomical_contacts.values()),
                      strict_contact_free=not unintended_contacts,
                      robot_object_contacts=list(robot_object_contacts.values()),
                      human_robot_clearance=actor_clearance.result(),
                      clean_pieces=[r["requested_piece"] for r in rows if r.get("requested_piece") and r["ok"]],
                      all_retained=len(inserted) == len(requested),
                      clean_episode=(clean_episode(completed, requested, inserted, rows,
                                                  actor_clearance.result()["collision_free"], unintended_contacts,
                                                  expected_rows=24 if serving_half else None)
                                     and (not serving_half or all(c["ok"] for c in serving_checks.values()))),
                      sim_s=round(float(w.data.time), 2), wall_s=round(time.monotonic() - started, 1))
        practical_rows = list(raw_unintended_contacts.values())
        classes = {}
        for contact_row in practical_rows:
            verdict = practical_class(contact_row)
            contact_row["practical"] = verdict
            classes[verdict] = classes.get(verdict, 0) + 1
        for rrow in robot_object_contacts.values():
            classes["violation:robot_contact"] = classes.get("violation:robot_contact", 0) + 1
        practical_pieces = [r["requested_piece"] for r in rows if r.get("requested_piece") and r.get("practical_ok")
                            and r["requested_piece"] in inserted]
        result.update(
            practical_contact_rule=dict(name="practical_v1", depth_threshold_mm=PRACTICAL_DEPTH_MM,
                                        text=PRACTICAL_CONTACT_RULE),
            practical_contacts=classes,
            practical_clean_pieces=practical_pieces,
            clean_practical=bool(
                completed and set(inserted) == set(requested)
                and len(rows) == (24 if serving_half else len(requested) + 1)
                and all(r.get("practical_ok") for r in rows)
                and actor_clearance.result()["collision_free"] and not robot_object_contacts
                and not disturbances
                and (not serving_half or all(c["ok"] for c in serving_checks.values()))),
            thread_station=fs.station_info() if fs.THREAD_STATION and fs.NATURAL_PLAN else None,
            contact_overrides=getattr(w, "contact_overrides", None) or None)
        if serving_half:
            result.update(serving_half=serving_half, serving_checks=serving_checks, serving_skewers=serving_skewer_numbers(),
                          serving_gate=os.environ.get("FRUIT_SERVING_GATE", "strict"),
                          assignments={stick: list(stack) for stick, stack in assignments.items()},
                          validation_scope="diagnostic four mixed-fruit skewers; not benchmark recipe success")
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    def watch(world):
        actor_clearance.update(world.data, world.skills.phase())
        if state_rec is not None:
            state_rec.state(world.data)
            state_rec.activity("human", world.data.time, "active_work" if world.skills.running() else "wait",
                               task=(world.skills.current or {}).get("task"))
            if not engine_rows or world.data.time - engine_t0 - engine_rows[-1]["t"] >= .5:
                held_now = fs.held_skewer(sc, h)
                plate_lo, plate_hi = sc.box(fs.PLATE)
                sticks = {}
                for k in (serving_skewer_numbers() if serving_half else [3]):
                    stick = f"skewer_{k}"
                    centre = sc.stick(stick)[0]
                    where = ("held_person" if held_now and held_now[0] == stick else
                             "plate" if (plate_lo[0] < centre[0] < plate_hi[0] and plate_lo[1] < centre[1] < plate_hi[1])
                             else "holder" if fs.in_holder(sc, stick) else "table")
                    sticks[stick] = dict(where=where, stack=[sc.pieces[n] for n in sc.on(stick)])
                engine_rows.append(dict(t=round(float(world.data.time) - engine_t0, 2), skewers=sticks,
                                        target=dict(skewers=[goal] * (4 if serving_half else 1)), verdict={}))
        picked.update(n for n in requested if n in h.attached)
        current = world.skills.current
        knocks = set(current.get("track", {}).get("knocked", [])) if current else set()
        new = knocks - noted_knocks
        if new:
            disturbances.append(dict(t=float(world.data.time), phase=world.skills.phase(), objects=sorted(new)))
            noted_knocks.update(new)
            print("DISTURBED", disturbances[-1], flush=True)
        carried_now = [None]
        for contact in world.data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if contact.dist < -.0001 and (a in human_geoms or b in human_geoms):
                ga, gb = (a, b) if a in human_geoms else (b, a)
                phase = world.skills.phase()
                target = (current or {}).get("info", {}).get("item")
                intended = set(h.attached) | ({target} if target else set())
                same_hand = ga in hand_geoms and gb in hand_geoms and hand_geoms[ga] == hand_geoms[gb]
                adjacent = gb in human_geoms and connected(ga, gb)
                manipulated = ga in hand_geoms and object_geoms.get(gb) in intended
                resting = (ga in hand_geoms and "rest the hand on the table" in phase
                           and gb not in human_geoms and gb not in object_geoms
                           and any(word in geom_names[gb].lower() for word in ("table", "counter", "worktop")))
                body_name = w.model.body(int(w.model.geom_bodyid[ga])).name or ""
                supporting = (any(word in body_name for word in ("foot", "toe"))
                              and gb not in human_geoms and gb not in object_geoms
                              and any(word in geom_names[gb].lower() for word in ("floor", "ground")))
                if not (same_hand or adjacent or manipulated or resting or supporting):
                    key = (geom_names[ga], geom_names[gb], phase)
                    row = raw_unintended_contacts.setdefault(key, dict(human=key[0], obstacle=key[1], phase=phase,
                        first_s=float(world.data.time), depth_mm=0.))
                    depth = round(-float(contact.dist) * 1000, 3)
                    row["depth_mm"] = max(row["depth_mm"], depth)
                    row["robot_contact"] = row.get("robot_contact", False) or gb in robot_geoms
                    row["hand_geom"] = ga in hand_geoms
                    row["object"] = object_geoms.get(gb)
                    if carried_now[0] is None:
                        held_now = fs.held_skewer(sc, h)
                        carried_now[0] = set(h.attached) | ({held_now[0], *sc.on(held_now[0])} if held_now else set())
                    row["carried"] = row.get("carried", False) or object_geoms.get(gb) in carried_now[0]
                    row["anatomical"] = bool(internal_wrist_contact(world.model, ga, gb))
                    seen = action_practical.setdefault(key, dict(row, depth_mm=0.))
                    seen.update(robot_contact=row["robot_contact"], carried=row["carried"],
                                depth_mm=max(seen["depth_mm"], depth))
                    if internal_wrist_contact(world.model, ga, gb):
                        anatomical_contacts[key] = row
                    else:
                        unintended_contacts[key] = row
                        action_contacts.add(key)
                        side = hand_geoms.get(ga)
                        diagnostic_key = (target, side)
                        if (side and target in sc.pieces and diagnostic_key not in diagnosed_grasps
                                and side in h.natural.index_pinches):
                            from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

                            diagnosed_grasps.add(diagnostic_key)
                            pinch = h.natural.index_pinches[side]
                            closure = float(h.body.closure[side])
                            expected = pinch.joints(closure)
                            actual = [float(world.data.qpos[world.model.joint(pinch.prefix + n).qposadr[0]])
                                      for n in pinch.names]
                            row["grasp_diagnostic"] = dict(
                                closure=closure, finger_names=pinch.names,
                                expected_fingers=expected.tolist(), actual_fingers=actual,
                                measured_pinch_world=fs.measured_pinch(h, side).tolist(),
                                measured_wrist_rotation_world=fs.actual_wrist(h, side).tolist(),
                                commanded_wrist_rotation_world=h.frame.world_rotation(h.body.hand_rotation(side)).tolist(),
                                ideal_fingers_at_measured_wrist_gap_mm=1000 * PinchClearance(sc, h, side).gap(
                                    target, fs.measured_pinch(h, side), fs.actual_wrist(h, side), closure))
            if contact.dist < -.0001 and ((a in robot_geoms) != (b in robot_geoms)):
                other_geom = b if a in robot_geoms else a
                if other_geom in object_geoms:
                    rkey = (object_geoms[other_geom], geom_names[a if a in robot_geoms else b], world.skills.phase())
                    rrow = robot_object_contacts.setdefault(rkey, dict(object=rkey[0], robot=rkey[1], phase=rkey[2],
                                                                       first_s=float(world.data.time), depth_mm=0.))
                    rrow["depth_mm"] = max(rrow["depth_mm"], round(-float(contact.dist) * 1000, 3))
                    action_practical.setdefault(("robot-object",) + rkey, dict(
                        human=rkey[0], obstacle=rkey[1], phase=rkey[2], robot_contact=True, depth_mm=rrow["depth_mm"]))
            if contact.dist < -.0001 and ((a in torso_geoms) != (b in torso_geoms)):
                torso, obstacle = (a, b) if a in torso_geoms else (b, a)
                key = (geom_names[torso], geom_names[obstacle], world.skills.phase())
                row = torso_contacts.setdefault(key, dict(torso=key[0], obstacle=key[1], phase=key[2],
                                                          first_s=float(world.data.time), depth_mm=0.0))
                row["depth_mm"] = max(row["depth_mm"], round(-float(contact.dist) * 1000, 2))
            if b in hand_geoms:
                a, b = b, a
            if a in object_geoms and b not in object_geoms:
                a, b = b, a
            if b in object_geoms and contact.dist < -0.0001 and (a in hand_geoms or "arm" in geom_names[a] or "hand" in geom_names[a] or object_geoms.get(a) in requested):
                obj, side, phase = object_geoms[b], hand_geoms.get(a, geom_names[a]), world.skills.phase()
                key = (obj, side, phase)
                row = contacts.setdefault(key, dict(object=obj, hand=side, phase=phase,
                                                    first_s=float(world.data.time), depth_mm=0.0))
                row["depth_mm"] = max(row["depth_mm"], round(-float(contact.dist) * 1000, 2))
        if not trace or world.data.time - trace[-1]["t"] >= 0.099:
            joints = ["torso_waist_yaw", "torso_waist_pitch", "torso_waist_roll"]
            current_info = (world.skills.current or {}).get("info", {})
            trace.append(dict(t=float(world.data.time), phase=world.skills.phase(),
                              thread=thread_observation(sc, h, current_info),
                              waist={n: float(world.data.qpos[world.model.joint(n).qposadr[0]]) for n in joints},
                              feet={s: dict(position=world.data.xpos[world.model.body(f"{s}_foot_roll").id].tolist(),
                                            rotation=world.data.xmat[world.model.body(f"{s}_foot_roll").id].tolist())
                                    for s in "lr"},
                              commanded_pinch_world={s: h.frame.world_point(h.body.pinch(s)).tolist() for s in "lr"},
                              measured_pinch_world={s: fs.measured_pinch(h, s).tolist() for s in "lr"},
                              measured_wrist_rotation_world={s: fs.actual_wrist(h, s).tolist() for s in "lr"},
                              commanded_wrist_rotation_world={s: h.frame.world_rotation(h.body.hand_rotation(s)).tolist()
                                                              for s in "lr"},
                              desired_wrist_rotation_world={s: h.frame.world_rotation(grasp[0]).tolist()
                                                            for s, grasp in h.natural.bowl_grasps.items()},
                              base_world=world.data.xpos[world.model.body("base").id].tolist()))
        if time.monotonic() - last_flush[0] > 10:
            (out / "progress.json").write_text(json.dumps(dict(sim_s=float(world.data.time),
                                                              phase=world.skills.phase(), completed=len(rows),
                                                              active_piece=(world.skills.current or {}).get("info", {}).get("item"))))
            last_flush[0] = time.monotonic()

    w.watch = watch

    def checked_skill(name, **kwargs):
        actor_clearance.action_min_gap = actor_clearance.margin
        action_contacts.clear()
        action_practical.clear()
        row = w.run_skill(name, **kwargs)
        row["plan_diagnostics"] = list(getattr(h, "fruit_plan_diagnostics", []))
        row["motion_diagnostics"] = list(getattr(h, "fruit_motion_diagnostics", []))
        row["object_checks_ok"] = row["ok"]
        row["human_robot_min_gap_mm"] = actor_clearance.action_min_gap * 1000
        if actor_clearance.action_min_gap < 0.:
            row["ok"] = False
            row["result"] += f"; human/robot overlap {-actor_clearance.action_min_gap * 1000:.3f} mm"
        row["unintended_contact_count"] = len(action_contacts)
        if action_contacts:
            row["ok"] = False
            row["result"] += f"; unintended contact in {len(action_contacts)} geometry/phase pairs"
        violations = []
        for contact_row in action_practical.values():
            verdict = practical_class(contact_row)
            if verdict.startswith("violation"):
                violations.append(dict(verdict=verdict, **{k: contact_row.get(k) for k in
                                                           ("human", "obstacle", "phase", "depth_mm")}))
        if actor_clearance.action_min_gap < 0.:
            violations.append(dict(verdict="violation:human_robot_overlap",
                                   depth_mm=round(-actor_clearance.action_min_gap * 1000, 3)))
        row["practical_violations"] = violations
        row["practical_ok"] = bool(row["object_checks_ok"] and not violations)
        return row

    practical_gate = os.environ.get("FRUIT_SERVING_GATE", "strict") == "practical"

    def serving_passed(row):
        """A serving episode stops at the first failed action: strict by default; with FRUIT_SERVING_GATE=practical
        (scripted person) only a practical failure stops it. Both verdicts stay recorded."""
        return bool(row.get("practical_ok") if practical_gate else row["ok"])

    def run_serving_half():
        remaining = set(requested)
        for slot, index in enumerate(serving_skewer_numbers(), 1):
            stick = f"skewer_{index}"
            row = checked_skill(f"PickSkewer_{index}", max_s=180, max_wall_s=360)
            rows.append(row)
            print(row["task"], row["ok"], row["result"], flush=True)
            snapshot()
            if not serving_passed(row):
                return
            assignments[stick] = []
            for fruit_kind in SERVING_HALVES[serving_half]:
                available = {piece for piece in remaining if piece.rpartition("_")[0] == fruit_kind}
                if rec:
                    rec.title = f"Serving {serving_half}: skewer {slot}/4, {fruit_kind} | 16-piece diagnostic"
                original = sc.bowl_pieces
                sc.bowl_pieces = lambda k, original=original, available=available: [n for n in original(k) if n in available]
                try:
                    row = checked_skill(f"SkewerPiece_{fruit_kind}_{index}", max_s=240, max_wall_s=360)
                finally:
                    sc.bowl_pieces = original
                selected = row.get("info", {}).get("item")
                if selected is not None and selected not in available:
                    raise AssertionError("serving planner selected a different piece")
                row.update(requested_piece=selected, candidate_pieces=sorted(available), target_skewer=stick)
                if selected is not None:
                    remaining.remove(selected)
                    assignments[stick].append(selected)
                rows.append(row)
                print(selected or sorted(available), row["ok"], row["result"], flush=True)
                snapshot()
                if not serving_passed(row) or getattr(w, "unstable", False):
                    return
                for _ in range(int(.5 / w.dt)):
                    w.tick()
            row = checked_skill(f"ServeSkewer_{index}", max_s=240, max_wall_s=360)
            rows.append(row)
            print(row["task"], row["ok"], row["result"], flush=True)
            snapshot()
            if not serving_passed(row) or getattr(w, "unstable", False):
                return

    try:
        if serving_half:
            run_serving_half()
            if rec:
                rec.status = (f"Serving {serving_half}: {len(rows)}/24 actions; "
                              + ("all recorded actions passed" if all(row["ok"] for row in rows)
                                 else "stopped after a failed action"))
            for _ in range(int(1.0 / w.dt)):
                w.tick()
            completed = True
            return snapshot()
        rows.append(checked_skill("PickSkewer_3", max_s=180, max_wall_s=360))
        print("PickSkewer_3", rows[-1]["ok"], rows[-1]["result"], flush=True)
        snapshot()
        attempted = set()
        for piece in requested:
            if rec:
                rec.title = f"{kind}: piece {len(attempted) + 1}/{len(requested)} | natural motion | normal speed"
            original = sc.bowl_pieces
            available = ({prefix[len(attempted)]} if len(attempted) < len(prefix)
                         else {piece} if order == "listed" else set(requested) - attempted)
            sc.bowl_pieces = lambda k, original=original, available=available: [n for n in original(k) if n in available]
            try:
                row = checked_skill(f"SkewerPiece_{kind}_3", max_s=240, max_wall_s=360)
            finally:
                sc.bowl_pieces = original
            selected = row.get("info", {}).get("item")
            if selected is not None and selected not in available:
                raise AssertionError("planner selected a different piece")
            row["requested_piece"] = selected or (piece if order == "listed" else None)
            row["candidate_pieces"] = sorted(available)
            if selected is not None or order == "listed":
                attempted.add(selected or piece)
            failed_while_holding_fruit = not row["ok"] and any(n in h.attached for n in sc.pieces)
            if failed_while_holding_fruit:
                row["coverage_stop_reason"] = "failed action still holds fruit; a new pickup would not start from a valid free hand"
            rows.append(row)
            print(selected or sorted(available), row["ok"], row["result"], flush=True)
            snapshot()
            if ((selected is None and order == "planned") or getattr(w, "unstable", False)
                    or failed_while_holding_fruit):
                break
            for _ in range(int(0.5 / w.dt)):
                w.tick()
        if rec:
            rec.status = "Finished: " + "; ".join(f"{r.get('requested_piece', 'skewer')}: {'PASS' if r['ok'] else 'FAIL'}"
                                                 for r in rows)
        for _ in range(int(1.0 / w.dt)):
            w.tick()
        completed = True
    finally:
        if rec:
            rec.close()
        if state_rec is not None:
            state_rec.state(w.data, force=True)
            state_rec.close(float(w.data.time))
            (out / "engine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in engine_rows))
        (out / "trace.json").write_text(json.dumps(trace))
        snapshot()
    return snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--kind", choices=fs.KINDS)
    mode.add_argument("--serving-half", choices=SERVING_HALVES,
                      help="diagnostic 4x4 serving episode; halves a+b cover all32 IDs")
    parser.add_argument("--pieces", help="comma-separated exact names; default: every piece in this bowl")
    parser.add_argument("--prefix", help="known successful first choices, then plan the remaining pieces normally")
    parser.add_argument("--order", choices=("planned", "listed"), default="planned",
                        help="choose an accessible remaining piece first, or force the listed order")
    parser.add_argument("--seed", type=int, default=1006, help="jitter seed matching the approved pickup")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.serving_half and (args.pieces or args.prefix or args.order != "planned"):
        parser.error("serving halves own their piece coverage; pieces/prefix/order overrides are unsupported")
    with preserve_on_termination():
        run_case(args.kind or f"serving-{args.serving_half}", args.out,
                 args.pieces.split(",") if args.pieces else None, not args.no_video, args.seed,
                 args.order, args.prefix.split(",") if args.prefix else None, args.serving_half)


if __name__ == "__main__":
    main()
