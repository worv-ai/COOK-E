"""The person's (GR1 human proxy) skill library for the fruit-skewer scene (configs/tasks/fruit-skewer/scene.yaml).

Design: the skewer is HELD IN ONE HAND while the other hand pushes the pieces on (bimanual). The
person (the state engine or a VLM) only chooses among these skills; the skills do the motion. Each skill reports an
honest result read from the tracked state, never a success it did not measure:

- ``PickSkewer_<k>``: the left hand takes the person's skewer k by the inner half of its handle and holds it level across
  in front of his body, the tip toward his right;
- ``SkewerPiece_<fruit>_<k>``: the free hand pinches one piece of ``fruit`` from its bowl from above (one stance, base
  still, the pinch chosen by clearance as canapeteam's bowl picks), turns it so its channel lies along the stick, lines it
  up with the tip by sighting (closed loop on the measured poses) and pushes it on. Success = the pierce rule
  (tasks/fruit_skewer/pierce.py) reports it on skewer k at the next place of the stack, and nothing else moved;
- ``TakeOffTop_<k>``: slide the piece nearest the tip off past the tip and put it on the person's board;
- ``ServeSkewer_<k>``: lay skewer k on the serving plate with all its pieces still on;
- ``HandSkewerToRobot_<k>`` / ``TakeSkewerFromRobot``: the sandwich hand-off rule: the person lets go only after the
  robot's jaw has held the skewer for HANDOVER_GRIP_S, and takes one only while the robot holds it out still in the
  hand-over area (brings it back if nobody takes it);
- ``PutPieceOnSaucer_<fruit>`` / ``TakePieceFromSaucer_<k>`` (piece hand-offs go through the
  hand-over saucer in the middle of the table, hand-to-jaw piece hand-offs are dropped): a free hand takes one piece
  from its bowl and lays it on the empty saucer; or, holding skewer k, the free hand takes the piece lying on the
  saucer and pushes it onto skewer k (the SkewerPiece motion with the saucer as the source).
  ``HandPieceToRobot_<fruit>`` / ``TakePieceFromRobot`` stay in the library only as a record (0/10, 3/7).

The body is the shared human (human_skills.HumanMotionController: the scripted GR1 in the natural style, small stance
steps, posture caps, either arm by placement, never thumb-down). The person keeps only the sandwich person's carry help: a
closed hand holds its item by the stand-in's kinematic weld. The pierce itself is the environment's pierce rule with
real contact: the held piece is pushed onto the held stick, the rule reads the contact force on the piece's plug and
the alignment, and only then opens the channel. Three differences from the sandwich carry, all only so that contacts
see a hand-held object (no help to the task): a carried item gets the hand's velocity instead of zero (pieces resting
on a carried stick are dragged by friction as the stick moves, not left behind); while held it is held up and as heavy as
a hand (HELD_MASS_SCALE; between the once-per-tick weld updates a free 4 g stick otherwise falls and yields with the
12 g piece on it); and the
hand never re-enables a pierced piece's plug (the hand's contact bits would otherwise restore it inside the stick).
"""

from __future__ import annotations

import time
from types import SimpleNamespace
import mujoco
import numpy as np
from cooke.tasks.fruit_skewer import retract as fruit_retract
from cooke.human import human_skills as sk

from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer.motion_settings import (
    ACTIVITY, ASSIST_APPROACH_IK, ASSIST_FOOT_SPACING, ASSIST_POSE, ASSIST_POSE_FALLBACK,
    ASSIST_REQUEST, ASSIST_THREAD_FINGERS, ASSIST_TIP_ORIENTATION, ATTACH, BOARD, PERSON_SKEWERS, FIXES,
    FRUITS, HANDOVER_UP_M, HANDOVER_XY, HELD_MASS_SCALE, HOLDER_HOVER_M, HOLDER_STANCE_LATERALS,
    HOLDER_STANCE_SEARCH, KINDS, LOCAL_FAILURES, NATURAL_PLAN, NEAR_LEAN_RANGE, PAD_ABOVE_M,
    PIECE_HANDOVER_UP_M, PLATE, PREFIX, PRE_AUDIT_FOOTPRINT, PUSH_YAW_RANGE, RELEASE_RAMP_TICKS,
    REST_ABOVE_M, REST_PROP_CLEAR_M, REST_STICK_CLEAR_M, ROBOT_SKEWERS, SAUCER_GAP_M, SERVE_CLEAR_M,
    SERVE_LANES_4_M, SERVE_LANES_M, SERVE_PACK_STEP_M, SERVE_STEP_SHIFT_M, SETTLED_SPEED_M_S,
    SHARED_SKEWERS, SKEWER_HAND, SKILL_RETRIES, STACK_GAP_M, STATION_LOCAL, STATION_POSE_DEFAULT,
    SUPERSEDED, SUPERSEDED_SETTLE_S, TABLE_PICK, THREAD_STATION, TRAPS, V2_PINCH_IN_SKEWER,
    WAIT_HOLDS, WALK_FAR_LEAN_MAX_DEG,
)
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer.grasp_search import (
    _Pose, actual_wrist, assisted_pose_scope, capture_insertion_wrists, carry_grasps_through_turn,
    choose_pinch, diverse_grasp_choices, fruit_pinch_axis, fruit_pinch_rotation, guarded_fruit_phase,
    held_level_ok, hold_above, hybrid_transit, insertion_wrist_preparation, let_go_seated,
    measured_pinch, natural_pose, neighbour_boxes, pace_scope, paired_alignment_targets,
    paired_tip_targets, park_vector, pinch_rotation, point_after_stance, pose_assistance_active,
    pre_audit_stance_rule, precise_thread_recovery, preview_shifted_transfer,
    preview_thread_tip_detour, probe_from, probe_rolled_thread_offsets, probe_thread_offsets,
    reach_assistance, release_required, robot_carried, rolled_thread_frame, segment_distance,
    select_clear_shift, set_grasp, stance_reach_distance, stance_relative_point, station_info,
    station_park, station_pose, station_push_ok, station_push_ok_any, station_turns, stiffen_arms,
    thread_lean_range, thread_position_offsets, thread_wrist_tolerance, tilt_between, tracked_target,
    walk_phases, walk_stance, wrap180, yaw_of, yaw_rotation,
)
from cooke.tasks.fruit_skewer.scene_queries import (
    FruitScene, graze_allowed_body, held_skewer, in_holder, kind_of, other, station_bowl_gap_m,
    stick_coord, stick_of,
)
from cooke.tasks.fruit_skewer.fruit_human import FruitHuman
from cooke.tasks.fruit_skewer import pick_plans
from cooke.tasks.fruit_skewer.pick_plans import (
    alignment_target, assisted_thread_fingers, check_pick_skewer, forced_stance_phases,
    fruit_transit_height, goto, holder_grasp_variants, holder_lean_reason, lift_off_rest,
    plan_pick_skewer, prepare_empty_return, ready_point, rest_point, seating_observation, settle,
    slot_centre, step_back_home, table_skewer_reason, thread_wrist_rotation, top_pick, turn_to_stick,
    wait, withdraw_steps,
)
from cooke.tasks.fruit_skewer.thread_plan import plan_skewer_piece
from cooke.tasks.fruit_skewer.transfer_plans import (
    board_spot, check_hand_piece, check_hand_skewer, check_put_on_saucer, check_serve,
    check_skewer_piece, check_take_off_top, check_take_piece, check_take_skewer, fallback_missed,
    in_handover_area, lane_clearance, lower_and_release, note_fallback_miss,
    plan_hand_piece_to_robot, plan_hand_skewer_to_robot, plan_put_on_saucer, plan_serve,
    plan_take_from_saucer, plan_take_off_top, plan_take_piece_from_robot,
    plan_take_skewer_from_robot, robot_offers, robot_xy_clearance, serve_hand_point, serve_lanes,
    still, update_offers,
)


def plan(task: str, scene: FruitScene, h) -> tuple[list[dict], dict]:
    if ATTACH:
        from cooke.tasks.fruit_skewer import person_attach

        planned = person_attach.plan(task, scene, h)
        if planned is not None:
            return planned
    kind, _, arg = task.partition("_")
    if kind == "PickSkewer":
        return plan_pick_skewer(scene, h, stick_of(scene, arg))
    if kind == "SkewerPiece":
        fruit, _, k = arg.rpartition("_")
        return plan_skewer_piece(scene, h, fruit, stick_of(scene, k))
    if kind == "TakeSkewerFromRobot":
        return plan_take_skewer_from_robot(scene, h, (f"skewer_robot_{arg}" if arg.isdigit() else arg) or None)
    if kind == "HandSkewerToRobot":
        return plan_hand_skewer_to_robot(scene, h, stick_of(scene, arg))
    if kind == "HandPieceToRobot":
        return plan_hand_piece_to_robot(scene, h, arg)
    if kind == "TakePieceFromRobot":
        return plan_take_piece_from_robot(scene, h, arg or None)
    if kind == "TakeOffTop":
        return plan_take_off_top(scene, h, stick_of(scene, arg))
    if kind == "ServeSkewer":
        return plan_serve(scene, h, stick_of(scene, arg))
    if kind == "PutPieceOnSaucer":
        return plan_put_on_saucer(scene, h, arg)
    if kind == "TakePieceFromSaucer":
        return plan_take_from_saucer(scene, h, stick_of(scene, arg))
    raise sk.SkillError(f"unknown task {task}")


def check(task: str, scene: FruitScene, info: dict, h, track: dict) -> tuple[bool, str]:
    kind = task.partition("_")[0]
    if kind == "PickSkewer":
        ok, text = pick_plans.check_pick_skewer(scene, h, info)
    elif kind in ("SkewerPiece", "TakePieceFromSaucer"):
        ok, text = check_skewer_piece(scene, h, info)
    elif kind == "PutPieceOnSaucer":
        ok, text = check_put_on_saucer(scene, h, info)
    elif kind == "TakeSkewerFromRobot":
        ok, text = check_take_skewer(scene, h, info)
    elif kind == "HandSkewerToRobot":
        ok, text = check_hand_skewer(scene, h, info)
    elif kind == "HandPieceToRobot":
        ok, text = check_hand_piece(scene, h, info)
    elif kind == "TakePieceFromRobot":
        ok, text = check_take_piece(scene, h, info)
    elif kind == "TakeOffTop":
        ok, text = check_take_off_top(scene, h, info)
    elif kind == "ServeSkewer":
        ok, text = check_serve(scene, h, info)
    else:
        return False, "no check"
    hits = track.get("knocked", [])
    if motion_settings.KNOCK_LOGGED:
        return ok, text + (f"; KNOCKED: {', '.join(hits)}" if hits else "; nothing else moved")
    return ok and not hits, text + (f"; KNOCKED: {', '.join(hits)}" if hits else "; nothing else moved")


def plan_with_assistance(task, scene, human):
    """Keep both existing planning passes before trying broader pose preferences."""
    human.assisted_pose_fallback = False

    def natural_failure(exc):
        return "no natural pinch" in str(exc) or "no pinch of a" in str(exc)

    def attempt():
        human.pose_relaxed = False
        try:
            with grasp_search._Pose(human), assisted_pose_scope(human):
                return plan(task, scene, human)
        except sk.SkillError as exc:
            if not motion_settings.POSE or not natural_failure(exc):
                raise
        human.pose_relaxed = True
        with grasp_search._Pose(human), assisted_pose_scope(human):
            phases, info = plan(task, scene, human)
        info["pose_relaxed"] = True
        return phases, info

    try:
        return attempt()
    except sk.SkillError as exc:
        if not motion_settings.ASSIST_POSE_FALLBACK or motion_settings.ASSIST_POSE or not natural_failure(exc):
            raise
    human.assisted_pose_fallback = True
    human.assisted_pose_fallback_attempts = getattr(human, "assisted_pose_fallback_attempts", 0) + 1
    try:
        phases, info = attempt()
    except Exception:
        human.assisted_pose_fallback = False
        raise
    info["assisted_pose_fallback"] = True
    return phases, info


class FruitAdapter:
    """Fruit's approved exceptions to the shared human, as CleanupAdapter's and SandwichAdapter's configure_human."""

    def configure_human(self, human):
        human.step_retries = sk.MAX_TRIES
        human.stance_holds = True
        human.retract_motion = fruit_retract.retract_frames


class FruitSkills:
    """Start one skill at a time on the GR1 and report how it ended (sk.HumanSkills' surface)."""

    def __init__(self, model, data, rule, specs: dict | None = None, controller=None, slowdown: float = 1.0):
        self.model, self.data = model, data
        self.scene = FruitScene(model, data, rule)
        items = [n for n in self.scene.items if n in self.scene.pieces or n in self.scene.skewers]
        self.human = FruitHuman(model, data, items, PLATE, rule=rule, specs=specs, slowdown=slowdown,
                                controller=controller)  # fmt: skip
        FruitAdapter().configure_human(self.human)
        self.human.robot_touched = self.scene.robot_touched
        self.human.fruit_scene = self.scene
        self.human.retry_skill = self._retry_current
        if ATTACH:
            from cooke.tasks.fruit_skewer import person_attach

            person_attach.install(self)
        self.current: dict | None = None
        self.results: list[dict] = []
        from cooke.tasks.fruit_skewer import person_yield

        self.yield_watch = person_yield.Watch(self) if person_yield.ENABLED else None
        from cooke.tasks.fruit_skewer import person_space

        self.space = person_space.Guard(self) if person_space.ENABLED else None
        from cooke.tasks.fruit_skewer.rules import mode as rules_mode

        self.rules = rules_mode()

    def running(self) -> bool:
        return self.current is not None

    def human_now(self) -> float:
        """The person's execution clock (scripted_human._clock_time), which stops while FRUIT_PERSON_SPACE_GUARD pauses him; his
        decisions are scheduled on it. Sim time when it has not started. (begin() at sim time after a 45.7 s guard
        pause left every later skill waiting 45.7 s between moves.)"""
        t = getattr(self.human, "_clock_time", None)
        return float(self.data.time) if t is None else float(t)

    def start(self, task: str) -> str | None:
        if self.current is not None:
            return f"{self.current['task']} is still running"
        self.human.pose_relaxed = False
        self.human.putting_down = False
        self.human.fruit_plan_diagnostics = []
        self.human.fruit_motion_diagnostics = []
        self.human.fruit_approach_restore = None
        self.human.fruit_planning = True
        self.human.fruit_plan_t0 = time.monotonic()
        try:
            if self.yield_watch is not None and task == "Yield":
                from cooke.tasks.fruit_skewer import person_yield

                phases, info = person_yield.plan(self, float(self.data.time))
            elif task == "PutDownHeld":
                from cooke.tasks.fruit_skewer import person_held_recover

                phases, info = person_held_recover.plan(self, float(self.data.time))
            elif task == "PutDownSkewer" and getattr(self, "own_stall_enabled", False):
                from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

                phases, info = fruit_own_stall.plan(self, float(self.data.time))
            elif task == "ReleaseSkewer" and getattr(self, "own_stall_enabled", False):
                from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

                phases, info = fruit_own_stall.plan_release(self, float(self.data.time))
            else:
                with pace_scope():
                    phases, info = plan_with_assistance(task, self.scene, self.human)
        except sk.SkillError as exc:
            return str(exc)
        finally:
            self.human.fruit_planning = False
        now = float(self.data.time)
        h = self.human
        grasp = info.get("item")
        h.allowed = {grasp} if grasp else None
        info["bystanders"] = sk.all_bystanders(self.scene, info.get("item"))  # type: ignore[arg-type]
        for n in info.get("moving", ()):
            info["bystanders"].pop(n, None)
        try:
            h.begin(phases, self.human_now())
        except sk.SkillError as exc:
            if not FIXES:
                raise
            return str(exc)
        self.current = dict(task=task, info=info, t_start=now, track={}, events0=len(self.scene.rule.events))
        if task == "Yield" and self.yield_watch is not None:
            self.current["track"]["recovery"] = [dict(t=round(now, 2), action="yield", touched=info.get("touched"))]
        return None

    def auto_yield(self, now: float) -> bool:
        """Opt-in (FRUIT_PERSON_YIELD=1): between skills, the robot pressing on him for fruit_skewer.person_yield.AFTER_S starts the
        automatic Yield (he moves the touched hand back, keeping what it holds). True: started."""
        if self.yield_watch is None or self.current is not None or not self.yield_watch.jammed(now):
            return False
        return self.start("Yield") is None

    def auto_put_down(self, now: float) -> bool:
        """Opt-in (FRUIT_PERSON_HELD_RECOVER=1): between skills, a fruit piece still in his hand (a put-down cut short by a
        second failure) starts the automatic PutDownHeld (onto his board). True: started."""
        from cooke.tasks.fruit_skewer import person_held_recover

        if not person_held_recover.due(self, now):
            return False
        return self.start(person_held_recover.TASK) is None

    def _retry_current(self, reason: str, now: float) -> bool:
        """Opt-in (FRUIT_PERSON_SKILL_RECOVERY=1, after the SkillRecovery.retry "reobserve and
        regrasp"): a local failure with his piece hand empty (unreachable, grasp rejected, no progress, did not hold,
        arrival timeout) re-plans the same skill once from the measured pose, inside the skill (the rule person and the
        Qwen person still see one result). A failure while he holds a piece goes to the put-down instead
        (FRUIT_PERSON_HELD_PUTDOWN). The first try's knocks stay recorded. True: the retry is queued."""
        h, cur = self.human, self.current
        if not motion_settings.SKILL_RECOVERY or cur is None or getattr(h, "putting_down", False):
            return False
        if cur.setdefault("retries", 0) >= SKILL_RETRIES or not any(t in reason for t in LOCAL_FAILURES):
            return False
        if any(not n.startswith("skewer_") for n in h.attached):
            return False
        if SUPERSEDED:
            if self._await_settling(cur, reason):
                return True
            gone = self._superseded(cur)
            if gone:
                cur["info"]["superseded"] = gone
                cur["track"].setdefault("recovery", []).append(dict(t=round(now, 2), reason=reason, action="superseded",
                                                                    why=gone))  # fmt: skip
                h.queue, h.frames, h.events = [], [], []
                h.failed = h.blocked_reason = None
                h.tries, h.state, h.next_ask = 0, "idle", now
                if h.t0 is not None:
                    h._result(now - h.t0, "recover skill: no longer needed", gone)
                return True
        try:
            done = self.rules == "python" and check(cur["task"], self.scene, cur["info"], h, dict(cur["track"]))[0]
        except Exception:  # noqa: BLE001 - an evaluation error never blocks the ordinary failure path
            done = False
        if done:
            cur["retries"] += 1
            cur["track"].setdefault("recovery", []).append(dict(t=round(now, 2), reason=reason,
                                                                action="return_empty_hands"))  # fmt: skip
            try:
                h.sync_pose()
            except (AttributeError, ValueError, RuntimeError, KeyError):
                pass
            h.queue, h.frames, h.events = let_go_seated(h), [], []
            h.failed = h.blocked_reason = None
            h.tries, h.state, h.next_ask = 0, "idle", now
            if h.t0 is not None:
                h._result(now - h.t0, "recover skill: task done, return the empty hand", reason)
            return True
        cur["retries"] += 1
        try:
            h.sync_pose()
        except (AttributeError, ValueError, RuntimeError, KeyError) as exc:
            cur["track"].setdefault("recovery", []).append(dict(t=round(now, 2), reason=reason, sync_failed=str(exc)))
            return False
        h.pose_relaxed = False
        h.fruit_approach_restore = None
        h.fruit_plan_t0 = time.monotonic()
        h.fruit_planning = True
        try:
            phases, info = plan_with_assistance(cur["task"], self.scene, h)
        except sk.SkillError as exc:
            cur["track"].setdefault("recovery", []).append(dict(t=round(now, 2), reason=reason, replan_failed=str(exc)))
            return False
        finally:
            h.fruit_planning = False
        info["bystanders"] = cur["info"]["bystanders"]
        cur["info"] = dict(cur["info"], **{k: v for k, v in info.items() if k != "bystanders"})
        cur["track"].setdefault("recovery", []).append(dict(t=round(now, 2), reason=reason, action="reobserve_and_retry"))
        h.allowed = {info["item"]} if info.get("item") else None
        h.queue, h.frames, h.events = phases, [], []
        h.failed = h.blocked_reason = None
        h.tries, h.state, h.next_ask = 0, "idle", now
        if h.t0 is not None:
            h._result(now - h.t0, "recover skill: re-plan from the measured pose", reason)
        return True

    def _superseded(self, cur) -> str:
        """FRUIT_PERSON_SUPERSEDED: why the partner's action made the running task obsolete ('' = still needed). The stick
        a PickSkewer is for is lifted by the robot's jaw or lies served on the plate; a SkewerPiece's fruit has no piece
        left anywhere he can take it from (its bowl, and the loose sources of FRUIT_PERSON_RECOVERY)."""
        from cooke.tasks.fruit_skewer import person_recovery as rec
        from cooke.tasks.fruit_skewer import state as fst

        sc, task = self.scene, cur["task"]
        kind, _, arg = task.partition("_")
        if kind == "PickSkewer":
            stick = cur["info"].get("item") or stick_of(sc, arg)
            if stick in robot_carried(sc):
                return f"the robot holds {stick} now"
            if sc.body(PLATE) >= 0 and fst.FruitSkewerState._skewer_on_plate(SimpleNamespace(scene=sc), stick):
                return f"{stick} already lies on the serving plate"
            return ""
        if kind == "SkewerPiece":
            fruit = cur["info"].get("kind") or arg.rpartition("_")[0]
            for name, k in sc.pieces.items():
                if k != fruit or sc.pierced_by(name) is not None or name in self.human.attached:
                    continue
                where = rec.surface(sc, name)
                if where == f"bowl:{fruit}" or (rec.ENABLED and rec.is_source(fruit, where)):
                    return ""
            return f"no {fruit} is left that you can take (the partner used the last one)"
        return ""

    def _await_settling(self, cur, reason: str) -> bool:
        """FRUIT_PERSON_SUPERSEDED: the piece he has just let go on the stick is still moving: wait (at most
        SUPERSEDED_SETTLE_S) for it to settle, then run the same retry decision again (done -> the empty hand returns;
        otherwise the ordinary re-plan). True: the wait is queued (once per skill)."""
        info, h, sc = cur["info"], self.human, self.scene
        if cur.get("settle_waited") or cur["task"].partition("_")[0] not in ("SkewerPiece", "TakePieceFromSaucer"):
            return False
        piece, stick = info.get("item"), info.get("skewer")
        if piece is None or piece in h.attached or sc.pierced_by(piece) != stick:
            return False

        def speed(_h=None):
            bodies = sk.sh._subtree(sc.model, sc.body(piece))
            return float(np.max(np.linalg.norm(sc.data.cvel[bodies, 3:], axis=1)))

        if speed() < SETTLED_SPEED_M_S:
            return False
        cur["settle_waited"] = True
        cur["track"].setdefault("recovery", []).append(dict(t=round(float(self.data.time), 2), reason=reason,
                                                            action="await_settling"))  # fmt: skip

        def resume(hh):
            if not self._retry_current(reason, self.human_now()):
                raise sk.SkillError(reason)

        h.queue = [dict(kind="hold", name="wait for the released piece to settle", activity="wait",
                        until=lambda hh: speed() < SETTLED_SPEED_M_S, timeout=SUPERSEDED_SETTLE_S),
                   dict(kind="call", name="recheck after settling", fn=resume)]  # fmt: skip
        h.frames, h.events = [], []
        h.failed = h.blocked_reason = None
        h.tries, h.state, h.next_ask = 0, "idle", self.human_now()
        return True

    def update(self, hold_joint_targets: dict, dt: float) -> dict | None:
        update_offers(self.scene, self.human)
        if self.space is not None:
            self.human.update(hold_joint_targets, paused=self.space.check(float(self.data.time)))
        else:
            self.human.update(hold_joint_targets)
        cur = self.current
        if self.yield_watch is not None:
            from cooke.tasks.fruit_skewer import person_yield

            now = float(self.data.time)
            self.yield_watch.update(now)
            if cur is not None and cur["task"] not in ("Yield", "PutDownHeld") and self.yield_watch.jammed(now):
                if self.space is not None and self.space.reason:
                    self.human._fail(self.human_now(), self.yield_watch.reason())
                else:
                    person_yield.end_wait_hold(self, now)
        if cur is None:
            return None
        bystanders = cur["info"]["bystanders"]
        for n in self.scene.robot_touched():
            for m_ in (n, *(self.scene.on(n) if n.startswith("skewer_") else ())):
                if m_ in bystanders and m_ not in cur["track"].get("knocked", ()):
                    bystanders.pop(m_, None)
                    cur["track"].setdefault("robot_moved", []).append(m_)
        for n in [n for n in bystanders if self.data.xpos[self.scene.body(n)][2] < -0.5]:
            bystanders.pop(n, None)
            cur["track"].setdefault("parked", []).append(n)
        if FIXES:
            for sw in self.scene.skewers:
                for p in self.scene.on(sw):
                    if p in bystanders:
                        bystanders[p] = (bystanders[p][0], sk._z_axis(self.scene, p))
        sk.track_bystanders(self.scene, bystanders, cur["track"])  # type: ignore[arg-type]
        events = self.scene.rule.events
        while cur.setdefault("seen", cur["events0"]) < len(events):
            e = dict(events[cur["seen"]])
            e["phase"] = f"{self.human.state}: {self.human.phase_name}"
            cur["track"].setdefault("events", []).append(e)
            cur["seen"] += 1
        if self.human.busy():
            if self.rules == "compare":
                from cooke.tasks.fruit_skewer import rules as fruit_skewer_rules

                fruit_skewer_rules.compare_success_tick(cur["task"], self.scene, cur["info"], self.human, cur["track"])
            return None
        if cur["task"] == "Yield" and self.yield_watch is not None:
            from cooke.tasks.fruit_skewer import person_yield

            ok, why = person_yield.check(self)
            hits = cur["track"].get("knocked", [])
            why += f"; KNOCKED: {', '.join(hits)}" if hits else "; nothing else moved"
        elif cur["task"] == "PutDownHeld":
            from cooke.tasks.fruit_skewer import person_held_recover

            ok, why = person_held_recover.check(self)
        elif cur["task"] == "PutDownSkewer" and getattr(self, "own_stall_enabled", False):
            from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

            ok, why = fruit_own_stall.check(self)
        elif cur["task"] == "ReleaseSkewer" and getattr(self, "own_stall_enabled", False):
            from cooke.tasks.fruit_skewer import own_stall as fruit_own_stall

            ok, why = fruit_own_stall.check(self)
        elif self.rules == "python":
            ok, why = check(cur["task"], self.scene, cur["info"], self.human, cur["track"])
        else:
            from cooke.tasks.fruit_skewer import rules as fruit_skewer_rules

            ok, why = fruit_skewer_rules.check(self.rules, cur["task"], self.scene, cur["info"], self.human,
                                               cur["track"])  # fmt: skip
        if self.human.failed:
            hits = cur["track"].get("knocked", [])
            ok, why = False, f"stopped: {self.human.failed}" + (f"; KNOCKED: {', '.join(hits)}" if hits else "")
        superseded = cur["info"].get("superseded")
        if superseded and not ok:
            hits = cur["track"].get("knocked", [])
            why = f"no longer needed: {superseded}" + (f"; KNOCKED: {', '.join(hits)}" if hits else "")
        row = dict(task=cur["task"], ok=bool(ok), result=why, t_start=round(cur["t_start"], 2),
                   t_end=round(float(self.data.time), 2), info={k: v for k, v in cur["info"].items()
                                                                 if k != "bystanders"},
                   track={k: (round(v, 4) if isinstance(v, float) else v) for k, v in cur["track"].items()})  # fmt: skip
        if ASSIST_REQUEST and not ok:
            help_ = reach_assistance(why, cur["info"], list(self.human.attached))
            if help_:
                row["assistance"] = help_
        if superseded and not ok:
            row.update(status="superseded", replan_required=True)
        row["pierce_events"] = list(self.scene.rule.events[cur["events0"] :])
        row["stage"] = {sw: self.scene.on(sw) for sw in self.scene.skewers if self.scene.on(sw)}
        self.results.append(row)
        self.human._restore_contacts(float(self.data.time))
        self.current = None
        self.human.grab_points.clear()
        self.human.group.clear()
        return row

    def activity(self) -> dict:
        """Opt-in (FRUIT_PERSON_ACTIVITY=1): the executor activity labels (human_skills
        TaskExecutor.activity), read from the executor only. Moving or gripping frames: active work; a hold:
        its ``activity`` label, else by name (waiting on the robot or a released item settling: wait; a hand settling
        onto its target, a short check or line-up pause: active work, as his settle holds); blocked, between moves or
        no task: wait. A put-down or in-skill retry is recovery (still counted as hands-on work). Returns the
        keyword arguments of episode_runtime.Recorder.activity after the actor and time."""
        h, cur = self.human, self.current or {}
        recovery = bool(getattr(h, "putting_down", False) or cur.get("track", {}).get("recovery"))
        phase, category, reason = h.phase_name, "unknown", "unclassified_executor_state"
        if not cur:
            category, reason = "wait", getattr(self, "idle_wait_reason", None) or "no_running_task"
        elif self.space is not None and self.space.reason:
            category, reason = "wait", "the robot is in the way of your move"
        elif h.blocked_reason:
            category, reason = "wait", h.blocked_reason
        elif h.state in ("moving", "gripping", "returning") and h.frames:
            category, reason = "active_work", None
        elif h.state == "idle" and h.queue and h.queue[0].get("kind") == "hold":
            ph = h.queue[0]
            label = WAIT_HOLDS.get(ph.get("name", ""))
            category = ph.get("activity") or ("wait" if label else "active_work")
            reason = ph.get("wait_reason") or label
        elif h.state == "idle":
            category, reason = "wait", "executor_between_moves"
        return dict(category=category, recovery=recovery and category == "active_work", task=cur.get("task"),
                    phase=phase, wait_reason=reason)

    def phase(self) -> str:
        if self.current is None:
            return "IDLE"
        return f"{self.human.state.upper()}: {self.human.phase_name}"
