"""Two MODEL persons at the fruit table, no robot: the Qwen H-H condition ``pair-qwen`` (the person-seat design).

Each person is exactly the H-R person of fruit_skewer/episode.py: a HybridPerson with a LiveFruitPolicy (the shared
QwenHuman, the same prompt, schema, skills and rules) on a seat of human/person_seat.py, and the other person as
his partner (PersonPartner). The world is the two-person scene of fruit_skewer.pair_run.PairWorld (person 1 in his turned view,
fruit_skewer.pair_mirror: in his names the partner's things are ``*_robot``, as the robot's are for the H-R person).

What differs from the rule pair (fruit_skewer.pair_run) because the persons are the H-R person, not the reference person:

- No fixed split. The rule pair gives each person half of the target skewers and half of the sticks. Here both persons
  choose freely among everything offered, as the H-R person and the robot do. Only the list of sticks a person is
  offered follows his side of the table (FRUIT_PAIR_QWEN_STICKS_A is person 0's; FRUIT_PAIR_QWEN_STICKS_B person 1's):
  a reach list, not a split (the lists overlap, and FRUIT_PERSON_STICKS_FALLBACK offers the others when none is left).
- The same rules toward each other as toward the robot: one SharedSpaceGuard over both (each path against the
  partner's body and path) pauses a person where he is; the no-deeper exception, the 1 s ask, the 15 s give-up, the
  retract relief (RetractRelief(partner_kind="person"), gap measured to the partner's body) and its forced retract
  after 5 s, the own-stall exit and the hold ladder are the H-R person's. The reference pair's own rules are off:
  the step-aside (SharedSpaceYield), RetryWhenClear and its give-up wording.
- Both persons are asked on the same state: the persons due in a tick are collected and asked through
  person_seat.decide_together (observe and decide for each, then the answers applied in seat order; a start is
  checked again by his engine at that moment and does not take the piece the other one's skill just chose).
- Talk: each speaks under his own label (person_0, person_1) and hears only the other.

Writes OUT/: episode.json (per person: human_blocked, human_own_stall, human_forced_retracts; ``mutual_stall``),
engine.jsonl (person 0's engine: the whole table), engine_b.jsonl, timeline.jsonl (both persons' decisions, ``seat``),
messages.json, human/person_<i>/ (prompts, inputs and answers), activity.json + states/.

Modes: talk and silent, latency-free only (a person's thinking is free in both).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "osmesa")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT)]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from scripts.run.fruit_skewer import pair_run as fpr  # noqa: E402
from scripts.run.fruit_skewer.pair_scene import half_turn  # noqa: E402
from scripts.run.fruit_skewer.episode import (  # noqa: E402
    DONE_HOLD_S,
    HUMAN_DECISIONS,
    NO_DIALOGUE,
    HybridPerson,
    seat_record,
)
from cooke.human.human_views import GRID_CELL, HumanViews  # noqa: E402

STICKS_A = [k.strip() for k in os.environ.get("FRUIT_PAIR_QWEN_STICKS_A", "").split(",") if k.strip()]
STICKS_B = [k.strip() for k in os.environ.get("FRUIT_PAIR_QWEN_STICKS_B", "").split(",") if k.strip()]
PROBE_SAME_STICKS = os.environ.get("HRC_CHECK_PAIR_STICKS") == "same"
PROBE_GUARD = os.environ.get("HRC_CHECK_PAIR_GUARD", "")
PROBE_DIAG = os.environ.get("HRC_CHECK_PAIR_DIAG", "")
HAND_BODIES = {"left": "l_hand_pitch", "right": "r_hand_pitch"}
SIDES = {"l": "left", "r": "right"}


def seat_seed(seed: int, index: int) -> int:
    """The sampling seed of the model person in seat ``index``: the episode's seed for seat 0, + 1000 per seat after
    it (the rule every task uses). With one seed the two persons, who read the same prompt, would sample alike."""
    return int(seed) + 1000 * int(index)


class SeatViews(HumanViews):
    """HumanViews for one of two persons: the same 2x2 grid (his head view, his two wrist cameras, the top view from
    his side) rendered in the real world's avatar model, where both people are dressed. ``own``: the (model, data) in
    which he is the canonical GR1 (person 1: his turned view); ``prefix``: his camera names in the real model."""

    def __init__(self, world, folder: Path, own, prefix: str = "", turned: bool = False):
        super().__init__(world, folder)
        self.own, self.prefix, self.turned = own, prefix, turned
        for side in ("left", "right"):
            self.model.camera(f"{prefix}eye_in_{side}_hand")

    def grid(self) -> np.ndarray:
        from cooke.human.scripted_human import human_eye_pose

        d = self._data()
        eye = human_eye_pose(*self.own).get("cam_human")
        if eye is not None:
            e, fwd = np.asarray(eye[0], float), np.asarray(eye[1], float)
            if self.turned:
                e, fwd = half_turn(e), fwd * np.array([-1.0, -1.0, 1.0])
            head = self._cam(d, e + fwd * 0.5, 0.5, math.degrees(math.atan2(fwd[1], fwd[0])),
                             math.degrees(math.asin(float(np.clip(fwd[2], -1, 1)))))  # fmt: skip
        else:
            head = np.zeros((GRID_CELL[1], GRID_CELL[0], 3), np.uint8)
        left = self._named(d, self.prefix + "eye_in_left_hand")
        right = self._named(d, self.prefix + "eye_in_right_hand")
        centre = np.array([0.62, 0.0, 0.0])
        top = self._cam(d, half_turn(centre) if self.turned else centre, 1.55, 0.0 if self.turned else 180.0, -89.0)
        return np.concatenate([np.concatenate([head, left], 1), np.concatenate([right, top], 1)], 0)


def partner_hands(model, data) -> dict:
    """{side: (position, velocity)} of the OTHER person's hands in this person's own model and frame (the other one's
    bodies carry the ``other__`` prefix there), measured as robot_observed measures the robot's grippers."""
    out = {}
    for side, name in HAND_BODIES.items():
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "other__" + name)
        if body < 0:
            continue
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        out[side] = (np.asarray(data.xpos[body], float).tolist(), np.asarray(velocity[3:], float).tolist())
    return out


def serve_diagnostics() -> dict:
    """Free check (HRC_CHECK_PAIR_DIAG=serve): record what each serve's lane search sees, per scene (person): the
    candidate spots and their clearance to the skewers lying over the plate, those skewers, every skewer's pose, and
    the reach probes that follow. Wraps transfer_plans.serve_candidates and grasp_search.ik_probe; changes no result."""
    from cooke.tasks.fruit_skewer import skills as fss
    from cooke.tasks.fruit_skewer import grasp_search
    from cooke.tasks.fruit_skewer import transfer_plans

    last: dict = {}
    candidates, probe = transfer_plans.serve_candidates, grasp_search.ik_probe

    def r(x, n=3):
        return np.round(np.asarray(x, float), n).tolist()

    def serve_candidates(scene, skewer, plate_xy, across, beside):
        out = candidates(scene, skewer, plate_xy, across, beside)
        need = 0.8 * float(os.environ.get("FRUIT_SERVE_LANE_SPACING_M", "0") or 0)
        lo, hi = scene.box(fss.PLATE)
        sticks = []
        for other in scene.skewers:
            c, axis, tip_end, back = scene.stick(other)
            over = bool(lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1] and c[2] < hi[2] + 0.04)
            sticks.append(dict(skewer=other, over_plate=over, centre=r(c), handle=r((c + axis * back)[:2]),
                               tip=r((c + axis * tip_end)[:2]), axis_z=round(float(axis[2]), 2), pieces=len(scene.on(other))))  # fmt: skip
        clear = [float(fss.lane_clearance(scene, skewer, xy)) for _, xy in out]
        last[id(scene)] = dict(
            skewer=skewer, beside=bool(beside), plate=[r(lo), r(hi)], plate_xy=r(plate_xy), across=r(across),
            base=r(scene.data.xpos[scene.model.body("base").id]), need=need, candidates=len(out),
            clear_enough=sum(c >= need for c in clear), best_clearance=round(max(clear, default=-1.0), 4),
            clear_spots=[(r(xy), round(c, 3)) for (_, xy), c in zip(out, clear) if c >= need][:12],
            sticks=[x for x in sticks if x["over_plate"] or abs(x["axis_z"]) < 0.5 or x["skewer"] == skewer], probes=[])  # fmt: skip
        return out

    def ik_probe(h, side, point_w, R_w, closure, *args, **kwargs):
        result = probe(h, side, point_w, R_w, closure, *args, **kwargs)
        record = last.get(id(getattr(h, "fruit_scene", None)))
        if record is not None and len(record["probes"]) < 60:
            record["probes"].append((r(point_w), round(float(result[0]), 4), round(float(result[1]), 1)))
        return result

    transfer_plans.serve_candidates, grasp_search.ik_probe = serve_candidates, ik_probe
    return last


class QwenPairWorld(fpr.PairWorld):
    """PairWorld whose two people are HybridPersons (the H-R person), with no split and the H-R rules between them."""

    def make_person(self, model, data, rule, specs, profile, plan, who):
        def log(text):
            self.log(f"{who} " + text)
            if PROBE_DIAG == "serve" and "ServeSkewer" in text and ("FAIL" in text or " OK" in text):
                self.log(f"{who} serve diagnostics: " + json.dumps(self.serve_seen.get(id(person.skills.scene)), default=str))

        if PROBE_DIAG == "serve" and "serve_seen" not in self.__dict__:
            self.serve_seen = serve_diagnostics()
        person = HybridPerson(model, data, rule, specs, profile, plan, log=log)
        person.t_origin = float(data.time)
        person._resume_at = float("inf")
        return person

    def _split(self, profile) -> None:
        self.split = self.shared_split = None

    def __init__(self, out: Path, profile: dict, plan: dict | None, log):
        super().__init__(out, profile, plan, log)
        self.due: list = []
        for person, partner in ((self.person_a, self.person_b), (self.person_b, self.person_a)):
            start = person.skills.start

            def start_free(task, person=person, partner=partner, start=start):
                if fpr.RESERVE:
                    pc = partner.skills.current
                    taken = set(partner.skills.human.attached) | ({pc["info"].get("item")} if pc is not None else set())
                    person.skills.scene.partner_reserved = {fpr.swap_name(n) for n in taken if n}
                return start(task)

            person.skills.start = start_free

    def _pair_check(self) -> None:
        """This tick's pause reason per person from the one guard over both, then the H-R person's own exceptions
        (fruit_skewer.person_space.Guard.check), where the H-R guard has them. No step-aside.

        The guard gives two kinds of hold. (1) His path would hit the partner's BODY as it is now: what the robot's
        body is for the H-R person. As there, a motion that comes no closer goes on (he can draw back), and the
        retract relief applies. (2) His path crosses the partner's prepared PATH, and the partner's was admitted
        first: the guard's "earlier path goes first" order, which the H-R guard never produces (it knows no robot
        path). That hold stays as it is: the later person waits where he is while the earlier one passes, as a person
        waits for a moving robot arm; only the retract relief of a given-up or finished job may let him withdraw.
        (Clearing kind 2 with the no-deeper test, which looks at the partner's body only, let both walk into the
        same place and stand still facing each other until the 15 s give-up: probe, 12.6 s.)"""
        if self.pair_guard is None:
            return
        g, now = self.pair_guard, float(self.d.time)
        try:
            paths = [self._pair_proposals(self.person_a, False), self._pair_proposals(self.person_b, True)]
            reasons = list(g.reasons(paths))
            for i, person in enumerate((self.person_a, self.person_b)):
                if not reasons[i] or not paths[i]:
                    continue
                space = person.skills.space
                body = (1 - i) in g.blockers[i] or PROBE_GUARD.startswith("all-reasons")
                relief_first = PROBE_GUARD == "all-reasons+relief" and space.given_up_cur is person.skills.current
                if body and not relief_first and not g.deepens(paths[i], actor=i):
                    reasons[i] = None
                elif space.retract_relief is not None:
                    reasons[i] = space.retract_step(now, reasons[i], paths[i])
        except ValueError as exc:
            self.pair_reasons = [None, None]
            self.__dict__.setdefault("pair_guard_errors", []).append(dict(t=round(now, 2), error=str(exc)[:200]))
            return
        self.pair_reasons, self.pair_paths = reasons, paths

    def _blocked_rule(self, who: str, person) -> None:
        return None

    def gap_test(self, i: int):
        """The retract relief's gap test of person ``i`` (fruit_skewer.person_space.Guard.gap_shrinks): whether a path brings
        him closer to the PARTNER's body and what the partner carries, on the one guard over both (the H-R person's
        test measures the robot's geoms)."""
        return lambda path: self.pair_guard.robot_gap_shrinks(path, actor=i, geoms=self.pair_guard._actor_geoms(1 - i))

    def tick(self) -> None:
        from cooke.human.person_seat import decide_together

        d = self.d
        hold_a, hold_b = {}, {}
        tick_dt = fpr.physics_steps_for_tick(self.control_tick, float(self.a.opt.timestep), self.dt) * float(self.a.opt.timestep)
        self._pair_check()
        due = []
        if self.person_a.pre(hold_a, tick_dt):
            self.person_a.decide(due)
        if self.person_b.engine.profile != self.person_a.engine.profile:
            import copy

            self.person_b.engine.profile = copy.deepcopy(self.person_a.engine.profile)
        self.mirror.pull(d)
        self._sync_rule()
        if self.person_b.pre(hold_b, tick_dt):
            self.person_b.decide(due)
        if due:
            self.due.append((round(float(d.time) - getattr(self, "t0", 0.0), 2), [seat.index for seat in due]))
            decide_together(due, float(d.time), {seat.index: "idle" for seat in due})
        self._pierces_from_b()
        self.mirror.push(d)
        for u, name in self.names_a.items():
            d.ctrl[u] = hold_a.get(name, self.home_ctrl[u])
        for u, name in self.names_b.items():
            if name in hold_b:
                v = hold_b[name]
                d.ctrl[u] = (2 * fpr.P_X - v if name == "gr1_mobile_x" else -v if name == "gr1_mobile_y"
                             else v + np.pi if name == "gr1_mobile_yaw" else v)  # fmt: skip
            else:
                d.ctrl[u] = self.home_ctrl[u]
        self._physics()


def person_views(w: QwenPairWorld, folder: Path) -> tuple[list, str]:
    """The two persons' camera input: the avatar render of the real world from each one's own cameras; when that
    cannot be built, each one's plain physics model (person 1's turned view). Returns the views and which it is."""
    try:
        from cooke.human.avatar_video import AvatarView

        world = SimpleNamespace(model=w.a, data=w.d, view=AvatarView(w.a, w.render_model), scene_opt=None)
        return [SeatViews(world, folder / "person_0" / "frames", (w.a, w.d)),
                SeatViews(world, folder / "person_1" / "frames", (w.b, w.mirror.db), "other__", True)], "avatar"  # fmt: skip
    except Exception as exc:  # noqa: BLE001  the run goes on with the plain bodies and says so
        w.log(f"person views: no avatar render ({type(exc).__name__}: {exc}); the plain physics models instead")
        worlds = [SimpleNamespace(model=w.a, data=w.d, view=None, scene_opt=None),
                  SimpleNamespace(model=w.b, data=w.mirror.db, view=None, scene_opt=None)]  # fmt: skip
        return [HumanViews(x, folder / f"person_{i}" / "frames") for i, x in enumerate(worlds)], "physics"


def run(args) -> dict:
    from cooke.runtime import shared_physics, talk_channel
    from cooke.evaluation import deadlock
    from cooke.evaluation.human_rules import with_no_assign
    from cooke.evaluation.own_stall import HoldLadder, OwnStallClock
    from cooke.evaluation.retract_rule import RetractRelief
    from cooke.human.person_seat import PERSON_NOUN, PersonPartner
    from cooke.tasks.fruit_skewer import seat as fruit_seat
    from cooke.tasks.fruit_skewer import score as fscore
    from cooke.tasks.fruit_skewer import live_person as shh
    from cooke.human import human_policy as hp
    from cooke.tasks.fruit_skewer.profile import resolve_profile
    from cooke.tasks.fruit_skewer.surprise import draw_surprise

    if not shh.ENABLED:
        raise SystemExit("pair-qwen needs the H-R person's flags (FRUIT_PERSON_HUMAN=live: the experiment's task.flags)")
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    profile, source = resolve_profile(args.seed, setup=args.task_setup)
    four = profile.get("setup") == "pattern4x4"
    plan = None if (args.no_surprise or four) else draw_surprise(args.seed)
    dialogue = args.talk == "on"
    shared = args.task_information == "public-recipe"
    lines = []
    clock = {"t0": 0.0, "w": None}

    def log(s):
        t = clock["w"].d.time - clock["t0"] if clock["w"] is not None else 0.0
        lines.append(f"t={t:6.1f}  {s}")
        print(lines[-1], flush=True)

    started = time.time()
    w = QwenPairWorld(folder, profile, plan, log)
    clock["w"], clock["t0"] = w, float(w.d.time)
    t0 = w.t0 = clock["t0"]
    channel = talk_channel.channel()
    channel.reset()
    channel.active = dialogue
    pair = (w.person_a, w.person_b)
    views, view_kind = person_views(w, folder / "human")
    pols = []
    for i, person in enumerate(pair):
        other = pair[1 - i]
        seat, label = person.seat, talk_channel.seat_label(i, 2)
        seat.index, seat.seats, seat.label = i, 2, label
        person.t_origin, person.human_decisions = t0, args.human_decisions
        space = getattr(person.skills, "space", None)
        model, data = person.skills.model, person.skills.data
        seat.partner = PersonPartner(
            talk_channel.seat_label(1 - i, 2), lambda model=model, data=data: partner_hands(model, data),
            holding=lambda other=other: {fpr.swap_name(n): SIDES.get(v[0], v[0]) for n, v in other.skills.human.attached.items()},
            geoms=lambda i=i: [int(g) for g in w.pair_guard._actor_geoms(1 - i)] if w.pair_guard is not None else [],
            stopped=lambda other=other: bool(other.finished), plain_name=shh.plain_name,
        )  # fmt: skip
        client = None
        if args.human_rehearsal:
            client = hp.RehearsalClient(dialogue)
        elif args.human_endpoint == "openrouter":
            client = hp.OpenRouterClient(args.human_model, "candidates", sorted(person.engine.feasible()), args.human_max_cost_usd,
                                         reasoning=args.human_reasoning, sampling=args.human_sampling,
                                         provider=args.human_provider, send_seed=args.human_send_seed,
                                         partner_noun=PERSON_NOUN)  # fmt: skip
        pol = shh.LiveFruitPolicy(person.engine, folder / "human" / f"person_{i}", args.qwen_url, world=None,
                                     seed=seat_seed(args.seed, i), run_seed=args.seed,
                                     client=client, max_new_tokens=args.human_max_tokens, sampling=args.human_sampling,
                                     family=four, t_origin=t0, seat=seat, executor=person.skills, shared_order=shared,
                                     robot_timing="freeze", partner_noun=PERSON_NOUN, actor_label=label)  # fmt: skip
        pol.views = views[i]
        pol.partner_caused = fruit_seat.partner_marks(seat.partner)
        if i == 1 and STICKS_B and not PROBE_SAME_STICKS:
            pol.sticks = list(STICKS_B)
        elif STICKS_A and (i == 0 or PROBE_SAME_STICKS):  # person 0 (and person 1 in the same-sticks probe)
            pol.sticks = list(STICKS_A)
        if not dialogue:
            pol.q.dialogue_enabled = False
            pol.q.prompt = pol.prompt = pol.prompt + "\n" + NO_DIALOGUE
        else:
            pol.q.prompt = pol.prompt = pol.prompt + shh.person_wording(with_no_assign("", True), PERSON_NOUN, label)
        (pol.out / "static_prompt.txt").write_text(pol.prompt)
        person.policy = person.talk_policy = pol
        person.own_stall = OwnStallClock()
        person.hold_ladder = HoldLadder(exits_before_release=2)
        person.skills.own_stall_enabled = True
        person.skills.human.serve_wait_reachable = True
        if space is not None:
            seat.retract = space.retract_relief = RetractRelief(partner_kind="person")
            space.gap_shrinks = w.gap_test(i)
        pols.append(pol)
    w.recorder = fpr.PairRecorder(w, folder)
    stall = deadlock.MutualStall(actors=[person.seat.label for person in pair])
    recorder = w.recorder

    def watch(world) -> None:
        recorder(world)
        rows = []
        for person in pair:
            running, space = person.skills.running(), getattr(person.skills, "space", None)
            paused = bool(space is not None and space.reason)
            rows.append(dict(stalled=deadlock.actor_stalled(moving=running and not paused, running=running, paused=paused,
                                                            finished=person.finished),
                             task=(person.skills.current or {}).get("task"), paused=paused, finished=person.finished))  # fmt: skip
        done = bool(((w.person_a.engine.state or {}).get("verdict") or {}).get("finished"))
        stall.update(float(world.d.time) - t0, [r["stalled"] for r in rows], not done,
                     [dict(task=r["task"], paused=r["paused"], finished=r["finished"]) for r in rows])  # fmt: skip

    w.recorder = watch
    for person in pair:
        person._resume_at = t0
    stop, unstable, done_since, done_verdict, physics_failure = "", None, None, None, None
    while not stop:
        try:
            w.tick()
        except fpr.PhysicsFailure as failure:
            unstable, physics_failure, stop = float(w.d.time), failure.record, failure.stop
            print(failure.record["message"], flush=True)
            break
        verdict = (w.person_a.engine.state or {}).get("verdict") or {}
        if not verdict.get("finished"):
            done_since = None
        elif done_since is None:
            done_since = (float(w.d.time), dict(verdict))
        if w.person_a.finished and w.person_b.finished:
            stop = "both persons finished" if verdict.get("finished") else (
                f"both persons stopped, task not done (0: {w.person_a.finish_reason}; 1: {w.person_b.finish_reason})")
        elif done_since is not None and w.d.time - done_since[0] >= args.success_hold_s:
            stop = "served"
            done_verdict = dict(t=round(done_since[0] - t0, 2), verdict=done_since[1])
        elif w.d.time - t0 > args.sim_cap_s:
            stop = f"sim cap {args.sim_cap_s:.0f} s"
        elif time.time() - started > args.wall_cap_min * 60:
            stop = f"wall cap {args.wall_cap_min} min"
    for _ in range(int(1.5 / w.dt)) if unstable is None else ():
        w.tick()
    end = float(w.d.time) if unstable is None else unstable
    activity = recorder.close(w, end, final_state=unstable is None)
    sa, sb = w.person_a.summary(), w.person_b.summary()

    def rel(rows):
        return [dict(r, t_start=round(r["t_start"] - t0, 2), t_end=round(r["t_end"] - t0, 2)) for r in rows]

    for name, person in (("engine.jsonl", w.person_a), ("engine_b.jsonl", w.person_b)):
        with open(folder / name, "w") as f:
            for row in person.engine_rows:
                f.write(json.dumps(dict(row, abs_t=row["t"], t=round(row["t"] - t0, 3)), default=float) + "\n")
    (folder / "messages.json").write_text(json.dumps(channel.log(t0), indent=1, default=str))
    with open(folder / "timeline.jsonl", "w") as f:
        rows = [dict(r, seat=i) for i, pol in enumerate(pols) for r in pol.rows]
        for row in sorted(rows, key=lambda r: (float(r["t"]), r["seat"])):
            f.write(json.dumps(dict(row, t=round(row["t"] - t0, 3)), default=str) + "\n")
    prog = w.person_a.progress(T=max(args.sim_cap_s, fscore.T_CAP))
    records = [seat_record(person, end) for person in pair]
    persons = {}
    for i, (person, pol, summary, record) in enumerate(zip(pair, pols, (sa, sb), records)):
        persons[person.seat.label] = dict(
            seat=i, skills=rel(summary["skills"]), decisions=summary["decisions"], passes=summary["skill_passes"],
            finish=summary["finish_reason"], qwen_decisions=len(pol.rows), qwen_calls=pol.calls,
            qwen_failed_calls=pol.failed_calls, sticks=getattr(pol, "sticks", None), seed=seat_seed(args.seed, i),
            **record)  # fmt: skip
    result = dict(
        task="fruit-skewer", condition="pair-qwen", seed=args.seed, n_people=2, profile=sa["profile"],
        profile_source=source, task_information=args.task_information,
        human_model=("stand-in (rehearsal)" if args.human_rehearsal else args.human_model) + " x 2",
        human_policy=[c.__name__ for c in type(pols[0].q).__mro__[:-1]], robot_model=None, timing="free",
        communication=dict(enabled=dialogue), stopped=stop,
        **({"physics_failure": physics_failure} if physics_failure is not None else {}),
        sim_s=round(end - t0, 1), wall_s=round(time.time() - started, 1), time_origin_s=t0, surprise_plan=plan,
        score=sa["score"], verdict=sa["verdict"], target_timeline=sa["target_timeline"], events=sa["events"],
        end_when_done=done_verdict,
        split=dict(note="none: both persons choose freely among the targets and the sticks offered to them (the "
                   "reference pair's fixed split is off); sticks = each person's offered list",
                   sticks={person.seat.label: getattr(pol, "sticks", None) for person, pol in zip(pair, pols)}),
        **({"task_setup": profile.get("task_setup", profile.get("setup")), "score_4x4": sa["score"]} if four else {}),
        persons=persons,
        human=dict(skills=sorted(rel(sa["skills"]) + rel(sb["skills"]), key=lambda r: r["t_start"]),
                   decisions=sum(len(p.rows) for p in pols), qwen_calls=sum(p.calls for p in pols),
                   qwen_failed_calls=sum(p.failed_calls for p in pols)),  # fmt: skip
        human_blocked={person.seat.label: r["human_blocked"] for person, r in zip(pair, records)},
        human_own_stall={person.seat.label: r.get("human_own_stall") for person, r in zip(pair, records)},
        human_forced_retracts={person.seat.label: r.get("human_forced_retracts") for person, r in zip(pair, records)},
        mutual_stall=stall.record(end - t0),
        decided_together=dict(rounds=len(w.due), both=sum(1 for _, who in w.due if len(who) == 2),
                              first=[dict(t=t, seats=who) for t, who in w.due[:20]]),  # fmt: skip
        person_views=view_kind,
        **({"probe": "; ".join(x for x in ("HRC_CHECK_PAIR_STICKS=same: both persons offered person 0's sticks"
                                           if PROBE_SAME_STICKS else "",
                                           f"HRC_CHECK_PAIR_GUARD={PROBE_GUARD}" if PROBE_GUARD else "") if x)}
           if PROBE_SAME_STICKS or PROBE_GUARD else {}),
        **({"pair_guard_errors": w.pair_guard_errors[:50]} if getattr(w, "pair_guard_errors", None) else {}),
        activity=activity, stance=w.info, physics_timestep_s=float(w.a.opt.timestep), control_period_s=w.dt,
        physics=shared_physics.record(w.a),
        progress=dict(A=prog["A"], T=prog["T"], V0=prog["V0"], points=prog["points"]), log=lines,
    )  # fmt: skip
    (folder / "episode.json").write_text(json.dumps(result, indent=1, default=str))
    fpr.partner_holds(folder)
    v = sa["verdict"]
    print(f"pair-qwen: {stop}; score {v['headline']:.2f} exact {v['exact_success']} served {v['served']}; person_0 "
          f"{sa['skill_passes']}, person_1 {sb['skill_passes']}; mutual stall longest "
          f"{result['mutual_stall']['longest_s']} s; sim {result['sim_s']} s, wall {result['wall_s']} s", flush=True)  # fmt: skip
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--task-information", choices=["private-recipe", "public-recipe"], default="public-recipe")
    ap.add_argument("--talk", choices=["on", "off"], default="on", help="the talk channel between the two persons")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8768/generate")
    ap.add_argument("--human-endpoint", choices=["local", "openrouter"], default="local")
    ap.add_argument("--human-model", default=None, help="openrouter: the model id")
    ap.add_argument("--human-reasoning", choices=["on", "off"], default=None)
    ap.add_argument("--human-max-tokens", type=int, default=400)
    ap.add_argument("--human-sampling", type=json.loads, default=None)
    ap.add_argument("--human-provider", type=json.loads, default=None)
    ap.add_argument("--human-rehearsal", action="store_true", help="a free stand-in answers for both persons")
    ap.add_argument("--human-send-seed", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--human-max-cost-usd", type=float, default=0.0, help="the spend cap of EACH person")
    ap.add_argument("--human-decisions", type=int, default=HUMAN_DECISIONS, help="the turn cap of each person")
    ap.add_argument("--success-hold-s", type=float, default=DONE_HOLD_S)
    ap.add_argument("--no-surprise", action="store_true")
    ap.add_argument("--task-setup", choices=["usual_plus_k", "pattern4x4", "types2x2"], default=None)
    ap.add_argument("--sim-cap-s", type=float, default=600.0)
    ap.add_argument("--wall-cap-min", type=float, default=300.0)
    ap.add_argument("--out", required=True)
    if (run(ap.parse_args()) or {}).get("physics_failure"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
