"""Two engine fruit people at one table, no robot: the fruit pair reference for S.

The scene is fruit_skewer.pair_scene.build (the robot rig replaced by a second GR1 across the table; his board, holder and
skewers laid out like the first person's, turned). Each person is the fruit autopilot (FruitSkewerPerson: our skills, walk +
fixes + natural pose, the RulePerson policy knowing her order). Person B runs in his own view of the world
(fruit_skewer.pair_mirror.Mirror), so the fruit skills run unchanged for both.

Work split: her target skewers are divided between them (skewer 1 -> person A, skewer 2 -> person B, ...: each RulePerson is
told the other's skewers are taken); each picks, threads and serves his own. The mid-task surprise runs in person A's
engine; her (changed) order reaches person B at once (they talk across the table).

Writes OUT/: episode.json, engine.jsonl (person A's engine: the whole table), engine_b.jsonl, activity.json + states/
(episode_runtime.Recorder, actors "0" and "1"), stance.json.

    PYTHONPATH=.:scripts/run FRUIT_SCENARIO=configs/tasks/fruit-skewer/scene.yaml \\
        python scripts/run/fruit_skewer/pair_run.py --seed 7 --out OUT
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT)]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from scripts.run.fruit_skewer.pair_mirror import Mirror  # noqa: E402
from scripts.run.fruit_skewer.pair_scene import OWN, P_X, build  # noqa: E402
from cooke.runtime import shared_physics  # noqa: E402
from cooke.runtime.physics_guard import PhysicsFailure, PhysicsGuard  # noqa: E402

SCENARIO = ROOT / os.environ.get("FRUIT_SCENARIO", "configs/tasks/fruit-skewer/scene.yaml")
RESERVE = os.environ.get("FRUIT_PAIR_RESERVE") == "1"
WAIST_STIFFNESS, ARM_STIFFNESS = 8.0, 4.0
HONEST_STOP = os.environ.get("FRUIT_PAIR_HONEST_STOP", "1") != "0"
TAKEOVER = os.environ.get("FRUIT_PAIR_TAKEOVER") == "1"
TAKEOVER_MAX = 1


def take_over(w, t: float) -> dict | None:
    """The first person with free hands takes over every target not yet satisfied on the plate (FRUIT_PAIR_TAKEOVER)."""
    eng = w.person_a.engine
    per = (eng.score() or {}).get("per_target") or []
    left = {i for i, row in enumerate(per) if not row.get("ok")}
    if not left:
        return None
    for name, person in (("A", w.person_a), ("B", w.person_b)):
        state = person.engine.state or {}
        if any(s.get("where") == "held_person" for s in (state.get("skewers") or {}).values()):
            continue
        pol = person.policy
        pol.used.difference_update(left)
        pol.gave_up.difference_update(left)
        pol.fails.clear()
        person.finished, person.finish_reason = False, ""
        person.log(f"GR1 person: takes over target skewer(s) {sorted(left)} (opt-in FRUIT_PAIR_TAKEOVER)")
        return dict(t=round(t, 2), person=name, targets=sorted(left))
    return None


def swap_name(n: str) -> str:
    for a_tok, b_tok in OWN:
        if a_tok in n:
            return n.replace(a_tok, b_tok)
        if b_tok in n:
            return n.replace(b_tok, a_tok)
    return n


def physics_steps_for_tick(tick, physics_dt, control_dt=0.01):
    """Distribute whole physics steps without rounding away control time (as upstream)."""
    return math.ceil((tick + 1) * control_dt / physics_dt - 1e-9) - math.ceil(tick * control_dt / physics_dt - 1e-9)


class PairWorld:
    def __init__(self, out: Path, profile: dict, plan: dict | None, log):
        from cooke.kitchen.fixture_functions import FixtureFunctions
        from cooke.human.gr1_mobile_base import stiffen_waist
        from cooke.robot.kitchen_dual_arm import CONTROL_DT
        from cooke.tasks.fruit_skewer.skills import stiffen_arms
        from cooke.tasks.fruit_skewer.pierce import PierceRule
        from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos

        self.log = log
        a, b, d0, self.info, self.render_model = build(SCENARIO, out / "scene", render=True)
        shared_physics.apply(b, shared_physics.apply(a))
        self.a, self.b = a, b
        self.d = d0
        for m in (a, b):
            stiffen_waist(m, WAIST_STIFFNESS)
            stiffen_arms(m, ARM_STIFFNESS)
        self.act_a = [u for u in range(a.nu) if a.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_JOINT
                      and not a.joint(int(a.actuator_trnid[u, 0])).name.startswith("other__")]  # fmt: skip
        self.act_b = [u for u in range(b.nu) if b.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_JOINT
                      and not b.joint(int(b.actuator_trnid[u, 0])).name.startswith("other__")]  # fmt: skip
        a.actuator_gainprm[self.act_b] = b.actuator_gainprm[self.act_b]
        a.actuator_biasprm[self.act_b] = b.actuator_biasprm[self.act_b]
        self.names_a = {u: a.joint(int(a.actuator_trnid[u, 0])).name for u in self.act_a}
        self.names_b = {u: b.joint(int(b.actuator_trnid[u, 0])).name for u in self.act_b}
        self.dt = CONTROL_DT
        self.control_tick = 0
        d = self.d
        d.ctrl[:] = calc_mujoco_ctrl_from_qpos(a, d.qpos)
        self.home_ctrl = d.ctrl.copy()
        mujoco.mj_forward(a, d)
        self.rule = PierceRule.from_model(a, d)
        self.rule.reset()
        self.fixtures = FixtureFunctions.from_model(a, d)
        self.recorder = None
        for _ in range(int(0.5 / self.dt)):
            self._physics()
        self.mirror = Mirror(a, b)
        self.mirror.pull(d)
        self.rule_b = PierceRule.from_model(b, self.mirror.db)
        specs = yaml.safe_load(SCENARIO.read_text())["objects"]
        specs_b = {swap_name(k): v for k, v in specs.items()}
        self.person_a = self.make_person(a, d, self.rule, specs, profile, plan, "A")
        self.person_b = self.make_person(b, self.mirror.db, self.rule_b, specs_b, profile, None, "B")
        for person, m in ((self.person_a, a), (self.person_b, b)):
            h = person.skills.human
            h.leg_names = [n for n in h.leg_names if not n.startswith("other__")]
            h.leg_adr = np.array([m.joint(n).qposadr[0] for n in h.leg_names], int)
            h.hold_legs = h.data.qpos[h.leg_adr].copy()
        self._pair_space_guard()
        self._partner_moves(self.person_a, self.person_b)
        self._partner_moves(self.person_b, self.person_a)
        self.contact_policy = None
        if os.environ.get("FRUIT_PERSON_CONTACT_POLICY") == "1":
            from cooke.human.contact_rules import ContactPolicy

            self.contact_policy = ContactPolicy(a, (b,))
            self.contact_policy.bind("A", self.person_a.skills.human)
            self.contact_policy.bind("B", self.person_b.skills.human)
        self._split(profile)
        self._partner_view(self.person_a, self.person_b)
        self._partner_view(self.person_b, self.person_a)
        self.person_a.update({})
        self._sync_rule()
        self.person_b.update({})
        self.mirror.push(d)

    def make_person(self, model, data, rule, specs, profile, plan, who: str):
        """One person of the pair (the two-person Qwen host, fruit_skewer.pair_qwen, makes the H-R person here)."""
        from cooke.tasks.fruit_skewer.scripted_person import FruitSkewerPerson

        return FruitSkewerPerson(model, data, rule, specs, profile, plan, log=lambda s: self.log(f"{who} " + s))

    def _split(self, profile) -> None:
        """The rule pair's fixed split of the target skewers and of the shared sticks (fruit_skewer.pair_qwen: none)."""
        n = len(profile.get("skewers") or [])
        self.split = dict(A=[i for i in range(n) if i % 2 == 0], B=[i for i in range(n) if i % 2 == 1])
        self.person_a.policy.used |= set(self.split["B"])
        self.person_b.policy.used |= set(self.split["A"])
        sc = self.person_a.skills.scene
        shared = [n for n in sc.skewers if n.startswith("skewer_") and n[7:].isdigit()]
        self.shared_split = None
        if shared:
            def lean_x(n):
                centre, axis, tip_end, back = sc.stick(n)
                return float((centre + axis * back)[0] - (centre + axis * tip_end)[0])

            ranked = sorted(shared, key=lambda n: (-round(lean_x(n), 3), n))
            mine_a, mine_b = sorted(ranked[: len(ranked) // 2]), sorted(ranked[len(ranked) // 2:])
            if os.environ.get("FRUIT_PAIR_STICKS"):
                parts = dict(x.split("=", 1) for x in os.environ["FRUIT_PAIR_STICKS"].split(";"))
                mine_a, mine_b = parts["A"].split(","), parts["B"].split(",")
                rest = [n for n in shared if n not in mine_a and n not in mine_b]
                self.person_a.policy.bad_sticks |= set(rest)
                self.person_b.policy.bad_sticks |= set(rest)
            self.person_a.policy.bad_sticks |= set(mine_b)
            self.person_b.policy.bad_sticks |= set(mine_a)
            self.shared_split = dict(A=mine_a, B=mine_b)

    @staticmethod
    def _partner_view(person, partner) -> None:
        """Live: this person's engine sees what the partner holds (his skewer and the piece in his hand) as
        held by the partner ("held_robot": the other side's hand), not lying on the table (before, only the recorded
        rows were fixed afterwards, partner_holds). The engine's own robot-contact test is kept."""
        eng = person.engine
        own = eng._robot_holds

        def holds(name, touched):
            return own(name, touched) or name in {swap_name(n) for n in partner.skills.human.attached}

        eng._robot_holds = holds

    @staticmethod
    def _partner_moves(person, partner) -> None:
        """What the partner moves is his move, not this person's knock: before each of this person's skill ticks, his
        bystanders lose the partner's skewers, holder and board (*_robot* in this person's names), the pieces on his
        skewers and the item the partner's skill is taking (smoke 3: both PickSkewer_1 failed as "KNOCKED" the other's skewer, which the
        other had just picked up; pair run 1: A's SkewerPiece "KNOCKED: holder_robot", which B's serve had brushed).
        Only the bystander check: FruitScene.robot_touched (offers, masses, the engine's
        robot hold) is left alone."""
        update = person.skills.update

        def guarded(hold, dt):
            if RESERVE:
                pc_ = partner.skills.current
                taken = set(partner.skills.human.attached) | ({pc_["info"].get("item")} if pc_ is not None else set())
                person.skills.scene.partner_reserved = {swap_name(n) for n in taken if n}
            cur = person.skills.current
            if cur is not None:
                by = cur["info"]["bystanders"]
                names = {n for n in by if n.startswith(("skewer_robot", "holder_robot", "board_robot"))}
                for n in [n for n in names if n.startswith("skewer_")]:
                    names |= set(person.skills.scene.on(n))
                for n in list(partner.skills.human.attached):
                    mine = swap_name(n)
                    names.add(mine)
                    if mine in person.skills.scene.skewers:
                        names |= set(person.skills.scene.on(mine))
                pc = partner.skills.current
                if pc is not None:
                    names |= {swap_name(n) for n in (pc["info"].get("item"), *pc["info"].get("moving", ())) if n}
                for n in names:
                    if n in by and n not in cur["track"].get("knocked", ()):
                        by.pop(n)
                        cur["track"].setdefault("partner_moved", []).append(n)
            return update(hold, dt)

        person.skills.update = guarded

    def _pair_space_guard(self) -> None:
        """The two people share pair_run's motion guard and step-aside (blocked_rule: two people resolve a jam
        the same way on every task). SharedSpaceGuard over both people checks each person's prepared path against the
        partner's body and against the partner's prepared path (the path admitted first goes on, the other waits where
        he is); SharedSpaceYield moves one person back along his own recent poses when both are held, or when one is held
        by a partner who is not working, and brings him back once the partner has moved on. Each person's
        fruit_skewer.person_space.Guard takes its pause from here (pair_reason), so his execution clock, give-up and record are
        the ones every task uses. The motions are the people's own (measured poses replayed backwards).

        Pair seed 9 at 0.5 ms without a partner guard: both right hands reached into neighbouring bowls at
        once, pressed together for 1.8 s and pushed the pineapple bowl 73 mm; both grasps were rejected and the bowl was
        then out of B's reach. Two one-person guards each saw only the partner's current body: with B
        slowed 2x their hands met in the middle, stopped 3.7 mm apart and both stayed paused (B 1700 s). One guard
        without the step-aside: both went for the pineapple bowl at the start of seed 7, the later one
        paused short of it and the first one's path then ended in his hand: both paused, two jobs given up."""
        from cooke.tasks.fruit_skewer import person_space
        from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

        self.pair_guard, self.pair_reasons = None, [None, None]
        if self.person_a.skills.space is None or self.person_b.skills.space is None:
            return
        self.pair_guard = SharedSpaceGuard(self.a, self.d, [self.person_a.human, self.person_b.human], other_geoms=[],
                                           margin=person_space.MARGIN_M, bind_interactions=False)  # fmt: skip
        self.pair_yield = SharedSpaceYield(self.pair_guard)
        self.pair_controls = [{}, {}]
        self.pair_targets: dict = {}
        self.pair_events: list[dict] = []
        self.pair_moved = [False, False]
        from cooke.evaluation.blocked_rule import RetryWhenClear

        self.pair_retry = [RetryWhenClear(), RetryWhenClear()]
        self.pair_paths = [[], []]
        for i, person in enumerate((self.person_a, self.person_b)):
            person.skills.space.pair_reason = lambda i=i: self.pair_reasons[i]
            start = person.skills.start

            def start_here(task, i=i, person=person, start=start):
                self._pair_sync(i, person)
                return start(task)

            person.skills.start = start_here

    def _pair_sync(self, i: int, person) -> None:
        """A person the step-aside moved plans his next motion from his measured pose (Fruit's sync_pose), not from the
        pose his executor last commanded: 2x slower B: A gave up his serve while stepped aside, and his
        failure path, which kept the old command, swung his hand 18 cm straight back into B's (15 mm deep)."""
        if not self.pair_moved[i]:
            return
        self.pair_moved[i] = False
        try:
            person.human.sync_pose()
        except (AttributeError, ValueError, RuntimeError, KeyError) as exc:
            self.__dict__.setdefault("pair_guard_errors", []).append(dict(t=round(float(self.d.time), 2),
                                                                          error=f"sync_pose: {exc}"[:200]))  # fmt: skip

    def _pair_trim_history(self, i: int) -> None:
        """After a step-aside that ended without bringing him back (his job ended while he stood aside), his recorded
        poses newer than the one he now stands at are dropped, so a later step-aside goes on outward instead of first
        walking back toward the partner (his parked pose was recorded after the approach poses, and the
        next search, which walks the record backwards, started into B and found no way out)."""
        y = self.pair_yield
        hist = y.history[i]
        if len(hist) < 2:
            return
        actual = y._actual(i)
        names = [n for n in actual if not n.startswith(("lh_", "rh_"))]
        dist = [sum((h[1][n] - actual[n]) ** 2 for n in names) for h in hist]
        k = min(range(len(dist)), key=lambda j: (dist[j], -j))
        while len(hist) > k + 1:
            hist.pop()

    @staticmethod
    def _turn_base(pose: dict, to_real: bool) -> dict:
        """B's base joints between his view and the real world (his hinge joints read the same in both)."""
        if "gr1_mobile_x" in pose:
            turn = Mirror.base_to_real if to_real else Mirror.base_to_view
            pose["gr1_mobile_x"], pose["gr1_mobile_y"], pose["gr1_mobile_yaw"] = turn(
                pose["gr1_mobile_x"], pose["gr1_mobile_y"], pose["gr1_mobile_yaw"])  # fmt: skip
        return pose

    def _pair_proposals(self, person, turned: bool) -> list[dict]:
        """A person's prepared poses, as his own guard samples them (none between skills, in a Yield or blocked); B's in
        the real world."""
        cur, h = person.skills.current, person.human
        if cur is None or cur["task"] == "Yield" or not h.frames or h.blocked_reason:
            return []
        return [self._turn_base(p, True) if turned else p for p in person.skills.space.proposals()]

    def _pair_check(self) -> None:
        """This tick's pause reason and step-aside targets per person, from the same world state before either moves, in
        pair_run's order: proposals (the one stepping aside proposes where he is), the guard, the no-deeper draw-back
        of a person whose job has ended, then the step-aside."""
        if self.pair_guard is None:
            return
        g, y = self.pair_guard, self.pair_yield
        persons = (self.person_a, self.person_b)
        self.pair_targets = {}
        try:
            paths = [self._pair_proposals(self.person_a, False), self._pair_proposals(self.person_b, True)]
            job_paths = list(paths)
            if y.active is not None:
                paths[y.active["actor"]] = [y._actual(y.active["actor"])]
            reasons = g.reasons(paths)
            for i, person in enumerate(persons):
                if reasons[i] and person.human.failed is not None and reasons[i].startswith("shared space:"):
                    if not g.deepens(paths[i], actor=i):
                        reasons[i] = None
            curs = [person.skills.current for person in persons]
            eligible = [not (person.skills.running() and person.human.blocked_reason) for person in persons]
            was_aside = y.active["actor"] if y.active is not None else None
            targets, event = y.update(
                paths, reasons, eligible, controls=self.pair_controls,
                waiting=[not person.skills.running() for person in persons],
                tasks=[(c["task"], c["t_start"]) if c is not None else None for c in curs],
                kinematic=[False, False], allow_yield=True)  # fmt: skip
        except ValueError as exc:
            self.pair_reasons = [None, None]
            self.__dict__.setdefault("pair_guard_errors", []).append(dict(t=round(float(self.d.time), 2),
                                                                          error=str(exc)[:200]))  # fmt: skip
            return
        if was_aside is not None and y.active is None:
            if (event or {}).get("yielding") == "resumed":
                self.pair_moved[was_aside] = False
            else:
                self._pair_trim_history(was_aside)
        last = self.pair_events[-1] if self.pair_events else {}
        if event and event.get("yielding") != "tracking" and (event.get("actor"), event.get("yielding")) != (
                last.get("actor"), last.get("yielding")):  # fmt: skip  # a repeated state is recorded once
            keep = ("actor", "yielding", "selection", "waypoints", "phase", "reason", "partner_progress")
            self.pair_events.append(dict(t=round(float(self.d.time) - getattr(self, "t0", 0.0), 2),
                                         **{k: event[k] for k in keep if k in event}))  # fmt: skip
            if event.get("yielding") in ("recovery_required", "parking_insufficient", "connection_cancelled"):
                self.pair_events[-1]["why"] = self._pair_yield_diagnostics(paths, reasons)
            who = "AB"[event["actor"]] if event.get("actor") in (0, 1) else "both"
            self.log(f"{who} shared space: {event['yielding']}")
        self.pair_targets = targets
        self.pair_reasons = list(reasons)
        self.pair_paths = job_paths
        from cooke.evaluation.blocked_rule import RETRY_CLEAR_M

        t = float(self.d.time) - getattr(self, "t0", 0.0)
        for i, person in enumerate(persons):
            if self.pair_retry[i].held:
                partner = persons[1 - i]
                released = self.pair_retry[i].update(t, lambda p, i=i: g.clear_of_partners(i, p, RETRY_CLEAR_M),
                                                     not partner.skills.running() or partner.finished)  # fmt: skip
                for task in released:
                    person.retry_blocked_until.pop(task, None)
                    self.log(f"{'AB'[i]} may try {task} again ({self.pair_retry[i].events[-1]['why']})")

    def _pair_yield_diagnostics(self, paths, reasons) -> dict:
        """Record only: why the step-aside found no way out (the last obstruction, each person's history length, and
        which history entry his pose is nearest, counted from the newest)."""
        y = self.pair_yield
        out = dict(obstruction=getattr(y, "last_obstruction", None), repair=(getattr(y, "retreat_repair", None) or {}
                   ).get("status"), reasons=list(reasons), path_len=[len(p) for p in paths], history=[])  # fmt: skip
        for i in range(2):
            actual, hist = y._actual(i), list(y.history[i])
            names = [n for n in actual if not n.startswith(("lh_", "rh_"))]
            dist = [sum((h[1][n] - actual[n]) ** 2 for n in names) ** 0.5 for h in hist]
            k = int(np.argmin(dist)) if dist else None
            out["history"].append(dict(n=len(hist), nearest_from_newest=None if k is None else len(hist) - 1 - k,
                                       nearest_rad=None if k is None else round(float(dist[k]), 3)))  # fmt: skip
        return out

    def _pair_hold(self, i: int, hold: dict) -> None:
        """After person i's update: his step-aside targets replace his held pose, and his joint targets are kept for the
        step-aside's history (B's base in the real world)."""
        if self.pair_guard is None:
            return
        if i in self.pair_targets:
            hold.update(self._turn_base(dict(self.pair_targets[i]), False) if i == 1 else self.pair_targets[i])
            self.pair_moved[i] = True
        self.pair_controls[i] = self._turn_base(dict(hold), True) if i == 1 else dict(hold)

    def _blocked_rule(self, who: str, person) -> None:
        """blocked_rule (every task): the space guard pauses a person whose motion would reach into his partner; a job
        paused GIVE_UP_AFTER_S in all is given up (the skill ends as failed, his held-piece put-down follows) and he
        chooses again. Pauses are recorded in episode.json human_blocked."""
        from cooke.evaluation.blocked_rule import BlockClock

        space = getattr(person.skills, "space", None)
        if space is None:
            return
        clocks = self.__dict__.setdefault("block_clocks", {})
        clock = clocks.setdefault(who, BlockClock())
        cur = person.skills.current
        job = (cur["task"], id(cur)) if cur is not None and cur["task"] not in ("Yield", "PutDownHeld") else None
        t = float(self.d.time) - getattr(self, "t0", 0.0)
        if clock.update(t, bool(space.reason), job, space.reason) == "give_up":
            if person.skills.human.failed is None:
                if getattr(self, "pair_guard", None) is not None:
                    self._pair_sync(0 if person is self.person_a else 1, person)
                person.skills.human._fail(person.skills.human_now(), f"gave up after {clock.give_up_after_s:g} s: the "
                                       f"partner kept the shared space occupied ({space.reason})")  # fmt: skip
                self.log(f"{who} gave up {cur['task']} after {clock.give_up_after_s:g} s held by the partner")
            if getattr(self, "pair_guard", None) is not None:
                i = 0 if person is self.person_a else 1
                person.retry_blocked_until[cur["task"]] = float("inf")
                self.pair_retry[i].hold(cur["task"], self.pair_paths[i], t)

    def _sync_rule(self) -> None:
        """B's read-only pierce rule: the real rule's pierce state (B reads geometry from his view's data)."""
        for pa, pb in zip(self.rule.pieces, self.rule_b.pieces):
            pb.pierced_by, pb.pierced_at = pa.pierced_by, pa.pierced_at
        if len(self.rule_b.events) < len(self.rule.events):
            for e in self.rule.events[len(self.rule_b.events):]:
                self.rule_b.events.append({k: (swap_name(v) if isinstance(v, str) else v) for k, v in e.items()})

    def _pierces_from_b(self) -> None:
        """Opt-in attach person (FRUIT_PERSON_ATTACH): person B's threading records its pierce on his view's rule; the real
        rule takes it (and B's later 'keep it on'), else the next _sync_rule would undo it. Physics pierces are the
        real rule's own and need nothing here."""
        from cooke.tasks.fruit_skewer import skills as fs

        if not fs.ATTACH:
            return
        for pa, pb in zip(self.rule.pieces, self.rule_b.pieces):
            if pb.pierced_by is not None and pa.pierced_by != pb.pierced_by:
                pa.pierced_by, pa.pierced_at = pb.pierced_by, pb.pierced_at
                self.rule.events.append(dict(t=round(float(self.d.time), 3), event="pierced", piece=pa.name,
                                             skewer=self.rule.skewers[pb.pierced_by].name, attach=True, by="B"))
        if len(self.rule_b.events) > len(self.rule.events):
            del self.rule_b.events[len(self.rule.events):]

    def _physics(self) -> None:
        a, d = self.a, self.d
        substeps = physics_steps_for_tick(self.control_tick, float(a.opt.timestep), self.dt)
        tick_dt = substeps * float(a.opt.timestep)
        self.control_tick += 1
        if getattr(self, "contact_policy", None) is not None:
            self.contact_policy.refresh()
        guard = self.__dict__.get("physics_guard")
        if guard is None or guard.data is not d:
            guard = self.physics_guard = PhysicsGuard(a, d, time_origin_s=getattr(self, "t0", None))
        guard.time_origin_s = getattr(self, "t0", None)
        guard.step(substeps)
        if self.fixtures is not None:
            self.fixtures.step(tick_dt)
        self.rule.update(tick_dt)
        if self.recorder is not None:
            self.recorder(self)

    def tick(self) -> None:
        d = self.d
        hold_a, hold_b = {}, {}
        tick_dt = physics_steps_for_tick(self.control_tick, float(self.a.opt.timestep), self.dt) * float(self.a.opt.timestep)
        self._pair_check()
        self.person_a.update(hold_a, tick_dt)
        self._pair_hold(0, hold_a)
        self._blocked_rule("A", self.person_a)
        if self.person_b.engine.profile != self.person_a.engine.profile:
            self.person_b.engine.profile = copy.deepcopy(self.person_a.engine.profile)
        self.mirror.pull(d)
        self._sync_rule()
        self.person_b.update(hold_b, tick_dt)
        self._pair_hold(1, hold_b)
        self._blocked_rule("B", self.person_b)
        self._pierces_from_b()
        self.mirror.push(d)
        for u, name in self.names_a.items():
            d.ctrl[u] = hold_a.get(name, self.home_ctrl[u])
        for u, name in self.names_b.items():
            if name in hold_b:
                v = hold_b[name]
                d.ctrl[u] = (2 * P_X - v if name == "gr1_mobile_x" else -v if name == "gr1_mobile_y"
                             else v + np.pi if name == "gr1_mobile_yaw" else v)  # fmt: skip
            else:
                d.ctrl[u] = self.home_ctrl[u]
        self._physics()


class PairRecorder:
    def __init__(self, w: PairWorld, folder: Path):
        from cooke.runtime.episode_runtime import Recorder

        self.rec = Recorder(folder, w.a)
        self.rec.save_model(w.render_model)
        self.rec.state(w.d)

    def __call__(self, w: PairWorld) -> None:
        d = w.d
        self.rec.state(d)
        for actor, person in (("0", w.person_a), ("1", w.person_b)):
            from cooke.tasks.fruit_skewer import skills as fs

            if fs.ACTIVITY:
                act = person.skills.activity()
                self.rec.activity(actor, d.time, act.pop("category"), recovery=act.pop("recovery"), **act)
            else:
                self.rec.activity(actor, d.time, "active_work" if person.skills.running() else "wait",
                                  task=(person.skills.current or {}).get("task"))  # fmt: skip

    def close(self, w, t, final_state: bool = True):
        if final_state:
            self.rec.state(w.d, force=True)
        self.rec.close(t)
        return self.rec.activity_summary()


def partner_holds(folder: Path) -> None:
    """Person A's engine (engine.jsonl, the rows the video and the metrics read) sees person B's skewer in his hand as lying
    on the "table": mark it "held_robot" (the partner's hand, the robot's place) from B's own engine (engine_b.jsonl,
    his skewer_person_k = A's skewer_robot_k; rows share their times), and count the piece B carries as stock. Safe to
    run again (a row marked partner_pieces is not counted twice)."""
    folder = Path(folder)
    rows_a = [json.loads(x) for x in (folder / "engine.jsonl").read_text().splitlines() if x.strip()]
    rows_b = {round(float(r["t"]), 3): r for r in (json.loads(x) for x in
                                                   (folder / "engine_b.jsonl").read_text().splitlines() if x.strip())}
    for row in rows_a:
        rb = rows_b.get(round(float(row["t"]), 3))
        if rb is None:
            continue
        for name, sk in rb["skewers"].items():
            if (name.startswith("skewer_person") or name[7:].isdigit()) and sk["where"] == "held_person":
                real = swap_name(name)
                if real in row["skewers"] and row["skewers"][real]["where"] in ("table", "held_robot"):
                    row["skewers"][real]["where"] = "held_robot"
        if not row.get("partner_pieces"):
            pieces = [n for n in (rb.get("held") or {}).get("person", []) if not n.startswith("skewer_")]
            for n in pieces:
                fruit = n.rsplit("_", 1)[0]
                for stock in (row.get("stock"), (row.get("state") or {}).get("stock")):
                    if stock is not None:
                        stock[fruit] = stock.get(fruit, 0) + 1
            row["partner_pieces"] = pieces or None
    (folder / "engine.jsonl").write_text("".join(json.dumps(r, default=float) + "\n" for r in rows_a))


def run(args) -> dict:
    from cooke.tasks.fruit_skewer import score as fscore
    from cooke.tasks.fruit_skewer.profile import resolve_profile
    from cooke.tasks.fruit_skewer.surprise import draw_surprise

    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    profile, source = resolve_profile(args.seed, setup=args.task_setup)
    four = profile.get("setup") == "pattern4x4"
    plan = None if (args.no_surprise or four) else draw_surprise(args.seed)
    lines = []
    clock = {"t0": 0.0, "w": None}

    def log(s):
        t = clock["w"].d.time - clock["t0"] if clock["w"] is not None else 0.0
        lines.append(f"t={t:6.1f}  {s}")
        print(lines[-1], flush=True)

    started = time.time()
    w = PairWorld(folder, profile, plan, log)
    clock["w"], clock["t0"] = w, float(w.d.time)
    t0 = w.t0 = clock["t0"]
    w.recorder = PairRecorder(w, folder)
    stop, unstable, takeovers, physics_failure = "", None, [], None
    done_since = None
    while not stop:
        try:
            w.tick()
        except PhysicsFailure as failure:
            unstable, physics_failure, stop = float(w.d.time), failure.record, failure.stop
            log(failure.record["message"])
            break
        met = bool(((w.person_a.engine.state or {}).get("verdict") or {}).get("finished"))
        done_since = (float(w.d.time) if done_since is None else done_since) if met else None
        if args.success_hold_s > 0 and done_since is not None:
            if float(w.d.time) - done_since >= args.success_hold_s - 1e-9:
                stop = "served"
            continue
        if w.person_a.finished and w.person_b.finished:
            done = bool(((w.person_a.engine.state or {}).get("verdict") or {}).get("finished"))
            if TAKEOVER and not done and len(takeovers) < TAKEOVER_MAX:
                taken = take_over(w, float(w.d.time) - t0)
                if taken:
                    takeovers.append(taken)
                    continue
            stop = "both people finished"
            if HONEST_STOP and not done:
                stop = (f"both people stopped, task not done (A: {w.person_a.finish_reason}; B: {w.person_b.finish_reason})")
        elif w.d.time - t0 > args.sim_cap_s:
            stop = f"sim cap {args.sim_cap_s:.0f} s"
        elif time.time() - started > args.wall_cap_min * 60:
            stop = f"wall cap {args.wall_cap_min} min"
    for _ in range(int(1.5 / w.dt)) if unstable is None else ():
        w.tick()
    end = float(w.d.time) if unstable is None else unstable
    activity = w.recorder.close(w, end, final_state=unstable is None)
    sa, sb = w.person_a.summary(), w.person_b.summary()

    def rel(rows):
        return [dict(r, t_start=round(r["t_start"] - t0, 2), t_end=round(r["t_end"] - t0, 2)) for r in rows]

    with open(folder / "engine.jsonl", "w") as f:
        for row in w.person_a.engine_rows:
            f.write(json.dumps(dict(row, abs_t=row["t"], t=round(row["t"] - t0, 3)), default=float) + "\n")
    with open(folder / "engine_b.jsonl", "w") as f:
        for row in w.person_b.engine_rows:
            f.write(json.dumps(dict(row, abs_t=row["t"], t=round(row["t"] - t0, 3)), default=float) + "\n")
    prog = w.person_a.progress(T=max(args.sim_cap_s, fscore.T_CAP))
    result = dict(
        task="fruit-skewer", condition="pair", seed=args.seed, n_people=2, profile=sa["profile"],
        profile_source=source, human_model="engine (RulePerson) x 2", robot_model=None, stopped=stop,
        **({"physics_failure": physics_failure} if physics_failure is not None else {}),
        sim_s=round(end - t0, 1), wall_s=round(time.time() - started, 1), time_origin_s=t0, surprise_plan=plan,
        timing="engine people", task_information="both people know the order", score=sa["score"], verdict=sa["verdict"], target_timeline=sa["target_timeline"], events=sa["events"],
        split=dict(w.split, note="target skewer indices per person (RulePerson A: even, B: odd)",
                   **({"sticks": w.shared_split} if w.shared_split else {})),
        **({"task_setup": profile.get("task_setup", profile.get("setup")), "score_4x4": sa["score"]} if four else {}),
        pair_persons=dict(A=dict(skills=rel(sa["skills"]), decisions=sa["decisions"], passes=sa["skill_passes"],
                         finish=sa["finish_reason"]),
                  B=dict(skills=rel(sb["skills"]), decisions=sb["decisions"], passes=sb["skill_passes"],
                         finish=sb["finish_reason"])),  # fmt: skip
        human=dict(skills=sorted(rel(sa["skills"]) + rel(sb["skills"]), key=lambda r: r["t_start"])),
        **({"takeovers": takeovers} if TAKEOVER else {}),
        activity=activity, stance=w.info,
        human_blocked={k: c.record(end - t0, by="partner") for k, c in getattr(w, "block_clocks", {}).items()},
        **({"pair_guard_errors": w.pair_guard_errors[:50]} if getattr(w, "pair_guard_errors", None) else {}),
        **({"shared_space_yield": w.pair_events[:500]} if getattr(w, "pair_guard", None) is not None else {}),
        **({"retry_when_clear": dict(A=w.pair_retry[0].events, B=w.pair_retry[1].events)}
           if getattr(w, "pair_guard", None) is not None else {}),
        physics_timestep_s=float(w.a.opt.timestep), control_period_s=w.dt,
        physics=shared_physics.record(w.a),
        progress=dict(A=prog["A"], T=prog["T"], V0=prog["V0"], points=prog["points"]), log=lines,
    )  # fmt: skip
    (folder / "episode.json").write_text(json.dumps(result, indent=1, default=str))
    partner_holds(folder)
    v = sa["verdict"]
    print(f"pair: {stop}; score {v['headline']:.2f} exact {v['exact_success']} served {v['served']}; A "
          f"{sa['skill_passes']}, B {sb['skill_passes']}; sim {result['sim_s']} s, wall {result['wall_s']} s", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-surprise", action="store_true")
    ap.add_argument("--task-setup", choices=["usual_plus_k", "pattern4x4", "types2x2"], default=None,
                    help="the target sampler (default: the scenario script's task_setup, else usual_plus_k)")
    ap.add_argument("--sim-cap-s", type=float, default=600.0)
    ap.add_argument("--success-hold-s", type=float, default=0.0,
                    help="> 0: end once the goal stays met this long (the evaluation's hold); 0: at both people's finish")
    ap.add_argument("--wall-cap-min", type=float, default=200.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partner-holds-only", action="store_true", help="only rerun partner_holds() on a finished --out")
    a = ap.parse_args()
    if a.partner_holds_only:
        partner_holds(Path(a.out))
        return
    if (run(a) or {}).get("physics_failure"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
