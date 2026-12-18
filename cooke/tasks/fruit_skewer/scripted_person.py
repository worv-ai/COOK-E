"""The scripted person of the fruit-skewer scene in the GR1 autopilot seat (``--gr1-control scripted``), and its rule policy.

``./run_demo.sh --embod gr1 --viewer viser --scenario cooke_fruit_skewer_v1 --gr1-control scripted --gr1-avatar human``
builds :class:`FruitSkewerPerson` through :func:`build_fruit_skewer_person` when
the scenario has skewers. The same object drives the free headless runs (scripts/run/fruit_skewer/person_world.py)
so a launcher episode and a checked episode run the same code:

- the body and skills: fruit_skewer.skills.FruitSkills (the sandwich person's body, the skewer skills, the person's carry
  help only), with the stiffer arm drives (kp x4, kv x2; ``stiffen_arms``) applied once to the model;
- the state engine: fruit_skewer.state.FruitSkewerState (observed every 0.5 s and before every decision), with the
  episode's target (fruit_skewer.profile, seeded) and its one mid-task surprise (fruit_skewer.surprise);
- the policy: :class:`RulePerson`, a person-alone rule policy that knows her target (no model call): it builds each target
  skewer in turn from the skills the engine lists as able to start. No LLM is involved.

The robot is not driven here (``--robot-control hold`` keeps the YAM still). The pierce rule is the controller's
(``controller.skewer``, environment physics).
"""

from __future__ import annotations

import os
from typing import Any, Callable, Mapping

import numpy as np

from cooke.tasks.fruit_skewer import person_recovery as rec
from cooke.tasks.fruit_skewer import score as fscore

ARM_STIFFNESS = 4.0
OBSERVE_S = 0.5
PAUSE_S = 0.6
RULE_PAUSE_S = float(os.environ.get("FRUIT_PERSON_RULE_PAUSE_S") or PAUSE_S)
MAX_TRIES = 2
SKEWER_ORDER = [s.strip() for s in os.environ.get("FRUIT_PERSON_SKEWER_ORDER", "").split(",") if s.strip()]


def is_fruit_skewer(config: Mapping[str, Any] | None) -> bool:
    """A scene with skewers (an object whose asset is custom/fruit/skewer)."""
    return any(str((o or {}).get("asset", "")).startswith("custom/fruit/skewer")
               for o in ((config or {}).get("objects") or {}).values())  # fmt: skip


class RulePerson:
    """Person alone, knowing her target: holding a skewer, he fixes it to its target (take the wrong top piece off, put
    the next target piece on, serve it when it matches); with free hands he picks the next empty skewer for the next
    target skewer not yet served. A skill that fails is tried again (MAX_TRIES), then he serves what he has and goes on.
    """

    def __init__(self, engine):
        self.engine = engine
        self.assign: dict[str, int] = {}
        self.used: set[int] = set()
        self.fails: dict[str, int] = {}
        self.bad_sticks: set[str] = set()
        self.gave_up: set[int] = set()

    def _stick(self, k: str) -> str:
        """skewer_person_<k>, or v4's shared skewer_<k> (fruit_skewer.skills.stick_of)."""
        from cooke.tasks.fruit_skewer.skills import stick_of

        scene = getattr(self.engine, "scene", None)
        return stick_of(scene, k) if scene is not None else f"skewer_person_{k}"

    def note_result(self, row: Mapping[str, Any]) -> None:
        task = str(row["task"])
        if row.get("ok"):
            self.fails.pop(task, None)
            if task.startswith("ServeSkewer_"):
                stick = self._stick(task.rsplit("_", 1)[1])
                if stick in self.assign:
                    self.used.add(self.assign.pop(stick))
            return
        self.fails[task] = self.fails.get(task, 0) + 1
        out_of_reach = rec.ENABLED and rec.reach_failure(row.get("result", ""))
        if task.startswith("PickSkewer_") and (self.fails[task] >= MAX_TRIES or out_of_reach):
            self.bad_sticks.add(self._stick(task.rsplit("_", 1)[1]))

    def next(self, state: Mapping[str, Any]) -> str | None:
        if any(n > MAX_TRIES + 1 for n in self.fails.values()):
            return None
        eng = self.engine
        targets = [list(t) for t in eng.profile.get("skewers") or []]
        feas = eng.feasible()
        sk = state["skewers"]
        held = next((n for n, s in sk.items() if s["where"] == "held_person"), None)
        for stick in [n for n in self.assign if n != held]:
            ti = self.assign.pop(stick)
            if sk.get(stick, {}).get("served"):
                self.used.add(ti)
        if held is not None:
            k = held.rsplit("_", 1)[1]
            ti = self.assign.get(held)
            if ti is None or ti >= len(targets):
                free = [i for i in range(len(targets)) if i not in self.used and i not in self.assign.values()]
                if not free:
                    return f"ServeSkewer_{k}"
                stack = sk[held]["stack"]
                ti = max(free, key=lambda i: (fscore.lcp(stack, targets[i]), -i))
                self.assign[held] = ti
            t, m = targets[ti], sk[held]["stack"]
            four = eng.profile.get("setup") == "pattern4x4"
            strict = list((eng.profile.get("strict") or [])[ti]) if four and ti < len(eng.profile.get("strict") or []) else []
            fits = fscore.keep_4x4(m, t, strict) == len(m) if four else m == t[: len(m)]
            if not fits:
                task = f"TakeOffTop_{k}"
                if self.fails.get(task, 0) < MAX_TRIES and not feas.get(task):
                    return task
                return f"ServeSkewer_{k}"
            if len(m) < len(t):
                order = [t[len(m)]]
                if four:
                    order = [f for f in dict.fromkeys([t[len(m)], *t])
                             if fscore.keep_4x4([*m, f], t, strict) == len(m) + 1]  # fmt: skip
                for f in order:
                    saucer = [p for p in state["saucer"] if state["pieces"][p]["kind"] == f]
                    for task in ((f"TakePieceFromSaucer_{k}",) if saucer else ()) + (f"SkewerPiece_{f}_{k}",):
                        if not feas.get(task) and self.fails.get(task, 0) < MAX_TRIES:
                            return task
                self.gave_up.add(ti)
            return f"ServeSkewer_{k}"
        stock = dict(state["stock"])
        for p in state["saucer"]:
            stock[state["pieces"][p]["kind"]] = stock.get(state["pieces"][p]["kind"], 0) + 1
        if rec.ENABLED:
            for kind, n in rec.loose_counts(state["pieces"]).items():
                stock[kind] = stock.get(kind, 0) + n
        todo = [i for i in range(len(targets)) if i not in self.used and i not in self.gave_up
                and all(targets[i].count(k) <= stock.get(k, 0) for k in set(targets[i]))]  # fmt: skip
        if not todo:
            return None
        def first(n):
            k = n.rsplit("_", 1)[1]
            return (SKEWER_ORDER.index(k) if k in SKEWER_ORDER else len(SKEWER_ORDER), n)

        for n in sorted(sk, key=first):
            if sk[n]["owner"] not in ("person", "shared") or n in self.bad_sticks:
                continue
            task = f"PickSkewer_{n.rsplit('_', 1)[1]}"
            if not feas.get(task):
                return task
        return None


class FruitSkewerPerson:
    """The autopilot seat (update / bind / base_teleop_active / reset): FruitSkills + FruitSkewerState + RulePerson."""

    def __init__(self, model, data, rule, specs: Mapping[str, Any], profile: Mapping[str, Any], surprise_plan=None,
                 controller=None, slowdown: float = 1.0, log: Callable[[str], None] | None = print,
                 times: Mapping[str, float] | None = None, policy=None):  # fmt: skip
        from cooke.tasks.fruit_skewer.skills import FruitSkills
        from cooke.tasks.fruit_skewer.state import FruitSkewerState
        from cooke.tasks.fruit_skewer.surprise import FruitSurprise

        self.model, self.data, self.controller = model, data, controller
        self.skills = FruitSkills(model, data, rule, specs=dict(specs), controller=controller, slowdown=slowdown)
        self.human = self.skills.human
        self.engine = FruitSkewerState(
            self.skills.scene,
            profile,
            carrier=lambda: {n: v[0] for n, v in self.skills.human.attached.items()},
            surprise=FruitSurprise(surprise_plan) if surprise_plan else None,
            times=times,
        )
        self.engine.engaged_hook = self._engaged
        self.policy = policy if policy is not None else RulePerson(self.engine)
        self.log = (lambda s: print(s, flush=True)) if log is print else (log or (lambda s: None))
        self.timeline = None
        self.reset()

    def reset(self) -> None:
        self.rows: list[dict] = []
        self.engine_rows: list[dict] = []
        self.decisions: list[dict] = []
        self.finished = False
        self.finish_reason = ""
        self._next_obs = float(self.data.time)
        self._resume_at = float(self.data.time)
        self._started = False
        self.retry_blocked_until: dict[str, float] = {}
        self.retry_waits: list[dict] = []

    def bind(self, timeline, viewer=None) -> None:
        self.timeline = timeline

    def base_teleop_active(self) -> bool:
        return False

    def control_source(self) -> str:
        return "autopilot"

    def control_source_code(self) -> int:
        return 1

    def record(self) -> np.ndarray:
        """int32[4] per recorded row: state (0 idle, 1 in a skill, 2 done), skills started, skills passed, held mask
        (bit 0 left hand holds something, bit 1 right)."""
        state = 2 if self.finished else (1 if self.skills.running() else 0)
        held = {v[0] for v in self.skills.human.attached.values()}
        mask = (1 if "l" in held else 0) | (2 if "r" in held else 0)
        return np.array([state, len(self.rows), sum(1 for r in self.rows if r.get("ok")), mask], dtype=np.int32)

    def metadata(self) -> dict:
        return dict(kind="fruit_skewer_person", policy=type(self.policy).__name__, profile=self.engine.profile,
                    profile_source=getattr(self, "profile_source", ""), arm_stiffness=ARM_STIFFNESS,
                    surprise=getattr(self.engine.surprise, "plan", None))  # fmt: skip

    def phase(self) -> str:
        return self.skills.phase() if not self.finished else f"DONE: {self.finish_reason}"

    def _engaged(self) -> set:
        cur = self.skills.current
        if cur is None:
            return set()
        info = cur["info"]
        return {str(info.get("kind") or "")} - {""}

    def _observe(self) -> dict:
        state = self.engine.observe()
        self.engine_rows.append(self.engine.record())
        return state

    def update(self, hold_joint_targets: dict, dt: float | None = None) -> None:
        now = float(self.data.time)
        if not self._started:
            self._started = True
            self._observe()
        elif now >= self._next_obs:
            self._observe()
            self._next_obs = now + OBSERVE_S
        row = self.skills.update(hold_joint_targets, dt or 0.0)
        if row is not None:
            row["sim_s"] = round(row["t_end"] - row["t_start"], 2)
            self.rows.append(row)
            self.policy.note_result(row)
            self.log(f"GR1 person: {row['task']} {'OK' if row['ok'] else 'FAIL'}: {row['result'][:160]}")
            self._resume_at = now + (RULE_PAUSE_S if type(self.policy) is RulePerson else PAUSE_S)
            if row.get("ok"):
                self.retry_blocked_until.clear()
        if self.skills.running() or self.finished or now < self._resume_at:
            return
        waiting_for = self.__dict__.get("_retry_task")
        if waiting_for is not None and now < self.retry_blocked_until.get(waiting_for, -np.inf):
            self._resume_at = now + OBSERVE_S
            return
        self._retry_task = None
        state = self._observe()
        task = self.policy.next(state)
        until = self.retry_blocked_until.get(task) if task is not None else None
        if until is not None and now < until:
            self._resume_at = min(until, now + OBSERVE_S)
            self._retry_task = task
            self.retry_waits.append(dict(t=round(now, 2), task=task))
            self.log(f"GR1 person: waits to try {task} again (it was given up)")
            return
        verdict = state["verdict"]
        if task is None:
            self.finished = True
            self.finish_reason = "every target skewer served" if verdict.get("finished") else "nothing left the person can do"
            self.log(f"GR1 person: done ({self.finish_reason}); score {verdict['headline']:.2f}, exact "
                     f"{verdict['exact_success']}")  # fmt: skip
            return
        why = self.skills.start(task)
        self.decisions.append(dict(t=round(now, 2), task=task, started=why is None, why=why or "",
                                   p=verdict.get("p"), V=verdict.get("V")))  # fmt: skip
        if why is not None:
            row = dict(task=task, ok=False, result=f"could not start: {why}", t_start=round(now, 2),
                       t_end=round(now, 2), sim_s=0.0)  # fmt: skip
            self.rows.append(row)
            self.policy.note_result(row)
            self.log(f"GR1 person: {task} could not start: {why}")
            self._resume_at = now + (RULE_PAUSE_S if type(self.policy) is RulePerson else PAUSE_S)
        else:
            self.log(f"GR1 person: {task} (p {verdict.get('p', 0):.2f}, V {verdict.get('V')} s)")

    def summary(self) -> dict:
        verdict = (self.engine.state or self._observe())["verdict"]
        return dict(
            finished=self.finished,
            finish_reason=self.finish_reason,
            score=self.engine.score(),
            verdict=verdict,
            profile=self.engine.profile,
            target_timeline=self.engine.target_history,
            events=self.engine.events,
            skills=self.rows,
            decisions=self.decisions,
            skill_passes=f"{sum(1 for r in self.rows if r.get('ok'))}/{len(self.rows)}",
        )

    def progress(self, T: float = fscore.T_CAP) -> dict:
        timeline = [(float(e["t"]), e["profile"]) for e in self.engine.target_history]
        start = self.engine.start_state or fscore.SkewerState.start()
        rows = [dict(t=r["t"], state=r["state"]) for r in self.engine_rows]
        return fscore.progress(rows, timeline, start, self.engine.times, T=T)


def build_fruit_skewer_person(controller, config: Mapping[str, Any], seed: int = 0, slowdown: float = 1.0,
                              profile_arg: str | None = None, surprise: bool = True) -> FruitSkewerPerson:  # fmt: skip
    """--gr1-control scripted on a fruit-skewer scenario: the stiffer person arms on the controller's model, the seeded
    target (+ surprise) and the scripted person in the autopilot seat."""
    from cooke.tasks.fruit_skewer.profile import resolve_profile
    from cooke.tasks.fruit_skewer.skills import stiffen_arms
    from cooke.tasks.fruit_skewer.surprise import draw_surprise

    rule = getattr(controller, "skewer", None)
    if rule is None:
        raise ValueError("the fruit-skewer person needs the pierce rule (controller.skewer: skewers and pieces)")
    stiffen_arms(controller.mj_model, ARM_STIFFNESS)
    profile, source = resolve_profile(seed, profile_arg)
    person = FruitSkewerPerson(controller.mj_model, controller.mj_data, rule, (config or {}).get("objects") or {},
                         profile, draw_surprise(seed) if surprise else None, controller=controller,
                         slowdown=slowdown)  # fmt: skip
    person.profile_source = source
    return person


__all__ = ["FruitSkewerPerson", "RulePerson", "build_fruit_skewer_person", "is_fruit_skewer"]
