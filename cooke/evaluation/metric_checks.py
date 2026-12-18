"""The idle-robot H+R baseline: ``HRC_IDLE_ROBOT=1`` with ``--eval-mode``.

H+R is scored against an H+R run whose robot does nothing, with the same human. The robot is the free scripted ladder
(:func:`install_ladder`) with plan ``idle``; the human stays the real model (``HRC_REHEARSAL=1`` replaces both).
The metric-check study switches (``HRC_CHECK_*`` and their Fruit aliases) were removed;
old records that hold ``metric_checks`` / ``pair_mistakes`` keys come from code before that.
"""
from __future__ import annotations

import os


def idle_robot() -> bool:
    """HRC_IDLE_ROBOT=1: the evaluation's robot is the free idle stand-in, and the human is unchanged."""
    return os.environ.get("HRC_IDLE_ROBOT", "").strip() == "1"


def standin_plan() -> str:
    """The ladder robot's plan: "idle" for the idle-robot baseline, "" (no ladder) otherwise."""
    return "idle" if idle_robot() else ""


def ladder_moves(plan: str | None = None) -> list[tuple[str, str]]:
    plan = standin_plan() if plan is None else plan
    if plan in ("", "idle"):
        return []
    return [tuple(x.split(">", 1)) for x in plan.replace(" ", "").split(",") if x]


HOME_LIFT_M = 0.08
HOME_TRIES = 3
HOME_REFUSED = ("motion not started", "split it", "blocked")
LADDER: dict = {}


def ladder_report() -> dict:
    """For ``episode.json["standin_ladder"]``: {plan, done: [{move, result}], home (sent), home_results, missing}."""
    return dict(plan=standin_plan() or "idle", done=list(LADDER.get("done") or []), home=bool(LADDER.get("home")),
                missing=list(LADDER.get("missing") or []), home_results=list(LADDER.get("home_results") or []))


def install_ladder() -> None:
    """Replace ``model_robot_eef.StandIn`` (ScriptedProvider builds it at start) by the ladder robot.

    ``idle`` (the only plan in use): it gives up at its first call and its arms stay still. The move and home
    code below (``item>destination,...``: the stand-in moves each item in turn, then each arm goes back to its start
    pose) is reached only with a non-idle plan, which no switch sets any more.
    """
    from cooke.robot import model_robot_eef as me

    base = getattr(me, "_LADDER_BASE", me.StandIn)
    me._LADDER_BASE = base
    plan_text = standin_plan()

    class SequenceStandIn:
        def __init__(self, item="", destination="", **kw):
            self.plan, self.i, self.kw = ladder_moves(plan_text), 0, kw
            self.cur = base(*self.plan[0], **kw) if self.plan else None
            self.privileged = None
            self.done: list[dict] = []
            self.checked = False
            LADDERS.append(self)
            self.home = None
            self.going_home = []
            self._home_stage = None
            self.metadata = dict(provider="scripted", model="scripted-standin-ladder", effort="none",
                                 plan=plan_text or "idle")  # fmt: skip

        def decide(self, instructions, prompt, jpegs, schema):
            if getattr(self, "_home_sent", None):
                last = str((self.privileged or {}).get("last", ""))
                LADDER.setdefault("home_results", []).append(dict(arm=self._home_sent[0], stage=self._home_sent[1],
                                                                  result=last[:160]))  # fmt: skip
                self._home_refused = any(word in last for word in HOME_REFUSED)
                self._home_sent = None
            if self.home is None and self.privileged:
                self.home = {arm: dict(v) for arm, v in (self.privileged.get("values") or {}).items()}
            if not self.checked and self.privileged:
                self.checked = True
                names = set(self.privileged.get("items") or {})
                LADDER["missing"] = sorted({n for move in self.plan for n in move if n not in names})
                for move in self.plan:
                    lost = [n for n in move if n not in names]
                    if lost:
                        self.done.append(dict(move=">".join(move), result=f"not in the scene: {', '.join(lost)}"))
                LADDER["done"] = list(self.done)
                self.plan = [m for m in self.plan if all(n in names for n in m)]
                self.cur = base(*self.plan[0], **self.kw) if self.plan else None
            while self.cur is not None:
                self.cur.privileged = self.privileged
                dest = self.plan[self.i][1]
                if dest not in ((self.privileged or {}).get("items") or {}):
                    args, meta = dict(tool="give_up", give_up=dict(reason=f"no {dest} in the scene")), {}
                else:
                    args, meta = self.cur.decide(instructions, prompt, jpegs, schema)
                if args.get("tool") != "give_up":
                    return args, meta
                self.done.append(dict(move=">".join(self.plan[self.i]), result=args["give_up"]["reason"]))
                LADDER["done"] = list(self.done)
                self.i += 1
                self.cur = base(*self.plan[self.i], **self.kw) if self.i < len(self.plan) else None
                if self.cur is not None:
                    self.privileged = dict(self.privileged or {}, last="")
            if self.plan and self.going_home is not None and self.home:
                move = self._home_move()
                if move is not None:
                    return move, {}
            reason = "scripted ladder: idle" if not self.plan else f"scripted ladder done: {self.done}"
            return dict(tool="give_up", move_eef=None, give_up=dict(reason=reason[:900], hindsight="")), {}

        def _home_move(self):
            """The next home move, one arm at a time: straight up first, then the whole start pose with an open hand.
            A refused lift goes straight to the start pose (Fruit: the lift had no IK solution); a refused or blocked
            pose (Cleanup block rung: the hand stopped against the dustbin after its put-down) is tried again from a
            higher lift, HOME_TRIES times; then that arm stays where it is (logged in home_results)."""
            if self._home_stage is not None:
                arm, stage, tries = self._home_stage
                if getattr(self, "_home_refused", False):
                    if stage == "lift":
                        stage = "pose"
                    else:
                        tries, stage = tries + 1, "lift"
                elif stage == "lift":
                    stage = "pose"
                else:
                    stage = None
                self._home_refused = False
                self._home_stage = None if stage is None or tries > HOME_TRIES else (arm, stage, tries)
            if self._home_stage is None:
                arms = [a for a in self.home if a not in self.going_home]
                if not arms:
                    return None
                self.going_home.append(arms[0])
                LADDER["home"] = len(self.going_home) == len(self.home)
                self._home_stage = (arms[0], "lift", 0)
            arm, stage, tries = self._home_stage
            named = {label: None for label in me.ex.labels()}
            values = (self.privileged or {}).get("values") or {}
            if stage == "lift":
                here = values.get(arm) or self.home[arm]
                for axis in me.ex.POSITION_AXES:
                    if axis in here:
                        named[f"{arm}_{axis}"] = round(float(here[axis]), 4)
                z = f"{arm}_{me.ex.POSITION_AXES[-1]}"
                if named.get(z) is not None:
                    named[z] = round(named[z] + HOME_LIFT_M * (1 + tries), 4)
                note = "scripted: straight up before going home"
            else:
                for axis in (*me.ex.POSITION_AXES, *me.ex.ANGLE_AXES):
                    if axis in self.home[arm]:
                        named[f"{arm}_{axis}"] = round(float(self.home[arm][axis]), 4)
                named[f"{arm}_gripper"] = 1.0
                note = "scripted: back to the start pose"
            self._home_sent = (arm, stage)
            return dict(tool="move_eef", move_eef=dict(targets=named, note=note), give_up=None)

    me.StandIn = SequenceStandIn


LADDERS: list = []


def ladder_record() -> dict | None:
    """``episode.json["standin_ladder"]``: the plan, each move's result and whether the arms go home; None unset."""
    if not LADDERS:
        return None
    robot = LADDERS[-1]
    return dict(plan=standin_plan() or "idle", done=list(robot.done), home=robot.going_home is not None,
                went_home=list(robot.going_home or []))  # fmt: skip
