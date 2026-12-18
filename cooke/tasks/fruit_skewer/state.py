"""The state engine of the fruit-skewer scenario (configs/tasks/fruit-skewer/scene.yaml).

From the MuJoCo model and data it reads, every call to :meth:`FruitSkewerState.observe`, the symbolic state the
benchmark scores. Nothing is assumed: every fact is measured in the sim.

- **every skewer**: its pieces in order from the handle end to the tip (the pierce rule's ``order()``: the order they
  went on), who holds it (the person's hand = the skill body's carry; a robot jaw = two fingers of one hand pressing it
  from opposite sides, robot_grip, with the skewer lifted off the table), or where it lies (the serving plate = SERVED, a board, the table, the floor);
- **every piece**: on skewer k at place n, held by the person or a robot jaw, in a bowl (by the bowl it lies in), on the
  hand-over saucer, loose on the plate, on a board, on the table, or on the floor;
- **stock**: the pieces of each fruit left in its own bowl (what SkewerPiece can still take);
- **events** (sim time): pierced / freed (the pierce rule), served, a piece dropped, the surprise;
- **the score now** (fruit_skewer.score.score on the served skewers against the target in force), the person-alone
  remaining time V(s) and the progress p = max(0, 1 - V(s)/V(s0));
- **which person skills can start now** (:meth:`feasible`): every skill of the library with '' (its preconditions hold
  in the measured state) or the reason it cannot start. Whether a started skill succeeded is the skill's own check
  (fruit_skewer.skills.check), read from the same state, never assumed.

``record()`` is the JSON-able row (engine.jsonl); ``skewer_state()`` the symbolic state the progress metric plans
from. The surprise (fruit_skewer.surprise) fires from inside :meth:`observe`.
"""

from __future__ import annotations

import copy
import math
import os
from typing import Any, Callable, Mapping

import mujoco
import numpy as np

from cooke.tasks.fruit_skewer import person_recovery as rec
from cooke.tasks.fruit_skewer import score as fscore
from cooke.tasks.fruit_skewer.profile import FRUITS, TRAPS, scoring_view
from cooke.tasks.fruit_skewer.skills import (
    BOARD,
    PERSON_SKEWERS,
    SHARED_SKEWERS,
    PLATE,
    TABLE_PICK,
    holder_lean_reason,
    kind_of,
    robot_offers,
    table_skewer_reason,
)

SCORE_ATTACHED = os.environ.get("FRUIT_SCORE_ATTACHED") == "1"
FALLEN_BELOW_M = 0.08
LIFTED_M = 0.03
ROBOT_BOARD = "board_robot"
HOLDERS = ("holder_person", "holder_robot", "holder_shared")
PERSON_SKEWER_HOMES = ("board_person", "holder_person", "holder_shared")
BOARD_PIECES = os.environ.get("FRUIT_PERSON_BOARD_PIECES") == "1"
ROBOT_BOARD_PIECES = os.environ.get("FRUIT_PERSON_ROBOT_BOARD_PIECES") == "1"
ROBOT_BOARD_REACH_M = float(os.environ.get("FRUIT_PERSON_ROBOT_BOARD_REACH_M", "0.06"))


def robot_board_in_reach(scene, name: str) -> bool:
    """A piece on the robot's board lies within ROBOT_BOARD_REACH_M of the board's edge nearest the person (smaller x)."""
    return float(scene.centre(name)[0]) <= float(scene.box(ROBOT_BOARD)[0][0]) + ROBOT_BOARD_REACH_M


UNRELIABLE = {"kiwi": "your kiwi pick reaches across your body (day 2: 0/2)"}



HANDOFF_TASKS = ("HandSkewerToRobot", "TakeSkewerFromRobot", "HandPieceToRobot", "TakePieceFromRobot",
                 "PutPieceOnSaucer", "TakePieceFromSaucer")


def handoffs_offered(scene) -> bool:
    mode = os.environ.get("FRUIT_PERSON_HANDOFFS", "auto")
    if mode in ("0", "1"):
        return mode == "1"
    return scene is None or scene.body("holder_shared") < 0



EMPTY_NOT_SERVED = os.environ.get("FRUIT_EMPTY_NOT_SERVED") == "1"

class FruitSkewerState:
    def __init__(self, scene, profile: Mapping[str, Any] | None = None, carrier: Callable[[], dict] | None = None,
                 surprise=None, times: Mapping[str, float] | None = None):  # fmt: skip
        """``scene``: fruit_skewer.skills.FruitScene (shares the model, data and pierce rule); ``carrier()``: {item:
        hand} the person holds now (FruitHuman.attached); ``surprise``: a FruitSurprise or None."""
        self.scene, self.model, self.data, self.rule = scene, scene.model, scene.data, scene.rule
        self.carrier = carrier or (lambda: {})
        self.surprise = surprise
        self.times = dict(times or fscore.load_times())
        self.engaged_hook: Callable[[], set] | None = None
        from cooke.tasks.fruit_skewer.rules import mode as rules_mode

        self.rules = rules_mode()
        self.profile: dict = {}
        self.target_history: list[dict] = []
        self.reset()
        if profile is not None:
            self.set_profile(profile)

    def reset(self) -> None:
        for b, g in getattr(self, "_parked_bodies", []):
            self.model.body_gravcomp[b] = g
        self._parked_bodies: list[tuple[int, float]] = []
        self.events: list[dict] = []
        self.state: dict | None = None
        self._last_where: dict[str, str] = {}
        self._served: set[str] = set()
        self._rule_seen = len(self.rule.events)
        self.first_piece_t: float | None = None
        self.start_state = None
        self.target_history = self.target_history[:1]
        if self.surprise is not None:
            self.surprise = type(self.surprise)(dict(self.surprise.plan, fired=False, skipped=None))

    def set_profile(self, profile: Mapping[str, Any]) -> None:
        self.profile = copy.deepcopy(dict(profile))
        self.target_history = [dict(t=0.0, profile=scoring_view(self.profile), why="the episode's target")]

    def _robot_holds(self, name: str, gripped: set) -> bool:
        """A robot hand grips it (FruitScene.robot_pinched: two fingers pressing from opposite sides, the rule of
        every task) and it is lifted off the worktop."""
        if name not in gripped:
            return False
        return float(self.scene.box(name)[0][2]) > self.scene.worktop_z() + LIFTED_M

    def _in_holder(self, name: str) -> str | None:
        """v3: the holder a skewer stands in (its tip inside the cup's footprint, below the rim), else None."""
        sc = self.scene
        if name not in sc.skewers:
            return None
        centre, axis, tip_end, _ = sc.stick(name)
        tip = centre + axis * tip_end
        for holder in HOLDERS:
            if sc.body(holder) < 0:
                continue
            lo, hi = sc.box(holder)
            if lo[0] < tip[0] < hi[0] and lo[1] < tip[1] < hi[1] and tip[2] < hi[2]:
                return holder
        return None

    def _surface(self, name: str) -> str:
        """Where a free (not held, not on a stick) item lies."""
        sc = self.scene
        holder = self._in_holder(name)
        if holder is not None:
            return holder
        c = sc.centre(name)
        wz = sc.worktop_z()
        if c[2] < wz - FALLEN_BELOW_M:
            return "floor"
        low = float(sc.box(name)[0][2])
        for kind in (*FRUITS, *TRAPS):
            bowl = f"bowl_{kind}"
            if sc.body(bowl) >= 0 and sc.inside_xy(name, bowl) and low < sc.top(bowl) + 0.01:
                return f"bowl:{kind}"
        if name in sc.pieces and sc.has_saucer() and sc.on_saucer(name):
            return "saucer"
        if sc.inside_xy(name, PLATE) and low < sc.top(PLATE) + 0.03:
            return "plate"
        if sc.inside_xy(name, BOARD) and low < sc.top(BOARD) + 0.03:
            return "board_person"
        if sc.body(ROBOT_BOARD) >= 0 and sc.inside_xy(name, ROBOT_BOARD) and low < sc.top(ROBOT_BOARD) + 0.03:
            return "board_robot"
        return "table"

    def _skewer_on_plate(self, skewer: str) -> bool:
        stick_c, _, _, _ = self.scene.stick(skewer)
        lo, hi = self.scene.box(PLATE)
        return bool(lo[0] < stick_c[0] < hi[0] and lo[1] < stick_c[1] < hi[1] and stick_c[2] < hi[2] + 0.04)

    def _with_welded(self, order: dict) -> dict:
        """FRUIT_SCORE_ATTACHED: ``order`` plus the pieces welded to each stick, handle end first (by position along
        the stick, as the pierce rule orders)."""
        welds = getattr(self.scene, "stick_welds", None)
        if welds is None:
            return order
        rule, sc = self.rule, self.scene
        out = {n: list(v) for n, v in order.items()}
        for piece, e in welds.entries.items():
            sk = e.get("skewer")
            if e.get("mode") not in ("slide", "fixed") or sk not in out or piece in out[sk]:
                continue
            out[sk].append(piece)
        for sk, pieces in out.items():
            if len(pieces) != len(order[sk]):
                centre, axis, _, _ = rule.stick_frame(sc.k_of(sk))
                out[sk] = sorted(pieces, key=lambda p: float((rule._piece_frame(sc.piece_index(p))[0] - centre) @ axis))
        return out

    def observe(self) -> dict:
        sc, d = self.scene, self.data
        t = float(d.time)
        person = dict(self.carrier() or {})
        gripped = sc.robot_pinched()
        order = {n: sc.on(n) for n in sc.skewers}
        if SCORE_ATTACHED:
            order = self._with_welded(order)
        place = {p: (sw, i + 1) for sw, ps in order.items() for i, p in enumerate(ps)}
        skewers = {}
        for name in sc.skewers:
            if name in person:
                where = "held_person"
            elif self._robot_holds(name, gripped):
                where = "held_robot"
            elif self._skewer_on_plate(name):
                where = "plate"
            else:
                where = self._surface(name)
            stack = [kind_of(p) for p in order[name]]
            owner = "shared" if name in SHARED_SKEWERS else "person" if name in PERSON_SKEWERS else "robot"
            skewers[name] = dict(owner=owner, where=where, stack=stack, pieces=list(order[name]),
                                 served=where == "plate" and (bool(stack) or not EMPTY_NOT_SERVED))  # fmt: skip
        pieces = {}
        for name, kind in sc.pieces.items():
            if name in place:
                sw, n = place[name]
                where = "skewer"
                info = dict(kind=kind, where=where, skewer=sw, place=n)
            else:
                if name in person:
                    where = "held_person"
                elif self._robot_holds(name, gripped):
                    where = "held_robot"
                else:
                    where = self._surface(name)
                info = dict(kind=kind, where=where)
            pieces[name] = info
        stock = {k: 0 for k in (*FRUITS, *TRAPS)}
        for p in pieces.values():
            if p["where"] == f"bowl:{p['kind']}":
                stock[p["kind"]] += 1
        saucer = [n for n, p in pieces.items() if p["where"] == "saucer"]
        for e in self.rule.events[self._rule_seen :]:
            self.events.append(dict(t=e["t"], kind=e["event"], piece=e["piece"].removeprefix("prop_"),
                                    skewer=e["skewer"].removeprefix("prop_")))  # fmt: skip
            if e["event"] == "pierced" and self.first_piece_t is None:
                self.first_piece_t = float(e["t"])
        self._rule_seen = len(self.rule.events)
        for name, sw in skewers.items():
            if sw["served"] and name not in self._served:
                self._served.add(name)
                self.events.append(dict(t=round(t, 3), kind="served", skewer=name, stack=sw["stack"]))
            elif not sw["served"] and name in self._served:
                self._served.discard(name)
                self.events.append(dict(t=round(t, 3), kind="unserved", skewer=name))
        for name, p in pieces.items():
            before = self._last_where.get(name)
            if before in ("held_person", "held_robot", "skewer") and p["where"] in ("floor", "table"):
                self.events.append(dict(t=round(t, 3), kind="dropped", piece=name, where=p["where"], was=before))
            self._last_where[name] = p["where"]
        self.state = dict(t=round(t, 3), skewers=skewers, pieces=pieces, stock=stock, saucer=saucer,
                          person_holds=sorted(person), robot_holds=sorted(n for n in {*skewers, *pieces}
                                                                     if (skewers.get(n) or pieces.get(n))["where"]
                                                                     == "held_robot"),
                          first_piece_t=self.first_piece_t)  # fmt: skip
        if self.start_state is None:
            self.start_state = self.skewer_state()
        if self.surprise is not None:
            self.surprise.tick(self, self.state)
        self.state["verdict"] = self.verdict()
        if self.rules != "python":
            from cooke.tasks.fruit_skewer import rules as fruit_skewer_rules

            self.state["verdict"]["rules_goal"] = fruit_skewer_rules.goal_yaml(self.served_stacks(), self.profile)
            if self.rules == "compare":
                fruit_skewer_rules.compare_observation(self)
        return self.state

    def skewer_state(self, state: Mapping[str, Any] | None = None) -> fscore.SkewerState:
        st = state or self.state
        sk = st["skewers"]
        served = [s["stack"] for s in sk.values() if s["served"]]
        held = next((s["stack"] for s in sk.values() if s["where"] == "held_person"), None)
        free = sum(
            1 for n, s in sk.items() if s["owner"] in ("person", "shared") and not s["stack"]
            and (s["where"] in PERSON_SKEWER_HOMES or (TABLE_PICK and s["where"] in ("table", *HOLDERS)
                                                    and not table_skewer_reason(self.scene, n)))
        )
        stock = {k: st["stock"].get(k, 0) for k in FRUITS}
        for n in st["saucer"]:
            k = st["pieces"][n]["kind"]
            if k in stock:
                stock[k] += 1
        for n, p in st["pieces"].items():
            if p["where"] == "held_person" and p["kind"] in stock:
                stock[p["kind"]] += 1
        return fscore.SkewerState(served=served, held=held, loose=[], free_sticks=free, stock=stock)

    def served_stacks(self) -> list[list[str]]:
        return [s["stack"] for s in self.state["skewers"].values() if s["served"]]

    def verdict(self) -> dict:
        prof = scoring_view(self.profile)
        sc = fscore.score(self.served_stacks(), prof)
        now = self.skewer_state()
        v = fscore.V(now, prof, self.times)
        v0 = fscore.V(self.start_state, prof, self.times) if self.start_state is not None else math.inf
        p = 0.0 if not (math.isfinite(v) and math.isfinite(v0) and v0 > 0) else max(0.0, 1.0 - v / v0)
        finished = bool(v == 0.0 and sc["exact_success"] and not sc["banned_on_plate"])
        out = dict(headline=sc["headline"], exact_success=sc["exact_success"], exact_skewers=sc["exact_skewers"],
                    extra_skewers=sc["extra_skewers"], banned_on_plate=sc["banned_on_plate"], served=sc["served"],
                    V=round(v, 1) if math.isfinite(v) else None, V0=round(v0, 1) if math.isfinite(v0) else None,
                    p=round(p, 4), finished=finished)  # fmt: skip
        if sc.get("setup"):
            out.update(setup=sc["setup"], ok_skewers=sc["ok_skewers"], order_score=sc["order_score"],
                       order_exact=sc["order_exact"])  # fmt: skip
        return out

    def score(self) -> dict:
        return fscore.score(self.served_stacks(), scoring_view(self.profile))

    def feasible(self) -> dict[str, str]:
        """Every person skill -> '' (can start in the measured state) or why not (:meth:`notes`: kiwi can start, but his
        kiwi pick reaches across his body). ``self.rules`` yaml / compare: fruit_skewer.rules.feasible (opt-in).
        On a scene without hand-overs (:func:`handoffs_offered`) the hand-over skills are not in the list at all."""
        if self.rules != "python":
            from cooke.tasks.fruit_skewer import rules as fruit_skewer_rules

            out = fruit_skewer_rules.feasible(self, self.rules)
        else:
            out = self._feasible_python()
        if not handoffs_offered(self.scene):
            out = {t: why for t, why in out.items() if not t.startswith(HANDOFF_TASKS)}
        return out

    def _feasible_python(self) -> dict[str, str]:
        """The Python rules (the default path; mirrored by configs/tasks/fruit-skewer/engine)."""
        st = self.state or self.observe()
        sk, pieces, stock = st["skewers"], st["pieces"], st["stock"]
        person = st["person_holds"]
        held = next((n for n in person if n in sk), None)
        hands_full = len([n for n in person if n in pieces]) + (1 if held else 0) >= 2
        piece_in_hand = any(n in pieces for n in person)
        out: dict[str, str] = {}
        for n in PERSON_SKEWERS:
            k = n.rsplit("_", 1)[1]
            s = sk.get(n)
            if s is None:
                continue
            why = ""
            on_table = TABLE_PICK and not s["stack"] and (
                s["where"] == "table" or (s["where"] in HOLDERS and not table_skewer_reason(self.scene, n)))
            if held:
                why = f"you already hold {held}"
            elif on_table:
                why = table_skewer_reason(self.scene, n)
            elif s["stack"] or s["where"] not in PERSON_SKEWER_HOMES:
                why = f"{n} is not lying empty on your board" + (
                    " or standing in your holder"
                    if self.scene.body("holder_person") >= 0 or self.scene.body("holder_shared") >= 0 else ""
                )
            elif s["where"] in HOLDERS and holder_lean_reason(self.scene, n):
                why = holder_lean_reason(self.scene, n)
            elif piece_in_hand:
                why = "a hand still holds a piece"
            out[f"PickSkewer_{k}"] = why
            hk = f"_{k}"
            if held != n:
                for task in ("TakeOffTop", "ServeSkewer", "HandSkewerToRobot", "TakePieceFromSaucer"):
                    out[task + hk] = f"you do not hold {n}"
                for f in FRUITS:
                    out[f"SkewerPiece_{f}{hk}"] = f"you do not hold {n}"
                continue
            out[f"ServeSkewer{hk}"] = ""
            out[f"HandSkewerToRobot{hk}"] = ""
            out[f"TakeOffTop{hk}"] = "" if s["stack"] else f"{n} has nothing on it"
            free_hand = not hands_full
            for f in FRUITS:
                on_board = BOARD_PIECES and any(p["kind"] == f and p["where"] == "board_person" for p in pieces.values())
                on_board = on_board or (rec.ENABLED and rec.loose_counts(pieces).get(f, 0) > 0)
                on_board = on_board or (ROBOT_BOARD_PIECES and any(
                    p["kind"] == f and p["where"] == ROBOT_BOARD and robot_board_in_reach(self.scene, n)
                    for n, p in pieces.items()))  # fmt: skip
                why = "" if stock.get(f, 0) > 0 or on_board else f"no {f} left in its bowl"
                if not free_hand:
                    why = "your other hand is not free"
                out[f"SkewerPiece_{f}{hk}"] = why
            on = [p for p in st["saucer"] if p not in st["robot_holds"]]
            out[f"TakePieceFromSaucer{hk}"] = "" if on and free_hand else ("no piece lies on the saucer" if not on else
                                                                           "your other hand is not free")  # fmt: skip
        offered = [n for n in sk if robot_offers(self.scene, n)]
        out["TakeSkewerFromRobot"] = ("" if offered and not held else ("you already hold a skewer" if held else
                                                                       "the robot holds no skewer out"))  # fmt: skip
        for f in FRUITS:
            if not self.scene.has_saucer():
                out[f"PutPieceOnSaucer_{f}"] = "there is no hand-over saucer"
            elif st["saucer"]:
                out[f"PutPieceOnSaucer_{f}"] = "the saucer already holds a piece"
            elif stock.get(f, 0) <= 0:
                out[f"PutPieceOnSaucer_{f}"] = f"no {f} left in its bowl"
            elif hands_full or piece_in_hand:
                out[f"PutPieceOnSaucer_{f}"] = "no free hand"
            else:
                out[f"PutPieceOnSaucer_{f}"] = ""
        return out

    def can_start(self) -> list[str]:
        return [t for t, why in self.feasible().items() if not why]

    @staticmethod
    def notes(task: str) -> str:
        """A caveat for a skill that can start but is less reliable (kiwi: a cross-body pick)."""
        return next((why for f, why in UNRELIABLE.items() if f in task), "")

    def park_kind(self, kind: str) -> list[str]:
        """Take the pieces of ``kind`` still in its bowl off the table (moved under the floor, frozen)."""
        m, d = self.model, self.data
        out = []
        for name, p in (self.state or self.observe())["pieces"].items():
            if p["kind"] != kind or p["where"] != f"bowl:{kind}":
                continue
            b = self.scene.body(name)
            jnt = int(m.body_jntadr[b])
            if jnt < 0 or m.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            qa, va = int(m.jnt_qposadr[jnt]), int(m.jnt_dofadr[jnt])
            d.qpos[qa : qa + 3] = np.array([0.0, 0.0, -5.0]) + 0.05 * len(out)
            d.qvel[va : va + 6] = 0.0
            for sub in range(m.nbody):
                if int(m.body_rootid[sub]) == b:
                    self._parked_bodies.append((sub, float(m.body_gravcomp[sub])))
                    m.body_gravcomp[sub] = 1.0
            out.append(name)
        mujoco.mj_forward(m, d)
        return out

    def record(self) -> dict:
        st = self.state or self.observe()
        return dict(t=st["t"], skewers={n: dict(where=s["where"], stack=s["stack"]) for n, s in st["skewers"].items()},
                    stock={k: v for k, v in st["stock"].items() if v}, saucer=st["saucer"],
                    held=dict(person=st["person_holds"], robot=st["robot_holds"]),
                    loose={n: p["where"] for n, p in st["pieces"].items() if p["where"] not in ("skewer",)
                           and not p["where"].startswith("bowl:")}, verdict=st["verdict"],
                    state=self.skewer_state().to_json(), target=scoring_view(self.profile),
                    stock_has_held=True)  # fmt: skip


__all__ = ["FruitSkewerState"]
