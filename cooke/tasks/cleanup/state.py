"""Kitchen Cleanup observer and State Engine front end (the cleanup family's counterpart of state_base.StateBase).

``CleanupState`` reads the MuJoCo state into the observed fields that ``cleanup.rules.observed_facts`` turns into
facts, and answers the State Engine questions the runners and the skill executor ask, with the same signatures as
``StateBase``: ``observe()``, ``snapshot()``, ``task_evaluation()``, ``start_evaluation()``, ``goal()`` (I1 snapshots,
I5 evaluations). It never moves a body and never asserts an effect it did not measure.

Measurements (world frame; every box is the object's collision bounding box at its start pose, carried by its body):

- **where**: the place an object rests in or on (``places`` in task.yaml: ``inside`` = centre over the place's
  footprint and bottom below its rim, optionally low in it (``max_bottom``) and standing on edge (``pose``); ``on`` = centre over the footprint, bottom between the place's floor and
  ``stack_h`` above its top, so an object on the tray's floor, below its rim, and a stack on the tray both count),
  else "board"/"table" when it lies on them, else None (held, moving, in the air).
  An object counts only once it is released and settled (speed below ``SETTLED`` for ``DWELL`` s).
- **bowl_contents**: leftover pieces whose centre is over a bowl's (or a plate's) footprint, not lower than its floor.
- **crumbs**: the bin or the dustpan a crumb is in (a place of the ``dustbin`` / ``dustpan`` group), "floor" when
  fallen off the worktop, else "loose".
- **zone_blockers / stain_blockers**: objects of a blocking class lying over a crumb zone's box, or within the towel's
  reach of a stain (``wipe.clear_m`` round its centre).
- **stains**: wiped fraction per stain from the wipe effect (effects/cleanup.py); None while no effect is attached.
- **tools_home**: a tool resting, released, within its ``home_tol`` of its start position, or (``home``: a place) in
  the place it belongs in.
- **holders**: from the skill executors (``set_carrier``: their kinematic grasps) and, for the robot, finger contacts
  (``set_robot_hands``).
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from cooke.state_engine.core.engine import (
    EvaluationResult,
    RuntimeContext,
    StateEngine,
    StateSnapshot,
)
from cooke.state_engine.core.schema import Recipe

from . import rules as cr

PREFIX = "prop_"
SETTLED = 0.03
DWELL = 0.3
WORKTOP_Z = -0.015
NEAR_SURFACE = 0.05
SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)


def _subtree(model, root: int) -> list[int]:
    out = [root]
    seen = {root}
    for b in range(root + 1, model.nbody):
        if int(model.body_parentid[b]) in seen:
            out.append(b)
            seen.add(b)
    return out


class CleanupState:
    """See the module docstring. ``objects``: the layout's ``objects`` section; ``spec``: cleanup.rules.load_spec()."""

    family = "cleanup"

    def __init__(self, model, data, spec: dict, objects: dict):
        self.model, self.data, self.spec = model, data, spec
        scratch = mujoco.MjData(model)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, scratch, 0)
        mujoco.mj_forward(model, scratch)
        self.records: dict[str, dict] = {}
        for name, spec_obj in objects.items():
            if not isinstance(spec_obj, dict) or spec_obj.get("removed"):
                continue
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)
            if body < 0:
                continue
            root = int(model.body_rootid[body]) if model.body_rootid[body] > 0 else body
            tree = set(_subtree(model, root))
            geoms = [g for g in range(model.ngeom)
                     if model.geom_bodyid[g] in tree and (model.geom_contype[g] or model.geom_conaffinity[g])]  # fmt: skip
            if not geoms:
                continue
            pts = []
            for g in geoms:
                c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
                pts.append(scratch.geom_xpos[g] + (c + SIGNS * h) @ scratch.geom_xmat[g].reshape(3, 3).T)
            pts = np.concatenate(pts)
            local = (pts - scratch.xpos[root]) @ scratch.xmat[root].reshape(3, 3)
            lo, hi = local.min(axis=0), local.max(axis=0)
            if scratch.xpos[root][0] > 5 or scratch.xpos[root][2] < -0.5:
                continue
            free = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{PREFIX}{name}_free") >= 0
            self.records[name] = dict(name=name, body=root, geoms=geoms, lo=lo, hi=hi, corners=lo + (SIGNS + 1) / 2 * (hi - lo),
                                      free=free, asset=str(spec_obj.get("asset") or spec_obj.get("kind") or ""))  # fmt: skip
        bodied = [p for p, cfg in spec["places"].items() if (cfg or {}).get("mode") != "area"]
        missing = [n for n in [*spec["objects"], *bodied, *spec["tools"], *spec["stains"]] if n not in self.records]
        if missing:
            raise ValueError(f"the layout lacks task objects or places: {', '.join(sorted(missing))}")
        self.crumb_names = sorted((n for n in self.records if n.startswith(spec["crumbs"]["prefix"])),
                                  key=lambda n: int(n.rsplit("_", 1)[1]))  # fmt: skip
        self.board = next((n for n in spec.get("fixed", ()) if n in self.records), None)
        classes = {n: o["class"] for n, o in spec["objects"].items()}
        movable = [*spec["objects"], *spec["tools"], *self.crumb_names]
        self.items = []
        for name in movable:
            rec = self.records[name]
            if not rec["free"]:
                continue
            kind = classes.get(name) or ("tool" if name in spec["tools"] else "crumb")
            label = (spec["objects"].get(name) or {}).get("label", name.replace("_", " "))
            self.items.append(dict(name=name, asset=rec["asset"], kind=kind, ingredient=label, colour=None,
                                   body=rec["body"], geoms=rec["geoms"], lo=rec["lo"], hi=rec["hi"], spicy=False,
                                   start=self._box(name, scratch)[2]))  # fmt: skip
        self.item_bodies = np.array([it["body"] for it in self.items], dtype=int)
        self.item_centres = np.array([(it["lo"] + it["hi"]) / 2 for it in self.items]).reshape(-1, 3)
        self.serving_plate = None
        self.profile: dict = {}
        self.capture_start(scratch)
        self._carrier = None
        self._robot_hands = None
        self.effects = None
        self.tick = 0
        self.state: dict = {}
        self._last_pos: dict[str, np.ndarray] = {}
        self._last_t: float | None = None
        self._still_since: dict[str, float | None] = {}
        self.events: list[dict] = []
        self.engine = StateEngine(Recipe(spec["name"], cr.goal_facts(spec), {}))

    def capture_start(self, data=None) -> None:
        """Record the start: each tool's home and each crumb's zone, from ``data`` (default: the live state; the
        runners call it once the scene has settled, so a tool that settles a little is still at home)."""
        d = self.data if data is None else data
        self.home = {t: self._box(t, d)[2].copy() for t in self.spec["tools"]}
        self.home_R = {t: d.xmat[self.records[t]["body"]].reshape(3, 3).copy() for t in self.spec["tools"]}
        self.crumb_zone = {c: self._zone_of(self._box(c, d)[2]) for c in self.crumb_names}
        self.start_done = None

    def set_carrier(self, fn) -> None:
        """``fn() -> {object: (actor, side)}``: what the skill executors hold right now (their welds)."""
        self._carrier = fn

    def set_robot_hands(self, fn) -> None:
        """``fn() -> {object: (actor, side)}``: what the robot's fingers hold (contact based)."""
        self._robot_hands = fn

    def robot_holds(self, name: str) -> str | None:
        """The robot hand whose fingers hold ``name`` now, else None. ``holders`` names the person first while both
        hold it (a hand-over); the person's TakeFromRobot waits on this for the robot's hand to open."""
        who = (self._robot_hands() or {}).get(name) if self._robot_hands is not None else None
        return str(who[1]) if who else None

    def set_effects(self, effects) -> None:
        """The sweep/wipe effects (cleanup_effects.CleanupEffects): the source of the stain fractions."""
        self.effects = effects

    def set_fixtures(self, ff) -> None:
        self.fixtures = ff

    def set_profile(self, profile) -> None:
        self.profile = dict(profile or {})

    def _box(self, name: str, data=None):
        """(lo, hi, centre) of an object's world bounding box."""
        d = self.data if data is None else data
        rec = self.records[name]
        b = rec["body"]
        pts = d.xpos[b] + rec["corners"] @ d.xmat[b].reshape(3, 3).T
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return lo, hi, (lo + hi) / 2

    def _zone_of(self, point) -> str | None:
        for zone, z in self.spec["crumbs"]["zones"].items():
            x0, x1, y0, y1 = z["box"]
            if x0 <= point[0] <= x1 and y0 <= point[1] <= y1:
                return zone
        return None

    def _pan_entry(self, crumb: str, inside, boxes: dict, pans: list):
        """task.yaml ``crumbs.pan_entry: open_edge`` (v13): a crumb counts as in a dustpan only once it came in
        through the pan's open edge (at the last observation it lay in front of the edge and within the mouth's width)
        or from above (dropped in over the walls); one that turned up inside any other way (through a wall) is loose,
        recorded in ``pan_leaks``. Returns the place the crumb counts in (``inside`` or None)."""
        last = getattr(self, "_pan_last", None)
        if last is None:
            last = self._pan_last, self._pan_ok, self.pan_leaks = {}, {}, []
            last = self._pan_last
        now = {}
        for pan in pans:
            pb = self.records[(self.spec["places"][pan] or {}).get("body", pan)]["body"]
            now[pan] = (boxes[crumb][2] - self.data.xpos[pb]) @ self.data.xmat[pb].reshape(3, 3)
        before = last.get(crumb)
        last[crumb] = now
        if inside not in now:
            self._pan_ok.pop(crumb, None)
            return inside
        if self._pan_ok.get(crumb) == inside:
            return inside
        x0, x1, y0, y1, z0, z1 = self.spec["places"][inside]["local_box"]
        q = None if before is None else before.get(inside)
        if q is not None and ((q[0] < x0 and y0 <= q[1] <= y1) or q[2] > z1):
            self._pan_ok[crumb] = inside
            return inside
        if not self.pan_leaks or self.pan_leaks[-1]["crumb"] != crumb:
            self.pan_leaks.append(dict(t=round(float(self.data.time), 2), crumb=crumb, pan=inside,
                                       last=None if q is None else [round(float(v), 4) for v in q]))  # fmt: skip
        return None

    def _in_place(self, name: str, place: str, boxes: dict) -> bool:
        cfg = self.spec["places"][place]
        if cfg["mode"] == "area":
            if name not in (cfg.get("for") or ()):
                return False
            x0, x1, y0, y1 = cfg["box"]
            c = boxes[name][2]
            return x0 <= c[0] <= x1 and y0 <= c[1] <= y1
        body = cfg["body"]
        if body == name:
            return False
        lo, hi, c = boxes[name]
        if cfg["mode"] == "local":
            pb = self.records[body]["body"]
            q = (c - self.data.xpos[pb]) @ self.data.xmat[pb].reshape(3, 3)
            x0, x1, y0, y1, z0, z1 = cfg["local_box"]
            return x0 <= q[0] <= x1 and y0 <= q[1] <= y1 and z0 <= q[2] <= z1
        plo, phi, _ = boxes[body]
        m = float(cfg.get("margin", 0.0))
        if cfg.get("pose") == "upright":
            c = self._lower_end(name)
        rec = self.records[body]
        R = self.data.xmat[rec["body"]].reshape(3, 3)
        q = (np.asarray(c, float) - self.data.xpos[rec["body"]]) @ R
        llo, lhi = rec["lo"], rec["hi"]
        over = llo[0] + m <= q[0] <= lhi[0] - m and llo[1] + m <= q[1] <= lhi[1] - m
        if not over:
            return False
        if cfg["mode"] == "inside":
            if not plo[2] - 0.01 <= lo[2] <= phi[2] + float(cfg.get("rim_tol", 0.0)):
                return False
            if "max_bottom" in cfg and lo[2] > plo[2] + float(cfg["max_bottom"]):
                return False
            if cfg.get("pose") == "on_edge":
                return abs(float(self.data.xmat[self.records[name]["body"]].reshape(3, 3)[2, 2])) < 0.5
            if cfg.get("pose") == "upright":
                return self._long_axis_tilt_deg(name) <= float(cfg.get("upright_deg", 35.0))
            return True
        if not plo[2] - float(cfg.get("floor_tol", 0.01)) <= lo[2] <= phi[2] + float(cfg.get("stack_h", 0.1)):
            return False
        if cfg.get("pose") == "upright":
            return self._long_axis_tilt_deg(name) <= float(cfg.get("upright_deg", 35.0))
        return True

    def _lower_end(self, name: str) -> np.ndarray:
        """The world point at the lower end of the object's longest side (its box's middle, 1 cm in from the end)."""
        rec = self.records[name]
        axis = int(np.argmax(rec["hi"] - rec["lo"]))
        R = self.data.xmat[rec["body"]].reshape(3, 3)
        mid = (rec["lo"] + rec["hi"]) / 2
        half = (rec["hi"][axis] - rec["lo"][axis]) / 2 - 0.01
        ends = []
        for sign in (-1.0, 1.0):
            local = mid.copy()
            local[axis] += sign * half
            ends.append(self.data.xpos[rec["body"]] + R @ local)
        return min(ends, key=lambda p: float(p[2]))

    def _long_axis_tilt_deg(self, name: str) -> float:
        rec = self.records[name]
        axis = int(np.argmax(rec["hi"] - rec["lo"]))
        up = abs(float(self.data.xmat[rec["body"]].reshape(3, 3)[2, axis]))
        return float(np.degrees(np.arccos(min(1.0, up))))

    def observe(self) -> dict:
        d, spec = self.data, self.spec
        now = float(d.time)
        boxes = {n: self._box(n) for n in self.records}
        holders: dict[str, list] = {}
        for source in (self._carrier, self._robot_hands):
            if source is not None:
                for name, who in (source() or {}).items():
                    holders.setdefault(name, [str(who[0]), str(who[1])])
        dt = None if self._last_t is None else now - self._last_t
        if dt is None or dt > 0:
            self._speed = {
                n: (
                    0.0
                    if dt is None or n not in self._last_pos
                    else float(np.linalg.norm(boxes[n][2] - self._last_pos[n])) / dt
                )
                for n in self.records
            }
            self._last_pos = {n: boxes[n][2].copy() for n in self.records}
            self._last_t = now
        speed = self._speed
        settled = {}
        for name in self.records:
            still = speed.get(name, 0.0) < SETTLED and name not in holders
            since = self._still_since.get(name)
            since = (since if since is not None else now) if still else None
            self._still_since[name] = since
            settled[name] = since is not None and now - since >= DWELL - 1e-9
        places = list(spec["places"])
        movable = [*spec["objects"], *spec["tools"], *self.crumb_names]
        where = {}
        for name in movable:
            if name in holders or not settled.get(name, False):
                where[name] = None
                continue
            place = next((p for p in places if self._in_place(name, p, boxes)), None)
            if place is None:
                lo, _, c = boxes[name]
                if self.board is not None:
                    blo, bhi, _ = boxes[self.board]
                    if blo[0] <= c[0] <= bhi[0] and blo[1] <= c[1] <= bhi[1] and lo[2] <= bhi[2] + 0.03:
                        place = "board"
                if place is None and WORKTOP_Z - 0.03 <= lo[2] <= WORKTOP_Z + 0.03:
                    place = "table"
            where[name] = place
        contents = {}
        leftovers = cr.objects_of(spec, "leftover")
        for bowl in cr.objects_of(spec, "bowl", "plate"):
            blo, bhi, _ = boxes[bowl]
            inside = []
            for piece in leftovers:
                lo, _, c = boxes[piece]
                if (
                    blo[0] <= c[0] <= bhi[0]
                    and blo[1] <= c[1] <= bhi[1]
                    and lo[2] >= blo[2] - 0.005
                    and lo[2] <= bhi[2] + 0.04
                ):
                    inside.append(piece)
            contents[bowl] = inside
        crumbs = {}
        holding = [*cr.bins(spec), *cr.pans(spec)]
        entry = spec["crumbs"].get("pan_entry") == "open_edge"
        for c in self.crumb_names:
            lo = boxes[c][0]
            inside = next((p for p in holding if self._in_place(c, p, boxes)), None)
            if entry:
                inside = self._pan_entry(c, inside, boxes, cr.pans(spec))
            if inside is not None:
                crumbs[c] = inside
            elif lo[2] < WORKTOP_Z - 0.10:
                crumbs[c] = "floor"
            else:
                crumbs[c] = "loose"
        blocking = set(cr.objects_of(spec, *spec["crumbs"]["blockers"]))

        def lying_over(x0, x1, y0, y1):
            out = []
            for name in sorted(blocking):
                if name in holders:
                    continue
                lo, hi, _ = boxes[name]
                if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1:
                    continue
                if lo[2] > WORKTOP_Z + NEAR_SURFACE:
                    continue
                if where.get(name) in spec["places"]:
                    continue
                out.append(name)
            return out

        zone_blockers = {z: lying_over(*cfg["box"]) for z, cfg in spec["crumbs"]["zones"].items()}
        stain_blockers = {}
        clear = float(spec["wipe"].get("clear_m", 0.0))
        for stain in spec["stains"]:
            c = boxes[stain][2]
            stain_blockers[stain] = lying_over(c[0] - clear, c[0] + clear, c[1] - clear, c[1] + clear)
        stains = None if self.effects is None else {s: self.effects.wiped_fraction(s) for s in spec["stains"]}
        tools_home = {}
        for tool, cfg in spec["tools"].items():
            if cfg.get("home"):
                tools_home[tool] = bool(tool not in holders and where.get(tool) == cfg["home"])
                continue
            c = boxes[tool][2]
            tools_home[tool] = bool(tool not in holders and settled.get(tool, False)
                                    and np.linalg.norm(c[:2] - self.home[tool][:2]) <= float(cfg["home_tol"]))  # fmt: skip
        aligned = {}
        for name, cfg in (spec.get("align") or {}).items():
            b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)
            if b < 0:
                continue
            al = getattr(self.effects, "align", None)
            if al is not None and name in al.things:
                heading = math.degrees(al.yaw(name))
            else:
                R = d.xmat[b].reshape(3, 3)
                heading = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            off = (heading - float(cfg["yaw_deg"])) % 180.0
            aligned[name] = bool(min(off, 180.0 - off) <= float(cfg.get("tol_deg", 2.0)))
        state = dict(t=now, holders=holders, where=where, bowl_contents=contents, crumbs=crumbs,
                     crumb_zone=dict(self.crumb_zone), zone_blockers=zone_blockers, stain_blockers=stain_blockers,
                     stains=stains, tools_home=tools_home, aligned=aligned)  # fmt: skip
        self._log_changes(state)
        self.state = state
        self.tick += 1
        return state

    def _log_changes(self, state: dict) -> None:
        """Placement/crumb/stain changes as engine events (the cleanup timeline for the metrics)."""
        old = self.state or {}
        now = state["t"]
        for name, place in state["where"].items():
            if place and (old.get("where") or {}).get(name) != place:
                self.events.append(dict(t=now, event="at", object=name, place=place))
        for c, loc in state["crumbs"].items():
            if (old.get("crumbs") or {}).get(c) not in (None, loc):
                self.events.append(dict(t=now, event="crumb", object=c, place=loc))
        for s, f in (state.get("stains") or {}).items():
            before = float(((old.get("stains") or {}) or {}).get(s, 0.0))
            if f >= float(self.spec["wipe"]["coverage"]) > before:
                self.events.append(dict(t=now, event="clean", object=s))

    def facts(self, state: dict | None = None) -> set[tuple]:
        return cr.observed_facts(self.state if state is None else state, self.spec)

    def snapshot(self, scope: str = "live") -> StateSnapshot:
        state = dict(self.state)
        return StateSnapshot(observed=state, scope=scope, facts=frozenset(self.facts(state)),
                             unknown_predicates=cr.unknown_predicates(state), snapshot_id=f"{scope}:{self.tick}")  # fmt: skip

    def candidate_snapshot(self, *args, **kwargs):
        raise NotImplementedError("the clean-up has no PnP candidate evaluation")

    def task_evaluation(self, task: str, info: dict, scope: str = "live", snapshot: StateSnapshot | None = None):
        """I5: does ``task``'s success hold now (bound by ``info``)? unknown for a kind without a template."""
        snapshot = snapshot or self.snapshot(scope)
        grounded = cr.grounded_task(str(info.get("actor", "actor")), task, info, self.spec)
        if grounded is None:
            fact = ("defined_task", task)
            return EvaluationResult(None, snapshot.scope, (), (fact,), snapshot.snapshot_id,
                                    info.get("execution_id"), info.get("attempt_id"))  # fmt: skip
        return self.engine.evaluate(grounded.success, snapshot, execution_id=info.get("execution_id"),
                                    attempt_id=info.get("attempt_id"))  # fmt: skip

    def task_status(self, task: str, info: dict, **kw):
        return self.task_evaluation(task, info, **kw)

    def start_evaluation(self, task, info, snapshot=None, *, occupied=(), committed=()):
        """Admission: the template's preconditions, every manipulated object released by everyone else (but the
        actor a hand-over takes it from, ``info["take_from"]``), every resource free, and the task not already
        satisfied."""
        snapshot = snapshot or self.snapshot()
        actor = str(info.get("actor", "actor"))
        grounded = cr.grounded_task(actor, task, info, self.spec)
        if grounded is None:
            return EvaluationResult(None, snapshot.scope, (), (("defined_task", task),), snapshot.snapshot_id)
        holders = (snapshot.observed or {}).get("holders") or {}
        conditions = list(grounded.pre)
        for name in cr.manipulated_items(info):
            who = holders.get(name)
            if who and who[0] != actor and who[0] != info.get("take_from"):
                conditions.append(("released", name))
        conditions += [("available", r) for r in grounded.resources]
        facts = set(snapshot.facts)
        done = self.engine.evaluate(grounded.success, snapshot).satisfied is True
        if not done:
            facts.add(("not_satisfied", task))
        conditions.append(("not_satisfied", task))
        snap = StateSnapshot(snapshot.observed, snapshot.scope, frozenset(facts), snapshot.unknown_predicates,
                             snapshot.snapshot_id, snapshot.context)  # fmt: skip
        ctx = RuntimeContext([actor], set(), set(occupied))
        return self.engine.evaluate(conditions, snap, ctx)

    def goal(self, profile=None, final: bool = True, snapshot: StateSnapshot | None = None):
        snapshot = snapshot or self.snapshot()
        return self.engine.evaluate(cr.goal_facts(self.spec), snapshot)

    def progress(self, state: dict | None = None) -> dict:
        """Subgoal progress (M2): satisfied goal facts over all, overall and per category."""
        facts = self.facts(state)
        groups = cr.goal_groups(self.spec)
        per = {g: dict(done=sum(f in facts for f in fs), total=len(fs)) for g, fs in groups.items()}
        goal = cr.goal_facts(self.spec)
        done = [f for f in goal if f in facts]
        if self.start_done is None and self.state:
            self.start_done = [f for f in goal if f in facts]
        start = set(self.start_done or ())
        work = [f for f in goal if f not in start]
        gained = [f for f in work if f in facts]
        return dict(fraction=len(done) / len(goal), done=len(done), total=len(goal), groups=per,
                    work_fraction=len(gained) / max(len(work), 1), work_done=len(gained), work_total=len(work),
                    missing=[" ".join(f) for f in goal if f not in facts])  # fmt: skip

    def cleaning_quality(self, state: dict | None = None) -> dict:
        """S2: crumb removal, stain removal, correct placement, dish stacking, tool return."""
        state = self.state if state is None else state
        crumbs = state.get("crumbs") or {}
        n = max(len(crumbs), 1)
        stains = state.get("stains") or {}
        where = state.get("where") or {}
        objs = self.spec["objects"]
        dishes = [x for x, o in objs.items() if o["class"] in ("bowl", "plate")]
        bins, pans = set(cr.bins(self.spec)), set(cr.pans(self.spec))

        def placed(x):
            return where.get(x) in cr.members(self.spec, objs[x]["dest"])

        return dict(
            crumbs_in_bin=sum(v in bins for v in crumbs.values()) / n,
            crumbs_collected=sum(v in bins | pans for v in crumbs.values()) / n,
            crumbs_on_floor=sum(v == "floor" for v in crumbs.values()),
            stain_removal=(sum(min(1.0, float(v)) for v in stains.values()) / max(len(stains), 1)) if stains else None,
            correct_placement=sum(placed(x) for x in objs) / len(objs) if objs else None,
            dishes_stacked=sum(placed(x) for x in dishes) / max(len(dishes), 1),
            tools_returned=sum(bool((state.get("tools_home") or {}).get(t)) for t in self.spec["tools"]) / len(self.spec["tools"]),
        )  # fmt: skip

    def report(self) -> dict:
        return dict(
            family="cleanup", progress=self.progress(), quality=self.cleaning_quality(), events=self.events[-400:],
            pan_leaks=list(getattr(self, "pan_leaks", [])),
        )

    def score(self, *args, **kwargs) -> dict:
        prog = self.progress()
        return dict(success=prog["done"] == prog["total"], progress=prog["fraction"])

    def observation_view(self) -> dict[str, Any]:
        """What a person agent may be told about the table (no evaluator-only internals): counts and places."""
        st = self.state
        crumbs = st.get("crumbs") or {}
        return dict(
            loose_crumbs={z: sum(1 for c, zz in st["crumb_zone"].items() if zz == z and crumbs.get(c) == "loose")
                          for z in self.spec["crumbs"]["zones"]},
            dustpan_crumbs=sum(v in cr.pans(self.spec) for v in crumbs.values()),
            stains_left=[s for s in self.spec["stains"] if (st.get("stains") or {}).get(s, 0.0) < float(self.spec["wipe"]["coverage"])],
            held={k: v[0] for k, v in (st.get("holders") or {}).items()},
        )  # fmt: skip
