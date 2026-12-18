"""Kitchen Cleanup decision step: what the actor may do now (the core State Engine) and what it does (a policy).

Each decision grounds every task of the actor's skill catalogue with the executor's own bindings (a dry plan:
``CleanupAdapter.plan``; a task that cannot be planned now is blocked with the planner's reason), builds a core
``Recipe`` of those ``AtomicTask``s in the spec's schedule order, and asks the core engine
(``state_engine.core.engine.StateEngine.executable`` through ``execution.schedulers.assign_idle_agents_ex``) which are
executable on the observed facts. A selector picks one of them only (it never makes an infeasible task feasible):

- ``engine_selector``: the core ``BaselineBranchPolicy`` (declaration order = the spec's ``schedule_order``): zero
  model calls.
- ``QwenSelector``: the local Qwen server (``serve_qwen35_vllm.py``'s ``POST /generate``; no paid API) picks from the
  executable list, given what a person of the household knows (``cleanup.rules.instructions``: task.yaml's
  ``rules_text`` and the household's sauce sorting), the public observation
  (``CleanupState.observation_view``) and the executable tasks' descriptions. Never the ground truth's internals.

The chosen task is admitted by ``CleanupState.start_evaluation`` (its preconditions, the objects released by every
other actor, its resources free, not already done) at the moment it starts, then played by the skill executor.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict

import numpy as np

from cooke.state_engine.core.engine import RuntimeContext, StateEngine
from cooke.state_engine.core.policy import BaselineBranchPolicy, Preferences
from cooke.state_engine.core.schema import Recipe
from cooke.state_engine.execution.schedulers import assign_idle_agents_ex

from . import rules as cr
from cooke.human.human_skills import SkillError

MAX_FAILS = 2
MAX_FAILS_TOTAL = 4
FAIL_MOVED_M = 0.05
REACH_AHEAD_M = 0.78
REACH_SIDE_M = 0.75
REACH_FAR_M = 0.98
DISPLACED_M = 0.05
FLOOR_Z = -0.115
BIN_IN_M = 0.03
DISH_RIM_IN_M = 0.03
SPACE_MARGIN_M = 0.10
PARTNER_DEST_AHEAD_M = 0.62
FACT_SETTLE_S = 1.0


def task_points(engine, spec: dict, info: dict) -> list:
    """(name, world point) of everything a task touches: its objects where they are now, a tool by its grab point
    (where the hand goes: in one run the broom left 0.82 m ahead by its middle had its grab point 0.77 m ahead,
    and the person took it and swept), the destination (a tool's home), the stain, the zone's loose crumbs (else the
    corners of its box: the far corner of the board's far half, 0.80 m ahead, kept the person off it in the pair
    although its crumbs lay in his reach)."""
    from .skills import TOOL_GRABS, grab_local, local_point

    names = cr.manipulated_items(info) | set(info.get("contents", ())) | {info.get("place") or info.get("dest"),
                                                                          info.get("stain")}  # fmt: skip

    def at(n):
        if n in spec["tools"] and n in TOOL_GRABS and engine.records[n].get("free"):
            return np.asarray(local_point(engine, n, grab_local(engine, n)), float)
        return np.asarray(engine._box(n)[2], float)

    points = [(n, at(n)) for n in sorted(x for x in names if x and x in engine.records)]
    dest = info.get("place") or info.get("dest")
    if dest == "home" and info.get("tool") in getattr(engine, "home", {}):
        points.append((f"{info['tool']} home", np.asarray(engine.home[info["tool"]], float)))
    if (spec["places"].get(dest) or {}).get("mode") == "area":
        x0, x1, y0, y1 = spec["places"][dest]["box"]
        points.append((dest, np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])))
    zone = (spec["crumbs"]["zones"].get(info.get("zone")) or {}).get("box") if info.get("zone") and not info.get(
        "stain") else None  # fmt: skip
    if zone:
        st = getattr(engine, "state", None) or {}
        loose = [c for c, z in (st.get("crumb_zone") or {}).items()
                 if z == info["zone"] and (st.get("crumbs") or {}).get(c) == "loose" and c in engine.records]  # fmt: skip
        if loose:
            points += [(f"zone {info['zone']} ({c})", np.asarray(engine._box(c)[2], float)) for c in sorted(loose)]
        else:
            x0, x1, y0, y1 = zone
            points += [(f"zone {info['zone']}", np.array([x, y, 0.0])) for x in (x0, x1) for y in (y0, y1)]
    return points


def reach_check(engine, spec: dict, model, data, dest_ahead: float | None = None, stance=None,
                far: float | None = None, either: bool = False):  # fmt: skip
    """``check(task, info) -> why not | None``: the task is out of the actor's reach when anything it touches
    (task_points) lies on the floor (under FLOOR_Z), or more than REACH_AHEAD_M ahead of the actor's base or
    REACH_SIDE_M beside it (``model``: the actor's own view, ``base`` is itself). ``dest_ahead``: a nearer limit for
    the destination, where the object is put down precisely. ``stance``: a callable giving his home stance and his
    stance now (world xy of his base,
    cleanup_common.stance_of): the reach is then measured from where his base stands at home, since every skill plans
    its steps from there (natural_human.plan_stance); None: from where his base stands now. From where he stood after
    a step the other side of the table was "out of reach" for good in two runs, stepped 0.20 m
    left or right for a sweep or a stack, the tray 0.79 m aside and the last bowl never stacked, no_progress at 25 and
    27/39. ``far``: how far ahead he reaches for what was moved from where it was (DISPLACED_M; REACH_FAR_M), else
    REACH_AHEAD_M for everything. The H-R runner gives both (a robot moves his things); the pair neither: measured from
    home, the partner's dish tray 0.63 m ahead was past his destination limit for the last 215 s and the pair took
    392 s instead of 363 (a perturbation regression run). ``either`` (the pair, with ``stance``): in reach from
    where his base stands now or from where it stands at home (his skills plan their steps from home): stood 17 cm
    aside and 4 cm back of his place after the tray, the brush in hand, his last zone's far corner was 0.80 m ahead and
    the brush's home 0.81 m, and the pair stopped at 21/28, no executable task (127 s)."""

    starts = {it["name"]: np.asarray(it["start"], float) for it in getattr(engine, "items", ()) if "start" in it}

    def displaced(name, base, R) -> bool:
        """Moved from where it belongs (a tool from its home, an object from where it started) by DISPLACED_M, or
        belonging within his standing reach (REACH_AHEAD_M, REACH_SIDE_M from ``base``, turned ``R``): he steps
        after it wherever it lies now."""
        origin = (getattr(engine, "home", None) or {}).get(name, starts.get(name))
        records = getattr(engine, "records", None) or {}
        if origin is None or name not in records:
            return False
        at = R.T @ (np.r_[np.asarray(origin, float)[:2], base[2]] - base)
        if at[0] <= REACH_AHEAD_M and abs(at[1]) <= REACH_SIDE_M:
            return True
        return float(np.linalg.norm(np.asarray(engine._box(name)[2], float)[:2] - np.asarray(origin)[:2])) > DISPLACED_M

    def floor_near(name, base) -> bool:
        """Whether ``name`` lies within cleanup.skills.FLOOR_WALK_M of the actor's base (the planner that bound the
        task ``from_floor`` checked that he can crouch for it, after a walk beyond FLOOR_REACH_M:
        cleanup.skills.floor_pickable)."""
        from .skills import FLOOR_WALK_M

        return float(np.linalg.norm(np.asarray(engine._box(name)[2], float)[:2] - base[:2])) <= FLOOR_WALK_M

    home = {}

    def check(task, info):
        b = model.body("base").id
        now, R = data.xpos[b].copy(), data.xmat[b].reshape(3, 3)
        R_now, base = R, now.copy()
        pair = stance() if stance is not None else None
        if pair is not None and pair[0] is not None and pair[1] is not None:
            if not home:
                base[:2] -= np.asarray(pair[1], float)[:2] - np.asarray(pair[0], float)[:2]
                home.update(xy=base[:2].copy(), R=R.copy())
            base[:2], R = home["xy"], home["R"]
        if not either:
            return check_from(task, info, base, R)
        why = check_from(task, info, now, R_now)
        return why if why is None or (np.allclose(base, now) and np.allclose(R, R_now)) else check_from(task, info, base, R)

    def check_from(task, info, base, R):
        b = model.body("base").id
        bins = set(cr.bins(spec))
        dishes = {n for n, o in spec["objects"].items() if o.get("class") in ("bowl", "plate")}
        contents = set(info.get("contents", ()))
        kind, _, variant = task.partition("_")
        for name, p in task_points(engine, spec, info):
            own = name[name.rindex("(") + 1 : -1] if name.startswith("zone ") and name.endswith(")") else name
            if float(p[2]) < FLOOR_Z:
                if info.get("from_floor") and name == variant and floor_near(name, data.xpos[b]):
                    continue
                return f"out of reach: {name} is on the floor"
            if far is not None and own in contents and info.get("item") in dishes:
                continue
            inset = BIN_IN_M if name in bins else DISH_RIM_IN_M if far is not None and name in dishes else None
            if inset is not None:
                lo, hi, _ = engine._box(name)
                near = np.clip(base[:2], lo[:2], hi[:2])
                inward = np.asarray(p, float)[:2] - near
                p = np.r_[near + inward * min(1.0, inset / max(float(np.linalg.norm(inward)), 1e-9)), p[2]]
            tol = ((spec.get("tools") or {}).get(own) or {}).get("home_tol")
            home_p = (getattr(engine, "home", None) or {}).get(own)
            if spec.get("keep_tools") and tol is not None and home_p is not None:
                hp = np.asarray(home_p, float)
                if float(np.linalg.norm(np.asarray(p, float)[:2] - hp[:2])) <= float(tol):
                    p = np.r_[hp[:2], np.asarray(p, float)[2]]
            rel = R.T @ (np.asarray(p, float) - base)
            dest = info.get("place") or info.get("dest")
            ahead = dest_ahead if dest_ahead is not None and name == dest else REACH_AHEAD_M
            if far is not None and name != dest and cr.far_reach_allowed(spec, own) and displaced(own, base, R):
                ahead = max(ahead, far)
            if rel[0] > ahead or abs(rel[1]) > REACH_SIDE_M:
                return f"out of reach: {name} is {rel[0]:.2f} m ahead, {abs(rel[1]):.2f} m aside"
        return None

    return check


def work_area(engine, spec: dict, model, data, info: dict):
    """The convex hull (world xy) of the actor's base and the task's points: where its arms go doing it. A sweep's
    strokes span its whole zone (its loose crumbs, task_points, are only where they lie), and squaring the board turns
    all of it (cleanup.skills.plan_align): those boxes count whole here, not in the reach check. (Pair, v10, the broom
    kept in hand: no longer fetched from its home at the board's far end, the person's sweep among the bowls
    covered only its crumbs, and the partner took the towel lying in that zone and turned the board beside it; a crumb
    went off the table, two came to rest at the pan out of his sweeping reach, and the zone stayed unswept.)"""
    pts = [np.asarray(data.xpos[model.body("base").id][:2], float)]
    pts += [p[:2] for _, p in task_points(engine, spec, info) if np.all(np.isfinite(p))]
    box = (spec["crumbs"]["zones"].get(info.get("zone")) or {}).get("box") if not info.get("stain") else None
    if box:
        x0, x1, y0, y1 = box
        pts += [np.array([x, y]) for x in (x0, x1) for y in (y0, y1)]
    item = info.get("item")
    if item in spec.get("align", {}) and item in engine.records:
        lo, hi = engine._box(item)[:2]
        pts += [np.array([x, y]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    return hull(np.array(pts))


def pair_yield_check(engine, spec: dict, other_skills, clock, other_label: str = "other person"):
    """Two people and the shared tools, first come, first served (task.yaml ``pair_yield``; v13): while
    the other person's running job takes one of the shared tools and he does not yet hold it away from its home (in
    his hand and more than ``away_m`` from where it lay), a job of this person that takes any of the shared tools
    waits, at most ``max_wait_s`` from when the other started reaching. The tools lie side by side in the middle row:
    two hands going for them at once met there. ``check(task, info) -> why not | None``; ``check.note()``: the line
    the person is told while he waits (None otherwise). No ``pair_yield`` in the spec: never blocks."""
    cfg = spec.get("pair_yield") or {}
    tools = set(cfg.get("tools") or ())
    away_m, max_wait_s = float(cfg.get("away_m", 0.12)), float(cfg.get("max_wait_s", 4.0))
    since: dict = {}

    def claim():
        cur = getattr(other_skills, "current", None)
        if not tools or cur is None or str(cur.get("task", "")).startswith("Recover_"):
            since.clear()
            return None
        wanted = sorted(cr.manipulated_items(cur.get("info") or {}) & tools)
        if not wanted:
            since.clear()
            return None
        tool = wanted[0]
        key = (cur.get("task"), tool)
        t = float(clock())
        since.setdefault(key, t)
        for k in [k for k in since if k != key]:
            since.pop(k)
        held = tool in getattr(other_skills.human, "attached", ())
        home = (getattr(engine, "home", None) or {}).get(tool)
        away = held and home is not None and float(np.linalg.norm(engine._box(tool)[2][:2] - np.asarray(home)[:2])) > away_m
        if away or t - since[key] >= max_wait_s:
            return None
        return tool

    def check(task, info):
        tool = claim()
        if tool is None or not (cr.manipulated_items(info) & tools):
            return None
        return f"the {other_label} is taking the {cr.name_of(spec, tool)}: wait a moment, then take your tool"

    def note():
        tool = claim()
        if tool is None:
            return None
        return (f"The {other_label} is reaching for the {cr.name_of(spec, tool)}: let them take it first, then go for the "
                "other tool or other work.")

    check.note = note
    return check


def space_check(engine, spec: dict, model, data, busy_areas: list):
    """``check(task, info) -> why not | None``: the task waits while its work area comes within SPACE_MARGIN_M of
    another actor's current one (``busy_areas``: [(label, hull)])."""

    def check(task, info):
        mine = work_area(engine, spec, model, data, info)
        for label, area in busy_areas:
            gap = _hull_gap(mine, area)
            if gap < SPACE_MARGIN_M:
                return f"the {label} is working there ({gap * 100:.0f} cm away)"
        return None

    return check


def hull(points):
    """Convex hull (counter-clockwise) of 2-D points (Andrew's monotone chain)."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _hull_gap(a, b) -> float:
    """Distance between two convex polygons (0 when they overlap)."""

    def inside(p, poly):
        if len(poly) < 3:
            return False
        e = np.roll(poly, -1, axis=0) - poly
        r = p - poly
        return bool(np.all(e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0] >= 0))

    def edges(poly):
        return list(zip(poly, np.roll(poly, -1, axis=0))) if len(poly) > 1 else [(poly[0], poly[0])]

    def seg_point(p, s0, s1):
        d = s1 - s0
        u = 0.0 if not d.any() else float(np.clip(np.dot(p - s0, d) / np.dot(d, d), 0.0, 1.0))
        return float(np.linalg.norm(p - (s0 + u * d)))

    def crosses(p0, p1, q0, q1):
        def orient(a, b, c):
            return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

        return orient(p0, p1, q0) * orient(p0, p1, q1) < 0 and orient(q0, q1, p0) * orient(q0, q1, p1) < 0

    if any(inside(p, b) for p in a) or any(inside(q, a) for q in b):
        return 0.0
    gap = np.inf
    for p0, p1 in edges(a):
        for q0, q1 in edges(b):
            if crosses(p0, p1, q0, q1):
                return 0.0
            gap = min(gap, seg_point(p0, q0, q1), seg_point(p1, q0, q1), seg_point(q0, p0, p1), seg_point(q1, p0, p1))
    return float(gap)


class FactMemory:
    """What the person has seen of the observed facts lately (the H-R runner updates it every tick).

    ``update(t, facts)``: the facts whose change has now held FACT_SETTLE_S (one that comes back sooner never counts:
    the no-progress timer); ``recent(facts)``: every one of them was seen within FACT_SETTLE_S before the last update (what
    he saw done a moment ago he does not undo: CleanupAgent's offer)."""

    def __init__(self, settle_s: float = FACT_SETTLE_S):
        self.settle_s = float(settle_s)
        self.t = None
        self.seen: dict = {}
        self.settled: set | None = None
        self.pending: dict = {}

    def update(self, t: float, facts) -> set:
        facts = set(facts)
        self.t = float(t)
        self.seen.update(dict.fromkeys(facts, self.t))
        if self.settled is None:
            self.settled = facts
            return set()
        for f in self.settled ^ facts:
            self.pending.setdefault(f, self.t)
        changed = set()
        for f, since in list(self.pending.items()):
            if (f in facts) == (f in self.settled):
                del self.pending[f]
            elif self.t - since >= self.settle_s - 1e-9:
                del self.pending[f]
                changed.add(f)
        self.settled ^= changed
        return changed

    def recent(self, facts) -> bool:
        return self.t is not None and all(self.t - self.seen.get(f, -np.inf) < self.settle_s for f in facts)


def engine_selector(recipe: Recipe):
    policy = BaselineBranchPolicy(recipe)

    def select(agent, offer, prefs, view, ctx):
        tid, why = policy.select_with_reason(agent, offer, prefs)
        return tid, why

    return select


class CleanupAgent:
    """One actor (``actor``: its label in the holders map) with its skill executor and the shared observer."""

    def __init__(self, actor: str, skills, engine, spec: dict, selector="engine", max_fails: int = MAX_FAILS,
                 reach=None):  # fmt: skip
        self.actor, self.skills, self.engine, self.spec = actor, skills, engine, spec
        self.reach = reach
        self.space = None
        self.pair_yield = None
        self.memory = None
        self.selector = selector
        self.max_fails = max_fails
        self.fails: dict[str, int] = {}
        self.total_fails: dict[str, int] = {}
        self.start_at: dict[str, np.ndarray | None] = {}
        self.fail_at: dict[str, np.ndarray | None] = {}
        self.start_obj: dict[str, str | None] = {}
        self.fail_obj: dict[str, str | None] = {}
        self.start_result = None
        self.broom_wait_since = None
        self.order = {t: k for k, t in enumerate(skills.tasks)}
        self.block_hold: dict[str, int] = {}
        self.done_count = 0

    def dry_plans(self) -> dict[str, tuple[dict | None, str]]:
        """task -> (bindings, '') if the executor can plan it now, else (None, why not). With the broom kept in hand
        between sweeps (cleanup.skills.KEEP_BROOM), only sweeping on with it or putting it back is offered, besides
        taking what the robot holds out (that, as any other job, puts the broom back first)."""
        from .skills import kept_broom, uses_broom

        h = self.skills.human
        kept = kept_broom(self.skills.scene, h)
        out = {}
        for task in self.skills.tasks:
            if kept is not None and not uses_broom(self.skills.scene, task) and not task.startswith("TakeFromRobot_"):
                out[task] = (None, f"the {kept[0]} is in hand: sweeping on with it or putting it back first")
                continue
            saved = (dict(h.grab_points), dict(h.group))
            try:
                _, info = self.skills.adapter.plan(task, self.skills.scene, h)
                why = self.reach(task, info) if self.reach is not None else None
                why = why or (self.space(task, info) if self.space is not None else None)
                why = why or (self.pair_yield(task, info) if self.pair_yield is not None else None)
                out[task] = (None, why) if why else (info, "")
            except SkillError as exc:
                out[task] = (None, str(exc))
            finally:
                h.grab_points, h.group = saved
        self.just_done(out)
        self.hold_wait(kept, out)
        return out

    def just_done(self, out) -> None:
        """A task whose success he saw hold a moment ago (``memory``: FactMemory, FACT_SETTLE_S) waits: the bread slice
        lying in the bin is not taken out to be put away because its fact dropped for a moment."""
        if self.memory is None:
            return
        facts = None
        for task, (info, why) in out.items():
            if info is None:
                continue
            grounded = cr.grounded_task(self.actor, task, info, self.spec)
            success = list(grounded.success) if grounded is not None else []
            if not success or not self.memory.recent(success):
                continue
            facts = self.engine.facts() if facts is None else facts
            if not all(f in facts for f in success):
                out[task] = (None, f"done a moment ago (within {self.memory.settle_s:g} s)")

    def hold_wait(self, kept, out) -> None:
        """With the broom in hand (``kept``) and a zone ready to sweep but for where another actor works now (the space
        check), he waits with it up to cleanup.skills.KEEP_WAIT_S before he puts it back: its ReturnTool is not offered
        meanwhile."""
        from .motion_settings import KEEP_WAIT_S
        from .tool_plans import sweepable

        ret = f"ReturnTool_{kept[0]}" if kept is not None else None
        waiting = []
        if ret is not None and ret in out and out[ret][0] is not None:
            facts = self.engine.facts()
            waiting = [t for t, (_, why) in out.items() if t.startswith("Sweep_") and "is working there" in (why or "")
                       and sweepable(self.skills.scene, t.partition("_")[2], facts)]  # fmt: skip
        if not waiting:
            self.broom_wait_since = None
            return
        data = getattr(self.skills, "data", None)
        now = float(data.time) if data is not None else 0.0
        self.broom_wait_since = now if self.broom_wait_since is None else self.broom_wait_since
        left = KEEP_WAIT_S - (now - self.broom_wait_since)
        if left > 0:
            out[ret] = (None, f"waiting with the {kept[0]} ({left:.0f} s more) to sweep on: {out[waiting[0]][1]}")

    def recipe(self, plans) -> Recipe:
        tasks = {}
        ranked = sorted(plans, key=lambda t: (cr.task_rank(t, self.spec), self.order.get(t, len(self.order))))
        for task in ranked:
            info, why = plans[task]
            if why or self.failed_out(task) or self.held_out(task):
                continue
            grounded = cr.grounded_task(self.actor, task, info, self.spec)
            if grounded is not None:
                tasks[grounded.id] = grounded
        return Recipe(self.spec["name"], cr.goal_facts(self.spec), tasks)

    def offer(self, occupied=()):
        """(recipe, plans, display): the executable set on the observed facts, with every blocked task's reason."""
        plans = self.dry_plans()
        recipe = self.recipe(plans)
        engine = StateEngine(recipe)
        facts = self.engine.facts()
        ctx = RuntimeContext([self.actor], set(), set(occupied))
        blocked = {}
        for task, (info, why) in plans.items():
            if why:
                blocked[task] = why
            elif self.failed_out(task):
                blocked[task] = self.failed_out(task)
            elif self.held_out(task):
                blocked[task] = self.held_out(task)
            else:
                tid = f"{self.actor}:{task}"
                reasons = engine.blockers(recipe.task(tid), self.actor, facts, ctx) if tid in recipe.tasks else ["?"]
                if reasons:
                    blocked[task] = "; ".join(reasons)
        return recipe, engine, facts, plans, blocked

    def decide(self, occupied=(), context=None, in_flight=(), start: bool = True) -> dict:
        """Choose and start one task (or none). Returns the decision record (what was offered, chosen, why).
        ``occupied``: the resources of what the other actors are doing now; ``in_flight``: their task names (the same
        task is never started twice at once). ``start`` False: the choice only (two model persons are asked on the
        same state, person_seat); the caller starts it with :meth:`begin`."""
        wall = time.perf_counter()
        for attempt in (0, 1):
            recipe, engine, facts, plans, blocked = self.offer(occupied)
            select = engine_selector(recipe) if self.selector == "engine" else self.selector.bind(self, plans, context)
            chosen, display = assign_idle_agents_ex(engine, recipe, facts, [self.actor], set(), set(occupied),
                                                    Preferences(), {self.actor: select},
                                                    in_flight={f"{self.actor}:{t}" for t in in_flight})  # fmt: skip
            retry = [t for t, n in self.fails.items()
                     if n >= self.max_fails and self.total_fails.get(t, 0) < MAX_FAILS_TOTAL]  # fmt: skip
            if chosen.get(self.actor) or not (self.block_hold or retry) or attempt:
                break
            self.block_hold.clear()
            for t in retry:
                self.fails[t] = self.max_fails - 1
        shown = display.get(self.actor, {})
        tid = chosen.get(self.actor)
        task = tid.split(":", 1)[1] if tid else None
        record = dict(actor=self.actor, executable=[t.split(":", 1)[1] for t in shown.get("executable", [])],
                      occupied=sorted(occupied), in_flight=sorted(in_flight),
                      chosen=task, reason=shown.get("reason"), blocked=blocked, decide_wall_s=None, start_error=None,
                      selector=getattr(self.selector, "name", self.selector))  # fmt: skip
        if hasattr(self.selector, "last"):
            record["model"] = self.selector.last
        if task is not None and start:
            self.begin(record, occupied)
        record["decide_wall_s"] = round(time.perf_counter() - wall, 3)
        return record

    def begin(self, record: dict, occupied=(), in_flight=()) -> dict:
        """Start the task a decision record chose (the engine's start check runs now, against ``occupied`` as it is
        now). ``in_flight``: the others' tasks now; the same task started by someone since the choice is refused."""
        task = record.get("chosen")
        if task is None:
            return record
        if task in in_flight:
            record["start_error"] = f"{task} was started by the other person first"
            return record
        record["start_error"] = self.start(task, occupied)
        if record["start_error"] is not None:
            record["start_evaluation"] = asdict(self.start_result) if self.start_result is not None else None
        return record

    def start_check(self, task, info, occupied=()):
        self.engine.observe()
        snapshot = self.engine.snapshot()
        info["actor"] = self.actor
        info["start_snapshot_id"] = snapshot.snapshot_id
        result = self.engine.start_evaluation(task, info, snapshot, occupied=occupied)
        self.start_result = result
        return None if result.satisfied is True else result.reason

    def start(self, task: str, occupied=()) -> str | None:
        self.start_result = None
        error = self.skills.start(task, start_check=lambda t, info: self.start_check(t, info, occupied))
        if error is None:
            self.start_at[task] = self.object_at()
            self.start_obj[task] = self.object_name()
        return error

    def object_name(self) -> str | None:
        """The running skill's object (what it grasps, else its item), or None."""
        info = (getattr(self.skills, "current", None) or {}).get("info") or {}
        name = info.get("grasp") or info.get("item")
        return name if name in getattr(self.engine, "records", {}) else None

    def object_at(self) -> np.ndarray | None:
        """The centre of the running skill's object (what it grasps, else its item), or None (a sweep's zone, a fake)."""
        current = getattr(self.skills, "current", None) or {}
        info = current.get("info") or {}
        name = info.get("grasp") or info.get("item")
        if name is None or name not in getattr(self.engine, "records", {}):
            return None
        return np.asarray(self.engine._box(name)[2], float).copy()

    def failed_out(self, task: str) -> str | None:
        """Why the task is not offered any more after its failures (MAX_FAILS, MAX_FAILS_TOTAL), else None."""
        if self.total_fails.get(task, 0) >= MAX_FAILS_TOTAL:
            return f"failed {self.total_fails[task]} times in this episode"
        if self.fails.get(task, 0) >= self.max_fails:
            last, name = self.fail_at.get(task), self.fail_obj.get(task)
            if last is not None and name is not None:
                now = np.asarray(self.engine._box(name)[2], float)
                if float(np.linalg.norm(now - last)) > FAIL_MOVED_M:
                    return None
            where = " from where its object lies" if self.fail_at.get(task) is not None else " in this episode"
            return f"failed {self.fails[task]} times{where}"
        return None

    def hold_blocked(self, task: str) -> None:
        """``task`` was given up because the robot's arm kept your way blocked (the shared blocked rule): it is not
        offered again until he has finished another task while other work is open (the H-R runbook: "he picks another
        job"; H-H holds it until the way is clear, blocked_rule.RetryWhenClear); with nothing else open the hold
        lifts at once (decide), so he never idles for it. Robot-caused give-ups do not count as his failures, so the
        turner under the parked arm was chosen again 13 times, 233-857 s, with bread, napkins, cups and spills open
        (v12, a perturbation run: 12/23); a 20 s hold ran out during the ~35 s recovery after each give-up."""
        self.block_hold[task] = self.done_count

    def held_out(self, task: str) -> str | None:
        """Why the task waits after a robot-caused give-up, else None."""
        since = self.block_hold.get(task)
        if since is None:
            return None
        if self.done_count > since:
            self.block_hold.pop(task, None)
            return None
        return "given up while the robot's arm blocked you: another open task first"

    def finished(self, row: dict) -> None:
        """Count a finished task's failure (the State Engine's verdict, not the motion's): from the same start as the
        failure before, or afresh once its object has moved more than FAIL_MOVED_M since then."""
        task = row["task"]
        if row.get("task_satisfied") is True and not str(task).startswith("Recover_"):
            self.done_count += 1
        at = self.start_at.pop(task, None)
        if row.get("task_satisfied") is not True:
            last = self.fail_at.get(task)
            moved = at is not None and last is not None and float(np.linalg.norm(at - last)) > FAIL_MOVED_M
            self.fails[task] = 1 if moved else self.fails.get(task, 0) + 1
            self.total_fails[task] = self.total_fails.get(task, 0) + 1
            self.fail_at[task] = at
            self.fail_obj[task] = self.start_obj.pop(task, None)


class QwenSelector:
    """The person's choice by the local Qwen server, strictly among the engine's executable tasks.

    The static part (rules, output format) is the system prompt, identical on every call (the server's prefix cache
    reuses it); the observation goes last. One retry on an unusable answer, then the engine's own choice (recorded as
    a fallback). ``seed``: sent with every request (the server samples each request with it; None: the server's
    default, 0), so a campaign's seeds are different draws of the same person."""

    name = "qwen"

    def __init__(self, url: str, spec: dict, max_new_tokens: int = 160, timeout_s: float = 60.0,
                 seed: int | None = None):  # fmt: skip
        self.url, self.spec = url.rstrip("/"), spec
        self.max_new_tokens, self.timeout_s, self.seed = max_new_tokens, timeout_s, seed
        rules = "\n".join(f"- {r}" for r in cr.instructions(spec, "person"))
        self.system = (
            "You are a person cleaning up a kitchen table. These are the household rules:\n"
            + rules
            + "\n\nEach turn you get what you see and the actions you can start right now. Choose exactly one of them."
            + ' Answer with JSON only: {"task": "<one action id from the list>", "why": "<a few words>"}.'
        )
        self.calls, self.latency_s, self.fallbacks = 0, [], 0
        self.last = None

    def bind(self, agent: CleanupAgent, plans, context):
        def select(actor, offer, prefs, view, ctx):
            if not offer:
                return None, "idle: no executable task"
            options = [t.split(":", 1)[1] for t in offer]
            text = json.dumps(dict(
                time_s=round(float((context or {}).get("t", 0.0)), 1),
                you_hold=sorted(n for n, w in (agent.engine.state.get("holders") or {}).items() if w[0] == actor),
                table=agent.engine.observation_view(),
                your_recent_results=[dict(task=r["task"], done=r.get("task_satisfied") is True)
                                     for r in agent.skills.results[-4:]],
                actions={t: agent.skills.tasks[t] for t in options},
            ), indent=1)  # fmt: skip
            for attempt in range(2):
                reply = self._ask(text if attempt == 0 else text + "\nAnswer with one action id from the list.")
                choice = (reply or {}).get("task")
                if choice in options:
                    return f"{actor}:{choice}", f"qwen: {(reply or {}).get('why', '')}"
            self.fallbacks += 1
            return offer[0], "qwen gave no usable answer: the first executable task in the schedule order"

        return select

    def _ask(self, user_text: str) -> dict | None:
        import urllib.request

        request = dict(system=self.system, user_text=user_text, images=[], max_new_tokens=self.max_new_tokens)
        if self.seed is not None:
            request["seed"] = int(self.seed)
        body = json.dumps(request).encode()
        req = urllib.request.Request(self.url + "/generate", data=body, headers={"Content-Type": "application/json"})
        self.calls += 1
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                out = json.loads(resp.read())
        except OSError as exc:
            self.last = dict(error=str(exc))
            return None
        self.latency_s.append(time.perf_counter() - t0)
        answer = str(out.get("answer_text") or out.get("text") or "")
        self.last = dict(answer=answer[:400], latency_s=out.get("latency_s"), prompt_tokens=out.get("prompt_tokens"),
                         new_tokens=out.get("new_tokens"))  # fmt: skip
        start, end = answer.find("{"), answer.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            return json.loads(answer[start : end + 1])
        except json.JSONDecodeError:
            return None

    def summary(self) -> dict:
        lat = sorted(self.latency_s)
        return dict(calls=self.calls, fallbacks=self.fallbacks,
                    latency_p50_s=round(lat[len(lat) // 2], 3) if lat else None,
                    latency_max_s=round(lat[-1], 3) if lat else None)  # fmt: skip
