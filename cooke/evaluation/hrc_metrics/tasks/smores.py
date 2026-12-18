"""S'mores adapter.

- W: S'mores logs no human_activity events, so the activity rows are rebuilt from actor-diagnostics.jsonl snapshots
  (written on every change); a pause whose reason names a robot link ("/ yam_") is blocked. Repair steps are
  ``Recover*``, attributed to the robot when it held a skewer in the 30 s before. Holders: diagnostics
  ``robot_holding`` (robot only).
- C: the units are the recipe's subtasks whose result holds at the end: the slot layers (bottom cracker, chocolate,
  marshmallow; the top cracker only when the goal has one) true at the end, and the skewer steps (below). A layer is
  the robot's (the paper's strict rule) only when all of these hold:
  1. the item bound to that layer at the end (``native_goal.slots[k].observed_binding``: the bottom cracker, the
     chocolate, or the skewer with its welded marshmallow) was released by the robot (``robot_holding``) after the
     human's last grasp or release of it (``human_holding``): the robot was its last holder;
  2. it is not a re-touch: the layer had not already turned true (a flip) before the robot's grasp that followed the
     human's last touch;
  3. that robot release came within 3 s before (or 0.5 s after) a false-to-true flip of the layer;
  4. no human step of that layer was running at that flip (PlaceBottomCracker / PlaceChocolate on that slot, any
     AssembleSkewer).
  ``top`` is disabled in this goal (no top cracker; it turns true with the marshmallow), so it is not a unit: a
  complete episode has three layers per s'more. Without an ``observed_binding`` for a layer: a robot release of an
  item of the layer's material within 3 s before (0.5 s after) its last flip, with no human step of it running. A
  layer whose bound item the robot last released more than 3 s before any flip is not the robot's
  (``by_robot_late``, information only).
  Skewer steps: for each skewer that was heated on the rack and is in use at the end (``goal_progress`` rod phase;
  at most one skewer per slot, the furthest first), "take" (it left the supply), "rack" (it was heated on the rack)
  and "unrack" (it left the rack after heating). Each is credited to who held the skewer then (``robot_holding`` /
  ``human_holding``): for "take" the holder when it was last picked up before that heating (the rod phase turned
  "taking" or "held_loaded"; without those phases its first holder); for "rack" the holder when its last heating
  before its final state started (else the last holder before); for "unrack" the holder when that heating ended
  (else the first holder after). A step of a skewer nobody was seen holding is unattributed: counted, credited to no
  one.
- S, B: ``smores_metrics.calibrate(H, H-H, limit, file)``, then ``smores_metrics.score_run(folder, file)``.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from .base import Adapter, last_holder
from ..records import find, load_jsonl

LAYERS = ("bottom", "chocolate", "marshmallow", "top")
ROD_IN_HAND = ("taking", "held_loaded")
ROD_RACKED = ("on_rack", "removing", "held_removed", "assembled")
ROD_UNRACKED = ("held_removed", "assembled")


def _rod_body(rod):
    """The skewer's name in robot_holding / human_holding: '02' -> human_skewer_02, 'R02' -> robot_skewer_02."""
    v = str(rod)
    return f"{'robot' if v.upper().startswith('R') else 'human'}_skewer_{v.lstrip('Rr')}"


def _holder_at(robot, human, name, t, first_after=False):
    """Who held ``name`` at ``t``: the holder in the last snapshot at or before ``t``; else its last holder before
    ``t`` (``first_after``: the first to hold it after ``t``), else the other of the two; else None."""
    series = (("robot", robot), ("person", human))
    for who, ser in series:
        now = [cur for ts, cur in ser if ts <= t]
        if now and name in now[-1]:
            return who
    before = sorted((ts, who) for who, ser in series for ts, cur in ser if ts <= t and name in cur)
    after = sorted((ts, who) for who, ser in series for ts, cur in ser if ts > t and name in cur)
    order = (after[:1], before[-1:]) if first_after else (before[-1:], after[:1])
    for hit in order:
        if hit:
            return hit[0][1]
    return None


def rod_steps(ep, robot, human, n_slots):
    """[{rod, step, by}] for the skewers in use at the end, at most ``n_slots`` skewers (the furthest first)."""
    gp = ep.get("goal_progress") or []
    rods = (gp[-1].get("rods") if gp else None) or {}
    heat = (ep.get("heat_report") or {}).get("items") or {}
    per_rod = []
    for rod, state in rods.items():
        phase = _phase(state)
        reached = None
        for g in gp:
            if _phase((g.get("rods") or {}).get(rod)) != phase:
                reached = None
            elif reached is None:
                reached = float(g["t"])
        report = heat.get(rod) or {}
        runs = [i for i in report.get("intervals") or [] if i.get("admitted") and i.get("entry_t") is not None]
        if phase in ROD_UNRACKED and reached is not None:
            runs = [i for i in runs if i["entry_t"] <= reached] or runs
        name, steps = _rod_body(rod), []
        if phase in ROD_RACKED and runs:
            taken, was = None, None
            for g in gp:
                now = _phase((g.get("rods") or {}).get(rod))
                if now in ROD_IN_HAND and was not in ROD_IN_HAND and float(g["t"]) <= runs[-1]["entry_t"]:
                    taken = float(g["t"])
                was = now
            if taken is None:
                held = (("robot", robot), ("person", human))
                first = sorted((ts, who) for who, ser in held for ts, cur in ser if name in cur)
                by = first[0][1] if first else None
            else:
                by = _holder_at(robot, human, name, taken, True)
            steps.append({"rod": rod, "step": "take", "by": by})
            steps.append({"rod": rod, "step": "rack", "by": _holder_at(robot, human, name, runs[-1]["entry_t"])})
        if phase in ROD_UNRACKED and runs:
            out = runs[-1].get("exit_t")
            steps.append({"rod": rod, "step": "unrack",
                          "by": _holder_at(robot, human, name, out, True) if out is not None else None})  # fmt: skip
        if steps:
            per_rod.append((-len(steps), str(rod), steps))
    return [x for _, _, steps in sorted(per_rod)[:n_slots] for x in steps]


def _phase(state):
    return state[0] if isinstance(state, (list, tuple)) and state else state


def _rising(series):
    """[(t, set)] -> [(t, item)] for each item that appears."""
    out, prev = [], set()
    for t, cur in series:
        for x in sorted(cur - prev):
            out.append((t, x))
        prev = cur
    return out


def _falling(series):
    """[(t, set)] -> [(t, item)] for each item that leaves the set (t: the first snapshot without it)."""
    out = []
    for (t, cur), (_, prev) in zip(series[1:], series):
        for x in sorted(prev - cur):
            out.append((t, x))
    return out


def _bound(binding, layer):
    """The item names (as in robot_holding / human_holding) bound to a slot layer at the end, or None.

    ``observed_binding``: {bottom: 'cracker_bottom_02' | 'robot_cracker_top_01', chocolate: 'chocolate_01' | ...,
    skewer: '02' (the human's rod: human_skewer_02 + its welded human_marshmallow_02) | 'R02' (the robot's), top:
    None}."""
    if not isinstance(binding, dict):
        return None
    if layer in ("bottom", "chocolate", "top"):
        v = binding.get(layer)
        return {str(v)} if v else None
    v = binding.get("skewer")
    if not v:
        return None
    v = str(v)
    side, k = ("robot" if v.upper().startswith("R") else "human"), v.lstrip("Rr")
    return {f"{side}_skewer_{k}", f"{side}_marshmallow_{k}"}


def _material(item, layer):
    """Is ``item`` of the layer's material (the fallback when a layer has no observed_binding)?"""
    x = str(item)
    return {"bottom": "cracker" in x, "chocolate": "chocolate" in x, "marshmallow": "marshmallow" in x or "skewer" in x,
            "top": "cracker" in x}.get(layer, False)  # fmt: skip


def _human_busy(atom, t, slot, layer):
    """Was a human step of this layer running at ``t``? (PlaceBottomCracker / PlaceChocolate on that slot; any
    AssembleSkewer for marshmallow and top.)"""
    want = {"bottom": ("PlaceBottomCracker",), "chocolate": ("PlaceChocolate",)}.get(layer, ("AssembleSkewer",))
    return any(a.get("task") in want and a["t_start"] - 0.2 <= t <= (a.get("t_end") or t) + 1.0
               and (layer in ("marshmallow", "top") or str(a.get("item", "")).lstrip("s0") == str(slot).lstrip("0"))
               for a in atom)  # fmt: skip


class SmoresAdapter(Adapter):
    name = "smores"
    repair = re.compile(r"^Recover")
    robot_wait = re.compile(r"/ yam_")
    units_field = "subtasks_done"

    def activity(self, run_dir):
        rows = super().activity(run_dir)
        if rows:
            return rows
        d = load_jsonl(find(run_dir, "actor-diagnostics.jsonl") or "")
        for a, b in zip(d, d[1:]):
            h = a.get("human_activity") or {}
            rows.append(("human", float(a["t"]), float(b["t"]), h.get("category"), h.get("task") or "",
                         h.get("wait_reason") or "", (a.get("pause_reason") or "") if a.get("human_paused") else ""))  # fmt: skip
        return rows

    def robot_block_row(self, category, wait_reason, paused_reason):
        return bool(paused_reason and self.robot_wait.search(paused_reason))

    def holders_timeline(self, run_dir):
        return [(float(r["t"]), {i: "robot" for i in r.get("robot_holding") or []})
                for r in load_jsonl(find(run_dir, "actor-diagnostics.jsonl") or "")]  # fmt: skip

    def repair_owner(self, task, start, commands, holders):
        return "robot" if last_holder(holders, "skewer", start, 30.0) == "robot" else "unk"

    def contribution(self, episode_dir):
        ep = json.loads(self.read(episode_dir, "episode.json"))
        gs = (ep.get("native_goal") or {}).get("slots") or {}
        gp = ep.get("goal_progress") or []
        slots = (gp[-1].get("slots") if gp else {}) or {}
        top_disabled = any(((v.get("evidence") or {}).get("top") or {}).get("disabled") for v in gs.values())
        counted = [i for i in range(4) if not (top_disabled and LAYERS[i] == "top")]
        final_layers = sum(sum(1 for i in counted if i < len(v) and v[i]) for v in slots.values())
        atom = [a for a in ep.get("atomic_results") or [] if a.get("t_start") is not None]
        robot, human = [], []
        for d in map(json.loads, self.read(episode_dir, "actor-diagnostics.jsonl").splitlines()):
            t = round(d["t"], 2)
            robot.append((t, set(map(str, d.get("robot_holding") or []))))
            human.append((t, set(map(str, d.get("human_holding") or []))))
        grasps, releases = _rising(robot), _falling(robot)
        human_touch = _falling(human) + _rising(human)
        flips, prev = {}, None
        for g in gp:
            cur = g.get("slots") or {}
            if prev is not None:
                for sl, v in cur.items():
                    for li, x in enumerate(v):
                        if x and not (prev.get(sl) or [False] * 4)[li]:
                            flips.setdefault((sl, LAYERS[li] if li < 4 else str(li)), []).append(round(g["t"], 2))
            prev = cur
        endtrue = {(sl, LAYERS[i]) for sl, v in slots.items() for i, x in enumerate(v) if x and i < 4}
        last = sorted((ts[-1], sl, ly) for (sl, ly), ts in flips.items() if (sl, ly) in endtrue)
        credit, late_of, by_robot, fallback = {}, {}, 0, 0
        for t, sl, ly in sorted(last, key=lambda x: (LAYERS.index(x[2]) if x[2] in LAYERS else 9, x[0])):
            strict = late_credit = False
            bound = _bound((gs.get(sl) or {}).get("observed_binding"), ly)
            if ly == "top" and top_disabled:
                continue
            if bound:
                fl = flips[(sl, ly)]
                rr = [(tr, x) for tr, x in releases if x in bound and tr <= t + 0.5]
                touches = [tr for tr, x in human_touch if x in bound and tr <= t + 0.5]
                lh = max(touches) if touches else None
                after = [(tr, x) for tr, x in rr if lh is None or tr > lh]
                if after:
                    tg = [tq for tq, y in grasps if y in bound and (lh is None or tq > lh)]
                    tg = min(tg) if tg else after[0][0]
                    retouch = lh is not None and any(tf < tg for tf in fl)
                    near = [(tf, tr) for tf in fl for tr, _ in after if tf - 3.0 <= tr <= tf + 0.5]
                    if not retouch and near:
                        strict = not _human_busy(atom, near[-1][0], sl, ly)
                    elif not retouch:
                        late_credit = not _human_busy(atom, t, sl, ly)
            else:
                fallback += 1
                rr = [x for tr, x in releases if t - 3.0 <= tr <= t + 0.5 and _material(x, ly)]
                strict = bool(rr) and not _human_busy(atom, t, sl, ly)
            credit[(sl, ly)], late_of[(sl, ly)] = strict, late_credit
            by_robot += strict
        steps = rod_steps(ep, robot, human, len(slots) or len(gs))
        by_robot_steps = sum(x["by"] == "robot" for x in steps)
        return {"unit": "s'mores subtasks (layers: bottom, chocolate, marshmallow; skewer taken, racked, unracked)",
                "subtasks_done": final_layers + len(steps), "final_layers": final_layers, "skewer_steps": len(steps),
                "by_robot": by_robot + by_robot_steps, "by_robot_layers": by_robot, "by_robot_steps": by_robot_steps,
                "by_person": final_layers - by_robot, "by_robot_late": sum(late_of.values()), "steps": steps,
                "fallback_layers": fallback, "rule": "strict: the item bound to the layer, the robot its last holder, "
                "its release within [flip - 3 s, flip + 0.5 s]"}  # fmt: skip

    def efficiency_scorer(self, solos, pairs, limit, options):
        from cooke.evaluation import smores_metrics as sm

        out = Path(tempfile.mkdtemp(prefix="hrc-metrics-smores-")) / "score_smores.json"
        sm.calibrate(solos[0], pairs[0], limit, out)

        a_h = json.loads(out.read_text())["H_one_human_s"]

        def score(folder):
            rep = sm.score_run(folder, out)
            return dict((rep.get("runs") or [{}])[0], A_H=a_h), rep.get("horizon_s"), rep.get("status")

        return score


ADAPTER = SmoresAdapter()
