"""Sandwich adapter.

- W: repair steps are ``TakeOff_<item>`` (a wrong layer taken off), attributed to the last holder of the item bound
  to the human's ``start_task``. The shared blocked record (BlockClock) also counts executor holds that have nothing
  to do with the robot (``hybrid_run.py`` feeds it ``space_reason or skills.human.blocked_reason``), so only the
  record's pauses that the activity log confirms as robot-body waits are kept.
- C: the units are the recipe's subtasks whose result holds at the end: the items of the final stack (bottom bread,
  layers, top bread), the sauce, and for each toasted bread (at most the required count, stack breads first) its
  loading into the toaster and the lever press that toasted it. A stack item is credited to its last holder
  (engine.jsonl ``holders``, looking back over earlier frames) when it last joined the stack, the sauce to the last
  holder of a sauce bottle at or before the sauce step, a toast to its last holder when it was loaded into the
  toaster. A lever press is the person's when the person's own ``PressToasterLever`` step (interfaces.jsonl.gz)
  ran between that bread's loading and its toasting, in a toaster that is not the robot's; otherwise the robot's.
  Without that log the press is unattributed. "Served" is not a unit (it follows by itself from closing the
  sandwich on the plate). Items never seen in a gripper are unattributed: counted in the total, credited to no one.
- S, B: ``scripts/run/sandwich/calibrate_score.calibrate(H, H-H)`` with the horizon set to the task limit, then
  ``run_metrics.score_run(folder, calibration)``.
"""

from __future__ import annotations

import collections
import json
import re

from .base import Adapter, start_task_owner
from ..records import find, load_jsonl

PRESS_SLACK_S = 1.0


def _who(v):
    return v[0] if isinstance(v, (list, tuple)) and v else (v if isinstance(v, str) else None)


def _field(frame, key):
    """A frame's record: top level in an H-R run, under ``state`` in a reference run."""
    v = frame.get(key)
    return v if v is not None else (frame.get("state") or {}).get(key)


def _bottle(x):
    return "bottle" in x or x.startswith(("mustard", "ketchup", "mayo", "sauce"))


class SandwichAdapter(Adapter):
    name = "sandwich"
    repair = re.compile(r"^TakeOff")
    block_needs_activity = True
    units_field = "total_done"

    def holders_timeline(self, run_dir):
        return self.engine_holders(run_dir)

    def repair_owner(self, task, start, commands, holders):
        return start_task_owner(task, start, commands, holders)

    @staticmethod
    def person_presses(episode_dir):
        """[(t_start, t_end)] of the person's lever presses that ran (the step results of interfaces.jsonl.gz, or of
        events.jsonl in a reference run), or None without either log."""
        logs = [p for p in (find(episode_dir, "interfaces.jsonl.gz"), find(episode_dir, "events.jsonl")) if p]
        if not logs:
            return None
        out = set()
        for p in logs:
            for r in load_jsonl(p):
                x = r.get("result") if "result" in r else (r.get("payload") or {}).get("result")
                if not isinstance(x, dict) or x.get("t_start") is None:
                    continue
                if str(x.get("task") or "").startswith("PressToasterLever"):
                    if x.get("ok") or (x.get("track") or {}).get("toasting"):
                        out.add((float(x["t_start"]), float(x.get("t_end") or x["t_start"])))
        return sorted(out)

    def contribution(self, episode_dir):
        text = self.read(episode_dir, "engine.jsonl")
        frames = [json.loads(line) for line in text.splitlines() if line.strip()]
        last, join, loaded, bottles, prev_stack = {}, {}, {}, [], []
        toasted_at, toaster_of = {}, {}
        for d in frames:
            t = round(d["t"], 2)
            for it, w in (((d.get("state") or {}).get("where")) or {}).items():
                if str(w).startswith("toaster:") and it not in toasted_at:
                    toaster_of[it] = str(w)
            for it, v in (_field(d, "holders") or {}).items():
                w = _who(v)
                last[it] = (w, t)
                if _bottle(it):
                    bottles.append((t, w, it))
            stack = (_field(d, "sandwich") or {}).get("stack") or []
            for it in stack:
                if it not in prev_stack:
                    join[it] = (last.get(it, (None, None))[0], t)
            prev_stack = list(stack)
            stages = ((d.get("item_progress") or {}).get("preparation") or {}).get("stages") or {}
            for it in (stages.get("loaded") or {}).get("items") or []:
                if it not in loaded:
                    loaded[it] = (last.get(it, (None, None))[0], t)
            for it in (stages.get("toasted") or {}).get("items") or []:
                toasted_at.setdefault(it, t)
        f = frames[-1]
        sw, steps = _field(f, "sandwich") or {}, _field(f, "steps") or {}
        stack = sw.get("stack") or []
        units = []
        for i, it in enumerate(stack):
            kind = (
                "bottom bread" if i == 0 else ("top bread" if (i == len(stack) - 1 and sw.get("closed")) else "layer")
            )
            w, t = join.get(it, (None, None))
            units.append({"unit": kind, "item": it, "by": w, "t": t})
        ts = steps.get("sauce")
        if isinstance(ts, dict):
            ts = ts.get("done_at")
        if ts is not None:
            c = [b for b in bottles if b[0] <= ts + 0.25]
            units.append({"unit": "sauce", "item": c[-1][2] if c else None, "by": c[-1][1] if c else None,
                          "t": round(ts, 2)})  # fmt: skip
        prep = ((f.get("item_progress") or {}).get("preparation") or {}).get("stages") or {}
        toasted = list((prep.get("toasted") or {}).get("items") or [])
        req = (prep.get("toasted") or {}).get("required") or len(toasted)
        toasted = sorted(toasted, key=lambda x: (x not in stack, toasted.index(x)))[:req]
        presses = self.person_presses(episode_dir)
        for it in toasted:
            w, t = loaded.get(it, (last.get(it, (None, None))[0], None))
            units.append({"unit": "toast", "item": it, "by": w, "t": t})
            t0, t1 = loaded.get(it, (None, None))[1], toasted_at.get(it)
            who = None
            if presses is not None:
                own = "robot" not in toaster_of.get(it, "")
                hit = own and any((t0 is None or e >= t0 - PRESS_SLACK_S) and (t1 is None or b <= t1 + PRESS_SLACK_S)
                                  for b, e in presses)  # fmt: skip
                who = "person" if hit else "robot"
            units.append({"unit": "toaster lever", "item": it, "by": who, "t": t1})
        by = collections.Counter(u["by"] for u in units)
        return {"unit": "sandwich subtasks: final-stack items, sauce, breads loaded and toasted (lever)",
                "total_done": len(units),
                "by_robot": by.get("robot", 0), "by_person": by.get("person", 0), "unattributed": by.get(None, 0),
                "units": units}  # fmt: skip

    def efficiency_scorer(self, solos, pairs, limit, options):
        from scripts.run.sandwich import calibrate_score
        from cooke.evaluation.run_metrics import score_run

        solo, pair = solos[0], pairs[0]
        sim = float(json.loads((solo / "episode.json").read_text())["sim_s"])
        cfg = calibrate_score.calibrate(solo, pair, horizon_multiplier=limit / sim)

        def score(folder):
            rep = score_run(folder, cfg)
            return dict((rep.get("runs") or [{}])[0], A_H=cfg["solo_active_s"]), cfg["horizon_s"], rep.get("status")

        return score


ADAPTER = SandwichAdapter()
