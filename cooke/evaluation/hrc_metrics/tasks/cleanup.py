"""Cleanup adapter.

- W: repair steps are ``Recover_drop_<object>``, attributed to the robot when it held that object in the 30 s
  before; holders come from robot_holds.json grasp / release events (robot only). Blocked and fixing time are cut at
  H's time as recorded in the run's own score.json (``details.reference.T``, T_solo; without it, ``H_s``).
- C: the units are the household rules (facts) met at the end (score.json ``details.by_actor.final``). The paper's
  rule (Sec. 3.4): a swept zone is credited to the partner holding the shared brush when
  its crumbs entered a dustpan, split by the share of crumbs if both swept it. Each crumb of a zone whose ``swept``
  fact holds at the end goes to the holder of ``hand_brush`` at the crumb's last ``collected`` fact (facts.jsonl);
  a crumb collected while nobody held the brush goes to its last holder before. A zone counts 1, split evenly over
  its crumbs. The other facts (wipes, tool returns, start) keep the scorer's per-actor credit.
- S, B: ``cleanup_score.build_ref({solo: [H], pair: [H-H]})`` with the AUC horizon set to the task limit, then
  ``cleanup_score.score_folder``. Its progress is ``p(t) = (t_H(k(t)) - c * max(0, out(t) - out_H(k(t)))) / T_solo``
  (``cleanup_score.Ref.p_state``): the time H needed to reach the run's work done ``k(t)``, less the return time c
  (8.42 s, calibration schema v3) for every tool away from home beyond H's own at that level, over H's simulated time;
  p = 1 only when all 10 goal facts hold.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .base import Adapter, last_holder
from ..records import find, load_json

PREFIX = "Recover_drop_"
ZONES = {"far_left": ("crumb_9", "crumb_13"), "near_left": ("crumb_14",), "far_right": ("crumb_20", "crumb_21")}


class CleanupAdapter(Adapter):
    name = "cleanup"
    repair = re.compile(r"^Recover_drop_")
    horizon_uses_limit = True
    units_field = "total_achieved"

    def holders_timeline(self, run_dir):
        out, held = [], {}
        for x in load_json(find(run_dir, "robot_holds.json") or "", []) or []:
            if x.get("event") == "grasp":
                held[x["object"]] = "robot"
            elif x.get("event") == "release":
                held.pop(x["object"], None)
            out.append((float(x["t"]), dict(held)))
        return out

    def repair_owner(self, task, start, commands, holders):
        return "robot" if last_holder(holders, task[len(PREFIX) :], start, 30.0) == "robot" else "unk"

    def horizon_fallback(self, run_dir, ep, limit, solo_s):
        sj = load_json(find(run_dir, "score.json") or "", {}) or {}
        det = sj.get("details") or {}
        if det.get("p_curve"):
            ref = det.get("reference") or {}
            return float(ref.get("T") or solo_s)
        return solo_s

    def contribution(self, episode_dir):
        d = json.loads(self.read(episode_dir, "score.json"))["details"]
        by_actor = d.get("by_actor") or {}
        final = by_actor.get("final") or {}
        sweep = (by_actor.get("groups") or {}).get("T3_sweeping") or {}
        facts = self.read(episode_dir, "facts.jsonl")
        if facts is None:
            raise FileNotFoundError("facts.jsonl (who held the brush when each crumb was collected)")
        credit, swept = sweep_credit(facts)
        achieved = sum(v for k, v in sweep.items() if k != "total")
        if achieved != len(swept):
            raise ValueError(f"swept zones {swept} vs score.json by_actor T3_sweeping {sweep}")
        total = sum(final.values())
        robot = final.get("robot", 0) - sweep.get("robot", 0) + credit.get("robot", 0.0)
        return {"unit": "cleanup facts achieved (score.json by_actor; sweeping by who held the brush)",
                "total_achieved": total, "by_robot": robot, "by_person": total - robot,
                "sweep_credit": credit, "by_robot_scorer": final.get("robot", 0)}  # fmt: skip

    def efficiency_scorer(self, solos, pairs, limit, options):
        from scripts.run.cleanup import cleanup_score as cs
        from scripts.run.cleanup import score_metrics

        default_limit = score_metrics.time_limit_s
        score_metrics.time_limit_s = lambda: float(limit)
        try:
            ref = cs.build_ref(dict(solo=[str(s) for s in solos], pair=[str(p) for p in pairs]))
        finally:
            score_metrics.time_limit_s = default_limit

        def score(folder):
            res = cs.score_folder(Path(folder), ref)
            if res.get("error"):
                raise ValueError(res["error"])
            m = res.get("metrics") or {}
            ep = json.loads((Path(folder) / "episode.json").read_text())
            curves = (res.get("details") or {}).get("curves") or {}
            row = dict(success=ep.get("M1_success"), observed_s=(ep.get("M3_time") or {}).get("sim_s"),
                       AUC=m.get("AUC"), S=m.get("S"), B=m.get("B"), T_ratio=m.get("T_ratio"),
                       A_H=getattr(ref, "H", None), trace=curves.get("m2") or [])  # fmt: skip
            return row, getattr(ref, "horizon", None), "Cleanup: p(t) on H's mean work curve, time base T_solo"

        return score


def sweep_credit(facts_text):
    """({actor: swept zones credited}, [zones swept at the end]) from facts.jsonl rows {t, add, del}."""
    holder = last = None
    collected, state = {}, set()
    for line in facts_text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for f in r.get("del", []):
            state.discard(f)
            if f.startswith("held hand_brush "):
                holder = None
        for f in r.get("add", []):
            state.add(f)
            if f.startswith("held hand_brush "):
                holder = last = f.split()[-1]
        for f in r.get("add", []):
            if f.startswith("collected crumb_"):
                collected[f.split()[1]] = holder or last
    swept = sorted(f.split()[1] for f in state if f.startswith("swept "))
    credit = {}
    for z in swept:
        crumbs = ZONES[z]
        for c in crumbs:
            who = collected.get(c) or "unattributed"
            credit[who] = credit.get(who, 0.0) + 1.0 / len(crumbs)
    return credit, swept


ADAPTER = CleanupAdapter()
