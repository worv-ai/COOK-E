"""Fruit Skewer adapter.

- W: the human's explicit robot waits ("the robot is in the way of your move"; earlier records "... of his move")
  count as blocked; repair steps are
  ``TakeOffTop`` (not attributed: no last-holder record for them). Holders come from engine.jsonl ``held``
  {person, robot}. Fruit keeps no metrics.json trace, so the W horizon is the task time limit.
- C: the units are the recipe's subtasks whose result holds at the end: a skewer picked from the holder that carries
  fruit at the end, a piece added to a skewer, and a skewer with fruit served on the plate. A pick is the robot's
  when the robot took the skewer out of the holder, a piece when the robot held that skewer at the add, a serve when
  the robot held the skewer just before it reached the plate (putting a served skewer back unchanged moves no
  credit). A piece the robot fetched onto the human's board and the human threaded is the human's
  (``by_robot_staged``, information only).
- S, B: ``fruit_metrics.build_costs`` (H's skill times; families H never ran from the Fruit skill check), then
  ``run_metrics`` and ``collab_scores`` against H and H-H at the task limit.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path


from .base import Adapter

SKILL_CHECK = Path(__file__).resolve().parents[4] / "configs/tasks/fruit-skewer/skill_check.json"


def _in_holder(where):
    return str(where).startswith("holder")


class FruitAdapter(Adapter):
    name = "fruit-skewer"
    repair = re.compile(r"^TakeOffTop")
    robot_wait = re.compile(r"^the robot is in the way")
    horizon_uses_limit = True
    units_field = "subtasks_done"

    def holders_timeline(self, run_dir):
        return self.engine_holders(run_dir, fruit=True)

    def horizon_fallback(self, run_dir, ep, limit, solo_s):
        return limit if isinstance(ep.get("progress"), dict) else None

    def contribution(self, episode_dir):
        prev, handled_by_robot, adds, release_dest = None, set(), [], {}
        picked, served, served_stack = {}, {}, {}
        for line in self.read(episode_dir, "engine.jsonl").splitlines():
            d = json.loads(line)
            for sk, s in d["skewers"].items():
                by_robot = s["where"] == "held_robot" or sk in (d["held"].get("robot") or [])
                p = prev["skewers"].get(sk) if prev else None
                if not _in_holder(s["where"]) and (p is None or _in_holder(p["where"])):
                    picked[sk] = by_robot
                if s["where"] == "plate" and (p is None or p["where"] != "plate"):
                    if served_stack.get(sk) != s["stack"]:
                        served[sk] = p is not None and (
                            p["where"] == "held_robot" or sk in (prev["held"].get("robot") or [])
                        )
                        served_stack[sk] = list(s["stack"])
            for x in d["loose"]:
                if d["loose"][x] == "held_robot":
                    handled_by_robot.add(x)
            if prev:
                for x, w in prev["loose"].items():
                    if w == "held_robot" and d["loose"].get(x) != "held_robot":
                        release_dest.setdefault(x, []).append(d["loose"].get(x, "skewer/gone"))
                gone = [x for x in prev["loose"] if x not in d["loose"]]
                for sk, s in d["skewers"].items():
                    p = prev["skewers"][sk]
                    if len(s["stack"]) > len(p["stack"]):
                        for fr in s["stack"][len(p["stack"]) :]:
                            piece = next((x for x in gone if x.startswith(fr)), None)
                            if piece:
                                gone.remove(piece)
                            adds.append({"piece": piece,
                                         "robot_held_skewer": sk in (prev["held"].get("robot") or [])
                                         or p["where"] == "held_robot",
                                         "robot_handled_piece": piece in handled_by_robot if piece else False})  # fmt: skip
            prev = d
        staged = sum(not a["robot_held_skewer"] and a["robot_handled_piece"]
                     and "board_person" in release_dest.get(a["piece"], []) for a in adds)  # fmt: skip
        end = prev["skewers"] if prev else {}
        in_use = [sk for sk, s in end.items() if sk in picked and not _in_holder(s["where"]) and s["stack"]]
        on_plate = [sk for sk, s in end.items() if s["where"] == "plate" and s["stack"]]
        threads = sum(a["robot_held_skewer"] for a in adds)
        picks, serves = sum(picked[sk] for sk in in_use), sum(served.get(sk, False) for sk in on_plate)
        return {"unit": "fruit skewer subtasks (skewers picked, pieces threaded, skewers served)",
                "subtasks_done": len(in_use) + len(adds) + len(on_plate), "by_robot": picks + threads + serves,
                "skewers_picked": len(in_use), "pieces_added": len(adds), "skewers_served": len(on_plate),
                "by_robot_picks": picks, "by_robot_threads": threads, "by_robot_serves": serves,
                "by_robot_staged": staged}  # fmt: skip

    def efficiency_scorer(self, solos, pairs, limit, options):
        from cooke.evaluation import fruit_metrics as fm

        skill = options.get("fruit_skill") or str(SKILL_CHECK)
        solo, pair = solos[0], pairs[0]
        costs = fm.build_costs(solo / "episode.json", sorted(glob.glob(skill)))
        active = fm.active_work(solo)
        refs = [fm.run_metrics("ref-solo", solo, costs, limit, active),
                fm.run_metrics("ref-pair", pair, costs, limit, active)]  # fmt: skip

        def score(folder):
            rows = refs + [fm.run_metrics("run", folder, costs, limit, active)]
            fm.collab_scores(rows, "ref-solo", "ref-pair")
            r = rows[-1]
            return (
                dict(
                    {k: r.get(k) for k in ("success", "observed_s", "AUC", "S", "B", "H_s", "served", "stop", "trace")},
                    A_H=active,
                ),
                limit,
                None,
            )

        return score


ADAPTER = FruitAdapter()
