"""Canape adapter.

- W: repair steps are TakeOffLayer, RestoreLayer, RealignLayer, ShiftBase, ClearPlate and ReturnDish, attributed to
  the last holder (engine.jsonl ``state.holders``) of the item bound to the human's ``start_task``.
- C: a unit is a recipe layer counted by the State Engine (metrics.json ``layers_counted``), credited to the partner
  that placed it (``layer_provenance[*].placed_by``, the holder at release).
- S, B: ``canape_metrics.calibrate([H], [H-H], task.yaml, limit)``, then ``canape_metrics.score_run``.
"""

from __future__ import annotations

import collections
import json
import re

from .base import Adapter, start_task_owner

TASK_FILE = "configs/tasks/canape/engine/task.yaml"


class CanapeAdapter(Adapter):
    name = "canape"
    repair = re.compile(r"^(TakeOffLayer|RestoreLayer|RealignLayer|ShiftBase|ClearPlate|ReturnDish)")
    units_field = "counted"

    def holders_timeline(self, run_dir):
        return self.engine_holders(run_dir)

    def repair_owner(self, task, start, commands, holders):
        return start_task_owner(task, start, commands, holders)

    def contribution(self, episode_dir):
        m = json.loads(self.read(episode_dir, "metrics.json"))["runs"][0]
        placed = collections.Counter(v.get("placed_by") for v in (m.get("layer_provenance") or {}).values())
        return {"unit": "recipe layers placed (State Engine counted)", "total": m.get("layers_total"),
                "counted": m.get("layers_counted"), "by_robot": placed.get("robot", 0),
                "by_person": placed.get("person", 0),
                "by_other": sum(v for k, v in placed.items() if k not in ("robot", "person"))}  # fmt: skip

    def efficiency_scorer(self, solos, pairs, limit, options):
        import yaml

        from cooke.evaluation import canape_metrics as cm

        doc = yaml.safe_load((options["repo_root"] / TASK_FILE).read_text())
        cfg = cm.calibrate(list(solos), list(pairs), doc, limit,
                           source=dict(note="hrc_metrics own-seed references", solo=[str(s) for s in solos],
                                       pair=[str(p) for p in pairs]))  # fmt: skip

        def score(folder):
            rep = cm.score_run(folder, cfg)
            return dict((rep.get("runs") or [{}])[0], A_H=cfg["solo_active_s"]), cfg["horizon_s"], rep.get("status")

        return score


ADAPTER = CanapeAdapter()
