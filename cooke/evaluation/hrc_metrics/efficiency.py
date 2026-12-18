"""S (team efficiency) and B (human burden) against the run's own-seed references, through each task's scorer.

Progress ``p(t) = 1 - V(s_t)/V(s_0)``, with ``V(s)`` the time the one-human reference H still needs from state ``s``;
``AUC = (1/T) * integral of p over [0, T]``, ``T`` the task time limit (twice H's completion time).
``S = (AUC - AUC_H) / (AUC_HH - AUC_H)``: 0 matches H, 1 matches the two-human reference H-H,
< 0 is less progress over time than the human alone. ``B = (A + V(s_end)) / A_H``, the paper's human burden: the
human's active skill time plus any unfinished work (at H's step times), over H's active skill time (1 for H, < 1 when
the robot takes work off the human, about 0.5 for H-H; for H-H, A counts the first human only). It is the task
scorer's own B.

The scorers live in this package and in ``scripts/run`` (Sandwich ``calibrate_score`` + ``run_metrics``,
Canape ``canape_metrics``, Cleanup ``cleanup_score``, S'mores ``smores_metrics``, Fruit ``fruit_metrics``); they need
the repository's Python environment (numpy, PyYAML). No model calls, no physics.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

MODES = ("own-seed", "task-median")


def _paths():
    for p in (REPO_ROOT, REPO_ROOT / "scripts/run"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def pick_refs(refs, task, seed, mode="own-seed"):
    """(H folders, H-H folders, seeds used) for one run.

    ``refs``: rows {task, seed, condition (solo | pair), folder, sim_s}. ``own-seed`` (the paper's rule): the run's
    seed's H and H-H. ``task-median`` (checks only): Sandwich, Fruit and S'mores the references of the seed with the
    median H time; Canape and Cleanup every seed's references (their calibrators take the median / mean over seeds).
    """
    have = {(int(r["seed"]), r["condition"]): r for r in refs if r["task"] == task}
    if mode == "own-seed":
        s, p = have.get((seed, "solo")), have.get((seed, "pair"))
        if not s or not p:
            raise LookupError(f"no {'H' if not s else 'H-H'} reference for {task} seed {seed}")
        return [s["folder"]], [p["folder"]], [seed]
    seeds = sorted({k[0] for k in have if (k[0], "solo") in have and (k[0], "pair") in have})
    if not seeds:
        raise LookupError(f"no reference pair for {task}")
    if task in ("canape", "cleanup"):
        return [have[(s, "solo")]["folder"] for s in seeds], [have[(s, "pair")]["folder"] for s in seeds], seeds
    sims = sorted((float(have[(s, "solo")]["sim_s"] or 0), s) for s in seeds)
    med = sims[(len(sims) - 1) // 2][1]
    return [have[(med, "solo")]["folder"]], [have[(med, "pair")]["folder"]], [med]


class Efficiency:
    """S and B scorers, built once per (task, references, limit)."""

    def __init__(self, refs, limits, mode="own-seed", fruit_skill=None):
        self.refs, self.limits, self.mode = refs, limits, mode
        self.options = dict(repo_root=REPO_ROOT, fruit_skill=fruit_skill)
        self._cache = {}

    def scorer(self, adapter, solos, pairs, limit):
        key = (adapter.name, tuple(solos), tuple(pairs), limit)
        if key not in self._cache:
            _paths()
            self._cache[key] = adapter.efficiency_scorer([Path(s) for s in solos], [Path(p) for p in pairs], limit,
                                                         self.options)  # fmt: skip
        return self._cache[key]

    def score(self, adapter, seed, episode_folder):
        """{S, B, A_H_s, AUC, success, observed_s, horizon_s, ...} of one episode folder."""
        solos, pairs, used = pick_refs(self.refs, adapter.name, int(seed), self.mode)
        limit = float(self.limits[adapter.name])
        row, horizon, status = self.scorer(adapter, solos, pairs, limit)(Path(episode_folder))
        num = lambda x: float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None  # noqa: E731
        return dict(S=num(row.get("S")), B=num(row.get("B")), A_H_s=num(row.get("A_H")), AUC=num(row.get("AUC")),
                    success=row.get("success"), observed_s=num(row.get("observed_s")), horizon_s=horizon,
                    limit_s=limit, ref_mode=self.mode, ref_seeds=used, ref_solo=[str(s) for s in solos],
                    ref_pair=[str(p) for p in pairs], scorer_status=status,
                    score_reason=row.get("score_reason"))  # fmt: skip
