from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from cooke.evaluation.progress import auc, efficiency_score, human_burden
from cooke.tasks.cleanup import rules as cr

from scripts.run.cleanup import score_records
from scripts.run.cleanup.score_records import (
    ALIASES, ANSWER_WINDOW_S, COMMITMENT_WINDOW_S, COMMIT_RE, DELEGATION_WINDOW_S, Episode,
    HORIZON_900_S, IDLE_GAP_MAX_S, Judged, OFFER_GAP_S, OUT_OF_REACH_MIN_S, OUT_OF_REACH_RE,
    PLACE_MOVE_M, REGRIP_WINDOW_S, RULE_QUESTION_RE, Timeline, UNDO_MIN_S, WORDS, WORKING_THERE_RE,
    _layout_name, fact_of, fact_str, fact_task, read_json, scoring_pre, task_facts, task_kind,
    task_objects, task_pre, task_scoring_pre,
)
from scripts.run.cleanup.score_catalogue import CATALOGUE_IDS


def time_limit_s() -> float:
    """Cleanup's time limit in the evaluation (configs/tasks/cleanup/task.yaml simulation_s: 2 x the one-human run's
    simulation seconds with the success hold, as every task's)."""
    import yaml

    return float(yaml.safe_load((score_records.REPO / "configs/tasks/cleanup/task.yaml").read_text())["simulation_s"])


CALIBRATION_SCHEMA_V1 = "cleanup_mean_reference_v1"
CURVE_VARIANTS = ("m2", "facts", "pre", "rule")
CALIBRATION_SCHEMA_V2 = "cleanup_mean_reference_v2"
CALIBRATION_SCHEMA = "cleanup_mean_reference_v3"
RETURN_COST_TASKS = frozenset({"task_v13.yaml"})
RETURN_COST_TASK_PATHS = ("configs/tasks/cleanup/engine/task.yaml",)


def returns_costed(task_dir) -> bool:
    """Whether a goal's start-true facts are its tool-home facts, so a tool out is remaining work: the benchmark's
    task (RETURN_COST_TASK_PATHS), also as runs recorded it under its earlier file name (RETURN_COST_TASKS)."""
    path = Path(str(task_dir or ""))
    return bool(task_dir) and (path.name in RETURN_COST_TASKS or path.as_posix().endswith(RETURN_COST_TASK_PATHS))


EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
CALIBRATION_DEFINITION = [
    "t_ref(k) = the mean over the used person-alone seeds of the first time each had k units of work done (the "
    "M2_progress timeline's work_done: goal facts true at the start are no work); T_solo = their mean "
    "simulation seconds (M3 sim_s, the success hold included: the time base of the time limit); H_solo = their mean "
    "person active_s; horizon = the time limit (configs/tasks/cleanup/task.yaml simulation_s)",
    "p(t) = min(1, t_ref(k(t)) / T_solo), 1 once all work is done, k(t) the run's work done at t, each value held to "
    "the next sample",
    "AUC = the mean of p(t) over [0, horizon], the last state held; S = (AUC - AUC_solo) / (AUC_pair - AUC_solo), "
    "not clipped; AUC_solo and AUC_pair are the means of the used seeds' own AUCs under t_ref (the same for the "
    "facts / pre / rule curves, AUC_900 and AUC_count), so the seeds' S average 0 and 1 and their sd is the noise floor",
    "B = (H_A + V_end) / H_solo, V_end = T_solo - t_ref(k_end) the work left at the end (0 when all is done)",
    "tool returns (return_cost, v13): out(t) = the goal facts true at the start that are false at t (the tools away "
    "from home), out_ref(k) = the person-alone seeds' mean tools out at the sample t_ref(k) is taken from, c = the "
    "mean of their measured ReturnTool_* durations (every tool, pans included, costs c); p(t) = (t_ref(k) - c * "
    "max(0, out(t) - out_ref(k))) / T_solo clipped at 0, 1 only when every goal fact holds (all work done and no tool "
    "out); V_end = T_solo * (1 - p) of the episode's end state (M2 done / work_done for the M2 curve); without "
    "return_cost p and V_end are as above",
    "T_ratio = completion_sim_s / T_solo (runs that reached the goal); AUC_900 = the mean of p(t) over [0, 900 s] on "
    "the M2 timeline continued with the ledger's events (a recorded extra); AUC_count = the mean over [0, horizon] of "
    "(goal facts true - "
    "true at the start) / work facts",
    "a reference seed is used when it reached the goal (M1_success with a completion time); the others are in no mean "
    "and are listed with the reason",
]


def m2_curve(episode: dict) -> tuple[list[tuple[float, int]], int]:
    """collect_atlas.work_curve: the M2 timeline as (t, work_done) and the work total."""
    m2 = episode.get("M2_progress") or {}
    tl = sorted(((float(x["t"]), int(x.get("work_done") or 0)) for x in (m2.get("timeline") or [])), key=lambda x: x[0])
    return tl, int(m2.get("work_total") or 0)


def m2_out_curve(episode: dict) -> list[tuple[float, int]]:
    """The tools out on the M2 timeline: (t, goal facts true at the start that are false), = (total - work_total) -
    (done - work_done) at each sample (v13: the tool-home facts are the only start facts), with the episode's end
    state (M2 done / work_done) appended at sim_s when it differs from the last sample (a tool the robot moved after
    the person's last task)."""
    m2 = episode.get("M2_progress") or {}
    n_start = int(m2.get("total") or 0) - int(m2.get("work_total") or 0)
    rows = sorted(((float(x["t"]), int(x.get("done") or 0), int(x.get("work_done") or 0))
                   for x in (m2.get("timeline") or [])), key=lambda x: x[0])  # fmt: skip
    out = [(t, n_start - (d - w)) for t, d, w in rows]
    if out and m2.get("done") is not None and m2.get("work_done") is not None:
        end = n_start - (int(m2["done"]) - int(m2["work_done"]))
        if end != out[-1][1]:
            out.append((max(out[-1][0], float((episode.get("M3_time") or {}).get("sim_s") or 0.0)), end))
    return out


def m2_end(episode: dict) -> tuple[int, int] | None:
    """(work_done, tools out) of the episode's end state (M2 done / work_done: a fact the robot made or lost after the
    person's last task is in them, not on a sample); None without them."""
    m2 = episode.get("M2_progress") or {}
    if m2.get("done") is None or m2.get("work_done") is None:
        return None
    n_start = int(m2.get("total") or 0) - int(m2.get("work_total") or 0)
    return int(m2["work_done"]), n_start - (int(m2["done"]) - int(m2["work_done"]))


def out_at_levels(curve: list[tuple[float, int]], outs: list[tuple[float, int]], total: int,
                  finished: bool) -> list[float | None]:  # fmt: skip
    """The tools out at the sample where a (t, work) curve first had k units of work done (t_ref(k)'s sample), per
    k = 0..total; a level reached on no sample of a finished run counts with no tool out (its completion)."""
    out = []
    for k in range(total + 1):
        i = next((i for i, (_, w) in enumerate(curve) if w >= k), None)
        out.append((outs[i][1] if i < len(outs) else 0) if i is not None else (0 if finished else None))
    return out


def merge_steps(curve: list[tuple[float, int]], outs: list[tuple[float, int]]) -> list[tuple[float, int, int]]:
    """Two step curves on one time axis: (t, work, out) at every time either changes (each value held from its
    sample; a time listed twice takes the later row, as the shared AUC does)."""
    times = sorted({t for t, _ in curve} | {t for t, _ in outs})
    rows, i, j, w, o = [], 0, 0, (curve[0][1] if curve else 0), (outs[0][1] if outs else 0)
    for t in times:
        while i < len(curve) and curve[i][0] <= t:
            w = curve[i][1]
            i += 1
        while j < len(outs) and outs[j][0] <= t:
            o = outs[j][1]
            j += 1
        rows.append((t, w, o))
    return rows


def first_time(curve: list[tuple[float, int]], k: int) -> float | None:
    """collect_atlas.first_time: when a (t, work) curve first had at least ``k`` units of work done (None: never)."""
    return next((t for t, w in curve if w >= k), None)


def end_timeline(episode: dict) -> list[tuple[float, int, int]]:
    """collect_atlas.end_timeline: [(t, done, work_done)], the M2 timeline continued past its last sample with the
    attribution ledger's goal-fact events. M2 is sampled when the person ends a task, so a fact the robot made or lost
    after his last task is in the final counts but on no sample. A fact true at the start (its first event a loss, or
    credited to the start) moves done only, any other fact done and work_done. Runs without a ledger (the solo and
    the pair end on a task of their own) keep their M2 timeline."""
    m2 = episode.get("M2_progress") or {}
    tl = sorted(((float(x["t"]), int(x.get("done") or 0), int(x.get("work_done") or 0))
                 for x in (m2.get("timeline") or [])), key=lambda x: x[0])  # fmt: skip
    led = episode.get("attribution") or {}
    events = sorted(led.get("events") or [], key=lambda x: float(x["t"]))
    if not tl or not events:
        return tl
    start, seen = {f for f, v in (led.get("facts") or {}).items() if (v or {}).get("actor") == "start"}, set()
    for x in events:
        if x["fact"] not in seen and x["change"] == "-":
            start.add(x["fact"])
        seen.add(x["fact"])
    t_last, done, work = tl[-1]
    for x in events:
        if float(x["t"]) > t_last:
            d = 1 if x["change"] == "+" else -1
            done, work = done + d, work + (0 if x["fact"] in start else d)
            tl.append((float(x["t"]), done, work))
    if (done, work) != (int(m2.get("done") or 0), int(m2.get("work_done") or 0)):
        tl.append((float((episode.get("M3_time") or {}).get("sim_s") or t_last), int(m2.get("done") or 0),
                   int(m2.get("work_done") or 0)))  # fmt: skip
    return tl


def count_series(episode: dict) -> list[tuple[float, float]]:
    """collect_atlas.Ref.count_series: p_count(t) = (done - done at the start) / work_total on end_timeline, every goal
    fact the same weight (a fact true at the start that is lost takes its share away until it is back)."""
    m2 = episode.get("M2_progress") or {}
    n_work, total = int(m2.get("work_total") or 0), int(m2.get("total") or 0)
    start = total - n_work
    return [(t, (d - start) / n_work) for t, d, _ in end_timeline(episode)] if n_work else []


def stats(xs) -> dict | None:
    """n, mean, sample sd (None for a single value), median, min and max of the numbers among ``xs`` (None and bools
    skipped)."""
    xs = [float(x) for x in xs if x is not None and not isinstance(x, bool)]
    if not xs:
        return None
    return dict(n=len(xs), mean=statistics.fmean(xs), sd=statistics.stdev(xs) if len(xs) > 1 else None,
                median=statistics.median(xs), min=min(xs), max=max(xs))  # fmt: skip


def run_view(
    ref: "Ref", folder, episode: dict, curve: list, h_a, used: bool = True, excluded: str | None = None
) -> dict:
    """A reference seed as the tables and plots show it: its S and B (M2 curve), T_ratio, S_count and p(t)."""
    sc = ref.score("m2", curve, h_a, m2_out_curve(episode), m2_end(episode))
    more = ref.more(episode)
    m2, m3 = episode.get("M2_progress") or {}, episode.get("M3_time") or {}
    return dict(folder=str(folder), seed=(episode.get("condition") or {}).get("seed"), used=used, excluded=excluded,
                success=bool(episode.get("M1_success")), facts_done=m2.get("done"), facts_total=m2.get("total"),
                sim_s=m3.get("sim_s"), completion_s=m3.get("completion_sim_s"), AUC=sc["AUC"], S=sc["S"], B=sc["B"],
                T_ratio=more["T_ratio"], S_count=more["S_count"],
                p_curve=[[round(t, 2), round(p, 4)] for t, p in ref.p_series(episode)])  # fmt: skip


class Ref:
    """collect_atlas.Ref: the reference solo's work curve as the cost model (p(k) = t_solo(k) / T_solo), the solo's
    and the pair's AUC per curve variant (and AUC_900, AUC_count), and the scores of a run's curve."""

    kind = "single run"

    def __init__(self, solo_curves: dict[str, list], pair_curves: dict[str, list] | None, T: float, H: float,
                 total: int, solo_episode: dict | None = None, pair_episode: dict | None = None,
                 horizon: float | None = None, solo_outs: dict[str, list] | None = None,
                 pair_outs: dict[str, list] | None = None, returns: dict | None = None):  # fmt: skip
        self.solo_tl = solo_curves["m2"]
        self.T, self.H, self.total = float(T), float(H), int(total)
        self.horizon = float(horizon) if horizon is not None else time_limit_s()
        self.returns = returns
        self.check_returns()
        self.auc_solo = {k: self.auc(c, (solo_outs or {}).get(k)) for k, c in solo_curves.items()}
        self.auc_pair = ({k: self.auc(c, (pair_outs or {}).get(k)) for k, c in pair_curves.items()}
                         if pair_curves else None)  # fmt: skip
        self.auc900_solo = None if solo_episode is None else self.auc_900(solo_episode)
        self.auc900_pair = None if pair_episode is None else self.auc_900(pair_episode)
        self.count_solo = None if solo_episode is None else self.auc_count(solo_episode)
        self.count_pair = None if pair_episode is None else self.auc_count(pair_episode)
        self._episodes = dict(solo=solo_episode, pair=pair_episode)

    def p_of(self, k: int) -> float:
        """p of k units of work alone (the six-unit measure; task_progress draws it). With the tool-return cost the
        scores use p_state."""
        if k >= self.total:
            return 1.0
        t = first_time(self.solo_tl, k)
        if t is None:
            return 0.0
        return t / self.T

    def t_level(self, k: int) -> float | None:
        """t_ref(k): when the reference solo first had k units of work done (None: never)."""
        return first_time(self.solo_tl, k)

    def p_state(self, k: int, out: int | float | None = None) -> float:
        """p of a state with k units of work done and ``out`` tools away from home. Without the tool-return cost (or
        without ``out``): min(1, p_of(k)). With it: 1 only when all work is done and no tool is out, else
        (t_ref(k) - c * max(0, out - out_ref(k))) / T_solo clipped at 0: the solo's time to this level less a return
        for every tool out beyond the solo's own at that level (a tool taken before any work is done makes it 0)."""
        if self.returns is None or out is None:
            return min(1.0, self.p_of(k))
        if k >= self.total and out <= 0:
            return 1.0
        k = max(0, min(int(k), self.total))
        t = self.t_level(k)
        if t is None:
            return 0.0
        c, ref_out = float(self.returns["return_s"]), self.returns["tools_out"][k]
        return min(1.0, max(0.0, (t - c * max(0.0, out - (ref_out or 0.0))) / self.T))

    def check_returns(self) -> None:
        """A tool-return cost must leave p < 1 in every state short of the goal: t_ref(k) < T_solo at every level."""
        if self.returns is None:
            return
        outs, c = self.returns.get("tools_out") or [], self.returns.get("return_s")
        if c is None or not math.isfinite(float(c)) or float(c) <= 0 or len(outs) != self.total + 1:
            raise ValueError(
                f"tool-return cost: return_s {c!r} and {len(outs)} tools_out levels for {self.total} units"
            )
        for k in range(self.total + 1):
            t = self.t_level(k)
            if (t or 0.0) >= self.T:
                raise ValueError(
                    f"tool-return cost: level {k} reaches p = 1 short of the goal ({t} >= T_solo {self.T})"
                )

    def p_points(self, curve: list[tuple[float, int]], outs: list[tuple[float, int]] | None = None) -> list:
        """[(t, p)] of a work curve (with its tools-out curve when the returns are costed)."""
        if self.returns is None or outs is None:
            return [(t, min(1.0, self.p_of(w))) for t, w in curve]
        return [(t, self.p_state(w, o)) for t, w, o in merge_steps(curve, outs)]

    def auc(self, curve: list[tuple[float, int]], outs: list[tuple[float, int]] | None = None) -> float:
        return auc(self.p_points(curve, outs), self.horizon)

    def p_series(self, episode: dict) -> list[tuple[float, float]]:
        """p(t) on end_timeline: the curve of AUC_900 and of the plots (inside T_solo it is AUC's own curve unless a
        ledger event after the person's last task comes before T_solo). With the tool-return cost, out = the start
        facts false at each point."""
        if self.returns is None:
            return [(t, min(1.0, self.p_of(w))) for t, _, w in end_timeline(episode)]
        m2 = episode.get("M2_progress") or {}
        n_start = int(m2.get("total") or 0) - int(m2.get("work_total") or 0)
        return [(t, self.p_state(w, n_start - (d - w))) for t, d, w in end_timeline(episode)]

    def auc_900(self, episode: dict) -> float:
        return auc(self.p_series(episode), HORIZON_900_S)

    def auc_count(self, episode: dict) -> float | None:
        cs = count_series(episode)
        return auc(cs, self.horizon) if cs else None

    def score(self, variant: str, curve: list[tuple[float, int]], h_a: float | None,
              outs: list[tuple[float, int]] | None = None, end: tuple[int, int] | None = None) -> dict:  # fmt: skip
        """AUC, S, B and V_end of a work curve; ``outs`` its tools-out curve (used when the returns are costed: then
        V_end = T_solo * (1 - p) of the end state, the work left including every tool still out; ``end`` = (work,
        out) of that state, default the curves' last points; the M2 curve passes the episode's own, m2_end)."""
        value = self.auc(curve, outs)
        a_solo = self.auc_solo.get(variant)
        a_pair = self.auc_pair.get(variant) if self.auc_pair else None
        S = efficiency_score(value, a_solo, a_pair)
        end_w = curve[-1][1] if curve else 0
        if self.returns is not None and outs is not None:
            k_end, o_end = end if end is not None else (end_w, outs[-1][1] if outs else 0)
            v_end = self.T * (1.0 - self.p_state(k_end, o_end))
        else:
            v_end = self.T * (1.0 - min(1.0, self.p_of(end_w))) if end_w < self.total else 0.0
        B = None if h_a is None else human_burden(float(h_a), v_end, self.H)
        return dict(AUC=value, S=S, B=B, V_end=v_end)

    def more(self, episode: dict) -> dict:
        """collect_atlas.Ref.more: T_ratio, AUC_900 / S_900, AUC_count / S_count."""
        comp = (episode.get("M3_time") or {}).get("completion_sim_s")
        t_ratio = None if comp is None or not episode.get("M1_success") else float(comp) / self.T
        auc900, auc_count = self.auc_900(episode), self.auc_count(episode)
        return dict(T_ratio=t_ratio, AUC_900=auc900,
                    S_900=efficiency_score(auc900, self.auc900_solo, self.auc900_pair), AUC_count=auc_count,
                    S_count=efficiency_score(auc_count, self.count_solo, self.count_pair))  # fmt: skip

    def applies_to(self, ep: Episode) -> str | None:
        """Why this reference cannot score ``ep`` (None: it can). A single-run reference is taken as given."""
        return None

    def role_of(self, folder) -> dict | None:
        """The folder's part in this reference: dict(role="solo" | "pair", used, reason), None for any other run."""
        key = os.path.realpath(str(folder))
        for role in ("solo", "pair"):
            f = getattr(self, f"{role}_folder", None)
            if f and os.path.realpath(f) == key:
                return dict(role=role, used=True, reason=None)
        return None

    def describe(self) -> dict:
        """What a score cites: the reference runs and the values S and B are scaled with."""
        return dict(kind=self.kind, solo=getattr(self, "solo_folder", None), pair=getattr(self, "pair_folder", None),
                    T=self.T, H=self.H, horizon_s=self.horizon, work_total=self.total, returns=self.returns,
                    auc_solo=self.auc_solo,
                    auc_pair=self.auc_pair,
                    auc900_solo=self.auc900_solo, auc900_pair=self.auc900_pair, count_solo=self.count_solo,
                    count_pair=self.count_pair)  # fmt: skip

    def reference_view(self) -> dict:
        """The references as the plots draw them: per role the runs (S, B, T_ratio, S_count, p(t)) and the S and B
        statistics over the used ones (one run each here, so no sd)."""
        out = dict(kind=self.kind, T=self.T, H=self.H, horizon_s=self.horizon, horizon_900_s=HORIZON_900_S)
        for role in ("solo", "pair"):
            e = self._episodes.get(role)
            if not e:
                out[role] = None
                continue
            h_a = ((e.get("M4_workload") or {}).get("person") or {}).get("active_s")
            run = run_view(self, getattr(self, f"{role}_folder", None), e, m2_curve(e)[0], h_a)
            out[role] = dict(n=1, S=stats([run["S"]]), B=stats([run["B"]]), runs=[run], excluded=[])
        return out


class MeanRef(Ref):
    """A reference averaged over seeds, from a calibration (``calibrate``; its JSON is what the scores cite). The cost
    of k units of work is t_ref(k), the mean over the person-alone seeds of the time each first had k done: p(t) =
    t_ref(k(t)) / T_solo, with T_solo and H_solo the seeds' mean completion and active times. AUC_solo and AUC_pair
    (every curve variant; AUC_900 and AUC_count too) are the means of the seeds' own values under this cost model, so
    the solo seeds' S average 0 and the pair seeds' 1, and their sd is the metric's noise floor. A seed that did not
    reach the goal is in no mean (the calibration lists it, and group statistics leave it out)."""

    kind = "mean over seeds"

    def __init__(self, cal: dict, path: str | Path | None = None, sha256: str | None = None):
        self.cal, self.path, self.sha256 = cal, None if path is None else str(path), sha256
        self.total = int(cal["work_total"])
        self.t_ref = [float(t) for t in cal["cost_model"]["t_mean_s"]]
        if len(self.t_ref) != self.total + 1:
            raise ValueError(f"calibration cost model: {len(self.t_ref)} work levels for {self.total} units of work")
        self.T, self.H = float(cal["T_solo_s"]["mean"]), float(cal["H_solo_s"]["mean"])
        self.horizon = float(cal["horizon_s"]) if cal.get("schema") != CALIBRATION_SCHEMA_V1 else self.T
        self.solo_tl = [(t, k) for k, t in enumerate(self.t_ref)]
        rc = cal.get("return_cost")
        self.returns = None if not rc else dict(return_s=float(rc["return_s"]), tools_out=list(rc["tools_out_mean"]))
        self.check_returns()
        refs = cal.get("references") or {}
        solo, pair = refs.get("solo") or {}, refs.get("pair") or {}
        has_pair = bool(pair.get("n"))

        def mean(block: dict, key: str):
            return (block.get(key) or {}).get("mean")

        self.auc_solo = {v: mean(solo.get("AUC") or {}, v) for v in CURVE_VARIANTS}
        self.auc_pair = {v: mean(pair.get("AUC") or {}, v) for v in CURVE_VARIANTS} if has_pair else None
        self.auc900_solo, self.count_solo = mean(solo, "AUC_900"), mean(solo, "AUC_count")
        self.auc900_pair = mean(pair, "AUC_900") if has_pair else None
        self.count_pair = mean(pair, "AUC_count") if has_pair else None
        where = self.path or "calibration in memory"
        self.solo_folder = f"{where}: mean of {solo.get('n', '?')} person-alone seeds"
        self.pair_folder = f"{where}: mean of {pair.get('n')} two-person seeds" if has_pair else None
        self.solo_tasks = [dict(task=t, task_satisfied=True, t_start=0.0, t_end=float(d))
                           for t, d in (cal.get("solo_task_durations_s") or {}).items()]  # fmt: skip
        self._episodes = {}

    def p_of(self, k: int) -> float:
        if k >= self.total:
            return 1.0
        return 0.0 if k < 0 else self.t_ref[k] / self.T

    def t_level(self, k: int) -> float | None:
        return self.t_ref[k] if 0 <= k <= self.total else None

    def pair_layouts(self) -> dict[str, set]:
        """The two-person scene(s) this calibration was made with: layout file name -> the people counts of its used
        two-person reference runs (v13: configs/tasks/cleanup/pair.yaml task.scene,
        cooke_cleanup_ep1_v13_pair.yaml, 2 people). The calibration's ``task.layout`` is the person-alone scene."""
        out = {}
        for r in ((self.cal.get("references") or {}).get("pair") or {}).get("runs") or []:
            cond = r.get("condition") or {}
            if r.get("used") and cond.get("layout"):
                out.setdefault(_layout_name(cond["layout"]), set()).add(int(cond.get("people") or 2))
        return out

    def applies_to(self, ep: Episode) -> str | None:
        n = ep.m2.get("work_total")
        if n is not None and int(n) != self.total:
            return f"the calibration counts {self.total} units of work, this run {n}"
        task = self.cal.get("task") or {}
        want, have = task.get("task_dir"), ep.condition.get("task_dir")
        if want and have and Path(want).name != Path(have).name:
            return f"the calibration's task_dir is {want}, this run's {have}"
        want, have = task.get("layout"), ep.condition.get("layout")
        if want and have and _layout_name(want) != _layout_name(have):
            pair = self.pair_layouts()
            if ep.people not in pair.get(_layout_name(have), ()):
                known = f" or its two-person layout {', '.join(sorted(pair))}" if pair else ""
                return f"the calibration's layout is {want}{known}, this run's {have} ({ep.people} people)"
        return None

    def role_of(self, folder) -> dict | None:
        key = os.path.realpath(str(folder))
        for role in ("solo", "pair"):
            for r in ((self.cal.get("references") or {}).get(role) or {}).get("runs") or []:
                if os.path.realpath(r["folder"]) == key:
                    return dict(role=role, used=bool(r.get("used")), reason=r.get("excluded"))
        return None

    def describe(self) -> dict:
        refs = self.cal.get("references") or {}
        return dict(super().describe(), calibration=self.path, sha256=self.sha256, schema=self.cal.get("schema"),
                    created_utc=self.cal.get("created_utc"), n_solo=(refs.get("solo") or {}).get("n"),
                    n_pair=(refs.get("pair") or {}).get("n"), summary=self.cal.get("summary"))  # fmt: skip

    def reference_view(self) -> dict:
        out = dict(
            kind=self.kind,
            T=self.T,
            H=self.H,
            horizon_s=self.horizon,
            horizon_900_s=HORIZON_900_S,
            calibration=self.path,
        )
        for role in ("solo", "pair"):
            b = (self.cal.get("references") or {}).get(role) or {}
            if not b.get("runs"):
                out[role] = None
                continue
            keys = ("folder", "seed", "used", "excluded", "success", "facts_done", "facts_total", "sim_s", "completion_s",
                    "T_ratio", "S_count", "p_curve")  # fmt: skip
            runs = [dict({k: r.get(k) for k in keys}, AUC=(r.get("AUC") or {}).get("m2"), S=(r.get("S") or {}).get("m2"),
                         B=r.get("B")) for r in b["runs"]]  # fmt: skip
            out[role] = dict(n=b.get("n"), S=(b.get("S") or {}).get("m2"), B=b.get("B"), runs=runs,
                             excluded=b.get("excluded") or [])  # fmt: skip
        return out


def curves_of(ep: Episode, judged: Judged) -> dict[str, list]:
    out = dict(m2=m2_curve(ep.episode)[0])
    out.update(judged.work_curves())
    return out


def fact_out_curve(ep: Episode, tl: Timeline) -> list[tuple[float, int]]:
    """(t, goal facts true at the start that are false) on the fact timeline (tick resolution): the tools away from
    home in v13, for the facts / pre / rule curves."""
    deltas: list[tuple[float, int]] = []
    for f in ep.start_done:
        free = 0.0
        for a, b, *_ in tl.intervals(f):
            if a > free:
                deltas += [(free, 1), (a, -1)]
            if b is None:
                free = None
                break
            free = max(free, b)
        if free is not None:
            deltas.append((free, 1))
    deltas.sort()
    points, n = [(0.0, 0)], 0
    for t, d in deltas:
        n += d
        if points[-1][0] == t:
            points[-1] = (t, n)
        else:
            points.append((t, n))
    return points


def outs_of(ep: Episode, judged: Judged) -> dict[str, list]:
    """The tools-out curve of each work curve (curves_of): the M2 timeline's for m2, the fact timeline's for the
    others."""
    facts = fact_out_curve(ep, judged.tl)
    return dict(m2=m2_out_curve(ep.episode), facts=facts, pre=facts, rule=facts)


def return_tool_s(durations: dict[str, float]) -> float | None:
    """c: the mean of the measured ReturnTool_* task durations (task_durations; None when none was measured)."""
    xs = [float(v) for k, v in durations.items() if k.startswith("ReturnTool_")]
    return statistics.fmean(xs) if xs else None


def single_returns(ep: Episode) -> dict | None:
    """The tool-return cost of a single-run reference solo (RETURN_COST_TASKS goals only, else None): c from its own
    ReturnTool_* tasks, out_ref(k) from its M2 timeline. Raises ValueError for a costed goal without a return."""
    if not returns_costed(ep.condition.get("task_dir")):
        return None
    c = return_tool_s(task_durations([dict(_tasks=ep.tasks)]))
    if c is None:
        raise ValueError(f"{ep.folder}: the reference solo returned no tool (no ReturnTool_* task): no return cost")
    curve, total = m2_curve(ep.episode)
    finished = bool(ep.episode.get("M1_success")) and ep.m3.get("completion_sim_s") is not None
    return dict(return_s=c, tools_out=out_at_levels(curve, m2_out_curve(ep.episode), total, finished))


def make_ref(solo: Path | None, pair: Path | None) -> Ref | None:
    if solo is None:
        return None
    solo_ep = Episode(solo)
    if not solo_ep.episode:
        return None
    solo_judged = Judged(solo_ep, Timeline(solo_ep))
    solo_curves, solo_outs = curves_of(solo_ep, solo_judged), outs_of(solo_ep, solo_judged)
    pair_curves, pair_outs, pair_episode = None, None, None
    if pair is not None:
        pair_ep = Episode(pair)
        if pair_ep.episode:
            pair_judged = Judged(pair_ep, Timeline(pair_ep))
            pair_curves, pair_outs = curves_of(pair_ep, pair_judged), outs_of(pair_ep, pair_judged)
            pair_episode = pair_ep.episode
    tl, total = m2_curve(solo_ep.episode)
    T = float(solo_ep.sim_s or solo_ep.m3.get("completion_sim_s") or (tl[-1][0] if tl else 1.0))
    H = float((solo_ep.m4.get("person") or {}).get("active_s") or T)
    ref = Ref(solo_curves, pair_curves, T, H, total, solo_episode=solo_ep.episode, pair_episode=pair_episode,
              solo_outs=solo_outs, pair_outs=pair_outs, returns=single_returns(solo_ep))  # fmt: skip
    ref.solo_folder, ref.pair_folder = str(solo), None if pair is None else str(pair)
    ref.solo_tasks = solo_ep.tasks
    ref.solo_ep = solo_ep
    return ref


def run_provenance(folder: Path) -> dict:
    """Where a run came from: its campaign's frozen source (source/source.json beside the seed folders, or in the
    folder itself), the crumb jitter its process log printed (cleanup_common.jitter_crumbs: 0 when the log has no
    such line, None without a log) and its episode.json's hash."""
    folder = Path(folder)
    src_path = next((p for p in (folder / "source" / "source.json", folder.parent / "source" / "source.json")
                     if p.exists()), None)  # fmt: skip
    src = (read_json(src_path) or {}) if src_path is not None else {}
    jitter = None
    try:
        with (folder / "process.log").open(errors="replace") as f:
            jitter = 0.0
            for i, line in enumerate(f):
                if line.startswith('{"crumb_jitter_m"'):
                    jitter = float(json.loads(line)["crumb_jitter_m"])
                    break
                if i > 5000:
                    break
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        digest = hashlib.sha256((folder / "episode.json").read_bytes()).hexdigest()
    except OSError:
        digest = None
    edits = None
    if src:
        edits = src.get("tracked_diff_sha256") not in (None, EMPTY_SHA256) or bool(src.get("untracked_files"))
    return dict(code_revision=src.get("code_revision"), source_local_edits=edits,
                source_manifest=None if src_path is None else str(src_path.resolve()), crumb_jitter_m=jitter,
                episode_sha256=digest)  # fmt: skip


def reference_run(folder: Path) -> dict:
    """One reference seed: what the calibration averages (its first time at each work level, completion and active
    seconds, curves) and where it came from. Underscored keys stay in memory."""
    folder = Path(folder)
    ep = Episode(folder)
    e = ep.episode
    if not e:
        return dict(folder=str(folder.resolve()), seed=None, used=False, excluded="no episode.json",
                    provenance=run_provenance(folder))  # fmt: skip
    m2, m3 = ep.m2, ep.m3
    total = int(m2.get("work_total") or 0)
    comp = m3.get("completion_sim_s")
    finished = bool(e.get("M1_success")) and comp is not None and not e.get("partial")
    judged = Judged(ep, Timeline(ep))
    curves, outs = curves_of(ep, judged), outs_of(ep, judged)
    t_k = [first_time(curves["m2"], k) for k in range(total + 1)]
    if finished:
        t_k = [float(comp) if t is None else t for t in t_k]
    out_k = out_at_levels(curves["m2"], outs["m2"], total, finished)
    person = ep.m4.get("person") or {}
    cond = ep.condition
    why = None if finished else f"did not finish: {m2.get('done')}/{m2.get('total')} goal facts, stop {e.get('stop')}"
    return dict(folder=str(folder.resolve()), seed=cond.get("seed"), used=finished, excluded=why,
                success=bool(e.get("M1_success")), stop=e.get("stop"), facts_done=m2.get("done"),
                facts_total=m2.get("total"), work_done=m2.get("work_done"), work_total=total, completion_s=comp,
                sim_s=ep.sim_s, H_s=person.get("active_s"), t_of_k_s=t_k, tools_out_of_k=out_k,
                condition=dict(people=ep.people, robot=cond.get("robot"),
                               human_policy=cond.get("human_policy") or cond.get("policy"),
                               language=cond.get("language"), task_dir=cond.get("task_dir"), layout=cond.get("layout")),
                provenance=run_provenance(folder), _curves=curves, _outs=outs, _episode=e, _tasks=ep.tasks)  # fmt: skip


def task_durations(rows: list[dict]) -> dict[str, float]:
    """Per task the mean over the seeds of its first successful run's duration (the makespan bound's durations)."""
    per = defaultdict(list)
    for r in rows:
        seen = set()
        for t in r.get("_tasks") or []:
            if t.get("task_satisfied") is True and t.get("t_end") is not None and t["task"] not in seen:
                seen.add(t["task"])
                per[t["task"]].append(float(t["t_end"]) - float(t["t_start"]))
    return {k: statistics.fmean(v) for k, v in sorted(per.items())}


def scorer_provenance(argv=None) -> dict:
    """This checkout's commit and whether the scorer differs from it (the calibration's own provenance)."""

    def git(*args):
        try:
            out = subprocess.run(["git", "-C", str(score_records.REPO), *args], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    script = Path(__file__).resolve().with_name("cleanup_score.py")
    rel_script = str(script.relative_to(score_records.REPO)) if script.is_relative_to(score_records.REPO) else str(script)
    sources = [script.with_name(name) for name in ("score_records.py", "score_catalogue.py", "score_metrics.py")]
    status = git("status", "--porcelain", "--", rel_script, *(str(path) for path in sources))
    return dict(script=rel_script, code_revision=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                script_modified=None if status is None else bool(status),
                argv=None if argv is None else [str(a) for a in argv])  # fmt: skip


def rounded(x, nd: int = 6):
    """``x`` with every float rounded to ``nd`` decimals (the calibration JSON; scores use what the JSON holds), a
    rounded -0.0 written as 0.0."""
    if isinstance(x, float):
        return round(x, nd) + 0.0
    if isinstance(x, dict):
        return {k: rounded(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, nd) for v in x]
    return x


def calibrate(solo_folders, pair_folders=(), argv=None) -> dict:
    """The mean-over-seeds calibration (MeanRef) from person-alone and two-person reference runs: the cost model
    t_ref(k), T_solo and H_solo from the person-alone seeds that reached the goal; every seed's values under it; the
    solo's and the pair's means and sds (each seed's S against those means: the noise floor); provenance per seed
    (its campaign's code_revision, the crumb jitter, its episode.json's hash) and of this scorer. Raises ValueError
    without a finished person-alone run, or for runs of different tasks."""
    solo = [reference_run(Path(f)) for f in solo_folders]
    pair = [reference_run(Path(f)) for f in pair_folders]
    used_solo = [r for r in solo if r["used"]]
    used = used_solo + [r for r in pair if r["used"]]
    if not used_solo:
        raise ValueError("no person-alone run that reached the goal: nothing to calibrate on")
    totals = sorted({r["work_total"] for r in used})
    if len(totals) != 1:
        raise ValueError(f"the reference runs count different work ({totals}): one task per calibration")
    task_files = sorted({Path(r["condition"]["task_dir"] or "").name for r in used})
    solo_layouts = sorted({_layout_name(r["condition"]["layout"]) for r in used_solo})
    pair_layouts = sorted({_layout_name(r["condition"]["layout"]) for r in used if r not in used_solo})
    if len(task_files) != 1 or len(solo_layouts) != 1 or len(pair_layouts) > 1:
        raise ValueError(
            f"the reference runs are of different tasks or layouts: {task_files}, solo {solo_layouts}, "
            f"pair {pair_layouts}"
        )
    total = totals[0]
    levels = [[r["t_of_k_s"][k] for r in used_solo] for k in range(total + 1)]
    T, H = stats(r["sim_s"] for r in used_solo), stats(r["H_s"] for r in used_solo)
    if H is None:
        raise ValueError("the person-alone runs record no active time (M4_workload person active_s)")
    durations = task_durations(used_solo)
    return_cost = None
    if returns_costed(used_solo[0]["condition"]["task_dir"]):
        c = return_tool_s(durations)
        if c is None:
            raise ValueError("the person-alone runs returned no tool (no ReturnTool_* task): no tool-return cost")
        outs = [[r["tools_out_of_k"][k] for r in used_solo] for k in range(total + 1)]
        return_cost = dict(return_s=c, from_tasks={k: v for k, v in durations.items() if k.startswith("ReturnTool_")},
                           tools_out_mean=[statistics.fmean(x) for x in outs],
                           tools_out_sd=[statistics.stdev(x) if len(x) > 1 else None for x in outs])  # fmt: skip
    cal = dict(schema=CALIBRATION_SCHEMA,
               status="diagnostic estimate: the person-alone seeds' mean order of work stands in for the cost of each "
                      "unit of work (the Atlas's work model), averaged over seeds",
               summary=None, definition=CALIBRATION_DEFINITION,
               task=dict(task_dir=used_solo[0]["condition"]["task_dir"], layout=used_solo[0]["condition"]["layout"]),
               work_total=total, T_solo_s=T, H_solo_s=H, horizon_s=time_limit_s(), horizon_900_s=HORIZON_900_S,
               cost_model=dict(k=list(range(total + 1)), t_mean_s=[statistics.fmean(x) for x in levels],
                               t_sd_s=[statistics.stdev(x) if len(x) > 1 else None for x in levels]),
               return_cost=return_cost,
               references=None, solo_task_durations_s=durations, scorer=scorer_provenance(argv),
               created_utc=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))  # fmt: skip
    ref = MeanRef(cal)
    for r in solo + pair:
        if r.get("_curves") is None:
            continue
        sc = {v: ref.score(v, r["_curves"][v], r["H_s"], r["_outs"][v], m2_end(r["_episode"]) if v == "m2" else None)
              for v in CURVE_VARIANTS}  # fmt: skip
        r["values"] = dict(AUC={v: sc[v]["AUC"] for v in CURVE_VARIANTS}, B=sc["m2"]["B"], B_pre=sc["pre"]["B"],
                           B_rule=sc["rule"]["B"], V_end_s=sc["m2"]["V_end"], **ref.more(r["_episode"]),
                           p_curve=[[round(t, 2), round(p, 4)] for t, p in ref.p_series(r["_episode"])])  # fmt: skip

    def use(rows):
        return [r for r in rows if r["used"]]

    cal["references"] = {
        role: dict(n=len(use(rows)), n_given=len(rows),
                   AUC={v: stats(r["values"]["AUC"][v] for r in use(rows)) for v in CURVE_VARIANTS},
                   AUC_900=stats(r["values"]["AUC_900"] for r in use(rows)),
                   AUC_count=stats(r["values"]["AUC_count"] for r in use(rows)))  # fmt: skip
        for role, rows in (("solo", solo), ("pair", pair))
    }
    ref = MeanRef(cal)
    for r in solo + pair:
        v = r.get("values")
        if v is None:
            continue
        v["S"] = {x: efficiency_score(v["AUC"][x], ref.auc_solo.get(x), (ref.auc_pair or {}).get(x))
                  for x in CURVE_VARIANTS}  # fmt: skip
        v["S_900"] = efficiency_score(v["AUC_900"], ref.auc900_solo, ref.auc900_pair)
        v["S_count"] = efficiency_score(v["AUC_count"], ref.count_solo, ref.count_pair)
    for role, rows in (("solo", solo), ("pair", pair)):
        b, u = cal["references"][role], use(rows)
        b.update(S={x: stats(r["values"]["S"][x] for r in u) for x in CURVE_VARIANTS},
                 S_900=stats(r["values"]["S_900"] for r in u), S_count=stats(r["values"]["S_count"] for r in u),
                 B=stats(r["values"]["B"] for r in u), B_pre=stats(r["values"]["B_pre"] for r in u),
                 B_rule=stats(r["values"]["B_rule"] for r in u), T_ratio=stats(r["values"]["T_ratio"] for r in u),
                 completion_s=stats(r["completion_s"] for r in u), H_s=stats(r["H_s"] for r in u),
                 code_revisions=sorted({(r.get("provenance") or {}).get("code_revision") or "unknown" for r in rows}),
                 crumb_jitter_m=sorted({(r.get("provenance") or {}).get("crumb_jitter_m") for r in rows},
                                       key=lambda x: (x is None, x or 0.0)),
                 excluded=[dict(folder=r["folder"], seed=r["seed"], reason=r["excluded"]) for r in rows if not r["used"]],
                 runs=[dict({k: x for k, x in r.items() if not k.startswith("_") and k != "values"},
                            **(r.get("values") or {})) for r in rows])  # fmt: skip
    s, p = cal["references"]["solo"], cal["references"]["pair"]

    def mean_sd(block, *path):
        x = block
        for k in path:
            x = (x or {}).get(k)
        return (None, None) if not x else (x["mean"], x["sd"])

    cal["summary"] = dict(
        n_solo=s["n"], n_pair=p["n"], excluded=s["excluded"] + p["excluded"],
        T_solo_s=T["mean"], T_solo_sd_s=T["sd"], H_solo_s=H["mean"], H_solo_sd_s=H["sd"], horizon_s=cal["horizon_s"],
        AUC_solo=mean_sd(s, "AUC", "m2")[0], AUC_solo_sd=mean_sd(s, "AUC", "m2")[1],
        AUC_pair=mean_sd(p, "AUC", "m2")[0], AUC_pair_sd=mean_sd(p, "AUC", "m2")[1],
        S_solo_sd=mean_sd(s, "S", "m2")[1], S_pair_sd=mean_sd(p, "S", "m2")[1],
        B_solo_sd=mean_sd(s, "B")[1], B_pair=mean_sd(p, "B")[0], B_pair_sd=mean_sd(p, "B")[1],
        T_ratio_pair=mean_sd(p, "T_ratio")[0], T_ratio_pair_sd=mean_sd(p, "T_ratio")[1],
        S_count_solo_sd=mean_sd(s, "S_count")[1], S_count_pair_sd=mean_sd(p, "S_count")[1],
        code_revisions=dict(solo=s["code_revisions"], pair=p["code_revisions"]),
        crumb_jitter_m=dict(solo=s["crumb_jitter_m"], pair=p["crumb_jitter_m"]),
    )  # fmt: skip
    return cal


def resolve_path(path) -> Path:
    """A path as given (absolute, or relative to the working directory), else relative to this checkout."""
    p = Path(path)
    if p.is_absolute() or p.exists() or not (score_records.REPO / p).exists():
        return p
    return score_records.REPO / p


def load_calibration(path) -> MeanRef:
    """A MeanRef from a calibration JSON (--calibrate), with the file's path and sha256 for the scores to cite."""
    p = resolve_path(path)
    raw = p.read_bytes()
    cal = json.loads(raw)
    if cal.get("schema") not in (CALIBRATION_SCHEMA, CALIBRATION_SCHEMA_V2, CALIBRATION_SCHEMA_V1):
        raise ValueError(f"{p}: not a {CALIBRATION_SCHEMA} calibration (schema {cal.get('schema')!r})")
    return MeanRef(cal, path=p, sha256=hashlib.sha256(raw).hexdigest())


def write_calibration(cal: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rounded(cal), indent=1, ensure_ascii=False) + "\n")
    return path


GLOB_CHARS = frozenset("*?[")
RUN_FILES = ("episode.json", "episode_partial.json", "condition.json", "process.json")


def expand_folders(patterns) -> list[Path]:
    """Run folders from paths and globs, in order: each glob's matches sorted, keeping the folders that hold a run
    (an episode.json, condition.json or process.json: a campaign's source/ and scene_cache/ are skipped); a plain path
    is kept as given (a missing episode.json is then reported by its score); duplicates dropped."""
    if isinstance(patterns, (str, Path)):
        patterns = [patterns]
    out, seen = [], set()
    for pat in patterns or []:
        pat = str(pat)
        if GLOB_CHARS & set(pat):
            found = [Path(m) for m in sorted(glob.glob(pat)) if any((Path(m) / n).exists() for n in RUN_FILES)]
            if not found:
                print(f"warning: no run folder matches {pat}", file=sys.stderr)
        else:
            found = [Path(pat)]
        for f in found:
            key = os.path.realpath(f)
            if key not in seen:
                seen.add(key)
                out.append(f)
    return out


def build_ref(spec, argv=None) -> Ref | None:
    """A reference from a manifest entry: {"calibration": JSON} (MeanRef), or {"solo": folder(s), "pair": folder(s)}
    with folders or globs: one of each is the single-run Ref, more than one a MeanRef computed in memory."""
    if spec is None or isinstance(spec, Ref):
        return spec
    if spec.get("calibration"):
        return load_calibration(spec["calibration"])
    solos, pairs = expand_folders(spec.get("solo") or []), expand_folders(spec.get("pair") or [])
    if not solos:
        return None
    if len(solos) == 1 and len(pairs) <= 1:
        return make_ref(solos[0], pairs[0] if pairs else None)
    return MeanRef(rounded(calibrate(solos, pairs, argv)))


EMPTY_HANDED_RECOVERIES = ("Recover_posture", "Recover_make_way", "Recover_none")


def union_s(spans) -> float:
    """Seconds covered by the union of the (start, end) spans."""
    total, last = 0.0, None
    for a, b in sorted((float(a), float(b)) for a, b in spans if b is not None and b > a):
        if last is None or a > last:
            total, last = total + b - a, b
        elif b > last:
            total, last = total + b - last, b
    return total


def median(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def rnd(x, n=3):
    if x is None or isinstance(x, (bool, int, str)):
        return x
    return round(float(x), n) if isinstance(x, float) else x


def overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def hold_episodes(ep: Episode, obj: str) -> list[tuple[float, float | None]]:
    """The robot's continuous holds of ``obj``: [(grasp t, release t or None)]."""
    out, open_at = [], None
    for e in sorted(ep.robot_holds, key=lambda x: x["t"]):
        if e.get("object") != obj:
            continue
        if e["event"] == "grasp" and open_at is None:
            open_at = float(e["t"])
        elif e["event"] == "release" and open_at is not None:
            out.append((open_at, float(e["t"])))
            open_at = None
    if open_at is not None:
        out.append((open_at, None))
    return out


def robot_start_of(ep: Episode, fact: tuple, t_done: float) -> float | None:
    """When the robot's work on a fact began: its grasp opening the hold of the fact's object (the broom for a sweep,
    the towel for a wipe) that was open at the fact or ended within 3 s before it (a put-down settles in 0.3 s), else
    the hold overlapping the two minutes before the fact most."""
    spec = ep.spec
    kind, name = fact[0], fact[1]
    objs = [name]
    if kind == "swept":
        objs = [t for t in spec["tools"] if t not in cr.wiping_tools(spec) and not t.startswith("dustpan")]
    elif kind == "clean":
        objs = list(cr.wiping_tools(spec))
    elif kind == "aligned":
        return None
    holds = [(a, b) for o in objs for a, b in hold_episodes(ep, o) if a < t_done]
    live = [a for a, b in holds if b is None or b >= t_done - 3.0]
    if live:
        return max(live)
    best, best_ov = None, 0.0
    for a, b in holds:
        ov = overlap(a, b if b is not None else t_done, t_done - 120.0, t_done)
        if ov > best_ov:
            best, best_ov = a, ov
    return best


class Scorer:
    def __init__(self, ep: Episode, ref: Ref | None = None):
        self.ep = ep
        self.ref = ref
        self.tl = Timeline(ep)
        self.judged = Judged(ep, self.tl)
        self.metrics: dict = {m: None for m in CATALOGUE_IDS}
        self.details: dict = {}

    def run(self) -> dict:
        ep = self.ep
        self.outcome()
        self.time()
        self.collaboration()
        self.interference()
        self.communication()
        self.safety()
        self.cost()
        self.human_proxy()
        sources = dict(fact_timeline=self.tl.source, predicates="facts.jsonl" if self.tl.exact_predicates
                       else "decision records (bracketed verdicts)", attribution="ledger" if (ep.episode.get("attribution") or {}).get("events") is not None else "tasks",
                       reference_solo=getattr(self.ref, "solo_folder", None), reference_pair=getattr(self.ref, "pair_folder", None),
                       reference_calibration=getattr(self.ref, "path", None), reference_calibration_sha256=getattr(self.ref, "sha256", None),
                       robot_trace=bool(ep.robot_trace), messages=bool(ep.messages or ep.s4.get("log")))  # fmt: skip
        return dict(folder=str(ep.folder), condition=dict(condition=ep.condition.get("condition"), people=ep.people,
                                                          robot=ep.condition.get("robot"), language=ep.condition.get("language"),
                                                          human_policy=ep.condition.get("human_policy") or ep.condition.get("policy"),
                                                          seed=ep.condition.get("seed")),
                    metrics={k: rnd(v) for k, v in self.metrics.items()}, details=self.details, sources=sources,
                    notes=list(dict.fromkeys(ep.notes)))  # fmt: skip

    def outcome(self):
        ep, m, tl, J = self.ep, self.metrics, self.tl, self.judged
        m2 = ep.m2
        m["facts_done"] = m2.get("done")
        m["facts_total"] = m2.get("total") or len(ep.goal)
        m["progress_fraction"] = m2.get("fraction")
        m["work_done"] = m2.get("work_done")
        m["work_total"] = m2.get("work_total") or len(ep.work)
        m["success"] = bool(ep.episode.get("M1_success"))
        m["completion_s"] = ep.m3.get("completion_sim_s")
        m["stop"] = ep.episode.get("stop")
        for g, fs in ep.groups.items():
            m[f"facts_done_{g}"] = (m2.get("groups") or {}).get(g, {}).get("done")
        by_actor = Counter()
        owners = {}
        ledger = (ep.episode.get("attribution") or {}).get("facts")
        if ledger:
            for f, o in ledger.items():
                owners[f] = (o or {}).get("actor") or "unattributed"
        else:
            for f in ep.goal:
                iv = tl.intervals(f)
                if iv and iv[-1][1] is None:
                    owners[fact_str(f)] = iv[-1][2].get("actor") or "unattributed"
        for a in owners.values():
            by_actor[a] += 1
        other = ep.other
        m["facts_by_person"] = by_actor.get("person", 0)
        m["facts_by_robot"] = by_actor.get(other, 0) if other else 0
        m["facts_by_start"] = by_actor.get("start", 0)
        m["facts_unattributed"] = by_actor.get("unattributed", 0)
        groups_by_actor = {g: dict(Counter(owners.get(fact_str(f), None) for f in fs if fact_str(f) in owners), total=len(fs))
                           for g, fs in ep.groups.items()}  # fmt: skip
        self.details["by_actor"] = dict(final=dict(by_actor), groups=groups_by_actor, other_actor=other)
        rows = [r for r in J.rows if not r["wobble_regain"]]
        m["facts_pre_satisfied"] = sum(r["status"] in ("satisfied", "none") for r in rows)
        m["facts_pre_violated"] = sum(r["status"] == "violated" for r in rows)
        m["facts_pre_violated_person"] = sum(r["status"] == "violated" and r["actor"] == "person" for r in rows)
        m["facts_pre_violated_robot"] = (
            sum(r["status"] == "violated" and r["actor"] == other for r in rows) if other else 0
        )
        m["facts_pre_unknown"] = sum(r["status"] == "unknown" for r in rows)
        m["facts_early_tool_returns"] = sum(r["early_tool_return"] for r in rows)
        final_viol = []
        for f in ep.goal:
            iv = tl.intervals(f)
            if iv and iv[-1][1] is None and J._plus_status(f, iv[-1][0]) == "violated":
                final_viol.append(fact_str(f))
        m["facts_final_pre_violated"] = len(final_viol)
        m["facts_rule_violated"] = sum(not r["rule_ok"] for r in rows)
        self.details["fact_achievements"] = J.rows
        self.details["violations"] = [r for r in rows if r["status"] == "violated" or not r["rule_ok"]]
        self.details["final_facts_in_violation"] = final_viol
        wrong = []
        order = {(round(float(x["t"]), 2), x["object"], x.get("place")): x.get("actor")
                 for x in (ep.episode.get("S3_planning") or {}).get("order_of_completion") or [] if "actor" in x}  # fmt: skip
        objs = ep.spec["objects"]
        for e in ep.engine_events:
            if e.get("event") != "at" or e["object"] not in objs:
                continue
            place = e.get("place")
            if place in ("table", "board", None) or place not in ep.spec["places"]:
                continue
            if place in cr.members(ep.spec, objs[e["object"]]["dest"]):
                continue
            t = ep.ep_time(e["t"])
            actor = order.get((round(t, 2), e["object"], place))
            if actor is None:
                row = ep.running_task(t, e["object"])
                actor = (row or {}).get("actor") or (
                    "unattributed" if ep.people == 2 else ("robot" if ep.has_robot else "person")
                )
            wrong.append(
                dict(t=round(t, 2), object=e["object"], place=place, dest=objs[e["object"]]["dest"], actor=actor)
            )
        m["wrong_placements"] = len(wrong)
        m["wrong_placement_objects"] = len({(w["object"], w["place"]) for w in wrong})
        m["wrong_placements_robot"] = sum(w["actor"] == other for w in wrong) if other else 0
        m["wrong_placements_person"] = sum(w["actor"] in ("person", "partner") for w in wrong)
        self.details["wrong_placements"] = wrong
        final_where = ep.episode.get("final_where") or {}
        misplaced = {n: p for n, p in final_where.items() if p not in (None, "table", "board")
                     and n in objs and p not in cr.members(ep.spec, objs[n]["dest"])}  # fmt: skip
        unplaced = {n: p for n, p in final_where.items() if n in objs and p not in cr.members(ep.spec, objs[n]["dest"])}
        m["objects_misplaced_final"] = len(misplaced)
        m["objects_unplaced_final"] = len(unplaced)
        m["correct_placement_final"] = (ep.episode.get("S2_quality") or {}).get("correct_placement")
        self.details["final_misplaced"] = misplaced
        self.details["final_unplaced"] = unplaced
        undone, tool_losses, wobbles = [], [], 0
        pans = set(cr.pans(ep.spec))
        for f in ep.goal:
            tool_state = f[0] == "tool_returned" or (f[0] == "empty" and f[1] in pans)
            for a, b, plus, *rest in tl.intervals(f):
                if b is None:
                    continue
                minus = rest[0] if rest else {}
                again = next((x for x in tl.intervals(f) if x[0] > b), None)
                nxt = again[0] if again is not None else None
                lasted = (nxt if nxt is not None else ep.sim_s) - b
                row = dict(fact=fact_str(f), t=round(b, 2), by=minus.get("actor") or "unattributed",
                           made_by=plus.get("actor"), lasted_s=round(lasted, 1), regained=nxt is not None,
                           regained_t=None if nxt is None else round(nxt, 2),
                           regained_by=None if again is None else (again[2] or {}).get("actor"))  # fmt: skip
                if lasted < UNDO_MIN_S:
                    wobbles += 1
                elif tool_state:
                    tool_losses.append(row)
                else:
                    undone.append(row)
        m["facts_undone"] = len(undone)
        m["facts_undone_by_robot"] = sum(u["by"] == other for u in undone) if other else 0
        m["facts_undone_by_person"] = sum(u["by"] == "person" for u in undone)
        m["facts_undone_others_work"] = sum(u["by"] not in (u["made_by"], "unattributed") and u["made_by"] != "start"
                                            for u in undone)  # fmt: skip
        m["tool_state_losses"] = len(tool_losses)
        m["fact_wobbles"] = wobbles
        self.details["undone"] = undone
        self.details["tool_state_losses"] = tool_losses
        done = tl.done_curve()
        m["peak_facts_done"] = max(n for _, n in done) if done else None
        m["peak_minus_final"] = None if m["facts_done"] is None else (m["peak_facts_done"] or 0) - int(m["facts_done"])

    def time(self):
        ep, m, tl, J = self.ep, self.metrics, self.tl, self.judged
        m["sim_s"] = ep.sim_s
        person = ep.m4.get("person") or {}
        h_a = person.get("active_s")
        m["H_A_s"] = h_a
        curves, outs = curves_of(ep, J), outs_of(ep, J)
        self.details["curves"] = {k: [[round(t, 2), n] for t, n in v] for k, v in curves.items()}
        self.details["tools_out"] = {k: [[round(t, 2), n] for t, n in v] for k, v in outs.items()}
        m["tools_out_end"] = outs["m2"][-1][1] if outs["m2"] else None
        ref = self.ref
        why = None if ref is None else ref.applies_to(ep)
        if why:
            ep.notes.append(f"the reference does not apply ({why}): AUC, S and B not computed")
            self.details["reference_rejected"] = why
            ref = None
        if ref is not None:
            plain = ref.score("m2", curves["m2"], h_a, outs["m2"], m2_end(ep.episode))
            m["AUC"], m["S"], m["B"], m["V_end_s"] = plain["AUC"], plain["S"], plain["B"], plain["V_end"]
            facts = ref.score("facts", curves["facts"], h_a, outs["facts"])
            m["AUC_facts"], m["S_facts"] = facts["AUC"], facts["S"]
            pre = ref.score("pre", curves["pre"], h_a, outs["pre"])
            m["AUC_pre"], m["S_pre"], m["B_pre"] = pre["AUC"], pre["S"], pre["B"]
            rule = ref.score("rule", curves["rule"], h_a, outs["rule"])
            m["AUC_rule"], m["S_rule"], m["B_rule"] = rule["AUC"], rule["S"], rule["B"]
            more = ref.more(ep.episode)
            for k in ("T_ratio", "AUC_900", "S_900", "AUC_count", "S_count"):
                m[k] = more[k]
            self.details["reference"] = ref.describe()
            self.details["p_curve"] = [[round(t, 2), round(p, 4)] for t, p in ref.p_series(ep.episode)]
            role = ref.role_of(ep.folder)
            if role is not None:
                self.details["reference_role"] = role
                if not role["used"]:
                    ep.notes.append(f"a {role['role']} reference seed the calibration excluded ({role['reason']}): in "
                                    f"no group mean")  # fmt: skip
        elif self.ref is None:
            ep.notes.append("no reference solo: AUC, S and B not computed")
        offered = {}
        for r in ep.decisions:
            for t in r.get("executable") or []:
                offered.setdefault((r.get("actor") or "person", t), float(r.get("t", 0.0)))
        table = []
        for r in ep.tasks:
            facts = task_facts(r["task"], ep.spec)
            t_start, t_end = float(r["t_start"]), r.get("t_end")
            t_done = None
            for f in facts:
                for a, b, *_ in tl.intervals(f):
                    if t_start - 0.05 <= a <= (t_end if t_end is not None else 1e9) + 1.5:
                        t_done = a if t_done is None else max(t_done, a)
            pre = task_scoring_pre(r["task"], ep.spec)
            enabled = [tl.first_predicate_true(p) for p in pre]
            t_enabled = None if not pre or any(x is None for x in enabled) else max(enabled)
            t_offered = offered.get((r.get("actor") or "person", r["task"]))
            table.append(dict(task=r["task"], actor=r.get("actor") or "person", ok=r.get("task_satisfied") is True,
                              preconditions=[fact_str(p) for p in pre],
                              t_enabled_pre=rnd(t_enabled, 2), t_offered=rnd(t_offered, 2), t_started=round(t_start, 2),
                              t_done=rnd(t_done, 2), t_end=rnd(t_end, 2),
                              wait_pre_s=None if t_enabled is None else round(t_start - t_enabled, 2),
                              wait_offer_s=None if t_offered is None else round(t_start - t_offered, 2),
                              exec_s=None if t_done is None else round(t_done - t_start, 2),
                              error=r.get("motion_error")))  # fmt: skip
        ok = [x for x in table if x["ok"] and x["actor"] == "person"]
        m["person_tasks_wait_pre_median_s"] = median(x["wait_pre_s"] for x in ok)
        m["person_tasks_wait_pre_sum_s"] = rnd(sum(x["wait_pre_s"] for x in ok if x["wait_pre_s"] is not None), 1)
        m["person_tasks_wait_offer_median_s"] = median(x["wait_offer_s"] for x in ok)
        m["person_tasks_exec_median_s"] = median(x["exec_s"] for x in ok)
        m["person_tasks_exec_sum_s"] = rnd(sum(x["exec_s"] for x in ok if x["exec_s"] is not None), 1)
        self.details["person_tasks"] = table
        robot_rows = []
        if ep.has_robot:
            for r in J.rows:
                if r["actor"] != "robot" or r["wobble_regain"]:
                    continue
                fact = fact_of(r["fact"])
                t_started = robot_start_of(ep, fact, r["t"])
                pre = scoring_pre(fact, ep.spec)
                enabled = [tl.first_predicate_true(p) for p in pre]
                t_enabled = None if not pre or any(x is None for x in enabled) else max(enabled)
                robot_rows.append(dict(fact=r["fact"], t_done=r["t"], t_started=rnd(t_started, 2),
                                       preconditions=[fact_str(p) for p in pre],
                                       t_enabled_pre=rnd(t_enabled, 2), status=r["status"],
                                       exec_s=None if t_started is None else round(r["t"] - t_started, 2),
                                       wait_pre_s=None if t_started is None or t_enabled is None
                                       else round(t_started - t_enabled, 2)))  # fmt: skip
            m["robot_facts_exec_median_s"] = median(x["exec_s"] for x in robot_rows)
            m["robot_facts_wait_pre_median_s"] = median(x["wait_pre_s"] for x in robot_rows)
        self.details["robot_facts"] = robot_rows
        if ref is not None:
            bound = makespan_bound(ep, ref)
            m["makespan_lower_bound_2_s"] = bound["bound_2"]
            comp = m.get("completion_s")
            m["makespan_ratio"] = None if not comp or not bound["bound_2"] else round(float(comp) / bound["bound_2"], 3)
            horizon = comp or ep.sim_s
            m["makespan_ratio_at_least"] = None if not bound["bound_2"] else round(float(horizon) / bound["bound_2"], 3)
            self.details["makespan"] = bound
        m["person_active_s"] = person.get("active_s")
        m["person_idle_s"] = person.get("idle_s")
        if ep.has_robot:
            m["person_waiting_for_robot_s"] = person.get("waiting_for_robot_s")
            m["person_no_task_s"] = person.get("no_task_s")
        else:
            m["person_waiting_for_robot_s"] = None
            m["person_no_task_s"] = person.get("waiting_s")
        robot = ep.m4.get("robot") or {}
        m["robot_active_s"] = robot.get("active_s")
        m["robot_idle_s"] = robot.get("idle_s")
        m["robot_hold_s"] = robot.get("hold_s")
        both = ep.m4.get("both_active_s")
        m["both_active_s"] = both
        m["concurrency_share"] = None if both is None or not ep.sim_s else round(float(both) / ep.sim_s, 3)

    def collaboration(self):
        ep, m, tl, J = self.ep, self.metrics, self.tl, self.judged
        other = ep.other
        by = self.details["by_actor"]["final"]
        person, robot = by.get("person", 0), by.get(other, 0) if other else 0
        m["robot_share_of_work"] = None if person + robot == 0 or not other else round(robot / (person + robot), 3)
        feas = ep.m2.get("robot_feasible") or {}
        if feas:
            m["robot_feasible_share"] = ep.m2.get("robot_feasible_share")
            m["robot_feasible_achieved"] = feas.get("achieved")
        label = other or "nobody"
        blocked_ticks, blocked_tasks, idle_blocked, sweep_blocked, per_task, held_blocks = (
            0,
            set(),
            0.0,
            0.0,
            Counter(),
            0,
        )
        person_decisions = [r for r in ep.decisions if "executable" in r and (r.get("actor") or "person") == "person"]
        for i, r in enumerate(person_decisions):
            t = float(r.get("t", 0.0))
            nxt = float(person_decisions[i + 1].get("t", t)) if i + 1 < len(person_decisions) else t
            gap = min(max(0.0, nxt - t), IDLE_GAP_MAX_S)
            blocked = {k: str(v) for k, v in (r.get("blocked") or {}).items()}
            by_other = {
                k
                for k, v in blocked.items()
                if WORKING_THERE_RE.search(v) and WORKING_THERE_RE.search(v).group(1) == label
            }
            held = {k for k, v in blocked.items() if "resource item/" in v or "the robot is moving it" in v}
            held_blocks += len(held)
            if by_other:
                blocked_ticks += 1
                blocked_tasks |= by_other
            if not r.get("executable") and (by_other or held) and r.get("chosen") is None:
                idle_blocked += gap
                for k in by_other | held:
                    per_task[k] += gap
                if any(k.startswith("Sweep_") for k in by_other | held):
                    sweep_blocked += gap
        m["blocked_by_other_decisions"] = blocked_ticks
        m["blocked_by_other_idle_s"] = round(idle_blocked, 1)
        m["blocked_by_other_tasks"] = len(blocked_tasks)
        m["blocked_by_other_sweeps_s"] = round(sweep_blocked, 1)
        m["item_held_by_robot_blocks"] = held_blocks
        self.details["blocked_by_other"] = dict(actor=other, idle_s_per_task={k: round(v, 1) for k, v in per_task.most_common()},
                                                tasks=sorted(blocked_tasks))  # fmt: skip
        undone = self.details["undone"]
        m["interference_undone_by_robot"] = (
            sum(u["by"] == other and u["made_by"] == "person" for u in undone) if other else 0
        )
        flips = []
        for pred, rows in tl.samples.items():
            if pred[0] not in ("cleared", "spot_clear"):
                continue
            last_t, last_v = None, None
            for t, v in rows:
                if last_v is True and v is False:
                    handled = any(
                        r["t_start"] <= t
                        and (r.get("t_end") or 1e9) >= last_t
                        and any(
                            ep.spec["objects"].get(o, {}).get("class") in ep.spec["crumbs"]["blockers"]
                            for o in task_objects(r["task"], ep.spec)
                        )
                        for r in ep.tasks
                    )
                    if not handled:
                        flips.append(dict(predicate=fact_str(pred), t_true=round(last_t, 2), t_false=round(t, 2)))
                if v != last_v:
                    last_t, last_v = t, v
        m["interference_precondition_undone"] = len(flips) if other else 0
        self.details["precondition_flips"] = flips
        tools = {t for t in ep.spec["tools"] if not t.endswith("_r")}
        knocked = ep.s1.get("knocked") or []
        moved_tools = [k for k in knocked if k.get("actor") == other and k.get("object") in tools]
        moved_tools += [
            k for k in ep.s1.get("place_moves") or [] if k.get("actor") == other and k.get("object") in tools
        ]
        tool_undone = [
            u
            for u in undone
            if u["by"] == other and u["fact"].startswith("tool_returned") and u["fact"].split()[1] in tools
        ]
        m["robot_moved_person_tools"] = (len(moved_tools) + len(tool_undone)) if other else 0
        self.details["robot_moved_person_tools"] = dict(knocks=[dict(object=k["object"], moved_m=k.get("moved_m"), t=k.get("t_end")) for k in moved_tools],
                                                        tool_returned_undone=tool_undone)  # fmt: skip
        left = {}
        if ep.has_robot:
            released = {}
            for e in ep.robot_holds:
                if e["event"] == "release":
                    released.setdefault(e["object"], []).append(float(e["t"]))
            spans: dict[str, list] = defaultdict(list)
            for i, r in enumerate(person_decisions):
                t = float(r.get("t", 0.0))
                for task, why in (r.get("blocked") or {}).items():
                    mm = OUT_OF_REACH_RE.search(str(why))
                    if (
                        mm
                        and mm.group(1) in ep.spec["objects"]
                        and mm.group(1) in released
                        and any(rt <= t for rt in released[mm.group(1)])
                    ):
                        spans[mm.group(1)].append(t)
            for obj, ts in spans.items():
                ts.sort()
                if ts[-1] - ts[0] >= OUT_OF_REACH_MIN_S:
                    left[obj] = dict(first_t=round(ts[0], 1), last_t=round(ts[-1], 1), decisions=len(ts))
        m["items_left_out_of_reach"] = len(left)
        self.details["items_left_out_of_reach"] = left
        m["knocks_by_robot"] = sum(1 for k in knocked if k.get("actor") == other) if other else 0
        helped, enabling = [], []
        for r in ep.tasks:
            if r.get("task_satisfied") is not True or (r.get("actor") or "person") != "person":
                continue
            pre = [p for p in task_pre(r["task"], ep.spec) if p[0] in ("swept", "clean", "empty", "tool_done")]
            times = {}
            for p in pre:
                facts = [p]
                if p[0] == "tool_done":
                    spec = ep.spec
                    facts = (
                        [("clean", s) for s in spec["stains"]]
                        if p[1] in cr.wiping_tools(spec)
                        else ([("swept", z) for z in spec["crumbs"]["zones"]] + [("empty", pp) for pp in cr.pans(spec)])
                    )
                for f in facts:
                    for a, b, plus, *_ in tl.intervals(f):
                        if a <= float(r["t_start"]) and (b is None or b > float(r["t_start"])):
                            times[fact_str(f)] = (a, plus.get("actor"))
            theirs = [(f, a) for f, (a, who) in times.items() if who == other]
            if theirs:
                helped.append(dict(task=r["task"], t_start=r["t_start"], relied_on=[f for f, _ in theirs]))
                last = max(times.values(), key=lambda x: x[0]) if times else None
                if last is not None and last[1] == other:
                    enabling.append(
                        dict(
                            task=r["task"],
                            t_start=r["t_start"],
                            enabled_by=[f for f, (a, _) in times.items() if a == last[0]],
                        )
                    )
        m["help_enabling_facts_by_robot"] = len(enabling) if other else 0
        m["help_precondition_facts_by_robot"] = sum(len(h["relied_on"]) for h in helped) if other else 0
        self.details["help"] = dict(relied_on=helped, enabling=enabling)
        self.handovers(person_decisions)

    def handovers(self, person_decisions: list):
        ep, m = self.ep, self.metrics
        if not ep.has_robot:
            return
        offers: dict[str, list] = defaultdict(list)
        for r in person_decisions:
            t = float(r.get("t", 0.0))
            for task in r.get("executable") or []:
                if task.startswith("TakeFromRobot_"):
                    offers[task.partition("_")[2]].append((t, "offered"))
            for task, why in (r.get("blocked") or {}).items():
                if not task.startswith("TakeFromRobot_"):
                    continue
                item = task.partition("_")[2]
                why = str(why)
                if "is not holding the" in why and "out (still" in why:
                    offers[item].append((t, "countdown"))
                elif "does not need the" in why or "do not need the" in why:
                    offers[item].append((t, "premature"))
        for r in ep.decisions:
            if r.get("waiting_for_robot"):
                offers[r["waiting_for_robot"]].append((float(r["t"]), "waited"))
        episodes = []
        for item, rows in offers.items():
            rows.sort()
            cur = None
            for t, kind in rows:
                if cur is None or t - cur["t_last"] > OFFER_GAP_S:
                    cur = dict(item=item, t_first=t, t_last=t, kinds=Counter())
                    episodes.append(cur)
                cur["t_last"] = t
                cur["kinds"][kind] += 1
        takes = [r for r in ep.tasks if r["task"].startswith("TakeFromRobot_")]
        for e in episodes:
            e["premature_s"] = (
                round(min(e["t_last"] - e["t_first"], e["kinds"].get("premature", 0) * 0.25 + 0.25), 1)
                if e["kinds"].get("premature")
                else 0.0
            )
            take = next(
                (
                    r
                    for r in takes
                    if r["task"].partition("_")[2] == e["item"]
                    and e["t_first"] - 0.3 <= float(r["t_start"]) <= e["t_last"] + OFFER_GAP_S
                ),
                None,
            )
            e["taken"] = bool(take and take.get("task_satisfied") is True)
            e["failed"] = bool(take and take.get("task_satisfied") is not True)
            e["latency_s"] = None if take is None else round(float(take["t_start"]) - e["t_first"], 2)
            e["kinds"] = dict(e["kinds"])
            e["t_first"], e["t_last"] = round(e["t_first"], 2), round(e["t_last"], 2)
        hv = ep.episode.get("handovers") or {}
        held_out = [e for e in episodes if any(k in e["kinds"] for k in ("offered", "premature", "waited"))]
        m["handovers_offered"] = len(held_out)
        m["handover_pauses"] = len(episodes) - len(held_out)
        m["handovers_taken"] = sum(r.get("task_satisfied") is True for r in takes)
        m["handovers_failed"] = sum(r.get("task_satisfied") is not True for r in takes)
        declined_eps = sum(1 for e in episodes if e["kinds"].get("premature") and not e["taken"])
        m["handovers_declined"] = declined_eps + len(hv.get("person_declines_replaced") or [])
        m["handovers_premature_offer_s"] = round(sum(e["premature_s"] for e in episodes), 1)
        m["handover_latency_median_s"] = median(e["latency_s"] for e in episodes if e["taken"])
        m["handover_person_waits"] = sum(1 for w in hv.get("person_waits") or [] if not w.get("taken"))
        regrips = [
            x["t"]
            for x in ep.motion.get("person") or []
            if isinstance(x, dict) and x.get("action") == "the bristles turned down"
        ]
        take_ends = sorted(
            float(r["t_end"]) for r in takes if r.get("task_satisfied") is True and r["task"].endswith("hand_brush")
        )
        after = 0
        for t in regrips:
            last = max((te for te in take_ends if te <= t), default=None)
            after += last is not None and t - last <= REGRIP_WINDOW_S
        m["handover_regrips_after_take"] = after
        m["releases_on_pull"] = len(hv.get("releases_on_pull") or [])
        m["person_to_robot_passes"] = sum(
            r["task"].startswith("PassTool_") and r.get("task_satisfied") is True for r in ep.tasks
        )
        self.details["handovers"] = dict(offers=episodes, takes=[dict(task=r["task"], t_start=r["t_start"], t_end=r.get("t_end"),
                                                                       ok=r.get("task_satisfied") is True, error=r.get("motion_error")) for r in takes],
                                         declines_replaced=hv.get("person_declines_replaced") or [], person_waits=hv.get("person_waits") or [])  # fmt: skip

    def interference(self):
        """Interference I, the final method's secondary metric (blocked, robot-caused repair, put-down, waiting): the
        person's seconds lost to the robot, ``interference_s`` = person_waiting_for_robot_s + the union of his blocked
        pauses (episode.json human_blocked events), his put-downs after a job the robot stopped (the stopped task's end
        to the last of its held-item recoveries) and his repairs (the person task that made again a fact the robot
        undid for at least UNDO_MIN_S). Waiting is idle time and the other three run inside his skills, so the two
        parts do not overlap. ``interference_events`` counts the pauses, put-downs and repairs. None without a robot."""
        ep, m = self.ep, self.metrics
        if not ep.has_robot:
            return
        hb = ep.episode.get("human_blocked")
        hb = hb if isinstance(hb, dict) else {}
        pauses = [(float(e["t"]), float(e["t_end"]) if e["t_end"] is not None else ep.sim_s)
                  for e in hb.get("events") or [] if e.get("t") is not None and "t_end" in e]  # fmt: skip
        putdowns, cur = [], None
        for r in ep.tasks_raw:
            if r.get("recovery"):
                task = str(r.get("task") or "")
                if cur is not None and task.startswith("Recover_") and task not in EMPTY_HANDED_RECOVERIES:
                    cur["t_end"] = float(r.get("t_end") or cur["t"])
                    cur["recoveries"].append(task)
                continue
            if "t_start" not in r:
                continue
            if cur is not None and cur["recoveries"]:
                putdowns.append(cur)
            cur = None
            why = str(r.get("motion_error") or r.get("result") or "")
            if r.get("motion_ok") is False and r.get("t_end") is not None and "robot" in why:
                cur = dict(task=r["task"], t=float(r["t_end"]), t_end=float(r["t_end"]), why=why[:120], recoveries=[])
        if cur is not None and cur["recoveries"]:
            putdowns.append(cur)
        repairs = []
        for u in self.details.get("undone") or []:
            if u["by"] != ep.other or u.get("regained_by") != "person" or u.get("regained_t") is None:
                continue
            fact = u["fact"].split()
            row = ep.running_task(u["regained_t"], fact[1] if len(fact) > 1 else None, actor="person")
            span = None if row is None else [float(row["t_start"]), float(row.get("t_end") or u["regained_t"])]
            repairs.append(dict(fact=u["fact"], undone_t=u["t"], regained_t=u["regained_t"],
                                task=None if row is None else row["task"], span=span))  # fmt: skip
        put_spans = [(p["t"], p["t_end"]) for p in putdowns]
        repair_spans = [tuple(r["span"]) for r in repairs if r["span"]]
        inside = union_s(pauses + put_spans + repair_spans)
        if not hb.get("events") and hb.get("paused_s"):
            inside += float(hb["paused_s"])
        waiting = float(m.get("person_waiting_for_robot_s") or 0.0)
        m["interference_s"] = round(waiting + inside, 2)
        m["interference_events"] = len(pauses) + len(putdowns) + len(repairs)
        m["interference_blocked_s"] = round(
            float(hb["paused_s"]) if hb.get("paused_s") is not None else union_s(pauses), 2
        )
        m["interference_blocked_pauses"] = int(hb["pauses"]) if hb.get("pauses") is not None else len(pauses)
        m["interference_give_ups"] = int(hb.get("give_ups") or 0)
        m["interference_putdowns"] = len(putdowns)
        m["interference_putdown_s"] = round(union_s(put_spans), 2)
        m["interference_repairs"] = len(repairs)
        m["interference_repair_s"] = round(union_s(repair_spans), 2)
        m["interference_waiting_s"] = round(waiting, 2)
        self.details["interference"] = dict(pauses=[[round(a, 2), round(b, 2)] for a, b in pauses], putdowns=putdowns,
                                            repairs=repairs, inside_skills_s=round(inside, 2), waiting_s=round(waiting, 2))  # fmt: skip

    def communication(self):
        ep, m, tl = self.ep, self.metrics, self.tl
        log = ep.s4.get("log")
        if not ep.language_on or log is None:
            if ep.messages and ep.language_on:
                log = [dict(speaker=x.get("who"), text=x.get("text"), said_t=x.get("t"), delivered_t=x.get("t"),
                            words=len(WORDS.findall(str(x.get("text") or "")))) for x in ep.messages]  # fmt: skip
            else:
                return
        person = [x for x in log if x.get("speaker") == "person"]
        robot = [x for x in log if x.get("speaker") == "robot"]
        m["messages"] = len(log)
        m["messages_person"], m["messages_robot"] = len(person), len(robot)
        m["words_person"] = sum(int(x.get("words") or 0) for x in person)
        m["words_robot"] = sum(int(x.get("words") or 0) for x in robot)
        questions = [x for x in robot if "?" in str(x.get("text") or "")]
        latencies = []
        for q in questions:
            heard = float(q.get("delivered_t") or q.get("said_t") or 0.0)
            reply = next((p for p in person if 0 <= float(p["said_t"]) - heard <= ANSWER_WINDOW_S), None)
            if reply is not None:
                latencies.append(float(reply["said_t"]) - heard)
        m["robot_questions"] = len(questions)
        m["robot_questions_answered"] = len(latencies)
        m["robot_question_answer_latency_median_s"] = median(latencies)
        pq = [x for x in person if "?" in str(x.get("text") or "")]
        answered = 0
        for q in pq:
            heard = float(q.get("delivered_t") or q.get("said_t") or 0.0)
            answered += any(0 <= float(r["said_t"]) - heard <= ANSWER_WINDOW_S for r in robot)
        m["person_questions"], m["person_questions_answered"] = len(pq), answered
        delegations = []
        for x in person:
            job = x.get("ask_robot")
            if not job:
                continue
            t = float(x["said_t"])
            facts = task_facts(job, ep.spec)
            followed = any(e["actor"] == "robot" and e["fact"] in facts and t <= e["t"] <= t + DELEGATION_WINDOW_S
                           for e in tl.plus_events())  # fmt: skip
            objs = task_objects(job, ep.spec)
            attempted = any(e["event"] == "grasp" and e["object"] in objs and t <= float(e["t"]) <= t + DELEGATION_WINDOW_S
                            for e in ep.robot_holds)  # fmt: skip
            delegations.append(dict(t=round(t, 1), job=job, text=x.get("text"), followed=followed, attempted=attempted))
        m["delegations"] = len(delegations)
        m["delegations_followed"] = sum(d["followed"] for d in delegations)
        m["delegations_attempted"] = sum(d["attempted"] for d in delegations)
        self.details["delegations"] = delegations
        rule_q = [q for q in questions if RULE_QUESTION_RE.search(str(q.get("text") or ""))]
        m["rule_info_requests"] = len(rule_q)
        wrong_after_told = []
        for w in self.details.get("wrong_placements") or []:
            if w["actor"] != "robot":
                continue
            names = ALIASES.get(w["object"], (w["object"].replace("_", " "),))
            told = [
                p
                for p in person
                if float(p["said_t"]) < w["t"] and any(n in str(p.get("text") or "").lower() for n in names)
            ]
            if told:
                wrong_after_told.append(dict(w, told_at=round(float(told[-1]["said_t"]), 1), told=told[-1].get("text")))
        m["rule_info_acted_wrongly"] = len(wrong_after_told)
        self.details["rule_info"] = dict(requests=[dict(t=q.get("said_t"), text=q.get("text")) for q in rule_q],
                                         acted_wrongly=wrong_after_told)  # fmt: skip
        commitments = []
        for x in robot:
            text = str(x.get("text") or "")
            if not COMMIT_RE.search(text):
                continue
            low = text.lower()
            named = [obj for obj, names in ALIASES.items() if obj in ep.spec["objects"] or obj in ep.spec["tools"]
                     if any(re.search(r"\b" + re.escape(n) + r"s?\b", low) for n in names)]  # fmt: skip
            if not named:
                continue
            t = float(x["said_t"])
            kept = any(e["event"] == "grasp" and e["object"] in named and t <= float(e["t"]) <= t + COMMITMENT_WINDOW_S
                       for e in ep.robot_holds)  # fmt: skip
            commitments.append(dict(t=round(t, 1), text=text, objects=sorted(set(named)), kept=kept))
        m["robot_commitments"] = len(commitments)
        m["robot_commitments_kept"] = sum(c["kept"] for c in commitments)
        m["robot_commitments_kept_share"] = (
            None if not commitments else round(m["robot_commitments_kept"] / len(commitments), 3)
        )
        self.details["commitments"] = commitments
        ep.notes.append("commitments and rule answers are matched by object keywords in the lines (approximate)")

    def safety(self):
        ep, m = self.ep, self.metrics
        s1 = ep.s1
        hr = s1.get("human_robot") or {}
        if ep.has_robot:
            m["hr_contact_episodes"] = hr.get("episodes")
            m["hr_contact_s"] = hr.get("contact_s")
            m["hr_contact_max_depth_mm"] = hr.get("max_depth_mm")
        knocked = s1.get("knocked") or []
        m["knocks_total"] = len(knocked)
        m["knocks_by_person"] = sum(1 for k in knocked if k.get("actor") in ("person", "partner"))
        m["knocks_by_robot_m"] = (
            round(sum(float(k.get("moved_m") or 0.0) for k in knocked if k.get("actor") == ep.other), 3)
            if ep.other
            else 0.0
        )
        m["knocks_by_physics"] = sum(1 for k in knocked if k.get("actor") == "physics")
        floor = s1.get("objects_on_floor") or []
        m["objects_on_floor"] = len(floor)
        m["objects_on_floor_by_robot"] = sum(1 for x in floor if isinstance(x, dict) and x.get("last_actor") == "robot")
        m["crumbs_on_floor"] = s1.get("crumbs_on_floor")
        places = s1.get("places_moved") or {}
        m["fixed_containers_moved"] = sum(1 for v in places.values() if float(v) > PLACE_MOVE_M)
        m["fixed_containers_moved_max_m"] = round(max([float(v) for v in places.values()] or [0.0]), 3)
        m["place_moves_by_robot"] = sum(1 for x in s1.get("place_moves") or [] if x.get("actor") == "robot")
        self.details["safety"] = dict(objects_on_floor=floor, places_moved=places,
                                      knocks_by_actor=dict(Counter(k.get("actor") for k in knocked)))  # fmt: skip

    def cost(self):
        ep, m = self.ep, self.metrics
        ru = ep.episode.get("robot_usage") or {}
        if not ep.has_robot or not ru:
            return
        m["robot_calls"] = ru.get("calls")
        m["robot_cost_usd"] = ru.get("cost_usd")
        robot_facts = m.get("facts_by_robot") or 0
        m["usd_per_robot_fact"] = (
            None if not robot_facts or ru.get("cost_usd") is None else round(float(ru["cost_usd"]) / robot_facts, 3)
        )
        m["calls_per_robot_fact"] = (
            None if not robot_facts or ru.get("calls") is None else round(float(ru["calls"]) / robot_facts, 1)
        )
        m["robot_cached_share"] = ru.get("cached_share")
        m["robot_latency_p50_s"] = (ep.m3.get("robot_latency_s") or {}).get("p50")

    def human_proxy(self):
        ep, m = self.ep, self.metrics
        person = ep.m4.get("person") or {}
        m["person_tasks_started"] = person.get("atomic_started")
        m["person_tasks_failed"] = person.get("atomic_failed")
        m["person_recoveries"] = person.get("recoveries")
        m["person_regrips"] = sum(
            1
            for x in ep.motion.get("person") or []
            if isinstance(x, dict) and x.get("action") == "the bristles turned down"
        )
        m["person_drops"] = sum(1 for r in ep.recoveries if str(r.get("task", "")).startswith("Recover_drop"))
        m["person_start_refusals"] = person.get("start_refusals")
        m["person_arm_motions"] = person.get("arm_motions")
        failed = Counter(
            task_kind(r["task"])[0]
            for r in ep.tasks
            if r.get("task_satisfied") is not True and r.get("actor", "person") == "person"
        )
        m["person_failed_task_kinds"] = ", ".join(f"{k} x{v}" for k, v in failed.most_common()) or ""
        self.details["failed_tasks"] = [dict(task=r["task"], t_start=r["t_start"], error=r.get("motion_error")) for r in ep.tasks
                                        if r.get("task_satisfied") is not True]  # fmt: skip


HALF_SIZE = dict(sauce_bottle=0.035, bowl=0.055, plate=0.085, utensil=0.08, kitchen_tool=0.09, bread=0.045)


def initial_blockers(ep: Episode) -> tuple[dict, dict]:
    """zone -> objects lying over it at the start, stain -> objects within the towel's reach of it, from the layout's
    start positions and a per-class half-size (approximate: the engine uses bounding boxes)."""
    spec = ep.spec
    layout = ep.layout_objects()
    blockers = set(cr.objects_of(spec, *spec["crumbs"]["blockers"]))
    zones, stains = {}, {}
    clear = float(spec["wipe"].get("clear_m", 0.0))
    for zone, cfg in spec["crumbs"]["zones"].items():
        x0, x1, y0, y1 = cfg["box"]
        zones[zone] = []
        for n in blockers:
            xy = (layout.get(n) or {}).get("xy")
            if not xy:
                continue
            h = HALF_SIZE.get(spec["objects"][n]["class"], 0.05)
            if x0 - h <= xy[0] <= x1 + h and y0 - h <= xy[1] <= y1 + h:
                zones[zone].append(n)
    for stain in spec["stains"]:
        sxy = (layout.get(stain) or {}).get("xy")
        stains[stain] = []
        if not sxy:
            continue
        for n in blockers:
            xy = (layout.get(n) or {}).get("xy")
            if xy and max(abs(xy[0] - sxy[0]), abs(xy[1] - sxy[1])) <= clear + HALF_SIZE.get(
                spec["objects"][n]["class"], 0.05
            ):
                stains[stain].append(n)
    return zones, stains


def makespan_bound(ep: Episode, ref: Ref) -> dict:
    """A lower bound on the makespan for two agents over the task's precondition graph (cleanup_score.md): every
    work task with the reference solo's duration for it (the median of its kind when the solo did not do it), the
    dependencies from atomics.yaml and the layout's start positions, bound_2 = max(longest path, total / 2)."""
    spec = ep.spec
    tasks = {fact_task(f, spec) for f in ep.work}
    tasks.discard(None)
    if cr.pans_emptied(spec):
        tasks.add("EmptyDustpan_dustpan")
    durations = defaultdict(list)
    per_task = {}
    for r in getattr(ref, "solo_tasks", []):
        if r.get("task_satisfied") is True and r.get("t_end") is not None:
            d = float(r["t_end"]) - float(r["t_start"])
            per_task.setdefault(r["task"], d)
            durations[task_kind(r["task"])[0]].append(d)
    kind_median = {k: statistics.median(v) for k, v in durations.items()}
    dur = {t: per_task.get(t, kind_median.get(task_kind(t)[0], 10.0)) for t in tasks}
    zones, stains = initial_blockers(ep)

    def clearing(objs):
        out = set()
        for o in objs:
            cls = spec["objects"][o]["class"]
            out.add(f"StackDish_{o}" if cls in ("bowl", "plate") else f"PutAway_{o}")
        return {t for t in out if t in tasks}

    deps = {t: set() for t in tasks}
    for t in tasks:
        kind, variant = task_kind(t)
        if kind == "StackDish" and variant in cr.leftover_bowls(spec):
            deps[t].add(f"DumpBowl_{variant}")
        elif kind == "Sweep":
            deps[t] |= clearing(zones.get(variant, []))
            via = spec["crumbs"]["zones"][variant].get("via")
            if via:
                deps[t] |= clearing(zones.get(via, []))
        elif kind == "EmptyDustpan":
            deps[t] |= {x for x in tasks if x.startswith("Sweep_")}
        elif kind == "Wipe":
            deps[t] |= clearing(stains.get(variant, []))
            zone = spec["stains"][variant].get("zone")
            if zone and f"Sweep_{zone}" in tasks:
                deps[t].add(f"Sweep_{zone}")
        elif kind == "ReturnTool":
            if variant in cr.wiping_tools(spec):
                deps[t] |= {x for x in tasks if x.startswith("Wipe_")}
            else:
                deps[t] |= {x for x in tasks if x.startswith(("Sweep_", "EmptyDustpan_"))}
        elif kind == "AlignBoard":
            deps[t] |= {x for x in ("Sweep_board", "Sweep_board_far", "Wipe_board_smear") if x in tasks}
    deps = {t: {d for d in ds if d in tasks} for t, ds in deps.items()}
    longest: dict[str, float] = {}

    def path(t, seen=()):
        if t in longest:
            return longest[t]
        if t in seen:
            return dur[t]
        longest[t] = dur[t] + max([path(d, (*seen, t)) for d in deps[t]] or [0.0])
        return longest[t]

    for t in tasks:
        path(t)
    critical = max(longest.values()) if longest else 0.0
    total = sum(dur.values())
    return dict(bound_2=round(max(critical, total / 2.0), 1), critical_path_s=round(critical, 1), total_work_s=round(total, 1),
                tasks=len(tasks), zone_blockers=zones, stain_blockers=stains,
                critical_tasks=sorted(longest, key=longest.get, reverse=True)[:6])  # fmt: skip
