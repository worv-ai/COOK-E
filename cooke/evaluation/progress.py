"""The shared progress math of every task's score (stdlib only): p(t), its step curve, AUC, S and B.

One module for all five tasks (Sandwich, Canape, Fruit Skewer, S'mores, Cleanup), so they cannot drift apart. Each
task's scorer computes only what is task-specific: V(s), the work a state still needs (its recipe, its state record,
its cost model), and the samples of its trace. Everything below is the same for every task
(see cooke.evaluation.hrc_metrics):

- ``progress(V, V0)``: p = 1 - V(s) / V(s_0), not clipped (a state worse than the start is negative); an impossible
  state (V infinite) or an empty start (V0 = 0) gets p = 0.
- The progress step curve: samples ``(t, p)`` in time order, each value held until the next sample, the last one held
  to the horizon T, samples after T cut. **Before the first sample p = 0** (a trace whose first sample is after t = 0
  earns nothing before it; a trace with no sample earns nothing at all).
- ``auc(samples, T)`` = (1/T) * integral over [0, T] of that step curve (``progress_area`` is the integral itself).
  ``progress_auc`` adds the coverage and terminal-tail rules of the recorded traces (``hold_last`` is what every
  task's score uses).
- ``efficiency_score(AUC, AUC_H, AUC_HH)``: S = (AUC - AUC_H) / (AUC_HH - AUC_H), not clipped. **S is undefined
  (None) unless AUC_HH > AUC_H**: when the two-human reference made no more progress over time than the one-human
  reference, the scale has no direction.
- ``human_burden(A, V_end, A_H)``: B = (A + V(s_end)) / A_H, the person's active time plus the work left at the end,
  over the one-human reference's active time.

The arithmetic is written in the order the task scorers used before they shared it (the same additions in the same
order), so every stored AUC, S and B is reproduced bit for bit (tests/test_auc_differential.py checks the integral
against exact rational arithmetic).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

TERMINAL_POLICIES = ("observed", "hold_last", "absorbing_success")


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _known(p: Any) -> bool:
    return _number(p) and math.isfinite(p)


def progress(remaining: float | None, initial: float | None) -> float | None:
    """p = 1 - V / V0 of a state with ``remaining`` work V; ``initial`` = V0, the work of the start state.

    None when V is unknown; 0 when the state cannot be finished (V infinite) or the start needs no work (V0 = 0 or
    missing). Not clipped: undoing work gives p < 0."""
    if remaining is None:
        return None
    if not math.isfinite(remaining) or not initial:
        return 0.0
    return 1.0 - remaining / initial


def step_points(samples: Iterable[Mapping[str, Any] | Sequence[Any]]) -> list[tuple[Any, Any]]:
    """The ``(t, p)`` points of a progress trace: rows ``{t, progress}`` or ``(t, p, ...)`` pairs.

    Raises ValueError unless every time is finite, not negative and in order (equal times are allowed: the later
    sample wins, the earlier one holds for no time). ``p`` may be None (unknown)."""
    pts = []
    for s in samples:
        t, p = (s["t"], s.get("progress")) if isinstance(s, Mapping) else (s[0], s[1])
        if not _number(t) or not math.isfinite(t) or t < 0:
            raise ValueError(f"sample time must be finite and not negative, got {t!r}")
        if pts and t < pts[-1][0]:
            raise ValueError(f"sample times must be in order ({t!r} after {pts[-1][0]!r})")
        pts.append((t, p))
    return pts


def progress_area(samples, until: float) -> float | None:
    """The integral over [0, ``until``] of the step curve through ``samples`` (module docstring): p = 0 before the
    first sample, each value held to the next sample, the last one to ``until``, samples after ``until`` cut.

    None when a sample at or before ``until`` has unknown progress (None, NaN or infinite)."""
    pts = step_points(samples)
    inside = [(t, p) for t, p in pts if t <= until]
    if any(not _known(p) for _, p in inside):
        return None
    area = 0.0
    for (t, p), (following, _) in zip(inside, inside[1:] + [(until, 0.0)]):
        area += (min(following, until) - t) * p
    return area


def auc(samples, horizon: float) -> float | None:
    """AUC = (1/T) * integral over [0, T] of the progress step curve (``progress_area``), T = ``horizon``.

    Raises ValueError unless T is finite and positive; None when progress at or before T is unknown. A trace with no
    sample, or none before T, has AUC 0."""
    if not _number(horizon) or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError(f"horizon must be finite and positive, got {horizon!r}")
    area = progress_area(samples, horizon)
    return None if area is None else area / horizon


def progress_auc(samples, horizon_s, *, coverage_end_s, terminal_policy="observed", metric=None):
    """AUC of a recorded trace with its coverage rules: ``{metric, horizon_s, terminal_policy, AUC, extension_s,
    reason}``.

    Samples are ``{t, progress, status}`` rows (``progress=None``: unknown) recorded up to ``coverage_end_s``. When
    the record ends before the horizon, ``observed`` (the default) gives no AUC (an unobserved tail is never filled
    silently); ``hold_last`` holds the last value to the horizon (what every task's score uses); ``absorbing_success``
    holds it only when the last sample is a verified served state. ``metric`` labels the work model (matching
    references are compared by it)."""
    if not _number(horizon_s) or not math.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon must be positive and coverage end nonnegative")
    if not _number(coverage_end_s) or not math.isfinite(coverage_end_s) or coverage_end_s < 0:
        raise ValueError("horizon must be positive and coverage end nonnegative")
    if terminal_policy not in TERMINAL_POLICIES:
        raise ValueError("unknown terminal policy")
    base = dict(metric=metric, horizon_s=horizon_s, terminal_policy=terminal_policy, AUC=None, extension_s=0.0)
    step_points(samples)
    if samples and samples[-1]["t"] > coverage_end_s + 1e-8:
        raise ValueError("sample exceeds declared observation coverage")
    before = [row for row in samples if row["t"] <= horizon_s]
    if any(not _known(row.get("progress")) for row in before):
        return dict(base, reason="progress is unknown within the requested horizon")
    if coverage_end_s < horizon_s:
        allowed = terminal_policy == "hold_last" or (
            terminal_policy == "absorbing_success" and bool(before) and before[-1].get("status") == "served"
        )
        if not allowed:
            return dict(base, reason="requested horizon extends beyond observed coverage")
        base["extension_s"] = horizon_s - coverage_end_s
    return dict(base, AUC=auc(before, horizon_s), reason="sample-and-hold integration")


def efficiency_score(value: float | None, solo: float | None, pair: float | None) -> float | None:
    """S = (AUC - AUC_H) / (AUC_HH - AUC_H): 0 matches the one-human reference H, 1 the two-human reference H-H.

    ``value``, ``solo``, ``pair``: the AUC of the run, of H and of H-H (any other value on the same scale works the
    same way, e.g. Cleanup's AUC variants). None when one is missing, and undefined (None) unless AUC_HH > AUC_H.
    Not clipped."""
    if value is None or solo is None or pair is None:
        return None
    if not pair > solo:
        return None
    return (value - solo) / (pair - solo)


def human_burden(active_s: float | None, remaining_s: float | None, reference_active_s: float | None) -> float | None:
    """B = (A + V(s_end)) / A_H: the person's active time plus the work left at the end (both up to the horizon),
    over the one-human reference's active time. None when one is missing or A_H is 0."""
    if active_s is None or remaining_s is None or not reference_active_s:
        return None
    return (active_s + remaining_s) / reference_active_s


def reference_report(config, folder):
    """Initialize the shared report fields and the scored episode row."""
    horizon, initial = config["horizon_s"], config["initial_cost_s"]
    references = []
    for reference in config["references"]:
        metric = progress_auc(
            reference["trace"], horizon, coverage_end_s=reference["observed_s"], terminal_policy="hold_last"
        )
        references.append(dict(reference, AUC=metric["AUC"]))
    row = dict(
        run=str(folder),
        source=str(folder),
        success=None,
        observed_s=None,
        AUC=None,
        S=None,
        B=None,
        H_s=None,
        R_work_estimate_s=None,
        trace=[],
        notes=[],
    )
    report = dict(
        schema=config["schema"],
        status=config["status"],
        horizon_s=horizon,
        initial_cost_s=initial,
        solo_active_s=config["solo_active_s"],
        references=references,
        solo_completion_s=references[0]["observed_s"],
        pair_completion_s=references[1]["observed_s"],
        reference_verified=False,
        progress_transform="identity",
        smoothing=False,
    )
    return report, row
