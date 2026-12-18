"""Differential test of the shared AUC / S code against an independent reference.

The paper's progress metric (docs/runbooks/evaluation-hrc-metrics-compute.md): p(t) = 1 - V(s_t)/V(s_0) as a step
function of the recorded samples, AUC = (1/T) * integral of p over [0, T] (each sample held until the next one, the last
held to T, samples past T cut), S = (AUC - AUC_H) / (AUC_HH - AUC_H).

Every task computes them with one module, ``cooke/evaluation/progress.py``
(before, three integrators: ``recipe_metrics.progress_auc`` for Sandwich, Canape and S'mores, ``fruit_metrics.auc`` for
Fruit and ``cleanup_score.mean_over`` for Cleanup). This test checks the shared code and every task's entry point to it
against ``reference_auc`` below, written from the definition alone with exact rational arithmetic, on seeded random
traces (decreases, duplicate times, values outside [0, 1], samples past T, a first sample after t = 0), plus
metamorphic properties every correct AUC has. It also checks the shared integral bit for bit against frozen copies of
the three old integrators on the traces they all scored the same (first sample at t = 0), so the published AUCs cannot
move, and it asserts the two edge-case rules:

- a trace whose first sample is after t = 0: progress is 0 before the first sample (every task);
- AUC_HH <= AUC_H: S is undefined (None) on every task.

Standard library only (no Hypothesis); every random input comes from ``random.Random(SEED + case)``.
"""

import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts/run", REPO / "scripts/run/cleanup"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cooke.evaluation import (  # noqa: E402
    canape_metrics,
    fruit_metrics,
    progress,
    recipe_metrics,
    run_metrics,
    smores_metrics,
)
from cooke.tasks.fruit_skewer import score as fruit_skewer_score  # noqa: E402

try:
    import cleanup_score
except ImportError:  # pragma: no cover - environments without mujoco
    cleanup_score = None

SEED = 20261202
CASES = 2000
TOL = 1e-9


def reference_auc(samples, horizon):
    """(1/T) * integral over [0, T] of the step function through ``samples`` [(t, p)], t sorted and not negative.

    Exact: every float is converted to a Fraction, so the only rounding is the final conversion back to float.
    Progress is 0 before the first sample; at equal times the last sample wins (the earlier ones hold for zero time)."""
    T = Fraction(horizon)
    area = Fraction(0)
    for i, (t, p) in enumerate(samples):
        start = Fraction(t)
        if start >= T:
            break
        end = Fraction(samples[i + 1][0]) if i + 1 < len(samples) else T
        area += Fraction(p) * (min(end, T) - start)
    return float(area / T)


def reference_s(auc, auc_h, auc_hh):
    """S on the paper's scale; undefined (None) unless H-H made more progress over time than H."""
    if auc is None or auc_h is None or auc_hh is None or not auc_hh > auc_h:
        return None
    return float((Fraction(auc) - Fraction(auc_h)) / (Fraction(auc_hh) - Fraction(auc_h)))


def legacy_recipe_auc(samples, horizon):
    """recipe_metrics.progress_auc's earlier integral (Sandwich, Canape, S'mores), for traces that start at 0."""
    before = [{"t": t, "progress": p} for t, p in samples if t <= horizon]
    area = 0.0
    for row, following in zip(before, before[1:] + [dict(t=horizon)]):
        area += (min(following["t"], horizon) - row["t"]) * row["progress"]
    return area / horizon


def legacy_fruit_auc(samples, T):
    """fruit_metrics.auc, earlier version."""
    if not samples or T <= 0:
        return 0.0
    total = 0.0
    pts = [(float(t), float(p)) for t, p in samples if float(t) <= T]
    for (t, p), (t2, _) in zip(pts, pts[1:] + [(T, 0.0)]):
        total += p * max(0.0, min(t2, T) - min(t, T))
    return total / T


def legacy_cleanup_mean_over(pts, horizon):
    """cleanup_score.mean_over, earlier version."""
    s, prev_t, prev_p = 0.0, 0.0, pts[0][1] if pts else 0.0
    for t, p in pts:
        t = min(t, horizon)
        s += prev_p * max(0.0, t - prev_t)
        prev_t, prev_p = t, p
    s += prev_p * max(0.0, horizon - prev_t)
    return s / horizon


LEGACY = {"recipe": legacy_recipe_auc, "fruit": legacy_fruit_auc, "cleanup": legacy_cleanup_mean_over}


def via_shared(samples, horizon):
    return progress.auc(list(samples), horizon)


def via_progress_auc(samples, horizon):
    rows = [{"t": t, "progress": p} for t, p in samples]
    end = samples[-1][0] if samples else 0.0
    return progress.progress_auc(rows, horizon, coverage_end_s=end, terminal_policy="hold_last")["AUC"]


def via_recipe(samples, horizon):
    rows = [{"t": t, "progress": p} for t, p in samples]
    end = samples[-1][0] if samples else 0.0
    out = recipe_metrics.progress_auc(rows, horizon, coverage_end_s=end, terminal_policy="hold_last")
    return out["AUC"]


def via_fruit(samples, horizon):
    return fruit_metrics.auc([{"t": t, "progress": p} for t, p in samples], horizon)


def via_cleanup(samples, horizon):
    return cleanup_score.auc(list(samples), horizon)


SCORERS = {
    "progress.auc": via_shared,
    "progress.progress_auc": via_progress_auc,
    "recipe_metrics.progress_auc": via_recipe,
    "fruit_metrics.auc": via_fruit,
}
if cleanup_score is not None:
    SCORERS["cleanup_score.auc"] = via_cleanup


def random_trace(rng, *, start=0.0, monotone=False, lo=-0.25, hi=1.25):
    """A recorded progress trace as the scorers receive it: sorted times from ``start``, some repeated."""
    n = rng.randint(1, 14)
    digits = rng.choice((2, 6))
    t, p, out = start, rng.uniform(lo, hi), []
    for _ in range(n):
        out.append((round(t, digits), round(p, 4)))
        t += 0.0 if rng.random() < 0.15 else rng.uniform(0.01, 60.0)
        step = rng.uniform(-0.3, 0.4)
        p = min(hi, max(lo, p + (abs(step) if monotone else step)))
    return out


def random_start(rng):
    """Mostly t = 0 (every recorded trace today), sometimes later (the first edge-case rule)."""
    return 0.0 if rng.random() < 0.7 else round(rng.uniform(0.01, 80.0), 2)


def random_horizon(rng, trace):
    last = trace[-1][0]
    return rng.choice((last + rng.uniform(0.5, 200.0), max(0.5, last * rng.uniform(0.3, 0.95)), max(0.5, last)))


class OneSharedCode(unittest.TestCase):
    def test_every_task_uses_the_shared_functions(self):
        """No task keeps its own copy: the names each scorer calls are the shared module's own functions."""
        self.assertIs(fruit_metrics.auc, progress.auc)
        self.assertIs(fruit_skewer_score.auc, progress.auc)
        for module in (run_metrics, canape_metrics, smores_metrics):
            with self.subTest(module=module.__name__):
                self.assertIs(module.progress_auc, progress.progress_auc)
                self.assertIs(module.efficiency_score, progress.efficiency_score)
                self.assertIs(module.human_burden, progress.human_burden)
                self.assertIs(module.progress, progress.progress)
        self.assertIs(fruit_metrics.efficiency_score, progress.efficiency_score)
        self.assertIs(fruit_metrics.human_burden, progress.human_burden)
        self.assertIs(fruit_metrics.progress, progress.progress)
        if cleanup_score is not None:
            self.assertIs(cleanup_score.auc, progress.auc)
            self.assertIs(cleanup_score.efficiency_score, progress.efficiency_score)
            self.assertIs(cleanup_score.human_burden, progress.human_burden)
            for gone in ("mean_over", "rel"):
                self.assertFalse(hasattr(cleanup_score, gone), gone)


class AucAgreesWithReference(unittest.TestCase):
    def test_every_entry_point_matches_the_reference(self):
        for case in range(CASES):
            rng = random.Random(SEED + case)
            trace = random_trace(rng, start=random_start(rng))
            T = random_horizon(rng, trace)
            want = reference_auc(trace, T)
            for name, fn in SCORERS.items():
                with self.subTest(case=case, scorer=name):
                    got = fn(trace, T)
                    self.assertIsNotNone(got, f"{name} refused a valid trace {trace} T={T}")
                    self.assertAlmostEqual(got, want, delta=TOL, msg=f"{name} trace={trace} T={T}")

    def test_entry_points_agree_bitwise(self):
        """The published AUCs are compared bit-exactly by verify_refs: every entry point gives the same float."""
        for case in range(CASES):
            rng = random.Random(SEED + 10_000 + case)
            trace = random_trace(rng, start=random_start(rng))
            T = random_horizon(rng, trace)
            values = {name: fn(trace, T) for name, fn in SCORERS.items()}
            with self.subTest(case=case):
                self.assertEqual(len(set(values.values())), 1, msg=f"{values} trace={trace} T={T}")

    def test_shared_integral_is_bit_identical_to_the_old_integrators(self):
        """On traces that start at t = 0 (every recorded trace: the regime the published numbers come from) the shared
        integral gives exactly the float each old integrator gave, so no stored AUC moves."""
        for case in range(CASES):
            rng = random.Random(SEED + 60_000 + case)
            trace = random_trace(rng)
            T = random_horizon(rng, trace)
            got = progress.auc(trace, T)
            for name, old in LEGACY.items():
                with self.subTest(case=case, legacy=name):
                    self.assertEqual(got, old(trace, T), msg=f"{name} trace={trace} T={T}")


class AucProperties(unittest.TestCase):
    """Properties any AUC of the definition has, checked on every entry point."""

    def test_bounded_when_progress_is_bounded(self):
        for case in range(CASES):
            rng = random.Random(SEED + 20_000 + case)
            trace = random_trace(rng, start=random_start(rng), lo=0.0, hi=1.0)
            T = random_horizon(rng, trace)
            for name, fn in SCORERS.items():
                with self.subTest(case=case, scorer=name):
                    self.assertGreaterEqual(fn(trace, T), -TOL)
                    self.assertLessEqual(fn(trace, T), 1.0 + TOL)

    def test_invariant_to_the_unit_of_time(self):
        for case in range(CASES // 4):
            rng = random.Random(SEED + 30_000 + case)
            trace = random_trace(rng, start=random_start(rng))
            T = random_horizon(rng, trace)
            k = rng.choice((0.001, 0.5, 3.0, 60.0))
            scaled = [(t * k, p) for t, p in trace]
            for name, fn in SCORERS.items():
                with self.subTest(case=case, scorer=name, k=k):
                    self.assertAlmostEqual(fn(trace, T), fn(scaled, T * k), delta=1e-7)

    def test_reaching_the_same_progress_sooner_never_lowers_auc(self):
        for case in range(CASES // 4):
            rng = random.Random(SEED + 40_000 + case)
            trace = random_trace(rng, start=random_start(rng), monotone=True, lo=0.0, hi=1.0)
            T = random_horizon(rng, trace)
            f = rng.uniform(0.2, 1.0)
            sooner = [(round(t * f, 6), p) for t, p in trace]
            for name, fn in SCORERS.items():
                with self.subTest(case=case, scorer=name):
                    self.assertGreaterEqual(fn(sooner, T), fn(trace, T) - TOL)

    def test_finished_from_the_start_is_one_and_never_started_is_zero(self):
        for name, fn in SCORERS.items():
            with self.subTest(scorer=name):
                self.assertAlmostEqual(fn([(0.0, 1.0)], 120.0), 1.0, delta=TOL)
                self.assertAlmostEqual(fn([(0.0, 0.0), (50.0, 0.0)], 120.0), 0.0, delta=TOL)
                self.assertEqual(fn([], 120.0), 0.0)

    def test_invalid_input_is_refused(self):
        """Out-of-order, negative or non-finite times and a non-positive horizon are errors; unknown progress at or
        before T gives no AUC."""
        for bad in ([(5.0, 0.1), (2.0, 0.2)], [(-1.0, 0.1)], [(float("nan"), 0.1)]):
            with self.subTest(trace=bad):
                self.assertRaises(ValueError, progress.auc, bad, 10.0)
        for horizon in (0.0, -1.0, float("inf")):
            with self.subTest(horizon=horizon):
                self.assertRaises(ValueError, progress.auc, [(0.0, 0.1)], horizon)
        self.assertIsNone(progress.auc([(0.0, 0.1), (5.0, None)], 10.0))
        self.assertIsNone(progress.auc([(0.0, 0.1), (10.0, float("nan"))], 10.0))
        self.assertEqual(progress.auc([(0.0, 0.5), (12.0, None)], 10.0), 0.5)


class SAgreesWithReference(unittest.TestCase):
    def test_s_matches_when_hh_beats_h(self):
        """The shared S, and Fruit's collab_scores (which rounds it to 4 places), against the reference on the
        released regime AUC_HH > AUC_H."""
        for case in range(CASES):
            rng = random.Random(SEED + 50_000 + case)
            auc_h = round(rng.uniform(0.3, 0.9), 6)
            auc_hh = round(min(1.0, auc_h + rng.uniform(0.01, 0.3)), 6)
            auc = round(rng.uniform(0.0, 1.0), 6)
            want = reference_s(auc, auc_h, auc_hh)
            rows = [{"run": "H", "AUC": auc_h}, {"run": "HH", "AUC": auc_hh}, {"run": "R", "AUC": auc}]
            fruit_metrics.collab_scores(rows, "H", "HH")
            with self.subTest(case=case):
                self.assertAlmostEqual(progress.efficiency_score(auc, auc_h, auc_hh), want, delta=TOL)
                self.assertEqual(progress.efficiency_score(auc, auc_h, auc_hh), (auc - auc_h) / (auc_hh - auc_h))
                self.assertAlmostEqual(rows[2]["S"], want, delta=1e-4)
                self.assertEqual(rows[0]["S"], 0.0)
                self.assertEqual(rows[1]["S"], 1.0)

    def test_burden_and_progress_formulas(self):
        self.assertEqual(progress.human_burden(30.0, 10.0, 80.0), (30.0 + 10.0) / 80.0)
        self.assertIsNone(progress.human_burden(None, 10.0, 80.0))
        self.assertIsNone(progress.human_burden(30.0, 10.0, 0.0))
        self.assertEqual(progress.progress(25.0, 100.0), 1.0 - 25.0 / 100.0)
        self.assertEqual(progress.progress(130.0, 100.0), 1.0 - 130.0 / 100.0)
        self.assertEqual(progress.progress(float("inf"), 100.0), 0.0)
        self.assertEqual(progress.progress(5.0, 0.0), 0.0)
        self.assertIsNone(progress.progress(None, 100.0))


class EdgeCaseRules(unittest.TestCase):
    """The two rules of the shared code. No released reference reaches either (every trace
    starts at t = 0, and H-H's AUC is above H's on every task and seed of refs-8f1f8d5b9.json)."""

    def test_trace_starting_after_zero_counts_zero_before_its_first_sample(self):
        trace, T = [(10.0, 0.5), (20.0, 1.0)], 40.0
        want = (10 * 0.5 + 20 * 1.0) / 40
        self.assertEqual(reference_auc(trace, T), want)
        for name, fn in SCORERS.items():
            with self.subTest(scorer=name):
                self.assertEqual(fn(trace, T), want)
        out = recipe_metrics.progress_auc([dict(t=t, progress=p) for t, p in trace], T, coverage_end_s=20.0)
        self.assertIsNone(out["AUC"])
        self.assertEqual(out["reason"], "requested horizon extends beyond observed coverage")

    def test_s_is_undefined_when_hh_is_not_above_h(self):
        for h, hh in ((0.8, 0.7), (0.8, 0.8), (0.5 + 1e-12, 0.5)):
            with self.subTest(h=h, hh=hh):
                self.assertIsNone(progress.efficiency_score(0.9, h, hh))
                rows = [{"run": "H", "AUC": h}, {"run": "HH", "AUC": hh}, {"run": "R", "AUC": 0.9}]
                fruit_metrics.collab_scores(rows, "H", "HH")
                self.assertEqual([r["S"] for r in rows], [None, None, None])
                ref = dict(metric="m", horizon_s=10, terminal_policy="hold_last")
                score = recipe_metrics.collaboration_score(
                    dict(ref, AUC=0.9), dict(ref, AUC=h), dict(ref, AUC=hh), allow_unmatched=True
                )
                self.assertIsNone(score["C"])
        self.assertIsNotNone(progress.efficiency_score(0.9, 0.5, 0.5 + 1e-10))

    @unittest.skipIf(cleanup_score is None, "cleanup_score needs mujoco")
    def test_cleanup_s_is_undefined_when_its_pair_is_slower(self):
        """Cleanup's scorer (Ref.score) on a pair reference that made less progress over time than the solo."""
        solo, pair = {"m2": [(0.0, 0), (10.0, 1)]}, {"m2": [(0.0, 0), (30.0, 1)]}
        ref = cleanup_score.Ref(solo, pair, T=10.0, H=5.0, total=1, horizon=40.0)
        self.assertEqual((ref.auc_solo["m2"], ref.auc_pair["m2"]), (0.75, 0.25))
        out = ref.score("m2", [(0.0, 0), (5.0, 1)], 3.0)
        self.assertEqual(out["AUC"], 35 / 40)
        self.assertIsNone(out["S"])
        self.assertEqual(out["B"], 3.0 / 5.0)
        faster = cleanup_score.Ref(pair, solo, T=30.0, H=5.0, total=1, horizon=40.0)
        self.assertEqual(faster.score("m2", [(0.0, 0), (20.0, 1)], 3.0)["S"], (0.5 - 0.25) / (0.75 - 0.25))


if __name__ == "__main__":
    unittest.main()
