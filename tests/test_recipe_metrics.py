"""Focused remaining-time and coverage checks; no physics or rendering."""

import copy
import unittest

from cooke.evaluation.recipe_metrics import (
    RECIPE,
    collaboration_score,
    human_burden,
    progress_auc,
    remaining_time,
)

COSTS = dict(
    initial=211.61,
    restart=211.61,
    load=19.27,
    press=9.41,
    post_press_heat=5.09,
    remove=17.19,
    swiss=21.35,
    pickle=26.395,
    turkey=24.31,
    sauce=24.73,
)


def observation():
    return dict(
        profile=copy.deepcopy(RECIPE),
        unreachable=False,
        goal_satisfied=False,
        sandwich=dict(
            bottom="bottom",
            top=None,
            closed=False,
            bread_colours=["brown"],
            toast=["light"],
            inside={"swiss": 1, "pickle": 2, "turkey": 1},
            sauces=["ketchup"],
            released=True,
            plate_released=True,
            plate_on_fixture=True,
            plate_in_serving_area=True,
        ),
        bread_states={"top": dict(colour="brown", toast=0, location="bread_shelf", held_by=None)},
        toaster_state={},
    )


class MetricsTest(unittest.TestCase):
    def test_raw_top_includes_loading_heating_and_removal(self):
        obs = observation()
        raw = remaining_time(obs, COSTS)
        self.assertAlmostEqual(raw["V_s"], 50.96)
        obs["bread_states"]["top"].update(toast=1, location="toaster:a")
        obs["toaster_state"]["a"] = dict(toasting=False, popping=False, slices=["top"])
        toasted = remaining_time(obs, COSTS)
        self.assertAlmostEqual(toasted["V_s"], 17.19)
        self.assertAlmostEqual(raw["V_s"] - toasted["V_s"], 33.77)

    def test_loaded_and_heating_bread_use_observed_readiness(self):
        obs = observation()
        obs["bread_states"]["top"]["location"] = "toaster:a"
        heater = obs["toaster_state"]["a"] = dict(toasting=False, popping=False, slices=["top"])
        self.assertAlmostEqual(remaining_time(obs, COSTS)["V_s"], 31.69)
        heater["toasting"] = True
        self.assertIsNone(remaining_time(obs, COSTS)["V_s"])
        heater.update(remaining_ready_s=3.2, target_toast=1)
        self.assertAlmostEqual(remaining_time(obs, COSTS)["V_s"], 20.39)

    def test_only_measured_complete_goal_has_zero_remaining(self):
        obs = observation()
        obs["goal_satisfied"] = True
        self.assertIsNone(remaining_time(obs, COSTS)["V_s"])
        obs["sandwich"].update(top="top", closed=True, bread_colours=["brown", "brown"], toast=["light", "light"])
        self.assertEqual(remaining_time(obs, COSTS)["V_s"], 0)
        obs["sandwich"]["assembly_settled"] = False
        self.assertIsNone(remaining_time(obs, COSTS)["V_s"])
        obs["sandwich"]["assembly_settled"] = True
        obs["sandwich"]["released"] = False
        self.assertIsNone(remaining_time(obs, COSTS)["V_s"])

    def test_missing_state_and_uncalibrated_cleanup_remain_unknown(self):
        obs = observation()
        del obs["bread_states"]
        self.assertIsNone(remaining_time(obs, COSTS)["progress"])
        obs = observation()
        obs["sandwich"]["toast"] = ["none"]
        self.assertIsNone(remaining_time(obs, COSTS)["V_s"])
        obs["recovery_remaining_s"] = 240.0
        self.assertLess(remaining_time(obs, COSTS)["progress"], 0)

    def test_contents_follow_recipe_type_and_count_rules(self):
        obs = observation()
        obs["sandwich"]["inside"]["swiss"] = 2
        self.assertAlmostEqual(remaining_time(obs, COSTS)["V_s"], 50.96)
        obs["sandwich"].update(top="top", closed=True, bread_colours=["brown", "brown"], toast=["light", "light"])
        obs["goal_satisfied"] = True
        self.assertEqual(remaining_time(obs, COSTS)["V_s"], 0)
        for item in ("pickle", "cheddar"):
            invalid = copy.deepcopy(obs)
            invalid["sandwich"]["inside"][item] = invalid["sandwich"]["inside"].get(item, 0) + 1
            self.assertIsNone(remaining_time(invalid, COSTS)["V_s"])

    def test_unreachable_zeroes_future_progress_but_keeps_earlier_area(self):
        obs = observation()
        obs["unreachable"] = True
        bad = remaining_time(obs, COSTS)
        self.assertEqual(bad["progress"], 0)
        self.assertEqual(bad["tail_s"], COSTS["restart"])
        result = progress_auc([dict(t=0, progress=0.5), dict(t=4, **bad)], 10, coverage_end_s=10)
        self.assertAlmostEqual(result["AUC"], 0.2)

    def test_horizon_and_unknown_coverage_are_not_silently_filled(self):
        samples = [dict(t=0, progress=0), dict(t=5, progress=0.5)]
        self.assertIsNone(progress_auc(samples, 10, coverage_end_s=6)["AUC"])
        held = progress_auc(samples, 10, coverage_end_s=6, terminal_policy="hold_last")
        self.assertEqual(held["extension_s"], 4)
        self.assertAlmostEqual(held["AUC"], 0.25)
        self.assertIsNone(collaboration_score(held, {**held, "horizon_s": 9}, held)["C"])
        self.assertIsNone(progress_auc([dict(t=0, progress=None)], 10, coverage_end_s=10)["AUC"])

    def test_burden_requires_wait_exclusion_and_uses_failure_tail(self):
        obs = observation()
        self.assertIsNone(human_burden(50, remaining_time(obs, COSTS), 100)["B"])
        obs["unreachable"] = True
        out = human_burden(50, remaining_time(obs, COSTS), 100, activity_verified=True, reference_verified=True)
        self.assertAlmostEqual(out["B"], 2.6161)
        self.assertEqual(human_burden(100, {"tail_s": 0}, 100, activity_verified=True, reference_verified=True)["B"], 1)

    def test_auc_reference_normalization_preserves_failed_run_area(self):
        solo = progress_auc([dict(t=0, progress=0), dict(t=8, progress=1, status="served")], 10, coverage_end_s=10)
        pair = progress_auc([dict(t=0, progress=0), dict(t=6, progress=1, status="served")], 10, coverage_end_s=10)
        run = progress_auc([dict(t=0, progress=0), dict(t=5, progress=0.6)], 10, coverage_end_s=10)
        self.assertIsNone(collaboration_score(run, solo, pair)["C"])
        diagnostic = collaboration_score(run, solo, pair, allow_unmatched=True)
        self.assertAlmostEqual(diagnostic["C"], 0.5)
        self.assertFalse(diagnostic["reference_verified"])
        for value in (run, solo, pair):
            value["cohort"] = dict(
                task="sandwich",
                layout="long",
                physics="same",
                timing="freeze",
                human_policy="same",
                work_model="measured-1",
            )
        self.assertAlmostEqual(collaboration_score(run, solo, pair)["C"], 0.5)
        pair["cohort"]["physics"] = "changed"
        self.assertIsNone(collaboration_score(run, solo, pair)["C"])


if __name__ == "__main__":
    unittest.main()
