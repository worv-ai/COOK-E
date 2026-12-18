"""Appliance cycle history and individual food preparation have different scopes."""

import copy
import json
import unittest

from cooke.human.human_policy import QwenHuman, _food_state_observation


class ToastObservationTest(unittest.TestCase):
    def test_finished_cycle_with_raw_late_slice_keeps_individual_state_and_choices(self):
        obs = dict(
            human_engine=dict(
                toaster_state={"half": dict(popped=True, elapsed_heating_s=10.01, slices=["late"], toasting=False)},
                bread_states={"late": dict(toast=0), "early": dict(toast=1)},
                assembly_status={"required_toast": "light"},
                available_tasks=["StartToasterHeating", "SqueezeSauce_ketchup"],
                blocked_tasks={"RemoveToastedBreadAndPlaceOnPlate": "no slice at the requested toast level"},
            )
        )
        original = copy.deepcopy(obs)
        policy = object.__new__(QwenHuman)
        policy.mode, policy.turns, policy.task_family = "candidates", [dict(observation=obs)], "sandwich"
        text = policy.user_text(obs)
        for prefix in ("CURRENT OBSERVATION ", "CURRENT MEASURED FACTS "):
            row = json.loads(next(line[len(prefix) :] for line in text.splitlines() if line.startswith(prefix)))
            engine = row if prefix == "CURRENT MEASURED FACTS " else row["human_engine"]
            self.assertEqual(engine["bread_states"]["late"]["toast_level"], "none")
            self.assertEqual(engine["bread_states"]["early"]["toast_level"], "light")
            self.assertEqual(engine["bread_states"]["late"]["requested_toast_level"], "light")
            for key in ("popped", "last_cycle_popped", "elapsed_heating_s", "cycle_elapsed_heating_s"):
                self.assertNotIn(key, engine["toaster_state"]["half"])
            self.assertFalse(engine["toaster_state"]["half"]["toasting"])
            self.assertEqual(engine["toaster_state"]["half"]["current_slices"], ["late"])
            self.assertEqual(engine["available_tasks"], original["human_engine"]["available_tasks"])
        self.assertEqual(obs, original)
        self.assertEqual(_food_state_observation(_food_state_observation(obs)), _food_state_observation(obs))


if __name__ == "__main__":
    unittest.main()
