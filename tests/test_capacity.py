import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock
from cooke.human.human_schedule import schedule


class DeferredActorCapacityTest(unittest.TestCase):
    def setUp(self):
        self.profile = dict(bread="brown", toast="light", cheese="swiss", sauces=[], fillings={"pickle": 2})
        self.state = dict(sandwich={}, toast_levels={"bread": 0}, toaster={})
        self.items = {"bread": dict(kind="bread", colour="brown")}
        self.humans = []
        self.plans = {}
        for i, task in enumerate(("PlaceCheese_swiss", "PlaceFilling_pickle")):
            scene = NS(items=self.items, actor=i)
            h = NS(
                scene=scene,
                engine=NS(
                    state=self.state,
                    snapshot=Mock(
                        side_effect=lambda i=i: NS(observed=deepcopy(self.state), snapshot_id=f"decision:{i}")
                    ),
                ),
                human=NS(grab_points={}, group={}),
                current=None,
                tasks=[task, "TakeToastOut"],
            )
            scene.engine = h.engine
            h.running = lambda h=h: h.current is not None
            self.humans.append((None, h, None))
            self.plans[(i, task)] = dict(
                item=task, on=None, defer_destination=True, prepare_ahead=True, wait_for=[("assembly_open",)]
            )
            self.plans[(i, "TakeToastOut")] = dict(item="bread", on="plate")
        self.sk = NS(
            person_half=lambda s: str(s.actor),
            SkillError=ValueError,
            plan=lambda t, s, h: ([], self.plans[(s.actor, t)].copy()),
        )

    def run_schedule(self):
        return schedule(self.humans, self.profile, self.sk)

    def test_only_one_can_prepare_before_bottom_exists(self):
        commands, blocked, trace = self.run_schedule()
        self.assertEqual(list(commands), ["0"])
        self.assertIn("keep an actor", blocked["1"]["PlaceFilling_pickle"])
        self.assertEqual(commands["0"]["decision_snapshot_id"], "decision:0")
        self.assertEqual(trace["snapshot_ids"], {"0": "decision:0", "1": "decision:1"})

    def test_idle_partner_waits_then_removes_toast(self):
        h = self.humans[0][1]
        h.current = dict(task="PlaceCheese_swiss", info=self.plans[(0, "PlaceCheese_swiss")])
        self.assertEqual(self.run_schedule()[0], {})
        self.state["toast_levels"]["bread"] = 1
        self.assertEqual(self.run_schedule()[0]["1"]["task_id"], "TakeToastOut")

    def test_both_may_prepare_once_destination_exists(self):
        self.state["sandwich"] = dict(bottom="bread", bread_colours=["brown"], toast=["light"], inside={})
        self.assertEqual(len(self.run_schedule()[0]), 2)

    def test_clearing_object_is_reserved_until_parked(self):
        self.state["sandwich"] = dict(bottom="bread", bread_colours=["brown"], toast=["light"], inside={})
        actor = self.humans[0][1]
        info = dict(self.plans[(0, "PlaceCheese_swiss")], recovery_item="PlaceFilling_pickle")
        actor.current = dict(task="PlaceCheese_swiss", info=info)
        commands, blocked, trace = self.run_schedule()
        self.assertNotIn("1", commands)
        self.assertIn("PlaceFilling_pickle", trace["occupied"])
        self.assertTrue(blocked["1"]["PlaceFilling_pickle"])
        del info["recovery_item"]
        self.assertEqual(self.run_schedule()[0]["1"]["task_id"], "PlaceFilling_pickle")

    def test_shared_engine_is_frozen_once_for_all_actors(self):
        engine = self.humans[0][1].engine
        self.humans[1][1].engine = engine
        _, _, trace = self.run_schedule()
        engine.snapshot.assert_called_once_with()
        self.assertEqual(trace["snapshot_ids"], {"0": "decision:0", "1": "decision:0"})

    def test_pending_retry_keeps_actor_and_object_but_not_destination(self):
        self.state["sandwich"] = dict(bottom="bread", bread_colours=["brown"], toast=["light"], inside={})
        skills = self.humans[0][1]
        skills.pending_pnp_fallback = ("PlaceCheese_swiss", dict(item="cheese", on="bread", placing=True))
        commands, _, trace = self.run_schedule()
        self.assertNotIn("0", commands)
        self.assertIn("1", commands)
        self.assertIn("0", trace["busy"])
        self.assertIn("cheese", trace["occupied"])
        self.assertNotIn("bread", trace["occupied"])
