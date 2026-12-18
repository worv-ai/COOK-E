"""Exercise serving orchestration without simulating physical success."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts.run.fruit_skewer import piece_coverage as coverage


class ServingWorld:
    def __init__(self, *, drop_after_last_serve=False, fail_first_pick=False):
        self.dt = 1.
        self.data = SimpleNamespace(time=0.)
        self.model = SimpleNamespace(ngeom=0)
        self.stacks, self.served, self.pierced = {}, set(), {}
        self.human = SimpleNamespace(attached={}, hand_geoms={"l": [], "r": []})
        self.all_pieces = coverage.serving_piece_ids("a") + coverage.serving_piece_ids("b")
        self.scene = SimpleNamespace(
            pieces=self.all_pieces, items=[],
            bowl_pieces=lambda kind: [p for p in self.all_pieces if p.rpartition("_")[0] == kind],
            on=lambda stick: self.stacks.get(stick, []),
            pierced_by=lambda piece: self.pierced.get(piece))
        self.skills = SimpleNamespace(scene=self.scene, human=self.human)
        self.drop_after_last_serve = drop_after_last_serve
        self.fail_first_pick = fail_first_pick
        self.calls = []

    def reset(self, **kwargs):
        pass

    def tick(self):
        self.data.time += self.dt
        if self.drop_after_last_serve and len(self.served) == 4:
            self.pierced.pop(self.stacks["skewer_1"][0], None)

    def run_skill(self, task, **kwargs):
        self.calls.append(task)
        index = task.rsplit("_", 1)[1]
        stick, info = f"skewer_{index}", {}
        ok = True
        if task.startswith("PickSkewer_"):
            ok = not self.fail_first_pick
            if ok:
                self.human.attached[stick] = ("l",)
        elif task.startswith("SkewerPiece_"):
            kind = task[len("SkewerPiece_"):].rsplit("_", 1)[0]
            piece = sorted(self.scene.bowl_pieces(kind))[0]
            self.stacks.setdefault(stick, []).append(piece)
            self.pierced[piece] = stick
            info["item"] = piece
        else:
            assert task.startswith("ServeSkewer_")
            self.human.attached.pop(stick)
            self.served.add(stick)
        return dict(task=task, ok=ok, result="mock action", info=info)


class ServingOrchestrationTests(unittest.TestCase):
    def run_half(self, half, **world_flags):
        world = ServingWorld(**world_flags)
        audit = SimpleNamespace(margin=.03, action_min_gap=.03, human=[],
                                result=lambda: dict(collision_free=True))
        def serve_check(scene, human, info):
            stick = info["item"]
            return (stick in world.served and stick not in human.attached
                    and scene.on(stick) == info["before"]), "mock serve check"
        with tempfile.TemporaryDirectory() as d:
            scenario = Path(d) / "scenario.yaml"
            scenario.write_text("diagnostic test input\n")
            with patch.dict(os.environ, FRUIT_SCENARIO=str(scenario)), \
                    patch.object(coverage, "World", return_value=world), \
                    patch.object(coverage, "ActorClearance", return_value=audit), \
                    patch.object(coverage.fs, "check_serve", side_effect=serve_check):
                result = coverage.run_case(f"serving-{half}", Path(d) / "out", None, False, 1006,
                                           serving_half=half)
                saved = json.loads((Path(d) / "out/result.json").read_text())
        self.assertEqual(result["clean_episode"], saved["clean_episode"])
        return result, world

    def test_each_half_executes24_actions_with_distinct16_piece_coverage(self):
        for half in "ab":
            result, world = self.run_half(half)
            self.assertTrue(result["clean_episode"])
            self.assertEqual(len(world.calls), 24)
            self.assertEqual(set(result["retained"]), set(coverage.serving_piece_ids(half)))
            for stack in result["assignments"].values():
                self.assertEqual(len(stack), 4)
                self.assertEqual({p.rpartition("_")[0] for p in stack}, set(coverage.SERVING_HALVES[half]))

    def test_final_settle_loss_invalidates_an_earlier_successful_serve(self):
        result, _ = self.run_half("a", drop_after_last_serve=True)
        self.assertTrue(all(row["ok"] for row in result["rows"]))
        self.assertFalse(result["clean_episode"])
        self.assertFalse(result["serving_checks"]["skewer_1"]["ok"])
        self.assertEqual(len(result["retained"]), 15)

    def test_failed_skewer_pickup_stops_before_any_fruit_action(self):
        result, world = self.run_half("a", fail_first_pick=True)
        self.assertEqual(world.calls, ["PickSkewer_1"])
        self.assertFalse(result["clean_episode"])
        self.assertFalse(result["assignments"])
