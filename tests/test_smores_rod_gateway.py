"""Ordinary rod actions preserve their authored phases and native checks."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from cooke.tasks.smores.adapter import SmoresAdapter
from cooke.tasks.smores.motion import SmoresMotionController
from cooke.human.human_skills import HumanMotionController


class NormalRodGateway(unittest.TestCase):
    def fixture(self, task, *, already_checked=False, material=False):
        key = "slot" if material else "r"
        info = dict(item=key, actor="0", task=task)
        if material:
            info["material"] = "cracker"
        human = NS(items={}, grab_points={})
        rt = NS(items={"r": dict(skewer="rod", marshmallow="food")},
                package=dict(runtime=dict(human_obstruction_recovery=dict(enabled=True))),
                manipulable_items=lambda: [], sessions=NS(state={}))
        step = dict(kind="steps", name="normal native action", steps=[lambda h: {}])
        if already_checked:
            step["_smores_checked_segment"] = True
        skills = NS(runtime=rt, human=human, grip_site={},
                    plan=lambda *args: [step], call=lambda fn: dict(kind="call", fn=fn))
        rules = NS(binding=lambda *args, **kwargs: info,
                   ground_task=lambda *args: NS(resources=[], pre=[], success=[], duration=1.))
        adapter = SmoresAdapter(rt, rules, dict(id="0", human=human))
        adapter.skills = skills
        scene = NS(actor_label="0", reserved_items=(), occupied_resources=(), commit_plan=True)
        return adapter, human, scene, step

    def test_normal_rod_families_do_not_install_recovery_admission(self):
        for task in ("TakeLoadedSkewer", "PlaceOnRack", "RemoveFromRack", "AssembleSkewer",
                     "DiscardSkewer", "FutureRodAtomic"):
            with self.subTest(task=task):
                adapter, h, scene, original = self.fixture(task)
                with patch("cooke.tasks.smores.recovery_segments.checked_steps",
                           side_effect=AssertionError("ordinary action entered recovery gateway")):
                    phases, binding = adapter.plan(task, scene, h)
                self.assertEqual(phases, [original])
                self.assertIs(phases[0], original)
                self.assertNotIn("held_segment_gateway", binding)
                self.assertNotIn("_smores_payload_adapter", h.__dict__)

    def test_holding_does_not_force_native_payload_flag(self):
        h = SmoresMotionController.__new__(SmoresMotionController)
        calls = []
        h.natural = NS(_check_path=lambda *args, **kw: calls.append(kw["payload"]) or "native result")
        h.attached = {"rod": ("l", None, None)}
        with patch.object(HumanMotionController, "_start"):
            h._start(0.)
        self.assertEqual(h.natural._check_path([], [], []), "native result")
        h.natural._check_path([], [], [], payload=True)
        h.attached = {}
        h.natural._check_path([], [], [])
        self.assertEqual(calls, [False, True, False])

    def test_existing_checked_rod_and_material_paths_keep_their_original_ownership_boundary(self):
        adapter, h, scene, original = self.fixture("RecoverReleasedSkewer", already_checked=True)
        phases, _ = adapter.plan("RecoverReleasedSkewer", scene, h)
        self.assertIs(next(p for p in phases if p.get("kind") == "steps"), original)
        adapter, h, scene, original = self.fixture("PlaceBottomCracker", material=True)
        phases, binding = adapter.plan("PlaceBottomCracker", scene, h)
        self.assertEqual(phases, [original])
        self.assertNotIn("held_segment_gateway", binding)
        self.assertNotIn("_smores_payload_adapter", h.__dict__)


if __name__ == "__main__":
    unittest.main()
