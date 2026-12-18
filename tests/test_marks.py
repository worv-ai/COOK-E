"""Optional visual instance binding leaves automatic selection intact."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from cooke.human.object_marks import ObjectMarks
from cooke.human.human_agent import HumanAgent
from cooke.human import human_policy as hp
from cooke.tasks.sandwich import skills as sk


def answer(command):
    return dict(
        assessment="current state",
        partner_work=[],
        intent="chosen action",
        goal_complete=False,
        partner_message=None,
        command=command,
    )


class ObjectMarksTest(unittest.TestCase):
    def test_current_visible_eligible_selection_and_old_commands(self):
        task = "PlaceCheese_swiss"
        command = dict(type="start_task", task_id=task, duration_s=None)
        hp.validate(answer(command.copy()), "candidates", [task], [task])
        inspection = dict(
            task_id=task,
            objects=[dict(target_mark=4, eligible=True), dict(target_mark=5, eligible=False, reason="held by robot")],
        )
        for mark, valid in [(4, True), (5, False), (99, False), (True, False)]:
            response = answer(dict(command, target_mark=mark))
            if valid:
                hp.validate(response, "candidates", [task], [task], inspection=inspection)
            else:
                with self.assertRaises(ValueError):
                    hp.validate(response, "candidates", [task], [task], inspection=inspection)
        with self.assertRaises(ValueError):
            hp.validate(answer(dict(command, target_mark=4)), "candidates", [task], [task])
        inspect = answer(dict(type="inspect", task_id=task, duration_s=None))
        hp.validate(inspect, "candidates", [task], [], inspection_available=True)
        with self.assertRaises(ValueError):
            hp.validate(inspect, "candidates", [task], [])

    def test_binding_auto_and_explicit_and_start_revalidation(self):
        task = "PlaceCheese_swiss"
        executor = NS(tasks={task: "cheese"}, current=None, running=lambda: False, start=Mock(return_value=None))
        policy = Mock()
        agent = HumanAgent(executor, {}, policy=policy)
        obs = dict(available_skill_definitions={task: dict(item="default")})
        policy.decide.return_value = answer(dict(type="start_task", task_id=task))
        self.assertEqual(agent.decide(obs, [])["command"]["binding"], "default")
        agent.object_marks = NS(target=lambda n: "chosen")
        agent.inspection = dict(task_id=task)
        policy.decide.return_value = answer(dict(type="start_task", task_id=task, target_mark=4))
        command = agent.decide(obs, [])["command"]
        self.assertEqual(command["binding"], "chosen")

        def start(task, item, *, start_check):
            return start_check(task, dict(item=item))

        executor.start.side_effect = start
        with patch.object(agent, "_start_check", return_value="held by partner"):
            self.assertEqual(agent.start(command), "held by partner")
        with patch.object(agent, "_start_check", return_value=None):
            self.assertIsNone(agent.start(command))
        self.assertEqual(executor.start.call_args.args, (task, "chosen"))

    def test_existing_motion_must_honour_bound_target(self):
        with (
            patch.object(sk, "skill_contract", return_value=NS(motion="test")),
            patch.dict(sk.MOTION_BUILDERS, test=lambda *args: ([], dict(item="different"))),
        ):
            self.assertEqual(sk.plan("task", None, None)[1]["item"], "different")
            with self.assertRaisesRegex(sk.SkillError, "cannot bind"):
                sk.plan("task", None, None, "chosen")

    def test_multiple_status_badges_and_segmentation(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="food"><geom type="sphere" size=".04"/></body>
          <body name="bottle"><geom type="sphere" size=".04"/></body>
        </worldbody></mujoco>""")
        scene = NS(
            items={"food": {}, "bottle": {}},
            model=model,
            body=lambda n: model.body(n).id,
            actor_label="person",
            board="board",
            plate="plate",
            reserved_items={"food"},
            engine=NS(
                state=dict(holders={"food": ("robot", "left")}, sandwich=dict(stack=["food"])),
                assembly=lambda _: dict(stack=["food"]),
            ),
        )
        marks = ObjectMarks(scene, model)
        marks.begin(scene)
        number = marks.names.index("food") + 1
        self.assertEqual(marks.rows[number]["status"], ["partner_held", "reserved", "assembled"])
        seg = np.full((80, 120, 2), -1, dtype=int)
        seg[30:50, 40:60, 0] = model.body("food").geomadr
        seg[30:50, 40:60, 1] = int(mujoco.mjtObj.mjOBJ_GEOM)
        renderer = NS(enable_segmentation_rendering=Mock(), disable_segmentation_rendering=Mock(), render=lambda: seg)
        rgb = np.zeros((80, 120, 3), np.uint8)
        first = marks.annotate(renderer, rgb, "head")
        marks.annotate(renderer, rgb, "wrist")
        self.assertTrue(first.any())
        self.assertEqual(marks.target(number), "food")
        self.assertEqual(marks.rows[number]["views"], ["head", "wrist"])
        with self.assertRaises(ValueError):
            marks.target(marks.names.index("bottle") + 1)
        renderer.disable_segmentation_rendering.assert_called()
        marks.begin(scene)
        with self.assertRaises(ValueError):
            marks.target(number)
