"""Meaningful communication/recovery checks on the actual common policy/executor interfaces."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run.smores.run import Episode  # noqa: F401
from cooke.human.human_policy import QwenHuman
from cooke.tasks.smores.adapter import SmoresTaskExecutor
from cooke.tasks.smores.adapter import SmoresAdapter
from cooke.human.human_skills import HumanTaskExecutor


class HarnessContracts(unittest.TestCase):
    def test_render_overlay_preserves_named_physics_beyond_state_dimensions(self):
        import mujoco
        from scripts.run.smores.replay import verify_render_model

        xml = """<mujoco><worldbody><body name="payload">
          <joint name="hinge" type="hinge"/>
          <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
          <geom name="collision" type="box" size=".1 .1 .1"/>
          <geom type="sphere" size=".02" pos="0 0 .2"/>{visual}
          </body></worldbody><actuator><position name="drive" joint="hinge" kp="10"/></actuator></mujoco>"""
        physics = mujoco.MjModel.from_xml_string(xml.format(visual=""))
        render = mujoco.MjModel.from_xml_string(
            xml.format(
                visual='<geom name="avatar_visual" type="sphere" size=".01" contype="0" conaffinity="0" mass="0"/>'
            )
        )
        self.assertTrue(verify_render_model(physics, render)["passed"])
        render.geom("collision").size[0] = 0.2
        self.assertEqual(physics.nq, render.nq)
        with self.assertRaisesRegex(RuntimeError, "collision geometry"):
            verify_render_model(physics, render)

    def test_horizontal_task_stance_retains_shared_pelvis_height(self):
        import numpy as np
        from cooke.tasks.smores.roast_skills import MarshSkills

        human = NS(natural=NS(home=np.array([0.1, 0.2, 0.0, 0.91])))
        stance = MarshSkills.stance_beside_home(human, 0.15)
        np.testing.assert_allclose(stance, [0.1, 0.35, 0.0, 0.91])

    def test_partner_rod_end_survives_assembly_and_dry_candidate_queries(self):
        import numpy as np

        adapter = object.__new__(SmoresAdapter)
        rod = "robot_skewer_01"
        seen = []

        class Skills:
            grip_site = {rod: "grasp_tip"}
            paddle_shift = 0.0

            def site(self, name):
                return name

            def rotation(self, name):
                return np.eye(3)

            def plan(self, task, item, info):
                seen.append(self.grip_site[rod])
                self.grip_site[rod] = "grasp"
                return []

        adapter.skills = Skills()
        adapter.runtime = NS(items={"R01": {"skewer": rod}})
        adapter.rules = NS(
            binding=lambda *args, **kwargs: dict(item="R01"),
            ground_task=lambda *args: NS(resources=[], pre=[], success=[], duration=1),
        )
        scene = NS(actor_label="0", reserved_items=(), occupied_resources=(), commit_plan=False)
        human = NS(items=[rod], grab_points={})
        adapter.plan("AssembleSkewer", scene, human)
        adapter.plan("DiscardSkewer", scene, human)
        self.assertEqual(seen, ["grasp_tip", "grasp_tip"])
        self.assertEqual(adapter.skills.grip_site[rod], "grasp_tip")

    def test_robot_question_reaches_real_shared_human_input_and_reply(self):
        for talk in (True, False):
            with tempfile.TemporaryDirectory() as folder:
                heard = []

                def client(body):
                    heard.append(body["user_text"])
                    return dict(
                        answer_text=json.dumps(
                            dict(
                                goal_complete=False,
                                assessment="busy",
                                partner_work=[],
                                intent="continue the current skill",
                                partner_message="I am busy with the loaded rod." if talk else None,
                                command=dict(type="continue", task_id="PlaceOnRack", duration_s=None),
                            )
                        )
                    )

                policy = QwenHuman(
                    Path(folder),
                    "candidates",
                    {"PlaceOnRack": "place a loaded rod"},
                    "Make four s'mores",
                    None,
                    "fake",
                    client=client,
                )
                policy.dialogue_enabled = talk
                observation = dict(
                    sim_time_s=2.0,
                    running_skill="PlaceOnRack",
                    human_paused=False,
                    human_engine=dict(available_tasks=[]),
                    partner_messages=[dict(t=2.0, text="Can you prepare a shared base?")] if talk else [],
                )
                response = policy.decide(observation, [])
                self.assertFalse(response["error"])
                (
                    self.assertIn("Can you prepare a shared base?", heard[0])
                    if talk
                    else self.assertNotIn("Can you prepare a shared base?", heard[0])
                )
                self.assertEqual(response["partner_message"], "I am busy with the loaded rod." if talk else None)

    def test_held_block_preserves_active_task_and_claims(self):
        executor = object.__new__(SmoresTaskExecutor)
        current = dict(task="RemoveFromRack", info=dict(item="R01"), t_start=1.0)
        executor.current = current
        executor.data = NS(time=2.0)
        aborted = []
        actor = dict(current=current)
        executor.adapter = NS(
            motion=NS(execution_now=lambda now: now), actor=actor, runtime=NS(abort=lambda *args: aborted.append(args))
        )
        row = dict(ok=False, needs_recovery=True, holding=["robot_skewer_01"], result="native reach failed")
        with patch.object(HumanTaskExecutor, "update", return_value=row):
            self.assertIs(executor.update({}, 0.01), row)
        self.assertIs(executor.current, current)
        self.assertIs(actor["current"], current)
        self.assertFalse(aborted)


if __name__ == "__main__":
    unittest.main()
