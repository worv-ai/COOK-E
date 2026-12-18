"""Counterexamples for sequential native-solver and real capture boundaries."""
from types import SimpleNamespace as NS
import unittest
import mujoco
import numpy as np

from cooke.human.human_skills import SkillError
from cooke.tasks.smores.recovery_segments import command_sequence, preview_authored_segment, checked_steps
from cooke.human.human_obstruction_recovery import CollisionBox
from cooke.human.human_skills import pick_steps


class SegmentBoundaries(unittest.TestCase):
    def pickup(self, forced_side):
        human = NS(force_side=forced_side, frame=NS(point=lambda point: point),
                   natural=NS(side_for=lambda *args: "r", classify=lambda *args: None),
                   objects_h=lambda: {})
        phase = pick_steps("piece", lambda: np.zeros(3), "ordinary pickup")[0]
        def preview(step, *, prepare=None):
            saved = human.force_side
            human.force_side = None
            try:
                if prepare:
                    prepare(human)
                return step(human)
            finally:
                human.force_side = saved
        human.preview_reach = preview
        return human, phase["steps"]

    def test_authored_hand_survives_scratch_reset_and_pickup_closure_cache(self):
        old, old_steps = self.pickup("l")
        self.assertEqual(set(old.preview_reach(lambda h: old_steps[0](h))), {"r"})
        self.assertEqual(old.force_side, "l")
        self.assertEqual(set(old_steps[-1](old)), {"r"})
        current, steps = self.pickup("l")
        self.assertEqual(set(preview_authored_segment(current, lambda h: steps[0](h))), {"l"})
        self.assertEqual(current.force_side, "l")
        current.force_side = None
        self.assertEqual(set(steps[-1](current)), {"l"})

    def test_unforced_pickup_keeps_ordinary_natural_hand_selection(self):
        human, steps = self.pickup(None)
        self.assertEqual(set(preview_authored_segment(human, lambda h: steps[0](h))), {"r"})
        self.assertIsNone(human.force_side)
        self.assertEqual(set(steps[-1](human)), {"r"})

    def human(self, *, rollback=False, capture=False):
        body = NS(state=np.array([0.]))
        body.joints = lambda: body.state.copy()
        human = NS(body=body, objects_h=lambda: {}, actual_world_position=99., calls=[])
        def move(target, objects):
            human.calls.append((float(body.state[0]), target))
            frames = [np.array([float(target)])]
            if not rollback:
                body.state = frames[-1].copy()
            return frames, [(0, "attach", "l", "piece")] if capture else [], "accepted"
        human._move = move
        return human

    def test_relative_second_command_uses_first_solver_endpoint(self):
        human = self.human()
        commands = [lambda h: float(h.body.joints()[0])+1., lambda h: float(h.body.joints()[0])+2.]
        rows = list(command_sequence(human, commands))
        self.assertEqual(human.calls, [(0., 1.), (1., 3.)])
        np.testing.assert_array_equal(rows[1][0], rows[0][1][-1])
        self.assertEqual(human.actual_world_position, 99.)

    def test_solver_rollback_cannot_certify_independent_start_commands_as_one_route(self):
        with self.assertRaisesRegex(SkillError, "retain private solver endpoint"):
            list(command_sequence(self.human(rollback=True), [lambda h: 1., lambda h: 2.]))

    def test_future_move_waits_for_actual_capture_not_predicted_grasp(self):
        human = self.human(capture=True)
        with self.assertRaisesRegex(SkillError, "actual capture/release"):
            list(command_sequence(human, [lambda h: 1., lambda h: 2.]))
        self.assertEqual(len(human.calls), 1)
        self.assertEqual(len(list(command_sequence(self.human(capture=True), [lambda h: 1.]))), 1)

    def test_native_opening_release_stops_obsolete_payload_path_but_not_held_path_checks(self):
        for release_frame in (0, 1, None):
            with self.subTest(release_frame=release_frame):
                model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
                  <geom name="floor" type="box" pos="0 0 -.01" size=".2 .2 .01"/>
                  <body name="wrist"><joint name="wrist_z" type="slide" axis="0 0 1"/>
                    <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>
                  <body name="piece" pos="0 0 .02"><freejoint/>
                    <geom name="food" type="box" size=".01 .01 .002" mass=".01"/></body>
                  </worldbody></mujoco>''')
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                body = NS(names=["wrist_z"], state=np.zeros(1))
                body.joints = lambda: body.state.copy()
                h = NS(model=model, data=data, body=body, natural=NS(pending=None), force_side=None,
                    attached={"piece": ("l", np.array([0., 0., .02]), np.eye(3))},
                    hand_body={"l": model.body("wrist").id}, objects_h=lambda: {},
                    frame_interval=lambda *args: .04)
                events = [] if release_frame is None else [(release_frame, "release", "l", "piece")]
                def move(*args):
                    body.state = np.array([-.05])
                    return [body.state.copy()], events, "accepted"
                h._move = move
                def preview(step, *, prepare=None):
                    saved = body.state.copy()
                    try:
                        if prepare:
                            prepare(h)
                        step(h)
                        return True
                    except SkillError:
                        return False
                    finally:
                        body.state = saved
                h.preview_reach = preview
                rt = NS(model=model, data=data, materials={},
                    body=lambda name: model.body(name).id,
                    pos=lambda name: data.xpos[model.body(name).id].copy(),
                    claims=NS(history=[]), heat=NS(snapshot=lambda: {}), sessions=NS(state={}), events=[])
                floor = CollisionBox(np.array([0., 0., -.01]), np.array([.2, .2, .01]), np.eye(3), 0, "floor")
                own = model.geom("food").id
                def transformed(name, pos, rotation):
                    return [CollisionBox(pos, np.array([.01, .01, .002]), rotation, own, name)]
                adapter = NS(runtime=rt, human=h, actor="0", binding={},
                    skills=NS(rotation=lambda name: np.eye(3), call=lambda fn: dict(kind="call", fn=fn)),
                    payload=lambda name: [name], geoms=lambda name: [own], world_boxes=lambda names: [floor],
                    transformed=transformed, boxes=lambda name: transformed(name, rt.pos(name), np.eye(3)))
                from cooke.tasks.smores.recovery_geometry import check_held_clip
                adapter._geom_owners = {own: "piece"}
                if release_frame == 0:
                    check_held_clip(adapter, [np.array([-.05])], None, events)
                else:
                    with self.assertRaises(SkillError):
                        check_held_clip(adapter, [np.array([-.05])], None, events)
                phases = checked_steps(adapter, [dict(kind="steps", name="open hand", steps=[lambda h: {}])],
                    original_task="ParkHeldMaterial", original_item="piece")
                before = data.qpos.copy()
                if release_frame == 0:
                    phases[0]["fn"](h)
                    self.assertTrue(adapter.binding["segment_previews"][-1]["ok"])
                    self.assertEqual(adapter.binding["segment_previews"][-1]["command_transitions"][0]["native_events"], events)
                    self.assertIn("piece", h.attached)
                    self.assertFalse(rt.events)
                    for changed in ([], [(1, "release", "l", "piece")], [(0, "release", "r", "piece")]):
                        with self.assertRaisesRegex(SkillError, "schedule changed"):
                            phases[1]["on_planned_events"](h, [np.array([-.05])], changed)
                    phases[1]["on_planned_events"](h, [np.array([-.05])], events)
                else:
                    with self.assertRaisesRegex(SkillError, "refused"):
                        phases[0]["fn"](h)
                np.testing.assert_array_equal(data.qpos, before)


if __name__ == "__main__":
    unittest.main()
