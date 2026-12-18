"""Small state-recording checks; no physics stepping or rendering."""

from pathlib import Path
import gzip
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.runtime.episode_runtime import Recorder, apply_state, iter_states, load_recording

XML = """
<mujoco>
  <asset>
    <texture name="checker" type="2d" builtin="checker" width="2" height="2"/>
    <material name="base" texture="checker" rgba=".2 .3 .4 1"/>
    <material name="other" rgba=".7 .6 .5 1"/>
    <mesh name="mesh_a" vertex="0 0 0  .1 0 0  0 .1 0  0 0 .1"/>
    <mesh name="mesh_b" vertex="0 0 0  .2 0 0  0 .1 0  0 0 .1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3"/>
    <body name="item" pos="0 0 .5">
      <freejoint/>
      <geom name="item_geom" type="sphere" size=".05" material="base"/>
      <site name="marker" size=".01"/>
      <camera name="follow" pos="0 0 .1"/>
    </body>
    <body pos=".5 0 .5">
      <joint name="slider" type="slide"/>
      <geom type="box" size=".02 .02 .02"/>
    </body>
    <body name="target" mocap="true" pos="0 0 1">
      <geom name="mesh_geom" type="mesh" mesh="mesh_a"/>
    </body>
  </worldbody>
  <equality><joint joint1="slider"/></equality>
  <actuator><general joint="slider" dyntype="filter" dynprm=".1"/></actuator>
</mujoco>
"""

DATA_FIELDS = ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "eq_active")
VISUAL_FIELDS = (
    "geom_rgba",
    "geom_matid",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_sameframe",
    "geom_dataid",
    "geom_type",
    "geom_group",
    "mat_rgba",
    "mat_texid",
    "site_rgba",
    "site_size",
)


class RecordingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)

    def recorder(self, **kwargs):
        recorder = Recorder(self.out, self.model, **kwargs)
        self.addCleanup(recorder.close)
        return recorder

    def test_evaluation_record_uses_effective_engine_rules(self):
        from cooke.tasks.sandwich.state import StateEngine

        engine = object.__new__(StateEngine)
        engine.profile = dict(bread="brown", toast="light")
        engine.recipe, engine.sauce_cfg = dict(dwell_s=0.3), dict(min_beads=3)
        engine.served_cfg, engine.preference_enabled = dict(robot_says_done=False), False
        effective = engine.specification()
        self.recorder(evaluation=effective)
        saved = json.loads((self.out / "evaluation.json").read_text())
        self.assertEqual(saved["score_version"], "v8")
        self.assertFalse(saved["preference_enabled"])
        self.assertFalse(saved["served"]["robot_says_done"])
        self.assertIn("atomics.yaml", saved["task_documents"])
        self.assertTrue(saved["goal_predicates"])
        self.assertTrue(saved["rule_sources"])
        engine.served_cfg["robot_says_done"] = True
        self.assertNotEqual(engine.specification()["definition_sha256"], saved["definition_sha256"])
        self.assertFalse(effective["served"]["robot_says_done"])

    def test_sampling_keeps_actual_times_and_ignores_duplicate_force(self):
        recorder = self.recorder(flush_seconds=500)
        recorder.save_model()
        for stamp in (0.037, 0.059, 0.141, 0.172, 0.248):
            self.data.time = stamp
            recorder.state(self.data)
            recorder.state(self.data)
        recorder.state(self.data, force=True)
        self.data.time = 0.270
        recorder.state(self.data, force=True)
        recorder.state(self.data, force=True)
        recorder.close()

        rows = list(iter_states(self.out))
        np.testing.assert_array_equal([row["time"] for row in rows], [0.037, 0.141, 0.248, 0.270])

    def test_chunks_and_wall_flush_are_readable_before_close(self):
        with patch("cooke.runtime.episode_runtime.time.monotonic", return_value=0.0) as clock:
            recorder = self.recorder(chunk_frames=2, flush_seconds=5)
            recorder.save_model()
            for stamp in (1.234, 1.340):
                self.data.time = stamp
                recorder.state(self.data)
            rows = list(iter_states(self.out))
            self.assertEqual(len(rows), 2)
            _, _, _, metadata = load_recording(self.out)
            self.assertEqual(metadata["time_origin_s"], 1.234)
            self.assertEqual(rows[0]["time"] - metadata["time_origin_s"], 0.0)
            self.assertEqual(len(list((self.out / "states").glob("*.npz"))), 1)

            self.data.time = 1.444
            recorder.state(self.data)
            self.assertEqual(len(list(iter_states(self.out))), 2)
            clock.return_value = 6.0
            recorder.state(self.data)
            self.assertEqual(len(list((self.out / "states").glob("*.npz"))), 2)
            self.assertFalse(recorder.closed)

            (self.out / "states" / "999999.npz.tmp").write_bytes(b"unfinished chunk")
            (self.out / "states" / "manifest.json.tmp").write_text("{")
            np.testing.assert_array_equal([row["time"] for row in iter_states(self.out)], [1.234, 1.340, 1.444])
            recorder.close()

    def test_events_flush_while_physics_is_paused(self):
        import threading
        import zlib

        recorder = self.recorder(flush_seconds=0.02)
        flushed = threading.Event()
        original = recorder.file.flush

        def flush():
            original()
            flushed.set()

        with patch.object(recorder.file, "flush", side_effect=flush):
            recorder.event("decision", 1.0, actor_id="human", command="wait")
            recorder.save_model()
            self.assertTrue(flushed.wait(5), "Event writer did not flush during a frozen simulation")
            content = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(
                (self.out / "interfaces.jsonl.gz").read_bytes()
            )
            self.assertEqual(json.loads(content)["event_type"], "decision")
            self.assertFalse(recorder.closed)
            self.assertEqual(recorder.state_meta["frames"], 0)
        recorder.close()
        with gzip.open(self.out / "interfaces.jsonl.gz", "rt") as stream:
            self.assertEqual(len(list(stream)), 1)

    def test_binary_models_preserve_the_actual_scene(self):
        self.model.geom_size[0] = (0.11, 0.12, 0.13)
        self.model.geom_rgba[0] = (0.6, 0.2, 0.8, 0.4)
        render_model = mujoco.MjModel.from_xml_string(
            XML.replace("</worldbody>", '<geom name="avatar" type="sphere" size=".3"/></worldbody>')
        )
        render_model.geom("avatar").rgba[:] = (0.1, 0.9, 0.2, 1)
        recorder = self.recorder()
        recorder.save_model(render_model)
        recorder.close()
        self.model.geom_size[0] = (0.9, 0.9, 0.9)

        physics, data, render, metadata = load_recording(self.out)
        self.assertTrue((self.out / "states" / "physics.mjb").is_file())
        self.assertTrue((self.out / "states" / "render.mjb").is_file())
        np.testing.assert_array_equal(physics.geom_size[0], (0.11, 0.12, 0.13))
        np.testing.assert_allclose(physics.geom_rgba[0], (0.6, 0.2, 0.8, 0.4))
        self.assertEqual(data.qpos.shape, self.data.qpos.shape)
        self.assertEqual(render.ngeom, physics.ngeom + 1)
        np.testing.assert_allclose(render.geom("avatar").rgba, (0.1, 0.9, 0.2, 1))
        self.assertIsInstance(metadata, dict)

    def test_data_and_sparse_visuals_round_trip_across_chunks(self):
        recorder = self.recorder(chunk_frames=2, flush_seconds=500)
        recorder.save_model()
        expected = []

        def record(stamp):
            self.data.time = stamp
            expected.append(
                (
                    {name: getattr(self.data, name).copy() for name in DATA_FIELDS},
                    {name: getattr(self.model, name).copy() for name in VISUAL_FIELDS},
                )
            )
            recorder.state(self.data)

        record(0.0)
        self.data.qpos[:3] = (0.2, 0.3, 0.4)
        self.data.qpos[-1] = 0.6
        self.data.qvel[:] = np.arange(self.model.nv) * 0.1
        self.data.ctrl[:] = 0.7
        self.data.act[:] = 0.8
        self.data.mocap_pos[:] = (0.4, 0.5, 0.6)
        self.data.mocap_quat[:] = (0, 0, 0, 1)
        self.data.eq_active[:] = 0
        self.model.geom_rgba[0] = (0.8, 0.7, 0.6, 0.5)
        self.model.geom_matid[0] = 1
        self.model.geom_pos[0] = (0.1, 0.2, 0.3)
        self.model.geom_quat[0] = (0, 0, 0, 1)
        self.model.geom_size[0] = (0.06, 0.07, 0.08)
        self.model.geom_sameframe[0] = 0
        self.model.geom_dataid[self.model.geom("mesh_geom").id] = 1
        self.model.geom_type[0] = mujoco.mjtGeom.mjGEOM_ELLIPSOID
        self.model.geom_group[0] = 2
        self.model.mat_rgba[0] = (0.9, 0.8, 0.7, 0.6)
        self.model.mat_texid[0] = -1
        self.model.site_rgba[0] = (0.5, 0.4, 0.3, 0.2)
        self.model.site_size[0] = (0.03, 0.04, 0.05)
        record(0.1)
        self.data.qpos[0] = 0.9
        record(0.2)
        recorder.close()

        rows = list(iter_states(self.out))
        self.assertEqual(len(rows), 3)
        for index in (0, 2):
            self.assertEqual(set(rows[index]["visuals"]), set(VISUAL_FIELDS))
            for name in VISUAL_FIELDS:
                indices, values = rows[index]["visuals"][name]
                np.testing.assert_array_equal(indices, np.arange(expected[index][1][name].size))
                np.testing.assert_array_equal(values, expected[index][1][name].ravel())
        for name in VISUAL_FIELDS:
            before, after = expected[0][1][name].ravel(), expected[1][1][name].ravel()
            indices, values = rows[1]["visuals"][name]
            np.testing.assert_array_equal(indices, np.flatnonzero(before != after))
            np.testing.assert_array_equal(values, after[indices])

        model, data, _, _ = load_recording(self.out)
        for row, (data_values, visual_values) in zip(rows, expected):
            apply_state(model, data, row)
            self.assertEqual(data.time, row["time"])
            for name, value in data_values.items():
                np.testing.assert_array_equal(getattr(data, name), value, err_msg=name)
            for name, value in visual_values.items():
                np.testing.assert_array_equal(getattr(model, name), value, err_msg=name)
            np.testing.assert_allclose(data.xpos[model.body("item").id], data.qpos[:3])
            np.testing.assert_allclose(data.cam_xpos[model.camera("follow").id], data.qpos[:3] + (0, 0, 0.1))

    def test_activity_intervals_separate_work_wait_recovery_and_unknown(self):
        from cooke.human.human_skills import HumanTaskExecutor

        recorder = self.recorder()
        skills = object.__new__(HumanTaskExecutor)
        h = skills.human = SimpleNamespace(
            state="idle", phase_name="", frames=[], queue=[], attached={}, blocked_reason=None
        )
        skills.current = skills.pnp_replay = skills.pending_pnp_fallback = None

        def record(stamp):
            recorder.activity("0", stamp, **skills.activity())

        record(0.5)
        recorder.activity("1", 0.5, "wait", wait_reason="no_running_task")
        skills.current = dict(task="SqueezeSauce_ketchup", execution_id="exec", info={})
        h.state, h.phase_name, h.frames = "moving", "tip to squeeze", [1]
        record(1.0)
        h.state, h.phase_name, h.frames = "idle", "squeeze", []
        h.queue = [dict(kind="hold", activity="active_work")]
        record(1.4)
        h.phase_name = "wait outside shared placement area"
        h.queue = [dict(kind="hold", activity="wait", wait_reason="placement_admission")]
        record(1.6)
        skills.current["info"]["recovery"] = True
        h.state, h.phase_name, h.frames = "moving", "cleanup", [1]
        record(2.6)
        h.state, h.phase_name, h.frames = "idle", "recovery wait", []
        record(3.0)
        h.phase_name, h.queue = "unlabelled hold", [dict(kind="hold")]
        record(3.5)
        h.blocked_reason = "motion stopped"
        record(4.0)
        with patch("time.time", return_value=10000.0):
            record(4.0)
        recorder.close(4.2)

        summary = json.loads((self.out / "activity.json").read_text())["actors"]
        first = summary["0"]
        self.assertAlmostEqual(first["active_work_s"], 0.6)
        self.assertAlmostEqual(first["recovery_s"], 0.4)
        self.assertAlmostEqual(first["active_s"], 1.0)
        self.assertAlmostEqual(first["wait_s"], 2.2)
        self.assertAlmostEqual(first["unknown_s"], 0.5)
        self.assertAlmostEqual(first["completion_elapsed_s"], 3.7)
        self.assertFalse(first["activity_verified"])
        self.assertAlmostEqual(summary["1"]["wait_s"], 3.7)
        with gzip.open(self.out / "interfaces.jsonl.gz", "rt") as stream:
            rows = [json.loads(line) for line in stream]
        spans = [r["payload"] for r in rows if r["event_type"] == "human_activity" and r["actor_id"] == "0"]
        for left, right in zip(spans, spans[1:]):
            self.assertEqual(left["ended_s"], right["started_s"])
        self.assertEqual(spans[-1]["ended_s"], 4.2)
        self.assertTrue(any(row["category"] == "wait" and row["recovery"] for row in spans))

    def test_pnp_phases_count_manipulation_and_keep_settling_as_wait(self):
        from cooke.human.human_skills import HumanTaskExecutor

        recorder = self.recorder()
        skills = object.__new__(HumanTaskExecutor)
        skills.human = SimpleNamespace(phase_name="ended skill", blocked_reason=None, attached={})
        skills.current = dict(task="ToastBread_brown", info=dict(recovery=True))
        skills.pending_pnp_fallback = None
        phases = [
            ("initial", 0.01),
            ("step", 0.50),
            ("raise", 1.148),
            ("clearance", 0.836),
            ("preshape", 0.392),
            ("preshape_terminal", 0.10),
            ("grasp", 0.40),
            ("palm_align", 0.20),
            ("capture", 0.20),
            ("close", 0.25),
            ("lift", 0.612),
            ("transport", 1.20),
            ("lower", 0.61),
            ("hold", 0.50),
            ("release_retreat", 0.80),
            ("release_open", 0.40),
            ("release_free", 1.004),
        ]
        replay = skills.pnp_replay = SimpleNamespace(
            external_physics=True, phases=[p for p, _ in phases], index=0, paused=False
        )
        stamp = 0.0
        for index, (phase, duration) in enumerate(phases):
            replay.index = index
            evidence = skills.activity()
            self.assertEqual(evidence["phase"], phase)
            recorder.activity("0", stamp, **evidence)
            stamp += duration
        recorder.close(stamp)
        actor = recorder.activity_summary()["actors"]["0"]
        self.assertAlmostEqual(actor["recovery_s"], 8.148)
        self.assertAlmostEqual(actor["wait_s"], 1.014)
        self.assertEqual(actor["unknown_s"], 0)
        self.assertTrue(actor["activity_verified"])

        replay.phases = ["capture_approach"]
        replay.index = 0
        self.assertEqual(skills.activity()["category"], "active_work")
        replay.paused = True
        self.assertEqual(skills.activity()["category"], "wait")
        replay.paused = False
        replay.phases = ["unrecognized_phase"]
        self.assertEqual(skills.activity()["category"], "unknown")

    def test_withdrawal_subtotals_exclude_wait_and_do_not_add_work_twice(self):
        recorder = self.recorder()
        recorder.activity("0", 0.0, "active_work", phase="shared_space_retreat")
        recorder.activity("0", 1.0, "wait", phase="shared_space_retreat")
        recorder.activity("0", 3.0, "active_work", phase="shared_space_return")
        recorder.activity("0", 4.0, "active_work", recovery=True, phase="motion_connection")
        recorder.activity("0", 6.0, "wait", recovery=True, phase="motion_connection")
        recorder.close(7.0)
        actor = recorder.activity_summary()["actors"]["0"]
        self.assertEqual(actor["withdrawal_s"], 1.0)
        self.assertEqual(actor["return_s"], 1.0)
        self.assertEqual(actor["connection_s"], 2.0)
        self.assertEqual(actor["active_s"], 4.0)
        self.assertEqual(actor["wait_s"], 3.0)
        self.assertEqual(actor["phases"]["shared_space_retreat"]["wait_s"], 2.0)


if __name__ == "__main__":
    unittest.main()
