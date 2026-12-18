"""physics_guard: the first physics failure (MuJoCo bad-state warning or clock rewind) stops the episode at its last
valid state with the real cause on record, and every scorer treats such a run as invalid (evaluation/validity.py).

Seen in Sandwich runs: "Nan, Inf or huge value in QACC at DOF 271", MuJoCo reset the state, and the
run then ended on the recorder's unrelated "Overlapping applied-control intervals" (stop infra_error_harness).
"""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.runtime import physics_guard as pg  # noqa: E402
from cooke.evaluation import validity  # noqa: E402

XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="arm" pos="1 0 0.5">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0.3 0 0" mass="0.1"/>
    </body>
    <body name="box" pos="0 0 0.5">
      <freejoint name="box_free"/>
      <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
    </body>
  </worldbody>
  <actuator><position name="hinge_act" joint="hinge" kp="10"/></actuator>
</mujoco>
"""


def world(steps=50):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    guard = pg.PhysicsGuard(model, data, time_origin_s=0.02)
    guard.step(steps)
    return model, data, guard


class DetectorTest(unittest.TestCase):
    def fail_with(self, poke):
        model, data, guard = world()
        poke(model, data)
        qpos, qvel, time = data.qpos.copy(), data.qvel.copy(), float(data.time)
        with self.assertRaises(pg.PhysicsFailure) as caught:
            guard.step(5)
        record = caught.exception.record
        self.assertTrue(record["restored"])
        self.assertEqual(float(data.time), time)
        np.testing.assert_array_equal(data.qpos, qpos)
        np.testing.assert_array_equal(data.qvel, qvel)
        self.assertEqual(record["stop"], "infra_error_physics")
        self.assertTrue(record["invalid"])
        self.assertAlmostEqual(record["sim_time_s"], time, places=6)
        self.assertAlmostEqual(record["episode_time_s"], time - 0.02, places=6)
        return model, data, guard, record

    def test_bad_qacc_names_the_dof_joint_and_body(self):
        def poke(model, data):
            data.qfrc_applied[model.jnt_dofadr[model.joint("box_free").id] + 2] = 1e300

        model, data, guard, record = self.fail_with(poke)
        self.assertEqual(record["kind"], "BADQACC")
        dof = record["dof"]
        self.assertTrue(model.jnt_dofadr[model.joint("box_free").id] <= dof < model.nv)
        self.assertEqual(record["joint"], "box_free")
        self.assertEqual(record["body"], "box")
        self.assertGreaterEqual(record["warnings"]["BADQACC"], 1)
        self.assertLess(record["reset_to_s"], record["sim_time_s"])
        self.assertIn("MuJoCo BADQACC", record["message"])
        self.assertIn(f"DOF {dof}", record["message"])
        self.assertIn("joint box_free, body box", record["message"])

    def test_bad_qvel(self):
        def poke(model, data):
            data.qvel[model.jnt_dofadr[model.joint("box_free").id] + 4] = np.nan

        _, _, _, record = self.fail_with(poke)
        self.assertEqual(record["kind"], "BADQVEL")
        self.assertEqual((record["joint"], record["body"]), ("box_free", "box"))

    def test_bad_qpos_uses_the_qpos_index(self):
        def poke(model, data):
            data.qpos[model.jnt_qposadr[model.joint("box_free").id] + 1] = np.inf

        _, _, _, record = self.fail_with(poke)
        self.assertEqual(record["kind"], "BADQPOS")
        self.assertEqual(record["index_kind"], "qpos index")
        self.assertIsNone(record["dof"])
        self.assertEqual((record["joint"], record["body"]), ("box_free", "box"))

    def test_bad_ctrl_names_the_actuator(self):
        def poke(model, data):
            data.ctrl[0] = np.nan

        _, _, _, record = self.fail_with(poke)
        self.assertEqual(record["kind"], "BADCTRL")
        self.assertEqual(record["actuator"], "hinge_act")

    def test_clock_rewind_without_a_warning(self):
        model, data, guard = world()
        data.time = 0.01
        with self.assertRaises(pg.PhysicsFailure) as caught:
            guard.step()
        record = caught.exception.record
        self.assertEqual(record["kind"], "TIME_REWIND")
        self.assertIsNone(record["index"])
        self.assertIn("clock moved backwards", record["message"])

    def test_check_after_an_outside_step(self):
        model, data, guard = world()
        data.qvel[0] = np.nan
        mujoco.mj_step(model, data)
        with self.assertRaises(pg.PhysicsFailure) as caught:
            guard.check()
        self.assertFalse(caught.exception.record["restored"])

    def test_the_failure_is_sticky_and_not_an_exception(self):
        model, data, guard = world()
        data.qvel[0] = np.nan
        try:
            guard.step()
        except Exception:  # noqa: BLE001  a skill's broad handler must not swallow it
            self.fail("PhysicsFailure was caught by except Exception")
        except pg.PhysicsFailure:
            pass
        with self.assertRaises(pg.PhysicsFailure):
            guard.step()

    def test_the_record_is_written_and_printed(self):
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        with tempfile.TemporaryDirectory() as out:
            guard = pg.PhysicsGuard(model, data, out=out)
            data.qvel[0] = np.nan
            with self.assertRaises(pg.PhysicsFailure):
                guard.step()
            saved = json.loads((Path(out) / "physics_failure.json").read_text())
        self.assertEqual(saved["kind"], "BADQVEL")


class NoChangeTest(unittest.TestCase):
    def test_guarded_steps_are_bit_identical(self):
        model = mujoco.MjModel.from_xml_string(XML)
        plain, guarded = mujoco.MjData(model), mujoco.MjData(model)
        guard = pg.PhysicsGuard(model, guarded)
        for d in (plain, guarded):
            d.ctrl[0] = 0.7
            d.qvel[3] = 0.3
        for _ in range(400):
            mujoco.mj_step(model, plain)
        guard.step(150)
        guard.step(250)
        for name in ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "time"):
            np.testing.assert_array_equal(getattr(plain, name), getattr(guarded, name), err_msg=name)
        self.assertEqual(guard.steps, 400)
        self.assertIsNone(guard.failure)

    def test_runners_step_through_the_guard(self):
        """Every episode runner of the five tasks steps its physics through physics_guard, none with a bare mj_step."""
        runners = [
            "scripts/run/hybrid_run.py",
            "scripts/run/two_human/pair_run.py",
            "scripts/run/smores/native.py",
            "scripts/run/cleanup/cleanup_run.py",
            "scripts/run/cleanup/cleanup_collab.py",
            "scripts/run/cleanup/cleanup_pair_qwen.py",
            "scripts/run/cleanup/cleanup_common.py",
            "scripts/run/yam_pick_probe.py",
            "scripts/run/fruit_skewer/skills_world.py",
            "scripts/run/fruit_skewer/collab.py",
            "scripts/run/fruit_skewer/pair_run.py",
        ]
        for path in runners:
            text = (ROOT / path).read_text()
            self.assertNotRegex(text, r"mujoco\.mj_step\(", path)
            self.assertRegex(text, r"PhysicsGuard|physics_guard\(\)|cc\.PhysicsGuard", path)


EPISODE = dict(
    stop="infra_error_physics",
    sim_s=699.7,
    physics_failure=dict(
        stop="infra_error_physics",
        invalid=True,
        kind="BADQACC",
        sim_time_s=700.211,
        dof=271,
        joint="prop_pickle_5_free",
        body="prop_pickle_5",
        message="physics failure at sim 700.2110 s: MuJoCo BADQACC: Nan, Inf or huge value in QACC at DOF 271",
    ),
)


class ValidityTest(unittest.TestCase):
    def test_records_and_legacy_markers(self):
        self.assertEqual(validity.physics_failure(EPISODE)["dof"], 271)
        self.assertTrue(validity.invalid_reason(EPISODE).startswith("invalid: infra_error_physics: physics failure"))
        for legacy in (
            dict(stop="physics_unstable", physics_reset=dict(sim_s=202.27)),
            dict(stopped="physics unstable at 100.6 s (MuJoCo reset the state)", physics_unstable_s=100.6),
            dict(stop="infra_error_physics"),
        ):
            self.assertIsNotNone(validity.invalid_reason(legacy), legacy)
        for fine in (dict(stop="served"), dict(stop="sim_cap"), dict(stopped="sim cap 300 s"), {}, None):
            self.assertIsNone(validity.invalid_reason(fine), fine)

    def folder(self, root, task=None, episode=EPISODE):
        folder = Path(root) / "seed-204"
        folder.mkdir(parents=True)
        (folder / "episode.json").write_text(json.dumps(episode))
        if task:
            (folder / "benchmark.json").write_text(json.dumps(dict(task=task)))
        return folder

    def assert_invalid(self, report):
        self.assertTrue(report["status"].startswith("invalid: infra_error_physics"))
        row = report["runs"][0]
        self.assertTrue(row["invalid"])
        for key in ("AUC", "S", "B", "success"):
            self.assertIsNone(row[key], key)
        self.assertEqual(row["physics_failure"]["kind"], "BADQACC")

    def test_common_scorer_on_every_task(self):
        from cooke.evaluation import run_metrics

        for task in (None, "sandwich", "canape", "cleanup", "smores"):
            with tempfile.TemporaryDirectory() as root:
                folder = self.folder(root, task)
                self.assert_invalid(run_metrics.score_run(folder))
                report = run_metrics.write_metrics(folder)
                self.assert_invalid(report)
                self.assertIn("invalid: infra_error_physics", (folder / "metrics.md").read_text())

    def test_task_scorers_called_directly(self):
        from cooke.evaluation import cleanup_metrics, fruit_metrics, smores_metrics

        with tempfile.TemporaryDirectory() as root:
            folder = self.folder(root, "cleanup")
            self.assert_invalid(cleanup_metrics.score_run(folder))
            self.assert_invalid(smores_metrics.score_run(folder))
            fruit = dict(EPISODE, stopped="infra_error_physics")
            fruit.pop("stop")
            (folder / "episode.json").write_text(json.dumps(fruit))
            row = fruit_metrics.run_metrics("run", folder, {}, 300.0, 100.0)
            self.assertTrue(row["invalid"])
            self.assertIsNone(row["AUC"])
            rows = [dict(run="ref-solo", AUC=0.4), dict(run="ref-pair", AUC=0.6), row]
            fruit_metrics.collab_scores(rows, "ref-solo", "ref-pair")
            self.assertIsNone(row["S"])

    def test_paper_metrics_mark_the_run_invalid(self):
        from cooke.evaluation.hrc_metrics.__main__ import score_one

        for task in ("sandwich", "canape", "cleanup", "smores", "fruit-skewer"):
            with tempfile.TemporaryDirectory() as root:
                self.folder(root, task)
                out = score_one("run", task, 204, root, ["S", "B", "W", "C", "R"], [], {}, eff=None)
                self.assertEqual(out["status"], "invalid", task)
                self.assertTrue(re.match(r"invalid: infra_error_physics", out["error"]))
                self.assertEqual((out["physics_kind"], out["physics_body"]), ("BADQACC", "prop_pickle_5"))
                for metric in ("S", "B", "W", "C", "R", "success"):
                    self.assertIsNone(out.get(metric), (task, metric))


if __name__ == "__main__":
    unittest.main()
