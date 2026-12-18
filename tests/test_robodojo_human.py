"""RoboDojo human partner: the retargeting IK and the scripted microwave plan (offline, xr-robotics env)."""

import json
import unittest

import numpy as np

from cooke.human.scripted_tasks import RD_ASSETS, SCRIPTED_TASKS

MICROWAVE_META = RD_ASSETS / "Object" / "RoboDojo" / "Articulation" / "ov_microwave" / "00000" / "metadata.json"
MICROWAVE_LAYOUT = RD_ASSETS / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0" / "microwave_heat_0.json"


class Gr1IkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cooke.human import human_retarget as hr

        cls.hr = hr
        cls.model = hr.gr1_dex_model()

    def test_reaches_table_point_within_human_ranges(self):
        hr = self.hr
        placement = hr.Placement()
        ik = hr.Gr1Ik(self.model, placement, 0.004)
        ik.max_step = np.inf
        center, opposition, reach = ik.hands["l"].at(0.0)
        T = placement.transform()
        target = np.array([0.10, 0.30, 0.85])
        R = hr._frame(np.array([0.0, -1.0, -1.0]), np.array([0.0, -1.0, 0.0])) @ hr._frame(reach, opposition).T
        for _ in range(40):
            ik.step("l", target, R, center, 0.0)
        error = np.linalg.norm(T[:3, :3] @ ik.point("l", center) + T[:3, 3] - target)
        self.assertLess(error, 0.025)
        names = ik.chains["l"]
        lo, hi = ik._limits(names)
        q = np.array([ik.d.qpos[ik._qadr(n)] for n in names])
        self.assertTrue(np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6))

    def test_gait_steps_after_the_pelvis(self):
        hr = self.hr
        dt, n = 0.004, 1000
        u = np.clip((np.arange(n) * dt - 0.5) / 2.0, 0, 1)
        u = 10 * u**3 - 15 * u**4 + 6 * u**5
        base = np.column_stack([-0.4 * u, np.full(n, 0.7), np.full(n, -np.pi / 2)])
        feet, z_off = hr.gait(base, self.model, dt, 1.08)
        for k, side in enumerate(("l", "r")):
            f = feet[side]
            self.assertTrue(np.allclose(f[0, :2], f[100, :2]))
            self.assertAlmostEqual(f[-1, 0] - f[0, 0], -0.4, places=3)
            self.assertGreater(f[:, 2].max() - f[0, 2], 0.02)
        self.assertLess(z_off.min(), -hr.STAND_DIP)
        ik = hr.Gr1Ik(self.model, hr.Placement(), dt)
        worst = {True: 0.0, False: 0.0}
        for i in range(0, n, 10):
            T = hr.base_transform(base[i, 0], base[i, 1], 1.08 + z_off[i], base[i, 2])
            ik.set_base(T)
            ik.legs({s: feet[s][i] for s in feet})
            for s in feet:
                pos = T[:3, :3] @ ik.d.xpos[self.model.body(hr.FOOT_BODY[s]).id] + T[:3, 3]
                planted = feet[s][i, 2] < feet[s][0, 2] + 1e-3
                worst[planted] = max(worst[planted], np.linalg.norm(pos - feet[s][i, :3]))
        self.assertLess(worst[True], 0.025)
        self.assertLess(worst[False], 0.05)


@unittest.skipUnless((RD_ASSETS / "Eval_Layout").is_dir(), "RoboDojo assets not fetched")
class LayoutSpacingTest(unittest.TestCase):
    def test_items_keep_their_spacing(self):
        for task, spec in SCRIPTED_TASKS.items():
            if "min_spacing" not in spec:
                continue
            folder = RD_ASSETS / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
            for n in range(spec["layouts"]):
                path = folder / f"{task}_{n}.json"
                if not path.is_file():
                    continue
                layout = json.loads(path.read_text())
                xy = [np.array(e["default_pos"][:2]) for entries in layout["Rigid"].values() for e in entries]
                gaps = [np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1 :]]
                self.assertGreaterEqual(min(gaps), spec["min_spacing"] - 1e-9, f"{task} layout {n}")


if __name__ == "__main__":
    unittest.main()


class CuttingAndRobotTest(unittest.TestCase):

    def test_basket_slots_split_between_human_and_robot(self):
        from cooke.human.human_planner import basket_slots

        box = dict(default_pos=[0.0, 0.2, 1.0], default_ori=[0.707, 0, 0, 0.707])
        extent = np.array([0.30, 0.20, 0.08])
        near, far = basket_slots(box, extent, "near"), basket_slots(box, extent, "far")
        self.assertEqual((len(near), len(far)), (3, 3))
        self.assertGreater(min(p[1] for p in near), max(p[1] for p in far) - 1e-9)

