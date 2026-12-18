"""A pause's resume ignores the finger joints, whose grip controls keep running during a hold (a pause on a
plate drifted rh_MFJ2 0.16 rad with no arm joint moved, and "resume rejected: tracking error increased during hold"
failed the task). The body joints still count."""

import unittest
from types import SimpleNamespace

import numpy as np

from cooke.human import scripted_human as sh
from cooke.human import human_skills as sk

NAMES = ["waist_yaw", "r_shoulder_pitch", "r_elbow_pitch", "rh_MFJ2", "rh_FFJ1", "lh_THJ1"]


def human(actual):
    qadr = {n: i for i, n in enumerate(NAMES)}
    return SimpleNamespace(
        blocked_reason=None, _execution_paused=True, target=np.zeros(len(NAMES)),
        data=SimpleNamespace(qpos=np.asarray(actual, float)),
        model=SimpleNamespace(joint=lambda n: SimpleNamespace(qposadr=[qadr[n]])),
        body=SimpleNamespace(names=NAMES), _pause_tracking_error=np.zeros(len(NAMES)),
        hold_base=np.zeros(len(sh.BASE_JOINTS)), leg_names=[], hold_legs=np.zeros(0),
    )  # fmt: skip


class ResumeIgnoresFingers(unittest.TestCase):
    def test_arm_mask(self):
        self.assertEqual(list(sh.arm_mask(NAMES)), [True, True, True, False, False, False])

    def test_fingers_drifting_in_a_hold_need_no_reconnect(self):
        executor = SimpleNamespace(pnp_replay=None, human=human([0, 0, 0, 0.16, 0.11, 0.12]))
        self.assertIsNone(sk.HumanTaskExecutor.resume_target(executor, 1.0))

    def test_an_arm_drift_still_needs_one(self):
        executor = SimpleNamespace(pnp_replay=None, human=human([0, 0.2, 0, 0, 0, 0]))
        self.assertIsNotNone(sk.HumanTaskExecutor.resume_target(executor, 1.0))


if __name__ == "__main__":
    unittest.main()
