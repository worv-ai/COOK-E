"""The H+R model person's stance for a lever press from far beyond the lever (human_skills.lever_side_goal)."""

import math

import numpy as np

from cooke.human import human_skills as sk

HOME = np.array([0.0, 0.7, -math.pi / 2, 0.96])
HANDLE = np.array([-0.4046, 0.124, 1.074])


def test_off_by_default_for_the_reference_person():
    assert sk.HumanMotionController.lever_stance is False


def test_from_far_beyond_the_lever_he_walks_to_the_reference_stance():
    (goal,) = sk.lever_side_goal(HOME, [-0.740, 0.701, -1.568, 0.9648], HANDLE)
    assert abs(goal[0] - (-0.4046 + sk.LEVER_HOME_SIDE_M)) < 1e-9 and abs(goal[0] + 0.365) < 0.002
    assert goal[1] == HOME[1] and goal[2] == HOME[2] and goal[3] == 0.9648


def test_where_the_press_latches_he_stays():
    for stance in ([-0.3641, 0.7006, -1.5708, 0.9645],
                   [-0.5640, 0.6660, -1.5708, 0.9635],
                   [0.0, 0.64, -1.57, 0.964]):
        assert sk.lever_side_goal(HOME, stance, HANDLE) is None


def test_a_lever_on_his_other_side_mirrors():
    handle = HANDLE * [-1, 1, 1]
    assert sk.lever_side_goal(HOME, [0.56, 0.67, -1.57, 0.96], handle) is None
    (goal,) = sk.lever_side_goal(HOME, [0.74, 0.70, -1.57, 0.96], handle)
    assert abs(goal[0] - (0.4046 - sk.LEVER_HOME_SIDE_M)) < 1e-9
