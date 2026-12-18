"""The H+R model person's stance for the far toaster slot's rack slice (human_skills.rack_side_goal)."""

import math

import numpy as np

from cooke.human import human_skills as sk

HOME = np.array([0.0, 0.7, -math.pi / 2, 0.96])


def test_off_by_default_for_the_reference_person():
    assert sk.HumanMotionController.rack_side_stance is False


def test_from_the_toaster_side_he_stops_at_the_reference_stance():
    for depth in (0.6585, 0.650):
        goals = sk.rack_side_goal(HOME, [-0.568, depth, -1.5716, 0.9635], 0.3065, "r")
        assert len(goals) == 3
        for goal in goals:
            assert abs(goal[0] - (0.3065 - sk.RACK_SIDE_REACH_M)) < 1e-9 and abs(goal[0] + 0.133) < 0.005
            assert goal[2] == HOME[2] and goal[3] == 0.9635
        assert np.allclose([g[1] for g in goals], [0.7 - sk.RACK_SIDE_DEPTH_M, 0.7 - sk.RACK_SIDE_DEPTH_M / 2, 0.7])


def test_from_home_or_the_rack_side_the_planned_step_stays():
    assert sk.rack_side_goal(HOME, HOME, 0.281, "r") is None
    assert sk.rack_side_goal(HOME, [0.3, 0.63, -1.58, 0.96], 0.3065, "r") is None
    assert sk.rack_side_goal(HOME, [-0.12, 0.66, -1.57, 0.96], 0.3065, "r") is None


def test_left_hand_mirrors():
    goals = sk.rack_side_goal(HOME, [0.6, 0.66, -1.57, 0.96], -0.30, "l")
    assert goals and abs(goals[0][0] - (-0.30 + sk.RACK_SIDE_REACH_M)) < 1e-9
    assert sk.rack_side_goal(HOME, HOME, -0.30, "l") is None


def test_whole_step_only_is_an_option_and_the_default_fractions_are_unchanged():
    import inspect

    from cooke.human import natural_human as nh

    assert inspect.signature(nh.NaturalMotion.stance_frames).parameters["fractions"].default == (1.0, 0.5, 0.25)
