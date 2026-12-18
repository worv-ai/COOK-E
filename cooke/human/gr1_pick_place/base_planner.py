"""Bounded SE(2) base proposals checked against the entire MuJoCo scene.

All checks use a separate ``MjData``. The live robot, controls and free props
are never moved by planning. A path is a proposal for a feedback controller;
the controller must still monitor physical contacts during execution.
"""

import math



FIXTURE_CLEARANCE_M = 0.005
_ESCAPE_TOLERANCE_M = 0.0005
HUMAN_SIDE_BASE_X_MAX_M = 0.04
HUMAN_SIDE_LOWER_X_MAX_M = 0.205
HUMAN_SIDE_X_SIGN = 1.0
SUPPORT_FIXED_TOKENS = ("counter", "board")
SUPPORT_FREE_TOKENS = ("board",)
KITCHEN_ROBOT_JOINT_PREFIXES = ("panda_",)


_LOWER_BODY_GEOMS = {}


def _wrap(angle):
    return math.remainder(float(angle), 2 * math.pi)


