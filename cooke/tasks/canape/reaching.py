"""Human Canapé reach, wrist rotation and posture limits."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ReachProfile:
    name: str = "canape"
    placement_clearance_m: float = 0.004
    closed_loop_slice: bool = True
    physical_settle_s: float = 2.0
    retreat_m: float = 0.06
    max_retreat_m: float = 0.08
    backbend_deg: float = 8.0
    sidebend_deg: float = 12.0
    forward_deg: float = 26.0
    twist_deg: float = 30.0
    precise_piping: bool = True
    garnish_clearance_m: float = .003
    garnish_max_gap_m: float = .005

    def __post_init__(self):
        if (not math.isfinite(self.garnish_clearance_m + self.garnish_max_gap_m)
                or not .005 <= self.garnish_max_gap_m <= .015
                or not 0 < self.garnish_clearance_m <= self.garnish_max_gap_m):
            raise ValueError("garnish release needs a positive target within a 5..15mm maximum")

    def joint_limits(self):
        return {
            "torso_waist_pitch": np.radians([-self.backbend_deg, self.forward_deg]),
            "torso_waist_roll": np.radians([-self.sidebend_deg, self.sidebend_deg]),
            "torso_waist_yaw": np.radians([-self.twist_deg, self.twist_deg]),
        }


def rotation_between(start, target, progress):
    """Interpolate the shortest rotation while preserving the grasp offset."""
    u = float(np.clip(progress, 0.0, 1.0))
    u = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    delta = Rotation.from_matrix(np.asarray(start).T @ target).as_rotvec()
    return np.asarray(start) @ Rotation.from_rotvec(u * delta).as_matrix()


def wrist_turn_duration(start, target, *, minimum_s=1.2, peak_deg_s=90.0):
    """Compute the duration of a speed-limited quintic wrist turn."""
    if not all(math.isfinite(x) and x > 0 for x in (minimum_s, peak_deg_s)):
        raise ValueError("wrist turn timing must be positive and finite")
    angle = Rotation.from_matrix(np.asarray(start).T @ target).magnitude()
    return max(minimum_s, 1.875 * math.degrees(angle) / peak_deg_s)


def stance_goal(
    profile,
    target,
    home,
    current,
    edge_y,
    ok,
    legacy_goal,
    *,
    purpose="reach",
    hand=None,
    table_z=None,
):
    """Choose a reachable stance and reject a blocked required retreat."""
    home, current = np.asarray(home, float), np.asarray(current, float)
    if purpose == "clearance":
        if hand is None or table_z is None:
            raise ValueError("clearance step needs the measured hand and table height")
        low_crossing = (
            hand[2] < table_z + 0.10 and hand[1] > edge_y - 0.04 and target[1] < edge_y + 0.08
        )
        if not low_crossing:
            return None
        forward = np.array([math.cos(home[2]), math.sin(home[2])])
        ahead = float((current[:2] - home[:2]) @ forward)
        if ahead <= -profile.retreat_m + 0.005:
            return None
        goal = current.copy()
        goal[:2] += (-profile.retreat_m - ahead) * forward
        if float((goal[:2] - home[:2]) @ forward) < -profile.max_retreat_m - 1e-9:
            raise ValueError("required retreat exceeds the reaching profile")
    elif purpose == "reach":
        goal = legacy_goal
        if goal is None:
            return None
    else:
        raise ValueError(f"unknown stance purpose: {purpose}")
    if ok is not None and not all(
        ok(current + u * (goal - current)) for u in np.linspace(0, 1, 11)[1:]
    ):
        raise ValueError(f"{purpose} footstep path is blocked")
    return goal


def posture_error(profile, names, frames):
    """Check the full joint trajectory against the posture limits."""
    if profile is None or frames is None or len(frames) == 0:
        return None
    frames = np.asarray(frames)
    for name, (lo, hi) in profile.joint_limits().items():
        values = frames[:, names.index(name)]
        bad = np.flatnonzero((values < lo - 1e-5) | (values > hi + 1e-5) | ~np.isfinite(values))
        if len(bad):
            k = int(bad[0])
            return f"intermediate posture outside {profile.name}: {name}, frame {k}, {math.degrees(values[k]):.2f} deg"
    return None
