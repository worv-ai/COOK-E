"""Shared contracts. Poses are world metres followed by quaternion wxyz."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Goal:
    object_name: str
    pose: list[float] | None = None
    region: str | None = None
    hand: str = "auto"
    support_geom: str | None = None
    support_body: str | None = None
    support_bodies: list[str] | None = None
    match_rotation: bool = True

    def __post_init__(self):
        if type(self.match_rotation) is not bool or (
            not self.match_rotation and not (self.support_geom or self.support_body)
        ):
            raise ValueError("A free settling orientation requires a declared support")
        if self.support_geom and self.support_body:
            raise ValueError("Specify a support geom or body, not both")
        if self.support_bodies and not self.support_body:
            raise ValueError("Assembly supports need a reference body")
        if (self.pose is None) == (self.region is None):
            raise ValueError("Specify exactly one object pose or placement region")
        if self.hand not in ("auto", "r", "l"):
            raise ValueError("hand must be auto, r or l")
        if self.pose is not None:
            p = np.array(self.pose, dtype=float, copy=True)
            if p.shape != (7,) or not np.isfinite(p).all() or np.linalg.norm(p[3:]) < 1e-8:
                raise ValueError("pose must contain finite xyz and nonzero quaternion wxyz")
            p[3:] /= np.linalg.norm(p[3:])
            self.pose = p.tolist()


@dataclass(frozen=True)
class Limits:
    collateral_translation: float = 0.02
    collateral_tilt_deg: float = 15.0
    position_tolerance: float = 0.02
    rotation_tolerance_deg: float = 10.0
    stable_seconds: float = 0.5
    stable_linear_speed: float = 0.02
    stable_angular_speed: float = 0.1
    planning_seconds: float = 60.0
    execution_seconds: float = 60.0
    max_candidates: int = 6
    max_contact_candidates: int = 3


@dataclass
class Phase:
    name: str
    q: np.ndarray
    dt: float = 0.02
    action: str | None = None


@dataclass
class MotionPlan:
    object_name: str
    hand: str
    joint_names: list[str]
    phases: list[Phase]
    target_pose: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialResult:
    success: bool
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
