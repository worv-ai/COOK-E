"""Simulation-time stability, independent of controller and recipe."""

from dataclasses import dataclass
from collections import deque
import numpy as np


class PoseWindow:
    """Per-world pose history. Resting solver jitter is not sustained movement."""

    def __init__(self, seconds=None, translation_m=None, rotation_rad=None, *, model=None):
        from .placement import POLICY

        self.seconds = POLICY.settle_window_s if seconds is None else seconds
        self.translation_m = POLICY.max_translation_m if translation_m is None else translation_m
        self.rotation_rad = POLICY.max_rotation_rad if rotation_rad is None else rotation_rad
        self.samples = {}
        self.radii = {}
        self.geometry = (
            None
            if model is None
            else (
                model.body_rootid[model.geom_bodyid].copy(),
                ((model.geom_contype != 0) | (model.geom_conaffinity != 0)),
                model.geom_rbound.copy(),
            )
        )

    def radius(self, data, body):
        """Collision extent about the tracked body origin, in metres."""
        if self.geometry is None:
            return self.translation_m / (2 * np.sin(self.rotation_rad / 2))
        if body not in self.radii:
            roots, collidable, bounds = self.geometry
            geoms = np.flatnonzero((roots == body) & collidable)
            if len(geoms):
                offsets = np.linalg.norm(data.geom_xpos[geoms] - data.xpos[body], axis=1)
                self.radii[body] = float(np.max(offsets + bounds[geoms]))
            else:
                self.radii[body] = 0.0
        return self.radii[body]

    def stable(self, data, body):
        t = float(data.time)
        p, q = data.xpos[body].copy(), data.xquat[body].copy()
        rows = self.samples.setdefault(int(body), deque())
        if rows and (t < rows[-1][0] or t - rows[-1][0] > 0.15):
            rows.clear()
        if rows and t == rows[-1][0]:
            rotation = 2 * np.arccos(np.clip(abs(q @ rows[-1][2]), 0, 1))
            if (
                np.linalg.norm(p - rows[-1][1]) + 2 * self.radius(data, body) * np.sin(rotation / 2)
                > self.translation_m
            ):
                rows.clear()
            else:
                rows[-1] = (t, p, q)
        if not rows or t - rows[-1][0] >= 0.025 - 1e-9:
            rows.append((t, p, q))
        while len(rows) > 1 and rows[1][0] <= t - self.seconds:
            rows.popleft()
        if t - rows[0][0] < self.seconds - 1e-8:
            return False
        positions = np.array([r[1] for r in rows])
        quats = np.array([r[2] for r in rows])
        translation = np.linalg.norm(positions - p, axis=1)
        rotation = 2 * np.arccos(np.clip(np.abs(quats @ q), 0, 1))
        displacement = translation + 2 * self.radius(data, body) * np.sin(rotation / 2)
        return bool(np.max(displacement) <= self.translation_m)


@dataclass
class StabilityWindow:
    required_s: float
    since: float | None = None
    previous: float | None = None
    elapsed_s: float = 0.0

    def update(self, time_s, satisfied):
        if self.previous is not None and time_s < self.previous:
            self.since = None
        self.previous = time_s
        if not satisfied:
            self.since = None
        elif self.since is None:
            self.since = time_s
        self.elapsed_s = 0.0 if self.since is None else time_s - self.since
        return bool(satisfied and self.elapsed_s >= self.required_s)
