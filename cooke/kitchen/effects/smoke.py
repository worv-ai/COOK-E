"""Burnt-meat smoke: a visual-only puff column above food that is about to burn or has burnt (HRI-56).

No fluid or particle simulation. Each cookable prop owns ``SMOKE_PUFFS`` sphere geoms authored in the scene
(``kitchen/kitchen_scene.py``: world geoms, contype/conaffinity 0, group 1, alpha 0). Every physics step this
module moves, grows and fades them in place by writing ``model.geom_pos``, ``model.geom_size`` and
``model.geom_rgba``; nothing is ever added to or removed from the model and no physics quantity is touched.

The puff column itself is generic (HRI-57): :class:`SmokeEffect` anchors a pool of puffs to any source body and
takes its colour, size, path and rate from :class:`SmokeParams`. :meth:`SmokeEffect.update` maps food temperatures
to the burnt-smoke density below; :meth:`SmokeEffect.update_density` takes a density per source directly, which is
how ``steam.py`` reuses the column (white, straight up) for a boiling pot.

Trigger and density reuse the cooking temperature model::

    s = clip((T_food - (T_burn - onset)) / (onset + full), 0, 1)      onset = 20 degC, full = 60 degC
        0 below T_burn - 20 (raw, cooked)          approach: 0.25 at T_burn (200 degC)    1 at T_burn + 60

``s`` is computed from the current food temperature, not T_max, so when the dial is off and the pan cools
the column thins out and disappears (the BURNT state itself is permanent, the smoke is not). ``s`` scales
both the launch rate (puffs per second, up to one full column at s = 1) and the alpha of every live puff.

Puff life ``u = age / lifetime`` in [0, 1)::

    position  = food origin + base_offset z + jitter + (drift * u, rise * u^2)     hugs the oven cavity, then billows
    radius    = r0 + (r1 - r0) * u                                                  grows
    alpha     = alpha_max * s * min(u / 0.15, 1) * (1 - u)                          fades in fast, out slowly
    colour    = lerp(dark, light, u)

Idle puffs sit at the food origin with alpha 0 and the birth radius. The first puff launches the moment ``s``
becomes positive and the following ones are spaced by the rate, so live puffs are staggered in phase and read
as one rising column. The horizontal drift is +x, out of the oven proxy's opening (which faces +x), and does
not depend on where the rack is.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class SmokeParams:
    onset_below_burn: float = 20.0
    full_above_burn: float = 60.0
    lifetime: float = 3.0
    rise: float = 0.30
    drift: tuple = (0.40, 0.0)
    radius: tuple = (0.012, 0.045)
    alpha_max: float = 0.5
    spread: float = 0.035
    base_offset: float = 0.05
    color_birth: tuple = (0.22, 0.22, 0.24)
    color_death: tuple = (0.58, 0.58, 0.60)
    seed: int = 7


class SmokeEffect:
    """Drives the puff geoms of each source body (burning food, a boiling pot).

    Call :meth:`update` with the foods' current temperatures each step (burnt smoke, needs ``t_burn``), or
    :meth:`update_density` with a density in [0, 1] per source (any other rule).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        puffs: dict[str, list[int]],
        source_body: dict[str, int],
        t_burn: float | None = None,
        params: SmokeParams | None = None,
    ):
        self.model, self.data = model, data
        self.t_burn = None if t_burn is None else float(t_burn)
        self.p = params or SmokeParams()
        self.sources = [name for name in puffs if puffs[name]]
        self.foods = self.sources
        self.puffs = {name: np.array(puffs[name], dtype=int) for name in self.sources}
        self.geom = np.concatenate([self.puffs[n] for n in self.sources]) if self.sources else np.zeros(0, int)
        self.body = np.array([source_body[n] for n in self.sources for _ in self.puffs[n]], dtype=int)
        for g in self.geom:
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                raise ValueError(f"Smoke geom {model.geom(g).name} must not collide (contype/conaffinity 0)")
        n = len(self.geom)
        self.age = np.zeros(n)
        self.jitter = np.zeros((n, 2))
        self.strength = np.zeros(n)
        self.drift_scale = np.ones(n)
        self.active = np.zeros(n, dtype=bool)
        self.density: dict[str, float] = {name: 0.0 for name in self.sources}
        self.launched: dict[str, int] = {name: 0 for name in self.sources}
        self._acc: dict[str, float] = {name: 0.0 for name in self.sources}
        self._slot = {name: np.flatnonzero(np.isin(self.geom, self.puffs[name])) for name in self.sources}
        self._rng = np.random.default_rng(self.p.seed)
        model.geom_rbound[self.geom] = max(self.p.radius)
        self._write(np.zeros(n))
        self._quiet = True


    def density_of(self, temp: float) -> float:
        """s in [0, 1]: 0 up to T_burn - onset, then linear in the excess, 1 at T_burn + full."""
        if self.t_burn is None:
            raise ValueError("density_of needs t_burn; this column is driven through update_density")
        lo, hi = self.t_burn - self.p.onset_below_burn, self.t_burn + self.p.full_above_burn
        return float(np.clip((temp - lo) / max(hi - lo, 1e-6), 0.0, 1.0))

    def reset(self) -> None:
        self.age[:], self.jitter[:], self.strength[:] = 0.0, 0.0, 0.0
        self.drift_scale[:] = 1.0
        self.active[:] = False
        for name in self.sources:
            self.density[name], self.launched[name], self._acc[name] = 0.0, 0, 0.0
        self._rng = np.random.default_rng(self.p.seed)
        self._write(np.zeros(len(self.geom)))
        self._quiet = True

    def update(self, temps: dict[str, float], dt: float) -> None:
        """Burnt smoke: density from each food's current temperature (HRI-56)."""
        self.update_density({name: self.density_of(temps[name]) for name in self.sources}, dt)

    def update_density(self, density: dict[str, float], dt: float, drift: dict[str, float] | None = None) -> None:
        """Advance the column with a density in [0, 1] per source; ``drift`` scales the horizontal travel of the
        puffs launched this step per source (latched for their life; default 1)."""
        p = self.p
        for name in self.sources:
            was = self.density[name]
            self.density[name] = s = float(np.clip(density[name], 0.0, 1.0))
            slots = self._slot[name]
            self.strength[slots] = s
            if s <= 0.0:
                self._acc[name] = 0.0
                continue
            self._acc[name] = 1.0 if was <= 0.0 else self._acc[name] + s * len(slots) / p.lifetime * dt
            idle = slots[~self.active[slots]]
            k = 0
            while self._acc[name] >= 1.0 and k < len(idle):
                i = idle[k]
                self.active[i], self.age[i] = True, 0.0
                self.jitter[i] = self._rng.uniform(-p.spread, p.spread, 2)
                self.drift_scale[i] = 1.0 if drift is None else float(drift[name])
                self.launched[name] += 1
                self._acc[name] -= 1.0
                k += 1
            if k == len(idle):
                self._acc[name] = min(self._acc[name], 1.0)
        if not self.active.any():
            if not self._quiet:
                self._write(np.zeros(len(self.geom)))
                self._quiet = True
            return
        self._quiet = False
        self.age[self.active] += dt
        u = np.where(self.active, self.age / p.lifetime, 0.0)
        self.active &= u < 1.0
        self._write(np.where(self.active, u, 0.0))

    def _write(self, u: np.ndarray) -> None:
        """Position, radius and rgba of every puff from its life ``u`` (idle puffs: u = 0, alpha 0)."""
        if not len(self.geom):
            return
        p, m = self.p, self.model
        base = self.data.xpos[self.body] + np.array([0.0, 0.0, p.base_offset])
        pos = base.copy()
        pos[:, 0] += self.jitter[:, 0] + p.drift[0] * u * self.drift_scale
        pos[:, 1] += self.jitter[:, 1] + p.drift[1] * u * self.drift_scale
        pos[:, 2] += p.rise * u * u
        m.geom_pos[self.geom] = np.where(self.active[:, None], pos, base)
        m.geom_size[self.geom, 0] = p.radius[0] + (p.radius[1] - p.radius[0]) * u
        alpha = p.alpha_max * self.strength * np.minimum(u / 0.15, 1.0) * (1.0 - u)
        birth, death = np.asarray(p.color_birth), np.asarray(p.color_death)
        rgba = np.empty((len(self.geom), 4))
        rgba[:, :3] = birth + (death - birth) * u[:, None]
        rgba[:, 3] = np.where(self.active, alpha, 0.0)
        m.geom_rgba[self.geom] = rgba


    def alpha(self, food: str) -> np.ndarray:
        return self.model.geom_rgba[self.puffs[food], 3].copy()

    def visible(self, food: str) -> int:
        """Number of puffs with alpha > 0."""
        return int(np.count_nonzero(self.alpha(food) > 0.0))

    def summary(self) -> dict:
        return {
            name: {
                "density": round(self.density[name], 3),
                "visible": self.visible(name),
                "alpha_sum": round(float(self.alpha(name).sum()), 3),
                "launched": self.launched[name],
            }
            for name in self.sources
        }
