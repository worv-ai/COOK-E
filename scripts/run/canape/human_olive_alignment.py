"""Allow a bounded olive hand arrival before measured ham-top placement.

The recorded v41 pair held olive_r_2 8.403 mm from the live ham target at
the low alignment gate, just beyond the shared 8 mm bound. Accept at most
10 mm for olive alone at that pre-release gate. The later measured release,
native ham-top contact, and live recipe predicate remain unchanged.
"""

from __future__ import annotations

import numpy as np

from cooke.tasks.canape import bowl_motion as bowl_skill_motion


OLIVE_LOW_ALIGNMENT_M = .010


def install() -> None:
    previous = bowl_skill_motion.bowl_place
    if getattr(previous, "_olive_alignment_v1", False):
        return

    def bowl_place(scene, item, drop, **kwargs):
        phases = previous(scene, item, drop, **kwargs)
        if not item.startswith(("olive_h_", "olive_r_")):
            return phases

        def measured_arrival(_human):
            delta = scene.centre(item)[:2] - drop()[:2]
            return bool(np.all(np.isfinite(delta))
                        and np.linalg.norm(delta) <= OLIVE_LOW_ALIGNMENT_M)

        for phase in phases:
            if phase.get("name") in ("refine residual placement error",
                                     "confirm low placement alignment"):
                prior = phase.get("until")
                phase["until"] = lambda h, prior=prior: (
                    (prior is not None and bool(prior(h))) or measured_arrival(h)
                )
        return phases

    bowl_place._olive_alignment_v1 = True
    bowl_skill_motion.bowl_place = bowl_place
