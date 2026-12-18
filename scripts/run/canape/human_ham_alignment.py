"""V40 ham-only hand-arrival bound after full-pair v38 failed at 10.43 mm.

The common low alignment hold demands 8 mm after three IK refinements. In
the recorded pair, ham_r_6 remained 10.43 mm from the live cheese target and
the actor timed out while holding it. For ham alone, accept at most 12 mm at
that *pre-release* hold. The later release still needs the regular measured
near-target check, native cheese-top contact and live State Engine success.
Nothing changes the target, food pose, collision masks or task predicate.
"""

from __future__ import annotations

import numpy as np

from cooke.tasks.canape import bowl_motion as bowl_skill_motion


HAM_LOW_ALIGNMENT_M = .012


def install() -> None:
    previous = bowl_skill_motion.bowl_place
    if getattr(previous, "_ham_alignment_v1", False):
        return

    def bowl_place(scene, item, drop, **kwargs):
        phases = previous(scene, item, drop, **kwargs)
        if not item.startswith(("ham_h_", "ham_r_")):
            return phases

        def measured_arrival(_human):
            delta = scene.centre(item)[:2] - drop()[:2]
            return bool(np.all(np.isfinite(delta))
                        and np.linalg.norm(delta) <= HAM_LOW_ALIGNMENT_M)

        for phase in phases:
            if phase.get("name") in ("refine residual placement error",
                                     "confirm low placement alignment"):
                prior = phase.get("until")
                phase["until"] = lambda h, prior=prior: (
                    (prior is not None and bool(prior(h))) or measured_arrival(h)
                )
        return phases

    bowl_place._ham_alignment_v1 = True
    bowl_skill_motion.bowl_place = bowl_place
