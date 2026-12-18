"""Human-only moving-target arrival window for pick-and-place garnishes.

The recorded V48/V50 pair failures stopped with a held lemon/caperberry
15–16 mm from a live target because the pre-release 8 mm gate timed out. One
caperberry also reached the gate but could not remain within 1 mm while its
salmon support moved. This adapter only changes the human pre-release gate.
The actual release still checks measured gap and XY, and the existing
human-only release assist requires shallow upward native contact before a
temporary bond. The YAM policy process does not install this wrapper.
"""

from __future__ import annotations

import numpy as np

from cooke.tasks.canape import bowl_motion as bowl_skill_motion


HUMAN_GARNISH_WINDOW_M = .020
HUMAN_LEMON_LANDING_SETTLE_S = .25


def install() -> None:
    previous = bowl_skill_motion.bowl_place
    if getattr(previous, "_human_garnish_arrival_v1", False):
        return

    def bowl_place(scene, item, drop, **kwargs):
        is_human = str(getattr(scene, "actor_label", "")).startswith("person")
        if not (is_human and item.startswith(("caperberry_", "lemon_"))
                and kwargs.get("bottom_clearance") is not None):
            return previous(scene, item, drop, **kwargs)
        kwargs["release_xy_tolerance_m"] = HUMAN_GARNISH_WINDOW_M
        kwargs["still_xy_tolerance_m"] = .003
        kwargs["still_required_s"] = .1
        phases = previous(scene, item, drop, **kwargs)

        def near_live_target(_human):
            delta = scene.centre(item)[:2] - drop()[:2]
            return bool(np.all(np.isfinite(delta))
                        and np.linalg.norm(delta) <= HUMAN_GARNISH_WINDOW_M)

        output = []
        for phase in phases:
            if (item.startswith('lemon_') and phase.get('name') == 'align at release height'
                    and kwargs.get('release_ready') is not None):
                output.append(dict(kind='hold', name='settle held lemon before landing check',
                                   timeout=HUMAN_LEMON_LANDING_SETTLE_S,
                                   until=kwargs['release_ready']))
            if phase.get("name") in ("refine residual placement error",
                                     "confirm low placement alignment"):
                previous_until = phase.get("until")
                phase["until"] = lambda h, prior=previous_until: (
                    (prior is not None and bool(prior(h))) or near_live_target(h)
                )
            output.append(phase)
        return output

    bowl_place._human_garnish_arrival_v1 = True
    bowl_skill_motion.bowl_place = bowl_place
