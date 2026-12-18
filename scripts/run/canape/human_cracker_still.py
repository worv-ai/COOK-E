"""Per-run low-cracker release guard for the observed 13.47 mm surface gap.

In v29g pair trial the held cracker_r_2 sat nearly motionless for over
one simulated second. Its collision bottom was 13.47 mm above the plate ray
at the controller's suggested target, although the actual plate surface below
the cracker was only 7.74 mm away. The stock required hold stops at 12 mm and
timed out before hand release. Permit 15 mm for a canape cracker only, keeping
the same 0.15 s/1 mm stillness and -1 mm penetration gates. The State Engine
must still observe the real cracker supported on the correct plate after the
hand opens. Other tasks and package source are unchanged.
"""

from __future__ import annotations

import numpy as np

from cooke.tasks.canape import slice_motion as canape_slice_motion


def install():
    previous = canape_slice_motion.lay_slice
    if getattr(previous, "_canape_cracker_still_v1", False):
        return

    def lay_slice(scene, item, target_xy, base_z, **kwargs):
        phases = previous(scene, item, target_xy, base_z, **kwargs)
        if not item.startswith("cracker_"):
            return phases
        for phase in phases:
            if phase.get("kind") != "hold" or phase.get("name") != "confirm low slice is still":
                continue
            original_until = phase["until"]
            samples = []

            def within_relaxed_height(h):
                if original_until(h):
                    return True
                now = float(scene.data.time)
                centre = scene.centre(item).copy()
                samples.append((now, centre))
                while len(samples) > 1 and now - samples[1][0] >= .15:
                    samples.pop(0)
                bottom_gap = float(scene.box(item)[0][2] - base_z())
                stationary = (now - samples[0][0] >= .15
                              and max(np.linalg.norm(pos - centre) for _, pos in samples) <= .001)
                passed = bool(stationary and -.001 <= bottom_gap <= .015)
                if passed:
                    h._emit("canape_cracker_still_v1", item=item,
                            bottom_gap_mm=bottom_gap * 1000,
                            stationary_s=now - samples[0][0],
                            relaxed_upper_gap_mm=15.0)
                return passed

            phase["until"] = within_relaxed_height
        return phases

    lay_slice._canape_cracker_still_v1 = True
    canape_slice_motion.lay_slice = lay_slice
