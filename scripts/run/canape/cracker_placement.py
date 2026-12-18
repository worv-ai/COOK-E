"""Move the far salmon-plate motion suggestion 25 mm toward the second actor.

Pair v4 carried cracker_r_2 toward salmon canape_3, then the left-hand tip
pose stopped 36 mm short and left the cracker held. The task accepts any
physically supported position on plate_1. V2 keeps V1's removal of the old
18-mm nominal-slot release gate, and for robot-side rack crackers aimed at
the far salmon plate biases only the suggested x target toward that actor.
The offset remains inside the menu plate; task/engine success is unchanged.
"""

from __future__ import annotations

import numpy as np

from cooke.tasks.sandwich import skills as sandwich_skills


def install(task_doc):
    if task_doc.get("variant") != "pickplace_cheese_and_garnish":
        raise ValueError("The cracker suggestion override is limited to the new canape recipe")
    original = sandwich_skills._lay_slice

    def plate_anywhere_slice(scene, item, target_xy, base_z, **kwargs):
        if item.startswith("cracker_"):
            kwargs["closed_loop"] = False
        if item.startswith("cracker_r_"):
            native = target_xy

            def near_side_xy():
                target = np.asarray(native(), float).copy()
                if target[1] < -.10:
                    target[0] += .025
                return target

            target_xy = near_side_xy
        return original(scene, item, target_xy, base_z, **kwargs)

    sandwich_skills._lay_slice = plate_anywhere_slice
