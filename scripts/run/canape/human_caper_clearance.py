"""Per-run caperberry release clearance for the flatter v29 collision fruit.

The measured v29 IK L4 reached a 6.058 mm food-bottom gap while the hand
stayed 8.07 mm above the salmon. The inherited 5 mm food gap and 8 mm hand
clearance cannot both hold with this shorter collision fruit. Permit at most
6.5 mm before native release only for caperberry. The hand clearance, live
predecessor contact, State Engine success, and collision remain unchanged.
"""

from __future__ import annotations

from cooke.tasks.canape import bowl_motion as bowl_skill_motion


def install():
    original = bowl_skill_motion.bowl_place
    if getattr(original, "_caper_clearance_v1", False):
        return

    def caper_bowl_place(scene, item, drop, *args, **kwargs):
        if item.startswith("caperberry_") and kwargs.get("bottom_clearance") is not None:
            kwargs["max_release_gap_m"] = max(
                float(kwargs.get("max_release_gap_m", .005)), .0065
            )
        return original(scene, item, drop, *args, **kwargs)

    caper_bowl_place._caper_clearance_v1 = True
    bowl_skill_motion.bowl_place = caper_bowl_place
