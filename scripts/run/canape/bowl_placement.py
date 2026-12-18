"""Set release tolerances for human bowl placements."""

from cooke.human import bowl_skill_motion as motion

UNCONSTRAINED_TOPPINGS = ("herb_cheese_", "feta_", "salmon_")


def install(task_doc):
    if task_doc.get("variant") != "pickplace_cheese_and_garnish":
        raise ValueError("The bowl placement pilot is limited to the new canape recipe")
    original = motion.bowl_place

    def plate_anywhere_place(scene, item, drop, **kwargs):
        if item.startswith("caperberry_") and kwargs.get("support_top") is not None:
            kwargs["max_release_gap_m"] = .008
            kwargs["release_xy_tolerance_m"] = .011
        if item.startswith(UNCONSTRAINED_TOPPINGS):
            kwargs["align_low"] = False
            kwargs["refine_low"] = False
        if item.startswith("lemon_"):
            kwargs["release_xy_tolerance_m"] = .011
            if kwargs.get("support_top") is not None and kwargs.get("bottom_clearance") is not None:
                kwargs["bottom_clearance"] = .010
                kwargs["max_release_gap_m"] = .012
        return original(scene, item, drop, **kwargs)

    motion.bowl_place = plate_anywhere_place
