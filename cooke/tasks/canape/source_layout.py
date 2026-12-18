"""Source-container metadata for compiled canape scenes with flat crackers.

These dishes reuse existing ceramic container geometry in the compiled XML.
The asset tag below is a semantic container classification; no new mesh is
loaded and no physics, food pose, reservation or success fact is changed.
"""

import numpy as np

SOURCE_LOCATIONS = frozenset(
    f"bowl:cracker_source_{side}_{group}" for side in ("h", "r") for group in (1, 2)
)


def source_objects(model, objects):
    """Add only actual, named source plates; ordinary layouts return unchanged."""
    additions = {}
    for side in ("h", "r"):
        for group in (1, 2):
            name = f"cracker_source_{side}_{group}"
            try:
                body = model.body("prop_" + name)
            except KeyError:
                continue
            if body.id < 0:
                continue
            additions[name] = dict(
                kind="objaverse",
                asset="custom/sauce_bowl/compiled_cracker_source_plate",
                label=name,
            )
    if not additions:
        return objects
    return {**objects, **additions}


def is_cracker_source(location):
    """Accept the legacy rack or one of the four authored source plates."""
    return location == "bread_shelf" or location in SOURCE_LOCATIONS


def exposed_crackers(scene, candidates):
    """Avoid extracting a lower cracker through another in its source dish.

    Use live bounds and heights, including a reserved upper cracker as a
    blocker. A held cracker is already being removed. Legacy rack selection
    and the State Engine's admission/success predicates remain unchanged.
    """
    state = scene.engine.state or {}
    where, holders = state.get("where", {}), state.get("holders", {})
    blockers = [
        name
        for name in scene.of("cracker")
        if where.get(name) in SOURCE_LOCATIONS and not holders.get(name) and scene.in_play(name)
    ]
    bounds = {name: scene.box(name) for name in blockers}
    centres = {name: scene.centre(name) for name in blockers}
    out = []
    for name in candidates:
        if where.get(name) not in SOURCE_LOCATIONS:
            out.append(name)
            continue
        low, high = bounds[name]
        covered = any(
            other != name
            and where[other] == where[name]
            and centres[other][2] > centres[name][2] + 0.001
            and np.all(
                np.minimum(high[:2], bounds[other][1][:2])
                - np.maximum(low[:2], bounds[other][0][:2])
                > 0.001
            )
            for other in blockers
        )
        if not covered:
            out.append(name)
    return out
