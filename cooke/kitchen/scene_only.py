"""Scene-only scenarios (``--scenario scene`` or a file with ``name: scene``): a table setting, nothing scored.

A scene-only file lists the kitchen layout (``layout:``), the kitchen robot (``kitchen: {arm, base, rig}``), the robots'
start (``robots:``, the GR1's ``base`` = the human's stance) and the objects, every one an added object
(``scene_layout.ADDED_KINDS``): a RoboCasa Objaverse / AI-generated / Lightwheel prop (``kind: objaverse``) or a
RoboCasa fixture (``kind: fixture``). There is no task director, runtime or success check: the scene guide is one free step of operator
acknowledgements (``RehearsalTimeline``), so recordings carry no task labels. The layout editor (``--layout-edit``) moves
the objects and the rig and saves ``<name>_edited.yaml`` beside a complete file.

Shipped: the Fruit Skewer scene, configs/tasks/fruit-skewer/scene.yaml, on the table kitchen.
"""

import xml.etree.ElementTree as ET

import numpy as np

from cooke.kitchen.kitchen_scene import PREFIX, _numbers

WORKTOP_SITE = PREFIX + "worktop"
GUIDE = (
    "A scene-only scenario: nothing is scored and no task is assigned. Both operators act freely; record episodes as "
    "usual (the guide has one step)."
)


def add_scene_only(scene: ET.Element, surface_height: float, config: dict) -> None:
    """Add a scene-only scenario's objects as bodies ``prop_<name>`` in GR1 world coordinates (``xy`` / ``yaw``;
    ``z`` starts an object that much above the worktop, on another)."""
    from cooke.kitchen.objaverse_objects import insert_objaverse_body
    from cooke.kitchen.effects.spread import add_spread
    from cooke.kitchen.effects.toast import add_toast_materials
    from cooke.kitchen.props import (
        add_fixture,
        apply_pose,
        objaverse_origin,
        objaverse_prop,
    )

    world = scene.find("worldbody")
    if world is None:
        raise ValueError("MJCF scene has no worldbody")
    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.set("cone", "elliptic")
    option.set("impratio", "10")
    ET.SubElement(world, "site", name=WORKTOP_SITE, pos=_numbers([0, 0, surface_height]), size="0.001", rgba="0 0 0 0")
    counts = {}
    for name, spec in config["objects"].items():
        kind, z = spec["kind"], float(spec.get("z", 0.0))
        if kind == "objaverse":
            source, low, high = objaverse_prop(name, spec)
            yaw = float(spec.get("yaw", 0.0))
            surface = float(spec.get("surface_z", surface_height)) + z
            body = insert_objaverse_body(
                scene,
                source,
                PREFIX + name,
                objaverse_origin(spec["xy"], yaw, low, high, surface),
                [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
                free=not spec.get("fixed", False),
            )
            add_toast_materials(scene, body, spec["asset"])
            add_spread(scene, body, spec, spec["asset"])
        elif kind == "fixture":
            body = add_fixture(scene, name, spec, surface_height)
            if z:
                body.set("pos", _numbers(np.fromstring(body.get("pos"), sep=" ") + [0, 0, z]))
        else:
            raise ValueError(f"objects.{name}: a scene-only scenario holds added objects, not kind {kind!r}")
        apply_pose(world, name, spec)
        counts[kind] = counts.get(kind, 0) + 1
    listed = ", ".join(f"{n} {kind}" for kind, n in counts.items()) or "no objects"
    print(f"{config['name']} scene (scene only, nothing scored): {listed}.")


