"""The human avatar for every cooke_sandwich_v7 image of the GR1 person.

A MuJoCo render model of the scene that wears the textured Rocketbox avatar (Male_Adult_02) on the GR1, built as the
launcher builds it for recorded episodes (``Gr1HumanAvatar.render_model`` on the scene XML): only visual, massless
geoms are added, so the physics model's qpos applies unchanged. :class:`AvatarView` copies the physics state into it
and renders, for the person's model inputs, the robot's cameras and the videos alike.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]
AVATAR = ROOT / "assets/fourier/rocketbox/Male_Adult_02"
GEOM_FIELDS = ("geom_pos", "geom_quat", "geom_rgba", "geom_size", "geom_matid", "geom_group", "geom_sameframe",
               "geom_dataid", "geom_type")  # fmt: skip
GR1_SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"


def avatar_render_model(
    model: mujoco.MjModel, texture_size: int = 1024, *, skinned: bool = False, **scene_kw
) -> mujoco.MjModel:
    """The avatar render model for the physics ``model`` built by ``gr1_scene_with_tools(GR1_SCENE, "dex",
    **scene_kw)`` (the same keywords, so the scene XML matches). Checks that the state sizes agree."""
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.human.avatar_video import avatar_render_model as build_avatar

    with gr1_scene_with_tools(str(GR1_SCENE), "dex", **scene_kw) as (path, _):
        render = build_avatar(model, path, AVATAR, texture_size=texture_size, skinned=skinned)
    if (render.nq, render.nv, render.nmocap) != (model.nq, model.nv, model.nmocap):
        raise ValueError("the avatar render model's state does not match the physics model")
    return render


def scenario_scene_kw(scenario: Path, robot: str = "yam", robot_arm=None, robot_finger=None) -> dict:
    """gr1_scene_with_tools keywords of scripts/tools/scene_model.build_scene_model for ``scenario``
    (the layout must be active: scene_layout.use_layout)."""
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.tools.scene_model import scene_build_kwargs

    kw = scene_build_kwargs(scenario, robot)
    kw["kitchen_appliances"] = True
    if robot_arm is not None:
        kw["robot_arm"] = robot_arm
    if robot_finger is not None:
        kw["robot_finger"] = robot_finger
    return kw


class AvatarView:
    """Render the physics state through the avatar render model: avatar_video.AvatarView (fork G's shared helper)
    with this module's (physics model, data, render model) call. Its sync keeps the GR1 meshes the render model hides
    hidden (an earlier copy of every geom's rgba showed the robot's arms, visor and finger links through the avatar)
    and copies the effect visuals (spread dabs, cut meshes, toast textures, sauce beads)."""

    def __init__(self, physics_model, physics_data, render_model):
        from cooke.human.avatar_video import AvatarView as Shared

        self.pd, self.rm = physics_data, render_model
        self.shared = Shared(physics_model, render_model)
        self.rd = self.shared.sync(physics_data)

    def sync(self) -> mujoco.MjData:
        self.rd = self.shared.sync(self.pd)
        return self.rd
