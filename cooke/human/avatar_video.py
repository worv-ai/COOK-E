"""The textured human avatar in offscreen MuJoCo videos and camera images.

Rule: every video or camera image that shows the GR1 human renders it as the textured Rocketbox
human (``assets/fourier/rocketbox/Male_Adult_02``), never as the bare GR1 robot. Physics keeps running on the plain
model; frames come from :meth:`Gr1HumanAvatar.render_model`, a copy of the scene with visual-only avatar geoms (same
qpos, bodies and mocap). :class:`AvatarView` copies a physics state onto that copy before each render, including the
visual fields the scene effects edit at run time (colours, materials, spread dabs, cut slices, sauce beads), so
the effects show the same as on the plain model.

    view = AvatarView.for_scene(model, xml_path)          # inside the gr1_scene_with_tools(...) context
    renderer = mujoco.Renderer(view.model, H, W)
    renderer.update_scene(view.sync(data), camera=...)
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from cooke.utils.path_utils import ASSET_PATH

VIDEO_AVATAR = Path(ASSET_PATH) / "fourier" / "rocketbox" / "Male_Adult_02"

_GEOM_FIELDS = ("geom_rgba", "geom_matid", "geom_pos", "geom_quat", "geom_size", "geom_sameframe", "geom_dataid",
                "geom_type", "geom_group")  # fmt: skip


def avatar_render_model(model, xml_path, assets=VIDEO_AVATAR, texture_size: int = 1024, *, skinned: bool = False):
    """The avatar-wearing render copy of ``model`` (compiled from ``xml_path``).

    Pass ``skinned=True`` explicitly for a presentation render copy. AvatarView.sync
    also preserves the wrist blend's volume. Direct renderer users must call
    WristSkinCorrection.update after mj_kinematics (see docs/skinned_avatar.md).
    Existing camera inputs keep their legacy appearance by default.
    """
    if skinned:
        from cooke.human.gr1_human_avatar import skinned_render_model

        return skinned_render_model(model, xml_path, assets, texture_size=max(256, min(texture_size, 4096)))

    from cooke.human.gr1_human_avatar import Gr1HumanAvatar

    avatar = Gr1HumanAvatar(model, assets=assets, hands="human", texture_size=max(256, min(texture_size, 4096)))
    return avatar.render_model(xml_path, texture_size=texture_size)


def map_geom_ids(model, render_model, geom_ids) -> list[int]:
    """Ids in ``render_model`` of ``model``'s geoms ``geom_ids``. The render model is the physics model with extra
    geoms appended to some bodies (the avatar), so a geom keeps its body and its index among that body's geoms."""
    if render_model is model:
        return [int(g) for g in geom_ids]
    out = []
    for geom in geom_ids:
        body = int(model.geom_bodyid[geom])
        index = int(geom) - int(model.body_geomadr[body])
        mapped = int(render_model.body_geomadr[body]) + index
        if render_model.geom_bodyid[mapped] != body or render_model.geom(mapped).name != model.geom(int(geom)).name:
            raise ValueError(f"geom {geom} has no counterpart in the render model")
        out.append(mapped)
    return out


class AvatarView:
    """Independent presentation model and state copied from physics for each frame.

    New skinned models carry canonical wrist metadata. Set preserve_wrist_volume=False
    for an LBS-only comparison. Old metadata-free caches retain legacy LBS behavior.
    """

    def __init__(self, model, render_model, *, preserve_wrist_volume: bool = True):
        from cooke.human.avatar_wrist_skin import WristSkinCorrection

        self.wrist_skin = WristSkinCorrection(render_model)
        self.preserve_wrist_volume = preserve_wrist_volume
        if self.wrist_skin.groups and model is render_model:
            raise ValueError("Wrist skin correction requires a separate presentation model")
        self.physics, self.model = model, render_model
        self.data = mujoco.MjData(render_model)
        mapped = np.asarray(map_geom_ids(model, render_model, range(model.ngeom)), int)
        markers = [
            b for b in range(model.nbody) if model.body_mocapid[b] >= 0 and model.body(b).name.endswith("_target")
        ]
        marker_geoms = np.isin(model.geom_bodyid, markers)
        render_model.geom_rgba[mapped[marker_geoms], 3] = 0.0
        keep = ~((render_model.geom_rgba[mapped, 3] == 0) & (model.geom_rgba[:, 3] > 0))
        cream_skin = np.array([(model.geom(g).name or "").endswith("_cream_skin")
                               for g in range(model.ngeom)])
        keep |= cream_skin
        keep &= ~marker_geoms
        self.src, self.dst = np.flatnonzero(keep), mapped[keep]
        self.nmat = model.nmat
        self.cream_meshes = []
        self.cream_faces = {}
        self.cream_order = {}
        for i in range(model.nmesh):
            name = model.mesh(i).name or ""
            if name.endswith("_cream_skin"):
                j = render_model.mesh(name).id
                self.cream_meshes.append((i, j))
                start, count = int(model.mesh_faceadr[i]), int(model.mesh_facenum[i])
                self.cream_faces[j] = model.mesh_face[start:start + count].copy()
                self.cream_order[j] = name
        hidden = list(markers)
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base") >= 0:
            from cooke.human.gr1_human_avatar import descendant_body_ids

            hidden += list(descendant_body_ids(model, model.body("base").id))
        self.gr1_sites = np.isin(model.site_bodyid, hidden)
        pairs = []
        for b in range(1, model.nbody):
            if model.body_parentid[b] != 0 or model.body_jntnum[b] or model.body_mocapid[b] >= 0:
                continue
            rb = mujoco.mj_name2id(render_model, mujoco.mjtObj.mjOBJ_BODY, model.body(b).name)
            if rb > 0:
                pairs.append((b, rb))
        self.fixed_src = np.array([p[0] for p in pairs], int)
        self.fixed_dst = np.array([p[1] for p in pairs], int)

    @classmethod
    def for_scene(cls, model, xml_path, *, preserve_wrist_volume: bool = True, **kw) -> "AvatarView":
        return cls(model, avatar_render_model(model, xml_path, **kw), preserve_wrist_volume=preserve_wrist_volume)

    def sync(self, data):
        """The render data at ``data``'s state, with the physics model's current visuals."""
        m, rm, rd = self.physics, self.model, self.data
        for field in _GEOM_FIELDS:
            getattr(rm, field)[self.dst] = getattr(m, field)[self.src]
        rm.mat_rgba[: self.nmat] = m.mat_rgba
        rm.mat_texid[: self.nmat] = m.mat_texid
        for source, target in self.cream_meshes:
            for values, addresses, counts in (("mesh_vert", "mesh_vertadr", "mesh_vertnum"),
                                               ("mesh_normal", "mesh_normaladr", "mesh_normalnum")):
                a, b = int(getattr(m, addresses)[source]), int(getattr(rm, addresses)[target])
                count = int(getattr(m, counts)[source])
                if count != int(getattr(rm, counts)[target]):
                    raise ValueError("Cream mesh topology differs between physics and avatar models")
                getattr(rm, values)[b:b+count] = getattr(m, values)[a:a+count]
            from cooke.kitchen.effects.cream_surface import recorded_indices, smooth_surface_for_render

            smooth_surface_for_render(rm, target, self.cream_faces[target],
                                      recorded_indices(m, self.cream_order[target]))
        rm.site_rgba[:] = m.site_rgba
        rm.site_rgba[self.gr1_sites, 3] = 0
        rm.site_size[:] = m.site_size
        rm.body_pos[self.fixed_dst] = m.body_pos[self.fixed_src]
        rm.body_quat[self.fixed_dst] = m.body_quat[self.fixed_src]
        rd.qpos[:] = data.qpos
        rd.mocap_pos[:] = data.mocap_pos
        rd.mocap_quat[:] = data.mocap_quat
        rd.time = data.time
        mujoco.mj_kinematics(rm, rd)
        mujoco.mj_camlight(rm, rd)
        if self.preserve_wrist_volume:
            self.wrist_skin.update(rd)
        else:
            self.wrist_skin.restore()
        return rd
