"""A small test bench for the pierce rule: one fixed skewer and fruit pieces, each held by a mocap "hand" (a weld).

The props come in through the scene loader (objaverse_objects.prepare_objaverse_object), so names, scaling, mass and
contact settings are the ones the real scene uses. Used by tests/test_skewer_pierce.py and
tests/test_fruit_pierce_any.py. The mocap weld stands in for a grasp on the bench only; it is not part of the scene
or of any robot.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.kitchen.objaverse_objects import insert_objaverse_body, prepare_objaverse_object
from cooke.tasks.fruit_skewer.pierce import PierceRule

MASS = {
    "strawberry": 0.012,
    "grape_green": 0.005,
    "grape_red": 0.005,
    "banana": 0.008,
    "pineapple": 0.006,
    "melon": 0.006,
    "kiwi": 0.006,
    "cherry_tomato": 0.008,
    "olive_green": 0.004,
    "watermelon": 0.006,
    "apple": 0.006,
    "orange": 0.006,
}  # fmt: skip (v2's second tray)
SKEWER_AT = np.array([0.0, 0.0, 0.30])


class Bench:
    def __init__(
        self,
        kinds: list[str],
        orientation: str = "level",
        timestep: float = 0.001,
        library: str = "custom/fruit",
        mass_scale: float = 1.0,
        skewer: str = "custom/fruit/skewer",
        piece_scale: float = 1.0,
    ):
        """``orientation`` "level": the skewer lies along +x (tip at +x); "up": it stands tip up along +z. ``library``:
        where the pieces come from (``custom/fruit``: the benchmark's pieces), ``mass_scale`` a factor on their
        masses, ``skewer`` the skewer model (``custom/fruit/skewer``: the 5 mm stick), ``piece_scale`` the pieces'
        scene ``scale`` (1.25 in the Fruit scene)."""
        scene = ET.fromstring(
            f'<mujoco model="skewer_bench"><option timestep="{timestep}" gravity="0 0 -9.81"/><asset/>'
            '<worldbody><geom name="floor" type="plane" size="1 1 .01" rgba=".8 .8 .8 1"/></worldbody>'
            "<equality/></mujoco>"
        )
        quat = (1, 0, 0, 0) if orientation == "level" else (0.7071068, 0, -0.7071068, 0)
        src, _, _ = prepare_objaverse_object(skewer, mass=0.004, prefix="skewer_0_")
        insert_objaverse_body(scene, src, "skewer_0", SKEWER_AT, quat, free=False)
        self.kinds = list(kinds)
        world, eq = scene.find("worldbody"), scene.find("equality")
        for j, kind in enumerate(self.kinds):
            src, _, _ = prepare_objaverse_object(f"{library}/{kind}", scale=piece_scale,
                                                 mass=MASS.get(kind, 0.006) * mass_scale, prefix=f"piece_{j}_")  # fmt: skip
            park = (0.3 + 0.06 * j, 0.4, 0.05)
            insert_objaverse_body(scene, src, f"piece_{j}", park, (1, 0, 0, 0), free=True)
            ET.SubElement(world, "body", name=f"hand_{j}", mocap="true", pos=" ".join(map(str, park)))
            ET.SubElement(
                eq,
                "weld",
                name=f"grip_{j}",
                body1=f"hand_{j}",
                body2=f"piece_{j}_object",
                active="false",
                solref=".02 1",
            )  # fmt: skip  (softer than contacts: a hand that yields, not a vice)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.orientation = orientation
        mujoco.mj_forward(self.model, self.data)
        self.rule = PierceRule.from_model(self.model, self.data)
        self.axis = np.array([1.0, 0, 0]) if orientation == "level" else np.array([0, 0, 1.0])
        _, _, tip_end, _ = self.rule.stick_frame(0)
        centre = self.data.geom_xpos[self.rule.skewers[0].stick].copy()
        self.tip = centre + tip_end * self.axis
        self.steps_per_tick = max(1, round(0.02 / self.model.opt.timestep))

    def _set_piece(self, j: int, pos, quat) -> None:
        m, d = self.model, self.data
        jid = m.body(f"piece_{j}").jntadr[0]
        q, v = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        d.qpos[q : q + 3], d.qpos[q + 3 : q + 7], d.qvel[v : v + 6] = pos, quat, 0.0

    def grip(self, j: int, pos, quat=(1, 0, 0, 0)) -> None:
        """Place piece j at ``pos`` (its channel along the skewer axis unless ``quat`` says otherwise) and hold it."""
        m, d = self.model, self.data
        if self.orientation == "up" and tuple(quat) == (1, 0, 0, 0):
            quat = (0.7071068, 0, -0.7071068, 0)
        self._set_piece(j, pos, quat)
        mid = m.body(f"hand_{j}").mocapid[0]
        d.mocap_pos[mid], d.mocap_quat[mid] = pos, quat
        d.eq_active[m.equality(f"grip_{j}").id] = 1
        mujoco.mj_forward(m, d)

    def release(self, j: int) -> None:
        self.data.eq_active[self.model.equality(f"grip_{j}").id] = 0

    def move_hand(self, j: int, delta, speed: float = 0.05) -> None:
        """Move hand j by ``delta`` (m) at ``speed`` (m/s), stepping physics and the rule once per control tick."""
        m, d = self.model, self.data
        mid = m.body(f"hand_{j}").mocapid[0]
        delta = np.asarray(delta, float)
        n = max(1, int(np.linalg.norm(delta) / speed / 0.02))
        start = d.mocap_pos[mid].copy()
        for k in range(1, n + 1):
            d.mocap_pos[mid] = start + delta * k / n
            self.tick()

    def tick(self) -> None:
        for _ in range(self.steps_per_tick):
            mujoco.mj_step(self.model, self.data)
        self.rule.update(0.02)

    def wait(self, seconds: float) -> None:
        for _ in range(int(seconds / 0.02)):
            self.tick()

    def pierced(self, j: int) -> bool:
        return self.rule.pieces[j].pierced_by is not None

    def piece_pos(self, j: int) -> np.ndarray:
        return self.data.xpos[self.model.body(f"piece_{j}").id].copy()

    def push_on(self, j: int, offset=(0.0, 0.0), depth: float = 0.03, speed: float = 0.05, tilt_deg: float = 0.0):
        """Hold piece j just beyond the tip with a lateral ``offset`` (m, two axes across the skewer) and push it
        ``depth`` past the tip, then let go. Returns whether it was pierced."""
        across = np.array([[0, 1, 0], [0, 0, 1]]) if self.orientation == "level" else np.array([[1, 0, 0], [0, 1, 0]])
        start = self.tip + self.axis * 0.03 + across[0] * offset[0] + across[1] * offset[1]
        quat = (1, 0, 0, 0)
        if self.orientation == "up":
            quat = (0.7071068, 0, -0.7071068, 0)
        if tilt_deg:
            rot = np.zeros(4)
            mujoco.mju_axisAngle2Quat(rot, across[0], np.radians(tilt_deg))
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, rot, np.asarray(quat, float))
            quat = tuple(out)
        self.grip(j, start, quat)
        self.wait(0.1)
        self.move_hand(j, -self.axis * (0.03 + depth), speed)
        self.release(j)
        self.wait(0.6)
        return self.pierced(j)
