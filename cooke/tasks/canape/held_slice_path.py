"""부착된 슬라이스 하강의 FK 경로 검사. live 상태와 물리 계수는 변경하지 않는다."""

import math

import mujoco
import numpy as np


class HeldSlicePath:
    """현재 파지 형상을 관절·base 경로에 운반해 지지면 관통을 사전에 거절한다.

    관절 간격은 최대0.01rad/m로 나눠 검사한다. 실제 drive 추종까지 보장하는
    검사는 아니므로 실행 사이의 실제 최저점 확인도 유지해야 한다.
    """

    def __init__(self, human, scene, item, surface):
        self.human, self.item, self.surface = human, item, surface
        self.scratch = mujoco.MjData(human.model)
        self.qadr = np.array([int(human.model.joint(n).qposadr[0]) for n in human.body.names])
        side = human.holding(item)
        wrist, rotation = human._hand_pose(side)
        from cooke.kitchen.props import geom_points

        self.points = (geom_points(scene.model, scene.data, scene.geoms(item)) - wrist) @ rotation
        self.side = side

    def __call__(self, frames):
        h, d = self.human, self.scratch
        d.qpos[:] = h.data.qpos
        indices = [self.qadr, h.base_adr, h.leg_adr]
        addresses = np.concatenate(indices)
        actual = h.data.qpos[addresses].copy()
        previous = np.concatenate([h.target, h.hold_base, h.hold_legs])
        pending = h.natural.pending
        for k, frame in enumerate(frames):
            base = (
                pending[0][k]
                if pending is not None and len(pending[0]) == len(frames)
                else h.hold_base
            )
            legs = (
                pending[1][k]
                if pending is not None and pending[1] is not None and len(pending[1]) == len(frames)
                else h.hold_legs
            )
            goal = np.concatenate([frame, base, legs])
            for start in [actual, previous] if k == 0 else [previous]:
                count = max(1, int(math.ceil(float(np.max(np.abs(goal - start))) / 0.01)))
                for u in np.linspace(0, 1, count + 1):
                    d.qpos[addresses] = start + u * (goal - start)
                    mujoco.mj_kinematics(h.model, d)
                    hand = h.hand_body[self.side]
                    points = self.points @ d.xmat[hand].reshape(3, 3).T + d.xpos[hand]
                    bottom = float(points[:, 2].min())
                    if not np.isfinite(bottom) or bottom < float(self.surface()) + 0.002:
                        return (
                            f"held slice path below support clearance at frame {k}: {bottom:.6f} m"
                        )
            previous = goal
        return None
