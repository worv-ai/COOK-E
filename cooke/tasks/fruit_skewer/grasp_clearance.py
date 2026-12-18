"""Read-only native hand/prop screening for fruit pickup candidates."""

import mujoco
import numpy as np

from cooke.evaluation.native_distance import native_distance_queries


class PinchClearance:
    """Place actual collision shapes in scratch data; never advance live physics."""

    def __init__(self, scene, human, side):
        self.scene = scene
        self.model = scene.model
        self.data = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.data, self.model, scene.data)
        self.hand = np.asarray(human.hand_geoms[side], dtype=int)
        self.wrist = human.hand_body[side]
        parent = int(self.model.body_parentid[self.wrist])
        housings = []
        while parent and self.model.body(parent).name in (f"{side}_hand_roll", f"{side}_hand_yaw"):
            housings.extend(np.flatnonzero((self.model.geom_bodyid == parent)
                            & ((self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0))))
            parent = int(self.model.body_parentid[parent])
        self.hand = np.unique(np.r_[self.hand, np.asarray(housings, dtype=int)])
        self.initial_qpos = self.data.qpos.copy()
        self.pinch = human.natural.index_pinches[side]
        self.joints = [int(self.model.joint(self.pinch.prefix + name).qposadr[0])
                       for name in self.pinch.names]
        spread_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                       self.pinch.prefix + finger + "J4")
                      for finger in ("FF", "MF", "RF", "LF")]
        self.spread_joints = [int(self.model.jnt_qposadr[j]) for j in spread_ids if j >= 0]
        self.local = {}
        self.obstacles = {}
        self.body_gaps = {}
        self.human = human
        self.side = side
        self.prop_geoms = set(int(g) for name in scene.items for g in scene.geoms(name))
        self.prop_geoms.update(g for g in range(self.model.ngeom)
                              if (self.model.body(int(self.model.body_rootid[self.model.geom_bodyid[g]])).name or "")
                              .startswith("prop_")
                              and (self.model.geom_contype[g] or self.model.geom_conaffinity[g]))
        robot = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_rig")
        if robot >= 0:
            bodies = {robot}
            for body in range(robot + 1, self.model.nbody):
                if int(self.model.body_parentid[body]) in bodies:
                    bodies.add(body)
            self.prop_geoms.update(g for g in range(self.model.ngeom)
                                   if int(self.model.geom_bodyid[g]) in bodies
                                   and (self.model.geom_contype[g] or self.model.geom_conaffinity[g]))

    def trajectory_gap(self, frames, joint_names, carried, holding_side, margin=.005, *, allow_hand_contact=(),
                       check_carried_environment=False):
        """Screen generated joint frames, moving the held stick with its wrist.

        Uses scratch physical-scene kinematics. This is a prediction; live
        contact auditing still decides whether the executed action was clean.
        """
        model, data = self.model, self.data
        addresses = np.asarray([int(model.joint(n).qposadr[0]) for n in joint_names])
        root = model.body("base").id
        bodies = {root}
        for body in range(root + 1, model.nbody):
            if int(model.body_parentid[body]) in bodies:
                bodies.add(body)
        hands = set(g for geoms in self.human.hand_geoms.values() for g in geoms)
        body_ids = np.asarray([g for g in range(model.ngeom)
                               if int(model.geom_bodyid[g]) in bodies and g not in hands
                               and (model.geom_contype[g] or model.geom_conaffinity[g])], dtype=int)
        peer = "l" if self.side == "r" else "r"
        self_obstacles = np.asarray(sorted(set(self.human.hand_geoms.get(peer, ())) | {
            int(g) for g in body_ids
            if (model.body(int(model.geom_bodyid[g])).name or "").startswith(("torso_", peer + "_"))
            or int(model.geom_bodyid[g]) == root}), dtype=int)
        props = np.asarray([g for name in carried for g in self.scene.geoms(name)], dtype=int)
        mine = self.human.body.held.get(self.side)
        excluded = set(self.scene.geoms(mine)) if mine in self.scene.items else set()
        obstacles = np.asarray(sorted(self.prop_geoms - excluded), dtype=int)
        permitted = set(g for name in allow_hand_contact for g in self.scene.geoms(name))
        fingers = np.asarray(sorted(set(self.hand) & set(self.human.hand_geoms[self.side])), dtype=int)
        housings = np.asarray(sorted(set(self.hand) - set(fingers)), dtype=int)
        hand_pairs = ([(fingers, np.asarray(sorted(set(obstacles) - permitted), dtype=int)),
                       (housings, obstacles)] if permitted else [(self.hand, obstacles)])
        if check_carried_environment:
            fixed = np.asarray(sorted(set(obstacles) - set(props)), dtype=int)
            holding_hand = np.asarray(self.human.hand_geoms[holding_side], dtype=int)
            hand_pairs.extend([(props, fixed), (holding_hand, fixed)])
        holder = self.human.hand_body[holding_side]
        initial_rotation = self.scene.data.xmat[holder].reshape(3, 3)
        initial_position = self.scene.data.xpos[holder].copy()
        result = dict(gap_mm=1000 * margin, frame=None, geometry=None)
        with native_distance_queries(model):
            for index, joints in enumerate(frames):
                data.qpos[:] = self.initial_qpos
                data.qpos[addresses] = joints
                mujoco.mj_kinematics(model, data)
                rotation = data.xmat[holder].reshape(3, 3) @ initial_rotation.T
                translation = data.xpos[holder] - rotation @ initial_position
                data.geom_xpos[props] = self.scene.data.geom_xpos[props] @ rotation.T + translation
                data.geom_xmat[props] = np.einsum(
                    "ij,njk->nik", rotation, self.scene.data.geom_xmat[props].reshape(-1, 3, 3)).reshape(-1, 9)
                for left, right in [(body_ids, props), *hand_pairs, (self.hand, self_obstacles)]:
                    ids = np.r_[left, right]
                    rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
                    centres = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotations, model.geom_aabb[ids, :3])
                    extents = np.einsum("nij,nj->ni", np.abs(rotations), model.geom_aabb[ids, 3:])
                    split = len(left)
                    near = np.all(np.abs(centres[:split, None] - centres[None, split:]) <=
                                  extents[:split, None] + extents[None, split:] + margin, axis=2)
                    for a, b in np.argwhere(near):
                        ga, gb = int(left[a]), int(right[b])
                        gap = float(mujoco.mj_geomDistance(model, data, ga, gb, margin, None))
                        if gap * 1000 < result["gap_mm"]:
                            result = dict(gap_mm=gap * 1000, frame=index,
                                          geometry=[model.geom(g).name or model.body(int(model.geom_bodyid[g])).name
                                                    for g in (ga, gb)])
        return result

    def carried_body_gap(self, carried, arm_joints, margin=.005, carried_transform=None):
        """Check the solved torso/arms against carried props before stepping.

        The body and carried props share the same subsequent stance transform,
        so their relative clearance is invariant under that transform. Finger
        geometry is checked separately; the holding hand's grip is intentional.
        """
        transform_key = (() if carried_transform is None else
                         tuple(np.r_[np.asarray(carried_transform[0]).ravel(), carried_transform[1]]))
        key = float(margin), tuple(carried), tuple(sorted(arm_joints.items())), transform_key
        if key in self.body_gaps:
            return self.body_gaps[key]
        root = self.model.body("base").id
        bodies = {root}
        for body in range(root + 1, self.model.nbody):
            if int(self.model.body_parentid[body]) in bodies:
                bodies.add(body)
        hands = set(g for geoms in self.human.hand_geoms.values() for g in geoms)
        body_ids = np.asarray([g for g in range(self.model.ngeom)
                               if int(self.model.geom_bodyid[g]) in bodies and g not in hands
                               and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])], dtype=int)
        props = np.asarray([g for name in carried for g in self.scene.geoms(name)], dtype=int)
        self.data.qpos[:] = self.initial_qpos
        for name, value in arm_joints.items():
            self.data.qpos[int(self.model.joint(name).qposadr[0])] = value
        mujoco.mj_kinematics(self.model, self.data)
        self.data.geom_xpos[props] = self.scene.data.geom_xpos[props]
        self.data.geom_xmat[props] = self.scene.data.geom_xmat[props]
        if carried_transform is not None:
            rotation, translation = carried_transform
            self.data.geom_xpos[props] = self.scene.data.geom_xpos[props] @ rotation.T + translation
            self.data.geom_xmat[props] = np.einsum(
                "ij,njk->nik", rotation, self.scene.data.geom_xmat[props].reshape(-1, 3, 3)).reshape(-1, 9)
        ids = np.r_[body_ids, props]
        rotation = self.data.geom_xmat[ids].reshape(-1, 3, 3)
        centres = self.data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotation, self.model.geom_aabb[ids, :3])
        extents = np.einsum("nij,nj->ni", np.abs(rotation), self.model.geom_aabb[ids, 3:])
        split = len(body_ids)
        near = np.all(np.abs(centres[:split, None] - centres[None, split:]) <=
                      extents[:split, None] + extents[None, split:] + margin, axis=2)
        best = margin
        with native_distance_queries(self.model):
            for a, b in np.argwhere(near):
                best = min(best, float(mujoco.mj_geomDistance(
                    self.model, self.data, int(body_ids[a]), int(props[b]), margin, None)))
        self.body_gaps[key] = best
        return best

    def geometry(self, closure, arm_joints=None):
        key = closure, tuple(sorted((arm_joints or {}).items()))
        if key not in self.local:
            self.data.qpos[:] = self.initial_qpos
            for name, value in key[1]:
                self.data.qpos[int(self.model.joint(name).qposadr[0])] = value
            self.data.qpos[self.spread_joints] = 0.
            self.data.qpos[self.joints] = self.pinch.joints(closure)
            mujoco.mj_kinematics(self.model, self.data)
            wrist_r = self.data.xmat[self.wrist].reshape(3, 3)
            positions = ((self.data.geom_xpos[self.hand] - self.data.xpos[self.wrist]) @ wrist_r
                         - self.pinch.at(closure)[0])
            rotations = np.einsum("ij,njk->nik", wrist_r.T,
                                  self.data.geom_xmat[self.hand].reshape(-1, 3, 3))
            self.local[key] = positions, rotations
        return self.local[key]

    def gap(self, item, point, rotation, closure, margin=.005, *, arm_joints=None,
            carried=(), carried_transform=None, heights=(0., .01, .04, .10, .20), relaxed=None):
        """Minimum signed gap over the straight descent, capped at ``margin``.

        ``relaxed``: optional (geom ids, metres) added to the measured distance of those obstacles (an explicit,
        caller-chosen allowance, e.g. bowl rims for the scripted person's practical rule); default: none."""
        self.last_gap_detail = None
        if item not in self.obstacles:
            mine = set(self.scene.geoms(item)) if item in self.scene.items else set()
            ids = np.asarray(sorted(self.prop_geoms - mine), dtype=int)
            self.obstacles[item] = ids
        obstacles = self.obstacles[item]
        positions, local_r = self.geometry(float(closure), arm_joints)
        self.data.geom_xpos[obstacles] = self.scene.data.geom_xpos[obstacles]
        self.data.geom_xmat[obstacles] = self.scene.data.geom_xmat[obstacles]
        if carried_transform is not None:
            turn, translation = carried_transform
            ids = np.asarray([g for name in carried if name != item for g in self.scene.geoms(name)], dtype=int)
            self.data.geom_xpos[ids] = self.scene.data.geom_xpos[ids] @ turn.T + translation
            self.data.geom_xmat[ids] = np.einsum(
                "ij,njk->nik", turn, self.scene.data.geom_xmat[ids].reshape(-1, 3, 3)).reshape(-1, 9)
        rotations = self.data.geom_xmat[obstacles].reshape(-1, 3, 3)
        centres = self.data.geom_xpos[obstacles] + np.einsum(
            "nij,nj->ni", rotations, self.model.geom_aabb[obstacles, :3])
        extents = np.einsum("nij,nj->ni", np.abs(rotations), self.model.geom_aabb[obstacles, 3:])
        world_r = np.einsum("ij,njk->nik", rotation, local_r)
        hand_extents = np.einsum("nij,nj->ni", np.abs(world_r), self.model.geom_aabb[self.hand, 3:])
        self.data.geom_xmat[self.hand] = world_r.reshape(-1, 9)
        best = margin
        with native_distance_queries(self.model):
            for height in heights:
                positions_w = positions @ rotation.T + point + [0., 0., height]
                self.data.geom_xpos[self.hand] = positions_w
                hand_centres = positions_w + np.einsum("nij,nj->ni", world_r, self.model.geom_aabb[self.hand, :3])
                near = np.all(np.abs(hand_centres[:, None] - centres[None]) <=
                              hand_extents[:, None] + extents[None] + margin, axis=2)
                for a, b in np.argwhere(near):
                    hand, obstacle = int(self.hand[a]), int(obstacles[b])
                    distance = float(mujoco.mj_geomDistance(
                        self.model, self.data, hand, obstacle, margin, None))
                    if relaxed is not None and obstacle in relaxed[0]:
                        distance = min(margin, distance + relaxed[1])
                    if distance < best:
                        best = distance
                        self.last_gap_detail = dict(
                            hand=self.model.geom(hand).name or self.model.body(int(self.model.geom_bodyid[hand])).name,
                            obstacle=self.model.geom(obstacle).name or self.model.body(int(self.model.geom_bodyid[obstacle])).name,
                            height_m=float(height), gap_mm=round(best * 1000, 3))
        return best
