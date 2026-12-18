"""부착 재료의 중심과 바닥을 하나의 IK 경로에서 추적한다."""

import numpy as np


class ContinuousSlice:
    """각 IK 프레임에서 현재 회전에 따른 음식 형상을 사용한다.

    live 물체나 attachment는 수정하지 않는다. 작은 IK 잔차는 같은 계획
    안에서 보상하며, 실행 경로의 지지면 여유 검사는 HeldSlicePath가 맡는다.
    """

    def __init__(self, points, pinch, rotation, target, geometry=None,
                 descent_start=0.0, duration_s=4.0, warm_start_only=False, hand_keep_out=True,
                 guarded_joint_steps=False, waist_half_width_rad=None):
        points = np.asarray(points, float)
        self.local = (points - pinch) @ rotation
        self.start = self.feature(points)
        self.target = np.asarray(target, float)
        self.command = np.asarray(pinch, float).copy()
        self.previous = -1.0
        self.bias = np.zeros(3)
        self.last_desired = None
        self.geometry = geometry
        self.descent_start, self.duration_s = descent_start, duration_s
        self.warm_start_only, self.hand_keep_out = warm_start_only, hand_keep_out
        self.guarded_joint_steps = guarded_joint_steps
        self.joint_step_backtracks = []
        self.waist_fit_limits = {}
        if waist_half_width_rad is not None:
            if (not np.isfinite(waist_half_width_rad) or waist_half_width_rad <= 0
                    or geometry is None or not guarded_joint_steps):
                raise ValueError('guarded native geometry and positive finite waist interval required')
            human = geometry.human
            for name in ('torso_waist_yaw', 'torso_waist_pitch', 'torso_waist_roll'):
                centre = float(human.body.ik.d.qpos[human.body.ik._qadr(name)])
                self.waist_fit_limits[name] = (centre-waist_half_width_rad,
                                              centre+waist_half_width_rad)

    def _solve_frame(self, body, request):
        if not self.waist_fit_limits:
            return self._solve_frame_with_proxies(body, request)
        existed = hasattr(body.ik, 'extra_joint_limits')
        old = getattr(body.ik, 'extra_joint_limits', None)
        limits = dict(old or {})
        for name, (lower, upper) in self.waist_fit_limits.items():
            if name in limits:
                lo, hi = limits[name]
                lower, upper = max(lower, lo), min(upper, hi)
            if lower >= upper:
                raise ValueError('empty additional waist IK interval: '+name)
            limits[name] = (lower, upper)
        body.ik.extra_joint_limits = limits
        try:
            return self._solve_frame_with_proxies(body, request)
        finally:
            if existed:
                body.ik.extra_joint_limits = old
            else:
                del body.ik.extra_joint_limits

    def _solve_frame_with_proxies(self, body, request):
        if not self.warm_start_only and self.hand_keep_out:
            return body.solve(request)
        from cooke.human import human_retarget as ik

        original_recovery, original_spheres = ik.RECOVER_ERROR, body.ik.spheres
        try:
            if self.warm_start_only:
                ik.RECOVER_ERROR = float("inf")
            if not self.hand_keep_out:
                selected = dict(original_spheres)
                for side in request:
                    forearm = body.ik.m.body(f"{side}_lower_arm_pitch").id
                    selected[side] = [sphere for sphere in original_spheres[side] if sphere[0] == forearm]
                body.ik.spheres = selected
            return body.solve(request)
        finally:
            ik.RECOVER_ERROR, body.ik.spheres = original_recovery, original_spheres

    @staticmethod
    def feature(points):
        lo, hi = points.min(0), points.max(0)
        return np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]

    def goal(self, body, side, progress):
        u = float(np.clip(progress, 0, 1))
        blend = u**3 * (10 - 15 * u + 6 * u**2)
        pinch = body.pinch(side)
        offsets = self.local @ body.hand_rotation(side).T
        desired = self.start + blend * (self.target - self.start)
        down = float(np.clip((u - self.descent_start) / (1 - self.descent_start), 0, 1))
        down = down**3 * (10 - 15 * down + 6 * down**2)
        desired[2] = self.start[2] + down * (self.target[2] - self.start[2])
        actual = self.feature(offsets + pinch) if self.geometry is None else self.feature(self.geometry(body))
        ideal = pinch + desired - actual
        if u < self.previous:
            self.bias[:] = 0
            self.last_desired = None
        if self.last_desired is not None:
            self.bias = np.clip(self.bias + .25 * (self.last_desired - actual), -.030, .030)
        self.command = ideal + self.bias
        self.last_desired = desired.copy()
        self.previous = u
        return self.command.copy()

    def solve(self, body, targets):
        """Reject an unsafe IK candidate before recording it, preserving the speed cap."""
        if self.geometry is None:
            self._solve_frame(body, targets)
            return targets
        import copy

        saved, start = body.save(), body.joints()
        request = {side: point.copy() for side, point in targets.items()}
        floor = self.target[2] - .004
        ik = getattr(body, 'ik', None)
        maximum_step = getattr(ik, 'max_step', None)
        scales = (1., .5, .25, .125) if self.guarded_joint_steps and maximum_step is not None else (1.,)
        for attempt in range(6):
            full_step_bottom = None
            for scale in scales:
                if attempt or scale != 1.:
                    body.restore(copy.deepcopy(saved))
                try:
                    if maximum_step is not None:
                        ik.max_step = maximum_step * scale
                    self._solve_frame(body, request)
                finally:
                    if maximum_step is not None:
                        ik.max_step = maximum_step
                bottom = self.geometry.minimum_between(start, body.joints(), body)
                if full_step_bottom is None:
                    full_step_bottom = bottom
                if not np.isfinite(bottom):
                    body.restore(copy.deepcopy(saved))
                    raise ValueError("non-finite native slice path")
                if bottom >= floor - 1e-10:
                    if scale < 1.:
                        self.joint_step_backtracks.append(dict(progress=self.previous, scale=scale,
                                                               cap_rad=maximum_step * scale,
                                                               minimum=bottom, floor=floor))
                    return request
            for point in request.values():
                point[2] += floor - full_step_bottom + .002
        body.restore(copy.deepcopy(saved))
        raise ValueError("no safe native slice frame within six height candidates")

    def arrival_goals(self, targets):
        """Command compensation is not a physical arrival or engaged-hand target."""
        return {side: np.asarray(point) - self.bias for side, point in targets.items()}


class NativeSliceGeometry:
    """계획된 관절을 실행 모델의 FK로 읽어 planner/native 형상 차이를 보존한다."""

    def __init__(self, human, guard):
        self.human, self.guard = human, guard
        guard.scratch.qpos[:] = human.data.qpos

    def __call__(self, body):
        return self.points(body.joints())

    def points(self, joints):
        import mujoco

        h, guard = self.human, self.guard
        data = guard.scratch
        data.qpos[guard.qadr] = joints
        data.qpos[h.base_adr] = h.natural.base_q(h.natural.stance())
        data.qpos[h.leg_adr] = h.hold_legs
        mujoco.mj_kinematics(h.model, data)
        hand = h.hand_body[guard.side]
        points = guard.points @ data.xmat[hand].reshape(3, 3).T + data.xpos[hand]
        return np.array([h.frame.point(point) for point in points])

    def minimum_between(self, start, end, body):
        count = max(1, int(np.ceil(np.max(np.abs(end - start)) / .01)))
        return min(float(self.points(start + u * (end - start))[:, 2].min())
                   for u in np.linspace(0, 1, count + 1))
