"""Scratch native garnish-drop forecasts, never live state or task evidence.

Copy model and complete integration data, release only the copied free body,
and retain the benchmark contact policy. Other actors' current held/contact
exceptions are delegated to the live filter. Coefficients and live arrays stay
unchanged. Controls remain at the snapshot; future actor decisions are unknown.
"""

import copy
import time

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from cooke.evaluation.food_support import audit_stack, direct_support


def actor_geoms(model):
    actor = np.zeros(model.ngeom, dtype=bool)
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        while body:
            if model.body(body).name in ('base', 'other__base'):
                actor[geom] = True
                break
            body = int(model.body_parentid[body])
    return actor


def visual_geoms(model, name):
    body = model.body('prop_'+name).id
    root = int(model.body_rootid[body])
    geoms = [g for g in range(model.ngeom)
             if int(model.body_rootid[model.geom_bodyid[g]]) == root
             and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
             and model.geom_group[g] <= 2 and model.geom_rgba[g, 3] >= .5
             and '_cream_' not in (model.geom(g).name or '')]
    if not geoms:
        raise ValueError('forecast requires an opaque visual mesh for '+name)
    return geoms


def visual_cloud(model, data, geoms):
    parts = []
    for geom in geoms:
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        parts.append(data.geom_xpos[geom]
                     + model.mesh_vert[start:start+count] @ data.geom_xmat[geom].reshape(3, 3).T)
    return np.concatenate(parts)


class DropForecast:
    def __init__(self, model, data, item, base, lower, *, assume_unheld_actor_policy=False,
                 support_cream=False, stack_plate=None):
        self.source_model = model
        self.model = copy.copy(model)
        self.seed = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.seed, self.model, data)
        self.item, self.base, self.lower = item, base, lower
        self.support_cream = support_cream
        self.stack_plate = stack_plate
        self.stack_names = [base, *([lower] if lower != base else []), item]
        self.stability_dofs = []
        if stack_plate is not None:
            for name in dict.fromkeys([stack_plate, *self.stack_names]):
                body = self.model.body('prop_'+name).id
                joint = int(self.model.body_jntadr[body])
                if joint >= 0 and self.model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                    self.stability_dofs.append(int(self.model.jnt_dofadr[joint]))
        self.body = self.model.body('prop_'+item).id
        joint = int(self.model.body_jntadr[self.body])
        if joint < 0 or self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('forecasted garnish must be a free body')
        self.qpos = int(self.model.jnt_qposadr[joint])
        self.dof = int(self.model.jnt_dofadr[joint])
        self.base_body = self.model.body('prop_'+base).id
        self.base_geoms = visual_geoms(self.model, base)
        self.item_geoms = visual_geoms(self.model, item)
        self.actor = actor_geoms(self.model)
        root = int(self.model.body_rootid[self.body])
        self.released = self.model.body_rootid[self.model.geom_bodyid] == root
        self.native_filter = mujoco.get_mjcb_contactfilter()
        self.assumed_policy = assume_unheld_actor_policy
        if self.actor.any() and self.native_filter is None and not assume_unheld_actor_policy:
            raise ValueError('the live contact policy or an explicit recorded-policy assumption is required')

    def _filter(self, model, data, first, second):
        if model is self.model:
            if ((self.actor[first] and self.released[second])
                    or (self.actor[second] and self.released[first])):
                return 1
            if self.native_filter is not None:
                return self.native_filter(self.source_model, data, first, second)
            if self.assumed_policy:
                return int(self.actor[first] != self.actor[second])
            return 0
        return self.native_filter(model, data, first, second) if self.native_filter else 0

    def evaluate(self, offset_xy=(0., 0.), *, min_s=1., max_s=2.):
        offset = np.asarray(offset_xy, dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all() or np.max(np.abs(offset)) > .005:
            raise ValueError('forecast offsets must be finite XY within5mm')
        if not 0 < min_s <= max_s <= 4.:
            raise ValueError('forecast horizon must be within0..4s')
        if mujoco.get_mjcb_contactfilter() is not self.native_filter:
            raise RuntimeError('contact policy changed while preparing the forecast')
        data = mujoco.MjData(self.model)
        mujoco.mj_copyData(data, self.model, self.seed)
        data.qpos[self.qpos:self.qpos+2] += offset
        data.qvel[self.dof:self.dof+6] = 0.
        elapsed, stable_for = 0., 0.
        started = time.perf_counter()
        mujoco.set_mjcb_contactfilter(self._filter)
        try:
            mujoco.mj_forward(self.model, data)
            chunk = max(1, round(.02/self.model.opt.timestep))
            while elapsed < max_s-1e-9:
                mujoco.mj_step(self.model, data, nstep=chunk)
                elapsed += chunk*self.model.opt.timestep
                linear = float(np.linalg.norm(data.qvel[self.dof:self.dof+3]))
                angular = float(np.linalg.norm(data.qvel[self.dof+3:self.dof+6]))
                stack_linear = max([linear, *(float(np.linalg.norm(data.qvel[a:a+3]))
                                              for a in self.stability_dofs)])
                stack_angular = max([angular, *(float(np.linalg.norm(data.qvel[a+3:a+6]))
                                                for a in self.stability_dofs)])
                stable_for = (stable_for+chunk*self.model.opt.timestep
                              if stack_linear < .005 and stack_angular < .1 else 0.)
                if elapsed >= min_s-1e-9 and stable_for >= .1:
                    break
            mujoco.mj_forward(self.model, data)
            rotation = data.xmat[self.base_body].reshape(3, 3)
            origin = data.xpos[self.base_body]
            base = ((visual_cloud(self.model, data, self.base_geoms)-origin) @ rotation)[:, :2]
            item = ((visual_cloud(self.model, data, self.item_geoms)-origin) @ rotation)[:, :2]
            hull = ConvexHull(base)
            margins = -((item @ hull.equations[:, :2].T)+hull.equations[:, 2])
            margins /= np.linalg.norm(hull.equations[:, :2], axis=1)
            support = direct_support(self.model, data, self.item, self.lower, cream=self.support_cream)
            stack = (audit_stack(self.model, data, self.stack_plate, self.stack_names, cream=True)
                     if self.stack_plate is not None else None)
            cream_gaps = ([contact['gap_m'] for layer in stack['layers'] if layer['cream']
                           for contact in layer['contacts']] if stack else [])
            return dict(offset_xy_m=offset.tolist(), minimum_visual_margin_m=float(margins.min()),
                        direct_support=support['supported'], stable=stable_for >= .1,
                        cream_support_required=self.support_cream,
                        invalid_support_penetration=support['invalid_penetration'],
                        minimum_support_gap_m=min((c['gap_m'] for c in support['contacts']), default=None),
                        stack_support_required=self.stack_plate is not None,
                        stack_supported=stack['valid'] if stack else None,
                        minimum_stack_cream_gap_m=min(cream_gaps, default=None),
                        stack_layers=[dict(upper=layer['upper'], lower=layer['lower'], supported=layer['supported'],
                                           cream=layer['cream'], invalid_penetration=layer['invalid_penetration'],
                                           minimum_gap_m=min((c['gap_m'] for c in layer['contacts']), default=None))
                                      for layer in stack['layers']] if stack else [],
                        stack_linear_speed_m_s=stack_linear, stack_angular_speed_rad_s=stack_angular,
                        linear_speed_m_s=linear, angular_speed_rad_s=angular,
                        forecast_s=elapsed, physics_dt_s=float(self.model.opt.timestep),
                        wall_s=time.perf_counter()-started, snapshot_time_s=float(self.seed.time),
                        predicted_position_m=data.xpos[self.body].tolist(),
                        actual_state_changed=False, full_rollout_proven=False)
        finally:
            mujoco.set_mjcb_contactfilter(self.native_filter)
