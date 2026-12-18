"""Explicit human-only installation of the V45 stacking behavior.

The shared executor and robot paths do not import or install this scope.
All interventions retain their measured-release and actor-ownership checks.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from functools import wraps
import mujoco

from cooke.tasks.canape import skills as canape_skills
from cooke.human import human_skills
from .base_release_readiness import ready
from .topping_release_readiness import ready as topping_ready
from .base_pose import assist
from .bond_support import HumanBondSupport
from cooke.evaluation import placement
from cooke.tasks.state_base import StateBase
from .oracle_grasp_contacts import install as install_oracle_grasp
from .tomato_release_gate import wrapped as tomato_release_gate
from .cracker_release_gate import wrapped as cracker_release_gate
from .cracker_approach_waypoints import wrapped as cracker_approach_waypoints
from .flat_topping_approach import wrapped as flat_topping_approach
from cooke.tasks.canape import slice_motion as canape_slice_motion
from cooke.tasks.canape import bowl_motion as canape_bowl_motion


def collaboration_task_assist(assist):
    """Collaboration recovery re-lays a piece on its canape (ShiftBase/ShiftCanape: a base on its plate, RealignLayer: a topping
    on the layer below). Give that release the same human release assistance as the placement it repeats, by the
    placement's task name. Human-only runs never start these tasks."""
    def wrapped(model, data, state, task_doc, task, item, anchor, *, actor=''):
        kind, _, place = str(task).partition('_')
        if kind in ('ShiftBase', 'ShiftCanape', 'RealignLayer', 'RestoreLayer') and item:
            ingredient = item.split('_h_')[0].split('_r_')[0]
            task = 'Place' + ''.join(p.capitalize() for p in ingredient.split('_')) + '_' + place
        return assist(model, data, state, task_doc, task, item, anchor, actor=actor)
    wrapped.__dict__.update(getattr(assist, '__dict__', {}))
    return wrapped


assist_pickplace_release = collaboration_task_assist(assist)


@contextmanager
def human_stack_scope():
    """Use measured-neighbor targeting and release-pose assistance in one runner."""
    owners = []
    grasp_owners = []
    observe = StateBase._canape
    prepare = human_skills.HumanTaskExecutor.prepare
    grasp_checked = set()

    @wraps(prepare)
    def canape_human_prepare(executor, *args, **kwargs):
        if executor not in grasp_checked:
            installed = install_oracle_grasp(executor, canape_skills._doc())
            if installed is not None:
                grasp_owners.append(installed)
            grasp_checked.add(executor)
        return prepare(executor, *args, **kwargs)

    @wraps(observe)
    def canape_observation(engine, *args, **kwargs):
        owner = getattr(placement.supported_bodies, '__self__', None)
        if isinstance(owner, HumanBondSupport):
            if owner not in owners:
                owners.append(owner)
            return owner.scoped_observer(observe)(engine, *args, **kwargs)
        return observe(engine, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(canape_slice_motion, 'lay_slice',
                                        cracker_approach_waypoints(cracker_release_gate(canape_slice_motion.lay_slice))))
        stack.enter_context(patch.object(canape_bowl_motion, 'bowl_place',
                                        flat_topping_approach(tomato_release_gate(canape_bowl_motion.bowl_place))))
        stack.enter_context(patch.object(canape_skills, 'base_release_ready', ready))
        stack.enter_context(patch.object(canape_skills, 'topping_release_ready', topping_ready))
        stack.enter_context(patch.object(StateBase, '_canape', canape_observation))
        stack.enter_context(patch.object(human_skills.HumanTaskExecutor, 'prepare', canape_human_prepare))
        try:
            yield owners
        finally:
            for policy, owner in grasp_owners:
                if mujoco.get_mjcb_contactfilter() is policy.callback:
                    policy.release(owner)
                else:
                    with patch.object(policy, 'record_change', None):
                        policy.release(owner)
