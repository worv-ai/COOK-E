"""Native scene and Human setup for the campaign's s'mores episodes."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import yaml

from cooke.human.contact_rules import ContactPolicy
from cooke.runtime.physics_guard import PhysicsGuard
from cooke.runtime.run_spec import ROOT
from cooke.human.human_agent import HumanAgent
from cooke.tasks.smores.adapter import SmoresAdapter, SmoresTaskExecutor
from cooke.tasks.smores.task import FlatRules, SPEC
from cooke.tasks.smores.scene import build_scene


class SharedFlatRules(FlatRules):
    """Native observations exposed to the common executor, without symbolic effects."""

    containers = {}
    profile = {}
    state = None

    def observe(self):
        observed, facts = super().observe()
        observed["holders"] = {}
        self.state = observed
        return observed, facts


def setup(out, spec, condition="solo"):
    overlay = spec.get("scene_overlay")
    cracker = spec.get("cracker_variant")
    layout = spec.get("scene_layout")
    overrides = dict(**({"heater_overlay": overlay} if overlay else {}),
                     **({"cracker_variant": cracker} if cracker else {}),
                     **({"mat_layout": layout} if layout else {}))
    scene = build_scene(spec["scenario"], Path(out) / "scene" / "scene.xml", variant="flat",
                        overrides=overrides or None)
    resolved = yaml.safe_load(scene.with_suffix(".resolved.yaml").read_text())["resolved"]
    n_target = int(resolved["counts"]["target"])
    layout_recipe = resolved.get("mat_layout") or {}
    if layout_recipe and bool(spec.get("smores_top_cracker", True)) != bool(layout_recipe["top_cracker"]):
        raise ValueError(f"scene layout {layout_recipe['id']} needs task.smores.top_cracker: "
                         f"{str(bool(layout_recipe['top_cracker'])).lower()}")
    from cooke.runtime import shared_physics
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.ctrl[:] = model.key("home").ctrl
    shared_physics.apply(model)
    mujoco.mj_forward(model, data)
    models = [model]
    if condition == "pair":
        from scripts.run.smores.pair import build
        model, other, data, scene = build(scene, resolved, float(model.opt.timestep))
        for view in (model, other):
            shared_physics.apply(view)
        mujoco.mj_forward(model, data)
        models = [model, other]
    sides = ("human", "robot") if condition in ("collab", "pair") else ("human",)
    options = dict(top_cracker=bool(spec.get("smores_top_cracker", True)))
    runtime = SPEC.runtime_factory(model=model, data=data, resolved=resolved,
                                    surface=resolved["worktop_world_z_m"], spec=SPEC, N=n_target, K=4, sides=sides,
                                    process=options)
    if condition != "pair":
        policy = ContactPolicy(model)
        actor = dict(id="0", side="human", kind="human", model=model, current=None, observed={},
                     paused=False, contact_policy=policy)
        rules = SharedFlatRules(runtime, [actor], SPEC)
        adapter = SmoresAdapter(runtime, rules, actor)
        executor = SmoresTaskExecutor(model, data, rules, {}, contact_policy=policy, actor_id="human", adapter=adapter)
        runtime.actors = [actor]
        actor["executor"] = executor
        rules.observe()
        agent = HumanAgent(executor, {}, catalogue=executor.tasks, scheduler="greedy")
        return SimpleNamespace(scene=scene, resolved=resolved, model=model, data=data, runtime=runtime,
                               policy=policy, rules=rules, executor=executor, actor=actor, agent=agent,
                               actors=[actor], models=models, idle_ctrl=data.ctrl.copy(), hold={}, worst_pen={})
    policy = ContactPolicy(model, views=models[1:])
    actors = [dict(id=str(i), side=("human", "robot")[i], kind="human", model=view,
                   current=None, observed={}, paused=False, contact_policy=policy,
                   mirror_models=tuple(m for m in models if m is not view), hold={}, next_decision=0.)
              for i, view in enumerate(models)]
    rules = SharedFlatRules(runtime, actors, SPEC)
    runtime.actors = actors
    from cooke.human.scripted_human import _subtree
    for actor in actors:
        adapter = SmoresAdapter(runtime, rules, actor)
        executor = SmoresTaskExecutor(actor["model"], data, rules, {}, contact_policy=policy,
                                     actor_id="human" + actor["id"], adapter=adapter)
        controlled = _subtree(actor["model"], actor["model"].body("base").id)
        for physical in models:
            physical.body_gravcomp[controlled] = actor["model"].body_gravcomp[controlled]
        actor["executor"] = executor
        actor["agent"] = HumanAgent(executor, {}, catalogue=executor.tasks, scheduler="greedy")
    rules.observe()
    if any(not np.array_equal(m.body_gravcomp, model.body_gravcomp) for m in models):
        raise ValueError("Human gravity compensation differs between physical name views")
    import json
    (Path(out) / "pair-actuation.json").write_text(json.dumps(dict(
        compiled_compensated_bodies=int(model.ngravcomp),
        runtime_compensated_body_ids={a["id"]: np.flatnonzero(a["model"].body_gravcomp).tolist() for a in actors},
        all_name_views_match=True,
        scope="Human bodies only; task material properties checked in pair-layout.json"), indent=2))
    actor = actors[0]
    return SimpleNamespace(scene=scene, resolved=resolved, model=model, data=data, runtime=runtime,
                           policy=policy, rules=rules, executor=actor["executor"], actor=actor, agent=actor["agent"],
                           actors=actors, models=models, idle_ctrl=data.ctrl.copy(), hold=actor["hold"],
                           worst_pen={})


def physics_guard(c):
    """The context's guard (physics_guard): every step of its data goes through it, so the first bad-state warning or
    clock rewind restores the last valid state and raises PhysicsFailure (the run's stop infra_error_physics)."""
    guard = c.__dict__.get("_physics_guard")
    if guard is None or guard.data is not c.data or guard.model is not c.model:
        guard = c._physics_guard = PhysicsGuard(c.model, c.data, time_origin_s=0.0)
    return guard


def pair_physics(c, *, paused=False, robot_controls=None):
    """H+H: each Human drives only its own joints, named in its own view; ids are shared by both views.
    ``paused``: one flag for both (the scripted pair never pauses), or one per person (two model persons)."""
    c.data.ctrl[:] = c.idle_ctrl
    flags = list(paused) if isinstance(paused, (list, tuple)) else [paused] * len(c.actors)
    for actor, flag in zip(c.actors, flags):
        actor["executor"].before_physics(actor["hold"], float(c.data.time), paused=flag)
        key = "_pair_joint_actuators_" + actor["id"]
        cached = c.__dict__.get(key)
        if cached is None or cached[0] is not actor["model"]:
            by_joint = {}
            for actuator in range(c.model.nu):
                index = int(c.model.actuator_trnid[actuator, 0])
                if index >= 0:
                    by_joint.setdefault(actor["model"].joint(index).name, []).append(actuator)
            cached = c.__dict__[key] = (actor["model"], by_joint)
        for joint, value in actor["hold"].items():
            for actuator in cached[1].get(joint, ()):
                c.data.ctrl[actuator] = value
    for actuator, value in (robot_controls or {}).items():
        c.data.ctrl[actuator] = value
    physics_guard(c).step()
    for actor in c.actors:
        actor["executor"].after_physics()
    c.runtime.advance_thermal(float(c.data.time))


def physics(context, *, paused=False, robot_controls=None):
    c = context
    if len(getattr(c, "actors", None) or ()) > 1:
        return pair_physics(c, paused=paused, robot_controls=robot_controls)
    c.data.ctrl[:] = c.idle_ctrl
    c.executor.before_physics(c.hold, float(c.data.time), paused=paused)
    cached = getattr(c, "_native_joint_actuators", None)
    if cached is not None and cached[0] is not c.model:
        c._native_joint_actuators = cached = None
    if c.hold:
        if cached is None:
            by_joint = {}
            for actuator in range(c.model.nu):
                index = int(c.model.actuator_trnid[actuator, 0])
                if index >= 0:
                    by_joint.setdefault(c.model.joint(index).name, []).append(actuator)
            cached = c._native_joint_actuators = (c.model, by_joint)
        for joint, value in c.hold.items():
            for actuator in cached[1].get(joint, ()):
                c.data.ctrl[actuator] = value
    for actuator, value in (robot_controls or {}).items():
        c.data.ctrl[actuator] = value
    physics_guard(c).step()
    c.executor.after_physics()
    c.runtime.advance_thermal(float(c.data.time))


def solo_command(context):
    """Keep the task-authored deadline selector; common engine filters feasibility."""
    c = context
    available = c.agent.candidates()
    plans = {}
    for task, why in available.items():
        if not why:
            _, plans[task] = c.executor.adapter.plan(task, c.executor.scene, c.executor.human)
    state = c.rules.snapshot().observed
    recipe, _ = c.rules.recipe_view({}, state, c.rules.items, {"0": plans})
    eligible = [tid for tid, atomic in recipe.tasks.items()
                if c.rules.start_evaluation(atomic.skill, atomic.params).satisfied is True]
    chosen = c.rules.select(recipe, "0", eligible, state)
    if chosen is None:
        return None
    atomic = recipe.task(chosen)
    return dict(type="start_task", task_id=atomic.skill, binding=atomic.params["item"])


RECIPE_TEXT = "configs/tasks/smores/prompts/recipe.md"
COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}
RECIPE_HEADER = "Shared recipe (both partners receive exactly this specification): "


def recipe_options(runtime):
    return dict(top_cracker=bool(getattr(runtime, "top_cracker_enabled", True)))


def task_goal(runtime):
    """Shared public recipe text given to both Human and Robot, for the selected recipe option, count and heater."""
    description = runtime.package["task"]["goal"]["description"].strip()
    n = int(getattr(runtime, "N", 4))
    if n != 4:
        if "make four s'mores" not in description:
            raise ValueError("task goal description no longer states the count as 'make four s'mores'")
        description = description.replace("make four s'mores", f"make {COUNT_WORDS[n]} s'mores")
    return RECIPE_HEADER + description + "\n\n" + (ROOT / RECIPE_TEXT).read_text().strip()
