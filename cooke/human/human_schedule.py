"""Human Agent scheduling over State Engine observations and grounded recipe tasks.

Only observations establish facts. We never call engine.apply or symbolic time simulation.
Actor-qualified task IDs allow each person's dry plan to bind different objects/resources.
"""

from cooke.state_engine.core.policy import BaselineBranchPolicy, Preferences

from cooke.tasks.sandwich.state import recipe_view, resources, slot_resource
from cooke.tasks.state_rules import loading_resources, manipulated_items


def pending_dependencies(info, facts):
    """A bound transfer's unmet later-phase conditions, including while approaching."""
    return {tuple(fact) for fact in info.get("wait_for", ())} - facts


def reservations(executors):
    """The live reservations used by both candidate queries and task starts."""
    occupied, committed, loading = set(), {}, set()
    for skills in executors:
        current = skills.current
        if current is not None:
            task = current["task"]
            info = current.get("recipe_info", current["info"])
            occupied.update(resources(task, info))
            committed[task] = committed.get(task, 0) + 1
            if task.startswith("ToastBread_"):
                loading.add(info["heater"])
        elif getattr(skills, "pending_pnp_fallback", None) is not None:
            occupied.update(manipulated_items(skills.pending_pnp_fallback[1]))
    return occupied, committed, loading


def schedule(
    humans, profile, sk, paused=(), *, select=True, skill_priority=(), task_times=None, dispatch=None, now=0.0
):
    """One shared scheduling decision for all idle actors, using real skill bindings."""
    plans, busy, blocked = {}, set(), {}
    phase_details = {}
    occupied, committed_work, loading_halves = reservations([skills for _, skills, _ in humans])
    agents = [str(i) for i in range(len(humans))]
    snapshots = {}
    for _, skills, _ in humans:
        if id(skills.engine) not in snapshots:
            snapshots[id(skills.engine)] = skills.engine.snapshot()
    snapshot_ids = {actor: snapshots[id(skills.engine)].snapshot_id for actor, (_, skills, _) in zip(agents, humans)}
    chosen, display, all_resources, commands = {}, {}, {}, {}
    per_slot, ranked, facts_by_actor = {}, {}, {}
    reserved_items, reserved_slots = set(), set()
    first = humans[0][1]
    _, observed_facts = recipe_view(profile, snapshots[id(first.engine)].observed, first.scene.items, {})
    waiting_on = {}

    def missing_dependencies(info):
        return pending_dependencies(info, observed_facts)

    def reserve_dependencies(actor, info):
        for dependency in missing_dependencies(info):
            waiting_on.setdefault(dependency, set()).add(actor)

    def reserve_work(task):
        committed_work[task] = committed_work.get(task, 0) + 1

    for actor, (_, skills, _) in zip(agents, humans):
        skills.scene.schedule_profile = profile
        skills.scene.schedule_peers = [ss for _, ss, _ in humans if ss is not skills]
        if actor in paused:
            busy.add(actor)
        if not skills.running() and getattr(skills, "pending_pnp_fallback", None) is not None:
            if select:
                busy.add(actor)
            pending_info = skills.pending_pnp_fallback[1]
            reserved_items.update(manipulated_items(pending_info))
        if skills.running():
            busy.add(actor)
            info = skills.current.get("recipe_info", skills.current["info"])
            reserve_dependencies(actor, info)
            reserved_items.update(manipulated_items(info))
            if info.get("slot") is not None:
                reserved_slots.add(slot_resource(info["slot"]))
    facts = set(observed_facts)
    for actor, (_, skills, _) in zip(agents, humans):
        if actor in busy:
            continue
        half = sk.heater_key(skills.scene)
        observed = snapshots[id(skills.engine)].observed
        plans[actor], blocked[actor] = {}, {}
        pending = getattr(skills, "pending_pnp_fallback", None)
        own_items = manipulated_items(pending[1]) if pending else set()
        peer_occupied, _, _ = reservations(skills.scene.schedule_peers)
        own_only = own_items - peer_occupied
        actor_occupied = occupied - own_only
        skills.scene.reserved_items = reserved_items - own_only
        skills.scene.reserved_slots = set(reserved_slots)
        skills.scene.occupied_resources = set(actor_occupied)
        planner = getattr(getattr(skills, "adapter", None), "plan", None) or sk.plan
        retry_blocked = getattr(skills, "retry_blocked_until", None) or {}
        for task in skills.tasks:
            until = retry_blocked.get(task)
            if until is not None and float(skills.data.time) < until:
                blocked[actor][task] = (
                    "given up while the partner held it; tried again once the way is clear"
                    if until == float("inf")
                    else f"its recovery ran out; tried again from simulation time {until:.1f} s"
                )
                continue
            saved = dict(skills.human.grab_points), dict(skills.human.group)
            slot_present = hasattr(skills.scene, "last_slot_xy")
            last_slot = getattr(skills.scene, "last_slot_xy", None)
            try:
                if pending and task == pending[0]:
                    try:
                        info, reason = skills.pending_plan()
                    except (ValueError, RuntimeError, KeyError) as exc:
                        raise sk.SkillError(str(exc)) from exc
                    if reason:
                        blocked[actor][task] = reason
                        continue
                else:
                    phases, info = planner(task, skills.scene, skills.human)
                    phase_details[actor, task] = phases
                unavailable = set(map(str, paused))
                exhausted = [
                    dep
                    for dep in missing_dependencies(info)
                    if not (set(agents) - waiting_on.get(dep, set()) - unavailable - {actor})
                ]
                if exhausted and not getattr(skills.scene, "robot_partner_present", False):
                    blocked[actor][task] = "keep an actor available to establish: " + ", ".join(
                        " ".join(dep) for dep in sorted(exhausted)
                    )
                    continue
                plans[actor][task] = dict(info, actor=getattr(skills.scene, "actor_label", "person"))
            except sk.SkillError as exc:
                blocked[actor][task] = str(exc)
            finally:
                skills.human.grab_points, skills.human.group = saved
                if slot_present:
                    skills.scene.last_slot_xy = last_slot
                else:
                    skills.scene.__dict__.pop("last_slot_xy", None)
        recipe, facts = recipe_view(
            profile, observed, skills.scene.items, {actor: plans[actor]}, skill_priority, task_times
        )
        executable = []
        for tid, task in recipe.tasks.items():
            result = skills.engine.start_evaluation(
                task.skill,
                plans[actor][task.skill],
                snapshots[id(skills.engine)],
                occupied=actor_occupied | loading_resources(task.skill, half, loading_halves),
                committed=committed_work,
            )
            blocked[actor][task.skill] = "" if result.satisfied is True else result.reason
            if result.satisfied is True:
                executable.append(tid)
        all_resources.update({k: t.resources for k, t in recipe.tasks.items()})
        from cooke.tasks.state_rules import task_documents

        policy = BaselineBranchPolicy(recipe)
        if task_documents()[0].get("policies", {}).get("tie_break") == "seeded_random":
            import os
            import random

            from cooke.tasks.canape.schedule import CanapeBranchPolicy, slot_options

            if not hasattr(skills, "canape_selector_rng"):
                seed = int(os.environ.get("BENCHMARK_SEED", "0"))
                skills.canape_selector_rng = random.Random(f"canape:{seed}:{actor}")
            policy = CanapeBranchPolicy(recipe, skills.canape_selector_rng)
            ranked[actor] = [recipe.task(tid).skill for tid in policy.equally_ranked(actor, executable)]
            per_slot[actor] = slot_options(observed, plans[actor], blocked[actor])
        facts_by_actor[actor] = sorted(facts)
        display[actor] = dict(executable=executable, chosen=None)
        if not select:
            continue
        planned = dispatch.candidate(actor, now) if dispatch is not None else None
        waiting = {tid: sorted(missing_dependencies(plans[actor][recipe.task(tid).skill])) for tid in executable}
        ready = [tid for tid in executable if not waiting[tid]]
        if dispatch is None:
            selected = policy.select(actor, ready or executable, Preferences())
        else:
            selected = next(
                (
                    tid
                    for tid in executable
                    if planned
                    and recipe.task(tid).skill == planned["skill"]
                    and (
                        not planned.get("role")
                        or planned["role"]
                        == (
                            plans[actor][recipe.task(tid).skill].get("role")
                            or ("top" if observed.get("sandwich", {}).get("bottom") else "bottom")
                        )
                    )
                ),
                None,
            )
        display[actor] = dict(
            executable=executable,
            offered=executable,
            chosen=selected,
            reason=(
                "temporal plan"
                if dispatch is not None
                else (
                    "phase readiness, then measured duration"
                    if task_times
                    else "phase readiness, then baseline ordering"
                )
            ),
            planned=planned,
            waiting_for=waiting,
            ready=ready,
            duration_s={tid: recipe.task(tid).duration for tid in executable},
        )
        if selected is not None:
            chosen[actor] = selected
            task = recipe.task(selected)
            info = plans[actor][task.skill]
            reserve_work(task.skill)
            if task.skill.startswith("ToastBread_"):
                loading_halves.add(half)
            reserve_dependencies(actor, info)
            commands[actor] = dict(
                type="start_task",
                task_id=task.skill,
                duration_s=None,
                binding=info.get("item"),
                decision_snapshot_id=snapshot_ids[actor],
            )
            occupied.update(task.resources)
            reserved_items.update(manipulated_items(info))
            if info.get("slot") is not None:
                reserved_slots.add(slot_resource(info["slot"]))
    from .human_skills import plan_details

    trace = dict(
        candidate_details={
            actor: {
                task: (getattr(getattr(humans[int(actor)][1], "adapter", None), "details", None) or plan_details)(
                    humans[int(actor)][1].scene, info, task, phase_details.get((actor, task), ()),
                    **({"snapshot": snapshots[id(humans[int(actor)][1].engine)]}
                       if getattr(humans[int(actor)][1].engine, "canape_cfg", None) is not None else {}),
                )
                for task, info in actor_plans.items()
                if not blocked[actor].get(task)
            }
            for actor, actor_plans in plans.items()
        },
        chosen=chosen,
        snapshot_ids=snapshot_ids,
        skill_priority=list(skill_priority),
        task_times=task_times,
        display=display,
        facts=sorted(facts),
        busy=sorted(busy),
        occupied=sorted(occupied),
        resources=all_resources,
        slot_options=per_slot,
        candidate_bindings={actor: {task: {key: value for key, value in info.items()
                                         if key in ("item", "place", "target", "on", "bowl", "tool", "slot", "actor")
                                         and isinstance(value, (str, int, float, bool, type(None)))}
                                   for task, info in actor_plans.items()}
                            for actor, actor_plans in plans.items()} if per_slot else {},
        equally_ranked_tasks=ranked,
        facts_by_actor=facts_by_actor,
        deferred_waiters={" ".join(k): sorted(v) for k, v in waiting_on.items()},
    )
    return commands, blocked, trace


def exception_prompt(actor, people, profile, *, all_choices=False):
    import json
    from cooke.human.human_policy import TARGET_SELECTION

    from cooke.tasks.state_rules import task_documents

    doc = task_documents()[0]
    canape = doc.get("family") == "canape"
    dish = "the shared canape menu" if canape else "one shared sandwich"
    recipe_description = (
        {key: doc[key] for key in ("slots", "canapes", "serving", "cheese", "goal") if key in doc}
        if canape else {k: profile[k] for k in ('bread', 'toast', 'cheese', 'fillings', 'pickled', 'sauces', 'must_not') if k in profile}
    )
    completion = (
        "Track every slot independently. Complete all nine canapes: three salmon on plate_1, "
        "three shrimp on plate_2, and three hamcheese on plate_3. Different slots may advance "
        "in any interleaving; do not finish one menu or all bases before considering other "
        "currently feasible actions. Release all items and satisfy the physical evaluator. "
        "human_engine.slot_options describes every slot at this decision snapshot; "
        "equally_ranked_tasks is a policy tie set, not a proof of global optimality."
        if canape else "The finished sandwich must match this recipe, be released on the serving plate, and satisfy the physical evaluator. No hidden preference is involved."
    )

    role = (
        "You choose EVERY next skill or wait decision. The State Engine only filters feasibility; it does not assign a task. Choose one action that advances the shared recipe using the current state and image."
        if all_choices
        else "The State Engine normally assigns and executes skills without calling you. You are called only because an exception was detected. Choose ONE response to that exception, then control returns to the State Engine."
    )
    history = (
        "You are called whenever you are idle after a skill or a timed wait. History contains your previous choices. No engine proposal is supplied."
        if all_choices
        else "assigned_command is the engine's proposal, not an action already executed. History contains exception calls only, not every normal engine decision."
    )
    decision = (
        "Choose the next useful task, a justified recovery, or a bounded wait. You are responsible for the order of all skills."
        if all_choices
        else "Select a feasible retry, recovery, or independent useful task. You may keep the engine proposal if appropriate."
    )
    return f"""You are human {actor + 1} of {people} human(s) completing {dish}. There is no robot.
{role}

Shared recipe: {json.dumps(recipe_description, sort_keys=True)}
{completion}

INPUT
exception_reasons lists detected problems, if any. Current simulator facts and the current overhead image describe what is actually present. You may use these exact facts as the human proxy.
last_executor_result and recent_executor_results describe applied actions and their outcomes. A completed skill does not imply that the recipe condition was achieved.
{history}
partner_activity lists actions currently running. Previous responses are fallible assessments, not measurements.
human_engine.available_tasks contains the actions allowed NOW. blocked_tasks gives the reasons other actions cannot start. available_skill_definitions describes the available skills.

DECISION
Describe the current state briefly. {decision} Select only from available_tasks. Do not repeat a failed action merely because it was previously selected; explain what currently makes the retry reasonable.
Do not interfere with a running partner action, invent a skill, change the recipe, waive a completion condition, or claim an unobserved effect. Do not infer that bread is cooked merely because it was put in the toaster.
Use wait only when an ongoing action or timed process can resolve the problem, or when no feasible recovery is available. In the latter case explicitly state that limitation. Wait at most 5 simulation seconds. Do not abandon the whole task.
Use stop only if the actual physical full goal is already satisfied. The evaluator, not your claim, determines success.
If another human is present, partner_message may contain one short useful sentence. With one human it must be null. Do not narrate detailed arm or finger motions.

{TARGET_SELECTION}

OUTPUT
Return exactly one JSON object, without markdown:
{{"goal_complete": false, "assessment": "brief observed problem", "partner_work": [], "intent": "chosen response", "command": {{"type": "start_task", "task_id": "an exact ID from available_tasks", "duration_s": null}}, "partner_message": null}}
partner_work lists relevant partner jobs with task, status and evidence strings and reserved_tasks containing skill IDs that would overlap that partner job; use [] when working alone or no partner job is relevant.
For wait use command={{"type":"wait","task_id":null,"duration_s":5}}. For stop use command={{"type":"stop","task_id":null,"duration_s":null}}. Do not output a sequence of future commands."""


def state_exceptions(state, previous_steps, facts, assignments, busy):
    """Observable anomalies; ordinary waiting for a partner/heater is not an exception."""
    reasons = []
    if ("incorrect_assembly",) in facts:
        reasons.append("current assembly violates the recipe or was closed prematurely")
    steps = {k for k, v in state.get("steps", {}).items() if v.get("now")}
    lost = previous_steps - steps
    if lost:
        reasons.append("previously observed conditions no longer hold: " + ", ".join(sorted(lost)))
    appliance_busy = any(v.get("toasting") or v.get("popping") for v in state.get("toaster", {}).values())
    if not assignments and not busy and not appliance_busy and "served" not in steps:
        reasons.append("no executable assignment and no active person or appliance process")
    return reasons, steps
