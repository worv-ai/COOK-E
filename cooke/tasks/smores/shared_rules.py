"""S'mores bindings on state_rules' family dispatch, with no sandwich defaults."""

from cooke.state_engine.core.schema import AtomicTask, Recipe


def context_unknown(context):
    return frozenset()


def unknown_predicates(state):
    return frozenset() if "facts" in state else frozenset({"goal_met"})


def observed_facts(profile, state, items, containers=None, version="v7"):
    return set(state.get("facts", ()))


def manipulated_items(info):
    return set(info.get("manipulated_items", ())) | {str(info["item"])}


def resources(task, info, half=None):
    return list(info.get("resources", ()))


def remaining_quantity(profile, state, items, task):
    return 1


def grounded_task(task, info, *args, **kwargs):
    return AtomicTask(
        id=f"{info['actor']}:{task}", skill=task, possible_agents=[str(info["actor"])],
        pre=[tuple(p) for p in info["preconditions"]], success=[tuple(p) for p in info["success_conditions"]],
        resources=resources(task, info), duration=info["duration_s"], params=dict(info))


def recipe_view(profile, state, items, plans, skill_priority=(), task_times=None):
    tasks = {}
    for actor, bindings in plans.items():
        for task, info in bindings.items():
            atomic = grounded_task(task, dict(info, actor=str(actor)))
            tasks[atomic.id] = atomic
    return Recipe("smores_flat", tasks=tasks, goal=[("goal_met",)]), observed_facts(profile, state, items)


def goal_recipe(version="v7"):
    return Recipe("smores_flat", tasks={}, goal=[("goal_met",)])


def goal_facts(profile, state, **kwargs):
    return observed_facts(profile, state, {})
