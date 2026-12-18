"""Task Definition — the *structural* half of the representation.

  * the **AtomicTask** specification (precondition / effect / duration / ...),
  * the **Recipe** container (goal + atomic tasks + resources), i.e. the
    Structural Ground-Truth ("what must eventually be achieved").

Nothing here holds *runtime* state.  Runtime lives in the engine + simulator.
Keeping this split explicit is one of the things this PoC is trying to validate
(Recipe GT  vs  Runtime State).  The fact representation and predicate
vocabulary live one level down, in :mod:`core.predicates`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .predicates import (DERIVED_PREDICATES, Fact, is_location_fact,  # noqa: F401
                         objects_in, parse_pred, parse_preds, fmt)


@dataclass
class Background:
    """A background process spawned when a foreground task finishes.

    Background processes advance *time* but do **not** occupy an agent.  They may
    hold a machine resource (e.g. the rice cooker stays busy while cooking).
    """

    process: str
    duration: float
    add: list[Fact] = field(default_factory=list)
    delete: list[Fact] = field(default_factory=list)
    resource: str | None = None

    @staticmethod
    def from_yaml(d: dict | None) -> "Background | None":
        if not d:
            return None
        return Background(
            process=d["process"],
            duration=float(d["duration"]),
            add=parse_preds(d.get("add")),
            delete=parse_preds(d.get("del")),
            resource=d.get("resource"),
        )


@dataclass
class AtomicTask:
    """A single atomic action specification (structural GT, never mutated)."""

    id: str
    skill: str
    possible_agents: list[str]
    pre: list[Fact] = field(default_factory=list)
    add: list[Fact] = field(default_factory=list)
    delete: list[Fact] = field(default_factory=list)
    success: list[Fact] = field(default_factory=list)
    duration: float = 1.0
    resources: list[str] = field(default_factory=list)
    background: Background | None = None
    params: dict = field(default_factory=dict)
    joint_roles: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def from_yaml(task_id: str, d: dict) -> "AtomicTask":
        add = parse_preds(d.get("add"))
        success = parse_preds(d.get("success")) or list(add)
        roles = dict(((d.get("joint") or {}).get("roles")) or {})
        default_agents = list(roles) if roles else ["human", "robot"]
        return AtomicTask(
            id=task_id,
            skill=d.get("skill", task_id),
            possible_agents=list(d.get("possible_agents", default_agents)),
            joint_roles=roles,
            pre=parse_preds(d.get("pre")),
            add=add,
            delete=parse_preds(d.get("del")),
            success=success,
            duration=float(d.get("duration", 1.0)),
            resources=list(d.get("resources", [])),
            background=Background.from_yaml(d.get("background")),
            params=dict(d.get("params", {})),
        )

    @property
    def is_joint(self) -> bool:
        """True if this task occupies more than one agent simultaneously."""
        return len(self.joint_roles) > 1

    def required_agents(self) -> list[str]:
        """Agents that must ALL be free and are ALL occupied by this task.

        Empty for an ordinary task — there the single performing agent is
        decided by the scheduler, not by the Task Definition.
        """
        return list(self.joint_roles) if self.is_joint else []

    def role_of(self, agent: str) -> str | None:
        return self.joint_roles.get(agent)

    def describe_roles(self) -> str:
        return ", ".join(f"{a}={r}" for a, r in sorted(self.joint_roles.items()))

    def objects(self) -> set[str]:
        """Every object this task mentions in pre / add / del.

        Used to decide whether a scene change is *collateral* (the running task
        never referenced the object) and to build an agent's attention set.
        """
        return objects_in(list(self.pre) + list(self.add) + list(self.delete))

    def placed_object(self) -> str | None:
        """The object this task relocates — the first location fact it adds."""
        for f in self.add:
            if is_location_fact(f):
                return f[1]
        return None

    def located_objects_in_pre(self, among: set[str] | None = None) -> set[str]:
        """Objects whose *location* this task requires, optionally filtered."""
        objs = {f[1] for f in self.pre if is_location_fact(f)}
        return objs if among is None else objs & among


@dataclass
class Recipe:
    """Structural ground truth: goal + atomic task library + declared resources.

    This object is *immutable at runtime*.  Perturbations never touch it.
    """

    name: str
    goal: list[Fact]
    tasks: dict[str, AtomicTask]
    resources: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    recovery: dict[str, AtomicTask] = field(default_factory=dict)
    tie_rank: dict[str, int] = field(default_factory=dict)

    def task(self, task_id: str) -> AtomicTask:
        if task_id in self.tasks:
            return self.tasks[task_id]
        return self.recovery[task_id]

    def runtime_tasks(self) -> dict[str, AtomicTask]:
        """Normal tasks + recovery pool — what the engine may make executable.

        Normal tasks first (declaration order) so recovery skills never win a
        tie against a normal task.
        """
        return {**self.tasks, **self.recovery}


    def producers_of(self, fact: Fact) -> list[str]:
        """Which atomic tasks add ``fact`` (a causal producer)."""
        return [t.id for t in self.tasks.values() if fact in t.add
                or (t.background and fact in t.background.add)]

    def base_predicate_types(self) -> set[str]:
        """Distinct base predicate *names* referenced anywhere in the recipe."""
        names: set[str] = set()
        for f in self.goal:
            names.add(f[0])
        for t in self.tasks.values():
            for f in list(t.pre) + list(t.add) + list(t.delete):
                if f[0] not in DERIVED_PREDICATES:
                    names.add(f[0])
            if t.background:
                for f in list(t.background.add) + list(t.background.delete):
                    names.add(f[0])
        return names


