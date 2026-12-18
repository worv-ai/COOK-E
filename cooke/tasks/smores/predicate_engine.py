"""Observed task adapters using the shared predicate engine, without symbolic effects."""

from dataclasses import replace

from cooke.state_engine.core.engine import RuntimeContext, StateEngine as PredicateEngine, StateSnapshot


class ObservedTaskRules:
    """A task supplies observed facts and grounded atomics; evaluation stays shared."""

    def snapshot(self, scope="live"):
        if scope != "live":
            return StateSnapshot({}, "unknown", snapshot_id=f"{scope}:unsupported")
        observed, facts = self.observe()
        return StateSnapshot(observed, scope, frozenset(facts), frozenset(), f"{scope}:{observed['tick']}")

    def goal(self, profile=None, final=True, snapshot=None):
        snapshot = snapshot or self.snapshot()
        return PredicateEngine(self.recipe).evaluate(self.recipe.goal, snapshot)

    def start_evaluation(self, task, info, snapshot=None, *, occupied=(), committed=()):
        snapshot = snapshot or self.snapshot()
        atomic = self.ground_task(str(info["actor"]), task, info, snapshot.observed)
        conditions = [*atomic.pre, *(("available", resource) for resource in atomic.resources)]
        return PredicateEngine(self.recipe).evaluate(
            conditions,
            snapshot,
            RuntimeContext([], occupied_resources=set(occupied)),
            **{key: info.get(key) for key in ("execution_id", "attempt_id")},
        )

    def task_evaluation(self, task, info, scope="live", snapshot=None, **kwargs):
        snapshot = snapshot or self.snapshot(scope)
        if snapshot.scope != scope:
            snapshot = replace(snapshot, scope="unknown")
        atomic = self.ground_task(str(info["actor"]), task, info, snapshot.observed)
        return PredicateEngine(self.recipe).evaluate(
            atomic.success, snapshot, **{key: info.get(key) for key in ("execution_id", "attempt_id")}
        )
