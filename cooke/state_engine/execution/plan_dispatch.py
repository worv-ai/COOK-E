"""Dispatch a temporal plan through ordinary State Engine candidate checks.

This module owns timing and instance identity, never recipe success. Predicted
phase windows guide the plan; live motion admission remains authoritative.
"""

from .temporal_plan import PlanTask, minimum_schedule


class PlanDispatch:
    def __init__(self, document):
        if document.get("version") != 1:
            raise ValueError("execution plan requires version 1")
        self.definitions = {}
        tasks = []
        for row in document["tasks"]:
            task = PlanTask(
                id=row["id"],
                duration=float(row["duration_s"]),
                actors=tuple(map(str, row.get("actors", ()))),
                after=row.get("after", {}),
                resources={k: tuple(v) for k, v in row.get("resources", {}).items()},
                earliest=float(row.get("earliest_s", 0)),
            )
            if bool(task.actors) != bool(row.get("skill")):
                raise ValueError("actor tasks require a skill; autonomous tasks have none")
            tasks.append(task)
            self.definitions[task.id] = row
        self.solution = minimum_schedule(tasks)
        self.rows = {r["id"]: r for r in self.solution["tasks"]}
        self.started, self.finished, self.active = {}, {}, {}
        self.failed = None
        self.edges = {t.id: dict(t.after) for t in tasks}
        for actor in sorted({a for t in tasks for a in t.actors}):
            ordered = [r for r in self.solution["tasks"] if r["actor"] == actor]
            for a, b in zip(ordered, ordered[1:]):
                self.edges[b["id"]][a["id"]] = 0
        resources = {k for t in tasks for k in t.resources}
        for key in resources:
            ordered = sorted(
                (t for t in tasks if key in t.resources),
                key=lambda t: (self.rows[t.id]["start_s"] + t.resources[key][0], t.id),
            )
            for a, b in zip(ordered, ordered[1:]):
                offset = a.duration - a.resources[key][1] + b.resources[key][0]
                self.edges[b.id][a.id] = min(self.edges[b.id].get(a.id, float("inf")), offset)

    def windows(self, now):
        """Earliest dispatch times under the chosen order and observed delays."""
        starts = {k: self.started.get(k, float(self.definitions[k].get("earliest_s", 0.0))) for k in self.rows}
        ends = {}
        for _ in range(len(starts) + 1):
            changed = False
            for key, row in self.rows.items():
                duration = float(self.definitions[key]["duration_s"])
                end = self.finished.get(key, starts[key] + duration)
                if key in self.started and key not in self.finished:
                    end = max(end, now)
                ends[key] = end
            for key, dependencies in self.edges.items():
                if key in self.started:
                    continue
                new = max([starts[key]] + [ends[p] - offset for p, offset in dependencies.items()])
                if new > starts[key] + 1e-8:
                    starts[key], changed = new, True
            if not changed:
                return starts, ends
        raise ValueError("temporal order contains a positive cycle")

    def candidate(self, actor, now):
        if self.failed or actor in self.active:
            return None
        starts, ends = self.windows(now)
        for key, row in self.rows.items():
            if row["actor"] is None and key not in self.started:
                if starts[key] <= now + 1e-6 and all(p in self.finished for p in self.edges[key]):
                    self.started[key] = starts[key]
            if row["actor"] is None and key in self.started and ends[key] <= now + 1e-6:
                self.finished[key] = ends[key]
        choices = [r for r in self.solution["tasks"] if r["actor"] == actor and r["id"] not in self.finished]
        if not choices:
            return None
        row = choices[0]
        key = row["id"]
        if starts[key] > now + 1e-6:
            return None
        for predecessor, offset in self.edges[key].items():
            if offset == 0 and predecessor not in self.finished:
                return None
        return dict(self.definitions[key], planned_start_s=starts[key])

    def start(self, actor, now):
        row = self.candidate(actor, now)
        if row is None:
            raise ValueError("unplanned task start")
        self.started[row["id"]] = now
        self.active[actor] = row["id"]
        return row["id"]

    def finish(self, actor, result, now):
        key = self.active.pop(actor, None)
        if key is None:
            return
        if result.get("task") != self.definitions[key]["skill"]:
            raise ValueError("executor result does not match the dispatched skill")
        if result.get("ok") is True:
            self.finished[key] = now
        else:
            self.failed = dict(id=key, actor=actor, t=now, result=result)
