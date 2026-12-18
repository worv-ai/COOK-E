"""Human policy, shared scheduling, and execution of the selected skill."""

from dataclasses import asdict

from cooke.human.human_schedule import schedule
from .recipe_policy import choose


class HumanAgent:
    """Keep the person's decision state alongside its policy and skill executor."""

    def __init__(
        self,
        executor,
        profile,
        *,
        catalogue=None,
        reach=None,
        policy=None,
        mode=None,
        scheduler=None,
        plate_guard=None,
        task_times=None,
    ):
        self.executor = executor
        self.profile = profile
        self.catalogue = executor.tasks if catalogue is None else catalogue
        self.reach = {} if reach is None else reach
        self.policy = policy
        self.mode = mode
        self.scheduler = scheduler
        self.plate_guard = plate_guard
        self.task_times = task_times
        self.scheduling = None
        self.start_result = None
        self.retry_command = None
        self.candidate_details = {}
        self.object_marks = None
        self.inspection_task = None
        self.inspection = None

    def enable_inspection(self, render_model):
        from .object_marks import ObjectMarks

        self.object_marks = ObjectMarks(self.executor.scene, render_model)

    def request_inspection(self, task):
        if self.object_marks is None or task not in self.catalogue:
            return "inspection requires a task from the skill catalogue and camera support"
        self.inspection_task = task
        return None

    def begin_inspection(self):
        self.inspection = None
        if self.inspection_task is not None:
            self.object_marks.begin(self.executor.scene, self.inspection_task)
            return self.object_marks
        return None

    def finish_inspection(self, observation):
        observation["target_inspection_available"] = self.object_marks is not None
        if self.inspection_task is None:
            self.inspection = None
            return
        task = self.inspection_task
        rows = []
        available = observation.get("human_engine", {}).get("available_tasks", [])
        blocked = observation.get("human_engine", {}).get("blocked_tasks", {})
        snapshot = self.executor.engine.snapshot()
        for number in sorted(self.object_marks.visible):
            item = self.object_marks.target(number)
            reason = (
                (blocked.get(task) or "task is not currently offered")
                if task not in available
                else self.target_reason(task, item, snapshot)
            )
            rows.append(dict(self.object_marks.rows[number], eligible=not reason, reason=reason))
        self.inspection = dict(
            task_id=task,
            objects=rows,
            legend="H: held by you; P: held by partner; R: reserved; A: in assembly. Badges can coexist. "
            "Eligibility is for this task at this observation. Unbadged does not imply reachable.",
        )
        observation["target_inspection"] = self.inspection
        self.inspection_task = None

    def target_reason(self, task, item, snapshot=None):
        """Probe the existing bound motion and engine admission without starting it."""
        from cooke.human.human_skills import plan, SkillError

        skills = self.executor
        if skills.running():
            return "a skill is running; finish or interrupt it before starting another"
        if self.plate_guard:
            reason = self.plate_guard.human_reason(task)
            if reason:
                return reason
        saved = dict(skills.human.grab_points), dict(skills.human.group)
        slot_present = hasattr(skills.scene, "last_slot_xy")
        last_slot = getattr(skills.scene, "last_slot_xy", None)
        start_result = self.start_result
        try:
            planner = getattr(getattr(skills, "adapter", None), "plan", None) or plan
            _, info = planner(task, skills.scene, skills.human, item)
            return self._start_check({}, task, info, snapshot=snapshot) or ""
        except (SkillError, ValueError) as exc:
            return str(exc)
        finally:
            skills.human.grab_points, skills.human.group = saved
            self.start_result = start_result
            if slot_present:
                skills.scene.last_slot_xy = last_slot
            else:
                skills.scene.__dict__.pop("last_slot_xy", None)

    @staticmethod
    def schedule(
        humans, profile, skills, paused=(), *, select=True, skill_priority=(), task_times=None, dispatch=None, now=0.0
    ):
        """Choose assignments jointly, reserving the same objects and destinations."""
        return schedule(
            humans,
            profile,
            skills,
            paused,
            select=select,
            skill_priority=skill_priority,
            task_times=task_times,
            dispatch=dispatch,
            now=now,
        )

    def candidates(self, *, peers=None, paused=()):
        """Filter executor binding/reach diagnostics, applying recipe rules only for the greedy scheduler."""
        skills = self.executor
        if self.scheduler == "greedy":
            from cooke.human import human_skills

            humans = [(skills.model, skills, {})] if peers is None else peers
            _, candidates, self.scheduling = self.schedule(humans, self.profile, human_skills, paused, select=False)
            actor = next(str(i) for i, (_, executor, _) in enumerate(humans) if executor is skills)
            permitted = candidates.get(actor, {})
            details = self.scheduling.get("candidate_details", {}).get(actor, {})
            current = skills.current
            absent = (
                f"{current['task']} is still running; a new task can start after this execution ends"
                if current is not None
                else "not in shared recipe candidates"
            )
            available = {task: permitted.get(task, absent) for task in self.catalogue}
        else:
            available = {task: why for task, why in skills.available().items() if task in self.catalogue}
            details = getattr(skills, "available_details", {})
        if self.plate_guard is not None:
            for task, why in list(available.items()):
                if not why:
                    available[task] = self.plate_guard.human_reason(task) or ""
        self.candidate_details = {
            task: dict(description=self.catalogue[task], **details.get(task, {}))
            for task, why in available.items()
            if not why
        }
        if self.task_times is not None:
            for task, detail in self.candidate_details.items():
                role = detail.get("role")
                key = f"{task}:{role}" if role else task
                duration = self.task_times["durations_s"].get(key)
                samples = self.task_times.get("samples", {}).get(key, [])
                detail["human_duration"] = dict(
                    estimate_s=duration,
                    observed_range_s=(
                        [min(s["elapsed_s"] for s in samples), max(s["elapsed_s"] for s in samples)]
                        if samples
                        else None
                    ),
                    sample_count=len(samples),
                )
        return available

    def recipe_choice(self, available):
        """Select the existing solo recipe policy using authoritative completion."""
        skills = self.executor
        state = skills.engine.state
        toaster = state.get("toaster") or {}
        halves = {key: value for key, value in toaster.items() if "/" in key}
        running = skills.current["task"] if skills.current else None
        return choose(
            self.profile,
            state["sandwich"],
            halves or toaster or None,
            available,
            running,
            skills.engine.goal(final=False).satisfied is True,
        )

    def decide(self, observation, images, engine_command=None):
        """Ask the configured human model using the established prompt and history."""
        result = self.policy.decide(observation, images, engine_command=engine_command)
        if (
            isinstance(result, dict)
            and isinstance(result.get("command"), dict)
            and "decision_snapshot_id" in observation
        ):
            result["command"]["decision_snapshot_id"] = observation["decision_snapshot_id"]
        command = result.get("command") if isinstance(result, dict) else None
        if isinstance(command, dict) and command.get("type") == "start_task":
            definitions = observation.get("available_skill_definitions") or observation.get("human_engine", {}).get(
                "available_skill_definitions", {}
            )
            offered = definitions.get(command.get("task_id"), {})
            if command.get("target_mark") is not None:
                if not self.inspection or self.inspection["task_id"] != command.get("task_id"):
                    raise ValueError("explicit target requires the current task inspection")
                command["binding"] = self.object_marks.target(command["target_mark"])
            elif isinstance(offered, dict) and offered.get("item"):
                command["binding"] = offered["item"]
        return result

    def _start_check(self, command, task, info, snapshot=None):
        from cooke.human.human_skills import heater_key
        from cooke.human.human_schedule import reservations
        from cooke.tasks.state_rules import loading_resources

        engine = self.executor.engine
        if snapshot is None:
            engine.observe()
            snapshot = engine.snapshot()
        command["start_snapshot_id"] = snapshot.snapshot_id
        info["start_snapshot_id"] = snapshot.snapshot_id
        if "decision_snapshot_id" in command:
            info["decision_snapshot_id"] = command["decision_snapshot_id"]
        info["actor"] = getattr(self.executor.scene, "actor_label", "person")
        occupied, committed, loading_halves = reservations(getattr(self.executor.scene, "schedule_peers", ()))
        occupied.update(loading_resources(task, heater_key(self.executor.scene), loading_halves))
        result = engine.start_evaluation(task, info, snapshot, occupied=occupied, committed=committed)
        self.start_result = result
        command["start_evaluation"] = asdict(result)
        return None if result.satisfied is True else result.reason

    def start(self, command, available=None):
        """Start a selected task through its skill executor, preserving its binding."""
        self.start_result = None
        task = command["task_id"]
        pending = getattr(self.executor, "pending_pnp_fallback", None)
        if command.get("target_mark") is not None:
            if self.object_marks is None or self.inspection is None or self.inspection["task_id"] != task:
                return "request a current target inspection first"
            try:
                item = self.object_marks.target(command["target_mark"])
            except ValueError as exc:
                return str(exc)
            if command.get("binding") != item:
                return "selected mark and execution binding disagree"
        if available is not None:
            why = available.get(task, "not in candidates")
            if why:
                return why
        if self.executor.running():
            return f"{self.executor.current['task']} is still running"
        if pending and task == pending[0]:
            if command.get("binding") not in (None, pending[1].get("item")):
                return "the pending recovery targets a different item; query current candidates"
            return self.retry()
        why = self.plate_guard.human_reason(task) if self.plate_guard else None
        if why is None:
            if self.scheduler == "greedy" or command.get("target_mark") is not None:
                error = self.executor.start(
                    task, command.get("binding"), start_check=lambda task, info: self._start_check(command, task, info)
                )
                if error is None and self.executor.current is not None:
                    self.executor.current.update(
                        {key: command[key] for key in ("decision_snapshot_id", "start_snapshot_id") if key in command}
                    )
                    command.update({key: self.executor.current.get(key) for key in ("execution_id", "attempt_id")})
            else:
                error = self.executor.start(task, command.get("binding"))
            if error is None and pending:
                self.executor.pending_pnp_fallback = None
                command["replaced_pending_recovery"] = dict(
                    task_id=pending[0], item=pending[1].get("item"), execution_id=pending[1].get("execution_id")
                )
            return error
        return why

    def retry(self):
        """Revalidate the existing fallback plan, retaining its original decision."""
        self.start_result = None
        pending = self.executor.pending_pnp_fallback
        self.retry_command = None
        if pending is None:
            return self.executor.start_pending_pnp_fallback()
        task, info = pending
        command = dict(type="start_task", task_id=task, binding=info.get("item"))
        if "decision_snapshot_id" in info:
            command["decision_snapshot_id"] = info["decision_snapshot_id"]
        self.retry_command = command
        if self.plate_guard is not None:
            reason = self.plate_guard.human_reason(task)
            if reason:
                command["admission"] = reason
                return reason
        if self.scheduler != "greedy":
            return self.executor.start_pending_pnp_fallback()
        try:
            probe, reason = self.executor.pending_plan()
        except (ValueError, RuntimeError, KeyError) as exc:
            self.executor.pending_pnp_fallback = None
            command["admission"] = "retired"
            return f"original PnP fallback rejected {task}: {exc}"
        if reason:
            return reason
        reason = self._start_check(command, task, probe)
        if reason:
            from cooke.tasks.state_rules import remaining_quantity

            retryable = {"available", "released", "quantity_available"}
            if (
                task == "TakeToastOut"
                and info.get("role") == "top"
                and self.executor.engine.state["sandwich"].get("bottom") in (None, info.get("item"))
            ):
                retryable.update({"assembly_open", "contents_complete"})
            obsolete = bool(self.start_result.unknown) or any(
                predicate[0] not in retryable for predicate in self.start_result.missing
            )
            if ("quantity_available", task) in self.start_result.missing:
                obsolete |= (
                    remaining_quantity(self.profile, self.executor.engine.state, self.executor.scene.items, task) <= 0
                )
            if obsolete:
                self.executor.pending_pnp_fallback = None
                command["admission"] = "retired"
            return reason
        error = self.executor.start_pending_pnp_fallback(
            start_check=lambda task, info: self._start_check(command, task, info)
        )
        if error is None and self.executor.current is not None:
            self.executor.current.update(
                {key: command[key] for key in ("decision_snapshot_id", "start_snapshot_id") if key in command}
            )
            command.update({key: self.executor.current.get(key) for key in ("execution_id", "attempt_id")})
        return error
