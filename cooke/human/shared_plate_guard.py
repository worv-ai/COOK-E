"""Shared actor occupancy, bounded transit repair and optional plate reservation."""

import os
import numpy as np
from collections import deque


class SharedSpaceYield:
    """Backtrack measured poses without replaying grasp/release events.

    The waiting actor keeps its task clock and attachment events frozen. Ordinary
    skills use controls; PnP uses its actor-local replay contract. Every waypoint
    is checked against the live partner before the runner applies it.
    """

    def __init__(self, guard):
        self.guard = guard
        self.history = [deque(maxlen=256) for _ in guard.humans]
        self.last_sample = -float("inf")
        self.active = None
        self.parking_margin = 0.05
        self.controls = None
        self.route_commands = []
        self.movable = None
        self.kinematic = None
        self.unresolved_since = None
        self.next_search = 0.0
        self.connection_attempts = {}
        self.clearance_waits = {}

    def _clear_to_resume(self, actor, blocked, task):
        """Debounce spatial holds without changing the task or its motion cursor."""
        state = self.clearance_waits.get(actor)
        if state is not None and state["task"] != task:
            self.clearance_waits.pop(actor)
            state = None
        if blocked:
            self.clearance_waits[actor] = dict(task=task, clear_since=None)
            return False
        if state is None:
            return True
        now = float(self.guard.data.time)
        if state["clear_since"] is None:
            state["clear_since"] = now
        if now - state["clear_since"] < 0.3:
            return False
        self.clearance_waits.pop(actor)
        return True

    def _actual(self, actor):
        return {name: float(self.guard.data.qpos[adr]) for name, adr in self.guard.qadr[actor].items()}

    def _hold_controls(self, actor, controls):
        target = self._actual(actor)
        if self.kinematic is None or not self.kinematic[actor]:
            target.update({n: v for n, v in controls.items() if n.startswith(("lh_", "rh_"))})
        return target

    def _waypoint_duration(self, actor, start, target):
        """Time collision samples by the human's motion limits, not sample count."""
        import mujoco
        from .natural_human import MAX_SPEED

        human = self.guard.humans[actor]
        ik = getattr(getattr(human, "body", None), "ik", None)
        angular = getattr(ik, "max_speed", 2.5)
        slowdown = getattr(human, "slowdown", 1.0)
        duration = max(
            (
                abs(target[name] - value)
                * slowdown
                / (
                    MAX_SPEED
                    if human.model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_SLIDE
                    else 1.0 if name == "gr1_mobile_yaw" else angular
                )
                for name, value in start.items()
                if not name.startswith(("lh_", "rh_"))
            ),
            default=0.0,
        )
        return max(float(self.guard.model.opt.timestep), duration)

    def _connection_status(self, state, status, reason=None):
        now = float(self.guard.data.time)
        self.guard.humans[state["actor"]].motion_connection_status = dict(
            status=status,
            phase=state["phase"],
            waypoint=state["index"],
            waypoints=len(state["route"]),
            elapsed_s=round(now - state["started_at"], 3),
            no_progress_s=round(now - state["progress_at"], 3),
            path_clear=state.get("path_clear"),
            tracking_error_m=state.get("tracking_error_m"),
            cause=(state.get("stalled") or {}).get("cause"),
            reason=reason,
        )

    def _tracking_distance(self, actor, target, source=None):
        """Maximum geometry displacement, including rotations and held items.

        Position actuators have steady-state joint errors under load. Those
        errors must not require every tiny path sample to become an equilibrium.
        Bound the physical following error instead; admission still checks the
        actual-to-command segment on every tick.
        """
        ids = self.guard._actor_geoms(actor)
        actual = self.guard._pose({actor: self._actual(actor) if source is None else source})
        positions, rotations = actual.geom_xpos[ids].copy(), actual.geom_xmat[ids].copy()
        desired = self.guard._pose({actor: target})
        translation = np.linalg.norm(desired.geom_xpos[ids] - positions, axis=1)
        rotation = np.linalg.norm((desired.geom_xmat[ids] - rotations).reshape(-1, 3, 3), axis=(1, 2))
        return float(np.max(translation + self.guard.model.geom_rbound[ids] * rotation, initial=0.0))

    def _clear(self, actor, path, partner_paths=None, *, retreat=False, parking=False):
        previous = self.guard.margin
        try:
            if retreat:
                self.guard.margin = 0.0
            elif parking:
                self.guard.margin = self.parking_margin
            return self._clear_at_margin(actor, path, partner_paths, retreat=retreat)
        finally:
            self.guard.margin = previous

    def _clear_at_margin(self, actor, path, partner_paths=None, *, retreat=False):
        guard = self.guard
        self.last_obstruction = None
        for pose in path:
            others = [guard.other_geoms, *[guard._actor_geoms(i) for i in range(len(guard.humans)) if i != actor]]
            candidate = guard._pose({actor: pose})
            hit = guard._hit(
                candidate,
                guard._actor_geoms(actor),
                np.unique(np.concatenate(others)).astype(int),
                baseline=guard.data if retreat else None,
            )
            if hit:
                self.last_obstruction = hit
                return False
            if partner_paths is not None:
                for other, proposals in enumerate(partner_paths):
                    if other == actor:
                        continue
                    for proposal in proposals:
                        hit = guard._hit(
                            guard._pose({actor: pose, other: proposal}),
                            guard._actor_geoms(actor),
                            guard._actor_geoms(other),
                            baseline=guard.data if retreat else None,
                        )
                        if hit:
                            self.last_obstruction = hit
                            return False
        return True

    def _retreat_route(self, actor, paths):
        self.retreat_repair = None
        route = self._history_retreat_route(actor, paths)
        if route is not None:
            return route
        human = self.guard.humans[actor]
        if not hasattr(getattr(human, "body", None), "ik"):
            return None
        return self._history_retreat_route(actor, paths, repair=True)

    def _history_retreat_route(self, actor, paths, *, repair=False):
        origin = self._actual(actor)
        direct = self.kinematic is not None and self.kinematic[actor]
        movable = set(origin) if self.movable is None or self.movable[actor] is None else set(self.movable[actor])
        movable.difference_update(n for n in origin if n.startswith(("lh_", "rh_")))
        history = list(self.history[actor])
        if not history:
            return None
        nearest = min(range(len(history)), key=lambda i: sum((history[i][1][n] - origin[n]) ** 2 for n in movable))
        reverse = [origin]
        obstructed = False
        commands = [
            {n: self.controls[actor].get(n, v) if self.controls and not direct else v for n, v in origin.items()}
        ]
        for entry in reversed(history[: nearest + 1]):
            pose = {n: entry[1][n] if n in movable else origin[n] for n in origin}
            recorded = entry[2] if len(entry) > 2 and not direct else entry[1]
            command = {n: recorded[n] if n in movable else commands[0][n] for n in origin}
            start = reverse[-1]
            count = max(1, int(np.ceil(max(abs(pose[n] - start[n]) for n in start) / 0.02)))
            fractions = np.linspace(0, 1, count + 1)[1:]
            segment = [{n: start[n] + u * (pose[n] - start[n]) for n in start} for u in fractions]
            control_start = commands[-1]
            command_segment = [
                {n: control_start[n] + u * (command[n] - control_start[n]) for n in start} for u in fractions
            ]
            if not self._clear(actor, segment, retreat=True):
                if not repair:
                    return None
                obstructed = True
            reverse.extend(segment)
            commands.extend(command_segment)
            if len(reverse) > 2 and self._clear(actor, [pose], paths, parking=True):
                if obstructed:
                    previous = self.guard.margin
                    try:
                        self.guard.margin = 0.0
                        corrected, report = self.guard.repair_route(actor, reverse[1:], movable=movable)
                    finally:
                        self.guard.margin = previous
                    self.retreat_repair = report
                    if corrected is None:
                        return None
                    reverse = [origin, *corrected]
                    if not self._clear(actor, reverse[1:], retreat=True) or not self._clear(
                        actor, [reverse[-1]], paths, parking=True
                    ):
                        self.retreat_repair = {**report, "status": "live_recheck_blocked"}
                        return None
                    commands = [commands[0], *[
                        {n: point[n] if n in movable else commands[0][n] for n in origin}
                        for point in corrected
                    ]]
                self.route_commands = commands
                return reverse
        return None

    def update(
        self,
        paths,
        reasons,
        eligible,
        controls=None,
        waiting=None,
        tasks=None,
        movable=None,
        kinematic=None,
        resume_targets=None,
        allow_yield=True,
    ):
        now = float(self.guard.data.time)
        self.controls = controls
        self.movable = movable
        self.kinematic = kinematic
        waiting = list(waiting) if waiting is not None else [False] * len(paths)
        obstructions = list(reasons)
        task_ids = list(tasks) if tasks is not None else [None] * len(paths)
        for actor, reason in enumerate(reasons):
            if self.active is None or self.active["actor"] != actor:
                self.guard.humans[actor].motion_connection_status = None
            state = self.clearance_waits.get(actor)
            if state is not None and state["task"] != task_ids[actor]:
                self.clearance_waits.pop(actor)
            if self.active is not None and self.active["actor"] == actor:
                continue
            blocked = bool(reason and reason.startswith("shared space:"))
            reconnecting = resume_targets is not None and resume_targets[actor] is not None
            if blocked or (actor in self.clearance_waits and not reconnecting):
                ready = self._clear_to_resume(actor, bool(reason) or not eligible[actor], task_ids[actor])
                if not reason and not ready:
                    reasons[actor] = "shared space: waiting for continuous clearance before resuming"
        event = None
        if self.active is None:
            for actor, target in enumerate(resume_targets or []):
                if target is None:
                    self.connection_attempts.pop(actor, None)
                    continue
                if reasons[actor] or not eligible[actor]:
                    if actor in self.clearance_waits:
                        self._clear_to_resume(actor, True, task_ids[actor])
                    continue
                requested = tuple(sorted(target.items()))
                origin = self._actual(actor)
                target = {n: target.get(n, v) for n, v in origin.items()}
                grasp_controls = {
                    n: v for n, v in (controls[actor] if controls else target).items() if n.startswith(("lh_", "rh_"))
                }
                direct = kinematic is not None and kinematic[actor]
                if not direct:
                    target.update({n: v for n, v in origin.items() if n.startswith(("lh_", "rh_"))})
                count = max(2, int(np.ceil(max(abs(target[n] - origin[n]) for n in origin) / 0.02)))
                route = [
                    {n: origin[n] + u * (target[n] - origin[n]) for n in origin} for u in np.linspace(0, 1, count + 1)
                ]
                repair = None
                if not self._clear(actor, route, paths):
                    obstruction = self.last_obstruction or "motion connection is obstructed"
                    signature = (
                        tasks[actor] if tasks is not None else None,
                        requested,
                        tuple(sorted(self.guard.humans[actor].attached)),
                    )
                    if self.connection_attempts.get(actor) != signature:
                        self.connection_attempts[actor] = signature
                        corrected, repair = self.guard.repair_route(
                            actor, route[1:], movable=None if movable is None else movable[actor]
                        )
                        if corrected is not None and self._clear(actor, corrected, paths):
                            route = corrected
                        else:
                            if corrected is not None:
                                repair = {**repair, "status": "partner_path_blocked"}
                            reasons[actor] = self.last_obstruction or obstruction
                            obstructions[actor] = reasons[actor]
                            self._clear_to_resume(actor, True, task_ids[actor])
                            event = dict(actor=actor, yielding="connection_blocked", repair=repair)
                            continue
                    else:
                        reasons[actor] = obstruction
                        obstructions[actor] = obstruction
                        self._clear_to_resume(actor, True, task_ids[actor])
                        continue
                if not self._clear_to_resume(actor, False, task_ids[actor]):
                    reasons[actor] = "shared space: waiting for continuous connection clearance"
                    continue
                reverse = list(reversed(route))
                self.active = dict(
                    actor=actor,
                    route=reverse,
                    commands=reverse if direct else [{**p, **grasp_controls} for p in reverse],
                    index=len(reverse) - 2,
                    phase="return",
                    target=origin,
                    started_at=now,
                    progress_at=now,
                    connection=True,
                    task=tasks[actor] if tasks is not None else None,
                    requested=requested,
                    grasp_controls=grasp_controls,
                )
                event = dict(actor=actor, yielding="reconnect", waypoints=len(route))
                if repair is not None:
                    event["repair"] = repair
                break
        if self.active is None and now - self.last_sample >= 0.08:
            self.last_sample = now
            for i, human in enumerate(self.guard.humans):
                signature = tuple(sorted(human.attached))
                actual = self._actual(i)
                command = {n: controls[i].get(n, v) if controls else v for n, v in actual.items()}
                if not self.history[i] or max(abs(actual[n] - self.history[i][-1][1][n]) for n in actual) > 0.01:
                    self.history[i].append((signature, actual, command))
        blockers = getattr(self.guard, "blockers", [set() for _ in paths])
        waiting_blockers = {j for i, reason in enumerate(obstructions) if reason for j in blockers[i] if waiting[j]}
        external_blocked = {
            i
            for i, reason in enumerate(obstructions)
            if len(self.guard.other_geoms)
            and reason
            and reason.startswith("shared space:")
            and not self._clear(i, [self._actual(i)], parking=True)
        }
        deadlocked = sum(bool(r) for r in obstructions) > 1 or bool(waiting_blockers) or bool(external_blocked)
        if allow_yield and self.active is None and deadlocked and now >= self.next_search:
            self.next_search = now + 1.0
            candidates = sorted(
                range(len(paths)),
                key=lambda i: (i in waiting_blockers, self.guard._order.get(i, float("inf")), i),
                reverse=True,
            )
            for actor in candidates:
                if not eligible[actor]:
                    continue
                if actor not in external_blocked and not any(not waiting[i] for i in range(len(paths)) if i != actor):
                    continue
                reverse = self._retreat_route(actor, paths)
                if reverse is not None:
                    self.active = dict(
                        actor=actor,
                        route=reverse,
                        commands=self.route_commands,
                        index=1,
                        phase="retreat",
                        target=self.route_commands[0],
                        started_at=now,
                        progress_at=now,
                        task=tasks[actor] if tasks is not None else None,
                        peers={i: self._actual(i) for i in range(len(paths)) if i != actor},
                        peer_tasks={i: task for i, task in enumerate(tasks or []) if i != actor and task is not None},
                    )
                    self.unresolved_since = None
                    event = dict(
                        actor=actor,
                        yielding="retreat",
                        selection=(
                            "external_partner"
                            if actor in external_blocked
                            else "dependency_waiter" if actor in waiting_blockers else "reverse_entry_order"
                        ),
                        candidate_order=candidates,
                        waiting=list(waiting),
                        blockers=[sorted(b) for b in blockers],
                        waypoints=len(reverse),
                        parking_margin_m=self.parking_margin,
                    )
                    if self.retreat_repair is not None:
                        event["repair"] = self.retreat_repair
                if self.active is not None:
                    break
        if self.active is None:
            if allow_yield and deadlocked:
                if self.unresolved_since is None:
                    self.unresolved_since = now
                if now - self.unresolved_since >= 10.0:
                    event = dict(
                        yielding="recovery_required",
                        reason="no collision-free withdrawal with current grasp",
                        waiting=waiting,
                        blockers=[sorted(b) for b in blockers],
                    )
            else:
                self.unresolved_since = None
        state = self.active
        if state is None:
            return {}, event
        actor = state["actor"]
        if tasks is not None and "task" in state and tasks[actor] != state["task"]:
            self.active = None
            self.guard.humans[actor].motion_connection_status = None
            self.clearance_waits.pop(actor, None)
            reasons[actor] = "motion connection cancelled after task change"
            return {actor: self._hold_controls(actor, controls[actor] if controls else {})}, dict(
                actor=actor, yielding="connection_cancelled"
            )
        if not eligible[actor]:
            if actor in self.clearance_waits:
                self._clear_to_resume(actor, True, task_ids[actor])
            state["progress_at"] = now
            state.pop("commanded_waypoint", None)
            self._connection_status(state, "paused", reasons[actor])
            return {actor: self._hold_controls(actor, state.get("grasp_controls", {}))}, None
        if state.get("stalled"):
            stalled = state["stalled"]
            reasons[actor] = "motion connection: replan required; " + stalled["reason"]
            self._connection_status(state, "replan_required", stalled["reason"])
            if now >= state["next_reobserve"]:
                state["next_reobserve"] = now + 1.0
                partner_ids = self.guard.partner_geoms(self.guard.humans[actor])
                partner = self.guard.data.geom_xpos[partner_ids]
                partner_moved = (
                    not np.array_equal(partner_ids, stalled["partner_ids"])
                    or np.max(np.linalg.norm(partner - stalled["partner_pose"], axis=1), initial=0.0) > 0.05
                )
                grasp_changed = tuple(sorted(self.guard.humans[actor].attached)) != stalled["grasp"]
                requested = resume_targets[actor] if resume_targets is not None else None
                goal_changed = requested is not None and tuple(sorted(requested.items())) != state["requested"]
                route_opened = stalled["cause"] == "path_blocked" and self._clear(actor, state["route"], paths)
                if partner_moved or grasp_changed or goal_changed or route_opened:
                    self.active = None
                    self.connection_attempts.pop(actor, None)
                    self._connection_status(state, "replanning", "partner space, grasp or goal changed")
                    return {actor: state["target"]}, dict(actor=actor, yielding="connection_replan")
            return {actor: state["target"]}, None
        reasons[actor] = (
            "motion connection: returning to the interrupted pose"
            if state.get("connection")
            else "shared space: holding a withdrawal lease for partner passage"
        )
        actual = self._actual(actor)
        if state["phase"] == "wait":
            if not self._clear(actor, [actual], paths, parking=True):
                parking_obstruction = self.last_obstruction
                extension = self._retreat_route(actor, paths)
                if (extension is None and os.environ.get("PAIR_WAIT_DIAGNOSTICS") == "1"
                        and now - state.get("wait_diagnostic_at", -float("inf")) >= 5.0):
                    state["wait_diagnostic_at"] = now
                    event = dict(
                        actor=actor, yielding="waiting_blocked", phase="wait",
                        parking_obstruction=parking_obstruction,
                        retreat_obstruction=self.last_obstruction,
                        parking_margin_m=self.parking_margin,
                        measured_poses=[self._actual(i) for i in range(len(paths))],
                        proposed_paths=[[dict(p) for p in path] for path in paths],
                        retreat_history=[dict(entry[1]) for entry in self.history[actor]],
                        held_items=[sorted(h.attached) for h in self.guard.humans],
                        diagnostic_only=True,
                    )
                if extension is not None:
                    index = len(state["route"])
                    state["route"].extend(extension[1:])
                    if "commands" in state:
                        state["commands"].extend(self.route_commands[1:])
                    state.update(phase="retreat", index=index)
                    event = dict(
                        actor=actor,
                        yielding="retreat_extended",
                        waypoints=len(extension),
                        parking_margin_m=self.parking_margin,
                    )
            else:
                completed = tasks is not None and any(
                    tasks[i] != task for i, task in state.get("peer_tasks", {}).items()
                )
                progressed = not state.get("peers") or any(
                    self._tracking_distance(i, pose) > 0.05 for i, pose in state["peers"].items()
                )
                if (progressed or completed) and self._clear(actor, state["route"], paths):
                    state.setdefault("clear_since", now)
                    if now - state["clear_since"] >= 0.3:
                        state.update(phase="return", index=len(state["route"]) - 2, progress_at=now)
                        event = dict(
                            actor=actor, yielding="return", partner_progress="task_changed" if completed else "geometry"
                        )
                else:
                    state.pop("clear_since", None)
        if state["phase"] != "wait":
            target = dict(state["route"][state["index"]])
            command = state.get("commands", state["route"])[state["index"]]
            direct = self.kinematic is not None and self.kinematic[actor]
            if not direct:
                target.update({n: v for n, v in actual.items() if n.startswith(("lh_", "rh_"))})
            start = actual
            samples = [{n: start[n] + u * (target[n] - start[n]) for n in start} for u in (0.25, 0.5, 0.75, 1.0)]
            clear = self._clear(actor, samples, retreat=state["phase"] == "retreat")
            obstruction = self.last_obstruction
            if not clear and state["phase"] == "return" and not state.get("connection"):
                signature = tuple(task_ids)
                if state.get("return_repair_attempt") != signature:
                    state["return_repair_attempt"] = signature
                    fingers = {n: v for n, v in actual.items() if n.startswith(("lh_", "rh_"))}
                    remaining = [{**p, **fingers} for p in reversed(state["route"][: state["index"] + 1])]
                    corrected, repair = self.guard.repair_route(
                        actor, remaining, movable=None if movable is None else movable[actor]
                    )
                    if corrected is not None and self._clear(actor, corrected, paths):
                        route = list(reversed(corrected))
                        grip = {
                            n: v
                            for n, v in (controls[actor] if controls else actual).items()
                            if n.startswith(("lh_", "rh_"))
                        }
                        state.update(
                            route=route,
                            commands=[{**p, **grip} for p in route] if not direct else route,
                            index=len(route) - 2,
                            progress_at=now,
                        )
                        state.pop("gravity_waypoint", None)
                        state.pop("commanded_waypoint", None)
                        return {actor: self._hold_controls(actor, controls[actor] if controls else actual)}, dict(
                            actor=actor, yielding="return_replanned", repair=repair
                        )
            if state.get("connection") and not self._clear_to_resume(actor, not clear, task_ids[actor]):
                reasons[actor] = obstruction or "shared space: waiting for continuous connection clearance"
                clear = False
            state["path_clear"] = clear
            if clear:
                waypoint_key = (state["phase"], state["index"])
                if not direct:
                    if state.get("gravity_waypoint") != waypoint_key:
                        state["gravity_command"], state["expected_pose"] = self.guard.settled_controls(
                            actor, target, command
                        )
                        state["gravity_waypoint"] = waypoint_key
                    command = state["gravity_command"]
                    expected = dict(state["expected_pose"])
                    expected.update({n: v for n, v in actual.items() if n.startswith(("lh_", "rh_"))})
                else:
                    expected = command
                state["target"] = command
                if state.get("commanded_waypoint") != waypoint_key:
                    state.update(
                        commanded_waypoint=waypoint_key,
                        commanded_at=now,
                        waypoint_s=self._waypoint_duration(actor, actual, target),
                    )
                tracking_m = self._tracking_distance(actor, expected)
                state["tracking_error_m"] = tracking_m
                recorded_tracking_m = self._tracking_distance(actor, expected, source=target)
                if now - state["commanded_at"] >= state["waypoint_s"] and tracking_m <= recorded_tracking_m + 0.02:
                    state["progress_at"] = now
                    if state["phase"] == "retreat":
                        state["index"] += 1
                        if state["index"] == len(state["route"]):
                            state["index"] -= 1
                            if self._clear(actor, [actual], paths, parking=True):
                                state["phase"] = "wait"
                                event = dict(
                                    actor=actor,
                                    yielding="waiting_clear",
                                    measured_clearance_verified=True,
                                    parking_margin_m=self.parking_margin,
                                )
                            else:
                                state["phase"] = "wait"
                                event = dict(actor=actor, yielding="parking_insufficient")
                    else:
                        state["index"] -= 1
                        if state["index"] < 0:
                            self.active = None
                            self.guard.humans[actor].motion_connection_status = None
                            event = dict(actor=actor, yielding="resumed")
            else:
                state["target"] = self._hold_controls(actor, command)
                state.pop("commanded_waypoint", None)
                tracking_m = self._tracking_distance(actor, command)
                recorded_tracking_m = self._tracking_distance(actor, command, source=target)
                state["tracking_error_m"] = tracking_m
            if event is None and now - state.get("last_diagnostic", -float("inf")) >= 1.0:
                state["last_diagnostic"] = now
                errors = sorted(((n, abs(actual[n] - target[n])) for n in target), key=lambda v: v[1], reverse=True)
                event = dict(
                    actor=actor,
                    yielding="tracking",
                    phase=state["phase"],
                    waypoint=state["index"],
                    waypoints=len(state["route"]),
                    path_clear=clear,
                    obstruction=obstruction,
                    joint_errors=dict(errors[:5]),
                    geometry_tracking_error_m=tracking_m,
                    recorded_tracking_error_m=recorded_tracking_m,
                )
        if self.active is not None:
            status = (
                ("connecting" if state.get("path_clear") else "space_blocked")
                if state.get("connection")
                else {
                    "retreat": "withdrawing",
                    "wait": "yielding",
                    "return": "returning",
                }[state["phase"]]
            )
            self._connection_status(state, status, reasons[actor])
        if now - state.get("progress_at", now) >= 30.0:
            if state.get("connection"):
                cause = "tracking_stalled" if state.get("path_clear") else "path_blocked"
                reason = (
                    "checked route stayed clear but the measured pose did not reach its waypoint"
                    if cause == "tracking_stalled"
                    else "partner space did not admit the pending connection"
                )
                actual = self._actual(actor)
                hold = {**actual, **state.get("grasp_controls", {})}
                state["target"], _ = self.guard.settled_controls(actor, actual, hold)
                state.pop("commanded_waypoint", None)
                partner_ids = self.guard.partner_geoms(self.guard.humans[actor])
                state.update(
                    stalled=dict(
                        cause=cause,
                        reason=reason,
                        pose=actual,
                        grasp=tuple(sorted(self.guard.humans[actor].attached)),
                        partner_ids=partner_ids,
                        partner_pose=self.guard.data.geom_xpos[partner_ids].copy(),
                    ),
                    next_reobserve=now + 1.0,
                )
                reasons[actor] = "motion connection: replan required; " + reason
                self._connection_status(state, "replan_required", reason)
            event = dict(
                actor=actor,
                yielding="recovery_required",
                phase=state["phase"],
                reason=(
                    reason
                    if state.get("connection")
                    else "withdrawal or partner passage made no progress for 30 simulation seconds"
                ),
            )
        return {actor: state["target"]}, event


class SharedSpaceGuard:
    """Conservative actor path admission against actual and proposed occupancy.

    Proposals contain actor-local joint names, resolved through each human's
    model view. All FK happens in scratch data; collision masks do not remove
    physical actor geometry from this check. Local transit correction is bounded;
    a failed search does not prove that a blocked scene has no recovery.
    """

    def __init__(self, model, data, humans, other_geoms=(), margin=0.015, bind_interactions=True):
        import mujoco

        self.model, self.data, self.humans = model, data, list(humans)
        self.other_geoms = np.asarray(other_geoms, dtype=int)
        self.margin = float(margin)
        self.scratch = mujoco.MjData(model)
        self.geoms, self.qadr = [], []
        for human in self.humans:
            root = human.model.body("base").id
            bodies = {root}
            for body in range(root + 1, model.nbody):
                if int(model.body_parentid[body]) in bodies:
                    bodies.add(body)
            self.geoms.append(
                np.array(
                    [
                        g
                        for g in range(model.ngeom)
                        if int(model.geom_bodyid[g]) in bodies and int(model.geom_group[g]) in (0, 3)
                    ],
                    dtype=int,
                )
            )
            self.qadr.append(
                {
                    human.model.joint(j).name: int(model.jnt_qposadr[j])
                    for j in range(model.njnt)
                    if int(model.jnt_bodyid[j]) in bodies
                }
            )
        self._order = {}
        actor_geoms = np.unique(np.concatenate([self.other_geoms, *self.geoms]))
        self.environment_geoms = np.setdiff1d(np.arange(model.ngeom), actor_geoms)
        self._sequence = 0
        self._latest = [[] for _ in humans]
        if bind_interactions:
            for actor, human in enumerate(self.humans):
                human.shared_space_guard = self
                human.interaction_guard = lambda side, label, actor=actor: self.interaction_reason(actor, side, label)

    def _actor_geoms(self, actor):
        human = self.humans[actor]
        groups = [self.geoms[actor], *[human.item_geoms[n] for n in human.attached]]
        return np.unique(np.concatenate(groups)).astype(int)

    def settled_controls(self, actor, pose, fallback):
        """Position-servo setpoints for a checked pose under static gravity.

        Only actor-owned unit-gear position servos receive feedforward. Fingers
        retain their grasp controls; kinematic replay bypasses this function.
        Scratch inverse dynamics never changes live joints or object poses.
        """
        import mujoco

        model = self.model
        scratch = self._pose({actor: pose})
        scratch.qvel[:] = 0
        mujoco.mj_forward(model, scratch)
        gravity = scratch.qfrc_bias - scratch.qfrc_passive
        control, expected = dict(fallback), dict(pose)
        names = {adr: name for name, adr in self.qadr[actor].items()}
        for actuator in range(model.nu):
            if model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            joint = int(model.actuator_trnid[actuator, 0])
            name = names.get(int(model.jnt_qposadr[joint]))
            gain = float(model.actuator_gainprm[actuator, 0])
            if (
                name not in pose
                or name.startswith(("lh_", "rh_"))
                or gain <= 0
                or model.actuator_gaintype[actuator] != mujoco.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[actuator] != mujoco.mjtBias.mjBIAS_AFFINE
                or model.actuator_gear[actuator, 0] != 1
                or model.actuator_biasprm[actuator, 1] != -gain
            ):
                continue
            dof = int(model.jnt_dofadr[joint])
            load = gravity[dof]
            if model.jnt_actgravcomp[joint]:
                load -= scratch.qfrc_gravcomp[dof]
            value = pose[name] + load / gain
            if model.actuator_ctrllimited[actuator]:
                value = np.clip(value, *model.actuator_ctrlrange[actuator])
            control[name] = float(value)
            expected[name] = pose[name]
        return control, expected

    def partner_geoms(self, human):
        """Geometry owned by the per-tick wait/yield guard, including carried items."""
        if not any(h is human for h in self.humans):
            return np.array([], dtype=int)
        groups = [self.other_geoms, *[self._actor_geoms(i) for i, h in enumerate(self.humans) if h is not human]]
        return np.unique(np.concatenate(groups)).astype(int)

    def _pose(self, proposals, qpos=None):
        import mujoco
        from scipy.spatial.transform import Rotation

        scratch = self.scratch
        scratch.qpos[:] = self.data.qpos if qpos is None else qpos
        scratch.mocap_pos[:] = self.data.mocap_pos
        scratch.mocap_quat[:] = self.data.mocap_quat
        for actor, proposal in proposals.items():
            for name, value in proposal.items():
                if name not in self.qadr[actor]:
                    raise ValueError(f"actor {actor} proposal writes a foreign joint: {name}")
                scratch.qpos[self.qadr[actor][name]] = value
        mujoco.mj_kinematics(self.model, scratch)
        carried = False
        for actor in proposals:
            human = self.humans[actor]
            for label, (side, relative, rotation) in human.attached.items():
                hand = human.hand_body[side]
                wrist = scratch.xmat[hand].reshape(3, 3)
                adr = human.free[label][0]
                scratch.qpos[adr : adr + 3] = scratch.xpos[hand] + wrist @ relative
                xyzw = Rotation.from_matrix(wrist @ rotation).as_quat()
                scratch.qpos[adr + 3 : adr + 7] = xyzw[[3, 0, 1, 2]]
                carried = True
        if carried:
            mujoco.mj_kinematics(self.model, scratch)
        return scratch

    def _bounds(self, data, ids):
        rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
        centres = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotation, self.model.geom_aabb[ids, :3])
        extent = np.einsum("nij,nj->ni", np.abs(rotation), self.model.geom_aabb[ids, 3:])
        return centres, extent

    def _nearby(self, first, second, first_bounds, second_bounds):
        import mujoco

        left, left_extent = first_bounds
        right, right_extent = second_bounds
        first_plane = self.model.geom_type[first] == mujoco.mjtGeom.mjGEOM_PLANE
        second_plane = self.model.geom_type[second] == mujoco.mjtGeom.mjGEOM_PLANE
        if len(first) and len(second) and not np.any(first_plane) and not np.any(second_plane):
            scale = max(1.0, np.abs(left).max(), np.abs(right).max(), left_extent.max(), right_extent.max())
            margin = self.margin + 8 * np.finfo(float).eps * (scale + abs(self.margin))
            if np.any(np.max(left + left_extent, axis=0) + margin < np.min(right - right_extent, axis=0)) or np.any(
                np.max(right + right_extent, axis=0) + margin < np.min(left - left_extent, axis=0)
            ):
                return np.zeros((len(first), len(second)), dtype=bool)
        distance = np.abs(left[:, None] - right[None, :])
        nearby = np.all(distance <= left_extent[:, None] + right_extent[None, :] + self.margin, axis=2)
        nearby |= first_plane[:, None]
        nearby |= second_plane[None, :]
        return nearby

    def _hit(self, data, first, second, *, pair_filter=None, baseline=None, allowed_pairs=(), bounds=None):
        import mujoco

        if not len(first) or not len(second):
            return None
        first_bounds, second_bounds = bounds if bounds is not None else (None, None)
        nearby = self._nearby(
            first,
            second,
            self._bounds(data, first) if first_bounds is None else first_bounds,
            self._bounds(data, second) if second_bounds is None else second_bounds,
        )
        explicit = (
            {tuple(sorted((int(a), int(b)))) for a, b in zip(self.model.pair_geom1, self.model.pair_geom2)}
            if pair_filter is not None
            else set()
        )
        for i, j in np.argwhere(nearby):
            g1, g2 = int(first[i]), int(second[j])
            if tuple(sorted((g1, g2))) in allowed_pairs:
                continue
            if g1 == g2:
                return f"shared object geometry {g1} has multiple owners"
            if pair_filter is not None and tuple(sorted((g1, g2))) not in explicit:
                if not (
                    self.model.geom_contype[g1] & self.model.geom_conaffinity[g2]
                    or self.model.geom_contype[g2] & self.model.geom_conaffinity[g1]
                ):
                    continue
                if pair_filter(self.model, data, g1, g2):
                    continue
            gap = mujoco.mj_geomDistance(self.model, data, g1, g2, self.margin, None)
            limit = self.margin
            if baseline is not None:
                limit = min(limit, mujoco.mj_geomDistance(self.model, baseline, g1, g2, limit, None)) - 1e-6
            if gap < limit:
                self.last_hit = (g1, g2, float(gap), float(limit))
                names = [
                    self.model.geom(g).name or self.model.body(int(self.model.geom_bodyid[g])).name for g in (g1, g2)
                ]
                return f"shared space: {names[0]} / {names[1]} clearance {gap:.4f} m"
        return None

    def repair_route(self, actor, path, *, movable=None):
        """Correct a transit under current contacts, including held geometry.

        The caller owns task events and rechecks partner proposals before
        admission. Only owned arm joints may be adjusted; endpoints are fixed.
        """
        import mujoco
        from cooke.human.motion_path import repair_path

        human = self.humans[actor]
        names = list(self.qadr[actor])
        actual = {n: float(self.data.qpos[a]) for n, a in self.qadr[actor].items()}
        points = np.asarray([[actual[n] for n in names], *[[p.get(n, actual[n]) for n in names] for p in path]])
        movable = [
            i
            for i, n in enumerate(names)
            if (movable is None or n in movable)
            and n.startswith(("l_shoulder_", "l_elbow_", "l_wrist_", "r_shoulder_", "r_elbow_", "r_wrist_"))
        ]
        if not movable:
            return None, dict(status="no_movable_segment", wall_s=0.0)
        lower, upper = human.body.ik._limits([names[i] for i in movable])
        resolution = np.asarray(
            [0.005 if human.model.joint(n).type[0] == mujoco.mjtJoint.mjJNT_SLIDE else 0.02 for n in names]
        )
        others = np.unique(
            np.concatenate([self.other_geoms, *[self._actor_geoms(i) for i in range(len(self.humans)) if i != actor]])
        ).astype(int)

        def collision(q):
            scratch = self._pose({actor: dict(zip(names, q))})
            hit = self._hit(scratch, self._actor_geoms(actor), others)
            return self.last_hit if hit else None

        def distance(q, first, second):
            scratch = self._pose({actor: dict(zip(names, q))})
            return float(mujoco.mj_geomDistance(self.model, scratch, first, second, 0.1, None))

        corrected, report = repair_path(
            points,
            movable,
            np.column_stack((lower, upper)),
            resolution,
            collision,
            distance,
            human.body.ik.max_step,
        )
        return ([dict(zip(names, row)) for row in corrected] if corrected is not None else None), report

    def deepens(self, path, actor=0, tol=0.001):
        """Whether a later proposal of ``path`` comes closer to ``other_geoms`` (the robot) or a partner's body than its
        first one (the commanded pose now), pair by pair: an existing closeness may relax but not deepen (Cleanup's
        no-deeper rule, shared by every task's human, blocked_rule). A paused person may then draw back,
        finish a put-down or open his hand; a motion toward the obstacle stays paused. True when it cannot tell."""
        import mujoco

        if not path:
            return True
        partners = [self._actor_geoms(k) for k in range(len(self.humans)) if k != actor]
        others = (
            np.unique(np.concatenate([np.asarray(self.other_geoms, int), *partners]))
            if partners
            else np.asarray(self.other_geoms, int)
        )
        mine, margin = self._actor_geoms(actor), float(self.margin)
        if not len(mine) or not len(others):
            return False

        def gaps(proposal):
            pose = self._pose({actor: proposal})
            near = self._nearby(mine, others, self._bounds(pose, mine), self._bounds(pose, others))
            out = {}
            for i, j in np.argwhere(near):
                g1, g2 = int(mine[i]), int(others[j])
                out[(g1, g2)] = float(mujoco.mj_geomDistance(self.model, pose, g1, g2, margin, None))
            return out

        base = gaps(path[0])
        for proposal in path[1:]:
            for pair, gap in gaps(proposal).items():
                if gap < margin and gap < base.get(pair, margin) - tol:
                    return True
        return False

    def robot_gap_shrinks(self, path, actor=0, tol=1e-4, geoms=None):
        """Whether the overall minimum distance from the person (with what he carries) to ``other_geoms`` (the robot)
        gets smaller at any later proposal of ``path`` than at its first one (the commanded pose now). Distances are
        capped at the guard's margin. Used only by evaluation/retract_rule.RetractRelief (the retract after a block
        give-up, Sandwich and Fruit H+R); ``deepens`` is unchanged. True when it cannot tell. ``geoms`` (person_seat,
        two model persons): the partner's body geoms to measure against instead of ``other_geoms``; None keeps the
        robot's."""
        import mujoco

        if not path:
            return True
        other = self.other_geoms if geoms is None else geoms
        mine, robot, margin = self._actor_geoms(actor), np.asarray(other, int), float(self.margin)
        if not len(mine) or not len(robot):
            return False

        def gap(proposal):
            pose = self._pose({actor: proposal})
            near = self._nearby(mine, robot, self._bounds(pose, mine), self._bounds(pose, robot))
            out = margin
            for i, j in np.argwhere(near):
                g1, g2 = int(mine[i]), int(robot[j])
                out = min(out, float(mujoco.mj_geomDistance(self.model, pose, g1, g2, margin, None)))
            return out

        base = gap(path[0])
        return any(gap(proposal) < base - tol for proposal in path[1:])

    def clear_of_partners(self, actor, path, margin=None):
        """Whether every pose of ``path`` stays ``margin`` (default: the guard's) from the other people's bodies and
        ``other_geoms``, as they stand now (blocked_rule.RetryWhenClear: a given-up job's held path)."""
        mine = self._actor_geoms(actor)
        partners = [self._actor_geoms(k) for k in range(len(self.humans)) if k != actor]
        others = np.unique(np.concatenate([np.asarray(self.other_geoms, int), *partners])).astype(int)
        if not len(mine) or not len(others):
            return True
        previous = self.margin
        try:
            self.margin = self.margin if margin is None else float(margin)
            return not any(self._hit(self._pose({actor: pose}), mine, others) for pose in path)
        finally:
            self.margin = previous

    def reasons(self, proposals):
        """Return one hold reason per actor from the same pre-step world state."""
        if len(proposals) != len(self.humans):
            raise ValueError("one proposal sequence is required for every human")
        self._latest = [list(path) for path in proposals]
        paths = []
        for actor, path in enumerate(self._latest):
            unique = []
            for proposal in [dict(zip(self.qadr[actor], self.data.qpos[list(self.qadr[actor].values())])), *path]:
                if not unique or proposal != unique[-1]:
                    unique.append(proposal)
            paths.append(unique)
        reasons = [None] * len(paths)
        self.blockers = [set() for _ in paths]
        geoms = [self._actor_geoms(i) for i in range(len(paths))]
        path_bounds = [[] for _ in paths]
        for actor, path in enumerate(paths):
            for proposal in path:
                pose = self._pose({actor: proposal})
                path_bounds[actor].append(self._bounds(pose, geoms[actor]))
                hit = self._hit(pose, geoms[actor], self.other_geoms, bounds=(path_bounds[actor][-1], None))
                if hit:
                    reasons[actor] = hit
                for other, group in enumerate(geoms):
                    if other == actor:
                        continue
                    hit = self._hit(pose, geoms[actor], group, bounds=(path_bounds[actor][-1], None))
                    if hit:
                        reasons[actor] = hit
                        self.blockers[actor].add(other)
        for first in range(len(paths)):
            for second in range(first + 1, len(paths)):
                if reasons[first] or reasons[second]:
                    continue
                conflict = None
                shared_geometry = bool(np.intersect1d(geoms[first], geoms[second]).size)
                for li, left in enumerate(paths[first]):
                    for ri, right in enumerate(paths[second]):
                        if not shared_geometry and not np.any(
                            self._nearby(geoms[first], geoms[second], path_bounds[first][li], path_bounds[second][ri])
                        ):
                            continue
                        conflict = self._hit(
                            self._pose({first: left, second: right}),
                            geoms[first],
                            geoms[second],
                            bounds=None if shared_geometry else (path_bounds[first][li], path_bounds[second][ri]),
                        )
                        if conflict:
                            break
                    if conflict:
                        break
                if conflict:
                    loser = max((first, second), key=lambda i: (self._order.get(i, float("inf")), i))
                    reasons[loser] = conflict
        for actor, reason in enumerate(reasons):
            if not reason and self._latest[actor] and actor not in self._order:
                self._sequence += 1
                self._order[actor] = self._sequence
                emit = getattr(self.humans[actor], "_emit", None)
                if emit is not None:
                    emit("path_admitted", actor=actor, priority=self._sequence)
            if self.humans[actor].state == "done":
                priority = self._order.pop(actor, None)
                emit = getattr(self.humans[actor], "_emit", None)
                if priority is not None and emit is not None:
                    emit("path_priority_released", actor=actor, priority=priority)
        return reasons

    def robot_reason(self, scratch):
        """Reject robot candidate occupancy; no robot target is chosen here."""
        robot_qpos = scratch.qpos.copy()
        for actor in range(len(self.humans)):
            hit = self._hit(scratch, self.other_geoms, self._actor_geoms(actor))
            if hit:
                return hit
            for proposal in self._latest[actor]:
                hit = self._hit(self._pose({actor: proposal}, robot_qpos), self.other_geoms, self._actor_geoms(actor))
                if hit:
                    return hit
        return None

    def interaction_reason(self, actor, side, label):
        for index, human in enumerate(self.humans):
            if index != actor and label in human.attached:
                return f"grasp rejected: {label} is held by actor {index}"
        others = [self.other_geoms, *[self._actor_geoms(i) for i in range(len(self.humans)) if i != actor]]
        return self._hit(
            self.data,
            np.asarray(self.humans[actor].hand_geoms[side], dtype=int),
            np.unique(np.concatenate(others)).astype(int),
        )


class SharedPlateGuard:
    def __init__(self, skills, executor):
        self.skills = skills
        self.executor = executor

    @staticmethod
    def uses_plate(task):
        return task.startswith(
            (
                "PlaceBottomBread",
                "PlaceCheese",
                "PlaceFilling",
                "SqueezeSauce",
                "CloseSandwich",
                "TakeOff",
                "ServeSandwich",
                "TakeToastOut",
            )
        )

    def occupied(self, data):
        scene = self.skills.scene
        lo, hi = (np.array(x, copy=True) for x in scene.box(scene.plate))
        lo[:2] -= 0.12
        hi[:2] += 0.12
        lo[2] -= 0.05
        hi[2] += 0.30
        tracker = self.executor.tracker
        model = self.executor.model
        for g in range(model.ngeom):
            if tracker.body_arm[int(model.geom_bodyid[g])] < 0:
                continue
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            p, r = data.geom_xpos[g], model.geom_rbound[g]
            if np.all(p + r >= lo) and np.all(p - r <= hi):
                return True
        return False

    def human_reason(self, task):
        if self.uses_plate(task) and self.occupied(self.executor.data):
            return "shared plate occupied: wait for the robot arm to clear it, or choose another task"
        return None

    def robot_reason(self, scratch):
        current = self.skills.current
        if current and self.uses_plate(current["task"]) and self.occupied(scratch):
            return "shared plate reserved by the person's current task; choose another target or wait"
        return None
