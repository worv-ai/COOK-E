"""Private H+R Human facts and admission, using the task's existing deadline policy.

No motion/heat writes, future Robot work, or selection of a winning action. Physical
bindings remain the executor's responsibility; this adapter narrows normal-process
choices using measured state and the authored, explicitly estimated time budgets.
"""

from copy import copy
from dataclasses import replace
from math import isfinite
from types import MethodType

from cooke.tasks.smores import deadline_policy as zp

from .human_coordination import verified_tail


HELD_RELEASE_TASKS = ("AssembleSkewer", "ParkHeldSkewer", "ParkHeldMaterial", "DiscardSkewer")
LEGACY_BASE_PROJECTION = "actor_serial_unclaimed_slots_before_all_retrievals"


def _finite_projection(result):
    """Unknown held-chain duration is not a finite success witness or JSON Infinity."""
    for row in result.rows:
        for key in ("projected_exit_s", "slack_s"):
            value = row.get(key)
            if value is not None and not isfinite(value):
                row[key] = None
                result.ok = False
                result.reason = "unknown/blocked held-chain branch; no finite hand-free witness"
    return result


def remaining_work(context, paused=False):
    """Current commitment once, on the pausable trajectory clock, never wall time.

    Unplanned future phases have no exact duration. Admission is an estimate, the
    prepared frame tail is a measured lower bound, and an overrun reserves a full
    admission budget again rather than declaring an unfinished Human free.
    """
    ex, rules = context.executor, context.rules
    cur, now = ex.current, float(context.data.time)
    if cur is None:
        return dict(task=None, remaining_s=0.0, basis="idle; measured no running execution", unknown=False,
                    paused=bool(paused), can_retrieve=not paused)
    task = cur["task"]
    motion = getattr(ex.adapter, "motion", None)
    clock = motion.execution_now(now) if motion is not None else None
    start = cur.get("timing_start_clock_s")
    elapsed = max(0.0, clock - float(start)) if clock is not None and start is not None else None
    budget = rules.admission(str(context.actor["id"]), task)
    h = ex.human
    frames = getattr(h, "frames", ())
    frame_tail = max(0.0, float(h.play_t0) + len(frames) * float(h.play_dt) - clock) if frames and clock is not None else 0.0
    unknown = elapsed is None or elapsed >= budget
    remaining = max(frame_tail, budget if unknown else budget - elapsed)
    blocked = bool(getattr(h, "blocked_reason", None) or getattr(h, "failed", None))
    return dict(task=task, remaining_s=remaining, admission_budget_s=budget, active_elapsed_s=elapsed,
                prepared_frame_tail_s=frame_tail, unknown=unknown, paused=bool(paused),
                can_retrieve=not (paused or blocked),
                basis="estimated max(authored/own-observed admission minus active elapsed, prepared frame tail); "
                      "unfinished overrun/unknown elapsed reserves full admission again",
                blocked=blocked)


class HumanTiming:
    """One fresh Human decision view. Keep it local to the H+R runner."""

    def __init__(self, context, paused=False, *, held_chain_options=None, scene_token=None,
                 prospective_chain_estimates=None):
        self.c, self.rules, self.rt = context, context.rules, context.runtime
        self.now, self.aid = float(context.data.time), str(context.actor["id"])
        self.remaining = remaining_work(context, paused)
        self.margin = float(self.rules.policy_cfg["retrieval_margin_s"])
        self.exit_s = self.rules.admission(self.aid, "RemoveExit")
        self.items = list(self.rules.heated_items(self.now))
        self.held_chain_options = held_chain_options
        self.scene_token = scene_token
        self.prospective_estimates = list(prospective_chain_estimates or ())
        if held_chain_options is not None and prospective_chain_estimates is None:
            bases = list(self.rules.ready_bases())
            future = sorted((h for h in self.items if h.rate > 0),
                            key=lambda h: (zp.deadline(self.now, h.dose, h.rate, self.rt.fall_s), h.item))
            for item, support in zip(future, bases):
                self.prospective_estimates.append(dict(
                    item=item.item, branch="assemble", support_ref=support, scene_token=scene_token,
                    scope="prospective_estimate", native_base_ready=True, route_feasibility="unknown",
                    estimated_remaining_s=self.rules.admission(self.aid, "AssembleSkewer"),
                    estimate_basis="current native ready base; authored/own-observed conservative Assemble duration",
                    uncertainty="future grasp/path not certified; recheck at actual execution"))
        cur = context.executor.current
        if cur and cur["task"] == "RemoveFromRack":
            key = cur["info"]["item"]
            self.items = [replace(item, assigned=self.aid if self.remaining["can_retrieve"] else None,
                                  assigned_exit_s=self.now + self.remaining["remaining_s"]
                                  if self.remaining["can_retrieve"] else None)
                          if item.item == key else item for item in self.items]

    def _held_tail(self):
        cur = self.c.executor.current
        task = cur["task"] if cur else None
        if task in ("PlaceOnRack", "AssembleSkewer", "DiscardSkewer", "ParkHeldSkewer", "ParkHeldMaterial"):
            return 0.0
        if task == "TakeLoadedSkewer":
            return self.rules.admission(self.aid, "PlaceOnRack")
        if task == "RemoveFromRack":
            return self._branch_tail(cur["info"]["item"])
        held = self.rules.holding(self.aid)
        if held is None:
            return 0.0
        rt, it = self.rt, self.rt.items[held]
        next_task = ("PlaceOnRack" if it["phase"] in ("taking", "held_loaded") or rt.recoverable_underdone(held)
                     else "AssembleSkewer" if rt.roast_ok(held) else "DiscardSkewer")
        if next_task == "AssembleSkewer":
            return self._branch_tail(held)
        return self.rules.admission(self.aid, next_task)

    def _branch_tail(self, item):
        if self.held_chain_options is None:
            return self.rules.admission(self.aid, "AssembleSkewer")
        return verified_tail(self.held_chain_options, self.scene_token, item)

    def _after_remove_tail(self):
        if self.held_chain_options is None:
            return self.rules.admission(self.aid, "AssembleSkewer")
        return max((self._scheduling_tail(item.item) for item in self.items if item.rate > 0), default=0.0)

    def _scheduling_tail(self, item):
        cur = self.c.executor.current
        active_removal = cur and cur["task"] == "RemoveFromRack" and cur["info"]["item"] == item
        if self.held_chain_options is None or self.rules.holding(self.aid) == item or active_removal:
            return self._branch_tail(item)
        values = []
        for row in self.prospective_estimates:
            seconds = row.get("estimated_remaining_s")
            measured = row.get("measured_free_support")
            support_witness = measured is True or (isinstance(measured, dict)
                and measured.get("support_identity") is not None and measured.get("cell") is not None
                and measured.get("footprint") is not None and measured.get("route_checked") is False)
            support = (row.get("native_base_ready") is True or
                       support_witness and row.get("declared_supported_parking") is True)
            if (str(row.get("item")) == str(item) and row.get("scene_token") == self.scene_token
                    and row.get("scope") == "prospective_estimate" and support and row.get("estimate_basis")
                    and row.get("feasibility") != "verified" and type(seconds) in (int, float)
                    and isfinite(seconds) and seconds > 0):
                values.append(float(seconds))
        return max(values, default=float("inf"))

    def _unknown_future(self):
        return self.held_chain_options is not None and any(
            not isfinite(self._scheduling_tail(h.item)) for h in self.items if h.rate > 0)

    def _next_exit_bound(self, commitment_s, margin_s, *, target=None, extra=None, actual_removal=False,
                         include_held_tail=True):
        """Bound the current action/next exit, never claim a complete schedule.

        An unknown future route cannot erase self-contained preparation. An
        actually held object still needs its selected certified release branch.
        Individually timely urgent retrieval is best effort when other losses
        are already unavoidable; those losses are retained in the rows.
        """
        held = self.rules.holding(self.aid)
        tail = self._held_tail() if held is not None and not actual_removal else 0.
        if not isfinite(tail):
            return zp.Projection(False, [], "current held branch needs actual release certificate")
        total = self.remaining["remaining_s"] + commitment_s + (tail if include_held_tail else 0.)
        if not isfinite(total) or not self.remaining["can_retrieve"]:
            return zp.Projection(False, [], "no finite actual commitment/heat-exit bound")
        opportunity = self.now + total + (0.0 if actual_removal else self.exit_s)
        rows = []
        target_timely, urgent_target = target is None, False
        items = list(self.items) + ([extra] if extra is not None else [])
        for item in items:
            if item.rate <= 0:
                continue
            due = zp.deadline(self.now, item.dose, item.rate, self.rt.fall_s)
            chosen = target is not None and item.item == target
            exit_at = self.now + (self.remaining["remaining_s"] if actual_removal and self.c.executor.current
                                   else self.exit_s) if chosen else None
            slack = due - (exit_at if chosen else opportunity)
            if chosen:
                target_timely = slack > 0
                urgent_target = zp.urgent(self.now, item, self.now, self.exit_s,
                                          fall_s=self.rt.fall_s, margin_s=self.margin,
                                          slack_s=float(self.rules.policy_cfg.get("retrieval_decision_slack_s", 2.0)))
            rows.append(dict(item=item.item, deadline_s=due, projected_exit_s=exit_at,
                             slack_s=slack if chosen else None, next_exit_opportunity_s=opportunity,
                             next_exit_slack_s=slack, predicted_loss_before_recheck=slack < margin_s,
                             projection_kind="actual_heat_exit" if chosen else "next_exit_opportunity_only",
                             downstream_route="unknown; no hand-free success witness"))
        other_risk = any(r["predicted_loss_before_recheck"] for r in rows if r["item"] != target)
        ok = target_timely and (not other_risk or actual_removal and urgent_target)
        result = zp.Projection(ok, rows,
            "best-effort urgent heat exit; other deadline losses remain" if ok and other_risk else
            "bounded next-exit admission; downstream chain unknown" if ok else
            "current action cannot preserve the bounded next heat-exit opportunity")
        result.projection_kind = "best_effort_urgent_exit" if ok and other_risk else "bounded_next_exit"
        result.full_chain_feasible = None
        return result

    def view(self, *, candidate=False, prospective=None):
        """Shallow policy view; shared methods run unchanged against local inputs.

        Existing receiving_projection adds current busy time to preparation.
        Existing admit uses max(free_at, now+commit), so supply remainder+commit
        there explicitly, exactly once. An idle held chain is already covered
        by the candidate's own commitment, rather than counted twice.
        """
        view = copy(self.rules)
        view.policy_cfg = dict(self.rules.policy_cfg, retrieve_from_dose_s=self.rt.success_s,
                               base_projection=LEGACY_BASE_PROJECTION)
        busy = self.remaining["remaining_s"] + (0.0 if candidate else self._held_tail())
        actors = [zp.ActorPlan(self.aid, self.now + busy, self.remaining["can_retrieve"],
                               "actual Human only; estimated remaining commitment")]
        items = list(self.items)
        if prospective is not None:
            items.append(zp.HeatedItem(prospective, self.rt.item_dose(prospective), 1.0, retrievers=(self.aid,)))
        view.actor_plans = lambda now, *args, **kwargs: actors
        view.heated_items = lambda now: items

        def project(local, now, aid, commit_s, new_item=None):
            new, entry = None, None
            if new_item is not None:
                entry = now + local.admission(aid, "TakeLoadedSkewer") if new_item == "take" else now
                new = zp.HeatedItem("new", 0.0, 1.0, retrievers=(self.aid,))
            result = _finite_projection(zp.admit(now, aid, busy + commit_s, items, actors, fall_s=self.rt.fall_s,
                            remove_exit_s={self.aid: self.exit_s},
                            after_remove_s={self.aid: self._after_remove_tail()},
                            margin_s=self.margin, new_item=new, new_item_entry_s=entry))
            if not result.ok and self._unknown_future() and isfinite(busy):
                result = self._next_exit_bound(commit_s, self.margin,
                    extra=new if new is not None else next((row for row in items if row.item == prospective), None),
                    include_held_tail=not candidate)
            return result

        view.project = MethodType(project, view)
        return view

    def projection(self):
        return self.view().project(self.now, self.aid, 0.0)

    def command_admission(self, command, default_delay_s):
        """Guard delay commands as well as starts, without choosing a task.

        wait/continue keep motion running: their decision delay overlaps current
        work. stop pauses it indefinitely, so it cannot claim a future exit.
        """
        kind = command.get("type")
        if kind == "start_task":
            return zp.Projection(True)
        if kind not in ("wait", "continue", "stop"):
            return zp.Projection(False, [], "unsupported Human command")
        if kind == "continue" and self.held_chain_options is not None and self.c.executor.current is None:
            return zp.Projection(False, [], "idle continue has no running/resumable execution")
        heated = [h for h in self.items if h.rate > 0]
        if kind == "stop":
            return zp.Projection(not heated, [], "indefinite pause cannot reserve a required heat exit" if heated else "")
        try:
            delay = float(command.get("duration_s") or default_delay_s)
        except (TypeError, ValueError):
            return zp.Projection(False, [], "decision delay must be a finite positive duration")
        if not isfinite(delay) or delay <= 0:
            return zp.Projection(False, [], "decision delay must be a finite positive duration")
        if self.held_chain_options is not None and not heated:
            return zp.Projection(True, [], "no active heat deadline; preserve actual motion/holding, release feasibility unchanged")
        busy = self.remaining["remaining_s"] + self._held_tail()
        horizon = max(busy, delay)
        projection = (self.view().project(self.now, self.aid, horizon - busy) if isfinite(busy)
                      else zp.Projection(False, [], "unknown/blocked held-chain branch; no finite hand-free witness"))
        if (not projection.ok and self.held_chain_options is not None and kind == "continue"
                and self.c.executor.current is not None and self.c.executor.current["task"] == "RemoveFromRack"):
            return self._next_exit_bound(max(0., delay - self.remaining["remaining_s"]), 0.,
                                         target=self.c.executor.current["info"]["item"], actual_removal=True)
        if projection.ok:
            return projection
        if kind == "continue" and self.c.executor.current is not None and delay <= busy:
            result = _finite_projection(zp.project(self.now, self.items,
                                [zp.ActorPlan(self.aid, self.now + busy, self.remaining["can_retrieve"])],
                                fall_s=self.rt.fall_s, remove_exit_s={self.aid: self.exit_s},
                                after_remove_s={self.aid: self._after_remove_tail()},
                                margin_s=0.))
            if result.ok and all(row.get("slack_s") is not None and row["slack_s"] > 0 for row in result.rows):
                result.reason = "continue actual commitment; nominal buffer unavailable, expected exit still timely"
                return result
        projection.reason = "command delays required retrieval: " + projection.reason
        return projection

    def rejection_recheck(self, has_admissible_task):
        """Use authored cadence, shortening only for a useful positive horizon.

        A vanishing/infeasible horizon must not turn repeated rejected choices
        into model calls at every control tick. It is reported, not called safe.
        """
        cfg = self.rt.package["runtime"]
        cadence, tick = float(cfg["decision_interval_s"]), float(cfg["control_tick_s"])
        projection = self.projection()
        slacks = [row["slack_s"] for row in projection.rows if row.get("slack_s") is not None]
        horizon = min(slacks) - self.margin if slacks else None
        useful = bool(has_admissible_task and projection.ok and horizon is not None and horizon > tick)
        delay = min(cadence, horizon) if useful else cadence
        return delay, dict(delay_s=delay, authored_cadence_s=cadence, nominal_horizon_s=horizon,
                           status="positive useful horizon" if useful else
                                  "no useful estimated safe recheck horizon; authored cadence retained",
                           projection_reason=projection.reason,
                           estimated_no_safe_capacity=not projection.ok or not has_admissible_task)

    def thermal_facts(self):
        rows = {}
        for key, item in self.rt.items.items():
            dose, fallen = self.rt.item_dose(key), self.rt.item_fallen(key)
            session = self.rt.sessions.state[key]
            unusable = bool(fallen or session["terminal"] is not None or session["violations"]
                            or item["phase"] == "discarded")
            rows[key] = dict(phase=item["phase"], stage=self.rt.item_stage(key), cumulative_dose_s=dose,
                             measured_dose_rate=self.rt.item_rate(key), heated=bool(session["heated"]),
                             cooked_ready=bool(not unusable and self.rt.success_s <= dose < self.rt.fall_s),
                             successful_heat_exit=bool(self.rt.sessions.roast_ok_at_exit(key, fallen)),
                             recoverable_underdone=bool(self.rt.sessions.recoverable_underdone(key)),
                             unusable=unusable, fallen=fallen, latest_exit_dose_s=session["latest_exit_dose"],
                             heat_intervals=len(session["intervals"]))
        return rows

    def admit(self, task, info):
        if self.c.executor.current is not None:
            return zp.Projection(False, [], "Human execution still running; continue its actual commitment")
        if not self.remaining["can_retrieve"]:
            return zp.Projection(False, [], "Human motion paused or blocked; resume/reconsider current state")
        if task == "RemoveFromRack":
            key = info["item"]
            f = self.thermal_facts()[key]
            threshold = self.rt.success_s
            if f["unusable"]:
                return zp.Projection(False, [], "material unusable; not a normal roast retrieval")
            if self.rt.item_dose(key) < threshold:
                return zp.Projection(False, [], "normal retrieval not ready: cumulative dose below configured cook threshold")
            items = [replace(h, assigned=self.aid, assigned_exit_s=self.now + self.exit_s)
                     if h.item == key else h for h in self.items]
            busy = max(self.exit_s, self.rules.admission(self.aid, task)) + self._scheduling_tail(key)
            result = _finite_projection(zp.project(self.now, items, [zp.ActorPlan(self.aid, self.now + busy)],
                                fall_s=self.rt.fall_s, remove_exit_s={self.aid: self.exit_s},
                                after_remove_s={self.aid: self._after_remove_tail()},
                                margin_s=0.0))
            if not result.ok and self.held_chain_options is not None:
                first_exit = self._next_exit_bound(max(self.exit_s, self.rules.admission(self.aid, task)),
                                                   0., target=key, actual_removal=True)
                if self._unknown_future() or getattr(first_exit, "projection_kind", None) == "best_effort_urgent_exit":
                    return first_exit
            if any(row.get("slack_s") is not None and row["slack_s"] <= 0 for row in result.rows):
                return zp.Projection(False, result.rows, "estimated retrieval exit cannot precede fall")
            if result.ok and any(row["slack_s"] < self.margin for row in result.rows):
                result.reason = "urgent normal retrieval: nominal planning buffer not met; exit still precedes fall"
            return result
        commit = self.rules.admission(self.aid, task)
        new = None
        prospective = None
        if task == "TakeLoadedSkewer":
            commit += self.rules.admission(self.aid, "PlaceOnRack")
            new = "take"
        elif task == "PlaceOnRack":
            prospective = info["item"]
        result = self.view(candidate=True, prospective=prospective).receiving_projection(
            self.now, self.aid, commit, new, dict(info, task=task))
        if not result.ok and self._unknown_future() and self.rules.holding(self.aid) is None:
            extra = zp.HeatedItem(prospective, self.rt.item_dose(prospective), 1., retrievers=(self.aid,)) if prospective else None
            result = self._next_exit_bound(commit, self.margin, extra=extra)
        if (not result.ok and task in HELD_RELEASE_TASKS
                and set(getattr(self.c.executor.human, "attached", ())) & set(self._held_names(info))):
            result = zp.Projection(True, result.rows, "held-object release admitted despite future-base witness: "
                                   + str(result.reason))
            result.full_chain_feasible = False
        return result

    def _held_names(self, info):
        item = info.get("material") or info.get("item")
        rod = self.rt.items.get(item) if isinstance(item, str) else None
        return [rod["skewer"], rod["marshmallow"]] if rod else [item]

    def filter(self, physical, details):
        available, definitions, decisions, tasks = dict(physical), {}, {}, {}
        state = self.rules.snapshot().observed
        for task, why in physical.items():
            if why:
                continue
            offered = details.get(task, {})
            if not offered.get("item"):
                available[task] = "no observed physical binding; query current candidates"
                continue
            try:
                info = self.rules.binding(self.aid, task, item=offered.get("item"))
                result = self.rules.start_evaluation(task, info)
                if result.satisfied is not True:
                    available[task] = result.reason
                    continue
            except ValueError as error:
                available[task] = str(error)
                continue
            atomic = self.rules.ground_task(self.aid, task, info, state)
            tasks[atomic.id] = atomic
            projection = self.admit(task, info)
            available[task] = "" if projection.ok else projection.reason
            slacks = [r["slack_s"] for r in projection.rows if r.get("slack_s") is not None]
            commitment = self.rules.admission(self.aid, task)
            if task == "TakeLoadedSkewer":
                commitment += self.rules.admission(self.aid, "PlaceOnRack")
            decisions[task] = dict(binding=info["item"], admitted=projection.ok, reason=projection.reason,
                                   estimated_commitment_s=commitment,
                                   tightest_retrieval_slack_s=min(slacks) if slacks else None,
                                   nominal_margin_met=all(s >= self.margin for s in slacks),
                                   projection=projection.rows)
            if self.held_chain_options is not None:
                decisions[task].update(projection_kind=getattr(projection, "projection_kind", "full_estimated_chain"),
                                       full_chain_feasible=getattr(projection, "full_chain_feasible", projection.ok),
                                       prospective_chain_estimates=self.prospective_estimates)
            if projection.ok:
                definitions[task] = dict(offered, timing=decisions[task])
        recipe, _ = self.rules.recipe_view({}, state, self.rules.items,
                                           {self.aid: {a.skill: a.params for a in tasks.values()}})
        _, ranking = self.view(candidate=True).rank_candidates(recipe, self.aid, list(recipe.tasks), state)
        return available, definitions, dict(
            physical_available_tasks=[task for task, why in physical.items() if not why],
            task_admission=decisions, shared_retrieval_guidance=ranking["retrieval_candidates"],
            selector_guidance_semantics="preference only; task_admission defines safe choices; "
                                         "nonurgent ready retrieval may coexist with admitted preparation")

    def toasting_facts(self):
        """Plain toasting summary for the H+R Human: information only, never a directive.

        Per skewer on the heater: seconds toasted so far (cumulative dose), estimated seconds until it is ready and
        until it would fall, and the latest estimated safe moment to start taking it off (fall minus the retrieval
        exit budget and the policy margin). Plus free rack positions and the estimated time from starting a fresh
        skewer until it is ready (take + place estimates + the cook threshold). Estimates use the same authored
        / own-observed budgets as the timing guard; rates are the current measured ones (1.0 fallback on the rack).
        """
        rt = self.rt
        own_side = str(self.c.actor.get("side", "human"))
        on_heater = []
        for item in self.items:
            if item.rate <= 0:
                continue
            to_fall = max(0.0, rt.fall_s - item.dose) / item.rate
            on_heater.append(dict(
                skewer=item.item, owner="yours" if str(rt.items[item.item].get("side")) == own_side else "partner's",
                toasted_s=round(item.dose, 1), ready_now=bool(rt.success_s <= item.dose < rt.fall_s),
                estimated_time_until_ready_s=round(max(0.0, rt.success_s - item.dose) / item.rate, 1),
                estimated_time_until_falls_s=round(to_fall, 1),
                latest_safe_start_of_removal_in_s=round(to_fall - self.exit_s - self.margin, 1),
                being_removed=item.assigned is not None))
        line = getattr(rt, "rack_line", None)
        if line is not None:
            attached = rt.attached()
            free = [p.index for p in line.positions if rt.rack_free(p.index, attached)]
            capacity_left = max(0, int(rt.K) - len(rt.rack_occupancy()))
        else:
            free, capacity_left = [], 0
        waiting = sum(1 for it in rt.items.values() if it["phase"] == "supply" and str(it.get("side")) == own_side)
        start_s = self.rules.admission(self.aid, "TakeLoadedSkewer") + self.rules.admission(self.aid, "PlaceOnRack")
        return dict(on_heater=sorted(on_heater, key=lambda row: row["latest_safe_start_of_removal_in_s"]),
                    free_rack_positions=len(free) if capacity_left else 0, rack_capacity=int(getattr(rt, "K", 0) or 0),
                    untoasted_skewers_on_your_stand=waiting,
                    fresh_skewer=dict(estimated_take_and_place_s=round(start_s, 1), toast_until_ready_s=rt.success_s,
                                      safe_window_after_ready_s=rt.fall_s - rt.success_s,
                                      estimated_ready_if_started_now_in_s=round(start_s + rt.success_s, 1)),
                    basis="estimates from authored/own-observed budgets and current measured dose; may change")

    def facts(self):
        projection = self.projection()
        view = self.view()
        hard = _finite_projection(zp.project(self.now, self.items, view.actor_plans(self.now), fall_s=self.rt.fall_s,
                          remove_exit_s={self.aid: self.exit_s},
                          after_remove_s={self.aid: self._after_remove_tail()}, margin_s=0.))
        hard_ok = hard.ok and all(row.get("slack_s") is not None and row["slack_s"] > 0 for row in hard.rows)
        items = self.thermal_facts()
        rows = []
        for item in self.items:
            due = zp.deadline(self.now, item.dose, item.rate, self.rt.fall_s)
            rows.append(dict(item=item.item, estimated_deadline_s=due if isfinite(due) else None,
                             estimated_time_to_fall_s=due - self.now if isfinite(due) else None,
                             measured_rate=self.rt.item_rate(item.item), projection_rate=item.rate,
                             rate_assumption="current measured rate; on-rack zero rate uses shared conservative 1.0 fallback; may change",
                             urgent=zp.urgent(self.now, item, self.now + self.remaining["remaining_s"],
                                              self.exit_s, fall_s=self.rt.fall_s, margin_s=self.margin,
                                              slack_s=float(self.rules.policy_cfg.get("retrieval_decision_slack_s", 2.0)))))
        toasting = self.toasting_facts()
        return dict(visibility="private Human structured ground truth", measured_at_s=self.now, items=items,
                    toasting=toasting,
                    thresholds=dict(cook_dose_s=self.rt.success_s, fall_dose_s=self.rt.fall_s),
                    configured_cooking_window_valid=self.rt.success_s < self.rt.fall_s,
                    normal_retrieval_readiness_basis="current cumulative dose reaches configured cook dose; "
                                                     "no certified minimum approach-to-heat-exit duration is available",
                    estimated_timing=dict(basis="authored admission_s bounded below by own observed mean; current measured facts, no future help from the robot",
                                          current_commitment=self.remaining, retrieval_exit_s=self.exit_s,
                                          held_chain_options=self.held_chain_options,
                                          hand_free_tail_s=self._held_tail() if isfinite(self._held_tail()) else None,
                                          hand_free_tail_known=isfinite(self._held_tail()),
                                          exit_duration_basis="conservative budget; not a minimum heating duration",
                                          retrieval_margin_s=self.margin, deadlines=rows,
                                          nominal_margin_feasible=getattr(projection, "full_chain_feasible", projection.ok), reason=projection.reason,
                                          prospective_chain_estimates=self.prospective_estimates,
                                          estimated_exit_feasible=hard_ok, hard_exit_projection=hard.rows,
                                          projection=projection.rows))
