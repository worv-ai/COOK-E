"""S'mores Qwen H-H (condition ``pair-qwen``): two model persons on the two-person scene, no robot.

Each person is the H-R person (run.Episode's person: hp.QwenHuman through hp.OpenRouterClient, the S'mores branch's
prompt profile, response contract, timing admission, retry guard and skills) on his own PersonSeat, with the other
person as his PersonPartner (cooke/human/person_seat.py; adapter scripts/run/smores/seat.py).
Toward each other they use the rules the H-R person uses toward the robot:

- one shared motion guard over both bodies. A hold by the partner's BODY has the no-deeper exception the H-R person
  has toward the robot's body (a motion that comes no closer goes on); a hold by the partner's earlier admitted PATH
  stays (the later path waits; a tie goes to seat 0: SharedSpaceGuard's order);
- per seat: the block clock (decide at 1 s, give up at 15 s), the retract relief (partner_kind "person"), retry when
  clear, the own-stall exit and the hold ladder, the idle-wait limit;
- a job is refused only for what the partner HOLDS (smores.repair.partner_conflict: "target held by another Human");
- each seat samples on its own seed (seed + 1000 * seat); a partner line wakes a person at most once per second;
- both are asked on the same frozen state (thinking is free: latency-free only, comm-on or comm-off) and their answers are
  applied in seat order, each start validated again by the engine (Episode.start_human_choice).

The world (scene, physics, heat, recorder, goal and its 2 s hold, the time limit) is the scripted pair's (run.Episode
with condition "pair"); only the persons differ. No early stop: the goal held or the time limit ends the run.
episode.json: ``seats`` (per seat: label, seed, decisions, commands, human_blocked, human_own_stall with its release,
human_forced_retracts, clearance_events, retry_when_clear), the top-level ``human_blocked`` (one record per person),
``human_own_stall`` (totals, ``per_seat``), ``mutual_stall`` (evaluation/deadlock.py) and ``human_activity``.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

from scripts.run.smores import run as runner

TICK = runner.TICK
MESSAGE_WAKE_GAP_S = 1.0
SEAT_SEED_STEP = 1000


class SeatLedger:
    """The run's usage ledger (run_usage.RunUsage) for one seat: QwenHuman logs every call as actor "human" with its
    own call ids, so both seats' rows carry ``seat`` to tell them apart (as pair_qwen_run.SeatLedger)."""

    def __init__(self, ledger, seat: int):
        self.ledger, self.seat = ledger, seat

    def write(self, event, actor, call_id, **data):
        return self.ledger.write(event, actor, call_id, **dict(data, seat=self.seat))

    def response(self, actor, call_id, meta, **data):
        return self.ledger.response(actor, call_id, meta, **dict(data, seat=self.seat))

    def __getattr__(self, name):
        return getattr(self.ledger, name)


class Mind(runner.Episode):
    """One model person of the pair: run.Episode's person (his decision state and methods) on the host's world."""

    def __init__(self, host, index: int):
        from scripts.run.smores.human_requests import PartnerRequestTracker, world_continues  # noqa: F401
        from scripts.run.smores.views import HumanViews
        from cooke.runtime import talk_channel
        from cooke.runtime.run_schedule import DecisionSchedule
        from cooke.human import human_policy as hp

        actor = host.c.actors[index]
        s = host.spec
        self.host, self.index = host, index
        self.args, self.spec, self.operator_stop = host.args, host.spec, None
        self.collab, self.rehearsal, self.idle_robot = False, host.rehearsal, False
        self.c = SimpleNamespace(**{**vars(host.c), "executor": actor["executor"], "agent": actor["agent"],
                                    "actor": actor, "hold": actor["hold"], "model": actor["model"]})
        self.goal, self.recorder, self.talk, self.started = host.goal, host.recorder, host.talk, host.started
        self.usage = SeatLedger(host.usage, index)
        self.schedule = DecisionSchedule("simultaneous", 0)
        self.heard, self.next_human, self.human_decisions = 0, 0.0, 0
        self.human_paused, self.robot_frozen, self.robot_controls = False, False, {}
        self.seat, self.pause_reason, self.robot_frozen_at, self.robot_stop = None, None, None, None
        self.space_guard, self.protocol, self.retry_clear, self.guard_path = host.pair_guard, None, None, None
        self.last_available, self.runtime_shortfall = {}, []
        self.robot, self.qwen, self.views, self.observer = None, None, None, None
        self.human_coordinator, self.human_speech, self.human_decision_context = None, None, None
        self.atomic_results, self.command_results = [], []
        self.joint_budget, self.api_failure, self.live = None, None, None
        self.retry_guard = self.geom_motion = self.conditional_wait = self.last_wake_reason = None
        self.peers = [(a["model"], a["executor"], a["hold"]) for a in host.c.actors]
        label = talk_channel.seat_label(index, len(host.c.actors))
        folder = host.args.out / f"human_{index}"
        self.seed = host.args.seed + SEAT_SEED_STEP * index
        if self.rehearsal:
            client = runner.RehearsalHuman(s["dialogue_enabled"])
        else:
            client = hp.OpenRouterClient(
                s["qwen_model"], "candidates", list(self.c.executor.tasks), s["qwen_max_cost_usd"],
                reasoning=s["qwen_reasoning"], reasoning_tokens=s.get("qwen_reasoning_tokens"),
                sampling=s["qwen_sampling"], provider=s["qwen_provider"], send_seed=s["qwen_send_seed"],
                partner_noun=hp.OTHER_PERSON)
        self.views = HumanViews(actor["model"], host.c.data, host.c.scene, folder / "frames", s["person_views"],
                                view=host.pair_view, camera_prefix="" if index == 0 else "other__",
                                top_azimuth=180 if index == 0 else 0)
        self.human_sources = self.configure_person(client, folder=folder, seed=self.seed,
                                                   partner_noun=hp.OTHER_PERSON, actor_label=label)
        self.setup_retry_guard()

    def after_update(self, previous, result, now) -> bool:
        """His executor's result of this tick, as run.Episode.control handles the one person's (no early stop)."""
        c = self.c
        if result and c.executor.current is None and self.human_paused:
            self.human_paused, self.pause_reason = False, None
            self.protocol.update_clearance(False, now)
        if not result:
            return False
        item = (previous or {}).get("info", {}).get("item") if previous else None
        result = dict(result, item=result.get("item") or item, actor_id=c.actor["id"], side=c.actor["side"])
        if previous is not None and self.retry_guard is not None:
            self.note_human_result(previous, result, now)
        if previous is not None and getattr(self, "seat", None) is not None:
            self.lease_release_step(previous, result, now)
        if previous is not None and self.partner_requests is not None and result.get("status") != "superseded":
            self.partner_requests.note_result(previous.get("task"), bool(
                result.get("ok") and result.get("motion_ok") and result.get("task_satisfied") is True), now)
        if previous and self.human_coordinator is not None:
            info = previous["info"]
            preserved = self.history_preserved(info["item"], info.get("thermal_history_before"))
            verified = result.get("task_satisfied") is True and preserved
            self.native_execution_event(previous["task"], info, "effect_verified" if verified else "failed",
                                        dict(task_satisfied=result.get("task_satisfied") is True,
                                             history_preserved=preserved,
                                             support_valid=result.get("task_satisfied") is True,
                                             native_result=json.loads(json.dumps(result, default=self.recorder._json))))
        self.atomic_results.append(result)
        self.host.atomic_results.append(result)
        print(json.dumps(dict(atomic=len(self.host.atomic_results), **{
            key: result.get(key) for key in ("actor_id", "task", "item", "t_end", "ok", "motion_ok",
                                             "task_satisfied")})), flush=True)
        return True


class PairQwenEpisode(runner.Episode):
    """The two-person world (the scripted pair's) with two model persons on their seats."""

    def __init__(self, args, spec, *, operator_stop=None):
        from cooke.evaluation.deadlock import MutualStall
        from cooke.evaluation.retract_rule import RetractRelief
        from cooke.human.person_seat import PersonPartner
        from cooke.human.shared_plate_guard import SharedSpaceGuard

        world = argparse.Namespace(**{**vars(args), "condition": "pair"})
        super().__init__(world, spec, operator_stop=operator_stop)
        self.args = args
        c = self.c
        self.pair_guard = SharedSpaceGuard(c.model, c.data, [a["executor"].human for a in c.actors],
                                           bind_interactions=False)
        for actor in c.actors:
            actor["executor"].human.shared_space_guard = self.pair_guard
        self.minds = [Mind(self, i) for i in range(len(c.actors))]
        for mind in self.minds:
            other = self.minds[1 - mind.index]
            mind.seat_person(self.partner_of(other, PersonPartner), index=mind.index, seats=len(self.minds),
                             retract=RetractRelief(partner_kind="person"), message_wake_gap_s=MESSAGE_WAKE_GAP_S)
        self.mutual = MutualStall(actors=tuple(m.seat.label for m in self.minds))
        self.human_paused = [False] * len(self.minds)
        self.save_settings()

    def partner_of(self, other, cls):
        """What a person sees of ``other``, in robot_observed's keys: his hands (measured, world frame), what he
        holds, his body with what he carries (the guard's geoms of his index), and whether he has finished."""
        import mujoco
        import numpy as np

        h, model, data = other.c.executor.human, self.c.model, self.c.data
        sides = {"l": "left", "r": "right"}

        def hands():
            out = {}
            for side, name in sides.items():
                body = int(h.hand_body[side])
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
                out[name] = (np.asarray(data.xpos[body], float).tolist(), np.asarray(velocity[3:], float).tolist())
            return out

        def stopped():
            return other.human_decisions >= self.spec["human_decisions"] and not other.c.executor.running()

        from cooke.runtime import talk_channel

        return cls(talk_channel.seat_label(other.index, len(self.c.actors)), hands,
                   holding=lambda: {n: sides.get(v[0], v[0]) for n, v in h.attached.items()},
                   geoms=lambda: self.pair_guard._actor_geoms(other.index), stopped=stopped)

    def save_settings(self):
        from cooke.runtime.run_spec import save_resolved

        first = self.minds[0]
        try:
            save_resolved(self.args.out, argparse.Namespace(**self.spec),
                          dict(human=first.qwen.prompt, human_1=self.minds[1].qwen.prompt, public_card=self.goal),
                          dict(human=first.human_sources))
        except Exception as error:  # noqa: BLE001 - the resolved-settings record never stops an episode
            print(f"pair-qwen: resolved settings not written ({type(error).__name__}: {error})", flush=True)

    def control(self):
        from cooke.evaluation.deadlock import actor_stalled

        c, now, minds = self.c, float(self.c.data.time), self.minds
        c.runtime.update(now)
        c.rules.observe()
        proposals = []
        for mind in minds:
            ex = mind.c.executor
            running = ex.current is not None
            proposals.append(ex.reservation_preview(ex.adapter.motion.execution_now(now), TICK) if running else [])
        reasons = self.pair_guard.reasons(proposals)
        blockers = getattr(self.pair_guard, "blockers", None) or [set() for _ in minds]
        for mind in minds:
            i = mind.index
            reason = reasons[i]
            if reason and (1 - i) in blockers[i] and not self.pair_guard.deepens(proposals[i], actor=i):
                reason = None
            mind.guard_step(now, guarded=(proposals[i], reason))
        ended = []
        for mind in minds:
            previous = mind.c.executor.current
            result = mind.c.executor.update(mind.c.hold, TICK, paused=mind.human_paused)
            ended.append(mind.after_update(previous, result, now))
        native = c.runtime.goal()
        shared = c.rules.goal().satisfied is True
        progress = dict(completed=native["completed"], native_satisfied=native["satisfied"],
                        shared_satisfied=shared, **self.progress_state(native))
        if not self.goal_progress or any(self.goal_progress[-1][k] != v for k, v in progress.items()):
            self.goal_progress.append(dict(t=now, **progress))
        if self.hold.update(now, native["satisfied"] and shared):
            self.stop = "success"
            return False
        if c.runtime.fail and not self.runtime_shortfall:
            self.runtime_shortfall.append(dict(c.runtime.fail))
            self.recorder.event("supply_shortfall", now, actor_id="task",
                                **{k: v for k, v in c.runtime.fail.items() if k not in ("kind", "t", "actor_id")})
        decided = [mind.human_decide(now, ended[mind.index]) for mind in minds]
        for mind, answer in zip(minds, decided):
            if answer is not None:
                mind.human_apply(now, answer)
        stalled, why = [], []
        for mind in minds:
            ex = mind.c.executor
            human = ex.human
            context = ex.activity()
            if context["category"] not in ("active_work", "wait", "unknown"):
                context.update(category="active_work", hold_activity=context["category"])
            if mind.human_paused:
                context.update(category="wait", wait_reason=mind.pause_reason)
            self.recorder.activity(mind.actor_label, now, **context)
            moving = bool(human.frames or human.queue) and not mind.human_paused
            waiting = ex.current is None and now < mind.next_human
            finished = mind.human_decisions >= self.spec["human_decisions"] and ex.current is None
            stalled.append(actor_stalled(moving=moving, running=ex.current is not None, paused=mind.human_paused,
                                         waiting=waiting, finished=finished))
            why.append(dict(task=(ex.current or {}).get("task"), paused=mind.pause_reason, waiting=bool(waiting),
                            held=sorted(human.attached)))
        self.mutual.update(now, stalled, not (native["satisfied"] and shared), why)
        self.human_paused = [mind.human_paused for mind in minds]
        for event in c.runtime.events[self.event_cursor:]:
            self.events.write(json.dumps(event, default=self.recorder._json) + "\n")
        self.event_cursor = len(c.runtime.events)
        self.raw_diagnostics()
        self.next_control = now + TICK
        return True

    def finish_record(self, episode):
        end = float(self.c.data.time)
        minds = self.minds
        records = [mind.seat.record(end) for mind in minds]
        episode["seats"] = [
            dict(seat=mind.index, label=mind.seat.label, actor=mind.c.actor["id"], side=mind.c.actor["side"],
                 seed=mind.seed, human_decisions=mind.human_decisions, command_results=mind.command_results,
                 skills=mind.atomic_results, clearance_events=mind.protocol.clearance_events,
                 retry_when_clear=mind.retry_clear.events[-200:],
                 partner_requests=mind.partner_requests.summary() if mind.partner_requests is not None else None,
                 human_retry_guard=mind.retry_guard.summary() if mind.retry_guard is not None else None, **record)
            for mind, record in zip(minds, records)
        ]
        for key in ("human_blocked", "human_forced_retracts"):
            if any(key in r for r in records):
                episode[key] = [r.get(key) for r in records]
        stalls = [r["human_own_stall"] for r in records if "human_own_stall" in r]
        if stalls:
            releases = [s["release"] for s in stalls if "release" in s]
            episode["human_own_stall"] = dict(
                rule=stalls[0]["rule"], stalled_s=round(sum(s["stalled_s"] for s in stalls), 2),
                exits=sum(s["exits"] for s in stalls), attempts=sum(s["attempts"] for s in stalls), per_seat=stalls)
            if releases:
                episode["human_own_stall"]["release"] = dict(
                    rule=releases[0]["rule"], releases=sum(r["releases"] for r in releases),
                    attempts=sum(r["attempts"] for r in releases))
        commands = [dict(row, seat=mind.index) for mind in minds for row in mind.command_results]
        episode.update(
            condition="pair-qwen", partner="person", n_people=len(minds), message_wake_gap_s=MESSAGE_WAKE_GAP_S,
            mutual_stall=self.mutual.record(end), human_activity=self.recorder.activity_summary(),
            human_decisions=sum(mind.human_decisions for mind in minds),
            command_results=sorted(commands, key=lambda row: (row.get("t", 0.0), row["seat"])),
            policy="QwenHuman (two persons)", task_shortfall=self.runtime_shortfall or None,
            human_model="stand-in (rehearsal)" if self.rehearsal else self.spec.get("qwen_model"), robot_model=None,
            human=dict(skills=[dict(row, seat=mind.index) for mind in minds for row in mind.atomic_results]))
        for mind in minds:
            mind.views.close()
