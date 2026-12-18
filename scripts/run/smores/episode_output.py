from __future__ import annotations

from dataclasses import asdict
import json
import os
import time
from cooke.runtime import shared_physics


class EpisodeOutput:
    def finish_record(self, episode):
        """A host's own episode.json keys (pair_qwen.py: the two seats' records)."""

    def finish(self):
        c = self.c
        if self.stop == "robot_call_cap":
            self.drain_robot_call_cap()
        for executor in ([a["executor"] for a in c.actors] if self.two_bodies else [c.executor]):
            executor.close()
        self.recorder.state(c.data, force=True)
        for event in c.runtime.events[self.event_cursor:]:
            self.events.write(json.dumps(event, default=self.recorder._json)+"\n")
        self.event_cursor = len(c.runtime.events)
        self.raw_diagnostics(force=True)
        episode = dict(task="smores", task_id=c.runtime.task_id, stop=self.stop, error=self.error,
                       physics=shared_physics.record(c.model),
                       condition=self.args.condition,
                       source_revision=os.environ.get("COOKE_SOURCE_REVISION"),
                       api_failure=getattr(self, "api_failure", None),
                       last_good_record=dict(human_decisions=self.human_decisions,
                                             applied_commands=len(self.command_results),
                                             robot_successful_decisions=self.robot.run.calls
                                             if self.robot and self.robot.run else 0),
                       success=self.stop == "success" and self.error is None,
                       sim_s=float(c.data.time), native_goal=c.runtime.goal(),
                       shared_goal=asdict(c.rules.goal()), atomic_results=self.atomic_results,
                       command_results=self.command_results, communication=self.talk.log(),
                       fixed_horizon_s=self.spec["sim_cap_s"], native_check=self.args.native_check,
                       recipe_options=dict(top_cracker=bool(getattr(c.runtime, "top_cracker_enabled", True))),
                       horizon=self.spec.get("smores_horizon"),
                       robot_frozen=self.robot_frozen, human_decisions=self.human_decisions,
                       elapsed_wall_s=time.monotonic()-self.started,
                       explicit_human_planning_wall_s=getattr(self, "planning_wall_s", 0.),
                       termination_scope="whole_episode",
                       robot_call_limit=dict(configured=self.spec.get("robot_calls"),
                                             successful_decisions=self.robot.run.calls if self.robot and self.robot.run else 0,
                                             reached=bool(self.robot and self.robot.run
                                                          and self.robot.run.calls >= self.robot.max_calls),
                                             after_cap=("stop whole episode; no further physics"
                                                        if self.spec.get("at_robot_call_cap") == "stop" else
                                                        "freeze Robot; Human/physics/heat continue")),
                       robot_call_cap_stop=getattr(self, "robot_call_cap_stop", None),
                       partner_requests=(self.partner_requests.summary()
                                         if getattr(self, "partner_requests", None) is not None else None),
                       human_retry_guard=(self.retry_guard.summary()
                                          if getattr(self, "retry_guard", None) is not None else None),
                       robot_call_cap_drain=getattr(self, "robot_call_cap_drain", None),
                       robot_decisions=list(self.robot.run.decisions) if self.robot and self.robot.run else [],
                       executor=type(c.executor).__name__,
                       test_call_cap=1 if self.args.native_models else None,
                       seed=self.args.seed, policy="task-authored graph and urgency selector" if self.qwen is None else "QwenHuman",
                       goal=self.goal, goal_progress=self.goal_progress,
                       success_hold=dict(required_s=self.hold.seconds, since_s=self.hold.since,
                                         observed_s=0. if self.hold.since is None else float(c.data.time)-self.hold.since),
                       thermal=c.runtime.heat.record(),
                       heat_report=c.runtime.heat_report(),
                       goal_version=c.runtime.goal_version,
                       joint_budget=None,
                       active_execution=c.executor.execution_observation(),
                       active_atomic=(dict(task=c.executor.current["task"], t_start=c.executor.current["t_start"],
                                           item=c.executor.current["info"]["item"])
                                      if c.executor.current is not None else None),
                       n_people=len(c.actors) if self.two_bodies else 1,
                       actors=([self.actor_state(a) for a in c.actors] if self.two_bodies else None),
                       limits="bounded native diagnostic; not a completed evaluation" if self.args.native_check else None)
        live = getattr(self, "live", None)
        if live is not None:
            live.write_status("finished")
            episode.update(debug_session=True, evaluation_result=False, live_control=live.metadata(),
                           limits=(episode["limits"] + "; " if episode["limits"] else "")
                           + "live-control debugging session (pause/reload/retry); not an evaluation result")
        stopper = getattr(self, "operator_stop", None)
        if stopper is not None and stopper():
            self.drain_operator_stop()
            self.stop = episode["stop"] = "operator_stop"
            episode.update(success=False, operator_stop=stopper.metadata(),
                           api_failure=getattr(self, "api_failure", None))
        episode["human"] = dict(skills=[r for r in self.atomic_results if str(r.get("actor_id", "0")) == "0"])
        episode.update(robot_stop=getattr(self, "robot_stop", None),
                       robot_frozen_at_s=getattr(self, "robot_frozen_at", None),
                       task_shortfall=getattr(self, "runtime_shortfall", None) or None, start_jitter=None)
        if getattr(self, "collab", False):
            scripted = bool(self.robot) and (self.rehearsal or self.idle_robot) and not self.args.native_models
            episode.update(robot_model="scripted" if scripted else self.spec.get("robot_model"),
                           human_model="stand-in (rehearsal)" if self.rehearsal or os.environ.get("HRC_HUMAN_STANDIN") == "1"
                           else self.spec.get("qwen_model"))
        if getattr(self, "seat", None) is not None:
            end = float(c.data.time)
            episode["human_activity"] = self.recorder.activity_summary()
            episode.update(self.seat.record(end))
            episode["clearance_events"] = self.protocol.clearance_events
            episode["retry_when_clear"] = self.retry_clear.events[-200:]
        from cooke.evaluation import metric_checks
        ladder = metric_checks.ladder_record()
        if ladder is not None:
            episode["standin_ladder"] = ladder
        if getattr(self, "physics_failure", None) is not None:
            episode["physics_failure"] = self.physics_failure
        self.finish_record(episode)
        (self.args.out / "episode.json").write_text(json.dumps(episode, indent=2, default=self.recorder._json))
        if self.two_bodies:
            for actor in c.actors:
                (self.args.out / f"human-{actor['id']}-motion.jsonl").write_text("".join(
                    json.dumps(dict(row, actor_id=actor["id"]), default=self.recorder._json)+"\n"
                    for row in actor["executor"].human.log))
        else:
            (self.args.out / "human-motion.jsonl").write_text("".join(
                json.dumps(row, default=self.recorder._json)+"\n" for row in c.executor.human.log))
        if self.robot:
            self.robot.finish(success=episode["success"], reason=self.stop)
            self.robot.render.close()
        if self.views:
            self.views.close()
        self.events.close()
        self.raw.close()
        self.recorder.close(float(c.data.time))
        from cooke.evaluation.run_metrics import write_metrics
        write_metrics(self.args.out)
        print(json.dumps(dict(stop=self.stop, error=self.error, sim_s=float(c.data.time),
                              completed=episode["native_goal"]["completed"], atomics=len(self.atomic_results))))
