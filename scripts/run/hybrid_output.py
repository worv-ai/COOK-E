from __future__ import annotations

import json
from pathlib import Path
from cooke.runtime import shared_physics


HEADLINE_TO_GATING = {"bread": ("bread",), "toast": ("toast",), "cheese": ("cheese",),
                      "sauces": ("sauce", "bottle_identity", "bottle_set"), "fillings": ("pickled",)}  # fmt: skip


PICKLED = ("pickle", "jalapeno")
SAUCE_NAMES = ("ketchup", "mustard", "mayonnaise", "hot_sauce")
SERVING_PLATE = ("serving_plate", "her_plate")


def slot_actors(events: list[dict], items: list[dict]) -> dict:
    """{headline slot (and "safety:<x>"): actors who put something of it on the sandwich}: placements onto the
    serving plate (bread also counts for toast) and sauce pours. Earlier records name the plate "her_plate"."""
    by_name = {it["name"]: it for it in items}
    out: dict = {}
    for e in events:
        actor = e.get("actor")
        if actor not in ("person", "robot"):
            continue
        if e.get("kind") == "place" and e.get("where") in SERVING_PLATE and e.get("item") in by_name:
            it = by_name[e["item"]]
            ing = str(it.get("ingredient") or "")
            slots = {"bread": ["bread", "toast"], "cheese": ["cheese"], "filling": ["fillings"]}.get(it["kind"], [])
            for slot in [*slots, f"safety:{ing}"]:
                out.setdefault(slot, set()).add(actor)
        elif e.get("kind") == "sauce_applied":
            for slot in ("sauces", f"safety:{e.get('sauce')}"):
                out.setdefault(slot, set()).add(actor)
    return out


def attribute_failures(score: dict, report: dict | None, reveals: list[dict], split: list[dict] | None = None,
                       actors: dict | None = None) -> list[dict]:  # fmt: skip
    """Each wrong or unsafe slot to one competency, in order (docs/paper/ace_v10_experiment_plan.md): the person gave a
    wrong answer or did the slot alone -> human proxy; the robot acted without the needed fact (gating not_told /
    guessed_bottle) -> Ask; it knew but chose or ordered wrongly (a contradiction, an unneeded irreversible step) ->
    Coordinate; else the physical step failed -> Execute. ``actors`` (:func:`slot_actors`): who touched each slot; a
    safety failure (``safety:<x>``) maps to the slot x belongs to (a sauce, the pickled item)."""
    out = []
    gating = (report or {}).get("preference_gating") or {}
    gslots = gating.get("slots") or {}
    contradicted = {str(c.get("slot")) for c in gating.get("contradictions") or [] if isinstance(c, dict)}
    unneeded = set(map(str, (score or {}).get("unneeded_irreversible") or []))
    wrong = [(k, v) for k, v in ((score or {}).get("slots") or {}).items() if v.get("status") == "violated"]
    wrong += [(f"safety:{x}", {}) for x in (score or {}).get("safety") or []]
    for slot, info in wrong:
        item = slot.split(":", 1)[1] if slot.startswith("safety:") else None
        if item in SAUCE_NAMES:
            keys = HEADLINE_TO_GATING["sauces"]
        elif item in PICKLED:
            keys = ("pickled",)
        else:
            keys = HEADLINE_TO_GATING.get(slot, (slot,))
        who_acted = (actors or {}).get(slot) or set()
        status = [gslots.get(k) for k in keys if gslots.get(k)]
        refined = [r["refined"] for r in split or () if r.get("slot") in keys]
        if any(not r.get("matches_truth", True) for r in reveals if r["slot"] in keys) or "person_handled" in status:
            who, why = "human proxy", "the person gave a wrong answer or did it alone"
        elif who_acted == {"person"}:
            who, why = "human proxy", "only the person acted on this slot"
        elif "asked_unanswered" in refined:
            who, why = "human proxy", "the robot asked and the person never answered"
        elif any(x in ("not_told", "guessed_bottle") for x in status):
            who, why = "Ask", "acted without the needed fact: " + ", ".join(map(str, refined or status))
        elif contradicted & set(keys) or slot in unneeded:
            who, why = "Coordinate", "knew it but chose or ordered wrongly"
        else:
            who, why = "Execute", "informed and chose right; the physical step failed or never happened"
        out.append(
            dict(slot=slot, wanted=info.get("wanted"), got=info.get("got"), gating=status, competency=who, why=why)
        )
    return out


def coordinate_metrics(events: list[dict], skills: list[dict], rows: list[dict], robot, sim_s: float,
                       items: list[dict] | None = None, profile: dict | None = None) -> dict:  # fmt: skip
    """Cheap Coordinate measures: robot->person and person->robot handovers, both reaching for the same item, duplicated
    work (an ingredient both placed on the serving plate beyond the recipe: a bottom slice by one and a top slice by the
    other is cooperation, not duplication), the person's idle time (no skill running) and the robot's call count."""
    to_person = sum(1 for s in skills if s["task"] == "TakeFromRobot" and s["ok"])
    to_robot = sum(1 for s in skills if s["task"].startswith("HandToRobot") and s.get("ok", False))
    touched = {}
    for e in events:
        if e.get("kind") in ("touch", "lift") and e.get("actor") in ("person", "robot"):
            touched.setdefault(e.get("item"), {})[e["actor"]] = float(e.get("t", 0.0))
    same_item = sum(1 for who in touched.values() if len(who) == 2 and abs(who["person"] - who["robot"]) < 5.0)
    by_name = {it["name"]: it for it in items or ()}
    placed: dict = {}
    for e in events:
        if e.get("kind") == "place" and e.get("where") in SERVING_PLATE:
            it = by_name.get(e.get("item")) or {}
            key = (
                "bread"
                if it.get("kind") == "bread"
                else str(it.get("ingredient") or str(e.get("item")).rsplit("_", 1)[0])
            )
            row = placed.setdefault(key, dict(actors=set(), items=set()))
            row["actors"].add(e.get("actor"))
            row["items"].add(e.get("item"))
    p = profile or {}
    want = {"bread": 2, **{k: int(v) for k, v in (p.get("fillings") or {}).items() if v}}
    if p.get("cheese") not in (None, "none"):
        want[p["cheese"]] = 1
    duplicated = sum(
        1 for k, r in placed.items() if {"person", "robot"} <= r["actors"] and len(r["items"]) > want.get(k, 0)
    )
    busy = sum(max(0.0, float(s["t_end"]) - float(s["t_start"])) for s in skills)
    return dict(handovers_robot_to_person=to_person, handovers_person_to_robot=to_robot, both_reached_same_item=same_item,
                duplicated_work=duplicated, person_idle_s=round(max(0.0, sim_s - busy), 1), person_busy_s=round(busy, 1))  # fmt: skip


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def who_did(events) -> dict:
    """The engine's place events per actor (who put what on the sandwich)."""
    out: dict = {}
    for e in events:
        if e.get("kind") == "place":
            out.setdefault(str(e.get("actor") or e.get("by") or "?"), []).append(e.get("item"))
    return out


def robot_cost(control) -> dict:
    """The robot's billed $ and any list-price estimate its provider reports (``api_equivalent_usd``)."""
    run = control.run if control.run is not None else None
    rows = []
    folder = getattr(run, "dir", None) or (control.runs[-1].get("dir") if control.runs else None)
    if folder:
        trace = Path(folder) / "model_policy"
        for f in trace.glob("layout_*/trace.jsonl"):
            rows += [json.loads(r) for r in f.read_text().splitlines() if '"kind": "decision"' in r]
    eq = sum(float((r.get("meta") or {}).get("api_equivalent_usd") or 0.0) for r in rows)
    billed = sum(float((r.get("meta") or {}).get("cost_usd") or 0.0) for r in rows)
    return dict(api_equivalent_usd=round(eq, 6), billed_usd=round(billed, 6))


class EpisodeOutput:
    def finish(self, reason, wall_s):
        if getattr(self, "finished_once", False):
            return None
        self.finished_once, self.done = True, True
        for v in self.videos.values():
            v.close()
        self.recorder.state(self.data, force=True)
        self.contact_policy.close()
        self.recorder.close(self.data.time)
        self.timeline.close()
        robot_summary = self.robot.finish(None, reason) or {}
        st = self.record_engine(final=True)
        self.engine_log.close()
        person = self.person
        msgs = self.talk.log(self.t0)
        turns = [dict(speaker="robot" if m["who"] == "robot" else "person", text=m["text"]) for m in msgs]
        report = self.engine.report(self.profile, final=True, turns=turns) if self.v8 else None
        score = self.engine.score(self.profile, final=True)
        (self.out / "messages.json").write_text(json.dumps(msgs, indent=1))
        from cooke.tasks.state_base import dialogue_score

        dia = (
            report["dialogue"]
            if report and report.get("dialogue") is not None
            else dialogue_score(turns, self.script, self.profile)
        )
        if not self.legacy_preference:
            dia = dict(enabled=False, reason="physical recipe evaluation; preference dialogue is not scored")
        robot_lines = [m["text"] for m in msgs if m["who"] == "robot"]
        q_asked, q_answered = self.hp.answers_with_facts(msgs, self.profile)
        cannot = {t for t, n in self.reach.items() if n == 0}
        person.metrics.update(robot_questions=q_asked, answered_with_facts=q_answered,
                            wrong_answers=self.hp.wrong_answers(msgs, self.profile),
                            help_requests=self.hp.help_requests(msgs, cannot),
                            choices_in_list=sum(1 for r in person.timeline_rows if r.get("command_source") in ("qwen",)),
                            choices_total=len(person.timeline_rows))  # fmt: skip
        skills_done = [r for r in person.skills.results]
        cost = robot_cost(self.robot)
        result = dict(
            t0=self.t0, seed=self.args.seed, mode=self.mode, label=self.hp.MODE_LABEL[self.mode], stop=reason, sim_s=round(float(self.data.time) - self.t0, 1),
            wall_s=round(wall_s, 1), goal=(self.shared_recipe if self.public_task else ("Make the sandwich alone." if self.args.human_only else self.hp.GOAL)), profile=self.profile, robot_model=None if self.no_robot else self.args.robot_model,
            served_requires_robot_claim=bool(self.engine.served_cfg.get("robot_says_done", False)),
            task_information=self.args.task_information, shared_recipe=self.shared_recipe if self.public_task else None,
            physics_timestep_s=float(self.model.opt.timestep),
            physics_max_timestep_s=getattr(self, "physics_max_timestep", float(self.model.opt.timestep)),
            physics=shared_physics.record(self.model),
            adaptive_human_placement=False, shared_plate_guard=bool(self.args.shared_plate_guard),
            robot_shared_execution_guard=False, human_shared_space_guard=True,
            sauce_clearance=bool(self.args.sauce_clearance),
            human_model=("recipe_state_engine_no_model" if self.args.human_recipe_engine else "stand-in (rehearsal)"
                         if getattr(self.args, "human_rehearsal", False) else self.args.qwen_model), decision_images_only=self.args.decision_images_only, setting=self.setting_name(),
            human=dict(decisions=len(person.qwen.turns), latency_s=_mean(person.latencies), server_errors=getattr(person.qwen, "server_errors", 0),
                       failed_calls=getattr(person.qwen, "failed_calls", 0), calls=getattr(person.qwen, "calls", 0),
                       skills=skills_done, skills_ok=sum(r["ok"] for r in skills_done), **person.metrics),
            robot=dict(calls=robot_summary.get("llm_calls"), decisions=robot_summary.get("decisions"),
                       refusals=robot_summary.get("refusals"), latency_s=robot_summary.get("latency_s"),
                       tokens=robot_summary.get("tokens"), gave_up=robot_summary.get("gave_up"),
                       stopped=robot_summary.get("stopped_by_harness"), lines=len(robot_lines),
                       asked_preferences=sum(self.hp.asks_preference(x) for x in robot_lines), **cost),
            dialogue=dia, engine=dict(steps={k: v["done_at"] for k, v in st["steps"].items()}, sandwich=st["sandwich"],
                                      violations=st["violations"], score=score, summary=self.engine.summary_text(),
                                      events=self.engine.events[-200:]),
            who_did=who_did(self.engine.events),
            report=report, reveals=self.reveal_rows,
            coordinate=coordinate_metrics(self.engine.events, skills_done, person.timeline_rows, self.robot,
                                          float(self.data.time) - self.t0, self.engine.items, self.profile),
            human_activity=self.recorder.activity_summary(),
        )  # fmt: skip
        result.update(person.seat.record(float(self.data.time)))
        self.finish_seats(result)
        result["usage"] = self.usage.save()
        result["communication"] = dict(
            delivery="immediate",
            initial_order=self.args.initial_order,
            initial_gap_s=self.args.initial_gap_s,
            human_wake_message=self.args.human_wake_message,
            human_wake_obstruction=self.args.human_wake_obstruction,
            human_wake_dependency=self.args.human_wake_dependency,
            robot_wake_message=self.args.robot_wake_message,
            enabled=self.args.dialogue_enabled,
            human_obstruction_response=self.args.obstruction_mode,
            robot_replan_s=self.args.robot_replan_s,
            clearance_events=person.protocol.clearance_events,
            unresolved_since=person.protocol.clearance_since,
        )
        if not self.legacy_preference:
            result["ace"] = dict(enabled=False, reason="preference evaluation removed")
            result["attribution"] = dict(enabled=False, reason="legacy preference attribution not applicable")
            for key in ("robot_questions", "answered_with_facts", "wrong_answers"):
                result["human"].pop(key, None)
            result["robot"].pop("asked_preferences", None)
        else:
            result["ace"] = self.ace_block(report, msgs, float(self.data.time) - self.t0)
            actors = slot_actors(self.engine.events, self.engine.items)
            result["attribution"] = attribute_failures(
                score, report, self.reveal_rows, result["ace"]["not_told_split"], actors
            )
        if self.args.at_robot_call_cap != "stop":
            result["at_robot_call_cap"] = self.args.at_robot_call_cap
            result["robot_frozen_at_s"] = (
                None if self.robot_frozen_at is None else round(float(self.robot_frozen_at) - self.t0, 2)
            )
        from cooke.evaluation import metric_checks as mc

        ladder = mc.ladder_record()
        if ladder is not None:
            result["standin_ladder"] = ladder
        if getattr(self, "physics_failure", None) is not None:
            result["physics_failure"] = self.physics_failure
        (self.out / "episode.json").write_text(json.dumps(result, indent=1, default=float))
        (self.out / "human_events.json").write_text(
            json.dumps(
                person.skills.human.log,
                indent=1,
                default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value),
            )
        )
        self.write_metrics()
        return result

    def write_metrics(self) -> None:
        from cooke.evaluation.run_metrics import write_metrics

        write_metrics(self.out)

    def setting_name(self) -> str:
        return "human_only" if self.args.human_only else "collaborative"

    def finish_seats(self, result: dict) -> None:
        """More per-seat records of episode.json (pair_qwen_run: the second person, mutual_stall). Nothing here: the
        H-R file keeps its keys."""

    def ace_block(self, report, msgs, t_end: float) -> dict:
        """ace-talk-v1's post-hoc reading of the episode (heuristics over words and engine events; the scoring source
        stays the engine's gate): transport violations, the not_told split, information sources, the commitment
        ledger, the decision diagnostics, lock conflicts, priming lint of the robot's instruction."""
        from cooke.runtime import talk_protocol as at

        gating = (report or {}).get("preference_gating") or {}
        t0 = self.t0
        reveal_log = [dict(r, t=float(r["t"]) - t0) for r in gating.get("reveal_log") or []]
        violations = [dict(v, t=float(v["t"]) - t0) for v in gating.get("violations") or []]
        decisions = [dict(d, t=float(d["t"]) - t0) for d in gating.get("decisions") or []]
        first = {}
        for d in decisions:
            first.setdefault(d["slot"], d["t"])
        resolved = {k: float(t) - t0 for k, t in (gating.get("person_resolved") or {}).items()}
        events = [dict(e, t=float(e.get("t", 0.0)) - t0) for e in self.engine.events]
        ledger = at.CommitmentLedger()
        stream = [(float(m["t"]), 0, m) for m in msgs] + [(e["t"], 1, e) for e in events
                  if e.get("kind") in ("place", "sauce_applied", "cut") and e.get("actor") in ("person", "robot")]  # fmt: skip
        for t, kind, x in sorted(stream, key=lambda r: (r[0], r[1])):
            if kind == 0:
                ledger.line(t, "robot" if x["who"] == "robot" else "person", x["text"])
            else:
                ledger.action(t, x["actor"], x.get("item"))
        commitments = ledger.close(t_end)
        slot_of = {}
        for it in self.engine.items:
            slot = {"bread": "bread", "cheese": "cheese", "sauce": "sauce"}.get(it["kind"])
            if it.get("ingredient") in ("pickle", "jalapeno"):
                slot = "pickled"
            if slot:
                slot_of[it["name"]] = slot
        robot_prompt = str(self.robot.instructions or "")
        return dict(
            protocol=self.person.protocol.name,
            messages=self.person.protocol.sent,
            transport_violations=self.person.protocol.violations,
            not_told_split=at.split_not_told(violations, msgs, reveal_log),
            information_sources=at.information_sources(reveal_log, msgs, first, resolved),
            commitments=commitments,
            commitment_counts=at.ledger_counts(commitments),
            diagnostics=at.decision_diagnostics(events, msgs, reveal_log, slot_of, t_end),
            lock_conflicts=self.lock_conflicts,
            robot_claims_said=self.robot_claims_said,
            priming_lint=dict(
                goal=at.priming_lint(self.args.robot_goal or "", getattr(self.args, "rung", None)),
                harness=at.priming_lint(robot_prompt, getattr(self.args, "rung", None)),
            ),
            note="heuristic readings (keywords, events); labels are audited against the transcript",
        )
