"""Two model persons, no robot (condition ``pair-qwen``): the H-R person of hybrid_run at both seats.

The Qwen H-H condition uses exactly the H-R person twice.
This host is hybrid_run.Episode itself with the two-person world under it:

- the world is the two-person Sandwich scene of the scripted references (two_human/pair_scene.build: the short table,
  the second person opposite the first, no robot rig), with pair_run's per-actor setup (name views a / b, actor ids
  and labels, leg names, gravity compensation and gains on both views, one ContactPolicy over both views);
- each person is hybrid_run's Person on his own name view: the same executor and model-person switches, the same
  QwenHuman, prompts, schema, decision schedule, observation builder and command dispatch (hybrid_run.SandwichHooks),
  the same control tick (hybrid_run.Episode.run / person_tick) and the same rules of his seat;
- what changes is who the partner is: each seat has a PersonPartner of the other person (person_seat.two_seats:
  RetractRelief(partner_kind="person"), per-seat talk labels person_0 / person_1), the prompt names "the other
  person" (human_policy.partner_wording with its pronoun pairs; the workspace card is CARD below, mirrored for the
  second seat), each person's own board is the one on his side, his engine facts name him "person" and the other
  one "other_person", two due persons decide together on the same frozen state (person_seat.decide_together), and
  episode.json records per seat and ``mutual_stall``.

Talk and silent, latency-free only (a person's thinking is free in both). Launch through benchmark_run / campaign_run
``--condition pair-qwen``; ``HRC_REHEARSAL=1`` makes both persons the free stand-in.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import hybrid_run as hr  # noqa: E402  (scripts/run is on the path: this file lives beside it)

sys.path.insert(0, str(hr.ROOT / "scripts/run/two_human"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

CARD = (
    ("The robot is a two-armed YAM robot fixed at the far side, facing you.",
     "The other person stands at the far side, facing you."),
    ("the robot's cutting board on its side", "the other person's cutting board on their side"),
)  # fmt: skip


def hh_card(workspace, seat: int):
    """The person's workspace card for two persons, for seat 0 (the H-R person's place) or 1 (the opposite side)."""
    if not workspace:
        return workspace
    text = " ".join(str(workspace).split())
    for old, new in CARD:
        text = text.replace(old, new)
    if re.search(r"\brobot", text, re.I):
        raise ValueError("the script's person.workspace still names a robot: add its wording to pair_qwen_run.CARD")
    if seat:
        text = re.sub(r"\b(left|right)\b", lambda m: "right" if m.group(1) == "left" else "left", text)
    return text


SHARED_SPACE = re.compile(r"^shared space: (\S+) / (\S+) clearance ")


def guard_text(reason, seat: int):
    """The shared-space guard's reason as the person at ``seat`` reads it. The guard names the two parts by the first
    name view's geom names: the second person's body parts carry "other__". He reads his own part first and plainly,
    the other one's as the other person's; a reason that is not the guard's, or names no body of the second person,
    is returned as it is."""
    match = SHARED_SPACE.match(reason) if isinstance(reason, str) else None
    if match is None:
        return reason
    names = match.groups()
    second = [name.startswith("other__") for name in names]
    if second[0] == second[1]:
        return reason
    own = names[second.index(bool(seat))].removeprefix("other__")
    other = names[second.index(not seat)].removeprefix("other__")
    return f"shared space: {own} / the other person's {other} clearance " + reason[match.end() :]


SEAT_SEED_STEP = 1000
MESSAGE_WAKE_GAP_S = 1.0
OTHER_ACTOR = "other_person"


class SeatLedger:
    """The run's usage ledger (run_usage.RunUsage) for one seat: QwenHuman logs every call as actor "human" with its
    own call ids, so both seats' rows carry ``seat`` to tell them apart; the totals stay the two persons' sum."""

    def __init__(self, ledger, seat: int):
        self.ledger, self.seat = ledger, seat

    def write(self, event, actor, call_id, **data):
        return self.ledger.write(event, actor, call_id, **dict(data, seat=self.seat))

    def response(self, actor, call_id, meta, **data):
        return self.ledger.response(actor, call_id, meta, **dict(data, seat=self.seat))

    def __getattr__(self, name):
        return getattr(self.ledger, name)


class PairEpisode(hr.Episode):
    partner_kind = "person"

    def build_world(self) -> None:
        from pair_scene import build

        from scripts.tools.scene_model import build_scene_model
        from cooke.runtime import shared_physics
        from cooke.human.gr1_human_avatar import Gr1HumanAvatar
        from cooke.human.gr1_mobile_base import stiffen_waist
        from cooke.kitchen.scene_layout import read_layout, use_layout

        if self.args.timing != "free" or self.args.human_only or self.args.human_recipe_engine:
            raise ValueError("pair-qwen is two model persons, latency-free only (a person's thinking is free)")
        scenario = hr.SCENARIO
        use_layout("sandwich", scenario)
        folder = self.out / "scene"
        folder.mkdir(parents=True, exist_ok=True)
        base = build_scene_model(scenario, robot="yam")
        mujoco.mj_saveLastXML(str(folder / "base.xml"), base)
        a, b, d = build(folder / "base.xml", folder, people=2, scene_config=read_layout(scenario))
        physics = shared_physics.apply(a)
        shared_physics.apply(b, physics)
        for m in (a, b):
            stiffen_waist(m, 8)
        for u in range(a.nu):
            if a.actuator(u).name.startswith("other__"):
                a.actuator_gainprm[u] = b.actuator_gainprm[u]
                a.actuator_biasprm[u] = b.actuator_biasprm[u]
        b.actuator_gainprm[:] = a.actuator_gainprm
        b.actuator_biasprm[:] = a.actuator_biasprm
        self.model, self.model_b, self.data = a, b, d
        self.probe = SimpleNamespace(model=a, data=d, dt=0.01, substeps=shared_physics.substeps(0.01, physics),
                                     joint_actuators={}, layout=None, arm_drive=None, finger_drive=None)  # fmt: skip
        mujoco.mj_forward(a, d)
        assets = Path("assets/fourier/rocketbox/Male_Adult_02")
        avatar = Gr1HumanAvatar(a, assets=assets, hands="human")
        other = Gr1HumanAvatar(b, assets=assets, hands="human")
        avatar.parts.update(other.parts)
        avatar._robot_body_ids = set(avatar.hidden_body_ids) | set(other.hidden_body_ids)
        self.render_model = avatar.render_model(folder / "pair_a.xml", texture_size=512)
        self.render_model.vis.global_.offwidth = 640
        self.render_model.vis.global_.offheight = 480

    def make_contact_policy(self):
        from cooke.human.contact_rules import ContactPolicy

        return ContactPolicy(self.model, (self.model_b,))

    def make_people(self) -> list:
        sk, d = self.sk, self.data
        people = []
        for actor, m in enumerate((self.model, self.model_b)):
            skills = sk.HumanTaskExecutor(m, d, self.engine, self.specs, fixtures=self.fixtures,
                                          contact_policy=self.contact_policy, actor_id=actor)  # fmt: skip
            controlled = sk.sh._subtree(m, m.body("base").id)
            for physical in (self.model, self.model_b):
                physical.body_gravcomp[controlled] = m.body_gravcomp[controlled]
            skills.scene.actor_label = "person" if actor == 0 else "person:other"
            h = skills.human
            h.leg_names = [n for n in h.leg_names if not n.startswith("other__")]
            h.leg_adr = np.array([m.joint(n).qposadr[0] for n in h.leg_names], int)
            h.hold_legs = d.qpos[h.leg_adr].copy()
            skills.scene.sauce_clearance = self.args.sauce_clearance
            boards = {row["name"] for row in self.engine.containers.get("board", [])} | {skills.scene.board}
            stance = d.xpos[m.body("base").id][:2]
            skills.scene.board = min(
                sorted(boards), key=lambda n: float(np.linalg.norm(skills.scene.centre(n)[:2] - stance))
            )
            p = hr.Person(actor, m, skills, {}, actor=str(actor), folder=f"human_{actor}")
            p.camera_prefix = "" if actor == 0 else "other__"
            p.top_azimuth = 180.0 if actor == 0 else 0.0
            people.append(p)
        return people

    def set_carriers(self) -> None:
        people = self.people
        self.engine.set_carrier(
            lambda: {n: (p.skills.scene.actor_label, v[0]) for p in people for n, v in p.skills.human.attached.items()},
            actors={p.skills.scene.actor_label for p in people},
        )

    def top_lookat(self):
        return np.array([0.65, 0.0, 0.0])

    def label(self, p) -> str:
        from cooke.runtime import talk_channel

        return talk_channel.seat_label(p.index, len(self.people))

    def workspace_text(self, p):
        return hh_card(super().workspace_text(p), p.index)

    def seat_seed(self, p) -> int:
        """Each person samples on his own seed: seed + SEAT_SEED_STEP * seat (every task; the first
        seat keeps the run's seed). Not seed + seat: the grid's seeds are consecutive, so the second person of seed
        204 would sample on the first person's seed of the seed-205 run."""
        return self.args.seed + SEAT_SEED_STEP * p.index

    def no_deeper_applies(self, p) -> bool:
        """The guard over both persons gives two kinds of hold (as the Fruit pair host reads them, fruit_skewer.pair_qwen).
        (1) His path would hit the other person's BODY as it is now: what the robot's body is for the H-R person. As
        there, a motion that comes no closer goes on (he can draw back). (2) His path crosses the other person's
        submitted PATH, and that one was admitted first: the scripted pair references' "earlier path goes first". That hold stays: the later person waits where he is while the earlier one passes; only the
        retract relief of a given-up or finished job lets him withdraw. Lifting kind 2 with the no-deeper test, which
        looks at the body only, let both walk into the same place and freeze for each other."""
        blockers = getattr(self.space_guard, "blockers", None) or []
        return p.index < len(blockers) and any(q.index in blockers[p.index] for q in self.people if q is not p)

    def seat_options(self) -> dict:
        return dict(super().seat_options(), message_wake_gap_s=MESSAGE_WAKE_GAP_S)

    def pause_text(self, p, reason):
        return guard_text(reason, p.index)

    def policy_options(self, p) -> dict:
        return dict(partner_noun=self.hp.OTHER_PERSON, actor_label=self.label(p))

    def actor_view(self, p, engine_fields: dict) -> dict:
        """The engine names the two bodies "person" and "person:other" (pair_run's actor labels). Each person reads
        himself as "person", as in H-R, and the other one as "other_person" (also inside "held:<actor>" places)."""
        own = p.skills.scene.actor_label
        names = {q.skills.scene.actor_label: ("person" if q is p else OTHER_ACTOR) for q in self.people}

        def view(value):
            if isinstance(value, str):
                if value in names:
                    return names[value]
                if value.startswith("held:") and value[5:] in names:
                    return "held:" + names[value[5:]]
                return value
            if isinstance(value, dict):
                return {key: view(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [view(item) for item in value]
            return value

        return engine_fields if own == "person" and len(names) == 1 else view(engine_fields)

    def partner_text(self, p, text: str) -> str:
        return self.hp.partner_wording(text, self.hp.OTHER_PERSON, self.label(p))

    def make_partner(self, p):
        """What a person sees of the other one, in robot_observed's keys: his hands (measured wrist bodies, world
        frame), what he holds, his body geoms with what he carries (the guard's actor geoms)."""
        from cooke.human.person_seat import PersonPartner

        other = next(q for q in self.people if q is not p)
        h, model, data = other.skills.human, self.model, self.data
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
            return len(other.qwen.turns) >= self.args.human_decisions and not other.skills.running()

        return PersonPartner(
            self.label(other),
            hands,
            holding=lambda: {n: sides.get(v[0], v[0]) for n, v in h.attached.items()},
            geoms=lambda: self.space_guard._actor_geoms(other.index),
            stopped=stopped,
        )

    def make_seats(self) -> None:
        from cooke.evaluation.deadlock import MutualStall
        from cooke.human.person_seat import two_seats

        people = self.people
        model_person = not self.args.human_recipe_engine
        seats = two_seats(
            [hr.SeatPolicy(self, p) for p in people],
            [p.skills for p in people],
            [None, None],
            self.hooks,
            own_stall=model_person,
            ladder=model_person,
            **self.seat_options(),
        )
        for p, seat in zip(people, seats):
            p.seat, seat.host = seat, p
        for p in people:
            p.seat.partner = self.make_partner(p)
            p.qwen.usage_log = SeatLedger(self.usage, p.index)
        self.mutual = MutualStall(actors=tuple(p.seat.label for p in people))

    def after_tick(self, now) -> None:
        """Mutual stall (evaluation/deadlock.py; recording only): both persons stand still while work remains."""
        from cooke.evaluation.deadlock import actor_stalled

        stalled, why = [], []
        for p in self.people:
            runner, seat = p.skills.human, p.seat
            waiting = seat.next_reason == "wait_elapsed" and now < seat.next_ask
            waiting = waiting or p.skills.dependency_wait() is not None
            stalled.append(actor_stalled(moving=bool(runner.frames) and not p.paused, running=p.skills.running(),
                                         paused=p.paused, waiting=waiting))  # fmt: skip
            why.append(dict(task=(p.skills.current or {}).get("task"), paused=p.pause_reason,
                            waiting=bool(waiting), held=sorted(runner.attached)))  # fmt: skip
        work_remains = self.engine.goal(self.profile, final=True).satisfied is not True
        self.mutual.update(now - self.t0, stalled, work_remains, why)

    def setting_name(self) -> str:
        return "pair_qwen"

    def finish_seats(self, result: dict) -> None:
        """episode.json for two persons. ``seats``: per seat, his label, decisions, skills and the records of his seat
        (human_blocked, human_own_stall with its release, human_forced_retracts). The top-level keys keep the shapes
        the tools read: ``human_blocked`` and ``human_forced_retracts`` one record per person (as the scripted pair's
        file), ``human_own_stall`` and ``human`` the two persons' totals (``per_seat`` holds each one's own-stall
        record), and ``mutual_stall``."""
        end = float(self.data.time)
        people = self.people
        records = [p.seat.record(end) for p in people]
        humans = [
            dict(decisions=len(p.qwen.turns), latency_s=hr._mean(p.latencies),
                 server_errors=getattr(p.qwen, "server_errors", 0), failed_calls=getattr(p.qwen, "failed_calls", 0),
                 calls=getattr(p.qwen, "calls", 0), skills=list(p.skills.results),
                 skills_ok=sum(r["ok"] for r in p.skills.results), **p.metrics)  # fmt: skip
            for p in people
        ]
        result["seats"] = [
            dict(seat=p.index, label=p.seat.label, actor=p.skills.scene.actor_label, board=p.skills.scene.board,
                 seed=self.seat_seed(p), human=human, clearance_events=p.protocol.clearance_events, **record)  # fmt: skip
            for p, human, record in zip(people, humans, records)
        ]
        for key in ("human_blocked", "human_forced_retracts"):
            if any(key in r for r in records):
                result[key] = [r.get(key) for r in records]
        stalls = [r["human_own_stall"] for r in records if "human_own_stall" in r]
        if stalls:
            releases = [s["release"] for s in stalls if "release" in s]
            result["human_own_stall"] = dict(
                rule=stalls[0]["rule"],
                stalled_s=round(sum(s["stalled_s"] for s in stalls), 2),
                exits=sum(s["exits"] for s in stalls),
                attempts=sum(s["attempts"] for s in stalls),
                per_seat=stalls,
            )
            if releases:
                result["human_own_stall"]["release"] = dict(
                    rule=releases[0]["rule"],
                    releases=sum(r["releases"] for r in releases),
                    attempts=sum(r["attempts"] for r in releases),
                )
        totals = dict(result["human"])
        for key in ("decisions", "server_errors", "failed_calls", "calls", "skills_ok", *people[0].metrics):
            if all(isinstance(h.get(key), (int, float)) for h in humans):
                totals[key] = sum(h[key] for h in humans)
        totals["skills"] = [dict(row, seat=p.index) for p in people for row in p.skills.results]
        totals["latency_s"] = hr._mean([x for p in people for x in p.latencies])
        result["human"] = totals
        result["mutual_stall"] = self.mutual.record(end - self.t0)
        result["n_people"] = len(people)
        result["partner"] = "person"
        result["message_wake_gap_s"] = MESSAGE_WAKE_GAP_S
        for p in people[1:]:
            (self.out / f"human_{p.index}_events.json").write_text(
                json.dumps(
                    p.skills.human.log,
                    indent=1,
                    default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value),
                )
            )

    def write_metrics(self) -> None:
        try:
            super().write_metrics()
        except Exception as error:  # noqa: BLE001 - never lose the episode's records over the in-run score
            print(f"pair-qwen: metrics not written ({type(error).__name__}: {error})", flush=True)


def main():
    if "--timing" in sys.argv and sys.argv[sys.argv.index("--timing") + 1] != "free":
        raise SystemExit("pair-qwen is latency-free only: a person's thinking is free")
    os.environ.setdefault("PAIR_TABLE_EDGE", "1.02")
    sys.argv += ["--robot-model", "scripted", "--decision-images-only"]
    hr.Episode = PairEpisode
    hr.main()


if __name__ == "__main__":
    main()
