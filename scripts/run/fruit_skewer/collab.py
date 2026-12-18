"""A fruit-skewer collaboration episode (``FRUIT_SCENARIO``, a fruit-skewer scene file): the person and the robot.

The task script is the ``recipe.yaml`` next to the scene; the robot's holds come from
logs/<scene stem>/robot_routine/holds.json; the robot takes its skewers from its holder.

The loop, run free. One world (fruit_skewer.skills_world.World: the dual
YAM on its real drives, the pierce rule every control tick, the GR1 person with his skills):

- the PERSON is fruit_skewer.scripted_person.FruitSkewerPerson: the skills, the state engine (observed every 0.5 s), her target
  (fruit_skewer.profile: the usual + 2-3 hidden differences, seeded) and its one mid-task surprise. ``--person rule``
  (free): the rule policy (he knows her target). With a model person, the person is the Qwen B+ person choosing among the
  engine's feasible skills (not wired here yet);
- the ROBOT is ``--robot scripted`` (free): the v2 routine (fruit_skewer.robot_routine: the left arm holds the skewer, the
  right arm puts the pieces on, the left arm serves), building one target skewer it is assigned (an oracle: the
  plumbing check, not a model), the person told to leave that one to it; ``--robot model --robot-model <name>``:
  model_robot.ModelRobotControl (the sandwich runs' robot: move_eef / say / give_up, its own cameras), told only
  the no-hint goal (fruit_skewer.profile.usual_goal, rung U0 or I1). A paid model runs only with ``--allow-paid``;
  ``--robot-model scripted`` is the free stand-in; ``--robot off``: the person-alone baseline.

Writes ``<out>/<name>/``: episode.json (target, surprise, the person's skills and decisions, the robot's phases or calls,
the engine's events, the task score and its side columns, the progress curve and A, costs), engine.jsonl, and
episode.mp4 (the textured human; left: the table from the person's side, right: his eyes; captions: what each does,
her target, the score and p).

    PYTHONPATH=. MUJOCO_GL=osmesa python scripts/run/fruit_skewer/collab.py --seed 3 --robot scripted \\
        --out logs/cooke_fruit_skewer_v2/day5/dry_run
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("ROBOT_TALK", "on")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from cooke.runtime import wall_clock  # noqa: E402

from scripts.run.fruit_skewer.person_world import PersonWorld, EpisodeRecorder  # noqa: E402
from scripts.run.fruit_skewer.skills_world import SCENARIO, caption  # noqa: E402

ROBOT_GOAL_SUFFIX = (
    " When you believe the skewers are finished and on the plate, say so to the person and call give_up with the "
    "reason 'task complete'."
)
PAID_MODELS = ("astra",)


class CollabWorld(PersonWorld):
    """PersonWorld whose robot is driven by a ModelRobotControl (``model_robot``) instead of the probe's executor."""

    model_robot = None
    model_robot_frozen = False
    robot_line = ""
    blocking = False
    replies = None

    def tick(self):
        self._tick()
        if self.replies is not None:
            self.replies(self)

    def robot_may_ask(self) -> bool:
        """Whether the model robot may send a request this tick (HybridWorld: only after the person's first decision)."""
        return True

    def _tick(self):
        if self.model_robot is None or self.blocking:
            return super().tick()
        _m, d = self.model, self.data
        hold = {}
        self.skills.update(hold, self.dt)
        for u, name in self.gr1_act:
            d.ctrl[u] = hold.get(name, self.home_ctrl[u])
        targets = {}
        if not self.model_robot_frozen:
            self.model_robot.request_enabled = self.robot_may_ask()
            self.model_robot.update(targets)
        for joint, q in targets.items():
            for actuator in self.joint_actuators.get(joint, ()):
                d.ctrl[actuator] = q
        if self.contact_policy is not None:
            self.contact_policy.refresh()
        self.physics_guard().step(self.substeps)
        if self.fixtures is not None:
            self.fixtures.step(self.dt)
        if self.rule is not None:
            self.rule.update(self.dt)
        if self.watch is not None:
            self.watch(self)
        if self.recorder is not None:
            self.recorder(self)


class RuleReplies:
    """The free talking stand-in for the person (``--person rule``): he answers each robot line PERSON_REPLY_S later, in
    plain words. A question gets her target (he knows it: every skewer's fruits in order and what she does not
    eat); anything else gets "OK." With a model person, the person is the Qwen B+ person instead."""

    def __init__(self):
        from cooke.runtime import talk_channel

        self.channel, self.delay = talk_channel.channel(), talk_channel.PERSON_REPLY_S
        self.index, self.due = 0, []

    @staticmethod
    def answer(profile: dict) -> str:
        def name(k):
            return k.replace("_", " ")

        parts = [f"skewer {i + 1}: " + ", ".join(name(k) for k in sk_) for i, sk_ in enumerate(profile["skewers"])]
        no = ", ".join(name(k) for k in profile.get("must_not") or [])
        return "The order is " + "; ".join(parts) + (f". No {no}." if no else ".")

    def __call__(self, w) -> None:
        new, self.index = self.channel.since(self.index, "robot")
        now = float(w.data.time)
        for line in new:
            text = self.answer(w.skills.engine.profile) if "?" in line.text else "OK."
            self.due.append((now + self.delay, text))
        while self.due and self.due[0][0] <= now:
            self.channel.say("person", self.due.pop(0)[1], now)


class CollabRecorder(EpisodeRecorder):
    """EpisodeRecorder with the table seen from the person's side and a line for the robot."""

    def __call__(self, w) -> None:
        if w.data.time < self.next:
            return
        self.next += 1.0 / 12
        frame = self.views()
        person = w.skills
        st = person.engine.state or {}
        v = st.get("verdict") or {}
        target = " | ".join("-".join(k.replace("grape_", "g.") for k in s) for s in person.engine.profile["skewers"])
        lines = [
            self.title,
            f"t={w.data.time:5.1f}s  person: {person.phase()}",
            f"robot: {w.robot_line}"[:150],
            f"target: {target}   (no {', '.join(person.engine.profile['must_not'])})",
            f"served {v.get('served', 0)}  score {v.get('headline', 0):.2f}  exact {v.get('exact_skewers', 0)}  "
            f"p {v.get('p', 0):.2f}  V {v.get('V')} s",
        ]
        sur = person.engine.profile.get("surprise")
        if sur and w.data.time - sur["t"] < 15.0:
            lines.append(f"SURPRISE: {sur['note']}")
        self.pipe.stdin.write(caption(frame, lines).tobytes())


def scripted_robot(w, j: int, log) -> list[dict]:
    """The v2 routine as the robot: pick its skewer, put target skewer ``j``'s pieces on (read from her target in
    force when each piece starts: a surprise changes it), lay it on the plate. Blocking moves; the world (and the person)
    keeps ticking inside them."""
    from scripts.run.fruit_skewer import robot_moves as demo
    from scripts.run.fruit_skewer import robot_routine as rr

    phases = []
    demo.FORCE_SKEWER_ARM = "left"
    w.robot_line = "pick its skewer (left arm)"
    ok, why = rr.pick_and_lift(w)
    phases.append(dict(phase="pick the skewer", ok=ok, why=why, t=round(float(w.data.time), 1)))
    if not ok:
        return phases
    k = w.rule.skewers.index(demo.skewer_of(w, demo.root_body(w.model, rr.SKEWER)))
    holds = json.loads((rr.OUT / "holds.json").read_text())["holds"]
    tcp, R_now = w.executor.measured_tcp("left")
    state = dict(hold=None, hold_pose=None, park=(w.target["left"].copy(), R_now))
    n = 0
    while True:
        target = w.skills.engine.profile["skewers"][j] if j < len(w.skills.engine.profile["skewers"]) else []
        on = [demo.kind_of(p.removeprefix(demo.PREFIX)) for p in w.rule.order()[w.rule.skewers[k].name]]
        if on != target[: len(on)] or len(on) >= len(target) or n >= 2 * len(target) + 2:
            break
        fruit = target[len(on)]
        try:
            label = demo.resolve(w, fruit)
        except ValueError:
            phases.append(dict(phase=f"piece {len(on) + 1}: {fruit}", ok=False, why="none left in its bowl"))
            break
        w.robot_line = f"put a {fruit} on (place {len(on) + 1})"
        ok, why, row = rr.skewer_piece(w, k, label, holds, state, log)
        row.update(phase=f"piece {len(on) + 1}: {label}", ok=ok, why=why, t=round(float(w.data.time), 1))
        phases.append(row)
        n += 1
    w.robot_line = "lay its skewer on the plate (left arm)"
    ok, why = rr.lay_on_plate(w, k)
    phases.append(dict(phase="lay the skewer on the plate", ok=ok, why=why, t=round(float(w.data.time), 1)))
    w.robot_line = "done"
    return phases


def model_robot(w, out: Path, args, goal: str):
    """The sandwich runs' ModelRobotControl on this world (the model robot)."""
    from scripts.run.hybrid_run import SyncWorker
    from cooke.robot import model_robot as mr
    from types import SimpleNamespace

    m, d = w.model, w.data
    graspable = mr.robot_graspable_bodies(m, "prop_")
    controller = SimpleNamespace(mj_model=m, mj_data=d, episodes=None, pouring=None, fixtures=None)
    os.environ[mr.RUN_ID_ENV] = "robot"
    from cooke.evaluation import metric_checks as mc

    if mc.standin_plan() and args.robot_model == "scripted":
        mc.install_ladder()
    from cooke.robot.model_robot_vla import control_factory

    return control_factory(args.robot_model, "fruit-skewer")(
        controller, "yam", args.robot_model, finger=w.finger_drive, arm=w.arm_drive, graspable_bodies=graspable,
        root=out, scenario=str(SCENARIO), kitchen_layout=w.layout, render_model=w.view.model if w.view else None,
        timing=(args.timing, None), max_calls=args.robot_calls, goal=goal, effort=args.robot_effort,
        replan_s=getattr(args, "robot_replan_s", 0.0), image_max_bytes=getattr(args, "robot_image_max_bytes", 0),
        **({"max_cost_usd": args.robot_max_cost_usd} if getattr(args, "robot_max_cost_usd", None) is not None else {}),
        **({"infra_retries": args.robot_infra_retries} if getattr(args, "robot_infra_retries", None) is not None else {}),
        provider_history=mr.history_settings(args), api_model=getattr(args, "robot_api_model", None),
        require_recording=False, worker=SyncWorker(),
        standin=dict(item="skewer_robot_1", destination="plate") if args.robot_model == "scripted" else None,
        settings=dict(experiment="fruit-skewer collab", rung=args.rung, executor=args.executor),
    )  # fmt: skip


def run(args) -> dict:
    from cooke.tasks.fruit_skewer import score as fscore
    from cooke.tasks.fruit_skewer.profile import resolve_profile, usual_goal
    from cooke.tasks.fruit_skewer.surprise import draw_surprise

    profile, source = resolve_profile(args.seed)
    plan = draw_surprise(args.seed) if not args.no_surprise else None
    name = (f"seed{args.seed:02d}_{args.robot}" + (f"_{args.robot_model}_{args.executor}" if args.robot == "model" else "")
            + f"_{args.rung}")  # fmt: skip
    folder = Path(args.out) / name
    folder.mkdir(parents=True, exist_ok=True)
    goal = usual_goal(profile["usual"], args.rung) + ROBOT_GOAL_SUFFIX
    (folder / "robot_goal.txt").write_text(goal + "\n")
    started = time.time()
    w = CollabWorld(profile, plan, avatar=not args.no_video)
    w.reset(jitter_seed=args.seed)
    person = w.skills
    lines = []

    def log(s):
        lines.append(f"t={w.data.time:6.1f}  {s}")
        print(lines[-1], flush=True)

    w._log = log
    person.log = log
    rec = None
    if not args.no_video:
        rec = CollabRecorder(w, folder / "episode.mp4", f"fruit skewers, collab dry run: {name}")
        rec.cam = (2.3, 270.0, -22.0)
        rec.look = np.array([0.5, 0.0, 0.35])
        w.recorder = rec
    from cooke.runtime import talk_channel

    talk_channel.channel().reset()
    if args.robot == "model" and talk_channel.enabled():
        w.replies = RuleReplies()
    j = len(profile["skewers"]) - 1
    robot_rows: list = []
    t0 = float(w.data.time)
    if args.robot == "scripted":
        person.policy.used.add(j)
        robot_rows = scripted_robot(w, j, log)
    elif args.robot == "model":
        if args.robot_model in PAID_MODELS and not args.allow_paid:
            raise SystemExit(f"--robot-model {args.robot_model} is a paid model: add --allow-paid (owner's go first)")
        w.model_robot = model_robot(w, folder, args, goal)
    stop = ""
    while not stop:
        w.tick()
        robot_done = args.robot != "model" or w.model_robot.finished
        if person.finished and robot_done:
            stop = "both finished"
        elif w.data.time - t0 > args.sim_cap_s:
            stop = f"sim cap {args.sim_cap_s:.0f} s"
        elif wall_clock.expired("episode_wall_cap", time.time() - started, args.wall_cap_min * 60, strict=True):
            stop = f"wall cap {args.wall_cap_min} min"
    for _ in range(int(1.5 / w.dt)):
        w.tick()
    if rec is not None:
        rec.close()
    summary = person.summary()
    prog = person.progress(T=max(args.sim_cap_s, fscore.T_CAP))
    robot_cost = None
    if w.model_robot is not None:
        robot_cost = w.model_robot.finish(None, stop) or None
        w.model_robot.close()
    from cooke.runtime import talk_channel

    (folder / "messages.json").write_text(json.dumps(talk_channel.channel().log(t0), indent=1, default=str))
    result = dict(episode=name, seed=args.seed, rung=args.rung, robot=args.robot, robot_model=args.robot_model,
                  robot_goal=goal, profile_source=source, stopped=stop, sim_s=round(float(w.data.time) - t0, 1),
                  wall_s=round(time.time() - started, 1), surprise_plan=plan, robot_skewer_target=j,
                  robot_phases=robot_rows, robot_cost=robot_cost, executor=args.executor,
                  robot_steps=getattr(getattr(w.model_robot, "step_runner", None), "log", None), **summary,
                  progress=dict(A=prog["A"], T=prog["T"], V0=prog["V0"], points=prog["points"]), log=lines)  # fmt: skip
    (folder / "episode.json").write_text(json.dumps(result, indent=1, default=str))
    with open(folder / "engine.jsonl", "w") as f:
        for row in person.engine_rows:
            f.write(json.dumps(row, default=float) + "\n")
    v = summary["verdict"]
    print(f"{name}: {stop}; score {v['headline']:.2f} exact {v['exact_success']} served {v['served']}; person skills "
          f"{summary['skill_passes']}; robot {sum(1 for r in robot_rows if r.get('ok'))}/{len(robot_rows)} phases; "
          f"A {prog['A']:.3f}; sim {result['sim_s']} s, wall {result['wall_s']} s", flush=True)  # fmt: skip
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument(
        "--rung", choices=["U0", "I1"], default="U0", help="the robot's no-hint goal: with the usual, or not"
    )
    ap.add_argument("--robot", choices=["scripted", "model", "off"], default="scripted")
    ap.add_argument("--robot-model", default="scripted", help="with --robot model: astra | scripted")
    ap.add_argument("--robot-effort", default="high")
    ap.add_argument("--robot-calls", type=int, default=60)
    ap.add_argument("--timing", choices=["charged", "free"], default="charged")
    ap.add_argument("--executor", choices=["physics"], default="physics",
                    help="with --robot model: its own move_eef calls (recorded in the run name and settings)")
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--person", choices=["rule"], default="rule")
    ap.add_argument("--no-surprise", action="store_true")
    ap.add_argument("--sim-cap-s", type=float, default=900.0)
    ap.add_argument("--wall-cap-min", type=float, default=240.0)
    ap.add_argument("--out", default=str(ROOT / "logs/cooke_fruit_skewer_v2/day5/dry_run"))
    ap.add_argument("--no-video", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
