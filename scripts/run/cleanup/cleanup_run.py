"""Kitchen Cleanup episode: one person cleans up alone (Phase 4, Human-only; the pair and robot conditions come later).

The scene is the layout's start state settled 1 s (cleanup_common). Every DECIDE_S of simulation while the person is
idle, ``CleanupAgent.decide`` grounds the skill catalogue, the core State Engine lists the executable tasks and the
policy picks one (``--policy engine``: the core BaselineBranchPolicy, zero model calls; ``--policy qwen``: the local
Qwen server at QWEN_URL, never a paid API). The start check admits it, the skill executor plays it (10 ms control
ticks, joint targets through ``calc_mujoco_ctrl_from_qpos``, the contact policy of two_human/pair_run.py, the sweep
and wipe effects stepped after the physics), the State Engine judges it. The physics is frozen while the policy
decides (``timing: free``, as pair_run): model latency is reported, not simulated.

``--people 2``: a second person across the table (the robot taken out). A task spec with ``pair_roles`` (task_v11.yaml)
splits the sweeping by side: each person is offered only his own zones' sweeps and his own dustpan's emptying, and
sweeps into that dustpan (cleanup.rules.pair_role, cleanup.skills.kit_of); everything else goes to whoever is free.

Stops: ``goal_reached`` (every goal fact, held SUCCESS_HOLD_S with the person idle), ``sim_cap`` (the time limit) and
``wall_cap`` (a safety stop under the allocation's time limit). Nothing else ends an episode (the final
evaluation method: only the time limit ends a run, on every task): a person with nothing executable for STUCK_S keeps
deciding, and skills stopped mid-way (more than MAX_RECOVERIES of them, or a put-down that fails) are recorded in
``incidents`` (the episode's own block) while the person carries on until the limit. These no longer end the
episode as ``no_executable_task``, ``blocked`` / ``blocked_holding`` or ``recovery_failed``.

Writes <out>/episode.json (the metrics below), decisions.jsonl, tasks.jsonl, engine_events.json, condition.json,
human_motion.json, facts.jsonl (every change of the observed fact set, cleanup_common.FactLog, for the offline scorer
cleanup_score.py), final_state.npz (qpos/qvel at the end) and, with --video, episode.mp4 (overview + top view, the
textured human when the scene cache has its avatar copy).

Metrics: M1 success; M2 progress (subgoals, overall and per category, plus the work done from the start state);
M3 completion time (simulated s to the goal; wall s; decision latency); M4 workload (active s, idle s, waiting s,
atomic actions started / succeeded / failed, start refusals, arm motions); S1 safety (objects knocked out of place by
a task that did not handle them, objects on the floor, crumbs on the floor); S2 cleaning quality (CleanupState);
S3 planning (decisions, refusals, retries, the order the subtasks were done in); S4 communication (none alone).

  srun --nodes=1 -c 16 --mem=64G logs/cleanup/run.sh --out logs/cleanup/solo_r1 \\
      [--policy qwen] [--video]
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cleanup_common as cc  # noqa: E402

DECIDE_S = 0.25
SUCCESS_HOLD_S = 2.0
STUCK_S = 5.0
KNOCK_M = 0.03
MAX_RECOVERIES = 15
PAIR_CAMERA = ((0.62, 0.0, 0.0), 2.0, 90.0, -45.0)


def sweeps_handed_over(blocked: dict, in_flight) -> list:
    """The sweeps of one's own zones that go to the other too (the pair, cleanup.rules.pair_role): a zone whose stone
    lies out of its owner's reach at rest (reach_check's "out of reach: zone <z> (<crumb>) ..."): in a pair run,
    a board stone kicked 0.88 m ahead of the person by the partner's far-half sweep (161 s) stayed his, the
    partner was never offered it and both stood idle at 26/28; with the hand-over 28/28. Not while
    anyone's sweep is in flight (``in_flight``: the others' tasks), when the stone is under the other's brush for a
    tick, and not for the brush or the pan on its way somewhere: in a pair run, crumb_2 0.79 m ahead of the
    person for one decision (114.6 s) under the partner's far-half stroke handed the board's near half over, and the
    brush in the partner's hand on its way home ("hand_brush is 0.93 m ahead", "on the floor", 152.6-153.3 s) handed
    the plates and the middle over too: the partner swept the person's side from across the table, lost the brush
    0.90 m ahead of him (197 s) and both stood idle at 26/28."""
    if any(str(t).startswith("Sweep_") for t in in_flight):
        return []
    return [task for task, why in (blocked or {}).items()
            if task.startswith("Sweep_") and str(why).startswith("out of reach: zone ")]  # fmt: skip


def main():
    from cooke.tasks.cleanup import rules as cr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", type=Path, default=cc.DEFAULT_LAYOUT)
    ap.add_argument("--task-dir", type=Path, default=cr.TASK_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--people", type=int, choices=(1, 2), default=1, help="2: a second person across the table")
    ap.add_argument("--policy", choices=("engine", "qwen"), default="engine")
    ap.add_argument("--qwen-url", default=os.environ.get("QWEN_URL", ""))
    ap.add_argument("--seed", type=int, default=None,
                    help="the Qwen person's sampling seed, sent with every request (default: the server's, 0)")
    ap.add_argument("--sim-cap", type=float, default=900.0)
    ap.add_argument("--human-slowdown", type=float, default=1.0,
                    help="each person's reach and grip times x this (scripted_human: a person's reach time); <1 is faster")
    ap.add_argument("--wall-cap", type=float, default=5 * 3600.0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--state-hz", type=float, default=10.0,
                    help="the recorded render states (states/, the board videos' source; replay_grid); 0: none")  # fmt: skip
    ap.add_argument("--only-actor", default="", help="debugging: only this actor (person / partner) takes tasks")
    ap.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="debugging: start from a checkpoint (<out>/ckpt_<done>.npz, saved before any sweeping)",
    )
    ap.add_argument("--only", default="", help="debugging: offer only these tasks (comma list); the goal is unchanged")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    episode = run(args)
    if (episode or {}).get("physics_failure") is not None:
        raise SystemExit(1)


def run(args):
    import mujoco
    import numpy as np

    from cooke.kitchen.effects.cleanup import CleanupEffects
    from cooke.tasks.cleanup import collab as ccl
    from cooke.tasks.cleanup import rules as cr
    from cooke.runtime import wall_clock
    from cooke.tasks.cleanup.agent import (
        PARTNER_DEST_AHEAD_M,
        REACH_AHEAD_M,
        REACH_SIDE_M,
        CleanupAgent,
        FactMemory,
        QwenSelector,
        hull,
        reach_check,
        space_check,
        work_area,
    )
    from cooke.tasks.cleanup.skills import CleanupSkills
    from cooke.tasks.cleanup.state import WORKTOP_Z, CleanupState
    from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos

    out = args.out
    wall0 = time.time()
    spec = cr.load_spec(args.task_dir)
    pair = args.people == 2
    if pair:
        pair_dir = cc.compile_pair_scene(args.layout)
        model, model_b, data, objects = cc.load_pair_scene(pair_dir, args.layout)
        views, avatar = [model, model_b], pair_dir / "pair_avatar.mjb"
    else:
        compiled = cc.compile_scene(args.layout)
        model, data, objects = cc.load_scene(compiled, args.layout)
        views, avatar = [model], compiled.parent / "scene_avatar.mjb"
    spec = cr.fit_layout(spec, objects)
    if pair and spec.get("schedule_order_pair"):
        spec["schedule_order"] = spec["schedule_order_pair"]
    engine_order = spec.get("schedule_order_engine_pair" if pair else "schedule_order_engine")
    if args.policy == "engine" and engine_order:
        spec = {**spec, "schedule_order": list(engine_order)}
    if os.environ.get("CLEANUP_TEST_ORDER"):
        spec["schedule_order"] = [e for e in os.environ["CLEANUP_TEST_ORDER"].split(",") if e]
    engine = CleanupState(model, data, spec, objects)
    effects = CleanupEffects(model, data, spec, engine.crumb_names, objects)
    engine.set_effects(effects)
    if args.resume is None:
        cc.jitter_crumbs(model, data, engine, args.seed)
    cc.settle(model, data, 1.0, observers=[lambda dt: (effects.update(dt), engine.observe())])
    engine.capture_start()
    start_time = float(data.time)
    if args.resume is not None:
        ck = np.load(args.resume)
        data.qpos[:], data.qvel[:], data.time = ck["qpos"], ck["qvel"], float(ck["time"])
        start_time = float(ck["t0"])
        mujoco.mj_forward(model, data)
        data.ctrl[:] = calc_mujoco_ctrl_from_qpos(model, data.qpos)
        engine.observe()
    labels = ("person", "partner")
    roles = {label: cr.pair_role(spec, label) for label in labels} if pair else {}
    actors = []
    for i, m in enumerate(views):
        skills = CleanupSkills(m, data, engine, objects, effects=effects, slowdown=args.human_slowdown)
        skills.scene.actor_label = labels[i]
        skills.scene.two_people = bool(pair)
        all_tasks = dict(skills.tasks)
        if roles.get(labels[i]) is not None:
            skills.scene.pair_role = roles[labels[i]]
            skills.tasks = {t: d for t, d in skills.tasks.items() if cr.role_offers(roles[labels[i]], t)}
        h = skills.human
        if pair:
            h.leg_names = [n for n in h.leg_names if not n.startswith("other__")]
            h.leg_adr = np.array([m.joint(n).qposadr[0] for n in h.leg_names], int)
            h.hold_legs = data.qpos[h.leg_adr].copy()
        actors.append(dict(label=labels[i], model=m, skills=skills, hold={}, next_decide=0.0, idle_since=None,
                           active_s=0.0, idle_s=0.0, waiting_s=0.0, decisions=0, refusals=0, tasks=[],
                           recoveries=[], before=None, handled=set(), others=set(), places_before=None,
                           all_tasks=all_tasks))  # fmt: skip
    if pair:
        gravcomp = np.maximum(model.body_gravcomp, model_b.body_gravcomp)
        for m in views:
            m.body_gravcomp[:] = gravcomp
    engine.set_carrier(
        lambda: {n: (a["label"], side[0]) for a in actors for n, side in a["skills"].human.attached.items()}
    )
    for a in actors:
        m, skills = a["model"], a["skills"]
        skills.human.update(a["hold"])
        base = data.xpos[m.body("base").id].copy()
        rot = data.xmat[m.body("base").id].reshape(3, 3)
        skills.rest_pinch = {s: base + rot @ np.array([0.30, y, 0]) for s, y in (("l", 0.16), ("r", -0.16))}
        for p in skills.rest_pinch.values():
            p[2] = skills.scene.top(skills.scene.plate) + 0.15
    policy_info = cc.install_contact_policy(model, [a["skills"] for a in actors], exclude=effects.excluded_contacts(),
                                            tools=cc.passing_items(spec))  # fmt: skip
    if args.policy == "qwen" and not args.qwen_url:
        raise SystemExit("--policy qwen needs QWEN_URL (the local server): no paid API fallback")
    for a in actors:
        if args.only:
            keep = set(args.only.split(","))
            a["skills"].tasks = {t: d for t, d in a["skills"].tasks.items() if t in keep}
        if args.only_actor and a["label"] != args.only_actor:
            a["skills"].tasks = {}
        a["selector"] = QwenSelector(args.qwen_url, spec, seed=args.seed) if args.policy == "qwen" else "engine"
        dest_ahead = PARTNER_DEST_AHEAD_M if a["label"] == "partner" else None
        reach = (reach_check(engine, spec, a["model"], data, dest_ahead=dest_ahead, stance=cc.stance_of(a["skills"]),
                             either=True) if pair else None)  # fmt: skip
        a["agent"] = CleanupAgent(a["label"], a["skills"], engine, spec, selector=a["selector"], reach=reach)
    memory = FactMemory()
    for a in actors:
        a["agent"].memory = memory
    if pair and spec.get("pair_yield"):
        from cooke.tasks.cleanup.agent import pair_yield_check

        for a in actors:
            other = next(o for o in actors if o is not a)
            a["agent"].pair_yield = pair_yield_check(engine, spec, other["skills"], lambda: float(data.time),
                                                     other_label=other["label"])  # fmt: skip

    def synced(a, fn, *fargs, **kw):
        """Run an executor call on its own model view with the shared collision masks: the physics model's masks are
        the truth, copied into the view first; only what the call itself changed goes back (pair_trace_a: the
        whole view copied back carried masks the partner's view had set up apart from the world, and both bread
        slices fell through the table)."""
        m = a["model"]
        if m is model:
            return fn(*fargs, **kw)
        m.geom_contype[:] = model.geom_contype
        m.geom_conaffinity[:] = model.geom_conaffinity
        ct, ca = m.geom_contype.copy(), m.geom_conaffinity.copy()
        try:
            return fn(*fargs, **kw)
        finally:
            changed = (m.geom_contype != ct) | (m.geom_conaffinity != ca)
            model.geom_contype[changed] = m.geom_contype[changed]
            model.geom_conaffinity[changed] = m.geom_conaffinity[changed]

    engine.observe()
    start_progress = engine.progress()
    place_start = {p: engine._box(p)[2].copy() for p in cr.bodied_places(spec) if engine.records[p]["free"]}
    stance = json.loads((pair_dir / "stance.json").read_text()) if pair else None
    cc.dump(out / "condition.json", dict(
        condition="pair" if pair else "solo", people=len(actors), robot=None, policy=args.policy,
        only=args.only or None, model=None if args.policy == "engine" else "qwen3.5-9b (local)", seed=args.seed,
        layout=str(Path(args.layout).relative_to(cc.REPO)), task_dir=str(Path(args.task_dir).relative_to(cc.REPO)),
        partner=dict(stance=stance, reach_ahead_m=REACH_AHEAD_M, reach_side_m=REACH_SIDE_M,
                     dest_ahead_m=PARTNER_DEST_AHEAD_M) if pair else None,
        pair_roles={label: role for label, role in roles.items() if role is not None} or None,
        language="off: no messages",
        timing="free: physics frozen for decisions", tick_s=cc.TICK, dt=float(model.opt.timestep),
        physics=cc.shared_physics.record(model),
        decide_every_s=DECIDE_S, success_hold_s=SUCCESS_HOLD_S, sim_cap_s=args.sim_cap, collision_policy=policy_info,
        human_slowdown=args.human_slowdown,
        proxies=["sweep: crumbs under the moving, lowered bristles carried with them (cleanup_effects.SweepEffect)",
                 "a held cleaning tool passes through movable objects (it never knocks them; the effects do its work)",
                 "wipe: stain points rubbed by the pressed, moving towel (cleanup_effects.WipeEffect)",
                 "grasp: kinematic weld within 4.5 cm of the grab point (human_skills)"],
        start_progress=start_progress))  # fmt: skip

    prefix = spec["crumbs"]["prefix"]

    def finish_task(a, row):
        """Record a finished task of actor ``a`` (knocked objects, moved places, progress); recover when it stopped
        mid-way. Returns None: what used to stop the episode (blocked, blocked_holding) is recorded in ``incidents``."""
        a["agent"].finished(row)
        cur = a["tasks"][-1] if a["tasks"] else dict(task=row["task"], actor=a["label"])
        knocked = []
        if a["before"] is not None:
            skip = a["handled"] | a["others"]
            for n, c0 in a["before"].items():
                if n in skip or n.startswith(prefix) or n in spec["places"] or not engine.records[n]["free"]:
                    continue
                moved = float(np.linalg.norm(engine._box(n)[2] - c0))
                if moved > KNOCK_M:
                    knocked.append(dict(object=n, moved_m=round(moved, 3)))
        moved_places = {p: round(float(np.linalg.norm(engine._box(p)[2][:2] - c[:2])), 3)
                        for p, c in (a["places_before"] or {}).items()
                        if np.linalg.norm(engine._box(p)[2][:2] - c[:2]) > 0.01}  # fmt: skip
        prog = engine.progress()
        cur["places_moved"] = moved_places
        cur.update(t_end=round(float(data.time) - t0, 2), task_satisfied=row.get("task_satisfied"),
                   motion_ok=row.get("motion_ok"), motion_error=row.get("motion_error"),
                   result=row.get("result"), knocked=knocked, progress_done=prog["done"])  # fmt: skip
        cur["duration_s"] = round(cur["t_end"] - cur.get("t_start", cur["t_end"]), 2)
        if cur["task"].startswith(("Sweep_", "EmptyDustpan")):
            st = engine.state or {}
            zone = cur["task"].partition("_")[2]
            every = cur["task"].startswith("EmptyDustpan")
            cur["crumbs"] = {c: [st.get("crumbs", {}).get(c), np.round(engine._box(c)[2], 3).tolist()]
                             for c, z in (st.get("crumb_zone") or {}).items() if every or z == zone}  # fmt: skip
        tlog.write(json.dumps(cc.jsonable(cur)) + "\n")
        progress_timeline.append(dict(t=cur["t_end"], done=prog["done"], work_done=prog["work_done"]))
        effects_untouched = not any(x["task"].startswith(("Sweep", "EmptyDustpan", "Wipe")) for o in actors
                                    for x in o["tasks"])  # fmt: skip
        if effects_untouched and not any(o["skills"].human.attached for o in actors):
            np.savez_compressed(out / f"ckpt_{prog['done']:02d}.npz", qpos=data.qpos, qvel=data.qvel,
                                time=data.time, t0=t0)  # fmt: skip
        shown = dict(t=cur["t_end"], task=cur["task"], ok=cur["task_satisfied"], err=cur["motion_error"],
                     done=prog["done"])  # fmt: skip
        if pair:
            shown["actor"] = a["label"]
        print(json.dumps(cc.jsonable(shown)), flush=True)
        a["before"] = None
        if row.get("needs_recovery"):
            if sum(len(x["recoveries"]) for x in actors) >= MAX_RECOVERIES and not a.get("blocked_noted"):
                a["blocked_noted"] = True
                incidents.append(dict(t=cur["t_end"], actor=a["label"], kind="blocked_holding" if row.get("holding")
                                      else "blocked", recoveries=sum(len(x["recoveries"]) for x in actors)))  # fmt: skip
            if synced(a, a["skills"].recover) is not None:
                incidents.append(dict(t=cur["t_end"], actor=a["label"], kind="recover_not_started", task=cur["task"]))
            if a["skills"].current is None:
                a["recoveries"].append(dict(t_end=cur["t_end"], task="Recover_none", actor=a["label"],
                                            motion_ok=True, error=None))  # fmt: skip
        elif row.get("motion_ok") is False:
            synced(a, a["skills"].relax)
        return None

    trace = [n for n in os.environ.get("CLEANUP_TRACE", "").split(",") if n]
    renderer = frames = None
    if args.video:
        camera = PAIR_CAMERA if pair else None
        renderer, frames = cc.video_writer(model, out / "episode.mp4", avatar=avatar, camera=camera)
    recorder = None
    if args.state_hz > 0:
        from cooke.runtime.episode_runtime import Recorder

        render = mujoco.MjModel.from_binary_path(str(avatar)) if avatar.exists() else None
        if render is not None and (render.nq, render.nmocap) != (model.nq, model.nmocap):
            print(f"render model nq {render.nq} != physics nq {model.nq}: saving the physics model only", flush=True)
            render = None
        recorder = Recorder(out, model, state_hz=args.state_hz)
        recorder.save_model(render)
        recorder.state(data, force=True)
    dlog = (out / "decisions.jsonl").open("w", buffering=1)
    tlog = (out / "tasks.jsonl").open("w", buffering=1)
    flog = cc.FactLog(out / "facts.jsonl")
    flog.update(0.0, engine.facts())
    memory.update(0.0, engine.facts())
    sub = max(1, round(cc.TICK / model.opt.timestep))
    t0 = start_time
    clock = float(data.time)
    stop, success, completion = "sim_cap", False, None
    guard, physics_failure = cc.PhysicsGuard(model, data, time_origin_s=t0, out=out), None
    incidents = []
    was_stuck = False
    success_since = None
    progress_timeline = [dict(t=0.0, done=start_progress["done"], work_done=start_progress["work_done"])]
    if os.environ.get("CLEANUP_TEST_WATCHDOG_S"):
        faulthandler.dump_traceback_later(float(os.environ["CLEANUP_TEST_WATCHDOG_S"]), repeat=True)
    try:
        while True:
            t = float(data.time) - t0
            if t >= args.sim_cap:
                stop = "sim_cap"
                break
            if wall_clock.expired("episode_wall_cap", time.time() - wall0, args.wall_cap):
                stop = "wall_cap"
                break
            for a in actors:
                skills = a["skills"]
                if skills.current is not None or t < a["next_decide"] or success_since is not None:
                    continue
                a["next_decide"] = t + DECIDE_S
                occupied, in_flight, areas = set(), set(), []
                for o in actors:
                    cur = o["skills"].current
                    if o is not a and cur is not None:
                        if not cur["task"].startswith("Recover_"):
                            occupied |= set(cr.resources(cur["task"], cur["info"]))
                            in_flight.add(cur["task"])
                        now_area = work_area(engine, spec, o["model"], data, cur.get("info") or {})
                        start = o.get("area_start")
                        areas.append((o["label"], now_area if start is None else hull(np.vstack([now_area, start]))))
                if pair:
                    a["agent"].space = space_check(engine, spec, a["model"], data, areas)
                record = synced(a, a["agent"].decide, occupied=occupied, context=dict(t=t), in_flight=in_flight)
                a["decisions"] += 1
                for task in sweeps_handed_over(record.get("blocked"), in_flight) if pair else ():
                    for o in actors:
                        if o is not a and task not in o["skills"].tasks and task in o["all_tasks"]:
                            o["skills"].tasks[task] = o["all_tasks"][task]
                record["t"] = round(t, 2)
                dlog.write(json.dumps(cc.jsonable(record)) + "\n")
                if record["chosen"] is not None and record["start_error"] is None:
                    a["idle_since"] = None
                    a["before"] = {n: engine._box(n)[2].copy() for n in engine.records}
                    a["places_before"] = {p: engine._box(p)[2].copy() for p in place_start}
                    info = skills.current["info"]
                    a["handled"] = cr.manipulated_items(info) | set(info.get("contents", ()))
                    a["area_start"] = work_area(engine, spec, a["model"], data, info) if pair else None
                    a["others"] = set()
                    a["tasks"].append(dict(task=record["chosen"], actor=a["label"], t_start=round(t, 2),
                                           reason=record["reason"]))  # fmt: skip
                else:
                    a["refusals"] += record["chosen"] is not None
                    a["idle_since"] = t if a["idle_since"] is None else a["idle_since"]
            stuck = all(a["skills"].current is None and a["idle_since"] is not None and t - a["idle_since"] >= STUCK_S
                        for a in actors) and not engine.goal().satisfied  # fmt: skip
            if stuck and not was_stuck:
                incidents.append(dict(t=round(t, 2), kind="no_executable_task"))
            was_stuck = stuck
            running = [a["skills"].current is not None for a in actors]
            rows = [synced(a, a["skills"].update, a["hold"], cc.TICK, execution_time=clock) for a in actors]
            for a in actors:
                if a["before"] is not None:
                    for o in actors:
                        if o is not a and o["skills"].current is not None:
                            o_info = o["skills"].current["info"]
                            a["others"] |= cr.manipulated_items(o_info) | set(o_info.get("contents", ()))
            if pair:
                for a in actors:
                    m, q, ids = a["model"], data.qpos.copy(), []
                    for name, value in a["hold"].items():
                        if not name.startswith("other__"):
                            j = m.joint(name).id
                            q[m.jnt_qposadr[j]] = value
                            ids.append(j)
                    active = np.isin(m.actuator_trnid[:, 0], ids)
                    a["ctrl"] = (active, calc_mujoco_ctrl_from_qpos(m, q)[active])
            else:
                q = data.qpos.copy()
                for name, value in actors[0]["hold"].items():
                    q[model.jnt_qposadr[model.joint(name).id]] = value
                ctrl = calc_mujoco_ctrl_from_qpos(model, q)
            if recorder is not None:
                for i, a in enumerate(actors):
                    recorder.activity(str(i), data.time, **ccl.person_activity(a["skills"]))
            for _ in range(sub):
                for a in actors:
                    synced(a, a["skills"].before_physics, a["hold"], clock)
                if pair:
                    for a in actors:
                        data.ctrl[a["ctrl"][0]] = a["ctrl"][1]
                else:
                    data.ctrl[:] = ctrl
                guard.step()
                clock += float(model.opt.timestep)
                for a in actors:
                    synced(a, a["skills"].after_physics)
            if recorder is not None:
                recorder.state(data)
            effects.update(cc.TICK)
            if trace and round(t / cc.TICK) % 10 == 0:
                for name in trace:
                    bid = actors[0]["skills"].scene.body(name)
                    touching = set()
                    for c in data.contact[: data.ncon]:
                        b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                        if bid in (b1, b2):
                            touching.add(model.body(b2 if b1 == bid else b1).name)
                    geoms = actors[0]["skills"].scene.geoms(name)
                    masks = sorted({(int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in geoms})
                    print("TRACE", round(t, 2), name, np.round(data.xpos[bid], 3).tolist(), sorted(touching)[:6], masks,
                          float(model.body_gravcomp[bid]), flush=True)  # fmt: skip
            engine.observe()
            snap = engine.snapshot()
            goal_now = engine.goal(snapshot=snap).satisfied is True
            flog.update(float(data.time) - t0, snap.facts)
            memory.update(float(data.time) - t0, snap.facts)
            for a, was_running, row in zip(actors, running, rows):
                if was_running:
                    a["active_s"] += cc.TICK
                elif not goal_now:
                    a["idle_s"] += cc.TICK
                    if a["idle_since"] is not None:
                        a["waiting_s"] += cc.TICK
                if row is not None and row["task"].startswith("Recover_"):
                    a["recoveries"].append(dict(t_end=round(float(data.time) - t0, 2), task=row["task"],
                                                actor=a["label"], motion_ok=row.get("motion_ok"),
                                                error=row.get("motion_error")))  # fmt: skip
                    tlog.write(json.dumps(cc.jsonable(dict(recovery=True, **a["recoveries"][-1]))) + "\n")
                    if row.get("needs_recovery"):
                        incidents.append(dict(t=a["recoveries"][-1]["t_end"], actor=a["label"], kind="recovery_failed",
                                              error=row.get("motion_error")))  # fmt: skip
                elif row is not None:
                    finish_task(a, row)
            if frames is not None:
                prog = engine.progress()
                doing = "  |  ".join(
                    f"{a['label'] if pair else ''}{': ' if pair else ''}"
                    f"{a['skills'].current['task'] if a['skills'].current else 'deciding / idle'}  "
                    f"[{a['skills'].phase()}]"
                    for a in actors
                )
                cond = "pair" if pair else "solo"
                frames(data, f"{cond} ({args.policy})  t={t:6.1f}s  {doing}  goal {prog['done']}/{prog['total']}")
            if goal_now and all(a["skills"].current is None for a in actors):
                success_since = t if success_since is None else success_since
                if t - success_since >= SUCCESS_HOLD_S - 1e-9:
                    success, completion, stop = True, success_since, "goal_reached"
                    break
            else:
                success_since = None
    except cc.PhysicsFailure as failure:
        stop, physics_failure = failure.stop, failure.record
    finally:
        dlog.close()
        tlog.close()
        flog.close()
        if frames is not None:
            frames(None, None)
        if recorder is not None:
            try:
                recorder.close(float(data.time))
            except Exception as exc:  # noqa: BLE001
                print(f"state recording not closed: {type(exc).__name__}: {exc}", flush=True)
    st = engine.observe()
    prog = engine.progress()
    quality = engine.cleaning_quality()
    floor = [n for n in engine.records if engine.records[n]["free"] and not n.startswith(prefix)
             and engine._box(n)[1][2] < WORKTOP_Z - 0.10]  # fmt: skip
    done_order = [dict(t=round(e["t"] - t0, 2), event=e["event"], object=e["object"], place=e.get("place"))
                  for e in engine.events if e["event"] in ("at", "clean") and e["t"] > t0]  # fmt: skip
    tasks = sorted((x for a in actors for x in a["tasks"]), key=lambda x: x.get("t_start", 0.0))
    ok_tasks = [x for x in tasks if x.get("task_satisfied") is True]
    failed = [x for x in tasks if x.get("task_satisfied") is not True and "t_end" in x]
    decisions = [json.loads(x) for x in (out / "decisions.jsonl").read_text().splitlines()]
    workload = {
        a["label"]: dict(active_s=round(a["active_s"], 2), idle_s=round(a["idle_s"], 2),
                         waiting_s=round(a["waiting_s"], 2), atomic_started=len(a["tasks"]),
                         atomic_succeeded=sum(x.get("task_satisfied") is True for x in a["tasks"]),
                         atomic_failed=sum(x.get("task_satisfied") is not True and "t_end" in x for x in a["tasks"]),
                         start_refusals=a["refusals"], recoveries=len(a["recoveries"]),
                         arm_motions=len(a["skills"].human.decisions))
        for a in actors
    }  # fmt: skip
    if pair:
        spans = [(x["t_start"], x["t_end"]) for x in tasks if "t_end" in x]
        workload["both_active_s"] = round(
            _overlap(
                [s for s, x in zip(spans, tasks) if x["actor"] == "person"],
                [s for s, x in zip(spans, tasks) if x["actor"] == "partner"],
            ),
            2,
        )
        workload["share_of_succeeded"] = {
            a["label"]: round(workload[a["label"]]["atomic_succeeded"] / max(1, len(ok_tasks)), 3) for a in actors
        }
    qwen = [a["selector"].summary() for a in actors if isinstance(a["selector"], QwenSelector)]
    episode = dict(
        stop=stop,
        **({"physics_failure": physics_failure} if physics_failure is not None else {}),
        incidents=incidents,
        M1_success=success,
        M2_progress=dict(fraction=prog["fraction"], done=prog["done"], total=prog["total"],
                         work_fraction=prog["work_fraction"], work_done=prog["work_done"],
                         work_total=prog["work_total"], groups=prog["groups"], missing=prog["missing"],
                         timeline=progress_timeline),
        M3_time=dict(completion_sim_s=completion, sim_s=round(float(data.time) - t0, 2),
                     wall_s=round(time.time() - wall0, 1),
                     decision_wall_s=_stats([x["decide_wall_s"] for x in decisions]),
                     model=(qwen[0] if len(qwen) == 1 else qwen) if qwen else None),
        M4_workload=workload,
        S1_safety=dict(knocked=[dict(task=x["task"], actor=x.get("actor"), **k) for x in tasks
                                for k in x.get("knocked", ())],
                       places_moved={p: round(float(np.linalg.norm(engine._box(p)[2][:2] - c[:2])), 3)
                                     for p, c in place_start.items()
                                     if np.linalg.norm(engine._box(p)[2][:2] - c[:2]) > KNOCK_M},
                       objects_on_floor=floor, crumbs_on_floor=quality["crumbs_on_floor"]),
        S2_quality=quality,
        S3_planning=dict(decisions=len(decisions), tasks=[x["task"] for x in tasks],
                         by_actor={a["label"]: [x["task"] for x in a["tasks"]] for a in actors} if pair else None,
                         concurrent_refusals=sum(1 for x in decisions if x.get("start_error")),
                         failed=[dict(task=x["task"], actor=x.get("actor"), error=x.get("motion_error"),
                                      result=x.get("result")) for x in failed],
                         order_of_completion=done_order),
        S4_communication=dict(messages=0, note="two people, language off: each chooses from the shared state alone"
                              if pair else "one person alone: no partner to talk to"),
        effects=effects.state(),
        final_where={n: st["where"].get(n) for n in spec["objects"]},
        limitations=[("two people, no robot (Phase 5)" if pair else "one person, no robot (Phase 4)"),
                     "kinematic human grasps (weld within 4.5 cm)",
                     "sweeping and wiping are motion-driven proxies (cleanup_effects)",
                     "physics frozen while the policy decides"],
    )  # fmt: skip
    if recorder is not None:
        episode["human_activity"] = recorder.activity_summary()
    cc.dump(out / "episode.json", episode)
    np.savez_compressed(out / "final_state.npz", qpos=data.qpos, qvel=data.qvel, time=data.time)
    cc.dump(out / "engine_events.json", engine.events)
    motion = {a["label"]: a["skills"].human.history for a in actors}
    cc.dump(out / "human_motion.json", motion if pair else motion["person"])
    print("FINAL", stop, json.dumps(cc.jsonable(dict(success=success, done=prog["done"], total=prog["total"],
                                                    sim_s=episode["M3_time"]["sim_s"]))), flush=True)  # fmt: skip
    return episode


def _overlap(a_spans, b_spans) -> float:
    """Seconds during which a span of each list runs at once."""
    return sum(max(0.0, min(a1, b1) - max(a0, b0)) for a0, a1 in a_spans for b0, b1 in b_spans)


def _stats(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return dict(n=len(xs), mean=round(sum(xs) / len(xs), 3), p50=round(xs[len(xs) // 2], 3), max=round(xs[-1], 3))


if __name__ == "__main__":
    main()
