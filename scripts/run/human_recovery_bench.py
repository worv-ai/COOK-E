"""Controlled perturbations of the v10 kitchen, using the live HumanTaskExecutor loop.

Object edits here create the test inputs/faults only; the skill must recover by
executing human motion. No model calls, robot motion, or success-rule changes.
"""

import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.runtime.episode_runtime import apply_state
from cooke.kitchen.fixture_functions import FixtureFunctions
from cooke.human import human_skills as sk
from cooke.kitchen.scene_layout import read_layout, use_layout
from cooke.tasks.state_base import StateBase
from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos, set_mujoco_joint_pos_by_name

COMPOUND_CASES = {
    "covered_then_moving": {"setup": "covered", "faults": ["moving_target"]},
    "blocked_then_grasp_miss": {"setup": "destination_blocked", "faults": ["grasp_miss"]},
    "covered_then_drop": {"setup": "covered2", "faults": ["carry_drop"]},
    "grasp_miss_then_destination_shift": {"setup": "nominal", "faults": ["grasp_miss", "destination_shift"]},
    "drop_then_placement_miss": {"setup": "nominal", "faults": ["carry_drop", "placement_miss"]},
    "three_stage_failure": {"setup": "nominal", "faults": ["moving_target", "carry_drop", "placement_miss"]},
    "floor_held_retry": {"setup": "cheese_floor", "faults": ["floor_held_retry"]},
}
FAULT_CASES = (
    "moving_target",
    "destination_shift",
    "grasp_miss",
    "carry_drop",
    "drop_with_cover",
    "placement_miss",
    "held_retry_wait",
)
STATIC_CASES = (
    "nominal",
    "shifted",
    "flipped",
    "covered",
    "covered2",
    "covered_bottle",
    "unreachable",
    "destination_blocked",
    "parking_full",
    "fallen_below_worktop",
    "path_blocked",
    "bread_fallen",
    "bread_shifted",
    "bread_covered",
    "bread_flipped",
    "cheese_floor",
    "bread_floor",
    "board_cover",
    "bottle_inverted",
    "bottle_sideways",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=os.environ.get("COOKE_ROOT"),
        help="project root with runs/ and reports/ (default: $COOKE_ROOT)",
    )
    p.add_argument("--case", default="nominal", choices=(*STATIC_CASES, *FAULT_CASES, *COMPOUND_CASES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--scene", type=Path, help="Runtime-configured compiled scene with a home keyframe; physics is preserved"
    )
    p.add_argument("--initial-replay", type=Path, help="Use the first qpos frame of a retained bench replay at rest")
    p.add_argument("--tag", default="pilot")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--passive", action="store_true", help="Hold the scene for 70 s without starting a skill")
    a = p.parse_args()
    if a.root is None:
        p.error("set --root or COOKE_ROOT to the project root")
    a.root = Path(a.root)
    os.environ.pop("COOKE_ORIGINAL_PNP_OUTPUT", None)
    source_hash = hashlib.sha256(Path(sk.__file__).read_bytes()).hexdigest()
    code = Path(__file__).resolve().parents[2]
    source_hashes = {
        str(path.relative_to(code)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            Path(sk.__file__),
            code / "cooke/human/skill_geometry.py",
            code / "cooke/human/skill_phases.py",
            code / "cooke/tasks/sandwich/skills.py",
            code / "cooke/human/human_recovery.py",
            code / "cooke/tasks/state_rules.py",
            code / "cooke/tasks/state_base.py",
            code / "cooke/human/skill_contract.py",
            code / "configs/tasks/sandwich/engine/atomics.yaml",
            code / "cooke/human/bowl_skill_motion.py",
            code / "cooke/human/floor_motion.py",
            code / "cooke/human/natural_human.py",
            code / "cooke/human/gr1_mobile_base.py",
            Path(__file__),
        )
    }
    run = a.root / "runs/canonical/compare1/robot_active/states"
    out = a.root / "reports/human-recovery" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    scenario = code / "configs/tasks/sandwich/scene.yaml"
    script = code / "configs/tasks/sandwich/recipe.yaml"
    use_layout("sandwich", scenario)
    specs = read_layout(scenario)["objects"]
    if a.scene:
        m = mujoco.MjModel.from_binary_path(str(a.scene))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    else:
        meta = json.loads((run / "manifest.json").read_text())
        m = mujoco.MjModel.from_binary_path(str(run / meta["physics_model"]))
        d = mujoco.MjData(m)
    if a.initial_replay:
        with np.load(a.initial_replay) as z:
            d.qpos[:] = z["replay_qpos"][0]
        d.qvel[:] = 0
    elif not a.scene:
        with np.load(run / "chunk-00000.npz") as z:
            visuals = {}
            for field in meta["visual_fields"]:
                if field + "_frame" in z:
                    mask = z[field + "_frame"] <= 0
                    visuals[field] = (z[field + "_index"][mask], z[field + "_value"][mask])
            apply_state(
                m, d, dict(time=float(z["time"][0]), visuals=visuals, **{f: z[f][0] for f in meta["data_fields"]})
            )
    mujoco.mj_forward(m, d)
    engine = StateBase(m, d, script, objects=specs)
    engine.set_profile({**engine.profile, "toast": "none"})
    ff = FixtureFunctions.from_model(m, d)
    from cooke.kitchen.effects.pouring import PourRuleBase

    pouring = PourRuleBase.for_sandwich(m, d)
    from cooke.human.contact_rules import ContactPolicy

    contacts = ContactPolicy(m)
    skills = sk.HumanTaskExecutor(m, d, engine, specs, fixtures=ff, contact_policy=contacts)
    scene = skills.scene
    if a.case == "board_cover":
        print("WORK_SURFACE", engine.work_surface, flush=True)
    rng = np.random.default_rng(a.seed)
    jitter = rng.uniform(-0.015, 0.015, 2) if a.seed else np.zeros(2)
    home = d.qpos.copy()
    hold = {}
    recording = False
    recorded_times, recorded_qpos = [], []
    obstruction_contacts = []

    def record_state(force=False):
        if recording and (force or not recorded_times or float(d.time) - recorded_times[-1] >= 0.05 - 1e-9):
            recorded_times.append(float(d.time))
            recorded_qpos.append(d.qpos.copy())

    def physics(seconds):
        for _ in range(round(seconds / 0.01)):
            q = home.copy()
            for name, val in hold.items():
                set_mujoco_joint_pos_by_name(m, q, name, val)
            d.ctrl[:] = calc_mujoco_ctrl_from_qpos(m, q)
            mujoco.mj_step(m, d, nstep=round(0.01 / m.opt.timestep))
            if ff is not None:
                ff.step(0.01)
            pouring.update(0.01)
            engine.observe()
            if recording and a.case == "board_cover":
                for contact in d.contact:
                    names = [m.body(int(m.geom_bodyid[g])).name or "" for g in (contact.geom1, contact.geom2)]
                    if any("cutting_board_2" in n for n in names) and any(n.startswith(("rh_", "lh_")) for n in names):
                        obstruction_contacts.append(dict(t=float(d.time), bodies=names, distance=float(contact.dist)))
            record_state()

    def place(item, xy, floor, rotation=None):
        joint = m.joint(sk.PREFIX + item + "_free")
        adr, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        if rotation is not None:
            q = Rotation.from_matrix(rotation).as_quat()
            d.qpos[adr + 3 : adr + 7] = q[[3, 0, 1, 2]]
        d.qvel[dof : dof + 6] = 0
        mujoco.mj_forward(m, d)
        delta = np.r_[np.asarray(xy) - scene.centre(item)[:2], floor - scene.box(item)[0][2] + 0.001]
        d.qpos[adr : adr + 3] += delta
        mujoco.mj_forward(m, d)

    def flat_rotation(item):
        from cooke.kitchen.props import geom_points

        b = scene.body(item)
        r = d.xmat[b].reshape(3, 3)
        local = (geom_points(m, d, scene.geoms(item)) - d.xpos[b]) @ r
        axis = np.eye(3)[:, int(np.argmin(np.ptp(local, axis=0)))]
        return Rotation.align_vectors([[0, 0, 1]], [axis])[0].as_matrix()

    target = "swiss_bowl2_5"
    bottom = "bread_3"
    setup_case = COMPOUND_CASES.get(a.case, {}).get("setup", a.case)
    bread_case = setup_case.startswith("bread_")
    bottle_case = setup_case.startswith("bottle_")
    if not bread_case:
        place(bottom, scene.centre(scene.plate)[:2], scene.top(scene.plate), flat_rotation(bottom))
    else:
        target, bottom = "bread_3", scene.plate
    physics(0.5)
    initial_objects = {
        n: dict(centre=scene.centre(n).tolist(), box=[v.tolist() for v in scene.box(n)], kind=scene.items[n]["kind"])
        for n in scene.items
        if scene.in_play(n)
    }
    if a.inspect:
        (out / "scene.json").write_text(json.dumps(initial_objects, indent=2))
        print(json.dumps(initial_objects, indent=2), flush=True)
        return
    board = scene.board
    blockers = []
    if bread_case:
        rotation = flat_rotation(target)
        if setup_case == "bread_flipped":
            rotation = Rotation.from_euler("x", 180, degrees=True).as_matrix() @ rotation
        if setup_case == "bread_shifted":
            rotation = d.xmat[scene.body(target)].reshape(3, 3).copy()
        place(target, [0.39 + jitter[0], 0.025 + jitter[1]], scene.top(board), rotation)
        if setup_case == "bread_covered":
            blockers = ["red_bottle_1"]
            place(blockers[0], scene.centre(target)[:2], scene.top(target), np.eye(3))
    if setup_case in ("shifted", "flipped", "covered", "covered2", "covered_bottle", "unreachable"):
        xy = np.array([0.39, -0.035]) + jitter
        if setup_case == "unreachable":
            xy = np.array([1.25, -0.15]) + jitter
        rotation = flat_rotation(target)
        if setup_case == "flipped":
            rotation = Rotation.from_euler("x", 180, degrees=True).as_matrix() @ rotation
        place(target, xy, scene.top(board), rotation)
        if setup_case.startswith("covered"):
            blockers = ["red_bottle_1"] if setup_case == "covered_bottle" else ["turkey_bowl5_1"]
            if setup_case == "covered2":
                blockers.append("cheese_bowl1_4")
            for n in blockers:
                rotation = np.eye(3) if n == "red_bottle_1" else flat_rotation(n)
                place(n, xy, scene.top(blockers[blockers.index(n) - 1] if blockers.index(n) else target), rotation)
    elif setup_case in ("destination_blocked", "parking_full"):
        blockers = ["red_bottle_1"]
        place(blockers[0], scene.centre(bottom)[:2] + jitter, scene.top(bottom), np.eye(3))
        if setup_case == "parking_full":
            place("cutting_board_2", scene.centre(board)[:2], scene.top(board), np.eye(3))
    elif setup_case in ("cheese_floor", "bread_floor"):
        hit = np.empty(1, dtype=np.int32)
        origin = np.r_[np.array([0.10, 0.35]) + jitter, scene.top(scene.plate) - 0.20]
        distance = mujoco.mj_ray(m, d, origin, np.array([0.0, 0.0, -1.0]), None, 1, -1, hit)
        if distance < 0:
            raise RuntimeError("floor perturbation has no physical surface underneath")
        floor_z = float(origin[2] - distance)
        place(target, origin[:2], floor_z, flat_rotation(target))
    elif setup_case == "board_cover":
        place(target, np.array([0.39, -0.035]) + jitter, scene.top(board), flat_rotation(target))
        blockers = ["cutting_board_2"]
        place(blockers[0], scene.centre(target)[:2], scene.top(target), np.eye(3))
    elif bottle_case:
        target = "red_bottle_1"
        rotation = Rotation.from_euler("x", 180 if setup_case == "bottle_inverted" else 90, degrees=True).as_matrix()
        place(target, np.array([0.39, -0.035]) + jitter, scene.top(board), rotation)
    elif setup_case == "fallen_below_worktop":
        place(target, [0.39, -0.035], scene.top(board) - 0.5, flat_rotation(target))
    elif setup_case == "path_blocked":
        blockers = ["red_bottle_1"]
        place(blockers[0], np.array([0.45, -0.12]) + jitter, scene.top(board), np.eye(3))
    physics(0.6)
    engine.observe()
    disturbance_reference = sk.all_bystanders(scene, target)
    before = {n: scene.centre(n).tolist() for n in scene.items if scene.in_play(n)}
    initial_geometry = {n: [v.tolist() for v in scene.box(n)] for n in [target, *blockers]}
    initial_pose = {
        n: dict(position=d.xpos[scene.body(n)].tolist(), quaternion_wxyz=d.xquat[scene.body(n)].tolist())
        for n in [target, *blockers]
    }
    skills.human.update(hold)
    task = "PlaceBottomBread_brown" if bread_case else "SqueezeSauce_ketchup" if bottle_case else "PlaceCheese_swiss"

    def snapshot(label):
        from PIL import Image

        renderer = mujoco.Renderer(m, height=480, width=640)
        option = mujoco.MjvOption()
        option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        option.sitegroup[:] = 0
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = scene.centre(target)
        camera.distance, camera.azimuth, camera.elevation = 0.9, 140, -40
        renderer.update_scene(d, camera=camera, scene_option=option)
        Image.fromarray(renderer.render()).save(out / f"{a.case}-{a.seed}-{label}.png")
        if setup_case in ("cheese_floor", "bread_floor"):
            camera.lookat[:] = scene.centre(scene.plate) + np.array([-0.25, 0.0, -0.35])
            camera.distance, camera.azimuth, camera.elevation = 2.5, 140, -25
            renderer.update_scene(d, camera=camera, scene_option=option)
            Image.fromarray(renderer.render()).save(out / f"{a.case}-{a.seed}-{label}-overview.png")
            camera.lookat[:] = scene.centre(scene.plate)
            camera.distance, camera.azimuth, camera.elevation = 1.25, 140, -75
            renderer.update_scene(d, camera=camera, scene_option=option)
            Image.fromarray(renderer.render()).save(out / f"{a.case}-{a.seed}-{label}-top.png")
            camera.lookat[:] = d.xpos[m.body("base").id] + np.array([0.0, 0.0, -0.2])
            camera.distance, camera.azimuth, camera.elevation = 2.7, 140, -12
            renderer.update_scene(d, camera=camera, scene_option=option)
            Image.fromarray(renderer.render()).save(out / f"{a.case}-{a.seed}-{label}-side.png")
        renderer.close()

    snapshot("initial")
    wall0 = time.monotonic()
    error = None if a.passive else skills.start(task, target)
    t0 = float(d.time)
    recording = a.seed == 0 and not a.passive
    record_state(force=True)
    result = None
    runtime_error = None
    phases = []
    phase_states = []
    injections = []
    recovery_observations = []
    held_snapshot = False
    restore_bottom_at = None
    fault_order = COMPOUND_CASES.get(a.case, {}).get("faults", [a.case] if a.case in FAULT_CASES else [])

    def pending_fault(name):
        return len(injections) < len(fault_order) and fault_order[len(injections)] == name

    if a.passive:
        passive_track = {}
        for _ in range(7000):
            physics(0.01)
            sk.track_bystanders(scene, disturbance_reference, passive_track)
        result = dict(ok=False, result="passive control, no task executed", track=passive_track)
    if error is None and not a.passive:
        while d.time - t0 < 120 and time.monotonic() - wall0 < 900:
            try:
                result = skills.update(hold, 0.01)
            except Exception as exc:
                runtime_error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
                result = dict(ok=False, motion_ok=False, result=runtime_error)
                break
            phase = skills.human.phase_name
            if setup_case in ("cheese_floor", "bread_floor") and target in skills.human.attached and not held_snapshot:
                snapshot("grasped")
                held_snapshot = True
            if not phases or phases[-1]["phase"] != phase:
                phase_states.append(d.qpos.copy())
                phases.append(dict(t=round(d.time - t0, 3), phase=phase, held=list(skills.human.attached)))
                if setup_case == "board_cover":
                    phases[-1]["pinch"] = {side: skills.human.measured_pinch(side).tolist() for side in ("l", "r")}
                    phases[-1]["grasp"] = {
                        n: point().tolist() for n, point in skills.human.grab_points.items() if callable(point)
                    }
                print("PHASE", a.case, {k: phases[-1][k] for k in ("t", "phase", "held")}, flush=True)
                recovery_observations.append(dict(t=float(d.time - t0), execution=skills.execution_observation()))
            if (
                pending_fault("floor_held_retry")
                and phase == "straight up out of the bowl"
                and target in skills.human.attached
            ):
                skills.human.block("arrival timeout injected during floor lift", skills.execution_time)
                injections.append(dict(t=float(d.time - t0), kind="held_floor_interruption", item=target))
            if (
                pending_fault("held_retry_wait")
                and phase == "carry above the destination"
                and target in skills.human.attached
            ):
                place(bottom, [0.30, 0.12], scene.top(board), flat_rotation(bottom))
                engine.observe()
                skills.human.block("arrival timeout injected during carry", skills.execution_time)
                restore_bottom_at = float(d.time) + 3.0
                injections.append(dict(t=float(d.time - t0), kind="held_retry_without_destination", item=target))
            if restore_bottom_at is not None and float(d.time) >= restore_bottom_at:
                place(bottom, scene.centre(scene.plate)[:2], scene.top(scene.plate), flat_rotation(bottom))
                restore_bottom_at = None
            if (
                pending_fault("moving_target")
                and phase == "directly above the piece"
                and skills.human.allowed == {target}
            ):
                xy = np.array([0.32, -0.09] if a.case == "covered_then_moving" else [0.39, -0.035]) + jitter
                place(target, xy, scene.top(board), flat_rotation(target))
                injections.append(dict(t=float(d.time - t0), kind="target_translation", item=target))
            if (
                pending_fault("destination_shift")
                and phase == "carry above the destination"
                and target in skills.human.attached
            ):
                delta = np.array([-0.06, 0.025]) + jitter
                for n in (scene.plate, bottom):
                    place(n, scene.centre(n)[:2] + delta, scene.box(n)[0][2] - 0.001)
                injections.append(
                    dict(t=float(d.time - t0), kind="destination_translation", items=[scene.plate, bottom])
                )
            if pending_fault("grasp_miss") and phase == "thumb and index pinch" and skills.human.allowed == {target}:
                place(target, [0.39 + jitter[0], -0.035 + jitter[1]], scene.top(board), flat_rotation(target))
                injections.append(dict(t=float(d.time - t0), kind="target_moved_during_closure", item=target))
            if (
                (pending_fault("carry_drop") or pending_fault("drop_with_cover"))
                and phase == "carry above the destination"
                and target in skills.human.attached
            ):
                side = skills.human.attached[target][0]
                skills.human._detach(target)
                skills.human.body.held[side] = None
                place(target, [0.39 + jitter[0], -0.035 + jitter[1]], scene.top(board), flat_rotation(target))
                injection = dict(t=float(d.time - t0), kind="injected_attachment_loss_and_drop", item=target)
                if pending_fault("drop_with_cover"):
                    cover = "turkey_bowl5_1"
                    place(cover, scene.centre(target)[:2], scene.top(target), flat_rotation(cover))
                    reference = sk.all_bystanders(scene, target)[cover]
                    disturbance_reference[cover] = reference
                    skills.current["info"]["all_bystanders"][cover] = reference
                    injection.update(kind="drop_with_obstruction", blocker=cover)
                injections.append(injection)
            if pending_fault("placement_miss") and phase == "withdraw above the bowls" and not skills.human.attached:
                place(target, [0.39 + jitter[0], -0.035 + jitter[1]], scene.top(board), flat_rotation(target))
                injections.append(dict(t=float(d.time - t0), kind="post_release_displacement", item=target))
            physics(0.01)
            if result is not None:
                break
        if result is not None and not skills.human.attached:
            physics(1.0)
    distance = float(np.linalg.norm(scene.centre(target)[:2] - scene.centre(bottom)[:2]))
    evaluation = engine.task_evaluation(
        task, dict(item=target, on=bottom, role="bottom" if bread_case else None), scope="live"
    )
    disturbed = set((result or {}).get("track", {}).get("knocked", []))
    parked_items = {
        row["item"] for row in (result or {}).get("recovery_events", []) if row["branch"] == "obstruction_parked"
    }
    for name in parked_items:
        disturbance_reference.pop(name, None)
    settled_track = {}
    sk.track_bystanders(scene, disturbance_reference, settled_track)
    disturbed.update(settled_track.get("knocked", []))
    if any(row["kind"] == "destination_translation" for row in injections):
        disturbed -= {bottom, scene.plate}
    if a.case == "held_retry_wait":
        disturbed.discard(bottom)
    report = dict(
        case=a.case,
        seed=a.seed,
        recovery=True,
        passive=a.passive,
        task=task,
        recipe_profile=engine.profile,
        target=target,
        start_error=error,
        runtime_error=runtime_error,
        result=result,
        elapsed_sim_s=float(d.time - t0),
        wall_s=time.monotonic() - wall0,
        success=bool(
            result
            and result.get("ok")
            and evaluation.satisfied is True
            and not skills.human.attached
            and distance < 0.045
        ),
        settled_task_satisfied=evaluation.satisfied,
        unintended_disturbances=sorted(disturbed),
        settled_disturbance_check=settled_track,
        target_error_m=distance,
        held=list(skills.human.attached),
        blocked_reason=skills.human.blocked_reason,
        perturbation_applied=bool(injections)
        or not fault_order
        or setup_case in ("covered", "covered2", "destination_blocked"),
        compound=a.case in COMPOUND_CASES,
        planned_faults=fault_order,
        unreached_faults=fault_order[len(injections) :],
        injections=injections,
        blockers=blockers,
        before=before,
        initial_geometry=initial_geometry,
        initial_pose=initial_pose,
        after={n: scene.centre(n).tolist() for n in before},
        phases=phases,
        history=skills.human.history,
        motion_events=skills.human.log,
        obstruction_contacts=obstruction_contacts,
        recovery_events=(result or {}).get("recovery_events", []),
        recovery_observations=recovery_observations,
        initial_replay=str(a.initial_replay) if a.initial_replay else None,
        scene=str(a.scene) if a.scene else None,
        scene_file=dict(size_bytes=a.scene.stat().st_size, modified_ns=a.scene.stat().st_mtime_ns) if a.scene else None,
        human_base_joints=list(skills.human.base_names),
        model_dimensions=dict(nq=m.nq, nv=m.nv, nu=m.nu, neq=m.neq),
        waist_actuators={
            name: dict(
                kp=float(m.actuator_gainprm[m.actuator(name).id, 0]),
                bias=m.actuator_biasprm[m.actuator(name).id, :3].tolist(),
            )
            for name in ("torso_waist_yaw", "torso_waist_pitch", "torso_waist_roll")
        },
        timestep=float(m.opt.timestep),
        code_sha256=source_hash,
        source_sha256=source_hashes,
        note="v10 scene with explicit test perturbations; robot held fixed; no model calls",
    )
    name = f"{a.case}-{a.seed}-recovery"
    if a.passive:
        name += "-passive"
    report["task_success"] = bool(
        result and result.get("ok") and evaluation.satisfied is True and not skills.human.attached
    )
    report["placement_within_tolerance"] = (evaluation.satisfied is True) if bottle_case else distance < 0.045
    report["success"] = report["task_success"] and report["placement_within_tolerance"] and not disturbed
    report["recording_hz"] = 20 if recording else 0
    record_state(force=True)
    snapshot("final")
    (out / (name + ".json")).write_text(json.dumps(report, indent=2, default=float))
    np.savez_compressed(
        out / (name + "-final.npz"),
        qpos=d.qpos,
        qvel=d.qvel,
        phase_qpos=np.asarray(phase_states),
        replay_time=np.asarray(recorded_times) - t0,
        replay_qpos=np.asarray(recorded_qpos),
    )
    print(
        "RESULT",
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("before", "after", "history", "phases", "recovery_observations")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
