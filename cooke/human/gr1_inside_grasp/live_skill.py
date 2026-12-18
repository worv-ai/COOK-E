"""Live PnP bridge with actor-local replay and shared contact ownership."""

from cooke.human.contact_rules import copy_model
import json
import os
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import time
import signal
import uuid

import mujoco
import numpy as np

from . import enclosure, prep, scene_spec
from cooke.human import contact_rules
from cooke.utils.path_utils import link_or_copy
from .trace import physics_record, save, sha


def accepted_goal(requested, result, *, allow_yaw=False):
    """Accept an upstream goal variant only within the caller's task tolerance.

    Flat recipe placement can allow yaw, while toaster insertion and generic
    exact-pose requests retain the requested orientation.
    """
    requested = np.array(requested, dtype=float, copy=True)
    selected = np.array(result.get("metrics", {}).get("goal_pose", requested), dtype=float, copy=True)
    for pose in (requested, selected):
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Original PnP returned an invalid goal")
        norm = float(np.linalg.norm(pose[3:]))
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Original PnP returned an invalid goal quaternion")
        pose[3:] /= norm
    if np.linalg.norm(selected[:3] - requested[:3]) > 0.02:
        raise ValueError("Original PnP selected a goal more than 2cm from the request")
    if allow_yaw:
        from scipy.spatial.transform import Rotation

        a = Rotation.from_quat(np.roll(requested[3:], -1)).as_matrix()[:, 2]
        b = Rotation.from_quat(np.roll(selected[3:], -1)).as_matrix()[:, 2]
        angle = np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
    else:
        angle = np.degrees(2 * np.arccos(np.clip(abs(requested[3:] @ selected[3:]), 0, 1)))
    if angle > 1:
        raise ValueError("Original PnP selected an orientation outside the requested goal")
    return selected


def candidate_outcome(engine, task, info, result_dir, result, *, model_path=None):
    """Evaluate the copied trial's final observation with the live task's rules."""
    from cooke.evaluation.placement import POLICY

    result_dir = Path(result_dir)
    final_path = result_dir / "execution_final_state.json"
    environment = result.get("environment_final_state")
    qpos = qvel = observed_time = None
    history = []
    if final_path.is_file():
        final = json.loads(final_path.read_text())
        state = final["state"]
        qpos, observed_time = state["qpos"], state["time"]
        qvel = state.get("qvel")
        environment = final.get("environment")
    if (result_dir / "trace.npz").is_file():
        with np.load(result_dir / "trace.npz", allow_pickle=False) as trace:
            poses, times = trace["qpos"], trace["time"]
            velocities = trace["qvel"] if "qvel" in trace.files else None
            if qpos is None:
                qpos, observed_time = poses[-1].copy(), float(times[-1])
                qvel = velocities[-1].copy() if velocities is not None else None
            if model_path is not None and times[-1] == observed_time and np.array_equal(poses[-1], qpos):
                first = max(0, int(np.searchsorted(times, observed_time - POLICY.settle_window_s, side="right")) - 1)
                indices = [first]
                for index in range(first + 1, len(times)):
                    if times[index] - times[indices[-1]] >= 0.025 - 1e-9:
                        indices.append(index)
                if indices[-1] != len(times) - 1:
                    indices.append(len(times) - 1)
                events_path = result_dir / "trace_events.json"
                changes = (
                    [e for e in json.loads(events_path.read_text()) if "contact_masks" in e or "actor_lock" in e]
                    if events_path.is_file()
                    else []
                )
                cursor, masks, lock = 0, None, None
                for index in indices:
                    while cursor < len(changes) and changes[cursor]["time"] <= times[index]:
                        masks = changes[cursor].get("contact_masks", masks)
                        lock = changes[cursor].get("actor_lock", lock)
                        cursor += 1
                    history.append(
                        dict(
                            qpos=poses[index],
                            time=float(times[index]),
                            qvel=None if velocities is None else velocities[index],
                            contact_masks=masks,
                            actor_lock=lock,
                        )
                    )
    snapshot = (
        None
        if qpos is None
        else engine.candidate_snapshot(
            qpos, observed_time, environment=environment, model_path=model_path, qvel=qvel, history=history
        )
    )
    result["candidate_history"] = dict(
        samples=len(history), span_s=history[-1]["time"] - history[0]["time"] if history else 0.0
    )
    evaluation = engine.task_evaluation(task, info, scope="candidate", snapshot=snapshot)
    result["task_evaluation"] = asdict(evaluation)
    save(result_dir / "task_evaluation.json", result["task_evaluation"])
    return evaluation.satisfied is True


def input_paths():
    root = Path(os.environ.get("COOKE_RUNTIME", Path(__file__).resolve().parents[4] / "runtime"))
    inputs = Path(os.environ.get("GR1_PNP_INPUTS", root / "assets/gr1_pnp/inputs"))
    left = Path(os.environ.get("GR1_PNP_LEFT_INPUTS", root / "assets/gr1_pnp/inputs_u1/objects_left"))
    return inputs, left


def require_inputs(item, bowl_objects=None):
    inputs, left = input_paths()
    bowl = Path(os.environ.get("GR1_PNP_BOWL_INPUTS", inputs.parent / "inputs_t2"))
    bowl_objects = Path(bowl_objects) if bowl_objects else bowl / "pieces_t5"
    if (bowl_objects / item).is_dir():
        for name in ("patch.json", "pinch_pool.json", "seed.json"):
            if not (bowl_objects / item / name).is_file():
                raise ValueError(f"Missing original bowl input: {item}/{name}")
        return inputs, left
    objects = inputs / "objects"
    if not objects.is_dir() or (
        len(list(objects.glob("*/patch.json"))) != 13 and not os.environ.get("GR1_PNP_SINGLE_OBJECT")
    ):
        raise ValueError(f"original 13-object grasp inputs missing: {objects}")
    for base in ((objects / item,) if os.environ.get("GR1_PNP_RIGHT_ONLY") == "1" else (objects / item, left / item)):
        if not (base / "patch.json").is_file() or not (base / "orient").is_dir():
            raise ValueError(f"grasp patch/pool missing: {base}")
    return inputs, left


def save_shared_model(model, compiled, output_root):
    """Retain per-attempt paths while storing identical compiled bytes once."""
    compiled = Path(compiled)
    mujoco.mj_saveModel(model, str(compiled))
    digest = sha(compiled)
    cache = Path(
        os.environ.get("GR1_PNP_COMPILED_MODEL_CACHE", Path(output_root).resolve() / ".compiled-models")
    ).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    shared = cache / (digest + ".mjb")
    try:
        link_or_copy(compiled, shared)
    except FileExistsError:
        if sha(shared) != digest:
            raise RuntimeError(f"Compiled-model cache content mismatch: {shared}")
        replacement = compiled.with_suffix(".link")
        link_or_copy(shared, replacement)
        os.replace(replacement, compiled)
    return digest


def stop_worker(proc):
    """Reap the planner and its descendants, including after a timeout."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_candidate_shards(payload, env, timeout, count, *, candidate_check=None):
    """Run complete physical trials on isolated copies; accept only success."""
    root = Path(payload["attempt_dir"])
    if env.get("GR1_TIMESTEP_MODE") == "descending":
        root.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        stages = []
        modes = ["fixed4ms", "fixed2ms", "fixed1ms", "baseline"]
        for stage in modes:
            mode = "fixed4ms" if stage == "fixed4ms-expanded" else stage
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                break
            stage_env = dict(env, GR1_TIMESTEP_MODE=mode)
            if mode != "baseline" and stage != "fixed4ms-expanded":
                stage_env["GR1_PNP_PREFLIGHT_CAP"] = "2"
            else:
                stage_env.pop("GR1_PNP_PREFLIGHT_CAP", None)
            stage_timeout = min(
                remaining, {"fixed4ms": 150, "fixed2ms": 210, "fixed1ms": 300, "baseline": remaining}[mode]
            )
            begin = time.monotonic()
            save(
                root / "active_stage.json",
                dict(stage=stage, started_at=time.time(), search_started_at=time.time() - (begin - started)),
            )
            try:
                found = run_candidate_shards(
                    dict(payload, attempt_dir=str(root / stage)),
                    stage_env,
                    stage_timeout,
                    count,
                    candidate_check=candidate_check,
                )
                status = "accepted" if found else "rejected"
            except TimeoutError:
                found, status = None, "timeout"
            stages.append(
                dict(
                    mode=mode,
                    stage=stage,
                    status=status,
                    wall_s=time.monotonic() - begin,
                )
            )
            save(root / "timestep_stages.json", dict(stages=stages, wall_s=time.monotonic() - started))
            if found:
                return found
            trials = [
                json.loads(p.read_text())["task"]
                for p in (root / stage).glob("shard-*/runs/live/*/preflight_*/result.json")
            ]
            static_only = bool(trials) and all(
                t.get("reason", "").startswith(("approach_collision:", "ik_unreachable:"))
                and t.get("metrics", {}).get("physics_steps") == 0
                for t in trials
            )
            if stage == "fixed4ms" and status == "rejected" and static_only:
                modes.insert(1, "fixed4ms-expanded")
            elif stage == "fixed4ms-expanded" and status == "rejected" and static_only:
                break
        return None
    root.mkdir(parents=True, exist_ok=False)
    workers, winner = [], None
    started = time.monotonic()
    try:
        for index in range(count):
            folder = root / f"shard-{index:02d}"
            request = root / f"shard-{index:02d}.json"
            save(request, dict(payload, attempt_dir=str(folder)))
            worker_env = dict(
                env,
                GR1_PNP_SHARD_COUNT=str(count),
                GR1_PNP_SHARD_INDEX=str(index),
                GR1_RANK_WORKERS=env.get("GR1_RANK_WORKERS", "1"),
                GR1_SCORE_WORKERS="1",
                GR1_PLACEMENT_WORKERS="1",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            resident = None
            if env.get("GR1_RESIDENT_WORKERS") == "1":
                from .resident_worker import acquire

                resident = acquire(dict(payload, attempt_dir=str(folder)), worker_env, folder, index)
                proc, log = resident["proc"], resident["log"]
            else:
                log = (root / f"shard-{index:02d}.log").open("w")
                try:
                    proc = subprocess.Popen(
                        [
                            env.get("GR1_PNP_PYTHON", sys.executable),
                            "-m",
                            "cooke.human.gr1_inside_grasp.live_worker",
                            str(request),
                        ],
                        env=worker_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except BaseException:
                    log.close()
                    raise
            workers.append(dict(proc=proc, log=log, folder=folder, status="running", index=index, resident=resident))
        while any(w["status"] == "running" for w in workers):
            for w in workers:
                if w["status"] != "running":
                    continue
                if w["resident"]:
                    completion = w["resident"]["completion"]
                    if not completion.exists():
                        if w["proc"].poll() is not None:
                            w["status"] = "error"
                        continue
                    returncode = json.loads(completion.read_text())["returncode"]
                else:
                    returncode = w["proc"].poll()
                    if returncode is None:
                        continue
                result_dir = w["folder"] / "runs/live" / payload["case"]["id"]
                path = result_dir / "result.json"
                w["status"] = "error"
                if returncode != 0 or not path.is_file():
                    continue
                result = json.loads(path.read_text())
                w["status"] = "rejected"
                if not (result.get("assisted_success") and result.get("inside_success")):
                    continue
                if payload["case"].get("execute_after_validation"):
                    final_path = result_dir / "execution_final_state.json"
                    if not final_path.is_file():
                        w["status"] = "error"
                        continue
                    final = json.loads(final_path.read_text())
                    if not (
                        final.get("success")
                        and (result.get("live_runs") == 1 or result.get("confirmed_execution_reused"))
                    ):
                        continue
                if candidate_check is not None and not candidate_check(result_dir, result):
                    continue
                w["status"] = "accepted"
                winner = w["index"]
                return result_dir, result
            if time.monotonic() - started >= timeout:
                raise TimeoutError(f"Candidate shards exceeded {timeout}s: {root}")
            time.sleep(0.1)
        if all(w["status"] == "error" for w in workers):
            raise RuntimeError(f"All candidate workers crashed: {root}")
        return None
    finally:
        for w in workers:
            if w["resident"]:
                from .resident_worker import release

                release(w["resident"], keep=w["status"] in ("accepted", "rejected"))
                if w["status"] == "running":
                    w["status"] = "cancelled"
                continue
            if w["status"] == "running":
                w["status"] = "cancelled"
            try:
                os.killpg(w["proc"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for w in workers:
            if w["resident"]:
                continue
            stop_worker(w["proc"])
            w["log"].close()
        save(
            root / "shards.json",
            dict(
                winner=winner,
                wall_s=time.monotonic() - started,
                workers=[
                    dict(
                        index=w["index"],
                        status=w["status"],
                        returncode=w["proc"].returncode,
                        pid=w["proc"].pid,
                        reused=bool(w["resident"] and w["resident"]["reused"]),
                    )
                    for w in workers
                ],
            ),
        )


def plan_live(
    model,
    data,
    item,
    goal_pose,
    scenario,
    output_root,
    *,
    support_geom=None,
    support_body=None,
    support_bodies=None,
    environment_state=None,
    execute_after_validation=False,
    allow_goal_yaw=False,
    match_rotation=True,
    collateral_limits=None,
    selection_success_limit=1,
    shared_world=False,
    contact_policy=None,
    actor_id=None,
    candidate_check=None,
    search_timeout_s=None,
):
    """Blocking freeze-mode planning; the live data is read, never stepped."""
    started = time.monotonic()
    if not match_rotation and (candidate_check is None or not (support_body or support_geom)):
        raise ValueError("Supported recipe placement requires support and a task evaluator")
    budget = 700 * max(1.0, 0.002 / float(model.opt.timestep)) if search_timeout_s is None else search_timeout_s
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not np.isfinite(budget) or budget <= 0:
        raise ValueError("search_timeout_s must be a positive finite number")
    deadline = started + budget
    if type(selection_success_limit) is not int or selection_success_limit < 1:
        raise ValueError("selection_success_limit must be a positive integer")
    goal_pose = np.asarray(goal_pose, dtype=float)
    if (
        goal_pose.shape != (7,)
        or not np.isfinite(goal_pose).all()
        or not np.isclose(np.linalg.norm(goal_pose[3:]), 1, atol=1e-4)
    ):
        raise ValueError("Goal must be finite xyz + normalized wxyz quaternion")
    inputs, left = input_paths()
    bowl = Path(os.environ.get("GR1_PNP_BOWL_INPUTS", inputs.parent / "inputs_t2"))
    instance_inputs = None
    if not (bowl / "pieces_t5" / item).is_dir() and not (inputs / "objects" / item / "patch.json").is_file():
        from .instance_inputs import derive_bowl_inputs

        instance_inputs = derive_bowl_inputs(
            model, data, item, bowl / "pieces_t5", Path(output_root) / "instance_inputs"
        )
    inputs, left = require_inputs(item, instance_inputs)
    if shared_world and (contact_policy is None or execute_after_validation):
        raise ValueError("Shared PnP requires host-owned contacts and actor-only replay")
    if not shared_world and any((model.body(i).name or "").startswith("other__") for i in range(model.nbody)):
        raise ValueError("Two-human PnP replay not yet validated; do not reuse single-human contact masks")
    from cooke.kitchen.scene_layout import resolve_scenario, use_layout
    from cooke.kitchen.kitchen_scene import load_config

    name, layout = resolve_scenario(str(scenario))
    use_layout(name, layout)
    spec = scene_spec.derive(model, data, load_config(name))
    spec.kitchen_robot_joint_prefixes = ()
    spec_json = spec.to_json()
    folder = Path(output_root).resolve() / ("pnp-" + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True)
    compiled = folder / "scene.mjb"
    planning_model = model
    if shared_world:
        planning_model = copy_model(model)
        planning_model.geom_contype[:] = contact_policy.baseline[0]
        planning_model.geom_conaffinity[:] = contact_policy.baseline[1]
    compiled_digest = save_shared_model(planning_model, compiled, output_root)
    if candidate_check is not None:
        evaluate = candidate_check
        candidate_check = lambda result_dir, result: evaluate(result_dir, result, model_path=str(compiled))
    bowl = Path(os.environ.get("GR1_PNP_BOWL_INPUTS", inputs.parent / "inputs_t2"))
    split = "bowl" if instance_inputs or (bowl / "pieces_t5" / item).is_dir() else "screen"
    case = dict(
        id=f"{item}-live-00",
        object_name=item,
        split=split,
        initial_state=prep.state(data, model),
        host_physics=physics_record(model),
        goal=dict(
            object_name=item,
            pose=list(map(float, goal_pose)),
            hand="auto",
            support_geom=support_geom,
            support_body=support_body,
            support_bodies=support_bodies,
            match_rotation=match_rotation,
        ),
        preparation=dict(goal_kind="live"),
        environment_state=environment_state,
        record_physics_steps=True,
        execute_after_validation=execute_after_validation,
        reuse_confirmed_execution=bool(
            execute_after_validation and os.environ.get("GR1_REUSE_CONFIRMED_EXECUTION") == "1"
        ),
        allow_goal_yaw=allow_goal_yaw,
        collateral_limits=collateral_limits,
        contact_rules=contact_rules.describe(),
        selection_success_limit=selection_success_limit,
    )
    if shared_world:
        frozen_qadr, frozen_dadr = [], []
        for j in range(model.njnt):
            name = model.joint(j).name or ""
            if not name.startswith(("other__", "panda_", "yam_")):
                continue
            kind = int(model.jnt_type[j])
            nq = 7 if kind == int(mujoco.mjtJoint.mjJNT_FREE) else 4 if kind == int(mujoco.mjtJoint.mjJNT_BALL) else 1
            nv = 6 if nq == 7 else 3 if nq == 4 else 1
            frozen_qadr.extend(range(int(model.jnt_qposadr[j]), int(model.jnt_qposadr[j]) + nq))
            frozen_dadr.extend(range(int(model.jnt_dofadr[j]), int(model.jnt_dofadr[j]) + nv))
        for owner, human in contact_policy.humans:
            if owner == actor_id:
                continue
            for label in human.attached:
                if label == item:
                    raise RuntimeError(f"PnP target {item} is held by another actor")
                qadr, dadr = human.free[label]
                frozen_qadr.extend(range(qadr, qadr + 7))
                frozen_dadr.extend(range(dadr, dadr + 6))
        case["frozen_actor_state"] = dict(qadr=frozen_qadr, dadr=frozen_dadr, qpos=data.qpos[frozen_qadr].tolist())
        rot = data.xmat[model.body("base").id].reshape(3, 3)
        case["actor_heading_deg"] = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    manifest = dict(
        cases=[case],
        compiled_model=str(compiled),
        compiled_model_sha256=compiled_digest,
        scenario=str(Path(scenario).resolve()),
        scene_spec_sha256=spec_json["sha256"],
        search_budget_s=budget,
    )
    env = dict(os.environ, GR1_PNP_INPUTS=str(inputs), GR1_PNP_LEFT_INPUTS=str(left), GR1_PNP_BOWL_INPUTS=str(bowl))
    env.pop("GR1_PNP_INSTANCE_INPUTS", None)
    if instance_inputs:
        env["GR1_PNP_INSTANCE_INPUTS"] = str(instance_inputs.resolve())
    env.pop("GR1_PNP_ARM_FALLBACK", None)
    env.pop("GR1_PNP_WRIST_OPEN", None)
    attempts = []
    tiers = [("capped", {})]
    if split != "bowl":
        tiers.append(("wrist_open", {"GR1_PNP_WRIST_OPEN": "1"}))
    tiers.append(("arm_fallback", {"GR1_PNP_ARM_FALLBACK": "1"}))
    setup_wall = time.monotonic() - started
    status, error = "searching", None
    try:
        for label, flags in tiers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            attempt = folder / label
            request = folder / f"{label}.json"
            payload = dict(attempt_dir=str(attempt), case=case, manifest=manifest, scene_spec=spec_json)
            save(request, payload)
            shard_count = int(env.get("GR1_PNP_SHARDS", "1"))
            if shard_count < 1:
                raise ValueError("GR1_PNP_SHARDS must be positive")
            worker_env = dict(env, **flags)
            if env.get("GR1_PNP_PYTHONPATH"):
                worker_env["PYTHONPATH"] = env["GR1_PNP_PYTHONPATH"]
            begin = time.monotonic()
            remaining = max(0.0, deadline - begin)
            row = dict(tier=label, budget_s=remaining, status="running", wall_s=0.0)
            attempts.append(row)
            save(folder / "attempts.json", attempts)
            try:
                if remaining <= 0:
                    raise TimeoutError("PnP search budget exhausted before worker launch")
                if shard_count > 1:
                    found = run_candidate_shards(
                        payload, worker_env, remaining, shard_count, candidate_check=candidate_check
                    )
                    summary = "timestep_stages.json" if env.get("GR1_TIMESTEP_MODE") == "descending" else "shards.json"
                    row["shard_summary"] = str(attempt / summary)
                    row["status"] = "accepted" if found else ("timeout" if time.monotonic() >= deadline else "rejected")
                    if found is not None:
                        status = "accepted"
                        return found
                    continue
                with (folder / f"{label}.log").open("w") as log:
                    proc = subprocess.Popen(
                        [
                            env.get("GR1_PNP_PYTHON", sys.executable),
                            "-m",
                            "cooke.human.gr1_inside_grasp.live_worker",
                            str(request),
                        ],
                        env=worker_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        proc.wait(timeout=max(0.0, deadline - time.monotonic()))
                    finally:
                        stop_worker(proc)
                result_dir = attempt / "runs/live" / case["id"]
                result_file = result_dir / "result.json"
                if proc.returncode or not result_file.exists():
                    raise RuntimeError(f"Original PnP runner failed; inspect {folder / (label + '.log')}")
                result = json.loads(result_file.read_text())
                row.update(result=result, status="rejected")
                if execute_after_validation and (
                    result.get("live_runs") == 1 or result.get("confirmed_execution_reused")
                ):
                    if not (result_dir / "execution_final_state.json").is_file():
                        raise RuntimeError(f"Actual execution lacks continuation state: {result_dir}")
                    if candidate_check is not None:
                        candidate_check(result_dir, result)
                    status = row["status"] = "executed"
                    return result_dir, result
                if result.get("assisted_success") and result.get("inside_success"):
                    if candidate_check is not None and not candidate_check(result_dir, result):
                        continue
                    status = row["status"] = "accepted"
                    return result_dir, result
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                row["status"] = "timeout"
                status = "budget_exhausted"
                raise RuntimeError(f"Original PnP search budget exhausted ({budget:g}s); results: {folder}") from exc
            except Exception:
                if row["status"] == "running":
                    row["status"] = "error"
                raise
            finally:
                row["wall_s"] = time.monotonic() - begin
                save(folder / "attempts.json", attempts)
        status = "budget_exhausted" if time.monotonic() >= deadline else "candidates_exhausted"
        raise RuntimeError(f"Original PnP search {status}; results: {folder}")
    except Exception as exc:
        error = str(exc)
        if status == "searching":
            status = "error"
        raise
    finally:
        save(
            folder / "search.json",
            dict(
                status=status,
                budget_s=budget,
                setup_wall_s=setup_wall,
                wall_s=time.monotonic() - started,
                error=error,
                attempts=attempts,
            ),
        )


def sync_human_after_motion(h, *, state="done", reason="original PnP completed"):
    h.hold_base = h.data.qpos[h.base_adr].copy()
    h.target = np.asarray([h.data.qpos[h.model.jnt_qposadr[h.model.joint(n).id]] for n in h.body.names])
    if hasattr(h.body, "ik"):
        h.body.ik.d.qpos[h.body.qadr] = h.target
        mujoco.mj_kinematics(h.body.ik.m, h.body.ik.d)
        if h.natural is not None:
            base = h.model.body("base").id
            point = h.frame.point(h.data.xpos[base])
            rot = h.frame.rotation(h.data.xmat[base].reshape(3, 3))
            h.natural.set_stance(
                [point[0], point[1], np.arctan2(rot[1, 0], rot[0, 0]), point[2]],
                pitch=np.arctan2(-rot[2, 0], np.hypot(rot[0, 0], rot[1, 0])),
            )
            h.natural.sync_support(final=True)
        h.state, h.phase_name = state, reason


class ExecutedTransition:
    """Observe an already executed worker transition; NEVER step host physics.

    This is display/scoring of the authoritative original-controller rollout,
    not action replay. Its final full integration state continues the world.
    Single-human freeze mode only; no concurrent actor can intervene mid-step.
    """

    external_physics = True

    def __init__(self, human, item, result_dir, result, fixtures):
        self.human, self.item, self.result, self.fixtures = human, item, result, fixtures
        self.side = result["hand"]
        folder = Path(result_dir)
        self.final = json.loads((folder / "execution_final_state.json").read_text())
        actual = result.get("live_runs") == 1 and self.final["source"] == "executed_original_controller"
        confirmed = (
            result.get("confirmed_execution_reused")
            and result.get("live_replay") == "committed_no_sleep_confirmation_run"
            and self.final["source"] == "confirmed_original_controller"
            and result.get("task_success")
            and result.get("inside_success")
            and self.final.get("success")
        )
        if not (actual or confirmed):
            raise ValueError("Only executed or validated no-sleep controller transitions can be consumed")
        if abs(human.data.time - self.final["initial_time"]) > 1e-9:
            raise ValueError("Host time changed while worker executed")
        with np.load(folder / "trace.npz", allow_pickle=False) as trace:
            self.qpos, self.qvel = trace["qpos"].copy(), trace["qvel"].copy()
            self.times, self.phases = trace["time"].copy(), trace["phase"].astype(str)
        self.events = json.loads((folder / "trace_events.json").read_text())
        self.event_index = 0
        self.index = 0
        self.attached = False

    def restore(self):
        pass

    def update(self, hold, dt):
        from .trace import load_state
        from cooke.kitchen.fixture_functions import restore_motion_environment

        h = self.human
        end = float(self.final["state"]["time"])
        t = min(float(h.data.time) + dt, end)
        self.index = min(
            len(self.times) - 1, max(self.index + 1, int(np.searchsorted(self.times, t, side="right") - 1))
        )
        done = t >= end - 1e-9
        if done:
            load_state(h.model, h.data, self.final["state"])
        else:
            h.data.qpos[:] = self.qpos[self.index]
            h.data.qvel[:] = self.qvel[self.index]
            h.data.time = float(self.times[self.index])
            mujoco.mj_forward(h.model, h.data)
        while self.event_index < len(self.events) and self.events[self.event_index]["time"] <= h.data.time + 1e-9:
            state = self.events[self.event_index].get("environment_state")
            if state is not None:
                restore_motion_environment(self.fixtures, state)
            self.event_index += 1
        phase = self.phases[self.index]
        held = phase in ("close", "lift", "transport", "lower", "hold") and not done
        if held and not self.attached:
            h.validate_attachment_access(self.side, self.item)
            h._bind_attachment(self.side, self.item, manage_contacts=False)
            self.attached = True
        elif not held and self.attached:
            h.attached.pop(self.item, None)
            self.attached = False
        h.phase_name = "original execution: " + phase
        if done:
            if self.final.get("environment") is not None:
                restore_motion_environment(self.fixtures, self.final["environment"])
            sync_human_after_motion(h)
        return done


class Replay:
    """Replay actor joints/base, using existing hand-relative kinematic carry.

    Object and fixture qpos are never copied out of the source trace.
    """

    def __init__(
        self,
        human,
        item,
        result_dir,
        result,
        *,
        contact_policy=None,
        actor_id=None,
        execution_time=None,
        support_bodies=(),
    ):
        self.human, self.item = human, item
        self.result = result
        if result.get("contact_rules") != contact_rules.describe():
            raise ValueError("PnP search and replay contact settings differ")
        self.side = result["hand"]
        inputs = result["frozen_inputs"]
        prefix = "left_" if self.side == "l" else ""
        self.patch = json.loads(Path(inputs[prefix + "patch_file"]).read_text())
        if (
            self.patch.get("hand") != self.side
            or self.patch.get("object_name") != item
            or self.patch.get("sha256") != inputs[prefix + "patch_sha256"]
        ):
            raise ValueError("PnP replay grasp patch does not match the selected hand/object")
        with np.load(Path(result_dir) / "trace.npz", allow_pickle=False) as trace:
            self.qpos = trace["qpos"].copy()
            self.time = trace["time"].copy()
            self.phase = trace["phase"].copy()
        origin_time = float(self.time[0])
        events_path = Path(result_dir) / "trace_events.json"
        self.mask_events = []
        self.lock_events = []
        self.target_times = self.target_positions = self.target_quaternions = None
        if events_path.exists():
            trace_events = json.loads(events_path.read_text())
            locks = [e for e in trace_events if "actor_lock" in e]
            if locks:
                from cooke.human.gr1_mobile_base import pelvis_lock

                lock = pelvis_lock(human.model)
                if lock is None:
                    raise ValueError("PnP trace requires a missing actor pelvis lock")
                expected_name = human.model.equality(lock).name
                for event in locks:
                    record = event["actor_lock"]
                    time_s = float(event["time"]) - origin_time
                    if record.get("name") != expected_name or type(record.get("active")) is not bool:
                        raise ValueError("PnP trace contains an invalid or foreign actor lock")
                    if not np.isfinite(time_s) or time_s < 0 or (self.lock_events and time_s < self.lock_events[-1][0]):
                        raise ValueError("PnP actor lock events are not ordered")
                    self.lock_events.append((time_s, lock, record["active"]))
                if self.lock_events[0][0] != 0:
                    raise ValueError("PnP trace is missing the initial actor lock state")
            self.mask_events = [
                (float(e["time"]) - origin_time, np.asarray(e["contact_masks"], int))
                for e in trace_events
                if "contact_masks" in e
            ]
            targets = [e for e in trace_events if "target_pose" in e]
            if targets:
                self.target_times = np.asarray([float(e["time"]) - origin_time for e in targets])
                self.target_positions = np.asarray([e["target_pose"][:3] for e in targets])
                self.target_quaternions = np.asarray([e["target_pose"][3:] for e in targets])
        self.time -= self.time[0]
        if len(self.time) < 2 or np.any(np.diff(self.time) <= 0):
            raise ValueError("PnP trace timestamps must be strictly increasing")
        close = np.flatnonzero(self.phase == "close")
        release = np.flatnonzero(np.char.startswith(self.phase.astype(str), "release"))
        if not len(close) or not len(release) or close[-1] >= release[0]:
            raise ValueError("PnP trace lacks ordered grasp-close/release phases")
        self.attach_t, self.release_t = self.time[close[0]], self.time[release[0]]
        extra_fingers = [
            human.model.joint(j).name
            for j in range(human.model.njnt)
            if (human.model.joint(j).name or "").startswith(("rh_", "lh_"))
            and "J" in human.model.joint(j).name
            and human.model.joint(j).name not in human.body.names
        ]
        self.names = list(human.body.names) + extra_fingers + list(human.base_names)
        self.adr = np.array([human.model.jnt_qposadr[human.model.joint(n).id] for n in self.names])
        self.dadr = np.array([human.model.jnt_dofadr[human.model.joint(n).id] for n in self.names])
        self.slide_joints = np.array(
            [human.model.jnt_type[human.model.joint(n).id] == mujoco.mjtJoint.mjJNT_SLIDE for n in self.names]
        )
        self.current_q = None
        self.raw_tracking = {}
        self.expected = human.origin(item).copy()
        self.expected_quat = human.data.xquat[human.body_id[item]].copy()
        self.started = float(human.data.time if execution_time is None else execution_time)
        self.attached = self.released = False
        self.contact_policy, self.actor_id = contact_policy, actor_id
        self.owner = (actor_id, "pnp")
        self.mask_index = 0
        self.target_masked = False
        self.paused = False
        self.finished = False
        self.supports = []
        for name in support_bodies or ():
            body = human.model.body(name).id
            self.supports.append((body, human.data.xpos[body].copy(), human.data.xquat[body].copy()))
        if contact_policy is None:
            raise ValueError("PnP replay requires the host ContactPolicy")
        self._set_contacts(False)

    def restore(self):
        self.contact_policy.release(self.owner)
        self.contact_policy.allow(self.owner, set())
        if self.item not in self.human.attached:
            self.contact_policy.release_item(self.actor_id, self.item)

    def _set_contacts(self, target_masked):
        h = self.human
        pairs = {(int(hand), int(g)) for hand in h.hand_geoms[self.side] for g in h.item_geoms[self.item]}
        self.contact_policy.allow(self.owner, pairs)
        self.contact_policy.set_pairs(self.owner, pairs if target_masked else set())

    def _attach(self):
        """Check the live finger/object geometry using the planner's frozen part."""
        h = self.human
        h.validate_attachment_access(self.side, self.item)
        metrics = enclosure.score_state(h.model, h.data, self.patch)
        self.result["replay_attach_metrics"] = metrics
        if not metrics["pass"]:
            raise RuntimeError(f"PnP live grasp rejected: {metrics.get('reason', 'enclosure failed')}; re-plan")
        h._bind_attachment(self.side, self.item, manage_contacts=False)

    def sample(self, execution_time):
        """Read a candidate without changing physics, contacts or event cursors."""
        t = max(0.0, float(execution_time) - self.started)
        q = np.array([np.interp(t, self.time, self.qpos[:, a]) for a in self.adr])
        index = self.mask_index
        while index < len(self.mask_events) and self.mask_events[index][0] <= t:
            index += 1
        lock_index = np.searchsorted([e[0] for e in self.lock_events], t, side="right") - 1
        lock_state = self.lock_events[lock_index][1:] if lock_index >= 0 else None
        return dict(t=t, q=q, mask_index=index, actor_lock=lock_state)

    def preview(self, execution_time):
        return dict(zip(self.names, map(float, self.sample(execution_time)["q"])))

    @staticmethod
    def _angle(a, b):
        return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(a, b)), 0.0, 1.0))))

    def _check_world(self, t):
        h = self.human
        for body, xyz, quat in self.supports:
            if np.linalg.norm(h.data.xpos[body] - xyz) > 0.02 or self._angle(h.data.xquat[body], quat) > 15:
                raise RuntimeError("PnP support moved; hold and plan from the live state before release")
        if self.attached or self.released:
            return
        expected, quat = self.expected, self.expected_quat
        if self.target_times is not None:
            expected = np.array([np.interp(t, self.target_times, self.target_positions[:, axis]) for axis in range(3)])
            k = min(len(self.target_times) - 1, max(0, int(np.searchsorted(self.target_times, t, side="right") - 1)))
            quat = self.target_quaternions[k]
        if (
            np.linalg.norm(h.origin(self.item) - expected) > 0.02
            or self._angle(h.data.xquat[h.body_id[self.item]], quat) > 15
        ):
            raise RuntimeError("PnP target pose deviated before attach; re-plan from the live state")

    def hold(self, hold, *, pause_target=None):
        """Hold or follow a checked withdrawal without advancing replay events.

        The shared-space scheduler validates pause_target before supplying it.
        Only this replay's joints can change; the task clock remains frozen.
        """
        if self.current_q is None:
            self.current_q = self.human.data.qpos[self.adr].copy()
        q = self.current_q
        if pause_target is not None:
            if set(pause_target) - set(self.names):
                raise ValueError("PnP withdrawal target contains foreign joints")
            q = np.array([pause_target.get(name, v) for name, v in zip(self.names, q)], dtype=float)
            if not np.isfinite(q).all():
                raise ValueError("PnP withdrawal target must be finite")
        self.paused = True
        self._apply(q, hold)

    def _apply(self, q, hold):
        h = self.human
        h.data.qpos[self.adr] = q
        h.data.qvel[self.dadr] = 0.0
        self.current_q = q.copy()
        mujoco.mj_kinematics(h.model, h.data)
        hold.update(zip(self.names, map(float, q)))
        h._carry()

    def commit(self, sample, hold):
        h, t, q = self.human, sample["t"], sample["q"]
        self._check_world(t)
        if self.paused and self.current_q is not None:
            tolerance = np.array(
                [
                    0.02 if h.model.jnt_type[h.model.joint(n).id] == mujoco.mjtJoint.mjJNT_SLIDE else 0.1
                    for n in self.names
                ]
            )
            if np.any(np.abs(h.data.qpos[self.adr] - q) > tolerance):
                raise RuntimeError("PnP resume pose changed; a new validated connection is required")
        self.paused = False
        for _, masks in self.mask_events[self.mask_index : sample["mask_index"]]:
            if masks.shape != (h.model.ngeom, 2):
                raise RuntimeError("PnP contact trace belongs to a different model")
            hand = int(h.hand_geoms[self.side][0])
            target = int(h.item_geoms[self.item][0])
            self.target_masked = not bool(masks[hand, 0] & masks[target, 1] or masks[target, 0] & masks[hand, 1])
            self._set_contacts(self.target_masked)
        self.mask_index = sample["mask_index"]
        if sample.get("actor_lock") is not None:
            lock, active = sample["actor_lock"]
            h.data.eq_active[lock] = active
        self._apply(q, hold)
        mujoco.mj_forward(h.model, h.data)
        if not self.attached and not self.released and t >= self.attach_t:
            if self.contact_policy is not None:
                self.contact_policy.claim(self.actor_id, self.item)
            try:
                self._attach()
            except RuntimeError:
                if self.contact_policy is not None:
                    self.contact_policy.release_item(self.actor_id, self.item)
                raise
            self.attached = True
        h._carry()
        if not self.released and t >= self.release_t:
            self._check_world(t)
            h.validate_release(self.item)
            h._detach(self.item)
            self.released, self.attached = True, False
            if self.contact_policy is not None:
                self.contact_policy.release_item(self.actor_id, self.item)
        if t >= self.time[-1]:
            sync_human_after_motion(h)
            self.restore()
            self.finished = True
            return True
        return False

    def update(self, hold, *, execution_time=None, paused=False):
        if paused:
            self.hold(hold)
            return False
        try:
            return self.commit(self.sample(self.human.data.time if execution_time is None else execution_time), hold)
        except RuntimeError:
            self.restore()
            raise

    def abort(self, reason):
        """Preserve a real held object and discard only this replay's policy."""
        h = self.human
        self.restore()
        if self.item in h.attached and self.contact_policy is not None:
            self.contact_policy.set_pairs(
                self.owner,
                {(int(hand), int(target)) for hand in h.hand_geoms[self.side] for target in h.item_geoms[self.item]},
            )
        sync_human_after_motion(h, state="blocked_holding" if h.attached else "blocked", reason=reason)
        h.blocked_reason = reason
        self.current_q = h.data.qpos[self.adr].copy()
        self.paused = True

    def after_physics(self):
        """Match original assisted stepping; free objects still use physics.

        The original executor enforces the actor and hand-relative held object
        both before and after each physics step. Call update before that step.
        """
        h = self.human
        if self.current_q is None:
            return
        mujoco.mj_kinematics(h.model, h.data)
        error = np.abs(h.data.qpos[self.adr] - self.current_q)
        tolerance = np.where(self.slide_joints, 0.02, 0.1)
        previous = self.raw_tracking
        sample = dict(
            world_time=float(h.data.time),
            samples=int(previous.get("samples", 0)) + 1,
            paused=bool(self.paused),
            slide_error_m=float(np.max(error[self.slide_joints], initial=0.0)),
            hinge_error_rad=float(np.max(error[~self.slide_joints], initial=0.0)),
            max_resume_tolerance_ratio=float(np.max(error / tolerance, initial=0.0)),
            joint_tolerance_exceeded=bool(np.any(error > tolerance)),
        )
        if self.item in h.attached:
            side, relative, rotation = h.attached[self.item]
            hand = h.hand_body[side]
            hand_rotation = h.data.xmat[hand].reshape(3, 3)
            expected = h.data.xpos[hand] + hand_rotation @ relative
            adr = h.free[self.item][0]
            expected_quat = np.empty(4)
            mujoco.mju_mat2Quat(expected_quat, (hand_rotation @ rotation).ravel())
            sample.update(
                held_position_error_m=float(np.linalg.norm(h.data.qpos[adr : adr + 3] - expected)),
                held_rotation_error_deg=self._angle(h.data.qpos[adr + 3 : adr + 7], expected_quat),
            )
            sample["held_target_tolerance_exceeded"] = sample["held_position_error_m"] > 0.02
        for key in (
            "slide_error_m",
            "hinge_error_rad",
            "max_resume_tolerance_ratio",
            "held_position_error_m",
            "held_rotation_error_deg",
        ):
            sample["peak_" + key] = max(float(previous.get("peak_" + key, 0.0)), float(sample.get(key, 0.0)))
        self.raw_tracking = sample
        h.data.qpos[self.adr] = self.current_q
        h.data.qvel[self.dadr] = 0.0
        mujoco.mj_kinematics(h.model, h.data)
        h._carry()
        mujoco.mj_forward(h.model, h.data)
