"""``check-robot``: is a robot adapter ready for ``evaluate``? Interface checks, then one short public-seed episode.

    python scripts/run/cooke_submission.py check-robot robots/<name>/robot.yaml --out OUT [--task sandwich]

1. ``robot.yaml``: a valid adapter file (robot_spec.py).
2. The interface, without the simulator:
   - ``vla``: ``GET /health`` answers JSON naming the robot's ``profile`` as its ``backend``; ``POST /act`` with a
     sample observation (three 360x640 RGB images, a 14-number state, an instruction) answers an ``.npz`` (read
     without pickle) with ``actions`` [N, 14] finite and ``infer_s``; three calls, timed.
   - ``agent`` endpoint: ``POST {endpoint}/chat/completions`` with our act tool answers exactly one call of it whose
     arguments satisfy the tool's schema.
   - ``agent`` on OpenRouter: the model id is listed by OpenRouter's public model list and takes tools (no paid
     call; skip with ``--offline``).
3. One episode on the task's first public seed in ``latency-free-comm-off`` through ``campaign_run --robot-file``, with
   the free stand-in person (``--person qwen`` uses the evaluation's person: paid). An agent on OpenRouter is paid
   for its own calls; ``--no-episode`` skips the episode.
"""

from __future__ import annotations

from contextlib import ExitStack
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from cooke.submission import robot_spec
from cooke.submission.common import repo_root, utc_now, write_json

MAX_REPLY = 64 << 20
STATE_DIM = 14
OPENROUTER_MODELS = "https://openrouter.ai/api/v1/models"


def validate(value, schema, path="$") -> list[str]:
    """Problems of ``value`` against a JSON schema (the subset of our tools: type, enum, const, properties, required,
    additionalProperties false, items, minimum/maximum, minItems/maxItems, maxLength)."""
    if not isinstance(schema, dict):
        return []
    if "const" in schema and value != schema["const"]:
        return [f"{path}: must be {schema['const']!r}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path}: {value!r} is not one of {schema['enum']}"]
    kinds = schema.get("type")
    kinds = kinds if isinstance(kinds, list) else [kinds] if kinds else []
    names = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if kinds:
        ok = False
        for k in kinds:
            if k in ("number", "integer"):
                ok |= (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and (k == "number" or float(value).is_integer())
                )
            elif k in names:
                ok |= isinstance(value, names[k])
        if not ok:
            return [f"{path}: {type(value).__name__} is not {kinds}"]
    problems = []
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value:
                problems.append(f"{path}.{key}: required")
        if schema.get("additionalProperties") is False:
            problems += [f"{path}.{k}: not allowed" for k in value if k not in props]
        for key, item in value.items():
            if key in props:
                problems += validate(item, props[key], f"{path}.{key}")
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            problems.append(f"{path}: {len(value)} items")
        problems += [p for i, v in enumerate(value) for p in validate(v, schema.get("items", {}), f"{path}[{i}]")]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"] or "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{path}: {value} out of range")
    elif isinstance(value, str) and len(value) > schema.get("maxLength", len(value)):
        problems.append(f"{path}: longer than {schema['maxLength']}")
    return problems


def _get_json(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return json.loads(reply.read(MAX_REPLY))


def check_vla(spec: dict, calls: int = 3) -> tuple[list[str], dict]:
    import numpy as np

    url = spec["vla"]["endpoint"]
    problems, info = [], {}
    try:
        health = _get_json(url.rsplit("/", 1)[0] + "/health")
        info["health"] = health
        backend = str(health.get("backend") or ("molmoact2" if health.get("norm_tag") == "yam_dual_molmoact2" else ""))
        if backend != spec["vla"]["profile"]:
            problems.append(f"GET /health: backend {backend!r}, the robot's profile is {spec['vla']['profile']!r}")
    except Exception as error:
        problems.append(f"GET /health: {type(error).__name__}: {error}")
    rng = np.random.default_rng(0)
    timings = []
    for k in range(calls):
        buffer = io.BytesIO()
        np.savez(
            buffer,
            top=rng.integers(0, 255, (360, 640, 3), dtype=np.uint8),
            left=rng.integers(0, 255, (360, 640, 3), dtype=np.uint8),
            right=rng.integers(0, 255, (360, 640, 3), dtype=np.uint8),
            state=np.zeros(STATE_DIM, np.float32),
            task=np.frombuffer(b"pick up the cup and put it on the plate", np.uint8),
        )
        request = urllib.request.Request(
            url, data=buffer.getvalue(), headers={"Content-Type": "application/octet-stream"}
        )
        try:
            started = time.perf_counter()
            with urllib.request.urlopen(request, timeout=float(spec["vla"].get("timeout_s", 120))) as reply:
                body = reply.read(MAX_REPLY + 1)
            wall = time.perf_counter() - started
            if len(body) > MAX_REPLY:
                raise ValueError("reply over 64 MiB")
            with np.load(io.BytesIO(body), allow_pickle=False) as z:
                if "actions" not in z.files or "infer_s" not in z.files:
                    raise ValueError(f"reply keys {z.files}, need actions and infer_s")
                actions = np.asarray(z["actions"])
                infer = float(np.asarray(z["infer_s"]).reshape(-1)[0])
            if actions.ndim != 2 or actions.shape[1] < STATE_DIM or not 1 <= actions.shape[0] <= 1000:
                raise ValueError(f"actions shape {actions.shape}, need [N, 14] with 1 <= N <= 1000")
            if not np.all(np.isfinite(actions[:, :STATE_DIM].astype(np.float64))):
                raise ValueError("actions are not all finite")
            timings.append(
                dict(call=k + 1, round_trip_s=round(wall, 4), infer_s=round(infer, 4), steps=int(actions.shape[0]))
            )
        except Exception as error:
            problems.append(f"POST /act call {k + 1}: {type(error).__name__}: {error}")
            break
    info["calls"] = timings
    return problems, info


def act_tool() -> dict:
    from cooke.robot import model_robot_eef as me

    limits = me.bounds({"left": [0.0, 0.3, me.TABLE_Z], "right": [0.0, -0.3, me.TABLE_Z]})
    return dict(
        type="function", function=dict(name="act", description=me.ACT_DESCRIPTION, parameters=me.act_schema(limits))
    )


def check_endpoint(spec: dict, environ=None) -> tuple[list[str], dict]:
    environ = os.environ if environ is None else environ
    block = spec["agent"]
    tool = act_tool()
    body = dict(
        model=block["model"],
        max_tokens=2048,
        tools=[tool],
        tool_choice=dict(type="function", function=dict(name="act")),
        messages=[
            dict(role="system", content="You control a two-arm robot in a kitchen. Answer with the act tool."),
            dict(role="user", content="Hold still for this turn."),
        ],
    )
    key = environ.get(block["key_env"], "") if "key_env" in block else ""
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    request = urllib.request.Request(
        block["endpoint"] + "/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    problems, info = [], {}
    try:
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=180) as reply:
            payload = json.loads(reply.read(MAX_REPLY))
        info["round_trip_s"] = round(time.perf_counter() - started, 3)
        message = ((payload.get("choices") or [{}])[0]).get("message") or {}
        calls = message.get("tool_calls") or []
        if len(calls) != 1 or (calls[0].get("function") or {}).get("name") != "act":
            problems.append(
                f"the reply must hold exactly one act tool call, got {[c.get('function', {}).get('name') for c in calls]}"
            )
        else:
            arguments = json.loads(calls[0]["function"].get("arguments") or "null")
            problems += [f"act arguments {p}" for p in validate(arguments, tool["function"]["parameters"])]
            info["arguments"] = arguments
        info["usage"] = payload.get("usage")
    except Exception as error:
        problems.append(f"POST /chat/completions: {type(error).__name__}: {error}")
    return problems, info


def check_openrouter(spec: dict) -> tuple[list[str], dict]:
    model = spec["agent"].get("openrouter_model")
    if model is None:
        return [], dict(note="a paper agent from configs/benchmark/settings.yaml")
    try:
        listing = _get_json(OPENROUTER_MODELS, 30).get("data") or []
    except Exception as error:
        return [f"OpenRouter model list: {type(error).__name__}: {error}"], {}
    entry = next((m for m in listing if m.get("id") == model), None)
    if entry is None:
        return [f"OpenRouter does not list {model}"], {}
    params = entry.get("supported_parameters") or []
    problems = [] if "tools" in params else [f"{model}: OpenRouter lists no tool support"]
    return problems, dict(context_length=entry.get("context_length"), pricing=entry.get("pricing"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py check-robot",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("robot", type=Path, help="robots/<name>/robot.yaml")
    ap.add_argument("--out", type=Path, required=True, help="a new folder for the report and the episode")
    ap.add_argument("--task", default="sandwich", help="the episode's task (default sandwich, the shortest)")
    ap.add_argument("--mode", default="latency-free-comm-off", help="the episode's evaluation mode")
    ap.add_argument(
        "--person",
        choices=("standin", "local", "qwen"),
        default="standin",
        help="standin (free, default), local (a stand-in server at --person-url) or qwen (paid)",
    )
    ap.add_argument("--person-url", help="with --person local: http://127.0.0.1:<port>/api/v1")
    ap.add_argument("--no-episode", action="store_true", help="interface checks only")
    ap.add_argument("--offline", action="store_true", help="no OpenRouter model-list lookup")
    ap.add_argument("--env-file", type=Path, help="machine settings, KEY=VALUE lines (the verify_refs site file)")
    a = ap.parse_args(argv)
    root = repo_root()
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(robot=str(a.robot), started_utc=utc_now(), checks=[])

    def record(name, problems, info=None):
        report["checks"].append(dict(check=name, ok=not problems, problems=problems, info=info or {}))
        print(
            f"{'PASS' if not problems else 'FAIL'} {name}" + (f": {'; '.join(problems[:3])}" if problems else ""),
            flush=True,
        )
        return not problems

    try:
        spec, sha = robot_spec.load(a.robot, root)
        record("robot.yaml", [], dict(sha256=sha, **robot_spec.describe(spec)))
    except (OSError, ValueError) as error:
        record("robot.yaml", [str(error)])
        write_json(out / "check.json", report)
        return 1
    kind = robot_spec.kind(spec)
    if kind == "vla":
        ok = record("interface: VLA /health and /act", *check_vla(spec))
    elif kind == "endpoint":
        ok = record("interface: agent endpoint, act tool", *check_endpoint(spec))
    elif a.offline:
        ok = record("interface: OpenRouter model (skipped: --offline)", [])
    else:
        ok = record("interface: OpenRouter model", *check_openrouter(spec))
    if ok and not a.no_episode:
        from cooke.evaluation.references import reference_seeds
        from cooke.submission.evaluate import Queue, REFERENCE_SETTINGS, needs_queue, read_env_file

        seed = reference_seeds(a.task)[0]
        env = {**os.environ, **(read_env_file(a.env_file) if a.env_file else {}), **REFERENCE_SETTINGS}
        env["PYTHONPATH"] = f"{root}{os.pathsep}{root / 'scripts/run'}"
        env.setdefault("SLURM_JOB_ID", "local")
        (out / "cache/canape").mkdir(parents=True, exist_ok=True)
        env.setdefault("COOKE_MODEL_CACHE", str(out / "cache/canape"))
        for switch in ("HRC_REHEARSAL", "HRC_IDLE_ROBOT", "HRC_HUMAN_STANDIN", "HRC_PERSON_URL"):
            env.pop(switch, None)
        if a.person == "standin":
            env["HRC_HUMAN_STANDIN"] = "1"
        elif a.person == "local":
            env["HRC_PERSON_URL"] = a.person_url or ""
        if a.person != "qwen" and not robot_spec.paid_robot(spec):
            (out / "no-key").write_text("not-a-real-key")
            (out / "no-key").chmod(0o600)
            env["OPENROUTER_KEY_FILE"] = str(out / "no-key")
        python = env.get("PY") or sys.executable
        argv = [
            python,
            str(root / "scripts/run/campaign_run.py"),
            "--task",
            a.task,
            "--condition",
            "collab",
            "--eval-mode",
            a.mode,
            "--robot-file",
            str(a.robot.resolve()),
            "--seeds",
            str(seed),
            "--parallel",
            "1",
            "--out",
            str(out / "episode"),
        ]
        if a.task == "fruit-skewer":
            (out / "state").mkdir(exist_ok=True)
            launcher = out / "state/run_detached.sh"
            launcher.write_bytes((root / "scripts/run/run_detached.sh").read_bytes())
            launcher.chmod(0o755)
            argv += ["--detached-launcher", str(launcher), "--case-timeout-s", "20000"]
        from cooke.runtime.run_spec import task_module

        adapter = task_module(a.task)
        if getattr(adapter, "SETUP_COMMAND", None):
            subprocess.run(
                [python, *adapter.SETUP_COMMAND],
                cwd=root,
                env=env,
                check=False,
                stdout=subprocess.DEVNULL,
            )
        started = time.time()
        with ExitStack() as stack:
            if "collab" in getattr(adapter, "QUEUE_CONDITIONS", ()) and needs_queue(spec, a.person):
                queue = Queue(python, out, env)
                stack.callback(queue.stop)
                argv += ["--inference-url", queue.url]
            log = stack.enter_context(open(out / "episode.log", "w"))
            code = subprocess.run(argv, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        from cooke.submission.evaluate import episode_status

        status = episode_status(out / "episode" / f"seed-{seed}")
        info = dict(
            task=a.task,
            seed=seed,
            mode=a.mode,
            person=a.person,
            exit_code=code,
            status=status,
            wall_s=round(time.time() - started, 1),
            folder=str(out / "episode" / f"seed-{seed}"),
        )
        ok = record(
            "episode",
            [] if code == 0 and status == "complete" else [f"exit {code}, {status} (see " f"{out / 'episode.log'})"],
            info,
        )
    report["ok"] = all(c["ok"] for c in report["checks"])
    report["ended_utc"] = utc_now()
    write_json(out / "check.json", report)
    print(f"{'READY' if report['ok'] else 'NOT READY'}: {out / 'check.json'}")
    return 0 if report["ok"] else 1
