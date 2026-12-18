"""Experiment settings shared by the existing launchers and collaboration runner."""

import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
TASK_BUILDERS = {
    "sandwich": "scripts.run.sandwich.launch",
    "cleanup": "scripts.run.cleanup.benchmark",
    "fruit-skewer": "scripts.run.fruit_skewer.launch",
    "canape": "scripts.run.canape.launch",
    "smores": "scripts.run.smores.launch",
}


def task_module(name):
    """The launch adapter of a task: its episode command and campaign hooks (benchmark_run, campaign_run), and what
    the submission commands read of it (QUEUE_CONDITIONS, SETUP_COMMAND)."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    return import_module(TASK_BUILDERS[name])


def task_names():
    return tuple(TASK_BUILDERS)


def task_paths(task=None):
    """Scene and recipe of the selected task ($COOKE_TASK, else sandwich), shared by all three conditions."""
    name = task or os.environ.get("COOKE_TASK") or "sandwich"
    if name not in task_names():
        raise ValueError(f"unknown task {name!r}")
    folder = ROOT / "configs/tasks" / name
    settings = yaml.safe_load((folder / "task.yaml").read_text())["task"]
    scene = ROOT / settings["scene"] if "scene" in settings else folder / "scene.yaml"
    return scene, ROOT / settings["recipe"]


OPTIONS = {
    "task.family": "task_family",
    "task.compiled_scene": "compiled_scene",
    "benchmark.setting": "benchmark_setting",
    "benchmark.dialogue": "dialogue_enabled",
    "task.scene": "scenario",
    "task.recipe": "script",
    "task.information": "task_information",
    "task.setup": "task_setup",
    "task.flags": "task_flags",
    "task.config": "task_config",
    "task.robot_plate_guard": "robot_plate_guard",
    "task.smores.top_cracker": "smores_top_cracker",
    "task.scene_overlay": "scene_overlay",
    "task.cracker_variant": "cracker_variant",
    "task.scene_layout": "scene_layout",
    "agents.human.model": "qwen_model",
    "agents.human.endpoint": "qwen_endpoint",
    "agents.human.url": "qwen_url",
    "agents.human.views": "person_views",
    "agents.human.prompt": "human_prompt",
    "agents.human.reasoning": "qwen_reasoning",
    "agents.human.reasoning_tokens": "qwen_reasoning_tokens",
    "agents.human.max_tokens": "human_max_tokens",
    "agents.human.sampling": "qwen_sampling",
    "agents.human.provider": "qwen_provider",
    "agents.human.send_seed": "qwen_send_seed",
    "agents.robot.model": "robot_model",
    "agents.robot.api_model": "robot_api_model",
    "agents.robot.prompt": "robot_prompt",
    "agents.robot.image_max_bytes": "robot_image_max_bytes",
    "agents.robot.image_window": "robot_image_window",
    "agents.robot.text_trim": "robot_text_trim",
    "agents.robot.reasoning_trim": "robot_reasoning_trim",
    "agents.robot.text_window": "robot_text_window",
    "agents.robot.infra_retries": "robot_infra_retries",
    "schedule.initial.order": "initial_order",
    "schedule.initial.gap_s": "initial_gap_s",
    "schedule.human.task_times": "human_task_times",
    "schedule.human.plan": "human_plan",
    "schedule.human.order": "human_schedule_order",
    "evaluation.calibration": "score_calibration",
    "evaluation.mode": "evaluation_mode",
    "evaluation.agent": "evaluation_agent",
    "schedule.human.idle_interval_s": "idle_ask_s",
    "schedule.human.on_skill_end": "wake_skill_end",
    "schedule.human.on_partner_message": "human_wake_message",
    "schedule.human.on_obstruction": "human_wake_obstruction",
    "schedule.human.on_dependency": "human_wake_dependency",
    "schedule.robot.interval_s": "robot_replan_s",
    "schedule.robot.on_partner_message": "robot_wake_message",
    "timing.human_inference": "human_timing",
    "timing.robot_inference": "timing",
    "limits.simulation_s": "sim_cap_s",
    "limits.simulation_solo_x": "sim_cap_solo_x",
    "limits.solo_reference": "solo_reference",
    "limits.end_when_done": "end_when_done",
    "limits.robot_calls": "robot_calls",
    "limits.human_decisions": "human_decisions",
    "limits.robot_cost_usd": "robot_max_cost_usd",
    "limits.human_cost_usd": "qwen_max_cost_usd",
    "limits.at_robot_call_cap": "at_robot_call_cap",
    "limits.success_hold_s": "success_hold_s",
    "limits.wall_minutes": "wall_cap_min",
    "recording.state_hz": "state_hz",
    "recording.preview_hz": "preview_hz",
}
PATHS = {
    "scenario",
    "task_flags",
    "script",
    "compiled_scene",
    "human_prompt",
    "robot_prompt",
    "human_task_times",
    "human_plan",
    "score_calibration",
}


def load_experiment(path, *, root=ROOT):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("experiment requires version: 1")
    if "physics" in data:
        raise ValueError(
            "physics is one setting for every task (configs/benchmark/settings.yaml physics, shared_physics.py)"
        )
    flat = {}

    def walk(value, prefix=""):
        for key, item in value.items():
            if not prefix and key == "version":
                continue
            name = f"{prefix}.{key}" if prefix else key
            if name in OPTIONS:
                dest = OPTIONS[name]
                flat[dest] = str((root / item).resolve()) if dest in PATHS else item
            elif isinstance(item, dict):
                walk(item, name)
            else:
                raise ValueError(f"unknown experiment setting: {name}")

    walk(data)
    if flat.get("human_timing", "freeze") != "freeze":
        raise ValueError("human inference currently supports freeze only")
    timing = flat.get("timing", "freeze")
    if timing not in ("freeze", "charged"):
        raise ValueError("robot inference must be freeze or charged")
    if "timing" in flat:
        flat["timing"] = "free" if timing == "freeze" else timing
    enums = {
        "task_family": ("sandwich", "canape", "smores"),
        "task_information": ("private-recipe", "public-recipe"),
        "task_setup": ("usual_plus_k", "pattern4x4", "types2x2"),
        "benchmark_setting": ("private", "shared", "shared_talk"),
        "qwen_endpoint": ("local", "openrouter"),
        "qwen_reasoning": ("on", "off"),
        "person_views": ("grid", "head"),
        "initial_order": ("human_first", "robot_first", "simultaneous"),
        "at_robot_call_cap": ("stop", "freeze"),
        "robot_plate_guard": ("legacy", "mesh"),
    }
    for key, allowed in enums.items():
        if key in flat and flat[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
    for key in ("smores_top_cracker", "scene_overlay", "cracker_variant", "scene_layout"):
        if key in flat and flat.get("task_family") != "smores":
            raise ValueError(f"{key} requires task.family: smores")
    if "smores_top_cracker" in flat and type(flat["smores_top_cracker"]) is not bool:
        raise ValueError("task.smores.top_cracker must be a boolean")
    for key, value in flat.items():
        if (
            key
            in (
                "dialogue_enabled",
                "wake_skill_end",
                "human_wake_message",
                "robot_wake_message",
                "human_wake_obstruction",
                "human_wake_dependency",
                "robot_text_trim",
                "robot_reasoning_trim",
            )
            and type(value) is not bool
        ):
            raise ValueError(f"{key} must be a boolean")
        if key.endswith("_s") or key in (
            "state_hz",
            "preview_hz",
            "wall_cap_min",
            "human_decisions",
            "robot_calls",
            "robot_max_cost_usd",
            "qwen_max_cost_usd",
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("state_hz", "preview_hz", "idle_ask_s"):
        if key in flat and flat[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("human_decisions", "robot_calls"):
        if key in flat and (type(flat[key]) is not int or flat[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if "human_max_tokens" in flat:
        value = flat["human_max_tokens"]
        if type(value) is not int or not 1 <= value <= 32768:
            raise ValueError("human_max_tokens must be an integer in [1, 32768]")
    if "qwen_sampling" in flat and not isinstance(flat["qwen_sampling"], dict):
        raise ValueError("agents.human.sampling must be a mapping")
    if "qwen_provider" in flat and not isinstance(flat["qwen_provider"], dict):
        raise ValueError("agents.human.provider must be a mapping")
    if "qwen_send_seed" in flat and type(flat["qwen_send_seed"]) is not bool:
        raise ValueError("agents.human.send_seed must be a boolean")
    if "qwen_reasoning_tokens" in flat:
        value = flat["qwen_reasoning_tokens"]
        if type(value) is not int or not 0 < value < flat.get("human_max_tokens", 400):
            raise ValueError("reasoning_tokens must be positive and below max_tokens")
        if flat.get("qwen_reasoning") != "on":
            raise ValueError("reasoning_tokens requires reasoning: on")
    if "robot_infra_retries" in flat and (type(flat["robot_infra_retries"]) is not int or flat["robot_infra_retries"] < 0):
        raise ValueError("robot_infra_retries must be a nonnegative integer")
    for key in ("robot_image_window", "robot_text_window"):
        if flat.get(key) is not None:
            parts = str(flat[key]).split(",")
            if len(parts) != 2 or not all(part.isdigit() and int(part) >= 1 for part in parts):
                raise ValueError(f"agents.robot.{key[6:]} must be keep,step, for example 3,1")
    if "robot_image_max_bytes" in flat:
        value = flat["robot_image_max_bytes"]
        if type(value) is not int or value < 0 or 0 < value < 1024:
            raise ValueError("robot_image_max_bytes must be zero or an integer of at least 1024 bytes")
    return flat


EVALUATION = ROOT / "configs/benchmark"
TASKS = ROOT / "configs/tasks"
SHARED_KEYS = dict(
    version=None, modes=None, information=None, success_hold_s=None, agents=None, initial_order=None, recording=None,
    wall_minutes=None, physics=None, state_engine={"robot_pinch_hold"},
    vla_planner={"reasoning"},
    human={"endpoint", "model", "views", "reasoning", "max_tokens", "send_seed", "provider", "sampling", "decisions",
           "cost_usd", "comm_on_prompt", "job_order", "idle_interval_s", "on_skill_end", "on_partner_message",
           "idle_wait_limit", "idle_wait_max_s", "max_calls", "timeout_s", "solid_worktop"},
    robot={"prompt", "calls", "at_call_cap", "interval_s", "on_partner_message", "image_max_bytes",
           "history", "infra_retries", "effort", "max_output_tokens"},
)
TASK_KEYS = dict(version=None, task=None, simulation_s=None, human={"prompt", "task_times"}, robot={"prompt"},
                 evaluation={"calibration"})
AGENT_KEYS = {"model", "api_model", "cost_usd"}


def _check_keys(document, allowed, where):
    unknown = sorted(set(document) - set(allowed))
    for key, inner in allowed.items():
        if inner is not None and key in document:
            unknown += [f"{key}.{k}" for k in sorted(set(document[key]) - inner)]
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown} (settings.yaml holds the shared values, the task file only "
                         "the task's own data)")


def shared_settings() -> dict:
    """configs/benchmark/settings.yaml, the one source of the evaluation settings (checked keys)."""
    shared = yaml.safe_load((EVALUATION / "settings.yaml").read_text())
    _check_keys(shared, SHARED_KEYS, "configs/benchmark/settings.yaml")
    for name, agent in shared["agents"].items():
        _check_keys(agent, dict.fromkeys(AGENT_KEYS), f"configs/benchmark/settings.yaml agents.{name}")
    return shared


def robot_effort() -> str:
    """The robot model's reasoning effort (settings.yaml robot.effort), the same for every agent."""
    return shared_settings()["robot"]["effort"]


def robot_max_output_tokens() -> int:
    """The robot model's output token limit per call (settings.yaml robot.max_output_tokens). One value for every agent
    today; an agent's own value would be read here (agents.<name>.max_output_tokens)."""
    return int(shared_settings()["robot"]["max_output_tokens"])


def robot_history() -> str:
    """The robot's history rule (settings.yaml robot.history, the same for every agent): model_robot_providers
    FRAME_HISTORY ("frames-v1", the evaluation's) or WINDOW_HISTORY ("window-v1", the image / text window rule)."""
    return str(shared_settings()["robot"]["history"])


def human_setting(key):
    """One value of settings.yaml's human block (idle_wait_limit, idle_wait_max_s, max_calls, timeout_s, ...)."""
    return shared_settings()["human"][key]


def state_engine_setting(key):
    """One value of settings.yaml's state_engine block (robot_pinch_hold)."""
    return shared_settings()["state_engine"][key]


def evaluation_experiment(task, mode, agent="argon", robot=None):
    """One evaluation run's experiment document: the shared settings, the mode, the robot agent and the task's own data.

    ``robot``: a submitted robot that is not a settings.yaml agent (submission/robot_spec.evaluation_agent): its
    route, model and spending cap, run under the name ``agent``; every other setting is the evaluation's own."""
    shared = shared_settings()
    local = yaml.safe_load((TASKS / task / "task.yaml").read_text())
    _check_keys(local, TASK_KEYS, f"configs/tasks/{task}/task.yaml")
    if mode not in shared["modes"]:
        head, _, tail = mode.rpartition("-")
        renamed = {"talk": "comm-on", "silent": "comm-off"}.get(tail)
        hint = f" ({mode} is now {head}-{renamed})" if renamed and f"{head}-{renamed}" in shared["modes"] else ""
        raise ValueError(f"evaluation mode must be one of {sorted(shared['modes'])}{hint}")
    if robot is not None:
        if agent in shared["agents"]:
            raise ValueError(f"a submitted robot may not take the name of the settings.yaml agent {agent!r}")
        if set(robot) != {"model", "api_model", "cost_usd"}:
            raise ValueError("a submitted robot gives exactly model, api_model and cost_usd")
        agents = dict(shared["agents"], **{agent: dict(robot)})
    else:
        agents = shared["agents"]
    if agent not in agents:
        raise ValueError(f"robot agent must be one of {sorted(agents)}")
    chosen, cap = shared["modes"][mode], agents[agent]["cost_usd"]
    vla_backend = str(agents[agent].get("model") or "").split("+", 1)[0]
    if vla_backend in ("molmoact2", "pi05"):
        wired = (yaml.safe_load((EVALUATION / "vla.yaml").read_text()) or {}).get("wired_tasks") or []
        if task not in wired:
            raise ValueError(f"robot agent {agent} (a VLA mode) runs on {', '.join(wired)} only so far")
    if cap is None:
        raise ValueError(f"robot agent {agent} has no measured cost per call, so it has no spending cap yet")
    talk, human, robot = chosen["communication"], shared["human"], shared["robot"]
    own_human, own_robot = local.get("human", {}), local.get("robot", {})
    model = {k: v for k, v in agents[agent].items() if k in ("model", "api_model") and v is not None}
    return dict(
        version=1,
        benchmark=dict(dialogue=talk),
        task=dict(local["task"], information=shared["information"]),
        agents=dict(
            human={
                **{k: human[k] for k in ("endpoint", "model", "views", "reasoning", "max_tokens", "send_seed", "provider", "sampling")},
                **({"prompt": own_human["prompt"]} if "prompt" in own_human else {}),
            },
            robot=dict(
                model,
                prompt=own_robot.get("prompt", robot["prompt"])[talk],
                image_max_bytes=robot["image_max_bytes"],
                infra_retries=robot["infra_retries"],
            ),
        ),
        schedule=dict(
            initial=dict(order=shared["initial_order"], gap_s=0),
            human={
                **{k: human[k] for k in ("idle_interval_s", "on_skill_end", "on_partner_message")},
                **({"task_times": own_human["task_times"]} if "task_times" in own_human else {}),
            },
            robot=dict(interval_s=robot["interval_s"], on_partner_message=robot["on_partner_message"]),
        ),
        timing=dict(human_inference="freeze", robot_inference=chosen["robot_inference"]),
        limits=dict(
            simulation_s=local["simulation_s"],
            human_decisions=human["decisions"],
            robot_calls=robot["calls"],
            robot_cost_usd=cap,
            human_cost_usd=human["cost_usd"],
            at_robot_call_cap=robot["at_call_cap"],
            success_hold_s=shared["success_hold_s"],
            wall_minutes=shared["wall_minutes"],
        ),
        recording=shared["recording"],
        evaluation=dict(local.get("evaluation", {}), mode=mode, agent=agent),
    )


def write_evaluation(task, mode, agent, folder, robot=None):
    """The evaluation experiment as a file every task's launcher reads through --experiment."""
    path = Path(folder) / f"evaluation-{task}-{mode}-{agent}.yaml"
    path.write_text(yaml.safe_dump(evaluation_experiment(task, mode, agent, robot), sort_keys=False))
    return path


def case_record(task, condition, experiment=None):
    """What one campaign case is, for readers that only see its folder (the board videos' labels): the task, the
    condition and, for an evaluation experiment, its mode, robot timing, communication and recipe information."""
    record = dict(task=task or "sandwich", condition=condition)
    document = (yaml.safe_load(Path(experiment).read_text()) or {}) if experiment else {}
    evaluation = document.get("evaluation") or {}
    if evaluation.get("mode"):
        record["evaluation"] = dict(
            mode=evaluation["mode"],
            agent=evaluation.get("agent"),
            robot_inference=(document.get("timing") or {}).get("robot_inference"),
            communication=(document.get("benchmark") or {}).get("dialogue"),
            information=(document.get("task") or {}).get("information"),
        )
        from cooke.evaluation.job_order import mode as job_order_mode

        record["evaluation"]["human_job_order"] = job_order_mode()
        if os.environ.get("HRC_IDLE_ROBOT") == "1" and os.environ.get("HRC_REHEARSAL") != "1":
            record["evaluation"]["agent"] = "idle"
        if condition == "pair-qwen":
            record["evaluation"].update(agent=None, robot_inference=None)
        record["evaluation"].update(substitution(evaluation.get("agent"), condition))
    return record


def substitution(agent, condition):
    """The free stand-ins that replace a model in this run (HRC_REHEARSAL, HRC_HUMAN_STANDIN, HRC_IDLE_ROBOT), with
    the robot and person that really acted. Empty when nothing is replaced, so an evaluation record keeps its old
    fields. A record with ``substitution`` is not a model evaluation, whatever ``agent`` it names: aggregation must
    leave it out."""
    rehearsal = os.environ.get("HRC_REHEARSAL") == "1"
    human_standin = rehearsal or os.environ.get("HRC_HUMAN_STANDIN") == "1"
    idle = os.environ.get("HRC_IDLE_ROBOT") == "1" and not rehearsal
    marks = [name for name, on in (("rehearsal", rehearsal), ("human_standin", human_standin), ("idle_robot", idle))
             if on]  # fmt: skip
    if not marks:
        return {}
    robot = None if condition == "pair-qwen" else "stand-in" if rehearsal else "idle" if idle else agent
    return dict(substitution=marks, requested_agent=agent, effective_robot=robot,
                effective_human="stand-in" if human_standin else "model")  # fmt: skip


def write_case(out, task, condition, experiment=None):
    """case.json in a campaign seed folder: every route that creates one calls this (campaign_run's shared loop and
    Fruit's local launcher), so every task's episodes say what they are."""
    path = Path(out) / "case.json"
    path.write_text(json.dumps(case_record(task, condition, experiment), indent=2) + "\n")
    return path


def benchmark_setting(setting=None, information=None, dialogue=None):
    """Resolve recipe disclosure and an independently selectable talk channel."""
    if setting is None:
        setting = {None: "shared", "private-recipe": "private", "public-recipe": "shared"}.get(information)
    if setting not in ("private", "shared", "shared_talk"):
        raise ValueError("benchmark setting must be private, shared or shared_talk")
    if dialogue is not None and type(dialogue) is not bool:
        raise ValueError("benchmark.dialogue must be a boolean")
    return (
        setting,
        "private-recipe" if setting == "private" else "public-recipe",
        (True if dialogue is None else dialogue),
    )


def prompt_profile(path, base, goal=None, *, dialogue=True):
    """Select policy instructions and goal text; the robot adds its runtime contract separately. No profile
    (``path`` None) keeps ``base`` and ``goal`` as they are and reads no file."""
    if path is None:
        return base, goal, {}
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    if "system_file" in data:
        raise ValueError(
            "Rename system_file to instructions_file: profiles select policy instructions; the robot runtime owns its interface contract"
        )
    if set(data) - {"version", "instructions_file", "extra_files", "dialogue_files", "goal_file"} or data.get("version") != 1:
        raise ValueError(f"invalid prompt profile: {path}")
    sources = [path]
    if data.get("instructions_file"):
        source = (path.parent / data["instructions_file"]).resolve()
        sources.append(source)
        base = source.read_text().strip()
    extras = data.get("extra_files", [])
    if not isinstance(extras, list):
        raise ValueError("extra_files must be a list")
    talk = data.get("dialogue_files", [])
    if not isinstance(talk, list):
        raise ValueError("dialogue_files must be a list")
    for name in extras + (talk if dialogue else []):
        source = (path.parent / name).resolve()
        sources.append(source)
        base += "\n" + source.read_text().strip()
    if data.get("goal_file"):
        source = (path.parent / data["goal_file"]).resolve()
        sources.append(source)
        goal = source.read_text().strip()
    return base, goal, {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def save_resolved(out, args, prompts, sources):
    out = Path(out)
    folder = out / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    for name, text in prompts.items():
        (folder / f"{name}.txt").write_text(text)
        fingerprints[name] = hashlib.sha256(text.encode()).hexdigest()
    keys = set(OPTIONS.values()) | {
        "seed",
        "mode",
        "human_scheduler",
        "task_information",
        "human_only",
        "human_recipe_engine",
        "pnp_fallback",
        "robot_camera3",
        "decision_images_only",
        "obstruction_mode",
        "review_completion",
        "robot_max_cost_usd",
        "qwen_max_cost_usd",
        "robot_goal",
        "person_style",
        "condition",
        "dialogue_enabled",
        "layout",
        "physics_dt",
        "table_edge_x",
        "smores_recipe_options",
        "smores_horizon",
    }
    settings = {k: getattr(args, k) for k in sorted(keys) if hasattr(args, k)}
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in settings.items()}
    from .run_source import source_record
    from cooke.human.contact_rules import describe

    captured, diff = source_record(ROOT)
    (out / "source.patch").write_bytes(diff)
    manifest = dict(
        version=1,
        settings=settings,
        speech_delivery="immediate",
        contact_policy=describe(),
        code_revision=captured["code_revision"],
        tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
        tracked_dirty=bool(diff),
        tracked_diff_file="source.patch",
        prompt_hashes=fingerprints,
        prompt_sources=sources,
    )
    if captured.get("source_root"):
        manifest["source_manifest"] = str(ROOT / "source.json")
        manifest["shared_resources"] = captured["shared_resources"]
    runtime_sources = {}
    for module in tuple(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if not source:
            continue
        path = Path(source).resolve()
        if path.suffix != ".py" or not path.is_relative_to(ROOT):
            continue
        relative = path.relative_to(ROOT)
        if relative.parts[0] in ("scripts", "cooke") and path.is_file():
            runtime_sources[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["runtime_source_sha256"] = dict(sorted(runtime_sources.items()))
    extra_sources = {}
    for name in captured["untracked_files"]:
        path = ROOT / name
        if (
            not path.is_file()
            or path.suffix not in (".py", ".yaml", ".yml", ".json", ".md", ".sh")
            or path.is_symlink()
        ):
            continue
        payload = path.read_bytes()
        destination = out / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        extra_sources[name] = hashlib.sha256(payload).hexdigest()
    manifest["untracked_source_sha256"] = extra_sources
    for key in ("scenario", "script"):
        path = Path(settings[key])
        manifest.setdefault("task_hashes", {})[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "resolved.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
