"""Kitchen Cleanup's launch adapter: its episode command and campaign options (configs/tasks/cleanup/runner_defaults.json)."""

import json
import os
from pathlib import Path
import sys

import requests

ROOT = Path(__file__).resolve().parents[3]
CLEANUP_CONFIGS = ("cleanup",)
CLEANUP_DEFAULT = "cleanup"


def cleanup_config_path(name: str = CLEANUP_DEFAULT) -> Path:
    """configs/tasks/cleanup/runner_defaults.json, the Kitchen Cleanup benchmark (CLEANUP_CONFIGS)."""
    if name not in CLEANUP_CONFIGS:
        raise ValueError(f"cleanup config {name!r}: one of {CLEANUP_CONFIGS}")
    return ROOT / "configs/tasks/cleanup/runner_defaults.json"
CLEANUP_ROBOTS = ("gemini-openrouter", "astra", "opus-openrouter", "fable-openrouter", "scripted", "perturb", "none",
                  "molmoact2", "molmoact2+planner", "molmoact2+astra", "pi05", "pi05+planner", "pi05+astra")


def _route(robot):
    """The agent's wire for VLA + Astra; the other VLA profiles build their own controllers."""
    from cooke.robot.model_robot_vla import agent_route, is_vla

    if not is_vla(robot):
        return robot
    return agent_route(robot) or "vla-free"
CLEANUP_PAID = ("gemini-openrouter", "astra", "opus-openrouter", "fable-openrouter")
CLEANUP_CACHE_MODES = {"gemini-openrouter": "native", "astra": "explicit", "opus-openrouter": "explicit",
                       "fable-openrouter": "explicit"}  # fmt: skip
CLEANUP_VALIDATE_SIM_CAP_S = 20.0
CLEANUP_TIMINGS = ("free", "charged")
CLEANUP_HUMAN_ENDPOINTS = ("local", "openrouter")
PAIR_QWEN = "pair-qwen"
CONDITIONS = (PAIR_QWEN,)
EVAL_CONDITIONS = (PAIR_QWEN,)
MODEL_PERSON = ("collab", PAIR_QWEN)


def cleanup_seed_scope(human: str, robot: str | None = None, endpoint: str = "local", send_seed: bool = True) -> str:
    """What the seed varies: the Qwen person's sampling, the perturbing robot's disturbances (which, when, which
    objects; the runner's --perturb-seed defaults to --seed), else nothing (the engine person and the physics are
    deterministic: the seed labels a repeat). The OpenRouter person without ``send_seed`` is sampled unseeded."""
    parts = []
    if human == "qwen" and endpoint == "openrouter" and not send_seed:
        parts.append("the Qwen person's sampling, not seeded (OpenRouter, send_seed false): each seed an independent "
                     "draw")  # fmt: skip
    elif human == "qwen":
        parts.append("the Qwen person's sampling (every request carries the seed)")
    if robot == "perturb":
        parts.append("the perturbing robot's disturbances (which, when, which objects)")
    if not parts:
        return "none: the engine person and the physics are deterministic; the seed labels a repeat"
    return "; ".join(parts) + ("; the robot model is not seeded" if robot not in (None, "perturb", "scripted", "none")
                               else "")  # fmt: skip


def runner_config(name, condition="solo", spec=None):
    from cooke.runtime.run_spec import load_experiment

    config = json.loads(cleanup_config_path(name).read_text())
    group = "pair" if condition in ("pair", PAIR_QWEN) else "solo"
    if spec is None:
        spec = load_experiment(ROOT / "configs/tasks/cleanup" / f"{group}.yaml")
    for key, field in (("layout", "scenario"), ("task", "script")):
        path = Path(spec[field])
        config[key] = str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    if group == "pair":
        config["conditions"][condition]["layout"] = config["layout"]
    config["episode"].update(sim_cap_s=spec["sim_cap_s"], wall_cap_s=spec["wall_cap_min"] * 60)
    return config


def evaluation_config(spec, condition="collab"):
    """The benchmark config with the shared evaluation settings (run_spec.evaluation_experiment) in place of its own."""
    from cooke.runtime.run_spec import shared_settings

    config = runner_config(spec["task_config"], condition, spec if condition == "collab" else None)
    human = shared_settings()["human"]
    config["timing"] = spec["timing"]
    config["episode"].update(sim_cap_s=spec["sim_cap_s"], wall_cap_s=spec["wall_cap_min"] * 60)
    config["human"] = dict(
        endpoint=spec["qwen_endpoint"],
        openrouter=dict(
            config["human"]["openrouter"], model=spec["qwen_model"], reasoning=spec["qwen_reasoning"],
            max_tokens=spec["human_max_tokens"], send_seed=spec["qwen_send_seed"], provider=spec["qwen_provider"],
            sampling=spec["qwen_sampling"], max_cost_usd=spec["qwen_max_cost_usd"],
            max_calls=human["max_calls"], timeout_s=human["timeout_s"],
        ),
        shared=True,
    )  # fmt: skip
    config["robot"].update(
        calls=spec["robot_calls"], max_cost_usd=spec["robot_max_cost_usd"], cache_guard=False,
        cache_mode=CLEANUP_CACHE_MODES.get(_route(spec["robot_model"]), "native"),
        evaluation=True, on_robot_end="freeze", history_turns=0, history_step=1, image_turns=2, image_window=spec.get("robot_image_window"),
        text_trim=bool(spec.get("robot_text_trim")), reasoning_trim=spec.get("robot_reasoning_trim", False),
        image_max_bytes=spec["robot_image_max_bytes"],
        infra_retries=spec["robot_infra_retries"], replan_s=spec["robot_replan_s"], openrouter_provider=None,
        prompt=spec["robot_prompt"], success_hold_s=spec["success_hold_s"], human_decisions=spec["human_decisions"],
        api_model=spec.get("robot_api_model"), text_window=spec.get("robot_text_window"),
    )  # fmt: skip
    window = config["robot"]["text_window"]
    if window and config["robot"]["cache_mode"] != "native":
        keep, step = (int(x) for x in str(window).split(","))
        config["robot"].update(history_turns=keep, history_step=step)
    return config


REFERENCE_FIELDS = {"scenario": "task.scene", "script": "task.recipe", "sim_cap_s": "limits.simulation_s",
                    "wall_cap_min": "limits.wall_minutes"}  # fmt: skip


def evaluation_spec(args):
    """Read an evaluation experiment or validate a solo or pair file (reference_spec)."""
    if not args.experiment:
        return None
    from cooke.runtime.run_spec import load_experiment

    spec = load_experiment(args.experiment)
    if not spec.get("evaluation_mode"):
        reference_spec(args, spec)
        return None
    return spec


def reference_spec(args, spec=None):
    """An edited solo or pair file, read as configs/tasks/cleanup/<condition>.yaml is (runner_config): its
    REFERENCE_FIELDS, with the committed file's for those it leaves out; None without one or for the committed
    settings. Cleanup's other settings are its own (runner_defaults.json), so a file that changes them is refused."""
    if not args.experiment:
        return None
    from cooke.runtime.run_spec import load_experiment

    spec = load_experiment(args.experiment) if spec is None else spec
    if spec.get("evaluation_mode"):
        return None
    if args.condition not in ("solo", "pair"):
        raise ValueError("cleanup takes its scene, task and settings from configs/tasks/cleanup/runner_defaults.json")
    committed = load_experiment(ROOT / "configs/tasks/cleanup" / f"{args.condition}.yaml")
    other = sorted(key for key in spec.keys() | committed.keys()
                   if key not in REFERENCE_FIELDS and key in spec and spec[key] != committed.get(key))  # fmt: skip
    if other:
        raise ValueError(f"cleanup reads only {', '.join(REFERENCE_FIELDS.values())} from a {args.condition} file; "
                         f"its other settings are in configs/tasks/cleanup/runner_defaults.json (not: {', '.join(other)})")  # fmt: skip
    edited = {key: spec.get(key, committed[key]) for key in REFERENCE_FIELDS}
    return None if all(edited[key] == committed[key] for key in REFERENCE_FIELDS) else edited


def cleanup_command(
    condition,
    out,
    seed=None,
    language=None,
    robot_model=None,
    human_policy=None,
    validate=False,
    config_name=CLEANUP_DEFAULT,
    talker=None,
    timing=None,
    human_endpoint=None,
    recipe=None,
    robot_max_cost_usd=None,
    evaluation=None,
    human_rehearsal=False,
    reference=None,
):
    """One Kitchen Cleanup episode: the person alone or two people (cleanup/cleanup_run.py), or the person and the
    model-driven robot (cleanup/cleanup_collab.py), with the scene, task, time limit and robot settings of
    configs/tasks/cleanup/runner_defaults.json. A paid robot gets the pinned OpenRouter provider and its cost cap per
    episode; the Qwen person needs QWEN_URL (one local server; there is no paid fallback) unless ``human_endpoint``
    is ``openrouter``. ``config_name``: a benchmark config of CLEANUP_CONFIGS (cleanup_v12: the real YAM table, wipe only).
    ``talker``: who speaks for the person with the language on (cleanup_collab.py --talker; ``scripted``: fixed lines,
    the free robots' rehearsal only). ``timing``: the robot model's (CLEANUP_TIMINGS; None: the config's ``timing``),
    collab only. ``human_endpoint``: where the Qwen person's model runs (CLEANUP_HUMAN_ENDPOINTS; None: the config's
    ``human.endpoint``, local): ``openrouter`` (collab, opt-in, paid) passes the config's ``human.openrouter``
    settings, the team's human model, as cleanup_collab.py's ``--human-*`` flags. ``recipe``: ``public`` gives the robot
    the household's rules with the language on too (cleanup_collab.py --recipe; None: private, the rules with OFF only).
    ``robot_max_cost_usd``: a paid robot's spend cap per episode instead of the config's (0: none). ``reference``:
    an edited solo or pair file's settings (reference_spec)."""
    config = evaluation_config(evaluation, condition) if evaluation else runner_config(config_name, condition, reference)
    if condition not in config["conditions"]:
        raise ValueError(f"cleanup condition {condition!r}: one of {sorted(config['conditions'])}")
    case = config["conditions"][condition]
    layout = case.get("layout") or config["layout"]
    if condition == PAIR_QWEN and timing not in (None, "free"):
        raise ValueError(f"cleanup {PAIR_QWEN} runs latency-free only (two persons: thinking is free for both)")
    if timing is not None and condition not in MODEL_PERSON:
        raise ValueError(f"cleanup {condition}: no robot to time (--timing is collab's)")
    robot_timing = timing or config["timing"]
    if robot_timing not in CLEANUP_TIMINGS:
        raise ValueError(f"cleanup timing {robot_timing!r}: one of {CLEANUP_TIMINGS}")
    env = os.environ.copy()
    seed = int(env.get("BENCHMARK_SEED", "0")) if seed is None else seed
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    env["BENCHMARK_SEED"] = str(seed)
    human = human_policy or case["human_policy"]
    if human not in ("engine", "qwen"):
        raise ValueError(f"human policy {human!r}: engine or qwen")
    human_config = config.get("human") or {}
    endpoint = human_endpoint or human_config.get("endpoint", "local")
    if endpoint not in CLEANUP_HUMAN_ENDPOINTS:
        raise ValueError(f"human endpoint {endpoint!r}: one of {CLEANUP_HUMAN_ENDPOINTS}")
    person = None
    if endpoint == "openrouter" and (condition not in MODEL_PERSON or human != "qwen"):
        if human_endpoint is not None:
            raise ValueError("--human-endpoint openrouter is the Qwen person's in collab (cleanup_collab.py)")
        endpoint = "local"
    if endpoint == "openrouter":
        sys.path.insert(0, str(ROOT))
        from cooke.tasks.cleanup.collab import person_settings

        person = person_settings(**(human_config.get("openrouter") or {}))
    elif human == "qwen" and not env.get("QWEN_URL") and not human_rehearsal:
        raise ValueError("the Qwen person needs QWEN_URL, a running local server (or --human-endpoint openrouter)")
    sim_cap = CLEANUP_VALIDATE_SIM_CAP_S if validate else float(config["episode"]["sim_cap_s"])
    wall_cap = float(config["episode"]["wall_cap_s"])
    video = bool(config["episode"]["video"]) and not validate
    if evaluation:
        video = False
    argv = [
        sys.executable,
        str(ROOT / case["runner"]),
        "--layout",
        str(ROOT / layout),
        "--task-dir",
        str(ROOT / config["task"]),
        "--out",
        str(out),
        "--sim-cap",
        f"{sim_cap:g}",
        "--wall-cap",
        f"{wall_cap:g}",
        "--seed",
        str(seed),
    ]
    robot, paid = None, False
    if condition == "collab":
        if language not in ("on", "off"):
            raise ValueError("cleanup collab needs the language channel: on or off")
        robot = robot_model or case["robot"]
        if robot not in CLEANUP_ROBOTS:
            raise ValueError(f"cleanup robot {robot!r}: one of {CLEANUP_ROBOTS}")
        if robot == "none":
            if timing not in (None, "free"):
                raise ValueError(f"--timing {timing} needs a robot (--robot-model none)")
            robot_timing = "free"
        paid, settings = _route(robot) in CLEANUP_PAID, config["robot"]
        free = _route(robot) == "vla-free"
        argv += [
            "--language",
            language,
            "--robot-model",
            robot,
            "--human-policy",
            human,
            "--on-robot-end",
            settings["on_robot_end"],
            "--timing",
            robot_timing,
        ]
        if "success_hold_s" in settings:
            argv += ["--success-hold-s", str(settings["success_hold_s"]), "--human-decisions", str(settings["human_decisions"])]
        if paid or free:
            if settings.get("cache_guard") is False and paid:
                argv.append("--no-cache-guard")
            for flag, key in (("--robot-image-window", "image_window"), ("--robot-text-window", "text_window"),
                              ("--robot-api-model", "api_model")):
                if settings.get(key):
                    argv += [flag, str(settings[key])]
            for flag, key in (("--robot-text-trim", "text_trim"), ("--robot-reasoning-trim", "reasoning_trim")):
                if settings.get(key):
                    argv.append(flag)
            for flag, key in (
                ("--robot-replan-s", "replan_s"),
                ("--robot-image-max-bytes", "image_max_bytes"),
                ("--robot-infra-retries", "infra_retries"),
            ):
                if key in settings:
                    argv += [flag, str(settings[key])]
            if settings.get("evaluation"):
                argv.append("--evaluation")
            if settings.get("prompt"):
                argv += ["--robot-prompt", settings["prompt"]]
            argv += [
                "--robot-calls",
                str(settings["calls"]),
                "--robot-max-cost-usd",
                f"{settings['max_cost_usd'] if robot_max_cost_usd is None else robot_max_cost_usd:g}",
                "--cache-mode",
                settings["cache_mode"],
                "--robot-effort",
                settings["effort"],
                "--robot-history-turns",
                str(settings["history_turns"]),
                "--robot-history-step",
                str(settings["history_step"]),
                "--robot-image-turns",
                str(settings["image_turns"]),
            ]
        elif human_rehearsal and robot == "scripted" and settings.get("prompt"):
            argv += ["--robot-prompt", settings["prompt"]]
        if recipe is not None:
            argv += ["--recipe", recipe]
        if human == "qwen" and (human_config.get("shared") or human_rehearsal):
            argv.append("--shared-human")
        if human_rehearsal:
            argv.append("--human-rehearsal")
        if talker is not None:
            if language != "on" or paid:
                raise ValueError("--talker is for a free robot's rehearsal with the language on")
            argv += ["--talker", talker]
        argv += person_flags(person)
    elif condition == PAIR_QWEN:
        if language not in ("on", "off"):
            raise ValueError(f"cleanup {PAIR_QWEN} needs the language channel: on or off")
        if robot_model or talker is not None or recipe is not None:
            raise ValueError(f"cleanup {PAIR_QWEN}: no robot (no robot model, talker or recipe option)")
        if human != "qwen":
            raise ValueError(f"cleanup {PAIR_QWEN}: both persons are the Qwen human")
        argv += ["--language", language]
        settings = config["robot"]
        if "success_hold_s" in settings:
            argv += ["--success-hold-s", str(settings["success_hold_s"]), "--human-decisions", str(settings["human_decisions"])]
        if human_rehearsal:
            argv.append("--human-rehearsal")
        argv += person_flags(person)
    else:
        if language or robot_model or talker is not None or recipe is not None:
            raise ValueError(f"cleanup {condition}: no robot and no language channel")
        argv += ["--people", str(case["people"]), "--policy", human]
    if video:
        argv.append("--video")
    if evaluation and evaluation.get("state_hz") is not None:
        argv += ["--state-hz", f"{evaluation['state_hz']:g}"]
    metadata = dict(
        task="cleanup",
        config=config_name,
        condition=condition,
        configuration=case,
        layout=layout,
        task_file=config["task"],
        timing=robot_timing if condition == "collab" else "free" if condition == PAIR_QWEN else config["timing"],
        timing_source=("--timing" if timing is not None else "config") if condition == "collab" else "config",
        language=language if condition in MODEL_PERSON else None,
        recipe=(recipe or "private") if condition == "collab" else None,
        talker=talker,
        robot=robot,
        robot_settings=(dict(config["robot"], **({} if robot_max_cost_usd is None else
                                                 dict(max_cost_usd=robot_max_cost_usd))) if paid else None),
        human_policy=human,
        human_endpoint=endpoint if human == "qwen" else None,
        human_endpoint_source=(
            ("--human-endpoint" if human_endpoint is not None else "config") if human == "qwen" else None
        ),
        human_settings=person,
        sim_cap_s=sim_cap,
        wall_cap_s=wall_cap,
        video=video,
        validation_only=validate,
        seed=seed,
        seed_scope=cleanup_seed_scope(human, robot, endpoint, person["send_seed"] if person else True),
        robot_scope="a hosted model, not seeded" if paid else None,
        argv=argv,
    )
    return argv, env, metadata


def person_flags(person) -> list:
    """The OpenRouter person's settings as the runner's ``--human-*`` flags (every one explicit); [] for the local
    server or the engine person."""
    if person is None:
        return []
    argv = [
        "--human-endpoint",
        "openrouter",
        "--human-model",
        person["model"],
        "--human-reasoning",
        person["reasoning"],
        "--human-max-tokens",
        str(person["max_tokens"]),
        "--human-sampling",
        json.dumps(person["sampling"]),
        "--human-provider",
        json.dumps(person["provider"]),
        "--human-send-seed" if person["send_seed"] else "--no-human-send-seed",
        "--human-max-calls",
        str(person["max_calls"]),
        "--human-max-cost-usd",
        f"{person['max_cost_usd']:g}",
        "--human-timeout-s",
        f"{person['timeout_s']:g}",
    ]
    if person["reasoning_tokens"] is not None:
        argv += ["--human-reasoning-tokens", str(person["reasoning_tokens"])]
    return argv


def add_arguments(parser, robot_model=True):
    """Cleanup's options on benchmark_run (robot_model) and campaign_run, which has its own --robot-model."""
    parser.add_argument("--language", choices=("on", "off"), help="collab: the language channel")
    if robot_model:
        parser.add_argument("--robot-model", choices=CLEANUP_ROBOTS, help="collab: the robot (default: the config's)")
    parser.add_argument("--human-policy", choices=("engine", "qwen"), help="the person (default: the config's)")
    parser.add_argument(
        "--cleanup-config",
        choices=CLEANUP_CONFIGS,
        help=f"the benchmark config (configs/tasks/cleanup/runner_defaults.json; default {CLEANUP_DEFAULT}; an evaluation's is its own)",
    )
    parser.add_argument("--human-rehearsal", action="store_true", help="collab: a free stand-in answers for the shared human")
    parser.add_argument("--talker", choices=("qwen", "scripted"), help="collab, a free robot, language on: who speaks")
    parser.add_argument(
        "--recipe",
        choices=("private", "public"),
        help="collab: public gives the robot the rules with the language on too (default private: OFF only)",
    )
    if robot_model:
        parser.add_argument(
            "--robot-max-cost-usd",
            type=float,
            help="collab, a paid robot: its spend cap per episode (default: the config's robot.max_cost_usd; 0: none)",
        )
    parser.add_argument(
        "--timing",
        choices=CLEANUP_TIMINGS,
        help="collab: the robot model's timing (default: the config's; charged: the world keeps moving while it thinks)",
    )
    parser.add_argument(
        "--human-endpoint",
        choices=CLEANUP_HUMAN_ENDPOINTS,
        help="collab, the Qwen person: local (QWEN_URL) or openrouter (the config's human.openrouter settings; paid)",
    )


def _standin_switch(args):
    """The evaluation's free stand-ins (command and campaign_prepare; one copy)."""
    if getattr(args, "condition", None) == PAIR_QWEN:
        args.robot_model, args.recipe = None, None
        args.human_rehearsal = os.environ.get("HRC_REHEARSAL") == "1" or getattr(args, "human_rehearsal", False)
    elif os.environ.get("HRC_REHEARSAL") == "1":
        args.robot_model, args.human_rehearsal = "scripted", True
    elif os.environ.get("HRC_IDLE_ROBOT") == "1":
        args.robot_model = "scripted"
    elif os.environ.get("HRC_HUMAN_STANDIN") == "1":
        args.human_rehearsal = True


def command(args):
    """benchmark_run's task hook: one episode's argv, environment and metadata."""
    if args.layout or args.pnp_fallback or args.setting:
        raise ValueError("cleanup takes its scene, task and settings from configs/tasks/cleanup/runner_defaults.json")
    spec = evaluation_spec(args)
    if spec:
        args.language, args.recipe = ("on" if spec["dialogue_enabled"] else "off"), "public"
        args.robot_model, args.cleanup_config = spec["robot_model"], spec["task_config"]
        if args.condition == PAIR_QWEN and spec["timing"] != "free":
            raise ValueError(f"cleanup {PAIR_QWEN} runs latency-free only (the latency-free evaluation modes)")
        _standin_switch(args)
    return cleanup_command(
        args.condition,
        args.out,
        args.seed,
        args.language,
        args.robot_model,
        args.human_policy,
        args.validate,
        getattr(args, "cleanup_config", None) or CLEANUP_DEFAULT,
        args.talker,
        args.timing,
        args.human_endpoint,
        args.recipe,
        args.robot_max_cost_usd,
        spec,
        getattr(args, "human_rehearsal", False),
        None if spec else reference_spec(args),
    )


def cleanup_errors(args) -> str | None:
    """Why a Kitchen Cleanup campaign's flags are invalid (None: valid). The scene, task and robot settings come from
    configs/tasks/cleanup/runner_defaults.json, so the sandwich's experiment, setting, layout and PnP flags do not apply."""
    if args.condition not in ("solo", "pair", "collab", PAIR_QWEN):
        return f"cleanup runs solo, pair, collab or {PAIR_QWEN}"
    evaluation = getattr(args, "evaluation", None)
    if (
        (args.experiment and not evaluation and args.condition not in ("solo", "pair"))
        or getattr(args, "variants", None)
        or args.setting
        or args.layout
        or args.pnp_fallback
        or (args.robot_api_model and not evaluation)
    ):
        return "cleanup takes its scene, task and robot settings from configs/tasks/cleanup/runner_defaults.json"
    if getattr(args, "human_endpoint", None) == "openrouter" and (
        args.condition not in MODEL_PERSON or getattr(args, "human_policy", None) == "engine"
    ):
        return "--human-endpoint openrouter is the Qwen person's in collab"
    if args.condition == PAIR_QWEN:
        if getattr(args, "timing", None) not in (None, "free"):
            return f"cleanup {PAIR_QWEN} runs latency-free only"
        if not args.language:
            return f"cleanup {PAIR_QWEN} needs --language on or off"
        if getattr(args, "talker", None) or getattr(args, "recipe", None):
            return f"cleanup {PAIR_QWEN}: no robot (no talker or recipe option)"
        if getattr(args, "human_policy", None) == "engine":
            return f"cleanup {PAIR_QWEN}: both persons are the Qwen human"
        return None
    if args.condition != "collab":
        if (args.language or getattr(args, "talker", None) or getattr(args, "timing", None)
                or getattr(args, "recipe", None)):
            return f"cleanup {args.condition}: no robot and no language channel"
        return None
    if getattr(args, "timing", None) and args.robot_model == "none":
        return "--timing needs a robot (none: no model to time)"
    if not args.language:
        return "cleanup collab needs --language on or off"
    if args.robot_model not in CLEANUP_ROBOTS:
        return f"cleanup robots: {', '.join(CLEANUP_ROBOTS)}"
    paid = _route(args.robot_model) in CLEANUP_PAID
    if getattr(args, "talker", None) and (paid or args.language != "on"):
        return "--talker is for a free robot's rehearsal with the language on"
    return None


def campaign_prepare(args, parser):
    """campaign_run's task hook: check the options once and resolve the settings each episode records."""
    try:
        args.evaluation = evaluation_spec(args)
    except ValueError as error:
        parser.error(str(error))
    if args.evaluation:
        args.language, args.recipe = ("on" if args.evaluation["dialogue_enabled"] else "off"), "public"
        args.timing, args.human_endpoint = args.evaluation["timing"], args.evaluation["qwen_endpoint"]
        args.cleanup_config = args.evaluation["task_config"]
        _standin_switch(args)
    message = cleanup_errors(args)
    if message:
        parser.error(message)
    name = getattr(args, "cleanup_config", None) or CLEANUP_DEFAULT
    config = (evaluation_config(args.evaluation, args.condition) if args.evaluation
              else runner_config(name, args.condition, reference_spec(args)))  # fmt: skip
    human = args.human_policy or config["conditions"][args.condition]["human_policy"]
    human_config = config.get("human") or {}
    endpoint = args.human_endpoint or human_config.get("endpoint", "local")
    send_seed = True
    if endpoint == "openrouter" and (args.condition not in MODEL_PERSON or human != "qwen"):
        if args.human_endpoint:
            parser.error("--human-endpoint openrouter is the Qwen person's in collab")
        endpoint = "local"
    if endpoint == "openrouter":
        send_seed = bool((human_config.get("openrouter") or {}).get("send_seed", False))
    elif human == "qwen" and not getattr(args, "human_rehearsal", False):
        if not os.environ.get("QWEN_URL"):
            parser.error("the Qwen person needs QWEN_URL, a running local server (or --human-endpoint openrouter)")
        requests.get(os.environ["QWEN_URL"].rstrip("/") + "/health", timeout=10).raise_for_status()
    timed = args.condition == "collab" and args.robot_model != "none"
    return dict(
        config_name=name,
        human=human,
        endpoint=endpoint,
        send_seed=send_seed,
        timing=(args.timing or config["timing"]) if timed else None,
    )


def campaign_env(args, context, env):
    """Scenes compile once per campaign from the captured code."""
    env["CLEANUP_SCENE_CACHE"] = str(args.out / "scene_cache")


def campaign_args(args, context):
    """Options each episode's benchmark_run receives."""
    argv = []
    if getattr(args, "cleanup_config", None) and not getattr(args, "evaluation", None):
        argv += ["--cleanup-config", args.cleanup_config]
    if args.condition == PAIR_QWEN:
        argv += ["--language", args.language]
        if getattr(args, "human_rehearsal", False):
            argv.append("--human-rehearsal")
        if args.human_endpoint:
            argv += ["--human-endpoint", args.human_endpoint]
    if args.condition == "collab":
        argv += ["--language", args.language, "--robot-model", args.robot_model]
        if args.talker:
            argv += ["--talker", args.talker]
        if getattr(args, "human_rehearsal", False):
            argv.append("--human-rehearsal")
        if args.timing:
            argv += ["--timing", args.timing]
        if args.recipe:
            argv += ["--recipe", args.recipe]

        if args.human_endpoint:
            argv += ["--human-endpoint", args.human_endpoint]
    if args.human_policy:
        argv += ["--human-policy", args.human_policy]
    return argv


def campaign_record(args, context, out):
    """Fields added to each episode's process.json."""
    human, collab = context["human"], args.condition == "collab"
    return dict(
        benchmark=str(out / "benchmark.json"),
        language=args.language,
        recipe=(args.recipe or "private") if collab else None,
        robot_model=args.robot_model if collab else None,
        rehearsal=os.environ.get("HRC_REHEARSAL") == "1",
        human_rehearsal=bool(getattr(args, "human_rehearsal", False)),
        robot_api_model=None,
        human_model=None,
        timing=context["timing"],
        human_policy=human,
        human_endpoint=context["endpoint"] if human == "qwen" else None,
        qwen_url=os.environ.get("QWEN_URL") if human == "qwen" and context["endpoint"] == "local" else None,
        seed_scope=cleanup_seed_scope(
            human, args.robot_model if collab else None, context["endpoint"] or "local", context["send_seed"]
        ),
    )


def campaign_finish(args, context, out):
    """Score the finished episode: run_metrics writes metrics.json, or the reason it could not."""
    sys.path.insert(0, str(ROOT))
    from cooke.evaluation.run_metrics import write_metrics

    write_metrics(out)
