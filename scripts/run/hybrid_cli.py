from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parse_args(description, root, scenario, script):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--shared-plate-guard",
        action="store_true",
        help="Experimental shared plate reservation; records executor refusals, changes scheduling",
    )
    parser.add_argument(
        "--sauce-clearance", action="store_true", help="Lift sauce carry above bread rack before transit"
    )
    parser.add_argument(
        "--adaptive-human-placement", action="store_true", help="Geometry-aware carry and closed-loop flat placement"
    )
    parser.add_argument("--human-scheduler", choices=("legacy", "greedy"), default="legacy")
    parser.add_argument("--human-task-times", type=Path)
    parser.add_argument("--score-calibration", type=Path)
    parser.add_argument(
        "--validate-only", action="store_true", help="Build and render scene and candidate filter without model calls"
    )
    parser.add_argument("--seed", type=int, default=0, help="the person model's sampling seed (logged)")
    parser.add_argument("--human-mode", choices=("B",), default="B", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("candidates",), default="candidates")
    parser.add_argument("--scenario", default=str(scenario), help="scene file (default: canonical sandwich task)")
    parser.add_argument("--script", default=str(script), help="recipe file (default: canonical sandwich task)")
    parser.add_argument(
        "--robot-model",
        default="scripted",
        choices=(
            "astra",
            "sol-openrouter",
            "gemini-openrouter",
            "opus-openrouter",
            "fable-openrouter",
            "scripted",
        ),
    )
    parser.add_argument("--robot-max-cost-usd", type=float, default=5.0)
    parser.add_argument(
        "--decision-images-only",
        action="store_true",
        help="render model inputs at decision ticks; save 10 Hz qpos for offline videos",
    )
    parser.add_argument(
        "--task-information",
        choices=("public-recipe", "private-recipe"),
        default="public-recipe",
        help="Recipe visibility; use --dialogue-enabled/--no-dialogue-enabled to select communication independently",
    )
    parser.add_argument("--benchmark-setting", "--setting", choices=("private", "shared"))
    parser.add_argument("--dialogue-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--human-only", action="store_true")
    parser.add_argument(
        "--human-recipe-engine",
        action="store_true",
        help="Solo diagnostic: engine chooses goal-correct skills; no model calls",
    )
    parser.add_argument("--qwen-endpoint", choices=("local", "openrouter"), default="local")
    parser.add_argument("--human-rehearsal", action="store_true", help="a free stand-in answers for the shared human")
    parser.add_argument("--qwen-max-cost-usd", type=float, default=1.0)
    parser.add_argument("--qwen-reasoning", choices=("on", "off"), default="off")
    parser.add_argument("--human-max-tokens", type=int, default=400)
    parser.add_argument("--qwen-reasoning-tokens", type=int, default=None)
    parser.add_argument("--qwen-sampling", type=json.loads, default=None)
    parser.add_argument("--qwen-provider", type=json.loads, default=None)
    parser.add_argument("--qwen-send-seed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--pnp-fallback", action="store_true", help="Retry failed, empty-handed transfers with shared-world PnP Replay"
    )
    parser.add_argument("--skill-check", default=None, help="human_skills summary.json (reach table)")
    parser.add_argument("--qwen-url", default=None, help="--qwen-endpoint local: the person's server URL")
    parser.add_argument("--qwen-model", default=None, help="the person's model label (local: required)")
    parser.add_argument("--person-style", default=None,
                        help="the private-recipe card's talk style (default: the script's person.style, else "
                             "disclosure; passive = old runs)")  # fmt: skip
    parser.add_argument("--sim-cap-s", type=float, default=300.0)
    parser.add_argument("--robot-replan-s", type=float, default=0.0)
    parser.add_argument(
        "--robot-image-max-bytes",
        type=int,
        default=0,
        help="JPEG byte limit per observation image; zero retains quality 85",
    )
    parser.add_argument("--obstruction-mode", choices=("policy", "quiet"), default="policy")
    parser.add_argument("--review-completion", action="store_true")
    parser.add_argument("--robot-calls", type=int, default=60)
    parser.add_argument(
        "--at-robot-call-cap",
        choices=("stop", "freeze"),
        default="stop",
        help="stop: the robot's spent call budget ends the episode (default). freeze: no more robot calls, its arms "
        "hold still and it stays silent while the person continues until served or another cap",
    )
    parser.add_argument("--human-decisions", type=int, default=100)
    parser.add_argument("--idle-ask-s", type=float, default=5.0)
    parser.add_argument("--wall-cap-min", type=float, default=150.0)
    parser.add_argument(
        "--no-avatar", dest="avatar", action="store_false", help="the bare GR1 look (default: the avatar)"
    )
    parser.add_argument("--timing", choices=("free", "charged"), default="free",
                        help="free: the world waits while the robot's model thinks; charged: it keeps moving")  # fmt: skip
    parser.add_argument("--robot-goal", default=None, help="the robot's instruction (default: the reference goal)")
    parser.add_argument("--person-views", choices=("grid", "head"), default="grid",
                        help="grid: head + both wrists + top (the reference); head: his head camera only")  # fmt: skip
    parser.add_argument("--robot-camera3", action="store_true", help="a 4th robot view: the layout's camera_3")
    parser.add_argument("--rung", default=None,
                        help="the instruction rung recorded for the robot goal (I1/I2/I3)")  # fmt: skip
    parser.add_argument("--no-skill-check", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--human-prompt", default=None, help="a person prompt profile (default: none)")
    parser.add_argument("--robot-prompt", default=str(root / "configs/prompts/robot/comm_on.yaml"))
    parser.add_argument("--robot-api-model", default=None)
    parser.add_argument(
        "--initial-order", choices=("human_first", "robot_first", "simultaneous"), default="human_first"
    )
    parser.add_argument("--initial-gap-s", type=float, default=0.0)
    parser.add_argument("--human-wake-message", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--robot-wake-message", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wake-skill-end", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--human-wake-obstruction", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--human-wake-dependency", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--state-hz", type=float, default=10.0)
    parser.set_defaults(human_timing="freeze")
    from cooke.runtime.run_spec import load_experiment

    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--experiment", type=Path)
    selected, _ = preliminary.parse_known_args()
    if selected.experiment:
        parser.set_defaults(**load_experiment(selected.experiment))
    args = parser.parse_args()
    if os.environ.get("HRC_HUMAN_STANDIN") == "1" and not args.human_only:
        args.human_rehearsal = True
    from cooke.runtime.run_spec import benchmark_setting

    args.benchmark_setting, args.task_information, args.dialogue_enabled = benchmark_setting(
        args.benchmark_setting, args.task_information, args.dialogue_enabled
    )
    os.environ["ROBOT_TALK"] = "on" if args.dialogue_enabled else "off"
    from cooke.runtime.run_schedule import DecisionSchedule

    DecisionSchedule(args.initial_order, args.initial_gap_s)
    if args.idle_ask_s <= 0 or args.state_hz <= 0 or args.robot_replan_s < 0:
        parser.error("idle interval/state_hz must be positive; robot interval must be nonnegative")

    if args.adaptive_human_placement:
        parser.error("--adaptive-human-placement was retired after failed simulation checks; use the common executor")
    if args.human_recipe_engine and not args.human_only:
        parser.error("--human-recipe-engine currently requires --human-only")
    if args.qwen_endpoint == "local" and not (args.qwen_url and args.qwen_model):
        parser.error("--qwen-endpoint local needs --qwen-url and --qwen-model")
    return args
