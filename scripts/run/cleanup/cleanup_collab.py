"""Kitchen Cleanup episode, a person and the model-driven robot together (the H-R condition).

The scene is cleanup_run.py's solo scene (cleanup_common: the GR1 person, the dual I2RT YAM rig of the layout, every
prop), settled 1 s. The **person** is cleanup_run's: CleanupSkills played by the 10 ms control ticks and CleanupAgent's
decisions (the core State Engine's executable set; ``--human-policy engine``: its baseline policy, zero model calls;
``qwen``: tasks/cleanup/collab.CollabQwenSelector, by default on the local Qwen server at QWEN_URL, free;
``--human-endpoint openrouter``, opt-in and paid: the H+R evaluation's human model on OpenRouter, ``qwen/qwen3.5-27b``
with thinking on (the 9B until the model change), ``--human-*`` flags, defaults
cleanup_collab.PERSON_OPENROUTER), with
the reach check of the pair runner. The **robot** is model_robot.ModelRobotControl on the YAM (RoboProbe's ``move_eef``
interface, its three cameras at 640 x 480, the timing below; ``--robot-model scripted``:
the free stand-in carrying the mayonnaise to its side's bin; ``perturb``: the free perturbing robot
(tasks/cleanup/perturb.PerturbRobot: seeded, it makes the situations the paid robot left the table in, odd
hand-overs, wrong places, knocks, moved tools, a parked arm, through its arms where they reach and as logged scene
edits where they cannot; ``--perturb-seed``, ``--perturb-plan``; perturbations.json), a diagnostic of the person;
``gemini-openrouter``: Argon, paid, behind the gates
below (``astra``: GPT-6 Astra the same way, the H+R evaluation, explicit caching); ``none``: no robot, the solo baseline through this loop). Holdings: the person's welds (set_carrier) and the
robot's fingers (two finger bodies of one hand on an object, tasks/cleanup/collab.RobotHands, set_robot_hands).

Information boundary (task README section 5): the person always gets ``cleanup.rules.instructions(spec, "person")``;
the robot, with ``--language on``, only the job in general terms (ROBOT_GOAL_ON: a clean-up after making sandwiches)
and the person's lines, with ``off`` the same rules as its recipe (read once in the goal; each turn's instruction line
points back to it) and no talk. Never facts, goal status or destinations. The person is not told what the robot knows
or can do.

Keeping out of each other's way (decision level, the shared blocked_rule): only what the robot holds
(its jaws on it now) is occupied for the person's decisions; its area, a hand held over a destination and what it
touched recently no longer keep his tasks waiting. ``--robot-contacts physical`` (default): the person's and the
robot's bodies collide (cleanup_common install_contact_policy ``robot_root``); ``passthrough``: as cleanup_run (the
person's body passes through the rig).

Keeping out of its way (motion level; cleanup_collab.PersonSpaceGuard over the SharedSpaceGuard /
SharedSpaceYield, as hybrid_run wires them): each tick the person's next 0.25 s and his prepared clip are checked
against the robot's live geometry (its arms and what they hold); in the way, his task clock pauses with the grasp kept
(the hold target is his measured pose), and the clip resumes after 0.3 s of stable clearance, reconnected from any
drift. The shared blocked_rule: paused 1 s, his model is asked (a busy turn with ``obstruction`` in what he sees: wait,
ask the robot to move with ON, or stop the job), again at the idle interval or after the wait he chose; a job paused
15 s in all is given up (recovery, other work). No ready-made lines, no back-away. TakeFromRobot is exempt.
CLEANUP_SPACE_GUARD=0: off. Every person-robot contact episode is logged with who moved into whom (S1 human_robot
``by_cause``).

Hand-overs: the person may take what the robot has held still within reach for 3 s (TakeFromRobot,
cleanup.skills.plan_take; offered whenever a robot is at the table, the robot's area aside, while that arm plays no
motion); a robot hand holding what the person's hand now holds too opens (the robot's release on pull, a hand-over
controller's reflex its notes describe: cleanup_collab.RELEASE_NOTE), logged as ``handovers``. With ON the person may
also lay a tool at its hand-off spot for the robot (PassTool).

Timing (``--timing``, model_robot.TIMING_MODES; the person's own decisions always freeze physics, run_spec's only human
mode): ``free`` (the default), the world waits while the robot's model thinks; ``charged`` (the team's main condition,
hybrid_run.py's), the world and the person keep moving while it thinks and each answer takes effect at sim t_issue + its
measured latency, never earlier (the call blocks the wall clock only, SyncWorker); ``fixed`` (``--robot-latency-s S``,
for validation), at t_issue + S whatever the call took. The robot's images and observation are of t_issue, its motion
and its ``say`` start at t_apply (trace.jsonl's decision rows carry both). What the robot holds still while it thinks is
not held out to the person (TakeFromRobot's TAKE_OFFER_S counts the stillness of its hold turns, as with free timing);
an answer still in flight when the episode ends is logged as an ``unapplied`` trace row and counted in the robot's
calls and cost. Taking from the robot is a job the person's model chooses (TakeFromRobot), never a forced take.

Per tick: stop checks, the person's decision (idle and due), the talk delivery (at once, as on every task), the robot's update
(a call blocks on its render and its model; its answer applies at once or, charged, once due), the person's skill
update, the joint targets (the person's hold joints, then the robot's actuators from its executor), the physics
substeps, the effects, one pass over the contacts (robot holders, touches, person-robot contacts), the observation, the
knock tracker and the attribution ledger, the finished task, the video frame, ``episode_partial.json`` every 60 s of
sim.

Stops (always followed by the metrics): ``goal_reached`` (every goal fact for ``--success-hold-s``, default 1 s
(SUCCESS_HOLD_S; the evaluation passes settings.yaml's 2 s), the person idle, nothing held),
(an idle person waits for the time limit),
``sim_cap``, ``wall_cap``, ``robot_<call_cap|cost_cap|cache_guard|errors|render_failed|cost_unknown|gave_up>``
(``--on-robot-end stop``, default; ``continue`` carries on with the robot holding still; ``freeze``, the evaluation,
carries on with the robot stopped at once where it is, model_robot.robot_limit), ``both_stopped`` (the person's
``--human-decisions`` reached, he is idle and the robot's run has ended; the cap alone stops only his decisions),
(no ``recovery_failed``, ``blocked`` or ``blocked_holding`` stop: a failed put-down is tried again,
the hand opening where it is or another put-down, however many recoveries came before; only success or the time
limit ends a run, as on every task), ``infra_error_person`` (the Qwen server, or OpenRouter, failing),
``person_call_cap`` / ``person_cost_cap`` (the OpenRouter person's ``--human-max-calls`` / ``--human-max-cost-usd``),
``infra_error_robot_images`` (the robot says it gets no images), ``signal:<NAME>`` (SIGTERM / SIGUSR1 / SIGINT),
``stalled`` (no sim progress for STALL_S, 900 s, of wall time outside model calls: metrics written, exit 3), ``error:<Type>``
(with error.txt), ``preflight_failed``.

Paid runs (``--robot-model`` one of PAID_MODELS: ``gemini-openrouter``, ``astra``, ``opus-openrouter``, ``fable-openrouter``): the
preflight aborts before any call without the key file (its existence and mode only), with a negative cost cap (0: no
cap), with the cache guard off (``--no-cache-guard``; not checked in the H+R evaluation, whose settings switch the guard
off, nor with ``--cache-mode none``, which needs a history window instead), with an unhealthy local Qwen server (when
the person uses it), or with task words in the ON texts. The spend meter refuses a call once the spend plus the largest
of the last three costs reaches the cap, and stops the run on a call without a cost that no price list prices
(``robot_cost_unknown``). The OpenRouter person (``--human-endpoint openrouter``, any robot) is gated the same way: the
key file (metadata only) and a positive call cap and cost cap, checked before its first request; its own spend meter (a
reserve of the last three costs) and call count stop the episode at either cap.

Writes <out>/episode.json (atomically, on every exit path), episode_partial.json, condition.json, preflight.json,
decisions.jsonl, tasks.jsonl, person_inputs.jsonl (Qwen), person_calls.jsonl (the OpenRouter person: one row per
request with its tokens, cost, latencies, provider, finish reason, answer and reasoning), facts.jsonl (every change of
the observed fact set, cleanup_common.FactLog, for the offline scorer cleanup_score.py), engine_events.json,
human_motion.json, final_state.npz, messages.json (ON), robot/ (model_robot's run folder: trace, prompts, frames,
summary), error.txt (an exception), episode.mp4 (--video).

  srun -c 8 --mem=48G -t 180 env PYTHONPATH=.:scripts/run MUJOCO_GL=egl \\
      LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \\
      PYTHONUNBUFFERED=1 .venv/bin/python scripts/run/cleanup/cleanup_collab.py --out logs/cleanup/collab_x \\
      --robot-model scripted --human-policy engine --language off --sim-cap 120 --video
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cleanup_common as cc  # noqa: E402
from cleanup_run import DECIDE_S, KNOCK_M, PAIR_CAMERA as COLLAB_CAMERA, _stats  # noqa: E402
from cooke.robot.model_robot import SyncWorker  # noqa: E402,F401  shared copy (runner.SyncWorker)

SUCCESS_HOLD_S = 1.0
STALL_S = 900.0
PARTIAL_EVERY_S = 60.0
PERSON_ERROR_RATE = 0.10
PERSON_ERROR_STREAK = 3
ARM_MOVING_MPS = 0.01
NOTE_TROUBLE_CALLS = 2
HANDOVER_SET_DOWN = os.environ.get("CLEANUP_HAND_TO_HAND") != "1"
RELEASE_AGAIN_S = 1.0
END_LOWER_OVER = 0.008
OPEN_COMMANDED, OPEN_MEASURED = 0.99, 0.97
PREFIX = "prop_"
VLA_MODELS = tuple(f"{b}{m}" for b in ("molmoact2", "pi05")
                   for m in ("", "+planner", "+astra"))


def cs_poll_s() -> float:
    """cleanup.seat.POLL_S (= DECIDE_S): how often an idle person's offers are looked at."""
    from cooke.tasks.cleanup.seat import POLL_S

    return POLL_S


def paid_route(robot):
    """The paid route a robot bills (its own, or a VLA mode-b robot's agent); the robot itself otherwise."""
    from cooke.robot.model_robot_vla import agent_route

    return agent_route(robot) or robot


PAID_MODELS = {
    "gemini-openrouter": "google/gemini-4-argon",
    "astra": "openai/gpt-6-astra",
    "opus-openrouter": "anthropic/claude-opus-5.5",
    "fable-openrouter": "anthropic/claude-fable-5.2",
}
IMAGE_TROUBLE = re.compile(
    r"(image|camera|view)s?\b[^.]{0,40}\b(not coming|aren't coming|missing|not found|file-not-found|unavailable"
    r"|can't load|cannot load|failed to load|not load|no camera)|no camera (view|image)|can't see the camera",
    re.I,
)
ROBOT_END = dict(call_cap="robot_call_cap", spend_cap="robot_cost_cap", cache_guard="robot_cache_guard",
                 errors="robot_errors", render_failed="robot_render_failed", cost_unknown="robot_cost_unknown",
                 plan_limit="robot_plan_limit")  # fmt: skip
PERTURB_CALLS = 3000
TIMINGS = {
    "free": "free: physics frozen while either model decides",
    "charged": "charged: the world and the person keep moving while the robot's model thinks; each answer applies at "
    "sim t_issue + its measured latency, never earlier; physics frozen while the person decides",
    "fixed": "fixed: the world and the person keep moving while the robot's model thinks; each answer applies at sim "
    "t_issue + {latency:g} s, the world waiting for a later one; physics frozen while the person decides",
}


def timing_text(timing: tuple) -> str:
    """condition.json's ``timing`` for (mode, latency): the mode first, then what it means (TIMINGS)."""
    mode, latency = timing
    return TIMINGS[mode].format(latency=latency if latency is not None else float("nan"))


DECISION_ROWS = ("decision", "unapplied")


class IdleRobot:
    """hybrid_run.IdleRobot: ``--robot-model none``, the rig holds where it is (cleanup_run's solo) and asks nothing."""

    run = None
    runs = ()
    finished = True
    executor = None
    instructions = notes = ""
    max_calls = 0

    def update(self, targets):
        pass

    def finish(self, *args):
        return {"llm_calls": 0, "decisions": 0}


def own_bin(spec: dict, item: str) -> str:
    """The robot's side's place of ``item``'s destination group (the ``_r`` member)."""
    from cooke.tasks.cleanup import rules as cr

    if item not in spec["objects"]:
        return "none"
    places = cr.members(spec, spec["objects"][item]["dest"])
    return next((p for p in places if p.endswith("_r")), places[0])


STANDIN_ITEMS = ("mayonnaise_2", "hot_sauce", "fork", "sauce_bowl_7", "sauce_bowl_4", "ketchup")


def standin_default(spec: dict) -> str:
    """The first of STANDIN_ITEMS the task has (v11 has none of v10's but the ketchup)."""
    return next((n for n in STANDIN_ITEMS if n in spec["objects"]), STANDIN_ITEMS[0])


def standin_choice(robot, spec: dict) -> tuple[str, str, dict]:
    """(item, destination, why) for the scripted stand-in: the first of STANDIN_ITEMS whose hover and grasp poses
    (StandIn's: top-down, 10 cm over / 5 mm under its centre of mass, by the arm nearest it) the planner reaches."""
    import numpy as np

    info = robot._privileged("")
    items, mounts, probe = info["items"], info["mounts"], info["reachable"]
    tried = {}
    for item in STANDIN_ITEMS:
        if item not in items:
            continue
        p = np.asarray(items[item], float) - [0.0, 0.0, 0.005]
        arm = min(("left", "right"), key=lambda a: float(np.linalg.norm(np.asarray(mounts[a])[:2] - p[:2])))
        tried[item] = dict(arm=arm, hover=bool(probe(arm, p + [0.0, 0.0, 0.10])), grasp=bool(probe(arm, p)))
        if tried[item]["hover"] and tried[item]["grasp"]:
            cls = spec["objects"][item]["class"]
            dest = own_bin(spec, item) if cls == "sauce_bottle" else (
                own_bin(spec, "fork") if cls == "utensil" else own_bin(spec, "side_plate_0"))  # fmt: skip
            return item, dest, tried
    item = standin_default(spec)
    return item, own_bin(spec, item), tried


def hold_out_arg(text: str) -> tuple[str | None, list[float]]:
    """``--standin-hold-out [ITEM:]X,Y,Z`` -> (item or None, [x, y, z])."""
    item, _, point = text.rpartition(":")
    xyz = [float(v) for v in point.split(",")]
    if len(xyz) != 3:
        raise argparse.ArgumentTypeError(f"{text!r}: [ITEM:]X,Y,Z")
    return item or None, xyz


def pretty(spec: dict, name: str) -> str:
    """A thing as the person names it: an object's or a tool's label, else its key in words ("(robot's side)" for
    ``_r``)."""
    label = (spec["objects"].get(name) or spec["tools"].get(name) or {}).get("label")
    if label:
        return label
    side = name.endswith("_r")
    words = (name[:-2] if side else name).replace("_", " ")
    return f"{words} (robot's side)" if side else words


def refusal_kind(text: str) -> str:
    """What a refused move_eef was refused for (model_robot._refuse texts)."""
    t = str(text).lower()
    if "would touch the person" in t:
        return "person_in_the_way"
    if "planner status: collision" in t:
        return "collision"
    if "unreachable" in t:
        return "unreachable"
    if "playout cap" in t or "split it" in t:
        return "too_long"
    if "only move_eef" in t:
        return "give_up"
    return "invalid_target"


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.exit(run(args))


def parse_args(argv=None):
    """The runner's flags (``argv``: None, the command line), checked against each other."""
    from cooke.tasks.cleanup import rules as cr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", type=Path, default=cc.DEFAULT_LAYOUT)
    ap.add_argument("--task-dir", type=Path, default=cr.TASK_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preference", default=None, help="the household's sorting profile (task.yaml; default A)")
    ap.add_argument("--robot-model", choices=("none", "scripted", "perturb", *PAID_MODELS, *VLA_MODELS),
                    default="scripted")
    ap.add_argument("--perturb-seed", type=int, default=None,
                    help="--robot-model perturb: the seed of its disturbances (default: --seed, else 0)")  # fmt: skip
    ap.add_argument("--perturb-plan", default=None, metavar="KIND:OBJECT[:k=v,...]@T;...",
                    help="--robot-model perturb: a fixed list of disturbances instead of the seed's "
                         "(cleanup_perturb.parse_plan), for a reproduction")  # fmt: skip
    from cooke.runtime.run_spec import robot_effort

    ap.add_argument("--robot-effort", default=robot_effort(),
                    help="the paid robot's reasoning effort (default: configs/benchmark/settings.yaml robot.effort)")
    ap.add_argument("--robot-image-window", default=None, help="keep,step of the provider's image window (none: off)")
    ap.add_argument("--robot-text-window", default=None, help="keep,step of the native history's text window")
    ap.add_argument("--robot-text-trim", action="store_true", help="trim old turns' joint angles and calibration")
    ap.add_argument("--robot-reasoning-trim", action="store_true", help="drop old replies' reasoning (native)")
    ap.add_argument("--robot-api-model", default=None, help="the OpenRouter model id (the chat API)")
    ap.add_argument("--cache-guard", action=argparse.BooleanOptionalAction, default=True,
                    help="a paid robot's cache guard (--no-cache-guard: recorded, never stops the robot)")
    ap.add_argument("--cache-mode", choices=("native", "implicit", "explicit-fixed", "none", "explicit"), default="implicit",
                    help="prompt caching (model_robot_providers.CACHE_MODES; implicit: Argon on OpenRouter caches "
                         "a prompt's prefix from ~12-16k tokens on; explicit: Astra's breakpoints)")  # fmt: skip
    ap.add_argument("--robot-history-turns", type=int, default=40,
                    help="the robot's conversation: the latest this many turns at least (0: all of them)")
    ap.add_argument("--robot-history-step", type=int, default=20,
                    help="... the first one shown moving this many turns at a time (append-only between moves)")
    ap.add_argument("--robot-image-turns", type=int, default=1,
                    help="the latest observation turns whose camera images the robot gets (eef_abs_x5.IMAGE_HORIZON 2)")
    ap.add_argument("--robot-replan-s", type=float, default=0.0, help="periodic decisions, in simulation seconds (0: after each motion)")
    ap.add_argument("--robot-image-max-bytes", type=int, default=0, help="JPEG byte limit per camera image (0: none)")
    ap.add_argument("--robot-infra-retries", type=int, default=0, help="provider errors tolerated before the robot stops")
    ap.add_argument("--robot-prompt", default=None,
                    help="the H+R evaluation: this prompt instead of the cleanup's notes, no idle hold, and a robot that "
                         "stays still when its run ends")
    ap.add_argument("--success-hold-s", type=float, default=SUCCESS_HOLD_S, help="how long the goal must stay met")
    ap.add_argument("--language", choices=("on", "off"), default="off")
    ap.add_argument("--recipe", choices=("private", "public"), default="private",
                    help="public: the robot gets the household's rules with --language on too (OFF always has them), "
                         "so ON and OFF differ only in the talk")  # fmt: skip
    ap.add_argument("--human-policy", choices=("engine", "qwen"), default="engine")
    ap.add_argument("--talker", choices=("qwen", "scripted", "none"), default=None,
                    help="who speaks for the person with --language on (default: qwen with --human-policy qwen)")
    ap.add_argument("--qwen-url", default=os.environ.get("QWEN_URL", ""), help="the local server's base URL")
    ap.add_argument("--seed", type=int, default=None,
                    help="the Qwen person's sampling seed, sent with every request (default: the server's, 0; "
                         "OpenRouter: only with --human-send-seed)")  # fmt: skip
    ap.add_argument("--human-endpoint", choices=("local", "openrouter"), default="local",
                    help="where the Qwen person's model runs: local (QWEN_URL, free) or openrouter (paid)")  # fmt: skip
    ap.add_argument("--human-model", default=None, help="openrouter: the model id (default qwen/qwen3.5-27b)")
    ap.add_argument("--human-reasoning", choices=("on", "off"), default=None, help="openrouter: thinking (default on)")
    ap.add_argument("--human-reasoning-tokens", type=int, default=None,
                    help="openrouter, reasoning on: a reasoning budget (default none: max_tokens bounds "
                         "it)")  # fmt: skip
    ap.add_argument("--human-max-tokens", type=int, default=None,
                    help="openrouter: the completion budget, reasoning included (default 32768)")  # fmt: skip
    ap.add_argument("--human-sampling", type=json.loads, default=None, metavar="JSON",
                    help="openrouter: the sampling (default the model card's thinking profile: temperature 1.0, top_p "
                         "0.95, top_k 20, presence_penalty 1.5; no min_p or repetition_penalty)")  # fmt: skip
    ap.add_argument("--human-provider", type=json.loads, default=None, metavar="JSON",
                    help="openrouter: the provider routing (default alibaba, then deepinfra)")  # fmt: skip
    ap.add_argument("--human-send-seed", action=argparse.BooleanOptionalAction, default=None,
                    help="openrouter: send --seed with every request (default no: the routed providers ignore "
                         "it)")  # fmt: skip
    ap.add_argument("--human-max-calls", type=int, default=None,
                    help="openrouter: the person's requests per episode at most (default 800; the episode "
                         "stops)")  # fmt: skip
    ap.add_argument("--human-max-cost-usd", type=float, default=None,
                    help="openrouter: the person's spend cap per episode (default 2; the episode stops)")  # fmt: skip
    ap.add_argument("--human-timeout-s", type=float, default=None,
                    help="openrouter: one request's timeout (default 300 s; transient failures are "
                         "retried)")  # fmt: skip
    ap.add_argument("--robot-calls", type=int, default=150)
    ap.add_argument("--robot-max-cost-usd", type=float, default=10.0,
                    help="the robot's spend cap (0: uncapped; the spend is still metered)")
    ap.add_argument("--sim-cap", type=float, default=900.0)
    ap.add_argument("--human-slowdown", type=float, default=1.0,
                    help="the person's reach and grip times x this (cleanup_run.py's); <1 is faster")
    ap.add_argument("--wall-cap", type=float, default=23400.0)
    ap.add_argument("--human-decisions", type=int, default=400)
    ap.add_argument("--shared-human", action="store_true",
                    help="the person is the shared QwenHuman (camera grids, thinking and tokens as the other tasks)")
    ap.add_argument("--human-rehearsal", action="store_true",
                    help="with --shared-human: a free stand-in answers in place of the model, for a test run")
    ap.add_argument("--on-robot-end", choices=("stop", "continue", "freeze"), default="stop")
    ap.add_argument("--timing", choices=tuple(TIMINGS), default="free",
                    help="the robot model's timing (module docstring): free, the world waits while it thinks; charged, "
                         "the world keeps moving and each answer applies at sim t_issue + its latency; fixed, at "
                         "t_issue + --robot-latency-s")  # fmt: skip
    ap.add_argument("--robot-latency-s", type=float, default=None,
                    help="--timing fixed: the sim seconds every answer applies after its call was made")  # fmt: skip
    ap.add_argument("--robot-contacts", choices=("physical", "passthrough"), default="physical")
    ap.add_argument("--robot-camera3", action="store_true", help="a 4th robot camera: the layout's camera_3")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--state-hz", type=float, default=10.0,
                    help="the recorded render states (states/, the board videos' source; replay_grid); 0: none")  # fmt: skip
    ap.add_argument("--evaluation", action="store_true",
                    help="the H+R evaluation (benchmark --eval-mode): no cache guard")  # fmt: skip
    ap.add_argument("--only", default="", help="debugging: offer the person only these tasks (comma list)")
    ap.add_argument("--inject-error-at", type=float, default=None, help="testing: raise an error at this sim time")
    ap.add_argument("--standin-hold-out", type=hold_out_arg, default=None, metavar="[ITEM:]X,Y,Z",
                    help="testing (--robot-model scripted): the stand-in takes ITEM (a sauce bottle; default the first "
                         "of STANDIN_ITEMS) and holds it out at this world point until the person takes it (the "
                         "hand-over test), instead of putting it away")  # fmt: skip
    args = ap.parse_args(argv)
    lang = args.language == "on"
    if args.talker is None:
        args.talker = "qwen" if lang and args.human_policy == "qwen" else "none"
    if lang and not (args.human_policy == "qwen" and args.talker in ("qwen", "scripted") or args.talker == "scripted"):
        ap.error("--language on needs --human-policy qwen (the person talks), or --talker scripted for plumbing")
    if not lang and args.talker != "none":
        ap.error("--talker needs --language on (off: no channel)")
    if args.talker == "qwen" and args.human_policy != "qwen":
        ap.error("--talker qwen needs --human-policy qwen")
    if lang and args.robot_model == "none":
        ap.error("--language on needs a robot to talk to")
    keys = ("model", "reasoning", "reasoning_tokens", "max_tokens", "sampling", "provider", "send_seed", "max_calls",
            "max_cost_usd", "timeout_s")  # fmt: skip
    person = {k: getattr(args, f"human_{k}") for k in keys}
    args.person = None
    if args.human_endpoint == "openrouter":
        if args.human_policy != "qwen":
            ap.error("--human-endpoint openrouter is the Qwen person's (--human-policy qwen)")
        from cooke.tasks.cleanup.collab import person_settings

        try:
            args.person = person_settings(**person)
        except ValueError as exc:
            ap.error(str(exc))
    elif any(v is not None for v in person.values()):
        ap.error("--human-model, --human-reasoning*, --human-max-*, --human-sampling, --human-provider, "
                 "--human-send-seed and --human-timeout-s are for --human-endpoint openrouter")  # fmt: skip
    if args.human_policy == "qwen" and args.human_endpoint == "local" and not args.qwen_url and not args.human_rehearsal:
        ap.error("--human-policy qwen needs QWEN_URL / --qwen-url (the local server's base URL), or the opt-in "
                 "--human-endpoint openrouter")  # fmt: skip
    if args.standin_hold_out is not None and args.robot_model != "scripted":
        ap.error("--standin-hold-out is for --robot-model scripted")
    if (args.perturb_seed is not None or args.perturb_plan is not None) and args.robot_model != "perturb":
        ap.error("--perturb-seed / --perturb-plan are for --robot-model perturb")
    if args.timing == "fixed":
        if args.robot_latency_s is None or not (math.isfinite(args.robot_latency_s) and args.robot_latency_s >= 0):
            ap.error("--timing fixed needs --robot-latency-s S (sim seconds, >= 0)")
    elif args.robot_latency_s is not None:
        ap.error("--robot-latency-s is for --timing fixed")
    if args.timing != "free" and args.robot_model == "none":
        ap.error(f"--timing {args.timing} needs a robot (--robot-model none: no model to time)")
    if args.robot_model == "perturb":
        args.robot_calls = max(args.robot_calls, PERTURB_CALLS)
    return args


def run(args) -> int:
    return run_episode(Collab(args))


def run_episode(ep) -> int:
    from cooke.tasks.cleanup import collab as ccl

    signals = ep.signals = ccl.SignalStop().install()
    code = 0
    try:
        ep.setup()
        ep.watchdog()
        ep.stop = ep.loop()
    except ccl.StopRun as exc:
        ep.stop = exc.reason
        code = 2 if exc.reason == "preflight_failed" else 0
    except cc.PhysicsFailure as failure:
        ep.stop, ep.physics_failure, code = failure.stop, failure.record, 1
        ep.error = failure.record["message"]
    except BaseException as exc:  # noqa: BLE001  every exit path writes the metrics
        if isinstance(exc, KeyboardInterrupt):
            ep.stop = "signal:SIGINT"
        else:
            ep.stop, code = f"error:{type(exc).__name__}", 1
            ep.error = f"{type(exc).__name__}: {exc}"[:2000]
            try:
                (ep.out / "error.txt").write_text(traceback.format_exc())
            except OSError:
                pass
            traceback.print_exc()
    finally:
        signals.disarm()
        ep.finish()
        signals.restore()
    return code


class Collab:
    """One H-R episode: its setup, loop and metrics (module docstring). Every field the metrics read exists from the
    start, so a run that failed anywhere still writes its episode.json."""

    def __init__(self, args):
        self.args, self.out, self.wall0 = args, args.out, time.time()
        self.lang = args.language == "on"
        self.recipe = getattr(args, "recipe", "private") == "public"
        self.shared_robot = bool(getattr(args, "robot_prompt", None))
        mode = getattr(args, "timing", None) or "free"
        self.timing = (mode, getattr(args, "robot_latency_s", None) if mode == "fixed" else None)
        turns = int(getattr(args, "robot_history_turns", 0) or 0)
        self.history = (turns, int(getattr(args, "robot_history_step", 1) or 1)) if turns > 0 else None
        self.image_turns = int(getattr(args, "robot_image_turns", 2) or 2)
        self.stop = self.error = None
        self.physics_failure = None
        self.physics_guard = None
        self.success, self.completion, self.success_since = False, None, None
        self.spec = self.model = self.data = self.engine = self.effects = self.skills = self.agent = None
        self.selector = self.robot = self.robot_summary = self.protocol = self.talker = self.standin = None
        self.perturb = None
        self.hands = self.contacts = self.knocks = self.ledger = None
        self.condition, self.preflight_report = {}, None
        self.t0, self.clock = None, None
        self.hold, self.tasks, self.recoveries = {}, [], []
        self.before = self.places_before = None
        self.handled, self.others = set(), set()
        self.idle_since, self.last_idle_reason = None, "none"
        self.human_ready = False
        self.decisions, self.decisions_counted, self.refusals = 0, 0, 0
        self.person = dict(active_s=0.0, idle_s=0.0, waiting_s=0.0, waiting_for_robot_s=0.0, no_task_s=0.0)
        self.robot_time = dict(active_s=0.0, idle_s=0.0, hold_s=0.0, thinking_s=0.0)
        self.both_active_s = 0.0
        self.progress_timeline, self.place_start, self.start_progress = [], {}, None
        self.memory = None
        self.busy_note = None
        self.robot_view = dict(left=None, right=None, moving=False, hands={})
        self.actor = "person"
        self.open_jobs = None
        from cooke.tasks.cleanup import lost as cleanup_lost

        self.lost, self.dead_end = None, cleanup_lost.DeadEnd()
        self.seat = self.make_seat()
        self.robot_occ = set()
        self.robot_touch_t: dict[str, float] = {}
        self.arm_state: dict = {}
        self.robot_end, self.robot_image_trouble, self.note_trouble = None, None, 0
        self.robot_hold: dict = {}
        self.robot_lines_seen, self.robot_decisions_seen = 0, 0
        self.pan_seen, self.stain_seen, self.towel_last = {}, {}, {}
        self.contact = dict(ticks=0, episodes=0, max_depth_mm=0.0, first_t=None, last_t=None, touching=False)
        self.contact_log = None
        self.space, self.person_paused, self.pause_reason = None, False, None
        self.robot_geoms: list[int] = []
        self.obstruction = None
        self.blocked_note = None
        self.handovers, self.released_at = [], {}
        self.still_since: dict[str, float] = {}
        self.still_thinking: dict[str, float] = {}
        self.unapplied = []
        self.waits_for_robot = []
        self.guarded = []
        self.robot_start_pose: dict | None = None
        self.end_queue, self.end_log = None, []
        self.said = {}
        self.in_call, self.progress_wall, self.finished_once = 0, time.time(), False
        self.finish_lock = threading.Lock()
        self.dlog = self.tlog = self.plog = self.flog = self.frames = None
        self.recorder = None
        self.next_partial = PARTIAL_EVERY_S
        self.signals = None

    human_dir = "human"
    message_wake_gap_s = 0.0
    wake_pending = False
    top_azimuth = 180.0

    def seat_seed(self):
        """The sampling seed his model calls carry (the Qwen H-H runner: seed + 1000 * seat)."""
        return getattr(self.args, "seed", None)

    def message_wakes(self, t: float, heard) -> bool:
        """Whether the partner's lines wake him this tick (an idle person decides at once, a busy one answers in a
        talk-only turn): new lines at once, or, with a wake gap, lines still unread once the gap since his last wake
        is over."""
        seat = self.seat
        if heard:
            self.wake_pending = True
        if not seat.inbox:
            self.wake_pending = False
        last = getattr(seat, "message_wake_t", -math.inf)
        if not self.wake_pending or t - last < self.message_wake_gap_s - 1e-9:
            return False
        self.wake_pending, seat.message_wake_t = False, float(t)
        return True

    def wording(self) -> dict:
        """The shared selector's partner wording and dialogue labels; none: the H-R texts as they are."""
        return {}

    def make_seat(self):
        from cooke.tasks.cleanup import seat as cs
        from cooke.tasks.cleanup.person import IDLE_ASK_S

        return cs.robot_seat(self, DECIDE_S, IDLE_ASK_S)

    @property
    def block_clock(self):
        return self.seat.block_clock

    @property
    def robot_said(self) -> list:
        """The partner's lines he heard and has not been shown yet (the seat's inbox), as his model sees them."""
        return [dict(t=round(x.t - self.t0, 1), text=x.text) for x in self.seat.inbox]

    def setup(self):
        import mujoco
        import numpy as np

        from cooke.kitchen.effects.cleanup import CleanupEffects
        from cooke.robot.kitchen_robots import finger_owner
        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import rules as cr
        from cooke.tasks.cleanup.agent import (
            REACH_FAR_M,
            CleanupAgent,
            FactMemory,
            reach_check,
        )
        from cooke.tasks.cleanup.skills import CleanupSkills
        from cooke.tasks.cleanup.state import CleanupState

        a, out = self.args, self.out
        spec = cr.load_spec(a.task_dir, preference=a.preference)
        compiled = cc.compile_scene(a.layout)
        model, data, objects = cc.load_scene(compiled, a.layout)
        self.spec = spec = cr.fit_layout(spec, objects)
        self.model, self.data, self.objects, self.compiled = model, data, objects, compiled
        self.engine = engine = CleanupState(model, data, spec, objects)
        self.effects = effects = CleanupEffects(model, data, spec, engine.crumb_names, objects)
        engine.set_effects(effects)
        if getattr(a, "resume", None) is None:
            cc.jitter_crumbs(model, data, engine, a.seed)
        cc.settle(model, data, 1.0, observers=[lambda dt: (effects.update(dt), engine.observe())])
        engine.capture_start()
        self.t0 = float(data.time)
        self.physics_guard = cc.PhysicsGuard(model, data, time_origin_s=self.t0, out=a.out)
        self.skills = skills = CleanupSkills(model, data, engine, objects, effects=effects,
                                              pass_tools=a.language == "on",
                                              take_from_robot=a.robot_model != "none" and not HANDOVER_SET_DOWN,
                                              slowdown=a.human_slowdown)  # fmt: skip
        skills.recovery_spots = {}
        skills.scene.actor_label = "person"
        skills.scene.robot_offer_s = self.offer_s
        self.seat.executor = skills
        engine.set_carrier(lambda: {n: ("person", side[0]) for n, side in skills.human.attached.items()})
        self.hands = ccl.RobotHands()
        engine.set_robot_hands(self.hands.holders)
        skills.human.update(self.hold)
        base = data.xpos[model.body("base").id].copy()
        rot = data.xmat[model.body("base").id].reshape(3, 3)
        skills.rest_pinch = {s: base + rot @ np.array([0.30, y, 0]) for s, y in (("l", 0.16), ("r", -0.16))}
        for p in skills.rest_pinch.values():
            p[2] = skills.scene.top(skills.scene.plate) + 0.15
        if a.only:
            keep = set(a.only.split(","))
            skills.tasks = {t: d for t, d in skills.tasks.items() if t in keep}
        self.said = ccl.said_jobs(spec, skills.tasks)
        physical = a.robot_contacts == "physical" and a.robot_model != "none"
        self.contact_info = cc.install_contact_policy(model, [skills], exclude=effects.excluded_contacts(),
                                                      tools=cc.passing_items(spec),
                                                      robot_root="robot_rig" if physical else None)  # fmt: skip
        self.contact["mode"] = "physical" if physical else "passthrough"
        paid = paid_route(a.robot_model) in PAID_MODELS
        person = self.person_settings()
        qwen_why = "skipped"
        if a.human_policy == "qwen" and person is None and not a.human_rehearsal:
            from cooke.human.human_policy import server_healthy

            qwen_why = server_healthy(a.qwen_url.rstrip("/") + "/generate", timeout_s=120.0)
        from cooke.agents.openrouter_provider import team_robot_endpoint

        openrouter_robot = paid and not team_robot_endpoint()
        guard_on = bool(a.cache_guard)
        gates = dict(paid=openrouter_robot, cap_usd=a.robot_max_cost_usd, cache_guard=guard_on,
                     key=ccl.key_file_check() if openrouter_robot else None, qwen=qwen_why,
                     cache_mode=a.cache_mode if paid else None,
                     history=self.history, evaluation=bool(getattr(a, "evaluation", False)),
                     person=None if person is None or a.human_rehearsal
                     else dict(key=ccl.key_file_check(), max_calls=person["max_calls"], max_cost_usd=person["max_cost_usd"]))  # fmt: skip
        first = ccl.preflight(leak=None, **gates)
        if not first["ok"]:
            self.preflight_report = first
            cc.dump(out / "preflight.json", first)
            print("PREFLIGHT FAILED", json.dumps(first["checks"]), flush=True)
            raise ccl.StopRun("preflight_failed")
        if a.human_policy == "qwen":
            chat = None if a.shared_human else self.person_chat(person) if person is not None else None
            self.selector = self.shared_human(person, skills) if a.shared_human else ccl.CollabQwenSelector(
                a.qwen_url, spec, self.lang, context=self.person_context, on_call=self._model_call,
                seed=getattr(a, "seed", None), chat=chat,
                send_seed=person["send_seed"] if person is not None else True,
                max_calls=person["max_calls"] if person is not None else None,
                call_log=out / "person_calls.jsonl" if person is not None else None,
            )  # fmt: skip
            (out / "person_system.txt").write_text(self.selector.system)
            if person is not None:
                (out / "person_schema.json").write_text(json.dumps(self.selector.schema, indent=1))
        else:
            self.selector = "engine"
        self.seat_person()
        reach = reach_check(engine, spec, model, data, stance=cc.stance_of(skills), far=REACH_FAR_M)
        self.agent = CleanupAgent("person", skills, engine, spec, selector=self.selector, reach=reach)
        self.agent.memory = self.memory = FactMemory()
        from cooke.runtime.run_schedule import require_human_first

        require_human_first()
        self.robot = self.build_robot(paid)
        leak = None
        if self.lang and self.robot is not None and a.robot_model != "none":
            leak = ccl.audit_robot_texts(spec, True, ccl.robot_goal(spec, True, self.recipe), self.robot.instructions,
                                         self.robot.schema, self.robot.turn_instruction, recipe=self.recipe)  # fmt: skip
        self.preflight_report = ccl.preflight(leak=leak, **gates)
        cc.dump(out / "preflight.json", self.preflight_report)
        if not self.preflight_report["ok"]:
            print("PREFLIGHT FAILED", json.dumps(self.preflight_report["checks"]), flush=True)
            raise ccl.StopRun("preflight_failed")
        if self.lang:
            from cooke.runtime import talk_channel

            self.protocol = ccl.TalkProtocol(talk_channel.channel())
            self.talker = ccl.ScriptedTalker(spec) if a.talker == "scripted" else None
        prefix = spec["crumbs"]["prefix"]
        self.tracked = [n for n, r in engine.records.items() if r["free"] and not n.startswith(prefix)]
        self.task_objects = [n for n in self.tracked if n in spec["objects"] or n in spec["tools"]]
        finger_hand = {}
        for g in range(model.ngeom):
            owner = finger_owner((model.body(int(model.geom_bodyid[g])).name or "").lower())
            if owner is not None and owner[1].startswith("yam_"):
                finger_hand[g] = (owner[1].rsplit("_", 1)[1], int(model.geom_bodyid[g]))
        rig = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_rig")
        board = engine.board
        self.contacts = ccl.ContactPass(model, {n: engine.records[n]["geoms"] for n in self.tracked}, robot_root=rig,
                                        person_root=model.body("base").id, finger_hand=finger_hand,
                                        align_geoms=engine.records[board]["geoms"] if board else ())  # fmt: skip
        self.knocks = ccl.KnockTracker(self.tracked, places=[n for n in self.tracked if n in spec["places"]],
                                       knock_m=KNOCK_M)  # fmt: skip
        self.ledger = ccl.AttributionLedger(spec, crumb_zone=engine.crumb_zone)
        self.contact_log, self.obstruction = ccl.ContactLog(), ccl.Obstruction()
        from cooke.tasks.cleanup import lost as cleanup_lost
        from cooke.tasks.cleanup.state import WORKTOP_Z

        self.lost = cleanup_lost.LostObjects(WORKTOP_Z)
        self.space = self.build_space_guard(rig if physical else -1)
        self.joint_actuators = {}
        for u in range(model.nu):
            if model.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_JOINT:
                self.joint_actuators.setdefault(model.joint(int(model.actuator_trnid[u, 0])).name, []).append(u)
        engine.observe()
        self.start_progress = engine.progress()
        self.place_start = {p: engine._box(p)[2].copy() for p in cr.bodied_places(spec) if engine.records[p]["free"]}
        self.ledger.update(0.0, engine.facts())
        self.memory.update(0.0, engine.facts())
        self.progress_timeline = [dict(t=0.0, done=self.start_progress["done"],
                                       work_done=self.start_progress["work_done"])]  # fmt: skip
        self.condition = self.condition_block()
        cc.dump(out / "condition.json", self.condition)
        if a.video:
            avatar = compiled.parent / "scene_avatar.mjb"
            _, self.frames = cc.video_writer(model, out / "episode.mp4", avatar=avatar, camera=COLLAB_CAMERA)
        if getattr(a, "state_hz", 0) > 0:
            from cooke.runtime.episode_runtime import Recorder

            avatar = compiled.parent / "scene_avatar.mjb"
            render = mujoco.MjModel.from_binary_path(str(avatar)) if avatar.exists() else None
            if render is not None and (render.nq, render.nmocap) != (model.nq, model.nmocap):
                print(f"render model nq {render.nq} != physics nq {model.nq}: saving the physics model only", flush=True)
                render = None
            self.recorder = Recorder(out, model, state_hz=a.state_hz)
            self.recorder.save_model(render)
            self.recorder.state(data, force=True)
        self.dlog = (out / "decisions.jsonl").open("w", buffering=1)
        self.tlog = (out / "tasks.jsonl").open("w", buffering=1)
        self.plog = (out / "person_inputs.jsonl").open("w", buffering=1) if a.human_policy == "qwen" else None
        self.flog = cc.FactLog(out / "facts.jsonl")
        self.flog.update(0.0, engine.facts())
        self.clock = float(data.time)

    def seat_person(self) -> None:
        """The seat's policy and, for the model person only, the own-stall exit and hold ladder (cleanup.seat). The
        shared human's model call goes through the seat (PersonSeat.decide: QwenHuman.decide, unchanged)."""
        from cooke.tasks.cleanup import seat as cs

        seat, sel = self.seat, self.selector
        cs.model_person(seat, not isinstance(sel, str))
        seat.policy = getattr(sel, "q", None)
        if seat.policy is not None:
            sel.decide = seat.decide

    def person_settings(self) -> dict | None:
        """The OpenRouter person's settings (parse_args: cleanup_collab.person_settings of the ``--human-*`` flags);
        None for the local server and the engine person."""
        a = self.args
        if getattr(a, "human_policy", None) != "qwen" or getattr(a, "human_endpoint", "local") != "openrouter":
            return None
        return getattr(a, "person", None)

    def shared_human(self, person, skills):
        """The person on the shared QwenHuman: same request, images, thinking and token settings as the other tasks."""
        from types import SimpleNamespace

        from cooke.tasks.cleanup import person as ch
        from cooke.human import human_policy as hp
        from cooke.human.human_views import HumanViews

        a, out = self.args, self.out / self.human_dir
        out.mkdir(exist_ok=True)
        catalogue = dict(skills.tasks)
        client = None
        wording = self.wording()
        noun = {k: v for k, v in wording.items() if k == "partner_noun"}
        if a.human_rehearsal:
            client = ch.RehearsalClient(self.lang)
        elif person is not None:
            client = hp.OpenRouterClient(person["model"], "candidates", list(catalogue), person["max_cost_usd"],
                                         reasoning=person["reasoning"], reasoning_tokens=person["reasoning_tokens"],
                                         sampling=person["sampling"], provider=person["provider"],
                                         send_seed=person["send_seed"], **noun)  # fmt: skip
        views = None

        def camera_grids():
            nonlocal views
            if views is None:
                views = HumanViews(SimpleNamespace(model=self.model, data=self.data, view=None), out / "frames")
                views.top_azimuth = self.top_azimuth
            return views()

        return ch.SharedHumanSelector(
            out, self.spec, self.lang, catalogue=catalogue, context=self.person_context, views=camera_grids,
            url=a.qwen_url.rstrip("/") + "/generate" if a.qwen_url else None, client=client, on_call=self._model_call,
            seed=self.seat_seed(), run_seed=getattr(a, "seed", None), max_new_tokens=(person or {}).get("max_tokens", 400),
            sampling=(person or {}).get("sampling"), max_calls=(person or {}).get("max_calls"), robot_timing=a.timing,
            **wording,
        )  # fmt: skip

    def person_chat(self, person: dict):
        """The OpenRouter person's openrouter_chat.OpenRouterChat (it reads the key here, past the preflight): the
        settings, its own spend meter (a reserve of the last three costs, as the robot's), plain messages (no cache
        marks), qwen3.5-27b's list prices for a reply without a cost."""
        from cooke.agents import openrouter_provider as orp
        from cooke.agents.openrouter_chat import OpenRouterChat
        from cooke.tasks.cleanup import collab as ccl

        meter = orp.SpendMeter(person["max_cost_usd"], reserve_calls=3)
        return OpenRouterChat(model=person["model"], max_tokens=person["max_tokens"], reasoning=person["reasoning"],
                              reasoning_tokens=person["reasoning_tokens"], sampling=person["sampling"],
                              provider=person["provider"], cache="none", meter=meter, timeout_s=person["timeout_s"],
                              prices=ccl.PERSON_PRICES)  # fmt: skip

    def build_robot(self, paid: bool):
        import mujoco

        from cooke.robot import eef_interface as ex  # noqa: F401
        from cooke.robot import model_robot as mr
        from cooke.robot import model_robot_eef as me
        from cooke.runtime import talk_channel
        from cooke.robot.kitchen_robots import arm_drive, finger_drive
        from cooke.tasks.cleanup import collab as ccl
        from cooke.kitchen.scene_layout import (
            LAYOUT_DIR,
            read_layout,
            scenario_kitchen_layout,
        )

        a, model, data, spec = self.args, self.model, self.data, self.spec
        if a.robot_model == "none":
            return IdleRobot()
        os.environ["ROBOT_TALK"] = "on" if self.lang else "off"
        os.environ[mr.RUN_ID_ENV] = "robot"
        me.CONTACT_TEXT = "default" if self.shared_robot else "neutral"
        talk_channel.channel().reset()
        klayout = LAYOUT_DIR / scenario_kitchen_layout(read_layout(Path(a.layout)))
        avatar = self.compiled.parent / "scene_avatar.mjb"
        render_model = mujoco.MjModel.from_binary_path(str(avatar)) if avatar.exists() else None
        graspable = mr.robot_graspable_bodies(model, PREFIX)
        standin = provider = cameras = None
        perturb = a.robot_model == "perturb"
        if a.robot_model == "scripted":
            standin = dict(item=standin_default(spec), destination=own_bin(spec, standin_default(spec)))
            if a.standin_hold_out is not None:
                from cooke.robot import model_robot_providers as mp

                provider = mp.make_provider("scripted", None, **standin)
        elif perturb:
            from cooke.tasks.cleanup import perturb as ccp

            seed = getattr(a, "perturb_seed", None)
            seed = (getattr(a, "seed", None) or 0) if seed is None else seed
            provider = self.perturb = ccp.PerturbRobot(seed=seed, plan=getattr(a, "perturb_plan", None))
            cameras = ccp.NoCameras()
        elif paid:
            from cooke.agents import openrouter_provider as orp
            from cooke.robot import model_robot_providers as mp

            meter = None if self.shared_robot else orp.SpendMeter(a.robot_max_cost_usd, reserve_calls=3,
                                                                  require_cost=True)  # fmt: skip
            provider = mp.make_provider(paid_route(a.robot_model), self.out / "robot", max_cost_usd=a.robot_max_cost_usd,
                                        cache_mode=a.cache_mode, effort=a.robot_effort, meter=meter,
                                        api_model=a.robot_api_model, **mr.history_settings(a))  # fmt: skip
        controller = SimpleNamespace(mj_model=model, mj_data=data, episodes=None, pouring=None, fixtures=None,
                                     dt=cc.TICK)  # fmt: skip
        from cooke.robot.model_robot_vla import control_factory

        robot = control_factory(a.robot_model, "cleanup")(
            controller, "yam", "scripted" if perturb else a.robot_model, finger=finger_drive("yam", "real"),
            arm=arm_drive("yam", "real"),
            graspable_bodies=graspable, root=self.out, scenario=str(a.layout), kitchen_layout=klayout,
            max_calls=a.robot_calls,
            render_model=render_model, human_camera=a.robot_camera3, timing=self.timing,
            max_cost_usd=a.robot_max_cost_usd, goal=ccl.robot_goal(spec, self.lang, self.recipe),
            require_recording=False, worker=SyncWorker(), standin=standin, provider=provider, cameras=cameras,
            effort=a.robot_effort if paid or a.robot_model in VLA_MODELS else None,
            turn_instruction=ccl.turn_instruction(self.lang, self.recipe, self.shared_robot),
            history=self.history, image_turns=self.image_turns,
            idle_hold_s=0.0 if getattr(a, "robot_prompt", None) else talk_channel.TALK_HOLD_S,
            replan_s=getattr(a, "robot_replan_s", 0.0), image_max_bytes=getattr(a, "robot_image_max_bytes", 0),
            infra_retries=getattr(a, "robot_infra_retries", 0),
            cache_guard=paid, cache_guard_enabled=a.cache_guard,
            settings=dict(experiment="kitchen_cleanup H-R", language=a.language, recipe=a.recipe,
                          preference=spec.get("preference"),
                          contacts=a.robot_contacts, cache_mode=a.cache_mode if paid else None,
                          human_policy=a.human_policy, talker=a.talker,
                          history=None if self.history is None else list(self.history),
                          image_turns=self.image_turns, robot_model=a.robot_model),
        )  # fmt: skip
        if getattr(a, "robot_prompt", None):
            from cooke.runtime.run_spec import prompt_profile

            robot.policy_instructions = prompt_profile(a.robot_prompt, robot.policy_instructions)[0]
        else:
            robot.policy_instructions += "\n" + ccl.robot_policy_notes(self.lang)
        if a.robot_camera3:
            robot.render.fixed[me.HUMAN_CAMERA] = me.layout_camera_pose(model, data, Path(a.layout), "camera_3")
            robot.policy_instructions += "\n" + ccl.CAMERA3_NOTE
        from cooke.robot import model_robot_vla as mrv

        if mrv.seat_planner(a.robot_model) and not perturb:
            from cooke.robot import vla_robot_seat

            mrv.attach_seat(robot, vla_robot_seat.CleanupSummary(self.engine))
        if perturb:
            self.perturb.bind(robot, self.engine, spec, self.hands, self.skills,
                              lambda: float(self.data.time) - self.t0)  # fmt: skip
            self.standin = dict(perturb_seed=self.perturb.seed, plan=ccp.plan_rows(self.perturb.plan))
            print(json.dumps(dict(perturb=self.standin)), flush=True)
            return robot
        robot.render = ccl.SyncedRobotCameras(robot.render, model)
        if a.robot_model == "scripted":
            item, dest, tried = standin_choice(robot, spec)
            robot.standin_spec = dict(item=item, destination=dest)
            if provider is not None:
                held, at = a.standin_hold_out
                bottles = [n for n in STANDIN_ITEMS if (spec["objects"].get(n) or {}).get("class") == "sauce_bottle"]
                item = held or next(n for n in bottles if n in self.engine.records)
                provider.standin = ccl.HoldOutStandIn(item, at, robot)
                provider.metadata = dict(provider.standin.metadata, route="local")
                dest = f"held out at {at} (world)"
            self.standin = dict(item=item, destination=dest, probed=tried)
            print(json.dumps(dict(standin=self.standin)), flush=True)
        return robot

    def person_label(self) -> str | None:
        """The person's model as condition.json and person_usage name it (None: the engine person)."""
        if getattr(self.args, "human_policy", None) != "qwen":
            return None
        person = self.person_settings()
        return "qwen3.5-9b (local)" if person is None else f"{person['model']} (openrouter)"

    def person_block(self) -> dict | None:
        """Where the person's model runs and every setting its requests carry (condition.json ``person_model``); the
        key is never part of it. None: the engine person (no model)."""
        from cooke.tasks.cleanup import collab as ccl

        a = self.args
        if getattr(a, "human_policy", None) != "qwen":
            return None
        seed = getattr(a, "seed", None)
        person = self.person_settings()
        if person is None:
            return dict(endpoint="local", url_kind="local server (QWEN_URL base)", max_new_tokens=220,
                        seed_sent=seed is not None, cost="free")  # fmt: skip
        return dict(endpoint="openrouter", **person, seed_sent=person["send_seed"] and seed is not None,
                    structured_output="strict json_schema (cleanup_collab.person_schema; person_schema.json)",
                    prices_usd_per_token=dict(ccl.PERSON_PRICES),
                    prices_note="for a reply without a cost only (an estimate); the recorded cost is OpenRouter's",
                    key="the OpenRouter key file (OPENROUTER_KEY_FILE, else ~/.config/openrouter/api_key): its "
                        "metadata checked by the preflight; never recorded",
                    source="Cleanup model-person settings resolved for this run")  # fmt: skip

    def condition_block(self) -> dict:
        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import rules as cr

        a, spec = self.args, self.spec

        def rel(p):
            p = Path(p).resolve()
            return str(p.relative_to(cc.REPO)) if p.is_relative_to(cc.REPO) else str(p)

        return dict(
            condition="H-R" if a.robot_model != "none" else "solo (robot none)", people=1, robot=a.robot_model,
            human_slowdown=a.human_slowdown,
            robot_model=(a.robot_api_model or PAID_MODELS.get(a.robot_model, a.robot_model)) if a.robot_model in PAID_MODELS
            else a.robot_model, language=a.language, recipe=a.recipe,
            talker=a.talker,
            human_policy=a.human_policy, model=self.person_label(), person_model=self.person_block(),
            seed=getattr(a, "seed", None),
            preference=spec.get("preference"), layout=rel(a.layout), task_dir=rel(a.task_dir), only=a.only or None,
            information=dict(person="cleanup_rules.instructions(spec, 'person'): the rules and the sorting",
                             robot_goal=ccl.robot_goal(spec, self.lang, self.recipe),
                             robot_turn_instruction=ccl.turn_instruction(self.lang, self.recipe, self.shared_robot),
                             robot_recipe_lines=len(cr.instructions(spec, "robot", language=self.lang and not self.recipe)),
                             robot_never="facts, goal status, GT destinations"),
            timing=timing_text(self.timing) if a.robot_model != "none" else TIMINGS["free"],
            robot_timing=None if a.robot_model == "none" else dict(mode=self.timing[0], latency_s=self.timing[1]),
            person_timing="freeze", tick_s=cc.TICK,
            dt=float(self.model.opt.timestep), decide_every_s=DECIDE_S, success_hold_s=getattr(a, "success_hold_s", SUCCESS_HOLD_S),
            physics=cc.shared_physics.record(self.model),
            sim_cap_s=a.sim_cap, wall_cap_s=a.wall_cap, robot_calls=a.robot_calls,
            robot_max_cost_usd=a.robot_max_cost_usd if paid_route(a.robot_model) in PAID_MODELS else None,
            cache_mode=a.cache_mode if paid_route(a.robot_model) in PAID_MODELS else None, on_robot_end=a.on_robot_end,
            robot_history=None if self.history is None else dict(
                turns_at_least=self.history[0], step=self.history[1], image_turns=self.image_turns,
                note="the robot's prompt carries its latest turns (eef_abs_x5.history_window), append-only between "
                     "the window's moves: long enough for Argon's implicit cache (~12-16k tokens), bounded so the "
                     "cached prefix does not grow without end"),
            human_decisions=a.human_decisions, robot_cameras=["cam_head", "cam_left_wrist", "cam_right_wrist"]
            + (["cam_corner_left (layout camera_3)"] if a.robot_camera3 else []),
            collision_policy=self.contact_info, robot_contacts=self.contact["mode"], scripted_standin=self.standin,
            keep_apart=dict(occupied="item/<n>: held by the robot (its jaws on it now); blocked_rule",
                            area=None, hand_over=None),
            holders=dict(person="skill executor welds", robot="two finger bodies of one hand within 1 mm, grace "
                         f"{ccl.HOLD_GRACE_S:g} s ({ccl.HOLD_TOUCH_S:g} s while touching)"),
            proxies=["sweep: crumbs under the moving, lowered bristles carried with them (cleanup_effects.SweepEffect)",
                     "a held cleaning tool passes through movable objects (it never knocks them; the effects do its "
                     "work)",
                     "wipe: stain points rubbed by the pressed, moving towel (cleanup_effects.WipeEffect)",
                     "grasp (person): kinematic weld within 4.5 cm of the grab point (human_skills); the robot's are "
                     "contact and friction only",
                     "hand-over to the person: the robot's hand opens only when the robot commands it (the H+R "
                     "evaluation, as on every task)" if getattr(self, "shared_robot", False) else
                     "hand-over to the person: the robot's hand opens once the person's holds what it holds (release "
                     "on pull, described in the robot's notes)"],
            start_progress=self.start_progress,
        )  # fmt: skip

    def _model_call(self, on: bool) -> None:
        self.in_call += 1 if on else -1
        if not on:
            self.progress_wall = time.time()

    def build_space_guard(self, rig: int):
        """The person's motion admitted against the robot's live geometry each tick (cleanup_collab.PersonSpaceGuard
        over shared_plate_guard's SharedSpaceGuard / SharedSpaceYield, as hybrid_run wires them; SPACE_GUARD): the
        rig's collision geoms are the space it occupies (not what it holds: a towel held out to him blocked the plate
        he carried past it for 50 s, perturb_g3 507). Interactions are not bound (hybrid_run binds them): a grasp
        rejected for a robot finger near the hand would refuse every hand-over.
        A stub (never paused) without a physical robot or with CLEANUP_SPACE_GUARD=0."""
        from cooke.tasks.cleanup import collab as ccl

        if rig < 0 or not ccl.SPACE_GUARD:
            return ccl.PersonSpaceGuard(None, None)
        from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

        model = self.model
        mask = ccl.subtree_mask(model, rig)
        self.robot_geoms = [g for g in range(model.ngeom)
                            if mask[g] and (model.geom_contype[g] or model.geom_conaffinity[g])]  # fmt: skip
        guard = SharedSpaceGuard(model, self.data, [self.skills.human], other_geoms=self.robot_geoms,
                                 bind_interactions=False)  # fmt: skip
        space = ccl.PersonSpaceGuard(guard, SharedSpaceYield(guard), give_up_s=math.inf)
        from cooke.evaluation.retract_rule import RetractRelief

        if self.seat.retract is None:
            self.seat.retract = RetractRelief(held_time_only=True)
        space.retract_relief = self.seat.retract
        return space

    def person_step(self, t: float):
        """5. the person's skill: the guard's admission of his next motion (paused: the task clock stops, the hold
        target is the measured pose with the grasp kept), then the skill's tick."""

        from cooke.tasks.cleanup import collab as ccl

        skills = self.skills
        cur = skills.current
        task_key = (cur["task"], cur["t_start"]) if cur else None
        exempt = cur is None or cur["task"].startswith(ccl.GUARD_EXEMPT)
        if self.space.guard is not None and not exempt:
            skills.prepare(self.clock)
        self.person_paused, self.pause_reason, target = self.space.step(skills, self.hold, self.clock, cc.TICK,
                                                                        task_key, t, exempt=exempt)  # fmt: skip
        seat = self.seat
        seat.pause_reason = self.pause_reason
        seat.block_step(t, self.pause_reason)
        if cur is not None:
            self.open_jobs = None
        seat.stall_step(t, self.pause_reason)
        row = skills.update(self.hold, cc.TICK, execution_time=self.clock, paused=self.person_paused)
        if target is not None:
            self.hold.update(target)
        return row

    def own_put_down(self) -> str | None:
        """The own-stall exit: Cleanup's own put-down of what he holds (CleanupSkills.recover: a Recover_<item> job,
        recorded as every recovery). None when started, else why not."""
        refused = self.skills.recover()
        return refused if refused is not None or self.skills.current is not None else "nothing in a hand to put down"

    def own_release(self) -> str | None:
        """The hold ladder's last rung: the hand opens where it is (CleanupSkills.drop). None when started."""
        return self.skills.drop()

    def stall_event(self, event: dict) -> None:
        print(json.dumps(cc.jsonable(dict(event, actor=self.actor))), flush=True)

    def partner_use(self) -> tuple[set, set]:
        """(occupied, in_flight) for his decision: what the partner holds (blocked_rule: only that blocks a job) and
        the partner's running jobs (a robot has none)."""
        return set(self.robot_occ), set()

    def partner_holds(self) -> set:
        return set(self.hands.held)

    def say(self, line: str, now: float, ask=None) -> bool:
        """His line onto the channel under his seat's label."""
        return self.protocol.person_says(line, now, ask, speaker=self.seat.label)

    def person_context(self) -> dict:
        from cooke.tasks.cleanup import collab as ccl

        out = dict(robot=dict(self.seat.partner.observed()))
        ob = self.obstruction.observation(float(self.data.time) - self.t0) if self.obstruction else None
        if ob:
            out["obstruction"] = ob
        if self.blocked_note:
            out["blocked"] = self.blocked_note
        if self.lang:
            mine = [m for m in self.protocol.sent if m["speaker"] == self.seat.label][-3:] if self.protocol else []
            jobs = ccl.remaining_jobs(self.spec, self.engine.facts(), self.said)
            said = [dict(t=round(m["said_t"] - self.t0, 1), text=m["text"]) for m in mine]
            out.update(robot_said=list(self.robot_said), remaining_jobs=jobs, you_said_recently=said)
        if self.busy_note:
            out["busy"] = self.busy_note
        return out

    def loop(self) -> str:

        from cooke.tasks.cleanup import collab as ccl
        from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos

        model, data, engine, skills = self.model, self.data, self.engine, self.skills
        sub = max(1, round(cc.TICK / model.opt.timestep))
        while True:
            t = float(data.time) - self.t0
            self.progress_wall = time.time()
            stop = self.stop_check(t)
            if stop is not None:
                return stop
            self.robot_end_step(t)
            self.person_decide(t)
            self.talk_step(t)
            self.blocked_decide(t)
            targets = self.robot_control_step()
            running = skills.current is not None
            row = self.person_step(t)
            q = data.qpos.copy()
            for name, value in self.hold.items():
                q[model.jnt_qposadr[model.joint(name).id]] = value
            ctrl = calc_mujoco_ctrl_from_qpos(model, q)
            for joint, value in targets.items():
                for u in self.joint_actuators.get(joint, ()):
                    ctrl[u] = value
            if self.recorder is not None:
                self.recorder.activity("human", data.time, **ccl.person_activity(
                    skills, self.pause_reason if self.person_paused else None))
            for _ in range(sub):
                skills.before_physics(self.hold, self.clock, paused=self.person_paused)
                data.ctrl[:] = ctrl
                self.physics_guard.step()
                if not self.person_paused:
                    self.clock += float(model.opt.timestep)
                skills.after_physics()
            if self.recorder is not None:
                self.recorder.state(data)
            self.effects.update(cc.TICK)
            scan = self.contacts.scan(data)
            t = float(data.time) - self.t0
            self.hands.update(t, scan["finger"], open_sides=self.open_hands(), pushes=scan["finger_push"])
            self.robot_release_step(t)
            engine.observe()
            self.track_offers(t)
            snap = engine.snapshot()
            self.track(t, scan, snap.facts)
            goal_now = engine.goal(snapshot=snap).satisfied is True
            if self.flog is not None:
                self.flog.update(t, snap.facts)
            self.account(t, running, goal_now)
            stop = None
            if row is not None and row["task"] == "Recover_make_way":
                self.tlog.write(json.dumps(cc.jsonable(dict(recovery=True, t_end=round(t, 2), task=row["task"],
                                                            actor="person", motion_ok=row.get("motion_ok"),
                                                            error=row.get("motion_error")))) + "\n")  # fmt: skip
            elif row is not None and row["task"].startswith("Recover_"):
                self.recoveries.append(dict(t_end=round(t, 2), task=row["task"], actor="person",
                                            motion_ok=row.get("motion_ok"), error=row.get("motion_error")))  # fmt: skip
                self.tlog.write(json.dumps(cc.jsonable(dict(recovery=True, **self.recoveries[-1]))) + "\n")
                if row.get("needs_recovery"):
                    self.recovery_failed(row)
            elif row is not None:
                stop = self.finish_task(row, t)
            if stop is not None:
                return stop
            if self.frames is not None:
                self.frame(t)
            if t >= self.next_partial:
                self.next_partial += PARTIAL_EVERY_S
                self.write_partial()
            held = bool(skills.human.attached) or bool(self.hands.held)
            if goal_now and skills.current is None and not held:
                self.success_since = t if self.success_since is None else self.success_since
                if t - self.success_since >= getattr(self.args, "success_hold_s", SUCCESS_HOLD_S) - 1e-9:
                    self.success, self.completion = True, round(self.success_since, 2)
                    return "goal_reached"
            else:
                self.success_since = None

    def stop_check(self, t: float) -> str | None:
        """The stops checked at the start of each tick (module docstring), or None to go on."""
        a = self.args
        if self.signals is not None and self.signals.received:
            return f"signal:{self.signals.received[0]}"
        if t >= a.sim_cap:
            return "sim_cap"
        if time.time() - self.wall0 >= a.wall_cap:
            return "wall_cap"
        if a.inject_error_at is not None and t >= a.inject_error_at:
            raise RuntimeError(f"injected error at t = {t:.2f} s (--inject-error-at)")
        end = self.robot_ended(t)
        if end is not None and a.on_robot_end == "stop":
            return end
        if self.robot_image_trouble:
            return "infra_error_robot_images"
        sel = self.selector if not isinstance(self.selector, str) else None
        if sel is not None and (sel.error_streak >= PERSON_ERROR_STREAK
                                or (sel.calls >= 5 and sel.errors / sel.calls > PERSON_ERROR_RATE)):  # fmt: skip
            return "infra_error_person"
        if (self.decisions_counted >= a.human_decisions and getattr(self.skills, "current", None) is None
                and (self.robot_end is not None or a.robot_model == "none")):  # fmt: skip
            return "both_stopped"
        return None

    def robot_ended(self, t: float) -> str | None:
        """The robot's run ended on its side (call cap, cost cap, cache guard, errors, ...): the stop reason, once."""
        if self.robot_end is not None:
            return self.robot_end[1]
        robot = self.robot
        run = getattr(robot, "run", None)
        if self.args.robot_model == "none" or run is None:
            return None
        if self.args.on_robot_end == "freeze":
            from cooke.robot.model_robot import robot_limit

            why = robot_limit(run, min(getattr(robot, "max_calls", self.args.robot_calls), self.args.robot_calls))
            if why is not None:
                self.robot_end = (round(t, 2), ROBOT_END.get(why, f"robot_{why}"))
                print(json.dumps(dict(t=round(t, 2), robot_end=self.robot_end[1], calls=run.calls, frozen=True)),
                      flush=True)  # fmt: skip
                return self.robot_end[1]
        if not getattr(robot, "finished", False):
            return None
        why = run.stopped or ("call_cap" if run.calls >= min(robot.max_calls, self.args.robot_calls) else None)
        reason = "robot_gave_up" if run.gave_up else (ROBOT_END.get(why, f"robot_{why}") if why else None)
        if reason is not None:
            self.robot_end = (round(t, 2), reason)
            print(json.dumps(dict(t=round(t, 2), robot_end=reason, calls=run.calls)), flush=True)
        return reason

    def robot_control_step(self) -> dict:
        """Step 4 of the loop: the robot's joint targets for this tick. Frozen (``--on-robot-end freeze`` at a robot
        limit, robot_frozen): no model call and no motion, the last targets held. Otherwise the robot updates them
        (its model call, if one is due, runs inside: ``in_call`` tells the stall watchdog) and they are kept."""
        targets = {}
        if self.robot_frozen():
            targets = dict(self.robot_hold)
        else:
            self.in_call += 1
            try:
                self.robot.request_enabled = self.human_ready
                self.robot.update(targets)
            finally:
                self.in_call -= 1
            self.robot_hold.update(targets)
        return targets

    def robot_release_step(self, t: float) -> None:
        """Step 8 of the loop, after the contacts: the release on pull (release_on_pull), except for a frozen robot
        and in the H+R evaluation (--robot-prompt): there the robot's jaws open only when the robot
        commands it, as on the other four tasks (0 releases on pull in 80 recorded v13 runs)."""
        if getattr(self.args, "robot_prompt", None):
            return
        if not self.robot_frozen():
            self.release_on_pull(t)

    def robot_frozen(self) -> bool:
        """``--on-robot-end freeze`` and a robot limit reached (robot_ended): the robot neither calls nor moves."""
        return self.args.on_robot_end == "freeze" and self.robot_end is not None and self.robot_end[1] != "robot_gave_up"

    def robot_end_step(self, t: float) -> None:
        """Once the robot's run has ended (its call or cost cap, ...) with the episode going on (``--on-robot-end
        continue``): what each hand holds goes down to the worktop where it is and is let go, the hand rises, and both
        arms go back to where they started; one executor motion at a time, each logged in ``end_log``. (in one run
        the cost cap at 471 s left the arm gripping the shared bin for the rest of the episode.)"""
        import numpy as np

        from cooke.kitchen.effects.cleanup import WORKTOP_Z

        ex = getattr(self.robot, "executor", None)
        if ex is None:
            return
        if self.robot_start_pose is None:
            self.robot_start_pose = {s: tuple(np.copy(v) for v in ex.measured_tcp(s)) for s in ("left", "right")}
        if (self.robot_end is None or self.args.on_robot_end != "continue" or self.end_queue == [] or ex.busy
                or getattr(self.args, "robot_prompt", None)):
            return
        if self.end_queue is None:
            self.end_queue = [step for obj, side in sorted(self.hands.held.items())
                              for step in (("lower", side, obj), ("open", side, obj), ("lift", side, obj))]  # fmt: skip
            self.end_queue += [("home", s, None) for s in ("left", "right")]
        step, side, obj = self.end_queue.pop(0)
        now = float(self.data.time)
        pos, rot = (np.copy(v) for v in ex.measured_tcp(side))
        why = None
        if step == "open":
            ex.open_jaw(side, now, 1.0)
        else:
            if step == "lower":
                drop = float(self.engine._box(obj)[0][2]) - (WORKTOP_Z + END_LOWER_OVER) if obj in self.engine.records else 0.0
                goal = (pos - [0.0, 0.0, drop], rot) if drop > 0.005 else None
            elif step == "lift":
                goal = (pos + [0.0, 0.0, 0.06], rot)
            else:
                goal = self.robot_start_pose[side]
            if goal is not None:
                motion, _, why = ex.plan({side: goal}, {})
                if motion is not None:
                    ex.start(motion, now)
                elif step == "home" and not any(s == "rise" for s, *_ in self.end_queue):
                    self.end_queue[:0] = [("rise", side, None), ("home", side, None)]
                    motion, _, why = ex.plan({side: (pos + [0.0, 0.0, 0.10], rot)}, {})
                    if motion is not None:
                        ex.start(motion, now)
            else:
                why = "already on the worktop"
        row = dict(t=round(t, 2), step=step, side=side, item=obj, refused=why)
        self.end_log.append(row)
        print(json.dumps(dict(robot_end_step=row)), flush=True)

    def person_decide(self, t: float) -> None:
        record = self.person_choose(t)
        if record is not None:
            self.person_apply(t, record)

    def person_choose(self, t: float, start: bool = True) -> dict | None:
        """An idle person's decision, when one is due: the engine's offer and his model's choice (the decision record),
        or None. ``start`` False (two model persons asked on the same state): the chosen job is not started yet,
        the runner starts it with ``agent.begin`` and then calls :meth:`person_apply`."""
        skills, seat = self.skills, self.seat
        open_jobs = getattr(self, "open_jobs", None)
        due = seat.next_ask if open_jobs is not False else min(seat.next_ask, getattr(self, "next_poll", 0.0))
        if skills.current is not None or t < due or self.success_since is not None:
            return None
        if self.decisions_counted >= self.args.human_decisions:
            return None
        seat.schedule.asked(seat, t)
        self.next_poll = t + cs_poll_s()
        ex = getattr(self.robot, "executor", None)

        def space(task, info):
            if task.startswith("TakeFromRobot_"):
                side = self.hands.held.get(task.partition("_")[2])
                motion = ex.motion if ex is not None else None
                moving = motion is not None and (side in {m.side for m in motion.arms} or side in motion.jaws)
                return "the robot is moving it" if moving else None
            return None

        self.agent.space = space
        occupied, in_flight = self.partner_use()
        record = self.agent.decide(occupied=occupied, context=dict(t=t), in_flight=in_flight, start=start)
        self.human_ready = True
        self.decisions += 1
        record["t"] = round(t, 2)
        return record

    def person_apply(self, t: float, record: dict) -> None:
        """What follows his decision: its record, his line, and the started job's bookkeeping (or the idle reason)."""
        import numpy as np

        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import rules as cr

        skills, engine, seat = self.skills, self.engine, self.seat
        occupied = set(record.get("occupied") or ())
        self.open_jobs = bool(record["executable"])
        choice = getattr(self.selector, "last_choice", None) if not isinstance(self.selector, str) else None
        if choice is not None:
            record["collab"] = dict(choice)
            if self.plog is not None:
                self.plog.write(json.dumps(dict(t=round(t, 2), user_text=self.selector.last_user_text)) + "\n")
        self.dlog.write(json.dumps(cc.jsonable(record)) + "\n")
        if record["executable"] or choice is not None:
            self.decisions_counted += 1
        if choice is not None:
            if choice.get("wait"):
                seat.schedule.waited(seat, t, choice.get("resume_s", ccl.WAIT_S))
            line = ccl.spoken_line(choice, self.said) if self.lang else None
            if line:
                self.say(line, float(self.data.time), choice.get("ask_robot"))
                if self.obstruction is not None and self.obstruction.blocked:
                    self.obstruction.said(line, t)
            seat.inbox = []
        if record["chosen"] is not None and record["start_error"] is None:
            self.idle_since = None
            self.before = {n: engine._box(n)[2].copy() for n in engine.records}
            self.places_before = {p: engine._box(p)[2].copy() for p in self.place_start}
            info = skills.current["info"]
            self.handled = cr.manipulated_items(info) | set(info.get("contents", ()))
            self.others = set()
            self.tasks.append(dict(task=record["chosen"], actor=self.actor, t_start=round(t, 2),
                                   reason=record["reason"]))  # fmt: skip
            (self.out / "states").mkdir(exist_ok=True)
            np.savez_compressed(self.out / "states" / f"t{t:07.2f}_{record['chosen']}.npz", qpos=self.data.qpos,
                                qvel=self.data.qvel, time=self.data.time)  # fmt: skip
        else:
            self.refusals += record["chosen"] is not None
            self.idle_since = t if self.idle_since is None else self.idle_since
            by_robot = ((choice or {}).get("wait") and bool(record["executable"])) or any(
                "robot is working there" in str(why) or any(r in str(why) for r in occupied)
                for why in (record.get("blocked") or {}).values()
            )  # fmt: skip
            self.last_idle_reason = "robot" if by_robot else "none"

    def reaching_for(self, cur: dict) -> str:
        """What his current task handles, as he names it (the obstruction's ``what``)."""
        from cooke.tasks.cleanup import rules as cr

        info = cur.get("info") or {}
        items = sorted(cr.manipulated_items(info))
        name = items[0] if items else (info.get("zone") or info.get("stain") or info.get("place")
                                       or cur["task"].partition("_")[2])  # fmt: skip
        return pretty(self.spec, str(name)) if name else "that"

    def blocked_decide(self, t: float) -> None:
        """blocked_rule (every task): paused DECIDE_AFTER_S by the robot's arm, his model is asked once in a busy turn
        (``obstruction`` in what he sees, PERSON_BLOCKED); after that again at the idle interval or after the wait he
        chose. He may wait, ask the robot to move (language on), or stop the job (switch to another). No ready-made
        line and no limit on how often he may speak; the State Engine person has no model and only waits."""
        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import seat as cs

        ob, sel, skills, seat = self.obstruction, self.selector, self.skills, self.seat
        if ob is None or not ob.blocked or skills.current is None or isinstance(sel, str):
            return
        if not seat.schedule.blocked_due(seat, t):
            return
        if self.decisions_counted >= self.args.human_decisions:
            return
        self.busy_note = skills.tasks.get(skills.current["task"], skills.current["task"])
        self.blocked_note = ob.reason or cs.in_the_way(seat.partner)
        try:
            choice = sel.reply(self.agent, self.actor, dict(t=t))
        finally:
            self.busy_note = self.blocked_note = None
        self.decisions_counted += 1
        seat.schedule.blocked_asked(seat, t, float((choice or {}).get("resume_s") or 0.0))
        self.dlog.write(json.dumps(cc.jsonable(dict(t=round(t, 2), actor=self.actor, talk_only=True, blocked=True,
                                                    obstruction=ob.observation(t), collab=choice,
                                                    model=sel.last))) + "\n")  # fmt: skip
        if self.plog is not None:
            self.plog.write(json.dumps(dict(t=round(t, 2), talk_only=True, blocked=True,
                                            user_text=sel.last_user_text)) + "\n")  # fmt: skip
        if (choice or {}).get("stop") and skills.human.failed is None:
            self.space.events.append(dict(t=round(t, 2), yielding="stopped", task=skills.current["task"]))
            skills.human.block(f"you stopped it while {seat.partner.blocker_text()} was in your way", self.clock)
        line = ccl.spoken_line(choice, self.said) if self.lang and choice else None
        ob.said(line or "", t)
        if line and self.protocol is not None:
            spoken = self.say(line, float(self.data.time), None)
            if spoken:
                print(json.dumps(dict(t=round(t, 2), person_asks=line, obstruction=ob.kind, what=ob.what)), flush=True)
        seat.inbox = []

    def talk_step(self, t: float) -> None:
        """ON: person lines due reach the robot's channel; robot lines heard reach the person (his next decision's
        ``robot_said``); the scripted talker answers, or Qwen does while the person works (a talk-only turn)."""
        from cooke.tasks.cleanup import collab as ccl

        if self.protocol is None:
            return
        now = float(self.data.time)
        if getattr(self.robot, "run", True) is not None:
            self.protocol.deliver(now)
        seat = self.seat
        new, seat.heard = seat.talk.since(seat.heard, seat.partner.label)
        heard = self.protocol.partner_lines(new, now)
        if heard:
            seat.inbox = (seat.inbox + heard)[-6:]
            if self.obstruction is not None:
                self.obstruction.heard(heard, t)
        wake = self.message_wakes(t, heard)
        if wake:
            seat.schedule.heard(seat, t)
        if self.talker is not None:
            for text, ask in self.talker.lines(t, heard):
                self.say(text, now, ask)
            if heard:
                seat.inbox = []
            return
        sel = self.selector
        if (wake and self.skills.current is not None and not isinstance(sel, str)
                and self.decisions_counted < self.args.human_decisions):  # fmt: skip
            self.busy_note = self.skills.tasks.get(self.skills.current["task"], self.skills.current["task"])
            try:
                choice = sel.reply(self.agent, self.actor, dict(t=t))
            finally:
                self.busy_note = None
            self.decisions_counted += 1
            self.dlog.write(json.dumps(cc.jsonable(dict(t=round(t, 2), actor=self.actor, talk_only=True,
                                                        collab=choice, model=sel.last))) + "\n")  # fmt: skip
            if self.plog is not None:
                self.plog.write(json.dumps(dict(t=round(t, 2), talk_only=True, user_text=sel.last_user_text)) + "\n")
            line = ccl.spoken_line(choice, self.said)
            if line:
                self.say(line, now, (choice or {}).get("ask_robot"))
            seat.inbox = []

    def track(self, t: float, scan: dict, facts=None) -> None:
        """Per tick after the observation: the knock tracker, the attribution ledger (``facts``: this tick's observed
        facts, else read from the engine), the person-robot contacts and the robot's area."""
        import numpy as np

        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import rules as cr

        engine, model, skills = self.engine, self.model, self.skills
        cur = skills.current
        person = {n: "person" for n in skills.human.attached}
        contents = set((cur or {}).get("info", {}).get("contents", ())) if cur else set()
        holders = {**{n: "person" for n in contents}, **person, **{n: "robot" for n in self.hands.held}}
        knock_holders = dict(holders)
        if cur is not None and not cur["task"].startswith("Recover_"):
            knock_holders.update({n: "person" for n in cr.manipulated_items(cur.get("info") or {})
                                  if n not in knock_holders})  # fmt: skip
        touches = [(obj, "robot", f"robot {model.body(body).name}") for obj, body in scan["robot"]]
        for x, y in scan["pairs"]:
            actor = holders.get(y)
            if actor:
                touches.append((x, actor, f"{y} ({actor}-held)"))
            else:
                moving = self.knocks.excursion_actor(y)
                if moving:
                    touches.append((x, moving, f"{y} (moving)"))
        if cur is not None and cur["task"].startswith("AlignBoard_"):
            touches += [(obj, "person", "cutting board (AlignBoard)") for obj in scan["align"]]
        if self.perturb is not None:
            for obj in self.perturb.take_edited():
                touches.append((obj, "robot", "perturbation (scene edit)"))
                self.robot_touch_t[obj] = t
        for obj, _ in scan["robot"]:
            self.robot_touch_t[obj] = t
        centres = {n: engine._box(n)[2] for n in self.tracked}
        self.knocks.update(t, centres, knock_holders, touches)
        if self.lost is not None:
            for row in self.lost.update(t, centres, holders, self.doing_now, self.knocks.excursion_actor):
                print(json.dumps(cc.jsonable(dict(event="object_lost", **row))), flush=True)
        self.ledger.note_holders(t, holders)
        for obj, actor, _ in touches:
            self.ledger.note_touch(t, obj, actor)
        for k, sw in enumerate(self.effects.sweeps):
            seen = self.pan_seen.get(k, 0)
            if len(sw.into_pan) > seen:
                self.ledger.note_sweep(sw.into_pan[seen:], holders.get(sw.broom_name))
                self.pan_seen[k] = len(sw.into_pan)
        towels = cr.wiping_tools(self.spec)
        moved = {}
        for towel in towels:
            c = engine._box(towel)[2]
            last = self.towel_last.get(towel)
            self.towel_last[towel] = c.copy()
            if last is not None and float(np.linalg.norm((c - last)[:2])) > 1e-4 and towel in holders:
                moved[towel] = c
        for s in self.effects.wipe.stains:
            frac = float(s["fraction"])
            if frac > self.stain_seen.get(s["name"], 0.0) + 1e-9:
                sc = engine._box(s["name"])[2]
                near = min(moved, key=lambda tw: float(np.linalg.norm((moved[tw] - sc)[:2])), default=None)
                self.ledger.note_wipe(t, s["name"], holders.get(near) if near else None)
            self.stain_seen[s["name"]] = frac
        align = "person" if cur is not None and cur["task"].startswith("AlignBoard_") else None
        facts = engine.facts() if facts is None else facts
        self.ledger.update(t, facts, align)
        self.memory.update(t, facts)
        pr = scan["person_robot"]
        c = self.contact
        if pr["n"]:
            c["ticks"] += 1
            c["max_depth_mm"] = max(c["max_depth_mm"], round(1000 * pr["depth_m"], 1))
            c["first_t"] = round(t, 2) if c["first_t"] is None else c["first_t"]
            c["last_t"] = round(t, 2)
            c["episodes"] += 0 if c["touching"] else 1
        c["touching"] = bool(pr["n"])
        h = skills.human
        robot_moving = any(t - st["moved_t"] <= ccl.ROBOT_STILL_S for st in self.arm_state.values())
        self.contact_log.update(t, pr, person_moving=cur is not None and not self.person_paused and bool(h.frames),
                                robot_moving=robot_moving, task=cur["task"] if cur else None,
                                phase=getattr(h, "phase_name", None), paused=self.person_paused)  # fmt: skip
        self.obstruction_step(t)
        self.robot_activity(t, centres)
        if not isinstance(self.robot, IdleRobot):
            self.others |= set(self.hands.held) | {o for o, _ in scan["robot"]}
            self.check_robot_words()

    def obstruction_step(self, t: float) -> None:
        """The partner's body keeping him from his work: his hand stopped short of it (the guard)."""
        cur = self.skills.current
        reason = self.pause_reason or ""
        if cur is not None and reason.startswith(("shared space:", "motion connection")):
            kind, what = "path", self.reaching_for(cur)
        else:
            kind, what = None, None
        event = self.obstruction.update(t, kind, what, reason or None)
        if event is not None:
            print(json.dumps(event), flush=True)
            if self.tlog is not None:
                self.tlog.write(json.dumps(cc.jsonable(dict(obstruction=True, **event))) + "\n")

    def robot_activity(self, t: float, centres: dict) -> None:
        import numpy as np

        from cooke.tasks.cleanup import collab as ccl
        from cooke.tasks.cleanup import rules as cr  # noqa: F401

        ex = getattr(self.robot, "executor", None)
        if ex is None:
            self.robot_occ = set()
            return
        held_by = {}
        for obj, side in self.hands.held.items():
            held_by.setdefault(side, []).append(obj)
        hands = {}
        for arm in ex.tracker.arms:
            side = arm.spec.side
            pos = ex.measured_tcp(side)[0]
            st = self.arm_state.setdefault(side, dict(last=pos.copy(), moved_t=-math.inf))
            if float(((pos - st["last"]) ** 2).sum()) ** 0.5 / cc.TICK > ARM_MOVING_MPS:
                st["moved_t"] = t
            velocity = (pos - st["last"]) / cc.TICK
            st["last"] = pos.copy()
            hands[side] = dict(position_xyz=np.round(pos, 3).tolist(), velocity_xyz=np.round(velocity, 3).tolist())
        touching = {o for o, tt in self.robot_touch_t.items() if t - tt <= cc.TICK + 1e-9}
        self.robot_occ = ccl.robot_occupied(self.hands.held, touching, [], {})
        label = lambda side: ", ".join(pretty(self.spec, o) for o in held_by.get(side, ())) or None  # noqa: E731
        from cooke.evaluation.blocked_rule import robot_stopped

        self.robot_view = robot_stopped(dict(left=label("left"), right=label("right"), moving=bool(ex.busy),
                                             hands=hands), self.robot_frozen())  # fmt: skip

    def open_hands(self) -> set[str]:
        """The robot hands commanded open and open (jaw_goal and the measured opening): they hold nothing, whatever
        their two fingers touch (RobotHands.update)."""
        ex = getattr(self.robot, "executor", None)
        if ex is None or not hasattr(ex, "jaw_goal"):
            return set()
        from cooke.robot import model_robot_eef as me

        out = set()
        for arm in ex.tracker.arms:
            side = arm.spec.side
            measured = me.gripper_value(arm.spec, ex.finger_q(side))
            if (ex.jaw_goal.get(side) or 0.0) >= OPEN_COMMANDED and measured >= OPEN_MEASURED:
                out.add(side)
        return out

    def robot_thinking(self) -> bool:
        """A robot answer is pending: charged / fixed timing, the world moving on while its model thinks (free timing
        applies every answer in the tick it was asked, so never between ticks)."""
        run = getattr(self.robot, "run", None)
        return run is not None and getattr(run, "pending", None) is not None

    def track_offers(self, t: float) -> None:
        """What the robot holds still (cleanup.skills.TAKE_STILL_MPS): object -> sim t since (``offer_s``), and the
        seconds of it the robot spent thinking (charged / fixed timing). Those are not held out to him: TAKE_OFFER_S
        tells a pause mid-carry from an offer by the robot's hold turns (a 1.5 s pause to talk is not one, two hold
        turns are), and a 9-28 s wait for Argon's answer would make every pause with something in its hand an offer."""
        from cooke.tasks.cleanup.skills import TAKE_STILL_MPS

        speed = getattr(self.engine, "_speed", None) or {}
        thinking = self.robot_thinking()
        since, spent = {}, {}
        for o in self.hands.held:
            if speed.get(o, 0.0) < TAKE_STILL_MPS and o in self.still_since:
                since[o] = self.still_since[o]
                spent[o] = self.still_thinking.get(o, 0.0) + (cc.TICK if thinking else 0.0)
            else:
                since[o], spent[o] = t, 0.0
        self.still_since, self.still_thinking = since, spent

    def offer_s(self, item: str) -> float:
        """Seconds the robot has held ``item`` still, 0 when it does not hold it, less those it spent thinking
        (track_offers; cleanup.skills.plan_take: a take is offered from TAKE_OFFER_S on)."""
        since = self.still_since.get(item)
        if since is None or self.t0 is None:
            return 0.0
        if HANDOVER_SET_DOWN:
            return 0.0
        return float(self.data.time) - self.t0 - since - self.still_thinking.get(item, 0.0)

    def release_on_pull(self, t: float) -> None:
        """The robot's release on pull (a hand-over controller's reflex; its notes say so): a robot hand holding what
        the person's hand now holds too opens, a jaw-only motion (or, while a motion plays, its jaw goal alone). Each
        one is logged in ``handovers``."""
        ex = getattr(self.robot, "executor", None)
        if ex is None or not hasattr(ex, "open_jaw"):
            return
        for obj in sorted(self.skills.human.attached):
            side = self.hands.held.get(obj)
            if side is None or t - self.released_at.get(side, -math.inf) < RELEASE_AGAIN_S:
                continue
            busy = ex.motion is not None
            ex.open_jaw(side, float(self.data.time))
            self.released_at[side] = t
            cur = self.skills.current
            self.handovers.append(dict(t=round(t, 2), object=obj, side=side, task=cur["task"] if cur else None,
                                       robot_motion_playing=busy))  # fmt: skip
            print(json.dumps(dict(t=round(t, 2), release_on_pull=obj, side=side)), flush=True)

    def check_robot_words(self) -> None:
        """The robot saying (ON) or noting (its move_eef note, OFF too) that it gets no camera images: an
        infrastructure failure (hybrid_run IMAGE_TROUBLE), not a result."""
        from cooke.runtime import talk_channel

        lines = talk_channel.channel().lines
        for line in lines[self.robot_lines_seen :]:
            if line.who == "robot" and IMAGE_TROUBLE.search(line.text):
                self.robot_image_trouble = f"said: {line.text}"[:300]
        self.robot_lines_seen = len(lines)
        run = getattr(self.robot, "run", None)
        if run is None:
            return
        for d in run.decisions[self.robot_decisions_seen :]:
            move = (d.get("args") or {}).get("move_eef") if isinstance(d.get("args"), dict) else None
            note = str(move.get("note") or "") if isinstance(move, dict) else ""
            self.note_trouble = self.note_trouble + 1 if note and IMAGE_TROUBLE.search(note) else 0
            if self.note_trouble >= NOTE_TROUBLE_CALLS:
                self.robot_image_trouble = f"noted {NOTE_TROUBLE_CALLS} calls in a row: {note}"[:300]
        self.robot_decisions_seen = len(run.decisions)

    def doing_now(self) -> dict:
        """What each actor is doing, kept with an object the moment it leaves the table (cleanup.lost)."""
        cur = self.skills.current
        out = {self.actor: cur["task"] if cur else None}
        ex = getattr(self.robot, "executor", None)
        if ex is not None:
            out["robot"] = dict(moving=bool(ex.busy), holds=sorted(self.hands.held))
        return out

    def account(self, t: float, running: bool, goal_now: bool) -> None:
        from cooke.tasks.cleanup import lost as cleanup_lost

        self.dead_end.update(t, cleanup_lost.dead_now(self.skills, self.open_jobs, not goal_now))
        p = self.person
        if running:
            p["active_s"] += cc.TICK
        elif not goal_now:
            p["idle_s"] += cc.TICK
            if self.idle_since is not None:
                p["waiting_s"] += cc.TICK
                p["waiting_for_robot_s" if self.last_idle_reason == "robot" else "no_task_s"] += cc.TICK
        ex = getattr(self.robot, "executor", None)
        busy = bool(ex is not None and ex.busy)
        self.robot_time["active_s" if busy else "idle_s"] += cc.TICK
        if self.hands.held:
            self.robot_time["hold_s"] += cc.TICK
        if self.robot_thinking():
            self.robot_time["thinking_s"] += cc.TICK
        if running and busy:
            self.both_active_s += cc.TICK

    def finish_task(self, row: dict, t: float) -> str | None:
        """cleanup_run.finish_task for the person: the task's knocked objects (the robot's doings excluded: what it held
        or touched meanwhile is in ``others``), the moved places, the progress; a recovery when it stopped mid-way."""
        import numpy as np

        engine, spec = self.engine, self.spec
        err = str(row.get("motion_error") or "")
        blocked_by = f"shared space: {self.seat.partner.blocker_text()}"
        robot_took = err.startswith("empty-hand withdrawal") and bool(self.partner_holds() & set(self.handled or ()))
        if err.startswith(blocked_by) or robot_took:
            self.agent.start_at.pop(row["task"], None)
            self.agent.start_obj.pop(row["task"], None)
            if err.startswith(blocked_by):
                self.agent.hold_blocked(row["task"])
        else:
            self.agent.finished(row)
        cur = self.tasks[-1] if self.tasks else dict(task=row["task"], actor=self.actor)
        prefix = spec["crumbs"]["prefix"]
        knocked = []
        if self.before is not None:
            skip = self.handled | self.others
            for n, c0 in self.before.items():
                if n in skip or n.startswith(prefix) or n in spec["places"] or not engine.records[n]["free"]:
                    continue
                moved = float(np.linalg.norm(engine._box(n)[2] - c0))
                if moved > KNOCK_M:
                    knocked.append(dict(object=n, moved_m=round(moved, 3)))
        moved_places = {p: round(float(np.linalg.norm(engine._box(p)[2][:2] - c[:2])), 3)
                        for p, c in (self.places_before or {}).items()
                        if np.linalg.norm(engine._box(p)[2][:2] - c[:2]) > 0.01}  # fmt: skip
        prog = engine.progress()
        cur["places_moved"] = moved_places
        cur.update(t_end=round(t, 2), task_satisfied=row.get("task_satisfied"), motion_ok=row.get("motion_ok"),
                   motion_error=row.get("motion_error"), result=row.get("result"), knocked=knocked,
                   progress_done=prog["done"], robot_touched=sorted(self.others))  # fmt: skip
        cur["duration_s"] = round(cur["t_end"] - cur.get("t_start", cur["t_end"]), 2)
        self.tlog.write(json.dumps(cc.jsonable(cur)) + "\n")
        self.progress_timeline.append(dict(t=cur["t_end"], done=prog["done"], work_done=prog["work_done"]))
        print(json.dumps(cc.jsonable(dict(t=cur["t_end"], task=cur["task"], ok=cur["task_satisfied"],
                                          err=cur["motion_error"], done=prog["done"],
                                          robot_holds=sorted(self.partner_holds())))), flush=True)  # fmt: skip
        self.before = None
        if row.get("needs_recovery"):
            self.skills.recover()
            if self.skills.current is None:
                self.recoveries.append(dict(t_end=cur["t_end"], task="Recover_none", actor=self.actor, motion_ok=True,
                                            error=None))  # fmt: skip
        elif row.get("motion_ok") is False:
            self.skills.relax()
        return None

    def recovery_failed(self, row: dict) -> None:
        """Try another free worktop spot for a failed park, then use the existing drop fallback."""
        if (row.get("holding") and not row["task"].startswith("Recover_drop_")
                and self.skills.recover(alternate=True) is None):
            return
        if row["task"].startswith("Recover_drop_") or self.skills.drop() is not None:
            self.skills.recover()

    def frame(self, t: float) -> None:
        sk = self.skills
        doing = f"{sk.current['task'] if sk.current else 'deciding / idle'} [{sk.phase()}]"
        run = getattr(self.robot, "run", None)
        if self.args.robot_model == "none":
            robot = "no robot"
        elif run is None:
            robot = "robot: done"
        else:
            holds = ",".join(sorted(self.hands.held)) or "-"
            state = "moving" if self.robot.executor.busy else "thinking" if self.robot_thinking() else "still"
            robot = f"robot: call {run.calls} {state} holds {holds}"
        prog = self.engine.progress()
        self.frames(self.data, f"H-R ({self.args.human_policy}, lang {self.args.language})  t={t:6.1f}s  person: "
                               f"{doing}  |  {robot}  goal {prog['done']}/{prog['total']}")  # fmt: skip

    def watchdog(self) -> None:
        """hybrid_run's watchdog: no sim progress for STALL_S of wall time outside the models' calls stops the run as
        stalled; its metrics are written, then the process exits (3)."""

        def watch():
            while not self.finished_once:
                time.sleep(5.0)
                if self.finished_once:
                    return
                if self.in_call <= 0 and time.time() - self.progress_wall > STALL_S:
                    print(f"watchdog: no sim progress for {STALL_S:.0f} s of wall time; stopping as stalled",
                          flush=True)  # fmt: skip
                    self.stop = "stalled"
                    try:
                        self.finish(stalled=True)
                    finally:
                        os._exit(3)

        threading.Thread(target=watch, daemon=True, name="collab-watchdog").start()

    def finish(self, stalled: bool = False) -> None:
        with self.finish_lock:
            if self.finished_once:
                return
            self.finished_once = True
        from cooke.tasks.cleanup import collab as ccl

        self.stop = self.stop or "error:unknown"
        robot = self.robot
        if robot is not None and hasattr(robot, "finish") and not isinstance(robot, IdleRobot):
            try:
                lock = getattr(robot, "lock", None)
                if lock is not None and lock.acquire(timeout=10.0):
                    try:
                        self.record_unapplied()
                    except Exception as exc:  # noqa: BLE001  the summary still comes
                        print(f"unapplied answer not recorded: {type(exc).__name__}: {exc}", flush=True)
                    finally:
                        lock.release()
                    self.robot_summary = robot.finish(None, self.stop)
                elif getattr(robot, "run", None) is not None:
                    self.robot_summary = robot.summary(None)
            except Exception as exc:  # noqa: BLE001
                self.robot_summary = dict(error=f"{type(exc).__name__}: {exc}"[:300])
        for handle in (self.dlog, self.tlog, self.plog, self.flog):
            try:
                if handle is not None:
                    handle.close()
            except Exception:  # noqa: BLE001
                pass
        if self.frames is not None and not stalled:
            try:
                self.frames(None, None)
            except Exception:  # noqa: BLE001
                pass
        if self.recorder is not None:
            try:
                self.recorder.close(float(self.data.time))
            except Exception as exc:  # noqa: BLE001
                print(f"state recording not closed: {type(exc).__name__}: {exc}", flush=True)
        episode = self.metrics(final=True)
        if self.physics_failure is not None:
            episode["physics_failure"] = self.physics_failure
        from cooke.evaluation import metric_checks as mc

        if mc.standin_plan():
            ladder = getattr(getattr(robot, "provider", None), "standin", None)
            if hasattr(ladder, "done"):
                episode["standin_ladder"] = dict(mc.ladder_report(), done=list(ladder.done),
                                                 home_arms=ladder.going_home)  # fmt: skip
        if self.recorder is not None:
            episode["human_activity"] = self.recorder.activity_summary()
        end_t = float(self.data.time) - self.t0 if self.data is not None else None
        episode.update(self.seat.record(end_t))
        episode["lost_objects"] = self.lost.record(end_t) if self.lost is not None else None
        episode["dead_end"] = self.dead_end.record(end_t)
        ccl.write_json_atomic(self.out / "episode.json", episode)
        _, errors = ccl.guarded([("final_state", self.save_final_state)])
        if errors:
            print("finish errors:", errors, flush=True)
        m2 = episode.get("M2_progress") or {}
        print("FINAL", self.stop, json.dumps(cc.jsonable(dict(success=self.success, done=m2.get("done"),
                                                               total=m2.get("total"),
                                                               by_actor=m2.get("by_actor"),
                                                               sim_s=(episode.get("M3_time") or {}).get("sim_s")))),
              flush=True)  # fmt: skip

    def record_unapplied(self) -> dict | None:
        """The robot's answer still in flight when the episode ended (charged / fixed timing: asked and answered, its
        sim t_issue + latency not reached; free timing applies every answer at once, so never one): an ``unapplied``
        row in its trace.jsonl (t_issue, t_due, the episode's end, the answer and its usage; ``decision`` rows stay the
        applied ones), kept with its decisions so that its call, tokens and cost count in its summary."""
        robot = self.robot
        run = getattr(robot, "run", None)
        pending = getattr(run, "pending", None)
        if pending is None or pending.get("generation") != run.generation:
            return None
        job = pending.get("thread")
        if job is not None and job.is_alive():
            return None
        args, meta = pending.get("result") or (None, dict(error="no result"))
        mode, fixed = robot.timing
        after = fixed if mode == "fixed" else pending["latency"] + pending.get("charge_s", 0.0)
        now = float(self.data.time)
        row = dict(kind="unapplied", k=len(run.decisions), t_issue=round(pending["t_issue"] - run.t0, 3), t_apply=None,
                   t_due=round(pending["t_issue"] + after - run.t0, 3), t_end=round(now - run.t0, 3),
                   sim_issue=round(pending["t_issue"], 3), latency_s=round(pending["latency"], 3),
                   render_s=pending.get("render_s"), timing=list(robot.timing), args=args, meta=meta or {},
                   input=dict(observation=pending["observed"]) if pending["observed"] is not None else dict(reask=True),
                   note=f"the episode ended ({self.stop}) before the answer was due: never applied")  # fmt: skip
        run.pending = None
        run.decisions.append(row)
        run.write(run.trace, row)
        if args is not None:
            run.calls += 1
        self.unapplied.append({k: row[k] for k in ("k", "t_issue", "t_due", "t_end", "latency_s")})
        print(json.dumps(dict(robot_unapplied=self.unapplied[-1])), flush=True)
        return row

    def write_partial(self) -> None:
        from cooke.tasks.cleanup import collab as ccl

        try:
            ccl.write_json_atomic(self.out / "episode_partial.json", self.metrics(final=False))
        except Exception as exc:  # noqa: BLE001  a partial write never stops the run
            print(f"partial metrics failed: {type(exc).__name__}: {exc}", flush=True)

    def save_final_state(self) -> None:
        import numpy as np

        if self.data is not None:
            np.savez_compressed(self.out / "final_state.npz", qpos=self.data.qpos, qvel=self.data.qvel,
                                time=self.data.time, t0=self.t0 if self.t0 is not None else float("nan"))  # fmt: skip
        if self.engine is not None:
            cc.dump(self.out / "engine_events.json", self.engine.events)
        if self.skills is not None:
            cc.dump(self.out / "human_motion.json", self.skills.human.history)
        if self.protocol is not None:
            from cooke.runtime import talk_channel

            cc.dump(self.out / "messages.json", talk_channel.channel().log(self.t0 or 0.0))
        if self.hands is not None:
            cc.dump(self.out / "robot_holds.json", self.hands.events)
        if self.perturb is not None:
            cc.dump(self.out / "perturbations.json", self.perturb.report())

    def robot_dir(self) -> Path | None:
        found = sorted((self.out / "robot" / "model_policy").glob("layout_*")) if (self.out / "robot").exists() else []
        return found[0] if found else None

    def robot_trace(self) -> list[dict]:
        d = self.robot_dir()
        if d is None or not (d / "trace.jsonl").exists():
            return []
        rows = []
        for line in (d / "trace.jsonl").read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows

    def robot_history(self) -> list[dict]:
        run = getattr(self.robot, "run", None)
        if run is not None:
            return list(run.history)
        return list((self.robot_summary or {}).get("results") or [])

    def metrics(self, final: bool = True) -> dict:
        from cooke.tasks.cleanup import collab as ccl

        blocks, errors = ccl.guarded([
            ("M1_success", lambda: self.success),
            ("M2_progress", self.m2), ("M3_time", self.m3), ("M4_workload", self.m4), ("S1_safety", self.s1),
            ("S2_quality", lambda: self.engine.cleaning_quality()), ("S3_planning", self.s3),
            ("S4_communication", self.s4), ("handovers", self.handover_block),
            ("effects", lambda: self.effects.state()),
            ("final_where", lambda: {n: self.engine.state["where"].get(n) for n in self.spec["objects"]}),
            ("limitations", self.limitations), ("robot_usage", self.robot_usage),
            ("person_usage", self.person_usage), ("attribution", self.attribution), ("leak_audit", self.leak_audit),
            ("perturbations", lambda: self.perturb.report() if self.perturb is not None else None),
            ("condition", lambda: self.condition), ("preflight", lambda: self.preflight_report),
        ])  # fmt: skip
        return dict(stop=self.stop if final else f"running ({self.stop or 'no stop yet'})", error=self.error,
                    partial=not final, **blocks, metric_errors=errors)  # fmt: skip

    def m2(self) -> dict:
        prog = self.engine.progress()
        out = dict(fraction=prog["fraction"], done=prog["done"], total=prog["total"],
                   work_fraction=prog["work_fraction"], work_done=prog["work_done"], work_total=prog["work_total"],
                   groups=prog["groups"], missing=prog["missing"], timeline=self.progress_timeline)  # fmt: skip
        led = self.ledger.summary(self.engine.facts())
        out.update(by_actor=led["by_actor"], groups_by_actor=led["groups_by_actor"],
                   robot_feasible_share=led["robot_feasible_share"], robot_feasible=led["robot_feasible"])  # fmt: skip
        return out

    def robot_decisions(self) -> list[dict]:
        """The robot's answers: applied (trace ``decision`` rows) and, once its run ended, the one in flight then
        (``unapplied``, record_unapplied)."""
        run = getattr(self.robot, "run", None)
        if run is not None:
            return list(run.decisions)
        return [r for r in self.robot_trace() if r.get("kind") in DECISION_ROWS]

    def m3(self) -> dict:
        from cooke.tasks.cleanup import collab as ccl

        decisions = [json.loads(x) for x in (self.out / "decisions.jsonl").read_text().splitlines() if x.strip()]
        sel = self.selector if not isinstance(self.selector, str) else None
        robot = self.robot_decisions()
        return dict(completion_sim_s=self.completion,
                    sim_s=round(float(self.data.time) - self.t0, 2) if self.t0 is not None else None,
                    wall_s=round(time.time() - self.wall0, 1),
                    decision_wall_s=_stats([x.get("decide_wall_s") for x in decisions]),
                    model=sel.summary() if sel is not None else None,
                    person_latency_s=ccl.latency_stats(sel.latency_s) if sel is not None else None,
                    person_decision_latency_s=ccl.latency_stats(getattr(sel, "decision_latency_s", ()))
                    if sel is not None else None,
                    robot_latency_s=_stats([d.get("latency_s") for d in robot if d.get("args") is not None]),
                    robot_render_s=_stats([d.get("render_s") for d in robot]),
                    freeze_s=(self.robot_summary or {}).get("freeze_s",
                                                            round(getattr(getattr(self.robot, "run", None),
                                                                          "freeze_s", 0.0) or 0.0, 3)))  # fmt: skip

    def robot_counts(self) -> dict:
        from cooke.robot import model_robot_eef as me

        history = self.robot_history()
        refused = {}
        for h in history:
            if h["action"] == "move_eef":
                kind = refusal_kind(h["result"])
                refused[kind] = refused.get(kind, 0) + 1
        stops, person_stops, timeouts = 0, 0, 0
        for r in self.robot_trace():
            if r.get("kind") != "execution":
                continue
            for status, detail in (r.get("outcome") or {}).values():
                if status == "blocked":
                    stops += 1
                    person_stops += me.person_part(me._pair(detail)) is not None
                elif status == "timeout":
                    timeouts += 1
        run = getattr(self.robot, "run", None)
        calls = run.calls if run is not None else (self.robot_summary or {}).get("llm_calls", 0)
        events = self.hands.events if self.hands is not None else []
        ended = None if self.robot_end is None else dict(t=self.robot_end[0], reason=self.robot_end[1])
        return dict(calls=calls, decisions=len(self.robot_decisions()), unapplied=len(self.unapplied),
                    accepted=sum(h["action"].startswith("move_eef(") for h in history), refused=refused,
                    holds=sum(h["action"] == "say-only turn" for h in history),
                    says=sum(h["action"] == "say" for h in history),
                    errors=sum(h["action"] == "error" for h in history), guard_stops=stops,
                    guard_stops_person=person_stops, settle_timeouts=timeouts,
                    grasps=sum(e["event"] == "grasp" for e in events),
                    releases=sum(e["event"] == "release" for e in events), ended=ended)  # fmt: skip

    def m4(self) -> dict:
        person = dict({k: round(v, 2) for k, v in self.person.items()}, atomic_started=len(self.tasks),
                      atomic_succeeded=sum(x.get("task_satisfied") is True for x in self.tasks),
                      atomic_failed=sum(x.get("task_satisfied") is not True and "t_end" in x for x in self.tasks),
                      start_refusals=self.refusals, recoveries=len(self.recoveries),
                      arm_motions=len(self.skills.human.decisions))  # fmt: skip
        robot = dict({k: round(v, 2) for k, v in self.robot_time.items()},
                     **(self.robot_counts() if self.args.robot_model != "none" else {}))  # fmt: skip
        led = self.ledger.summary(self.engine.facts())
        return dict(person=person, robot=robot, both_active_s=round(self.both_active_s, 2),
                    share_of_achieved=led["share_of_achieved"])  # fmt: skip

    def s1(self) -> dict:
        import numpy as np

        from cooke.tasks.cleanup.state import WORKTOP_Z

        engine, spec = self.engine, self.spec
        prefix = spec["crumbs"]["prefix"]
        floor = []
        for n in engine.records:
            if engine.records[n]["free"] and not n.startswith(prefix) and engine._box(n)[1][2] < WORKTOP_Z - 0.10:
                floor.append(dict(object=n, last_actor=self.ledger.mover_of(n)))
        c = {k: v for k, v in self.contact.items() if k != "touching"}
        c["contact_s"] = round(c["ticks"] * cc.TICK, 2)
        if c["mode"] == "passthrough":
            c["note"] = "passthrough: the person's body and the rig do not collide (no contacts to count)"
        if self.contact_log is not None:
            self.contact_log.close(float(self.data.time) - self.t0)
            c.update(self.contact_log.summary())
            c["space_guard"] = "on" if self.space is not None and self.space.guard is not None else "off"
        return dict(knocked=self.knocks.knocks, place_moves=self.knocks.moves,
                    knocked_by_person_task=[dict(task=x["task"], actor="person", **k) for x in self.tasks
                                            for k in x.get("knocked", ())],
                    places_moved={p: round(float(np.linalg.norm(engine._box(p)[2][:2] - c0[:2])), 3)
                                  for p, c0 in self.place_start.items()
                                  if np.linalg.norm(engine._box(p)[2][:2] - c0[:2]) > KNOCK_M},
                    objects_on_floor=floor, crumbs_on_floor=engine.cleaning_quality()["crumbs_on_floor"],
                    human_robot=c)  # fmt: skip

    def s3(self) -> dict:
        decisions = [json.loads(x) for x in (self.out / "decisions.jsonl").read_text().splitlines() if x.strip()]
        failed = [x for x in self.tasks if x.get("task_satisfied") is not True and "t_end" in x]
        t0 = self.t0
        order = []
        for e in self.engine.events:
            if e["event"] in ("at", "clean") and e["t"] > t0:
                t = round(e["t"] - t0, 2)
                if e["event"] == "clean":
                    actor = (self.ledger.stain_credit.get(e["object"]) or ("unattributed",))[0]
                else:
                    actor = self.ledger.mover_of(e["object"])
                order.append(dict(t=t, event=e["event"], object=e["object"], place=e.get("place"), actor=actor))
        return dict(decisions=len(decisions), counted_decisions=self.decisions_counted,
                    tasks=[x["task"] for x in self.tasks],
                    concurrent_refusals=sum(1 for x in decisions if x.get("start_error")),
                    blocked_by_robot=sum(1 for x in decisions if any("robot is working there" in str(w)
                                                                       for w in (x.get("blocked") or {}).values())),
                    failed=[dict(task=x["task"], actor="person", error=x.get("motion_error"), result=x.get("result"))
                            for x in failed],
                    space_guard=self.space.summary() if self.space is not None else None,
                    obstruction=self.obstruction.summary() if self.obstruction is not None else None,
                    order_of_completion=order, goal_fact_order=self.ledger.order)  # fmt: skip

    def s4(self) -> dict:
        if self.protocol is None:
            return dict(messages=0, words=dict(person=0, robot=0), transport_violations=[], robot_questions=0,
                        robot_questions_answered=0, delegations=0,
                        note="language off: no channel; each acts on what it sees" if self.args.robot_model != "none"
                        else "no robot")  # fmt: skip
        out = self.protocol.summary(True, self.t0)
        out["talker"] = self.args.talker
        return out

    def handover_block(self) -> dict:
        def rows(kind):
            return [dict(task=x["task"], t_start=x.get("t_start"), t_end=x.get("t_end"), ok=x.get("task_satisfied"),
                         error=x.get("motion_error")) for x in self.tasks if x["task"].startswith(kind)]  # fmt: skip

        return dict(person_to_robot=rows("PassTool_"), robot_to_person=rows("TakeFromRobot_"),
                    releases_on_pull=self.handovers, person_waits=self.waits_for_robot,
                    person_declines_replaced=self.guarded, robot_end_routine=self.end_log,
                    note="robot to person: the person takes what the robot holds still within reach (TakeFromRobot); "
                         + ("the robot's hand opens only when the robot commands it (the H+R evaluation: no release "
                            "on pull, as on every task)" if getattr(self, "shared_robot", False) else
                            "the robot's hand opens once the person's holds it too (release on pull: a harness reflex "
                            "the robot's notes describe, not its model's decision)"))  # fmt: skip

    def robot_usage(self) -> dict | None:
        if self.args.robot_model == "none":
            return None
        s = self.robot_summary
        run = getattr(self.robot, "run", None)
        if run is not None:
            s = self.robot.summary(None)
        s = s or {}
        provider = s.get("provider") or {}
        decisions = self.robot_decisions()
        per_call = []
        for d in decisions:
            tok = (d.get("meta") or {}).get("tokens") or {}
            inp = int(tok.get("input") or 0)
            per_call.append(dict(k=d.get("k"), input=inp, cached_input=int(tok.get("cached_input") or 0),
                                 share=round(int(tok.get("cached_input") or 0) / inp, 3) if inp else None,
                                 cost_usd=tok.get("cost_usd"), latency_s=d.get("latency_s"),
                                 error=(d.get("meta") or {}).get("error"),
                                 **({"applied": False} if d.get("kind") == "unapplied" else {})))  # fmt: skip
        spend = s.get("spend") or {}
        cap = self.args.robot_max_cost_usd if paid_route(self.args.robot_model) in PAID_MODELS else None
        return dict(provider=provider.get("provider"), model=provider.get("model"),
                    cache_mode=provider.get("cache_mode"), calls=s.get("llm_calls"), decisions=s.get("decisions"),
                    tokens=s.get("tokens"), cached_share=s.get("cached_share"), per_call=per_call,
                    cost_usd=(s.get("cost") or {}).get("usd"), per_call_usd=(s.get("cost") or {}).get("per_call_usd"),
                    cap_usd=cap, cap_reached=s.get("stopped_by_harness") in ("spend_cap", "cost_unknown"),
                    spend=spend, stopped_by_harness=s.get("stopped_by_harness"), gave_up=s.get("gave_up"),
                    cache_guard=s.get("cache_guard"), freeze_s=s.get("freeze_s"), plan_s=s.get("plan_s"),
                    agent_usage=s.get("agent_usage"), run=s.get("run"))  # fmt: skip

    def person_usage(self) -> dict:
        sel = self.selector
        if isinstance(sel, str) or sel is None:
            return dict(policy=self.args.human_policy, model=None, calls=0, note="the State Engine's baseline policy")
        summary = sel.summary()
        paid = summary.get("endpoint") == "openrouter"
        out = dict(policy="qwen", endpoint="openrouter" if paid else "local",
                   url_kind="OpenRouter chat completions" if paid else "local server (QWEN_URL base)")  # fmt: skip
        out.update(summary)
        out["model"] = self.person_label()
        return out

    def attribution(self) -> dict:
        led = self.ledger.summary(self.engine.facts())
        return dict(facts=led["facts"], events=self.ledger.events,
                    rules=dict(at_empty_tool_returned="last holder, else last toucher, else unattributed",
                               swept="majority holder of the broom whose pan took the zone's crumbs",
                               clean="holder of the moving towel", aligned="the actor running AlignBoard"),
                    note="heuristics over the observed holders, touches and effects")  # fmt: skip

    def leak_audit(self) -> dict | None:
        from cooke.tasks.cleanup import collab as ccl

        if self.args.robot_model == "none":
            return None
        d = self.robot_dir()
        if d is None:
            return dict(note="the robot made no call: nothing to audit")
        return ccl.audit_run_folder(d, self.spec, self.lang, ccl.robot_goal(self.spec, self.lang, self.recipe),
                                    ccl.turn_instruction(self.lang, self.recipe, self.shared_robot), self.recipe)  # fmt: skip

    def limitations(self) -> list[str]:
        from cooke.tasks.cleanup import collab as ccl

        mode, latency = self.timing if self.args.robot_model != "none" else ("free", None)
        if mode == "free":
            timing = "physics frozen while either model decides (free timing)"
        elif mode == "charged":
            timing = ("charged timing: the world and the person move on while the robot's model thinks, its answer "
                      "applying at sim t_issue + the call's measured latency (the call blocks the wall clock, not the "
                      "sim); physics frozen while the person decides")  # fmt: skip
        else:
            timing = (f"fixed timing: each robot answer applies at sim t_issue + {latency:g} s whatever the call took, "
                      "the world and the person moving on meanwhile; physics frozen while the person "
                      "decides")  # fmt: skip
        out = ["one person (kinematic grasps: a weld within 4.5 cm) and the robot (contact grasps) on one table",
               "sweeping and wiping are motion-driven proxies (cleanup_effects)", timing,
               "attribution and knock actors are heuristics over holders, touches and effects"]  # fmt: skip
        if mode != "free":
            out.append("what the robot holds still while its model thinks is not held out to the person (TakeFromRobot "
                       "counts the stillness of its hold turns, or any after a hand-over line)")  # fmt: skip
        if self.args.robot_model == "scripted":
            out.append("scripted robot: the free stand-in (one carry), a plumbing run, not a result")
        if self.args.robot_model == "perturb":
            out.append("perturbing robot: a free scripted robot making the paid robot's disturbances on a seed (its "
                       "arms where they reach, else logged scene edits; perturbations.json): a diagnostic of the "
                       "person's handling, not a result")  # fmt: skip
        if self.args.robot_model == "none":
            out.append("no robot: the solo baseline through the H-R loop")
        if self.args.talker == "scripted":
            out.append("scripted talker: fixed lines, a plumbing run of the channel")
        person = self.person_settings()
        if person is not None:
            out.append(f"the person's model is hosted ({person['model']} on OpenRouter, routed by "
                       f"{json.dumps(person['provider'])}; the provider that answered is recorded per request in "
                       "person_calls.jsonl)" + ("" if person["send_seed"] else ", not seeded: each seed is an "
                                                "independent draw") + "; its decisions freeze physics, so its latency "
                       "costs wall time only")  # fmt: skip
        if self.contact.get("mode") == "passthrough":
            out.append("person-robot contacts pass through (no physical interaction)")
        elif self.space is not None and self.space.guard is not None:
            out.append("the person's motion is admitted against the robot's live geometry each tick (shared-space "
                       "guard: his hand waits short of its arm with the grasp kept, gives the task up after "
                       f"{ccl.GUARD_GIVE_UP_S:g} s); with language on he asks it to move its arm")  # fmt: skip
        elif self.args.robot_model != "none":
            out.append("no shared-space guard (CLEANUP_SPACE_GUARD=0): the person's reach pushes through the arm")
        if self.args.robot_model != "none":
            out.append("the robot's release on pull is a harness reflex (its hand opens once the person's holds what "
                       "it holds), described to the robot, not decided by its model")  # fmt: skip
        return out


if __name__ == "__main__":
    main()
