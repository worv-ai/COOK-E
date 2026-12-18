"""Connect the Canapé human executor to a model robot or a second Qwen person.

CollabPerson controls each person. The partner manages shared dialogue, budgets,
robot observations and human recovery tasks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
PREFIX = "CANAPE_COLLAB_"
REHEARSAL = os.environ.get("HRC_REHEARSAL") == "1"
IDLE_ROBOT = os.environ.get("HRC_IDLE_ROBOT") == "1" and not REHEARSAL
HUMAN_STANDIN = os.environ.get("HRC_HUMAN_STANDIN") == "1" and not REHEARSAL
PAIR_QWEN = os.environ.get("CANAPE_COLLAB_PARTNER") == "person"
PROMPTS = ROOT / "configs/tasks/canape/prompts"
GRID_CELL = (320, 240)
VIDEO_HZ = 10.0
CLUTTER_HOLD_S = 2.0
PARK_RAD_S = 0.5
MISALIGN_MM = 12.0
MISALIGN_DEG = 25.0
RECIPE_OFFSET_MM = {"shrimp": 14.0, "lemon": 9.0}
RECIPE_TILT_DEG = {"shrimp": 10.0}
REPEATED_FAILURES = 2
RETRY_AFTER_S = 20.0
BLOCKED_RETRY_S = 90.0
JUST_PLACED_S = (
    4.0
)
SHIFT_FAILURES = 2
PAUSE_GRACE_S = 120.0
ON_CANAPE_M = 0.035
RECIPE_WORDS = ("cracker", "cucumber", "herb", "feta", "tomato", "lemon", "olive", "swiss")


def enabled() -> bool:
    return os.environ.get("CANAPE_COLLAB") == "1"


def _env(key, default=None):
    return os.environ.get(PREFIX + key, default)


def requested_settings() -> dict:
    """The run's requested condition, exactly as the launcher set it."""
    settings = dict(
        setting=_env("SETTING"),
        robot_model=(
            "none" if PAIR_QWEN else "scripted" if REHEARSAL or IDLE_ROBOT else _env("ROBOT_MODEL", "gemini-openrouter")
        ),
        robot_api_model=_env("ROBOT_API_MODEL") or None,
        human_model="stand-in (rehearsal)" if REHEARSAL or HUMAN_STANDIN else _env("HUMAN_MODEL", "qwen/qwen3.5-27b"),
        robot_calls=int(_env("ROBOT_CALLS", "300")),
        human_decisions=int(_env("HUMAN_DECISIONS", "400")),
        robot_image_turns=2,
        robot_image_max_bytes=int(_env("ROBOT_IMAGE_MAX_BYTES", "0")),
        robot_max_turns=int(_env("ROBOT_MAX_TURNS", "24")),
        robot_keep_turns=12,
        stall_stop_s=0.0,
        cost_projection_s=400.0,
        cost_rate_factor=2.0,
        robot_replan_s=float(_env("ROBOT_REPLAN_S", "2")),
        human_idle_s=float(_env("HUMAN_IDLE_S", "5")),
        episode_max_usd=float(_env("EPISODE_MAX_USD", "15")),
        human_max_usd=float(_env("HUMAN_MAX_USD", "2")),
        human_reasoning=_env("HUMAN_REASONING") or None,
        human_max_tokens=int(_env("HUMAN_MAX_TOKENS", "400")),
        human_send_seed=_env("HUMAN_SEND_SEED", "True") == "True",
        human_sampling=json.loads(_env("HUMAN_SAMPLING", "null")),
        human_provider=json.loads(_env("HUMAN_PROVIDER", "null")),
        robot_infra_retries=int(_env("ROBOT_INFRA_RETRIES", "0")),
        robot_image_window=_env("ROBOT_IMAGE_WINDOW") or None,
        robot_text_window=_env("ROBOT_TEXT_WINDOW") or None,
        robot_text_trim=_env("ROBOT_TEXT_TRIM", "False") == "True",
        robot_reasoning_trim=_env("ROBOT_REASONING_TRIM", "False") == "True",
        robot_policy=_env("ROBOT_POLICY") or None,
        robot_end=_env("ROBOT_END", "park"),
        human_reservation_usd=0.01,
        call_reservation_usd=float(_env("CALL_RESERVATION_USD", "0.10")),
        human_timing="freeze",
        robot_timing=_env("ROBOT_TIMING", "freeze"),
        initial_order=_env("INITIAL_ORDER", "human_first"),
    )
    if settings["setting"] not in ("private", "shared", "shared_talk"):
        raise ValueError("CANAPE_COLLAB_SETTING must be private, shared or shared_talk")
    if settings["human_timing"] != "freeze" or settings["robot_timing"] not in ("freeze", "charged"):
        raise ValueError("Canape collaboration: the person is freeze; the robot is freeze or charged")
    from cooke.robot.model_robot_providers import PAID_OPENROUTER

    unmetered = False
    from cooke.robot.model_robot_vla import is_free_vla, is_vla

    vla = is_vla(settings["robot_model"])
    if vla and is_free_vla(settings["robot_model"]):
        unmetered = True
    elif vla:
        settings["robot_model_agent"] = settings["robot_model"].split("+", 1)[1]
    if (
        (settings.get("robot_model_agent") or settings["robot_model"]) not in PAID_OPENROUTER
        and not unmetered
        and not (REHEARSAL or IDLE_ROBOT or PAIR_QWEN)
    ):
        raise ValueError("Use an OpenRouter robot route")
    if not unmetered and not 0 <= settings["call_reservation_usd"] < settings["episode_max_usd"]:
        raise ValueError("Budget requires a nonnegative per-call reservation below the episode cap")
    if not 0 < settings["human_reservation_usd"] < settings["human_max_usd"]:
        raise ValueError("The human budget requires a positive per-call reservation below its cap")
    if settings["initial_order"] != "human_first":
        raise ValueError("Only human_first initial order is implemented")
    for key in ("robot_calls", "human_decisions"):
        if settings[key] <= 0:
            raise ValueError(f"{key} must be positive")
    return settings


def _meter_class():
    from cooke.agents.openrouter_provider import SpendCapReached, SpendMeter

    class ReservingMeter(SpendMeter):
        """One combined episode meter: refuse a call whose worst-case reservation would cross the cap."""

        def __init__(self, cap_usd, reservation_usd):
            self.reservation_usd = float(reservation_usd)
            self.refused = 0
            super().__init__(cap_usd)

        def check(self):
            with self.lock:
                if self.cap_usd > 0 and self.cost_usd + self.reservation_usd > self.cap_usd:
                    self.refused += 1
                    raise SpendCapReached(
                        f"Episode budget: {self.cost_usd:.3f} spent + {self.reservation_usd:.3f} reserved would "
                        f"exceed {self.cap_usd:.2f} USD; no request sent",
                        self.summary_locked(),
                    )

        def add(self, usage):
            if usage.get("cost_usd") is not None:
                return super().add(usage)
            super().add(dict(usage, cost_usd=self.reservation_usd))
            with self.lock:
                self.unknown_cost_calls += 1
                return self.summary_locked()

        def summary_locked(self):
            return dict(super().summary_locked(), reservation_usd=self.reservation_usd, refused_calls=self.refused)

    return ReservingMeter


def _robot_meter(settings):
    from cooke.agents.openrouter_provider import SpendMeter

    cap, reservation = settings["episode_max_usd"], settings["call_reservation_usd"]
    return SpendMeter(cap) if reservation == 0 else _meter_class()(cap, reservation)


class _Video:
    def __init__(self, path, size):
        import subprocess

        from imageio_ffmpeg import get_ffmpeg_exe

        self.size = size
        self.proc = subprocess.Popen(
            [
                get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{size[0]}x{size[1]}",
                "-r",
                str(VIDEO_HZ),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, rgb):
        self.proc.stdin.write(np.ascontiguousarray(rgb, np.uint8).tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def compact_history(messages, max_turns, keep_turns, keep_images):
    """Bound the native robot history without breaking prompt caching.

    The history is left byte-identical between compactions, so the provider's prefix cache keeps hitting. Only when
    it holds more than ``max_turns`` observation messages is it compacted once: the system message, then the last
    ``keep_turns`` turns (each starting at an observation message), with a note on the first kept observation and
    camera images kept only in the last ``keep_images`` observations. Tool-call/result pairs stay intact.
    Returns (messages, compacted?)."""
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(users) <= max_turns:
        return messages, False
    start = users[-keep_turns]
    dropped = len(users) - keep_turns
    kept = [messages[0]] + [dict(m) for m in messages[start:]]
    first = kept[1]
    note = {"type": "text", "text": f"[{dropped} earlier turns omitted to bound the conversation length]"}
    first["content"] = [note] + (
        list(first["content"])
        if isinstance(first["content"], list)
        else [{"type": "text", "text": str(first["content"])}]
    )
    return trim_old_turns(window_images(kept, keep_images)), True


OLD_TURN_LINES = ("Instruction: ", "Arm joint angles, radians", "left_joint", "right_joint", "Camera calibration: ")


def trim_old_turns(messages):
    """At compaction only (the cache prefix breaks there anyway), drop what an old turn no longer needs.

    Assistant replies before the latest lose their reasoning text and encrypted reasoning_details: the next call
    re-billed every earlier reasoning token as input (once, input grew 1.02 tokens per previous reasoning token,
    about a third of the input), and their plan stays in the tool call and its note. Older observations lose the
    goal instruction line, arm joint angles and the camera calibration JSON, which the current observation always repeats (the
    FRUIT_ROBOT_TEXT_TRIM). The latest reply and observation are untouched."""
    last_reply = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    out = []
    for i, message in enumerate(messages):
        if message.get("role") == "assistant" and i != last_reply:
            message = {k: v for k, v in message.items() if k not in ("reasoning", "reasoning_details")}
        elif message.get("role") == "user" and i != last_user and isinstance(message.get("content"), list):
            parts = []
            for p in message["content"]:
                if p.get("type") == "text":
                    lines = [s for s in p["text"].split("\n") if not s.startswith(OLD_TURN_LINES)]
                    p = dict(p, text="\n".join(lines))
                parts.append(p)
            message = dict(message, content=parts)
        out.append(message)
    return out


def window_images(messages, keep):
    """Keep camera images only in the last ``keep`` user messages; older images become a short text note.

    the native Gemini history keeps every view; canape episodes are long enough that the request grew past
    the provider's 20 MB body limit (HTTP 413) and returned empty answers. Text history (tool calls, results,
    person lines) is unchanged, and the earlier prefix stays byte-stable for prompt caching."""
    seen = 0
    out = list(messages)
    for i in range(len(out) - 1, -1, -1):
        message = out[i]
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        seen += 1
        if seen <= keep:
            continue
        parts = message["content"]
        if not any(p.get("type") == "image_url" for p in parts):
            continue
        dropped = sum(p.get("type") == "image_url" for p in parts)
        kept = [p for p in parts if p.get("type") != "image_url"]
        kept.append({"type": "text", "text": f"[{dropped} camera views of this earlier observation omitted]"})
        out[i] = dict(message, content=kept)
    return out


def robot_geoms(model):
    """Collision geoms of the YAM rig subtree (for the human's shared-space guard)."""
    rig = model.body("robot_rig").id
    bodies = {b for b in range(model.nbody) if _ancestor(model, b, rig)}
    return [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies and int(model.geom_group[g]) in (0, 3)]


def _ancestor(model, body, root):
    while body > 0:
        if body == root:
            return True
        body = int(model.body_parentid[body])
    return False


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


from scripts.run.canape.collab_person import (  # noqa: E402,F401  (the person half; names kept here)
    PROBE_START_NOTE,
    CollabPerson,
    RehearsalHumanClient,
    held_transfer_rule,
    probe_same_start,
    recovery_diagnosis,
)


class CollabPartner:
    """Everything pair_run needs to host a Qwen human with a model robot partner (module docstring): what the persons
    share and the robot. The person himself is ``self.person`` (collab_person.CollabPerson, with his PersonSeat).
    ``partner="person"`` (the Qwen H-H condition): ``people`` model persons and no robot; each one's partner is the
    other person."""

    def __init__(self, out: Path, model, data, script: dict, scenario: Path, script_path: Path, seed: int,
                 people: int = 1, partner: str = "robot"):  # fmt: skip
        if (partner, int(people)) not in (("robot", 1), ("person", 2)):
            raise ValueError("Canape collaboration: one person with the robot, or two persons with each other")
        self.out, self.model, self.data, self.script, self.seed = Path(out), model, data, script, int(seed)
        from cooke.human.human_policy import OTHER_PERSON, PARTNER_NOUN

        self.partner_kind = partner
        self.partner_noun = PARTNER_NOUN if partner == "robot" else OTHER_PERSON
        self.scenario, self.script_path = Path(scenario), Path(script_path)
        self.settings = requested_settings()
        from cooke.runtime.run_spec import benchmark_setting

        condition = self.settings["setting"]
        _, information, dialogue = benchmark_setting(condition, dialogue=condition != "shared")
        setting = "shared" if condition == "shared_talk" else condition
        if partner == "person" and setting != "shared":
            raise ValueError("pair-qwen: both persons know the recipe (shared or shared_talk)")
        self.resolved = dict(
            benchmark_setting=setting,
            condition=condition,
            task_information=information,
            dialogue_enabled=dialogue,
            robot_recipe_disclosure="full recipe" if setting == "shared" else "menu names only",
        )
        os.environ["ROBOT_TALK"] = "on" if dialogue else "off"
        from cooke.runtime import talk_channel
        from cooke.runtime.run_usage import RunUsage

        talk_channel.channel().reset()
        self.talk = talk_channel.channel()
        self.talk.active = dialogue
        self.usage = RunUsage(self.out)
        self.meter = _robot_meter(self.settings)
        self.human_meters = [_meter_class()(self.settings["human_max_usd"], self.settings["human_reservation_usd"])
                             for _ in range(int(people))]  # fmt: skip
        self.human_meter = self.human_meters[0]
        self.robot_retired = None
        self.task_doc = yaml.safe_load((Path(script["task_dir"]) / "task.yaml").read_text())
        self.recipe_text = (PROMPTS / "recipe.md").read_text().strip()
        self.robot_geoms = robot_geoms(model) if partner == "robot" else []
        self.robot = None
        self.qwen = None
        self.t0 = float(data.time)
        self.human_ready = False
        self.timeline = (self.out / "timeline.jsonl").open("w", buffering=1)
        self.stop = None
        self.videos = {}
        self.next_video = self.t0
        self.human_paused_since = None
        self.human_busy = False
        from cooke.tasks.canape.skills import dishes

        self.dish_places = {n: data.xpos[model.body("prop_" + n).id].copy() for n in dishes(model)}
        self.test_clutter = []
        self.persons = [CollabPerson(self, i, int(people)) for i in range(int(people))]
        self.person = self.persons[0]

    def place_test_clutter(self, spec: str) -> list:
        """Test helper only (tests/test_canape_collab_return_dish.py; "cracker_r_5:plate_3,cracker_r_6:plate_3"): before the
        episode, drop these pieces at the centre of a menu plate (stacked), as a misbehaving robot might leave them.
        An entry may add an offset from the plate centre, item:plate:dx:dy (metres), e.g. a herb cheese 28 mm off
        a cracker. An ingredient dish (sauce_bowl_r_5:plate_3:0.068:0.070, as the robot dragged it in a shared
        run) is dropped from just above the plate top with the food lying in it. Recorded in collab_condition.json;
        real rollouts leave it empty."""
        placed = []
        for entry in (p for p in spec.split(",") if p):
            item, plate, *offset = entry.split(":")
            dx, dy = (float(v) for v in offset) if offset else (0.0, 0.0)
            if item in self.dish_places:
                placed.append(self._place_test_dish(item, plate, dx, dy))
                continue
            body = self.model.body("prop_" + item)
            joint = body.jntadr[0]
            if joint < 0 or self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"test clutter {item} has no free joint")
            a, v = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
            centre = self.data.xpos[self.model.body("prop_" + plate).id]
            level = sum(
                1
                for p in placed
                if p["plate"] == plate and math.hypot(p["offset_m"][0] - dx, p["offset_m"][1] - dy) < 0.03
            )
            self.data.qpos[a : a + 3] = [centre[0] + dx, centre[1] + dy, centre[2] + 0.015 + 0.015 * level]
            self.data.qpos[a + 3 : a + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[v : v + 6] = 0.0
            placed.append(dict(item=item, plate=plate, offset_m=[dx, dy]))
        if placed:
            mujoco.mj_forward(self.model, self.data)
        return placed

    def _place_test_dish(self, dish, plate, dx, dy) -> dict:
        """Test fixture only: move a dish to plate centre + (dx, dy), its bottom 5 mm above the plate top, with the free
        pieces lying in it moved by the same offset."""
        from cooke.kitchen.props import geom_points
        from cooke.human.scripted_human import collision_geoms

        m, d = self.model, self.data
        b = m.body("prop_" + dish).id
        points = geom_points(m, d, collision_geoms(m, b))
        bottom, radius = points[:, 2].min(), 0.5 * max(np.ptp(points[:, 0]), np.ptp(points[:, 1]))
        target = d.xpos[m.body("prop_" + plate).id]
        top = geom_points(m, d, collision_geoms(m, m.body("prop_" + plate).id))[:, 2].max()
        delta = np.r_[target[:2] + (dx, dy) - d.xpos[b][:2], top + 0.005 - bottom]
        moved = []
        for j in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            k = int(m.jnt_bodyid[j])
            name = m.body(k).name or ""
            inside = (
                np.linalg.norm(d.xpos[k][:2] - d.xpos[b][:2]) <= radius
                and bottom - 0.002 <= d.xpos[k][2] <= bottom + 0.08
            )
            if k == b or (name.startswith("prop_") and inside):
                a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
                d.qpos[a : a + 3] += delta
                d.qvel[v : v + 6] = 0.0
                moved.append(name.removeprefix("prop_"))
        return dict(item=dish, plate=plate, offset_m=[dx, dy], dish_moved=sorted(set(moved) - {dish}))

    def make_human(self, catalogue: dict, index: int = 0):
        """Person ``index``'s policy (QwenHuman), built by the person."""
        q = self.persons[index].make_human(catalogue)
        if index == 0:
            self.qwen, self.human_sources = q, self.persons[0].human_sources
        return q

    def budget_exception(self, exc) -> bool:
        """A human request refused by the human budget ends the run as a budget stop, not an error."""
        from cooke.agents.openrouter_provider import SpendCapReached

        return isinstance(exc, SpendCapReached) and bool(self.human_meter.refused)

    def guard_state(self, holds, busy) -> None:
        """Per control tick, from pair_run: each person's shared-space hold ((since, reason), since None when he
        moves) and whether he is in a task."""
        for person, (since, reason), in_task in zip(self.persons, holds, busy):
            person.human_paused_since, person.human_pause_reason, person.human_busy = since, reason, bool(in_task)
            if person.seat is not None and person.executor is not None:
                person.seat.hooks.held_clock_reset(person.seat)
        self.human_paused_since = next((since for since, _ in holds if since is not None), None)
        self.human_busy = any(busy)

    recovery_diagnosis = staticmethod(recovery_diagnosis)

    def robot_observed(self, engine_state: dict) -> dict:
        """What the person can see of the robot, as on every task: its hands (position, velocity), what they hold, and
        once it has stopped for good the shared notice (blocked_rule.robot_stopped)."""
        from cooke.evaluation.blocked_rule import robot_stopped

        executor = getattr(self.robot, "executor", None)
        hands = {}
        if executor is not None:
            for arm in executor.tracker.arms:
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, arm.site, velocity, 0)
                hands[arm.spec.side] = dict(position_xyz=np.round(self.data.site_xpos[arm.site], 3).tolist(),
                                            velocity_xyz=np.round(velocity[3:], 3).tolist())  # fmt: skip
        held = {name: who[1] for name, who in (engine_state.get("holders") or {}).items() if who and who[0] == "robot"}
        return robot_stopped(dict(hands=hands, holding=held), self.robot_retired is not None)

    def robot_timing(self):
        """model_robot timing: freeze = 'free' (physics waits for the answer), non-freeze = 'charged'."""
        return ("charged", None) if self.settings["robot_timing"] == "charged" else ("free", None)

    def robot_goal(self):
        return PROMPTS / f"robot_{self.resolved['benchmark_setting']}.yaml"

    def make_robot(self, render_model, fixtures):
        from cooke.robot import model_robot_vla as mrv

        if mrv.is_vla(self.settings["robot_model"]) and not (REHEARSAL or IDLE_ROBOT):
            return self.make_vla_robot(render_model, fixtures)
        from cooke.robot import model_robot as mr
        from cooke.robot.kitchen_robots import arm_drive, finger_drive
        from cooke.robot.model_robot_providers import make_provider
        from cooke.runtime.run_spec import prompt_profile
        from cooke.kitchen.scene_layout import (
            LAYOUT_DIR,
            read_layout,
            scenario_kitchen_layout,
        )

        m = self.model
        graspable = mr.robot_graspable_bodies(m, "prop_")
        layout = LAYOUT_DIR / scenario_kitchen_layout(read_layout(self.scenario))
        inputs = self.out / "robot" / "model_policy" / "inputs"
        provider = (make_provider("scripted", inputs) if REHEARSAL or IDLE_ROBOT
                    else make_provider(self.settings["robot_model"], inputs, max_cost_usd=self.settings["episode_max_usd"],
                                       api_model=self.settings["robot_api_model"],
                                       **mr.history_settings(self.settings),
                                       meter=self.meter))  # fmt: skip
        keep = self.settings["robot_image_turns"]
        max_turns, keep_turns = self.settings["robot_max_turns"], self.settings["robot_keep_turns"]
        if getattr(provider, "native_history", False) and max_turns > 0:
            native = provider._native_messages
            self.compactions = []

            def compacted(instructions, prompt, paths):
                messages, labels = native(instructions, prompt, paths)
                messages, done = compact_history(messages, max_turns, keep_turns, keep)
                if done:
                    self.compactions.append(round(float(self.data.time) - self.t0, 2))
                return messages, labels

            provider._native_messages = compacted
            provider.policy.transport_deviations.append(
                f"canape collab: when the native history exceeds {max_turns} observations it is compacted once to the "
                f"last {keep_turns} turns, with camera images only in the last {keep} observations (request size and "
                "cost). Between compactions the history is unchanged, so prompt caching applies."
            )
            provider.policy.metadata["history_format"] = f"native-tools-compact-{max_turns}-{keep_turns}-{keep}-canape"
        os.environ[mr.RUN_ID_ENV] = "robot"
        controller = SimpleNamespace(mj_model=m, mj_data=self.data, episodes=None, pouring=None, fixtures=fixtures)
        self.robot = mr.ModelRobotControl(
            controller,
            "yam",
            self.settings["robot_model"],
            finger=finger_drive("yam", "real"),
            arm=arm_drive("yam", "real"),
            graspable_bodies=graspable,
            root=self.out,
            scenario=str(self.scenario),
            kitchen_layout=layout,
            render_model=render_model,
            replan_s=self.settings["robot_replan_s"],
            timing=self.robot_timing(),
            max_cost_usd=self.settings["episode_max_usd"],
            max_calls=self.settings["robot_calls"],
            infra_retries=self.settings["robot_infra_retries"],
            image_max_bytes=self.settings["robot_image_max_bytes"],
            goal="",
            require_recording=False,
            worker=mr.SyncWorker(),
            provider=provider,
            settings=dict(
                experiment="canape collab",
                setting=self.resolved["benchmark_setting"],
                robot_shared_execution_guard=False,
                human_shared_space_guard=True,
                mujoco_contacts="unchanged",
                human_only_assistance="actor person only",
            ),
        )
        policy, goal, sources = prompt_profile(self.robot_goal(), self.robot.policy_instructions, None)
        if self.settings["robot_policy"]:
            policy = prompt_profile(self.settings["robot_policy"], policy)[0]
        if not self.resolved["dialogue_enabled"] and "Communication is disabled" not in policy:
            from cooke.runtime import talk_channel

            policy += "\n" + talk_channel.ROBOT_NO_DIALOGUE
        self.robot.policy_instructions, self.robot.goal_override = policy, goal
        self.robot.usage_log = self.usage
        self.robot_sources = sources
        self.robot.request_enabled = False
        self.audit = self.information_audit()
        if self.resolved["benchmark_setting"] == "private" and self.audit["recipe_words_in_robot_input"]:
            raise ValueError(f"Private recipe leaked into the robot input: {self.audit['recipe_words_in_robot_input']}")
        return self.robot

    def make_vla_robot(self, render_model, fixtures):
        """The MolmoAct2 VLA modes (model_robot_vla; configs/benchmark/vla.yaml): ``molmoact2`` (the VLA alone, no
        API), ``molmoact2+astra`` (the agent's provider as make_robot builds it, with this task's compaction rule,
        tool instruct_vla) or ``molmoact2+planner`` (robot_control builds the planner; attach_robot_seat gives it its
        summary). Everything else as make_robot: drives, guards, worker, caps, prompt profile, audit."""
        from cooke.robot import model_robot as mr
        from cooke.robot import model_robot_vla as mrv
        from cooke.robot.kitchen_robots import arm_drive, finger_drive
        from cooke.robot.model_robot_providers import make_provider
        from cooke.runtime.run_spec import prompt_profile
        from cooke.kitchen.scene_layout import (
            LAYOUT_DIR,
            read_layout,
            scenario_kitchen_layout,
        )

        m, name = self.model, self.settings["robot_model"]
        graspable = mr.robot_graspable_bodies(m, "prop_")
        layout = LAYOUT_DIR / scenario_kitchen_layout(read_layout(self.scenario))
        inputs = self.out / "robot" / "model_policy" / "inputs"
        agent = name.split("+", 1)[1] if "+" in name else None
        provider = None
        if agent == "astra":
            provider = make_provider(agent, inputs, max_cost_usd=self.settings["episode_max_usd"],
                                     api_model=self.settings["robot_api_model"], **mr.history_settings(self.settings),
                                     meter=self.meter)  # fmt: skip
            keep = self.settings["robot_image_turns"]
            max_turns, keep_turns = self.settings["robot_max_turns"], self.settings["robot_keep_turns"]
            if getattr(provider, "native_history", False) and max_turns > 0:
                native = provider._native_messages
                self.compactions = []

                def compacted(instructions, prompt, paths):
                    messages, labels = native(instructions, prompt, paths)
                    messages, done = compact_history(messages, max_turns, keep_turns, keep)
                    if done:
                        self.compactions.append(round(float(self.data.time) - self.t0, 2))
                    return messages, labels

                provider._native_messages = compacted
                mrv.note_compaction(
                    provider,
                    (
                        f"canape collab: when the native history exceeds {max_turns} observations it is compacted once to "
                        f"the last {keep_turns} turns, with camera images only in the last {keep} observations (request "
                        "size and cost). Between compactions the history is unchanged, so prompt caching applies."
                    ),
                    f"native-tools-compact-{max_turns}-{keep_turns}-{keep}-canape",
                )
        os.environ[mr.RUN_ID_ENV] = "robot"
        controller = SimpleNamespace(mj_model=m, mj_data=self.data, episodes=None, pouring=None, fixtures=fixtures)
        self.robot = mrv.robot_control(
            controller, "yam", name, vla=mrv.runner_spec("canape", mrv.backend_of(name)),
            finger=finger_drive("yam", "real"),
            arm=arm_drive("yam", "real"), graspable_bodies=graspable, root=self.out,
            scenario=str(self.scenario), kitchen_layout=layout, render_model=render_model,
            replan_s=self.settings["robot_replan_s"], timing=self.robot_timing(),
            max_cost_usd=self.settings["episode_max_usd"] if agent is not None else 0.0,
            max_calls=self.settings["robot_calls"], infra_retries=self.settings["robot_infra_retries"],
            image_max_bytes=self.settings["robot_image_max_bytes"],
            goal="", require_recording=False, worker=mr.SyncWorker(), provider=provider,
            settings=dict(experiment="canape collab", setting=self.resolved["benchmark_setting"],
                          robot_shared_execution_guard=False, human_shared_space_guard=True,
                          mujoco_contacts="unchanged", human_only_assistance="actor person only", vla_mode=name),
        )  # fmt: skip
        if agent is not None:
            policy, goal, sources = prompt_profile(self.robot_goal(), self.robot.policy_instructions, None)
            if self.settings["robot_policy"]:
                policy = prompt_profile(self.settings["robot_policy"], policy)[0]
            if not self.resolved["dialogue_enabled"] and "Communication is disabled" not in policy:
                from cooke.runtime import talk_channel

                policy += "\n" + talk_channel.ROBOT_NO_DIALOGUE
            self.robot.policy_instructions, self.robot.goal_override = policy, goal
            self.robot_sources = sources
        else:
            self.robot.goal_override = self.robot.vla_goal
            self.robot_sources = {"vla.yaml": "configs/benchmark/vla.yaml"}
        self.robot.usage_log = self.usage
        self.robot.request_enabled = False
        self.audit = self.information_audit()
        return self.robot

    def attach_robot_seat(self, engine, skills, profile) -> None:
        """<backend>+planner (vla_robot_seat): the planner's State Engine summary over this run's engine. Other robots:
        nothing."""
        from cooke.robot import model_robot_vla as mrv

        if self.robot is None or not mrv.seat_planner(self.settings["robot_model"]) or REHEARSAL or IDLE_ROBOT:
            return
        from cooke.robot import vla_robot_seat as seat
        from cooke.tasks.canape.observation import CanapeNames
        from cooke.tasks.canape.skills import dishes

        sets = self.task_doc.get("actor_sets") or {"person": "h", "robot": "r"}
        names = CanapeNames(self.task_doc, dishes(self.model),
                            {sets.get("robot", "r"): "your", sets.get("person", "h"): "person"})
        mrv.attach_seat(self.robot, seat.CanapeSummary(engine, profile, names))
        self.audit = self.information_audit()

    def information_audit(self) -> dict:
        robot_text = (self.robot.instructions + "\n" + (self.robot.goal_override or "")).lower()
        schema = json.dumps(self.robot.schema).lower()
        found = sorted({w for w in RECIPE_WORDS if w in robot_text or w in schema})
        forbidden = ("available_tasks", "place", "canape_1", "plate_1", "slot", "state engine")
        internal = sorted({w for w in forbidden if w in robot_text and w != "place"})
        return dict(
            setting=self.resolved["benchmark_setting"],
            recipe_words_in_robot_input=found,
            internal_ids_in_robot_input=internal,
            state_engine_to_robot=getattr(getattr(self.robot, '_provider', None), 'task_summary', None) is not None,
            oracle_pose_to_robot=False,
            human_assistance_scope="actor labels starting with 'person'",
            robot_instructions_sha256=_sha(self.robot.instructions),
            robot_goal_sha256=_sha(self.robot.goal_override or ""),
            robot_schema_sha256=_sha(json.dumps(self.robot.schema, sort_keys=True)),
        )

    def reserve_human_places(self, engine, skills, others=()):
        """Tell the State Engine which logical canape ID the person's in-flight placement was admitted for.
        ``others``: the other model persons' executors (the Qwen H-H condition). The State Engine is one for all, so
        it is told the union: every in-flight placement, and a task withheld after either person's failures."""
        reserved = {}
        for person in (skills, *others):
            current = person.current or {}
            info = current.get("recipe_info", current.get("info")) or {}
            place, item = info.get("place"), info.get("item")
            if place and item:
                reserved[place] = item
        engine.canape_reserved_places = reserved
        engine.canape_clutter = self.plate_clutter(engine, skills.scene)
        engine.canape_crowding = getattr(self, "crowding", {})
        engine.canape_restorable = getattr(self, "restorable", {})
        engine.canape_clutter_on = getattr(self, "clutter_on_canape", {})
        engine.canape_misaligned = self.misaligned_layers(engine, skills.scene)
        engine.canape_failed_tasks = self.failed_tasks(engine, skills)
        engine.canape_recovery_blocking_layers = getattr(self, "recovery_blocking_layers", {})
        engine.canape_access_kept = dict(getattr(self, "access_kept", {}))
        if others:
            self._other_failed_tasks(engine, others)
        engine.canape_recovery_order = self.duplicate_recovery_order(engine.state, skills.scene)
        self.displaced_dishes(engine, skills, others)
        self.track_progress(engine, skills, others)

    def _other_failed_tasks(self, engine, others):
        """The Qwen H-H condition: the other persons' failed tasks, each counted on his own results by a tracker of his
        own (failed_tasks keeps its counts on the object), added to what the State Engine was told."""
        trackers = self.__dict__.setdefault("_other_trackers", {})
        failed = set(engine.canape_failed_tasks)
        layers = {place: list(names) for place, names in engine.canape_recovery_blocking_layers.items()}
        kept = dict(getattr(engine, "canape_access_kept", None) or {})
        for k, person in enumerate(others):
            tracker = trackers.get(k)
            if tracker is None:
                tracker = trackers[k] = CollabPartner.__new__(CollabPartner)
                tracker.model, tracker.data, tracker.t0, tracker.dish_places = (
                    self.model,
                    self.data,
                    self.t0,
                    self.dish_places,
                )
                tracker._dish_forced = self.__dict__.setdefault("_dish_forced", set())
                tracker._shift_failed = self.__dict__.setdefault("_shift_failed", {})
            failed |= set(tracker.failed_tasks(engine, person))
            for place, names in tracker.recovery_blocking_layers.items():
                layers.setdefault(place, []).extend(names)
            for place, task in getattr(tracker, "access_kept", {}).items():
                kept.setdefault(place, task)
        engine.canape_failed_tasks = sorted(failed)
        engine.canape_access_kept = kept
        engine.canape_recovery_blocking_layers = {place: sorted(set(names)) for place, names in layers.items()}

    @staticmethod
    def duplicate_recovery_order(state, scene):
        """Order duplicate slices by measured height, not their object IDs.

        Sandwich recovery also takes the highest obstruction first. Canape
        membership is stored in recipe/item-list order; two same-kind slices
        can physically be stacked in either order. Keep membership/scoring
        untouched and provide this ordering only to human recovery.
        """
        ordered = {}
        for place, row in (state.get("canape") or {}).get("slots", {}).items():
            if not any(len(names) > 1 for names in row.get("toppings", {}).values()):
                continue
            members = list(row.get("members") or [])
            heights = {name: float(scene.data.xpos[scene.body(name)][2]) for name in members}
            if all(np.isfinite(height) for height in heights.values()):
                ordered[place] = sorted(members, key=lambda name: heights[name])
        return ordered

    def displaced_dishes(self, engine, skills, others=()):
        """Ingredient dishes out of their place, for ReturnDish (in a shared run the robot dragged sauce_bowl_r_5
        onto plate 3 and every plate-3 task failed on it): the centre more than DISH_HOME_M from where it belongs for
        CLUTTER_HOLD_S, not in the person's hand and not touched by a robot jaw. A dish a person skill failed on
        ("obstruction <dish> persisted after bounded clearing") counts at once and from 1 cm, until a ReturnDish for
        it starts. Where it belongs: its centre at the start, or the spot the person returned it to (its place taken
        or out of reach: canape_skills._dish_spot). Sets the engine's dish_displaced, dish_home and dish_places."""
        from cooke.tasks.canape.skills import DISH_HOME_M

        now = float(self.data.time) - self.t0
        held = set(skills.human.attached)
        forced = self.__dict__.setdefault("_dish_forced", set())
        returning = self.__dict__.setdefault("_dish_return", {})
        for person in (skills, *others):
            held |= set(person.human.attached)
            current = person.current or {}
            if str(current.get("task", "")).startswith("ReturnDish_") and (current.get("info") or {}).get("return_to"):
                info = current["info"]
                returning[info["item"]] = np.asarray(info["return_to"][:2], float)
                forced.discard(info["item"])
        seen, found, home, held_dishes = getattr(self, "_dish_since", {}), {}, [], []
        for dish, place in self.dish_places.items():
            xy = self.data.xpos[self.model.body("prop_" + dish).id][:2]
            back = returning.get(dish)
            if back is not None and dish not in held and np.linalg.norm(xy - back) <= DISH_HOME_M:
                place[:2] = returning.pop(dish)
            touched = dish not in held and skills.scene.finger_touch(dish)
            if dish in held or touched:
                held_dishes.append(dish)
            if dish in held:
                continue
            away = float(np.linalg.norm(xy - place[:2]))
            if away <= (0.01 if dish in forced else DISH_HOME_M):
                home.append(dish)
            elif not touched:
                found[dish] = seen.get(dish, now - (CLUTTER_HOLD_S if dish in forced else 0.0))
        self._dish_since = found
        engine.canape_dish_displaced = sorted(n for n, since in found.items() if now - since >= CLUTTER_HOLD_S)
        engine.canape_dish_home = sorted(home)
        engine.canape_dish_held = sorted(held_dishes)
        engine.canape_dish_places = {n: [round(float(v), 4) for v in p] for n, p in self.dish_places.items()}

    def plate_clutter(self, engine, scene):
        """Food on a menu plate that the person must move before the plate can hold its three canapes.

        From the observed State Engine rows and the person's own base planner (the same free-space proposals its
        PlaceCracker/PlaceCucumber motion uses):
        - food on the plate that is no recipe layer of any canape (dropped or stacked off-recipe) is clutter;
        - when a missing base no longer fits, each exposed base (no topping yet) that the planner can lay again on
          the same plate with room kept for the rest crowds the plate (ShiftBase: moving
          a correctly chosen but badly placed base instead of discarding it); one that cannot is clutter.
        - two bound bases can overlap even when all three IDs exist (a raised base barely touches the plate rim).
          Move the upper one first, removing its toppings before moving its base.
        Only what stayed for CLUTTER_HOLD_S counts, so a layer that is still settling is never offered. Returns
        the clutter (clutter_on_plate, ClearPlate) and sets self.crowding (crowding_base, ShiftBase).
        """
        canape = (engine.state or {}).get("canape") or {}
        slots = canape.get("slots", {})
        holders = (engine.state or {}).get("holders", {})
        now = float(self.data.time) - self.t0
        seen = getattr(self, "_clutter_since", {})
        found = {}
        overlap_seen = getattr(self, "_base_overlap_since", {})
        overlap_found = {}
        cover_seen = getattr(self, "_member_cover_since", {})
        cover_found = {}
        self._base_above = {}
        food_on = {plate: set(food) for plate, food in (canape.get("plate_food") or {}).items()}
        her = (getattr(engine, "serving_plate", None) or {}).get("name")
        for n, w in ((engine.state or {}).get("where") or {}).items():
            plate = w[len("plate:") :] if w.startswith("plate:") else her if w == "serving_plate" else None
            if plate in {r.get("plate") for r in slots.values()}:
                food_on.setdefault(plate, set()).add(n)
        unaligned = {place for place, _ in getattr(self, "_misaligned_since", {})}
        dish_home = set(canape.get("dish_home") or ())
        for plate, food in sorted(food_on.items()):
            places = {p: r for p, r in slots.items() if r.get("plate") == plate}
            bases = sorted(r["base"] for r in places.values() if r.get("base"))
            layered = set(bases) | {m for r in places.values() for m in r.get("members", [])}
            missing = [p for p, r in places.items() if not r.get("base")]
            if not places:
                continue
            base_kind = self.task_doc["canapes"][next(iter(places.values()))["kind"]]["base"]
            wanted_next = set()
            for r in places.values():
                recipe = self.task_doc["canapes"].get(r.get("kind"), {})
                if not r.get("base") or recipe.get("cheese") and not r.get("cheese"):
                    continue
                tops = r.get("toppings") or {}
                for name in recipe.get("order", list(recipe.get("toppings", {}))):
                    if len(tops.get(name, [])) < int(recipe.get("toppings", {}).get(name, 1)):
                        wanted_next.add(name)
                        break

            on_bases = {m for r in places.values() for m in r.get("members", [])}

            def others(n, carried=()):
                return [m for m in sorted(food) if m != n and m not in carried and m not in on_bases]

            def covered(n):
                p = self.data.xpos[scene.body(n)]
                return [
                    m
                    for m in sorted(food)
                    if m != n
                    and self.data.xpos[scene.body(m)][2] > p[2] + 0.003
                    and np.linalg.norm(self.data.xpos[scene.body(m)][:2] - p[:2]) <= ON_CANAPE_M
                ]

            for n in sorted(food):
                label = str(((engine.state or {}).get("where") or {}).get(n, ""))
                in_dish = label.startswith("bowl:") and label[len("bowl:") :] not in dish_home
                if n in layered or holders.get(n) or in_dish:
                    continue
                is_base = n.split("_h_")[0].split("_r_")[0] == base_kind
                if is_base and missing and covered(n):
                    for place, r in places.items():
                        for m in set(covered(n)) & set(r.get("members", [])):
                            if not holders.get(m):
                                cover_found[(place, m)] = cover_seen.get((place, m), now)
                    continue
                loose_base = (
                    bool(missing)
                    and is_base
                    and getattr(self, "_shift_failed", {}).get(n, 0) < SHIFT_FAILURES
                    and self._fits(scene, plate, n, others(n))
                )
                kind = (
                    "crowding"
                    if loose_base
                    else "restorable" if n.split("_h_")[0].split("_r_")[0] in wanted_next else "clutter"
                )
                found[(kind, plate, n)] = seen.get((kind, plate, n), now)
            observed_bases = sorted(
                set(bases)
                | {
                    n
                    for n in food
                    if n.split("_h_")[0].split("_r_")[0] == base_kind
                    and not str(((engine.state or {}).get("where") or {}).get(n, "")).startswith("bowl:")
                }
            )
            overlaps = {}
            for n in observed_bases:
                p = self.data.xpos[scene.body(n)]
                overlaps[n] = [
                    m
                    for m in observed_bases
                    if m != n
                    and np.linalg.norm(self.data.xpos[scene.body(m)][:2] - p[:2]) <= ON_CANAPE_M
                    and self.data.xpos[scene.body(m)][2] > p[2] + 0.003
                ]
            if isinstance(getattr(self, "model", None), mujoco.MjModel) and len(observed_bases) > 1:
                from cooke.evaluation.physical_state import read_contacts

                names = {scene.body(n): n for n in observed_bases}
                for contact in read_contacts(self.model, self.data, names):
                    if contact.gap > 0.001:
                        continue
                    for lower, upper, sign in (
                        (contact.body_a, contact.body_b, 1),
                        (contact.body_b, contact.body_a, -1),
                    ):
                        if sign * contact.normal_z >= 0.5 and names[upper] not in overlaps[names[lower]]:
                            overlaps[names[lower]].append(names[upper])
            self.__dict__.setdefault("_base_above", {}).update(overlaps)
            for lower, above in overlaps.items():
                for n in above:
                    if not holders.get(lower) and not holders.get(n):
                        key = (plate, lower, n)
                        overlap_found[key] = overlap_seen.get(key, now)
            upper = {n for above in overlaps.values() for n in above}
            for r in places.values():
                n, members = r.get("base"), r.get("members", [])
                if n not in upper or overlaps[n] or any(holders.get(m) for m in [n, *members]):
                    continue
                can_shift = getattr(self, "_shift_failed", {}).get(n, 0) < SHIFT_FAILURES and self._fits(
                    scene, plate, n, others(n, members)
                )
                kind = "crowding" if members or can_shift else "clutter"
                overlap_since = min(
                    (since for (p, _, item), since in overlap_found.items() if p == plate and item == n), default=now
                )
                found[(kind, plate, n)] = min(seen.get((kind, plate, n), now), overlap_since)
            if not missing or any(key[1] == plate for key in found):
                continue
            spare = next((n for n in scene.of(base_kind) if n not in bases), None)
            if spare is None or self._fits(scene, plate, spare, others(spare)):
                continue
            if any(self._base_admitted(engine, scene, place, base_kind) for place in missing):
                continue
            for place, r in places.items():
                n = r.get("base")
                if not n or holders.get(n) or any(holders.get(m) for m in r.get("members", [])):
                    continue
                if r.get("members") and place in unaligned:
                    continue
                if self._fits(scene, plate, n, others(n, r.get("members", []))):
                    found[("crowding", plate, n)] = seen.get(("crowding", plate, n), now)
                elif not r.get("members"):
                    found[("clutter", plate, n)] = seen.get(("clutter", plate, n), now)
        self._clutter_since = found
        self._base_overlap_since = overlap_found
        self._member_cover_since = cover_found
        self.member_covers = {}
        for (place, m), since in cover_found.items():
            if now - since >= CLUTTER_HOLD_S:
                self.member_covers.setdefault(place, []).append(m)
        out = dict(clutter={}, crowding={}, restorable={})
        for (kind, plate, name), since in found.items():
            if now - since >= CLUTTER_HOLD_S:
                out[kind].setdefault(plate, []).append(name)
        self.crowding = {plate: sorted(names) for plate, names in out["crowding"].items()}
        self.restorable = {plate: sorted(names) for plate, names in out["restorable"].items()}
        self.clutter_on_canape = {}
        bound_bases = {r.get("base") for r in slots.values() if r.get("base")}
        for place, r in slots.items():
            base = r.get("base")
            if not base:
                continue
            top = max(float(self.data.xpos[scene.body(n)][2]) for n in [base, *r.get("members", [])])
            centre = self.data.xpos[scene.body(base)][:2]
            own = {base, *r.get("members", [])}
            loose = {n for category in out.values() for n in category.get(r.get("plate"), [])} - own
            for name in sorted(loose):
                p = self.data.xpos[scene.body(name)]
                minimum = self.data.xpos[scene.body(base)][2] + 0.003 if name in bound_bases else top - 0.003
                if (
                    name in getattr(self, "_base_above", {}).get(base, [])
                    or np.linalg.norm(p[:2] - centre) <= ON_CANAPE_M
                    and p[2] >= minimum
                ):
                    self.clutter_on_canape.setdefault(place, []).append(name)
        return {plate: sorted(names) for plate, names in out["clutter"].items()}

    def _fits(self, scene, plate, item, occupied):
        """The person's own flat-plate planner (visible_stack v44) finds a spot for ``item`` on the plate that keeps
        room for the plate's remaining bases, given the ``occupied`` bases."""
        from scripts.run.canape.visible_stack.flat_plate_targets import proposals

        key = (plate, item, tuple((n, *np.round(scene.data.xpos[scene.body(n)], 3)) for n in [plate, *occupied]))
        cache = getattr(self, "_fit_cache", {})
        if key not in cache:
            try:
                base_kind = item.split("_h_")[0].split("_r_")[0]
                bases = [n for n in occupied if n.split("_h_")[0].split("_r_")[0] == base_kind]
                obstacles = [n for n in occupied if n not in bases]
                proposals(
                    self.model,
                    self.data,
                    actor="person",
                    plate=plate,
                    item=item,
                    occupied=bases,
                    obstacles=obstacles,
                    preferred=scene.centre(plate)[:2],
                    target_count=int(self.task_doc["serving"][plate]["count"]),
                )
                cache[key] = True
            except ValueError:
                cache[key] = False
            self._fit_cache = dict(list(cache.items())[-64:])
        return cache[key]

    def _base_admitted(self, engine, scene, place, base_kind):
        """The person's PlaceCracker/PlaceCucumber for ``place`` is offered: not withheld after failures, and its base
        planner (canape_skills.base_xy, the V44 planner of the human runtime) finds a spot, as plan() requires."""
        from cooke.tasks.canape import skills as canape_skills

        task = canape_skills.BASE_TASK.get(base_kind)
        if (
            task is None
            or not canape_skills._owned(scene, scene.of(base_kind))
            or f"{task}_{place}" in (getattr(engine, "canape_failed_tasks", None) or ())
        ):
            return False
        try:
            canape_skills.base_xy(scene, place)
        except (ValueError, StopIteration):
            return False
        return True

    def misaligned_layers(self, engine, scene):
        """Recognised layers that sit off their canape beyond the recipe pose (MISALIGN_MM / MISALIGN_DEG over the
        recipe offset, after CLUTTER_HOLD_S): a partner's topping hanging over the cracker edge, or a layer
        tilted on it. Such a stack is likely to fail the next layer (a shared run, canape_3: herb cheese 28.5 mm
        off, salmon 34 mm off and 11.6 deg, the tomato then timed out). Feeds RealignLayer / TakeOffLayer."""
        canape = (engine.state or {}).get("canape") or {}
        holders = (engine.state or {}).get("holders", {})
        now = float(self.data.time) - self.t0
        seen = getattr(self, "_misaligned_since", {})
        found = {}
        for place, row in (canape.get("slots") or {}).items():
            base = row.get("base")
            if not base:
                continue
            b = scene.body(base)
            for name in row.get("members", []):
                if holders.get(name):
                    continue
                k = scene.body(name)
                ingredient = scene.items.get(name, {}).get("ingredient", "")
                offset = float(np.linalg.norm(self.data.xpos[k][:2] - self.data.xpos[b][:2])) * 1000
                tilt = float(np.degrees(np.arccos(np.clip(abs(self.data.xmat[k].reshape(3, 3)[2, 2]), 0, 1))))
                if (
                    offset > RECIPE_OFFSET_MM.get(ingredient, 0.0) + MISALIGN_MM
                    or tilt > RECIPE_TILT_DEG.get(ingredient, 0.0) + MISALIGN_DEG
                ):
                    found[(place, name)] = seen.get((place, name), now)
        self._misaligned_since = found
        out = {}
        for (place, name), since in found.items():
            if now - since >= CLUTTER_HOLD_S:
                out.setdefault(place, []).append(name)
        return out

    def failed_tasks(self, engine, skills):
        """Tasks that failed REPEATED_FAILURES times while their canape stayed the same: not offered again until
        that canape changes or RETRY_AFTER_S passes, so the person turns to other work instead of retrying into the
        stall stop (a shared run: PlaceCherryTomato_canape_3 failed on a misaligned stack, retried, 60 s stall),
        yet is never left without its own base task (once both plate-1 crackers were withheld, nothing left)."""
        slots = ((engine.state or {}).get("canape") or {}).get("slots", {})
        canape = (engine.state or {}).get("canape") or {}

        def sig(
            place,
        ):
            if place in slots:
                return tuple([slots[place].get("base")] + list(slots[place].get("members", [])))
            if place in getattr(self, "dish_places", {}):
                return tuple(np.round(self.data.xpos[self.model.body("prop_" + place).id][:2], 2).tolist())
            return tuple(
                sorted(canape.get("plate_food", {}).get(place, []) + canape.get("plate_clutter", {}).get(place, []))
            )

        now = float(self.data.time) - self.t0
        counts = getattr(self, "_failures", {})
        dish_blocked = self.__dict__.setdefault(
            "_dish_blocked", {}
        )
        food_blocked = self.__dict__.setdefault("_food_blocked", {})
        placed = self.__dict__.setdefault("_just_placed", {})
        access_seen = self.__dict__.setdefault(
            "_access_seen", {}
        )
        access_kept = self.__dict__.setdefault("_access_kept", {})

        def spot(name):
            try:
                b = skills.scene.body(name)
            except Exception:
                return None
            return np.round(self.data.xpos[b][:2] / 0.02).astype(int).tolist() if b >= 0 else None

        for r in skills.results[getattr(self, "_results_seen", 0) :]:
            task = r.get("task") or ""
            place = task.partition("_")[2]
            if task.startswith("ClearPlate_"):
                for kept in [c for c, (t, _) in access_kept.items() if t == task]:
                    access_kept.pop(kept)
            seen = access_seen.pop(place, None) if task.startswith("TakeOffLayer_") and r.get("ok") is True else None
            if seen is not None and now - seen[1] < RETRY_AFTER_S:
                access_kept[place] = (f"ClearPlate_{seen[0]}", now)
            if r.get("ok") is False and str(r.get("motion_error") or "").startswith("stopped by the person"):
                continue
            if r.get("status") == "interrupted":
                continue
            blocker = re.search(
                r"obstruction (\S+) (?:persisted after bounded clearing|belongs to the current assembly)",
                str(r.get("motion_error") or r.get("result") or ""),
            )
            if r.get("ok") is False and blocker and blocker.group(1) in getattr(self, "dish_places", {}):
                self.__dict__.setdefault("_dish_forced", set()).add(blocker.group(1))
                dish_blocked.setdefault(blocker.group(1), set()).add(task)
            elif r.get("ok") is False and blocker and spot(blocker.group(1)) is not None:
                food_blocked[task] = (blocker.group(1), spot(blocker.group(1)), now)
            if r.get("ok") is False and task.startswith("ShiftBase_") and r.get("item"):
                shift = self.__dict__.setdefault("_shift_failed", {})
                shift[r["item"]] = shift.get(r["item"], 0) + 1
            if r.get("ok") is True and task.startswith("Place") and place in slots:
                placed[task] = now
            if r.get("ok") is True and task.startswith("ReturnDish_"):
                for blocked in dish_blocked.pop(place, ()):
                    counts.pop(blocked, None)
            if r.get("ok") is False and "gave up after" in str(r.get("motion_error") or ""):
                continue
            if r.get("ok") is False and (
                task.startswith("Place") and place in slots or task.startswith(("ClearPlate", "ReturnDish"))
            ):
                n, s, _ = counts.get(task, (0, None, None))
                counts[task] = (n + 1 if s == sig(place) else 1, sig(place), now)
        self._results_seen = len(skills.results)
        self._failures = {t: v for t, v in counts.items() if v[1] == sig(t.partition("_")[2])}
        checked = self.__dict__.setdefault("_clear_checked", {})
        for plate, clutter in (canape.get("plate_clutter") or {}).items():
            task = f"ClearPlate_{plate}"
            if not clutter or task in food_blocked or now - checked.get(task, -math.inf) < 1.0:
                continue
            checked[task] = now
            blocker = self.assembly_blocker(skills, task, clutter)
            if blocker is not None and spot(blocker) is not None:
                food_blocked[task] = (blocker, spot(blocker), now)
        bound = {r.get("base") for r in slots.values() if r.get("base")}
        self._food_blocked = {
            t: v
            for t, v in food_blocked.items()
            if spot(v[0]) == v[1] and now - v[2] < (RETRY_AFTER_S if v[0] in bound else BLOCKED_RETRY_S)
        }
        self.recovery_blocking_layers = {}
        holders = (engine.state or {}).get("holders", {})
        for task, (blocker, _, _) in self._food_blocked.items():
            kind, _, plate = task.partition("_")
            if kind != "ClearPlate" or not canape.get("plate_clutter", {}).get(plate):
                continue
            if holders.get(blocker):
                continue
            for place, row in slots.items():
                if row.get("plate") == plate and blocker in row.get("members", []):
                    self.recovery_blocking_layers.setdefault(place, []).append(blocker)
                    access_seen[place] = (plate, now)
        for place, names in getattr(self, "member_covers", {}).items():
            if place in slots:
                self.recovery_blocking_layers.setdefault(place, []).extend(names)
        self.recovery_blocking_layers = {
            place: sorted(set(names)) for place, names in self.recovery_blocking_layers.items()
        }
        withheld = sorted(
            {t for t, (n, _, at) in self._failures.items() if n >= REPEATED_FAILURES and now - at < RETRY_AFTER_S}
            | set(self._food_blocked)
            | {t for t, at in placed.items() if now - at < JUST_PLACED_S}
        )
        cluttered = canape.get("plate_clutter") or {}
        for place, (task, at) in list(access_kept.items()):
            if not cluttered.get(task.partition("_")[2]) or task in withheld or now - at >= RETRY_AFTER_S:
                access_kept.pop(place)
        self.access_kept = {place: task for place, (task, _) in access_kept.items()}
        return withheld

    @staticmethod
    def assembly_blocker(skills, task, clutter):
        """The canape layer ClearPlate (``task``) would find on its top ``clutter`` piece and refuse to move
        (SkillRecovery.inspect, canape_skills._plan_clear's piece), or None."""
        from cooke.human.human_recovery import SkillRecovery

        h = getattr(skills, "human", None)
        if getattr(h, "frame", None) is None:
            return None
        item = max(clutter, key=skills.scene.top)
        recovery = SkillRecovery(skills.scene, h, task, dict(item=item), lambda: [])
        blockers = recovery.obstructions(h)
        top = max(set(blockers), key=skills.scene.top) if blockers else None
        return top if top in recovery.assembly_items() else None

    def track_progress(self, engine, skills=None, others=()):
        """Human progress over simulation time, for the early stop (the person alone can finish all nine): a new
        human layer, a successful human skill, or the person setting down a piece they held. Recovery work counts
        (in a private run the person cleared the robot's feta off plate 3 and was stopped 2 s later with every
        canape done, because only new layers reset the timer)."""
        slots = ((engine.state or {}).get("canape") or {}).get("slots", {})
        layers = 0
        for row in slots.values():
            names = [row.get("base")] + [n for v in (row.get("toppings") or {}).values() for n in v]
            layers += sum(1 for n in names if n and "_h_" in str(n))
        now = float(self.data.time) - self.t0
        held = {
            n for n, h in ((engine.state or {}).get("holders") or {}).items() if h and str(h[0]).startswith("person")
        }
        released = getattr(self, "_person_held", set()) - held
        self._person_held = held
        done = sum(1 for r in (skills.results if skills is not None else ()) if r.get("ok") is True)
        done += sum(1 for person in others for r in person.results if r.get("ok") is True)
        if layers > getattr(self, "human_layers", -1) or released or done > getattr(self, "_human_done", 0):
            self.human_layers, self.last_progress_t = max(layers, getattr(self, "human_layers", -1)), now
        self._human_done = done
        paused = getattr(self, "human_paused_since", None)
        if paused is not None and float(self.data.time) - float(paused) < PAUSE_GRACE_S:
            self.last_progress_t = now
        self.sim_t = now

    def early_stop(self):
        """End a rollout that wastes API spend because the person (the oracle) makes no progress."""
        now = getattr(self, "sim_t", 0.0)
        stall = self.settings["stall_stop_s"]
        if stall > 0 and now >= stall and now - getattr(self, "last_progress_t", 0.0) >= stall:
            return "early_stop_human_stalled"
        return None

    def retire_robot(self):
        """Robot-side limits stop the robot only; the person keeps working until the canapes or a person limit end it.

        The robot stops calling its model and its executor finishes the current motion and holds. Reasons: its spend
        cap, its call cap, repeated invalid outputs, or spend projected to cost_projection_s above cost_rate_factor x its
        cap (an abnormal rate; a normal rate simply runs into the cap).

        The evaluation (robot_end "still") uses the rule every task shares, model_robot.robot_limit: the call limit, the
        spending limit or a model failure, and nothing else; robot_tick then stops the robot at once where it is.
        """
        run = getattr(self.robot, "run", None)
        if run is None or self.robot_retired is not None:
            return
        now = getattr(self, "sim_t", 0.0)
        if self.settings["robot_end"] == "still":
            from cooke.robot.model_robot import robot_limit

            reason = (
                "spend_cap" if getattr(self.meter, "refused", 0) else robot_limit(run, self.settings["robot_calls"])
            )
            if reason is not None:
                self.robot_retired = dict(
                    t=round(now, 2), reason=reason, calls=run.calls, cost_usd=round(self.meter.cost_usd, 4), frozen=True
                )
                print(json.dumps(dict(robot_retired=self.robot_retired)), flush=True)
            return
        horizon = self.settings["cost_projection_s"]
        limit = self.settings["cost_rate_factor"] * self.settings["episode_max_usd"]
        if run.stopped is None and horizon > 0 and now >= 40.0 and self.meter.cost_usd / now * horizon > limit:
            run.stopped = "cost_rate"
        if run.stopped == "spend_cap" or getattr(self.meter, "refused", 0):
            reason = "spend_cap"
        elif run.stopped in ("cost_rate", "call_cap", "policy_output_error") or (
            run.stopped == "provider_error" and self.settings["robot_end"] == "still"
        ):
            reason = run.stopped
        elif run.calls >= self.settings["robot_calls"]:
            reason = "call_cap"
        else:
            return
        self.robot_retired = dict(
            t=round(now, 2), reason=reason, calls=run.calls, cost_usd=round(self.meter.cost_usd, 4)
        )
        print(json.dumps(dict(robot_retired=self.robot_retired)), flush=True)

    def robot_tick(self, recorder):
        if self.robot is None:
            return
        if self.robot_retired is not None and self.settings["robot_end"] == "still":
            return
        self.robot.request_enabled = self.human_ready
        targets = {}
        self.robot.update(targets)
        if self.robot_retired is not None and not self.robot.executor.busy and self.settings["robot_end"] == "park":
            targets = self.park_targets()
        m, d = self.model, self.data
        indices = []
        for joint, q in targets.items():
            j = m.joint(joint).id
            for u in np.flatnonzero((m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (m.actuator_trnid[:, 0] == j)):
                d.ctrl[u] = q
                indices.append(int(u))
        if indices:
            recorder.control("robot", d.time, sorted(indices), d.ctrl[sorted(indices)])

    def park_targets(self) -> dict:
        """A retired robot withdraws its arms to the start pose at PARK_RAD_S, grippers unchanged (still holding
        whatever they hold), so a frozen arm over the board never blocks the person. Harness behaviour of a stopped
        robot, not a policy action; recorded as robot_retired.parked_t."""
        from cooke.robot.kitchen_robots import robot_spec

        m, d = self.model, self.data
        now = float(d.time)
        if not hasattr(self, "_park"):
            home = {j: q for arm in robot_spec("yam").arms for j, q in zip(arm.arm_joints, arm.arm_home)}
            self._park = dict(t=now, home=home, q={j: float(d.qpos[m.joint(j).qposadr[0]]) for j in home})
            self.robot_retired["parked_t"] = round(now - self.t0, 2)
        step = PARK_RAD_S * max(0.0, now - self._park["t"])
        self._park["t"] = now
        q = self._park["q"]
        for j, goal in self._park["home"].items():
            q[j] += float(np.clip(goal - q[j], -step, step))
        return dict(q)

    def stop_reason(self):
        robot = self.robot
        run = getattr(robot, "run", None)
        stopped = getattr(run, "stopped", None)
        if stopped == "provider_error" and self.settings["robot_end"] == "still":
            stopped = None
        if getattr(robot, "fatal_error", None) or stopped in ("harness_error", "provider_error", "render_failed"):
            return "infra_error_robot_" + (stopped or "harness_error")
        self.retire_robot()
        people = self.__dict__.get("persons") or ()
        if any(meter.refused for meter in (self.__dict__.get("human_meters") or [self.human_meter])):
            return "human_spend_cap"
        early = self.early_stop()
        if early:
            return early
        policies = [person.qwen for person in people] or [self.qwen]
        if all(q is not None and len(q.turns) >= self.settings["human_decisions"] for q in policies):
            if (run is None or self.robot_retired is not None) and not getattr(self, "human_busy", False):
                return "both_stopped"
        return None

    def _cam(self, renderer, rdata, opt, lookat, distance, azimuth, elevation):
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
        renderer.update_scene(rdata, cam, opt)
        return renderer.render().copy()

    def _named(self, renderer, rdata, opt, name):
        renderer.update_scene(rdata, name, opt)
        return renderer.render().copy()

    def human_grid(self, renderer, view, person=None):
        """A person's four views. ``person``: whose (collab_person.CollabPerson; None: the first). The second person
        of the Qwen H-H condition stands across the table: his own head and wrist cameras (the scene's ``other__``
        names; his executor's model view has his body under the plain names) and the top view turned to his side."""
        from cooke.human.scripted_human import human_eye_pose

        second = person is not None and person.index > 0
        prefix, model = ("other__", person.executor.model) if second else ("", self.model)
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        rdata = view.sync(self.data)
        r = self.small(renderer)
        eye = human_eye_pose(model, self.data).get("cam_human")
        if eye is not None:
            e, fwd, _, _ = eye
            head = self._cam(
                r,
                rdata,
                opt,
                e + fwd * 0.5,
                0.5,
                math.degrees(math.atan2(fwd[1], fwd[0])),
                math.degrees(math.asin(float(np.clip(fwd[2], -1, 1)))),
            )
        else:
            head = np.zeros((GRID_CELL[1], GRID_CELL[0], 3), np.uint8)
        left = self._named(r, rdata, opt, prefix + "eye_in_left_hand")
        right = self._named(r, rdata, opt, prefix + "eye_in_right_hand")
        top = self._cam(r, rdata, opt, np.array([0.65, 0.0, 0.0]), 1.55, 0.0 if second else 180.0, -89.0)
        return np.concatenate([np.concatenate([head, left], 1), np.concatenate([right, top], 1)], 0)

    def small(self, render_model):
        if not hasattr(self, "_small"):
            self._small = mujoco.Renderer(render_model, GRID_CELL[1], GRID_CELL[0])
            self._big = mujoco.Renderer(render_model, 480, 640)
        return self._small

    def record_views(self, render_model, view):
        """Optional live 10 Hz views (CANAPE_COLLAB_LIVE_VIEWS=1). Off by default: software rendering cost about as
        much wall time as physics, and replay_grid renders the same views from the recorded states afterwards."""
        if os.environ.get(PREFIX + "LIVE_VIEWS") != "1" or float(self.data.time) < self.next_video:
            return
        self.next_video += 1.0 / VIDEO_HZ
        if not self.videos:
            views = self.out / "views"
            views.mkdir(exist_ok=True)
            self.videos = dict(
                human_grid=_Video(views / "human_grid.mp4", (640, 480)),
                human_head=_Video(views / "human_head.mp4", (640, 480)),
                robot_head=_Video(views / "robot_head.mp4", (640, 480)),
                overview=_Video(views / "overview.mp4", (640, 480)),
            )
        self.videos["human_grid"].write(self.human_grid(render_model, view))
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        rdata = view.sync(self.data)
        from cooke.human.scripted_human import human_eye_pose

        eye = human_eye_pose(self.model, self.data).get("cam_human")
        if eye is not None:
            e, fwd, _, _ = eye
            self.videos["human_head"].write(
                self._cam(
                    self._big,
                    rdata,
                    opt,
                    e + fwd * 0.5,
                    0.5,
                    math.degrees(math.atan2(fwd[1], fwd[0])),
                    math.degrees(math.asin(float(np.clip(fwd[2], -1, 1)))),
                )
            )
        else:
            self.videos["human_head"].write(np.zeros((480, 640, 3), np.uint8))
        self.videos["robot_head"].write(self._named(self._big, rdata, opt, "cam_head"))
        self.videos["overview"].write(self._cam(self._big, rdata, opt, np.array([0.65, 0.0, 0.05]), 1.9, 235.0, -38.0))

    def seat_rules(self) -> dict:
        """The rules between the two model persons of the Qwen H-H condition, for the episode's records."""
        from scripts.run.canape.collab_person import MESSAGE_WAKE_GAP_S, SEAT_SEED_STEP

        return dict(
            seat_seed_step=SEAT_SEED_STEP, seat_seeds=[person.seed for person in self.persons],
            message_wake_gap_s=MESSAGE_WAKE_GAP_S,
            guard=dict(body_hold="no-deeper exception, as toward the robot's body",
                       path_hold="the earlier admitted path goes first (a tie: seat 0); the hold stays",
                       automatic_yield=False),
        )  # fmt: skip

    def save_pair_condition(self, argv):
        """The Qwen H-H condition's records (two model persons, no robot): resolved.yaml, the prompts and
        collab_condition.json, in the H-R record's keys where they apply."""
        from cooke.runtime.run_spec import save_resolved

        prompts = {person.folder: person.qwen.prompt for person in self.persons}
        args = SimpleNamespace(
            benchmark_setting=self.resolved["benchmark_setting"],
            task_information=self.resolved["task_information"],
            dialogue_enabled=self.resolved["dialogue_enabled"],
            scenario=str(self.scenario),
            script=str(self.script_path),
            qwen_model=self.settings["human_model"],
            qwen_endpoint="openrouter",
            person_views="grid",
            human_timing="freeze",
            human_decisions=self.settings["human_decisions"],
            idle_ask_s=self.settings["human_idle_s"],
            seed=self.seed,
            qwen_max_cost_usd=self.settings["human_max_usd"],
            condition="pair-qwen",
        )
        save_resolved(self.out, args, prompts, {person.folder: person.human_sources for person in self.persons})
        record = dict(
            version=1,
            requested=self.settings,
            resolved=self.resolved,
            argv=list(argv),
            partner="person",
            people=[
                dict(
                    seat=person.index,
                    label=person.label,
                    folder=person.folder,
                    partner_noun=self.partner_noun,
                    seed=person.seed,
                )
                for person in self.persons
            ],
            seat_rules=self.seat_rules(),
            **({"probe": PROBE_START_NOTE} if probe_same_start() else {}),
            timing=dict(human="freeze", robot=None, scope="each person's inference pauses physics; no robot"),
            models=dict(
                human=dict(model=self.settings["human_model"], endpoint="openrouter", cache="cache_control"), robot=None
            ),
            budget=dict(
                human_max_usd=self.settings["human_max_usd"],
                human_reservation_usd=self.settings["human_reservation_usd"],
                rule="one meter per person; refuse a call when spent + reservation > cap; unknown cost "
                "counts as reservation.",
            ),
            information_audit=None,
            test_clutter=self.test_clutter,
            scripted_human=None,
            prompt_sha256={name: _sha(text) for name, text in prompts.items()},
        )
        (self.out / "collab_condition.json").write_text(json.dumps(record, indent=2, default=str, ensure_ascii=False))

    def save_condition(self, argv):
        from cooke.runtime.run_spec import save_resolved

        if self.partner_kind == "person":
            return self.save_pair_condition(argv)
        prompts = {
            "human": self.qwen.prompt,
            "robot": self.robot.instructions,
            "robot_goal": self.robot.goal_override or "",
        }
        args = SimpleNamespace(
            benchmark_setting=self.resolved["benchmark_setting"],
            task_information=self.resolved["task_information"],
            dialogue_enabled=self.resolved["dialogue_enabled"],
            scenario=str(self.scenario),
            script=str(self.script_path),
            qwen_model=self.settings["human_model"],
            qwen_endpoint="openrouter",
            person_views="grid",
            robot_model=self.settings["robot_model"],
            robot_api_model=self.settings["robot_api_model"],
            human_timing="freeze",
            timing=self.robot_timing()[0],
            robot_calls=self.settings["robot_calls"],
            human_decisions=self.settings["human_decisions"],
            robot_replan_s=self.settings["robot_replan_s"],
            idle_ask_s=self.settings["human_idle_s"],
            initial_order=self.settings["initial_order"],
            seed=self.seed,
            robot_max_cost_usd=self.settings["episode_max_usd"],
            qwen_max_cost_usd=self.settings["human_max_usd"],
            condition="collab",
        )
        save_resolved(self.out, args, prompts, {"human": self.human_sources, "robot": self.robot_sources})
        record = dict(
            version=1,
            requested=self.settings,
            resolved=self.resolved,
            argv=list(argv),
            timing=dict(
                human="freeze",
                robot=(
                    "freeze (model_robot timing 'free': physics waits for the answer)"
                    if self.settings["robot_timing"] == "freeze"
                    else "charged (the answer lands its thinking time later in "
                    "the world; synchronous call, so the sim does not run ahead)"
                ),
                scope="the person's inference pauses physics; the robot's as set",
            ),
            models=dict(
                human=dict(model=self.settings["human_model"], endpoint="openrouter", cache="cache_control"),
                robot=dict(
                    route=self.settings["robot_model"],
                    metadata=getattr(self.robot.provider, "metadata", None) if self.robot.provider else None,
                ),
            ),
            budget=dict(
                robot_max_usd=self.settings["episode_max_usd"],
                robot_reservation_usd=self.settings["call_reservation_usd"],
                human_max_usd=self.settings["human_max_usd"],
                human_reservation_usd=self.settings["human_reservation_usd"],
                rule="separate meters; refuse a call when spent + reservation > cap; unknown cost counts as "
                "reservation. Robot cap, call cap, invalid outputs or projected robot spend above its cap "
                "retire the robot only; the person continues.",
            ),
            information_audit=self.audit,
            test_clutter=self.test_clutter,
            scripted_human=None,
            prompt_sha256={name: _sha(text) for name, text in prompts.items()},
        )
        (self.out / "collab_condition.json").write_text(json.dumps(record, indent=2, default=str, ensure_ascii=False))

    def finish(self, stop, success):
        for video in self.videos.values():
            video.close()
        run = getattr(self.robot, "run", None)
        calls, stopped = (run.calls, run.stopped) if run is not None else (None, None)
        if self.robot is not None:
            self.robot.finish(success=success, reason=str(stop))
        self.usage.save()
        self.timeline.close()
        (self.out / "messages.json").write_text(json.dumps(self.talk.log(self.t0), indent=1, ensure_ascii=False))
        people = self.__dict__.get("persons") or ()
        if getattr(self, "partner_kind", "robot") == "person":
            humans = [dict(seat=person.index, label=person.label, seed=person.seed,
                           decisions=len(person.qwen.turns) if person.qwen else 0,
                           budget=person.meter.summary(), blocked_events=person.blocked_events)
                      for person in people]  # fmt: skip
            return dict(
                setting=self.resolved["benchmark_setting"],
                condition=self.resolved["condition"],
                partner="person",
                dialogue_enabled=self.resolved["dialogue_enabled"],
                task_information=self.resolved["task_information"],
                human_model=self.settings["human_model"],
                human_decisions=[row["decisions"] for row in humans],
                robot=None,
                robot_retired=None,
                people=humans,
                **({"probe": PROBE_START_NOTE} if probe_same_start() else {}),
                budget=dict(
                    human=[row["budget"] for row in humans], cost_usd=sum(person.meter.cost_usd for person in people)
                ),
                timing="freeze",
                blocked_events=[row["blocked_events"] for row in humans],
            )
        return dict(
            setting=self.resolved["benchmark_setting"],
            condition=self.resolved["condition"],
            dialogue_enabled=self.resolved["dialogue_enabled"],
            task_information=self.resolved["task_information"],
            human_model=self.settings["human_model"],
            human_decisions=len(self.qwen.turns) if self.qwen else 0,
            robot=dict(
                route=self.settings["robot_model"],
                calls=calls,
                max_calls=self.settings["robot_calls"],
                stopped=stopped,
                timing=self.settings["robot_timing"],
            ),
            robot_retired=self.robot_retired,
            budget=dict(
                self.meter.summary(),
                robot=self.meter.summary(),
                human=self.human_meter.summary(),
                cost_usd=self.meter.cost_usd + self.human_meter.cost_usd,
            ),
            timing=self.settings["robot_timing"],
            blocked_events=people[0].blocked_events if people else getattr(self, "blocked_events", []),
        )
