"""The H+R evaluation: every task takes the same settings, through one path, in all four public-recipe modes."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from scripts.run.fruit_skewer import benchmark as fruit_benchmark, launch as fruit_launch
from scripts.run.canape import launch as canape_launch
from scripts.run.cleanup import benchmark as cleanup_benchmark
from scripts.run.smores import launch as smores_launch
from scripts.run.sandwich import launch as sandwich_launch
from cooke.runtime.run_spec import (
    evaluation_experiment,
    load_experiment,
    prompt_profile,
    write_evaluation,
)

TASKS = ("sandwich", "cleanup", "fruit-skewer", "canape", "smores")
MODES = ("latency-free-comm-on", "latency-free-comm-off", "latency-aware-comm-on", "latency-aware-comm-off")
TASK_KEYS = {
    "scenario", "script", "compiled_scene", "task_family", "task_setup", "task_flags", "task_config", "sim_cap_s",
    "human_prompt", "human_task_times", "score_calibration", "robot_prompt",
    "smores_top_cracker", "scene_overlay", "cracker_variant", "scene_layout",
}  # fmt: skip


def spec(task, mode="latency-free-comm-on", folder=None):
    with tempfile.TemporaryDirectory() as name:
        return load_experiment(write_evaluation(task, mode, "argon", folder or name))


class SharedSettings(unittest.TestCase):
    def test_all_tasks_match_in_every_mode(self):
        for mode in MODES:
            specs = {task: spec(task, mode) for task in TASKS}
            base = {k: v for k, v in specs["sandwich"].items() if k not in TASK_KEYS}
            for task, values in specs.items():
                self.assertEqual({k: v for k, v in values.items() if k not in TASK_KEYS}, base, (task, mode))

    def test_decided_values(self):
        values = spec("sandwich", "latency-aware-comm-off")
        self.assertEqual(values["robot_calls"], 400)
        self.assertEqual(values["robot_max_cost_usd"], 60)
        self.assertEqual(values["qwen_max_cost_usd"], 5)
        self.assertEqual(values["success_hold_s"], 2)
        self.assertEqual(values["robot_replan_s"], 2)
        self.assertEqual(values["robot_image_max_bytes"], 24576)
        for key in ("robot_image_window", "robot_text_trim", "robot_reasoning_trim", "robot_text_window"):
            self.assertNotIn(key, values)
        self.assertEqual(values["robot_infra_retries"], 3)
        self.assertEqual(values["at_robot_call_cap"], "freeze")
        self.assertEqual(values["initial_order"], "human_first")
        self.assertEqual(values["qwen_model"], "qwen/qwen3.5-27b")
        routed = ["alibaba", "deepinfra"]
        self.assertEqual(values["qwen_provider"], dict(order=routed, only=routed, allow_fallbacks=True))
        self.assertEqual(values["qwen_sampling"], dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5))
        self.assertEqual(values["qwen_endpoint"], "openrouter")
        self.assertEqual(values["qwen_reasoning"], "off")
        self.assertEqual(values["human_max_tokens"], 32768)
        self.assertEqual(values["human_decisions"], 400)
        self.assertEqual(values["task_information"], "public-recipe")
        self.assertEqual(values["timing"], "charged")
        self.assertIs(values["dialogue_enabled"], False)

    def test_agent_caps_are_worst_measured_call_times_the_call_limit(self):
        caps = {"argon": 60, "astra": 151, "opus-5.5": 36, "fable-5.2": 74}
        for agent, cap in caps.items():
            with self.subTest(agent=agent), tempfile.TemporaryDirectory() as folder:
                values = load_experiment(write_evaluation("canape", "latency-free-comm-on", agent, folder))
                self.assertEqual(values["robot_max_cost_usd"], cap)
                self.assertEqual(values["robot_calls"], 400)

    def test_unmeasured_agents_are_refused(self):
        import shutil

        from cooke.runtime import run_spec

        with tempfile.TemporaryDirectory() as folder:
            for path in (ROOT / "configs/benchmark").glob("*.yaml"):
                shutil.copy(path, folder)
            settings = yaml.safe_load((Path(folder) / "settings.yaml").read_text())
            settings["agents"]["fable-5.2"]["cost_usd"] = None
            (Path(folder) / "settings.yaml").write_text(yaml.safe_dump(settings))
            with mock.patch.object(run_spec, "EVALUATION", Path(folder)):
                with self.assertRaisesRegex(ValueError, "no measured cost"):
                    evaluation_experiment("sandwich", "latency-free-comm-on", "fable-5.2")

    def test_every_agent_is_an_openrouter_route(self):
        """The four agents (all through OpenRouter, effort medium) and their routes on every task."""
        import campaign_run
        from cooke.robot import model_robot_eef as me
        from cooke.robot import model_robot_providers as mp

        agents = yaml.safe_load((ROOT / "configs/benchmark/settings.yaml").read_text())["agents"]
        self.assertEqual(set(agents), {"argon", "astra", "opus-5.5", "fable-5.2", "molmoact2", "molmoact2+planner",
                                       "molmoact2+astra", "pi05", "pi05+planner", "pi05+astra"})  # fmt: skip
        vla = {name for name in agents if str(agents[name]["model"]).split("+", 1)[0] in ("molmoact2", "pi05")}
        agents = {k: v for k, v in agents.items() if k not in vla}
        self.assertEqual(set(agents), {"argon", "astra", "opus-5.5", "fable-5.2"})
        cache = {"argon": "native", "astra": "explicit", "opus-5.5": "explicit", "fable-5.2": "explicit"}
        for name, agent in agents.items():
            with self.subTest(agent=name):
                route, model = agent["model"], agent["api_model"]
                self.assertIn(route, mp.PAID_OPENROUTER)
                self.assertEqual(model, mp.OPENROUTER_MODELS[route])
                self.assertEqual(me.DEFAULT_EFFORT[route], "medium")
                self.assertIn(route, campaign_run.QUEUED_MODELS)
                self.assertEqual(fruit_benchmark.ROBOT_ROUTES[route], model)
                with tempfile.TemporaryDirectory() as folder:
                    provider = mp.make_provider(route, folder, max_cost_usd=1.0, key="not-a-key", api_model=model)
                self.assertEqual(provider.policy.model, model)
                self.assertEqual(provider.cache_mode, cache[name])
                self.assertEqual(provider.policy.metadata["reasoning_effort"], "medium")
                self.assertEqual(provider.policy.auto_tool_choice, model.startswith("anthropic/"))

    def test_unknown_mode_and_agent_are_refused(self):
        with self.assertRaises(ValueError):
            evaluation_experiment("sandwich", "private")
        with self.assertRaises(ValueError):
            evaluation_experiment("sandwich", "latency-free-comm-on", "other")


class SharedPrompt(unittest.TestCase):
    def policy(self, name):
        return prompt_profile(ROOT / f"configs/{name}.yaml", "base")

    def test_two_versions_differ_only_in_the_communication_line(self):
        on, off = self.policy("prompts/robot/comm_on")[0], self.policy("prompts/robot/comm_off")[0]
        shared = (ROOT / "configs/prompts/robot/instructions.md").read_text().strip()
        self.assertTrue(on.startswith(shared) and off.startswith(shared))
        self.assertIn("Communication is enabled.", on)
        self.assertIn("Communication is disabled.", off)
        self.assertNotIn("Communication is", shared)

    def test_every_task_reads_the_idle_interval_from_settings(self):
        """One idle re-ask interval (settings.yaml human.idle_interval_s): Fruit's and Cleanup's model
        person read it instead of a second hard-coded 5.0 (Sandwich, Canape and S'mores get it through their
        experiment's idle_ask_s)."""
        from scripts.run.fruit_skewer import episode as fh

        from cooke.runtime.run_spec import human_setting
        from cooke.tasks.cleanup import person as ch
        from cooke.tasks.cleanup import seat as cs
        from cooke.tasks.fruit_skewer import live_person as sh

        idle = float(human_setting("idle_interval_s"))
        self.assertEqual((ch.IDLE_ASK_S, cs.BLOCKED_S, fh.IDLE_ASK_S, sh.IDLE_ASK_S), (idle,) * 4)
        for path in ("cooke/tasks/cleanup/person.py",
                     "cooke/tasks/cleanup/seat.py",
                     "scripts/run/fruit_skewer/episode.py",
                     "cooke/tasks/fruit_skewer/live_person.py"):  # fmt: skip
            text = (ROOT / path).read_text()
            self.assertNotIn("IDLE_ASK_S = 5.0", text, path)
            self.assertNotIn("BLOCKED_S = 5.0", text, path)

    def test_cleanup_evaluation_turn_line_is_the_whole_goal(self):
        """The H+R evaluation (shared=True: --robot-prompt) gives Cleanup's robot the whole goal in every turn's
        Instruction: line, as on the other four tasks (None: model_robot uses the goal); outside it the short line."""
        from cooke.tasks.cleanup import collab as ccl

        for language in (True, False):
            self.assertIsNone(ccl.turn_instruction(language, recipe=True, shared=True))
            self.assertEqual(ccl.turn_instruction(language, recipe=True), ccl.TURN_INSTRUCTION_OFF)
        runner = (ROOT / "scripts/run/cleanup/cleanup_collab.py").read_text()
        self.assertEqual(runner.count("ccl.turn_instruction(self.lang, self.recipe, self.shared_robot)"), 3)
        self.assertNotIn("ccl.turn_instruction(self.lang, self.recipe)", runner)

    def test_cleanup_evaluation_robot_gets_the_default_contact_wording(self):
        """The H+R evaluation's Cleanup robot reads the default contact and refusal wording of the other tasks: no
        extra "To wait, command the current pose again" sentence (model_robot_eef NEUTRAL_HOLD); outside the
        evaluation the neutral wording stays."""
        from cooke.robot import model_robot_eef as me

        runner = (ROOT / "scripts/run/cleanup/cleanup_collab.py").read_text()
        self.assertIn('me.CONTACT_TEXT = "default" if self.shared_robot else "neutral"', runner)
        self.assertNotIn('me.CONTACT_TEXT = "neutral"', runner)
        status = "collision (right arm: link6 with rh_index_tip, 4 mm)"
        before = me.CONTACT_TEXT
        try:
            me.CONTACT_TEXT = "default"
            self.assertNotIn(me.NEUTRAL_HOLD, me.refusal_text("right", status))
            self.assertNotIn(me.NEUTRAL_HOLD, me.outcome_text([("right", "blocked", "link6 with rh_index_tip, 3 mm")]))
            me.CONTACT_TEXT = "neutral"
            self.assertIn(me.NEUTRAL_HOLD, me.refusal_text("right", status))
        finally:
            me.CONTACT_TEXT = before

    def test_cleanup_evaluation_robot_has_the_plain_spend_cap(self):
        """One spend-cap rule (evaluation): the evaluation's Cleanup robot gets the provider's plain SpendMeter(cap),
        as Sandwich, Fruit and S'mores (no reserve of the last 3 costs, no required cost)."""
        runner = (ROOT / "scripts/run/cleanup/cleanup_collab.py").read_text()
        self.assertIn(
            "meter = None if self.shared_robot else orp.SpendMeter(a.robot_max_cost_usd, reserve_calls=3,", runner
        )
        providers = (ROOT / "cooke/robot/model_robot_providers.py").read_text()
        self.assertIn('self.meter = policy_kw.pop("meter", None) or orp.SpendMeter(float(max_cost_usd))', providers)

    def test_cleanup_evaluation_policy_text_is_the_shared_text(self):
        """The H+R evaluation's Cleanup robot reads configs/prompts/robot/ unchanged, as the other four tasks. The
        hand-over sentence Cleanup alone once added after the jaw line is now in the shared text (one
        hand-over rule on every task): every robot reads it once, byte for byte the same."""
        from cooke.tasks.cleanup import collab as ccl

        runner = (ROOT / "scripts/run/cleanup/cleanup_collab.py").read_text()
        self.assertIn(
            "robot.policy_instructions = prompt_profile(a.robot_prompt, robot.policy_instructions)[0]", runner
        )
        self.assertNotIn("eval_policy", runner)
        self.assertFalse(hasattr(ccl, "eval_policy") or hasattr(ccl, "EVAL_HANDOVER_FACT"))
        fact = (
            "cannot be taken that way. The person does not take objects out of your gripper: to give them "
            "something, set it down on the table where they can reach it.\n"
        )
        for name in ("prompts/robot/comm_on", "prompts/robot/comm_off", "tasks/fruit-skewer/prompts/robot_comm_on", "tasks/fruit-skewer/prompts/robot_comm_off"):
            text = self.policy(name)[0]
            self.assertIn(fact, text, name)
            self.assertEqual(text.count("does not take objects out of your gripper"), 1, name)

    def test_fruit_adds_only_its_goal(self):
        self.assertIsNone(self.policy("prompts/robot/comm_on")[1])
        self.assertIn("fruit skewers", self.policy("tasks/fruit-skewer/prompts/robot_comm_on")[1])
        self.assertEqual(self.policy("tasks/fruit-skewer/prompts/robot_comm_on")[0], self.policy("prompts/robot/comm_on")[0])


class Commands(unittest.TestCase):
    """Each runner receives the resolved settings; no model is called."""

    def evaluation(self, folder, task, mode):
        return write_evaluation(task, mode, "argon", folder)

    def test_sandwich(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in MODES:
                path = self.evaluation(folder, "sandwich", mode)
                argv, env, _ = sandwich_launch.sandwich_command("collab", None, Path("/out"), seed=0, experiment=path)
                self.assertFalse([k for k in env if k.startswith("FRUIT_ROBOT_")])
                values = load_experiment(path)
                self.assertFalse(
                    [
                        k
                        for k in ("robot_image_window", "robot_text_trim", "robot_reasoning_trim", "robot_text_window")
                        if values.get(k)
                    ]
                )
                self.assertIn(str(path.resolve()), argv)

    def test_fruit(self):
        for mode in MODES:
            values = spec("fruit-skewer", mode)
            argv, env, provenance = fruit_benchmark.command("collab", 7, Path("/out"), values, environ={})
            self.assertEqual(argv[argv.index("--human-endpoint") + 1], "openrouter")
            self.assertEqual(argv[argv.index("--human-model") + 1], values["qwen_model"])
            self.assertEqual(json.loads(argv[argv.index("--human-provider") + 1]), values["qwen_provider"])
            self.assertEqual(argv[argv.index("--human-reasoning") + 1], "off")
            self.assertEqual(argv[argv.index("--human-decisions") + 1], "400")
            self.assertEqual(argv[argv.index("--robot-calls") + 1], "400")
            self.assertEqual(argv[argv.index("--success-hold-s") + 1], "2")
            self.assertIn("--end-when-done", argv)
            for flag in ("--robot-image-window", "--robot-reasoning-trim", "--robot-text-trim", "--robot-text-window"):
                self.assertNotIn(flag, argv)
            self.assertEqual(argv[argv.index("--robot-max-cost-usd") + 1], "60")
            self.assertEqual(argv[argv.index("--robot-infra-retries") + 1], "3")
            self.assertNotIn("--robot-text-window", argv)
            self.assertFalse([k for k in env if k.startswith("FRUIT_ROBOT_")])
            self.assertEqual("--setting" in argv, mode.endswith("comm-off"))
            self.assertEqual(
                argv[argv.index("--talk") + 1] if "--talk" in argv else "on", "off" if mode.endswith("comm-off") else "on"
            )
            self.assertEqual(provenance["transport"], "openrouter-qwen-and-openrouter-robot")

    def test_fruit_robot_talk_follows_the_mode_not_the_environment(self):
        """An inherited ROBOT_TALK=off must not mute a talk run: the launcher's env and
        the runner's main both set it from the mode, as the other four tasks do."""
        from scripts.run.fruit_skewer import episode as fsh

        for mode in MODES:
            talk = "off" if mode.endswith("comm-off") else "on"
            for inherited in ("on", "off", None):
                environ = {} if inherited is None else {"ROBOT_TALK": inherited}
                argv, env, _ = fruit_benchmark.command("collab", 7, Path("/out"), spec("fruit-skewer", mode),
                                                       environ=environ)  # fmt: skip
                self.assertEqual(env["ROBOT_TALK"], talk, (mode, inherited))
                runner = ["episode.py", "--condition", "robot", "--out", "/out"]
                runner += ["--setting", "shared", "--talk", "off"] if talk == "off" else []
                with mock.patch.dict(os.environ, environ, clear=False), mock.patch.object(sys, "argv", runner), \
                        mock.patch.object(fsh, "run", return_value={}) as run:  # fmt: skip
                    if inherited is None:
                        os.environ.pop("ROBOT_TALK", None)
                    os.environ["FRUIT_PERSON_HUMAN"] = "live"
                    fsh.main()
                    self.assertEqual(os.environ["ROBOT_TALK"], talk, (mode, inherited))
                    self.assertEqual(fsh.a_dialogue(run.call_args[0][0]), talk == "on")

    def test_fruit_uses_the_tasks_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.evaluation(folder, "fruit-skewer", "latency-free-comm-on")
            args = argparse.Namespace(
                experiment=path, fruit_profile=None, condition="collab", seed=7, out=Path("/out"), validate=False
            )
            argv, env, meta = fruit_launch.command(args)
        self.assertEqual(env["FRUIT_PERSON_HUMAN"], "live")
        self.assertNotIn("--robot-image-window", argv)
        self.assertNotIn("--robot-reasoning-trim", argv)
        self.assertFalse([k for k in list(env) + list(meta["fruit_flags"]) if k.startswith("FRUIT_ROBOT_")])
        self.assertNotIn("FRUIT_PERSON_UPSTREAM_RETRACT", meta["fruit_flags"])

    def test_fruit_local_campaign_takes_the_tasks_flags(self):
        from scripts.run.fruit_skewer import campaign as fruit_campaign

        with tempfile.TemporaryDirectory() as folder:
            spec = load_experiment(self.evaluation(folder, "fruit-skewer", "latency-free-comm-off"))
            args = argparse.Namespace(
                fruit_profile=None,
                condition="collab",
                detached_launcher=Path("/launcher"),
                fruit_kinds=None,
                fruit_serving_halves=None,
                fruit_pieces=None,
                fruit_video=False,
                stop_at=None,
                setting=None,
                layout=None,
                pnp_fallback=False,
            )
            with mock.patch.object(fruit_campaign, "fruit_local_benchmark", return_value=0) as run:
                self.assertEqual(fruit_launch.campaign_route(args, None, spec), 0)
        self.assertEqual(run.call_args.args[0].fruit_profile, Path(spec["task_flags"]))

    def test_fruit_rehearsal_calls_no_model(self):
        with tempfile.TemporaryDirectory() as folder:
            spec = load_experiment(self.evaluation(folder, "fruit-skewer", "latency-free-comm-on"))
            argv, _, _ = fruit_benchmark.command("collab", 7, "/out", spec, environ={"HRC_REHEARSAL": "1"})
        self.assertEqual(argv[argv.index("--robot-model") + 1], "scripted")
        self.assertIn("--human-rehearsal", argv)

    def test_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in MODES:
                path = self.evaluation(folder, "cleanup", mode)
                args = argparse.Namespace(
                    experiment=path, layout=None, pnp_fallback=False, setting=None, condition="collab", out=Path("/out"),
                    seed=401, language=None, robot_model=None, human_policy=None,
                    validate=False, cleanup_config=None, talker=None, timing=load_experiment(path)["timing"],
                    human_endpoint="openrouter", recipe=None, robot_max_cost_usd=None,
                )  # fmt: skip
                argv, env, _ = cleanup_benchmark.command(args)
                self.assertIn("--shared-human", argv, "Cleanup's evaluation human must be the shared QwenHuman")
                self.assertEqual(argv[argv.index("--language") + 1], "off" if mode.endswith("comm-off") else "on")
                self.assertEqual(argv[argv.index("--recipe") + 1], "public")
                self.assertEqual(argv[argv.index("--robot-calls") + 1], "400")
                self.assertEqual(argv[argv.index("--robot-max-cost-usd") + 1], "60")
                self.assertEqual(argv[argv.index("--robot-replan-s") + 1], "2")
                self.assertEqual(argv[argv.index("--cache-mode") + 1], "native")
                self.assertEqual(argv[argv.index("--success-hold-s") + 1], "2")
                self.assertEqual(argv[argv.index("--human-decisions") + 1], "400")
                self.assertIn("--evaluation", argv, "the runner must know it is the evaluation (no cache guard)")
                self.assertTrue(argv[argv.index("--robot-prompt") + 1].endswith(".yaml"))
                self.assertIn("--no-cache-guard", argv)
                self.assertNotIn("--robot-image-window", argv)
                self.assertNotIn("--robot-reasoning-trim", argv)
                self.assertEqual(argv[argv.index("--robot-api-model") + 1], "google/gemini-4-argon")
                self.assertFalse([k for k in env if k.startswith(("FRUIT_ROBOT_", "ROBOT_OPENROUTER", "ROBOT_CACHE"))])

    def test_cleanup_takes_astra_with_its_own_cache_mode(self):
        """Cleanup's paid robots: every evaluation agent, Argon (native cache mode), Astra, Opus 5.5 and Fable 5.2
        (explicit breakpoints; Fable accepted); the history is frames-v1 for all."""
        with tempfile.TemporaryDirectory() as folder:
            for agent, route, cache in (
                ("astra", "astra", "explicit"),
                ("argon", "gemini-openrouter", "native"),
                ("opus-5.5", "opus-openrouter", "explicit"),
                ("fable-5.2", "fable-openrouter", "explicit"),
            ):
                path = write_evaluation("cleanup", "latency-aware-comm-on", agent, folder)
                args = argparse.Namespace(
                    experiment=path, layout=None, pnp_fallback=False, setting=None, condition="collab", out=Path("/out"),
                    seed=401, language=None, robot_model=None, human_policy=None,
                    validate=False, cleanup_config=None, talker=None, timing=load_experiment(path)["timing"],
                    human_endpoint="openrouter", recipe=None, robot_max_cost_usd=None,
                )  # fmt: skip
                argv, env, _ = cleanup_benchmark.command(args)
                self.assertEqual(argv[argv.index("--robot-model") + 1], route)
                self.assertEqual(argv[argv.index("--cache-mode") + 1], cache)
                self.assertFalse([part for part in argv if "probe" in part])
                for flag in ("--robot-image-window", "--robot-reasoning-trim", "--robot-text-trim"):
                    self.assertNotIn(flag, argv)
                self.assertEqual(argv[argv.index("--robot-api-model") + 1], load_experiment(path)["robot_api_model"])
            self.assertEqual(load_experiment(path)["robot_api_model"], "anthropic/claude-fable-5.2")

    def test_cleanup_evaluation_sends_no_text_window(self):
        """frames-v1 (settings.yaml robot.history): the whole history goes to every agent, so no
        runner history window either (before: settings.yaml robot.text_window, null, reached a flat history as the
        runner's history window; that key is gone)."""
        from cooke.runtime.run_spec import shared_settings

        self.assertNotIn("text_window", shared_settings()["robot"])
        self.assertEqual(shared_settings()["robot"]["history"]["rule"], "native-compact")

    def test_cleanup_evaluation_renders_no_video_and_ignores_the_old_switch(self):
        """The evaluation renders its board videos from the recorded states afterwards: no runner video, and no
        environment switch brings it back."""
        with tempfile.TemporaryDirectory() as folder:
            path = write_evaluation("cleanup", "latency-aware-comm-on", "argon", folder)
            args = argparse.Namespace(
                experiment=path, layout=None, pnp_fallback=False, setting=None, condition="collab", out=Path("/out"),
                seed=401, language=None, robot_model=None, human_policy=None,
                validate=False, cleanup_config=None, talker=None, timing=load_experiment(path)["timing"],
                human_endpoint="openrouter", recipe=None, robot_max_cost_usd=None,
            )  # fmt: skip
            self.assertNotIn("--video", cleanup_benchmark.command(args)[0])
            with mock.patch.dict(os.environ, {"CLEANUP_RUN_VIDEO": "1"}):
                self.assertNotIn("--video", cleanup_benchmark.command(args)[0])

    def test_cleanup_evaluation_renders_no_video_during_the_run(self):
        """The evaluation renders its board videos from the recorded states afterwards, so the runner renders none
        (no environment switch: values come from settings.yaml only)."""
        with tempfile.TemporaryDirectory() as folder:
            path = write_evaluation("cleanup", "latency-aware-comm-on", "argon", folder)
            args = argparse.Namespace(
                experiment=path, layout=None, pnp_fallback=False, setting=None, condition="collab", out=Path("/out"),
                seed=401, language=None, robot_model=None, human_policy=None,
                validate=False, cleanup_config=None, talker=None, timing=load_experiment(path)["timing"],
                human_endpoint="openrouter", recipe=None, robot_max_cost_usd=None,
            )  # fmt: skip
            self.assertNotIn("--video", cleanup_benchmark.command(args)[0])
            with mock.patch.dict(os.environ, {"CLEANUP_RUN_VIDEO": "1"}):
                self.assertNotIn("--video", cleanup_benchmark.command(args)[0])

    def test_cleanup_rehearsal_robot_reads_the_evaluation_prompt(self):
        """The free rehearsal (HRC_REHEARSAL=1: stand-ins for both models) passes the evaluation's robot prompt to the
        stand-in robot, as the other tasks' rehearsals do; the idle-robot baseline (HRC_IDLE_ROBOT, the paid human)
        does not get it (unchanged)."""
        with tempfile.TemporaryDirectory() as folder:
            path = write_evaluation("cleanup", "latency-free-comm-on", "argon", folder)
            spec = load_experiment(path)

            def argv_with(env):
                args = argparse.Namespace(
                    experiment=path, layout=None, pnp_fallback=False, setting=None, condition="collab",
                    out=Path("/out"), seed=401, language=None, robot_model=None, human_policy=None,
                    validate=False, cleanup_config=None, talker=None, timing=spec["timing"],
                    human_endpoint="openrouter", recipe=None, robot_max_cost_usd=None,
                )  # fmt: skip
                with mock.patch.dict(os.environ, {"HRC_REHEARSAL": "", "HRC_IDLE_ROBOT": "", **env}):
                    return cleanup_benchmark.command(args)[0]

            argv = argv_with({"HRC_REHEARSAL": "1"})
            self.assertEqual(argv[argv.index("--robot-model") + 1], "scripted")
            self.assertEqual(argv[argv.index("--robot-prompt") + 1], spec["robot_prompt"])
            argv = argv_with({"HRC_IDLE_ROBOT": "1"})
            self.assertEqual(argv[argv.index("--robot-model") + 1], "scripted")
            self.assertNotIn("--robot-prompt", argv)

    def test_cleanup_campaign_takes_the_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            args = argparse.Namespace(
                experiment=self.evaluation(folder, "cleanup", "latency-aware-comm-off"), variants=None, setting=None,
                layout=None, pnp_fallback=False, robot_api_model="google/gemini-4-argon", condition="collab", language=None,
                robot_model="gemini-openrouter", talker=None, timing=None, recipe=None,
                human_endpoint=None, human_policy=None, cleanup_config=None, robot_max_cost_usd=None,
            )  # fmt: skip
            context = cleanup_benchmark.campaign_prepare(args, argparse.ArgumentParser())
            flags = cleanup_benchmark.campaign_args(args, context)
        self.assertEqual(flags[flags.index("--language") + 1], "off")
        self.assertEqual(flags[flags.index("--timing") + 1], "charged")
        self.assertEqual(flags[flags.index("--recipe") + 1], "public")
        self.assertEqual(flags[flags.index("--human-endpoint") + 1], "openrouter")
        self.assertEqual(context["config_name"], "cleanup")

    def test_canape_campaign_takes_the_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            args = argparse.Namespace(
                experiment=self.evaluation(folder, "canape", "latency-free-comm-on"), setting=None, condition="collab"
            )
            canape_launch.campaign_prepare(args, argparse.ArgumentParser())
        self.assertEqual(args.setting, "shared_talk")

    def test_canape(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in MODES:
                path = self.evaluation(folder, "canape", mode)
                args = argparse.Namespace(
                    experiment=path, condition="collab", layout=None, out=Path("/out"), validate=False,
                    pnp_fallback=False, seed=0, setting=None,
                )  # fmt: skip
                _, env, _ = canape_launch.command(args)
                self.assertEqual(env["CANAPE_COLLAB_SETTING"], "shared" if mode.endswith("comm-off") else "shared_talk")
                self.assertEqual(env["CANAPE_COLLAB_ROBOT_MAX_TURNS"], "0")
                self.assertEqual(env["CANAPE_COLLAB_ROBOT_END"], "still")
                self.assertEqual(env["CANAPE_COLLAB_CALL_RESERVATION_USD"], "0")
                self.assertEqual(env["CANAPE_COLLAB_ROBOT_CALLS"], "400")
                self.assertEqual(env["CANAPE_COLLAB_EPISODE_MAX_USD"], "60")
                self.assertEqual(env["CANAPE_COLLAB_HUMAN_MAX_USD"], "5")
                self.assertEqual(env["CANAPE_COLLAB_HUMAN_REASONING"], "off")
                self.assertEqual(env["CANAPE_COLLAB_HUMAN_MAX_TOKENS"], "32768")
                self.assertEqual(env["CANAPE_COLLAB_SUCCESS_HOLD_S"], "2")
                self.assertEqual(env["CANAPE_COLLAB_ROBOT_TIMING"], "charged" if "aware" in mode else "freeze")
                for key in ("IMAGE_WINDOW", "REASONING_TRIM", "TEXT_TRIM", "TEXT_WINDOW"):
                    self.assertFalse(env.get(f"CANAPE_COLLAB_ROBOT_{key}"))
                self.assertNotIn("CANAPE_COLLAB_ROBOT_TEXT_WINDOW", env)
                self.assertFalse([k for k in env if k.startswith("FRUIT_ROBOT_")])

    def test_smores(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in MODES:
                path = self.evaluation(folder, "smores", mode)
                args = argparse.Namespace(
                    experiment=path, condition="collab", layout=None, out=Path("/out"), validate=False,
                    pnp_fallback=False, seed=0,
                )  # fmt: skip
                argv, env, meta = smores_launch.command(args)
                self.assertFalse([k for k in env if k.startswith("FRUIT_ROBOT_")])
                self.assertEqual(env["ROBOT_TALK"], "off" if mode.endswith("comm-off") else "on")
                self.assertEqual(argv[argv.index("--experiment") + 1], str(path.resolve()))
                self.assertEqual(meta["resolved"]["timing"], "charged" if "aware" in mode else "free")
                self.assertEqual(meta["resolved"]["robot_calls"], 400)


class SharedHuman(unittest.TestCase):
    """Every task's evaluation human sits on the shared core; a task differs only through its adapter."""

    def test_fruit_human_is_on_the_shared_core(self):
        from cooke.tasks.fruit_skewer import retract as fruit_retract, live_person as shh
        from cooke.tasks.fruit_skewer import skills as fs
        from cooke.human import human_policy as hp
        from cooke.human import human_skills as hs

        self.assertIs(shh.hp, hp)
        self.assertTrue(issubclass(shh.FruitQwenHuman, hp.QwenHuman))
        self.assertTrue(issubclass(fs.FruitHuman, hs.HumanMotionController))
        self.assertIs(fs.sk, hs)
        human = SimpleNamespace()
        fs.FruitAdapter().configure_human(human)
        self.assertIs(human.retract_motion, fruit_retract.retract_frames)

    def test_no_frozen_copy_is_left(self):
        fruit = ROOT / "cooke/tasks/fruit_skewer"
        self.assertEqual([p.name for p in fruit.glob("*_base.py")], [])

    def test_the_retract_hook_defaults_to_the_shared_return(self):
        from cooke.human import human_skills as hs

        self.assertIsNone(hs.HumanMotionController.retract_motion)
        human = hs.HumanMotionController.__new__(hs.HumanMotionController)
        human.natural, human.reach_profile, human._record_ik_profile = None, None, lambda: None
        human.retract_motion = lambda h: ["its own frame"]
        self.assertEqual(human._retract_frames(), ["its own frame"])

    def test_a_blocked_withdrawal_reaches_play_as_none(self):
        from cooke.human import human_skills as hs

        human = hs.HumanMotionController.__new__(hs.HumanMotionController)
        human._record_ik_profile = lambda: None
        human.natural = SimpleNamespace(bowl_grasps={}, pending=None, steps=[])
        human.body = SimpleNamespace(save=lambda: None, T=[1.0], names=["joint"])
        human.reach_profile = SimpleNamespace(name="canape", joint_limits=lambda: {"joint": (-1.0, 1.0)})
        human.retract_motion = lambda h: None
        self.assertIsNone(human._retract_frames())


class RobotLimits(unittest.TestCase):
    def test_every_limit_stops_the_robot_only(self):
        from cooke.robot.model_robot import ROBOT_LIMITS, robot_limit

        self.assertIsNone(robot_limit(None, 400))
        self.assertIsNone(robot_limit(SimpleNamespace(calls=399, stopped=None), 400))
        self.assertEqual(robot_limit(SimpleNamespace(calls=400, stopped=None), 400), "call_cap")
        for reason in ROBOT_LIMITS:
            self.assertEqual(robot_limit(SimpleNamespace(calls=3, stopped=reason), 400), reason)
        self.assertIsNone(robot_limit(SimpleNamespace(calls=3, stopped="harness_error"), 400))
        self.assertTrue({"provider_error", "spend_cap"} <= set(ROBOT_LIMITS))


class SharedPhysics(unittest.TestCase):
    """One physics setting for every task: configs/benchmark/settings.yaml physics, applied by every runner."""

    RUNNERS = (
        "scripts/run/two_human/pair_run.py",
        "scripts/run/yam_pick_probe.py",
        "scripts/run/fruit_skewer/pair_run.py",
        "scripts/run/cleanup/cleanup_common.py",
        "scripts/run/smores/native.py",
    )

    def test_every_candidate_is_complete(self):
        from cooke.runtime import shared_physics

        block = yaml.safe_load(shared_physics.SETTINGS.read_text())["physics"]
        self.assertIn(block["use"], block["candidates"])
        for name in block["candidates"]:
            chosen = shared_physics.settings(name)
            self.assertAlmostEqual(shared_physics.substeps(0.01, chosen) * chosen["timestep_s"], 0.01, places=12)
        with self.assertRaises(ValueError):
            shared_physics.settings("no-such-setting")

    def test_apply_sets_every_option(self):
        import mujoco

        from cooke.runtime import shared_physics

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.002" integrator="implicit" cone="pyramidal" impratio="1"/>'
            '<worldbody><body><freejoint/><geom size="0.1"/></body></worldbody></mujoco>'
        )
        chosen = shared_physics.apply(model)
        recorded = shared_physics.record(model)
        self.assertEqual(recorded.pop("setting"), chosen["name"])
        self.assertEqual(recorded, {k: v for k, v in chosen.items() if k != "name"})

    def test_runners_apply_it_and_never_refine(self):
        for path in self.RUNNERS:
            self.assertIn("shared_physics.apply(", (ROOT / path).read_text(), path)
        for path in ("scripts/run/two_human/pair_run.py", "scripts/run/hybrid_run.py"):
            self.assertNotIn("integration_steps(", (ROOT / path).read_text(), path)

    def test_no_experiment_sets_physics(self):
        for path in sorted((ROOT / "configs").rglob("*.yaml")):
            try:
                data = yaml.safe_load(path.read_text())
            except yaml.YAMLError:
                continue
            if isinstance(data, dict) and path.name != "settings.yaml":
                self.assertNotIn("physics", data, path)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.yaml"
            path.write_text("version: 1\nphysics: {timestep_s: 0.002}\n")
            with self.assertRaisesRegex(ValueError, "physics is one setting"):
                load_experiment(path)


if __name__ == "__main__":
    unittest.main()


def test_an_old_mode_name_gets_an_error_with_its_new_name():
    import pytest

    from cooke.runtime.run_spec import evaluation_experiment

    for old, new in (("talk", "comm-on"), ("silent", "comm-off")):
        with pytest.raises(ValueError, match=f"latency-aware-{old} is now latency-aware-{new}"):
            evaluation_experiment("canape", f"latency-aware-{old}", "argon")
