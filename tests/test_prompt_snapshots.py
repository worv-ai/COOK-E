"""Prompt snapshots: what the H-R evaluation tells the robot and the human, per task and comm.
on/off, compared with snapshot files committed under tests/snapshots/. No model, no physics.

- tests/snapshots/prompt_profiles.json: per task x comm. on/off, the robot prompt profile (run_spec.prompt_profile on
  the base "<BASE>": policy text, goal, the files it reads), the human prompt profile when the task's evaluation yaml
  names one (none does), and the shared speech rule (human_rules.with_no_assign on "<BASE>"). Built the same way as
  below. The comm. on cells of the rule are configs/prompts/person_comm_on.md and name that file.

Not covered here (they need the runners' MuJoCo objects): the robot's generated contract (robot_contract.instructions),
the full human system prompt of each task (tests/person_seat_golden.py has those without a scene), and the Sandwich /
Canapé / Fruit / Cleanup robot goals. The stand-in runs record those.

A failing comparison means a prompt changed: if that is intended, rebuild the snapshot and say so in the commit.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "snapshots"
TASKS = ("sandwich", "canape", "cleanup", "fruit-skewer")
MODES = {True: ("latency-free-comm-on", "latency-aware-comm-on"), False: ("latency-free-comm-off", "latency-aware-comm-off")}


def build_profiles(task, talk, mode=None):
    """One snapshot cell, built as the stand-in runs build it (agent argon; the profile does not
    depend on the agent)."""
    from cooke.evaluation.human_rules import with_no_assign
    from cooke.runtime.run_spec import evaluation_experiment, prompt_profile

    doc = evaluation_experiment(task, mode or MODES[talk][0], "argon")
    robot = doc["agents"]["robot"]["prompt"]
    text, goal, sources = prompt_profile(ROOT / robot, "<BASE>")
    row = dict(robot=dict(profile=robot, policy_text=text, goal=goal,
                          sources=sorted(str(Path(k).relative_to(ROOT)) for k in sources)))  # fmt: skip
    human = doc["agents"]["human"].get("prompt")
    if human:
        text, goal, sources = prompt_profile(ROOT / human, "<BASE>")
        row["human_profile"] = dict(profile=human, text=text, goal=goal,
                                    sources=sorted(str(Path(k).relative_to(ROOT)) for k in sources))  # fmt: skip
    rule_sources = {}
    row["no_assign_rule"] = dict(text=with_no_assign("<BASE>", talk, rule_sources), sources=sorted(rule_sources))
    return row


def snapshot():
    return json.loads((DATA / "prompt_profiles.json").read_text())["profiles"]


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("talk", (True, False), ids=("comm_on", "comm_off"))
def test_prompt_profiles_match_the_snapshot(task, talk):
    key = f"{task}/{'on' if talk else 'off'}"
    assert build_profiles(task, talk) == snapshot()[key], key


@pytest.mark.parametrize("task", TASKS)
def test_profiles_depend_only_on_comm_not_on_timing(task):
    """latency-free and latency-aware give the same prompt profiles; only comm. on/off changes them."""
    for talk, modes in MODES.items():
        first, second = (build_profiles(task, talk, mode) for mode in modes)
        assert first == second, (task, modes)


def test_snapshot_covers_every_task_and_comm_value():
    assert sorted(snapshot()) == sorted(f"{t}/{c}" for t in TASKS for c in ("on", "off"))


if __name__ == "__main__":
    print(json.dumps({f"{t}/{'on' if c else 'off'}": build_profiles(t, c) for t in TASKS for c in (True, False)},
                     indent=1, sort_keys=True, ensure_ascii=False))  # fmt: skip
