"""S'mores' evaluation person talks as the person of every other task: the shared-speech profile
(configs/tasks/smores/prompts/human.yaml) keeps the grounded observation, coordination and action checks, but has no
typed-speech contract and no speech review, so partner_message is the shared plain sentence under the shared quiet
schema and is delivered by the shared talk path. The real run.Episode.configure_person on stubs; no physics, no model.
"""

from pathlib import Path
from types import SimpleNamespace as NS
import json
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from scripts.run.smores import human_prompt  # noqa: E402
from scripts.run.smores.run import Episode  # noqa: E402

from cooke.human import human_policy as hp  # noqa: E402

TASKS = {"PlaceOnRack": "Place the held skewer on a rack.", "PlaceBottomCracker": "Place a cracker as a base."}
TYPED = ("typed speech", "typed current scene references", "claim fragment", "Speech repair", "HumanResponseContract")


class Client:
    def __init__(self):
        self.schema = hp.schema("candidates", list(TASKS))
        self.sent = []

    def __call__(self, body):
        self.sent.append(body)
        return dict(text=json.dumps(dict(assessment="a", partner_work=[], intent="i", goal_complete=False,
                                         command=dict(type="wait", task_id=None, duration_s=3.0),
                                         partner_message="Yes, it was good, thanks.")))  # fmt: skip


def person(tmp_path, profile, dialogue=True, *, side="human", partner_noun=None, actor_label=None):
    runner = object.__new__(Episode)
    runner.spec = dict(human_prompt=str(ROOT / "configs/tasks/smores/prompts" / profile), dialogue_enabled=dialogue,
                       evaluation_mode="latency-free", qwen_model="qwen/qwen3.5-27b", person_views="grid",
                       human_max_tokens=4096, qwen_sampling=None, timing="free")  # fmt: skip
    runner.c = NS(actor=dict(id="human", side=side), runtime=NS(events=[]), executor=NS(tasks=dict(TASKS)),
                  agent=NS(policy=None))
    runner.args = NS(out=tmp_path, seed=0, native_models=False)
    runner.goal, runner.usage, runner.qwen = "Make three s'mores with your partner.", None, None
    runner.human_coordinator, runner.human_speech = None, None
    client = Client()
    runner.configure_person(client, partner_noun=partner_noun, actor_label=actor_label)
    return runner, client


@pytest.mark.parametrize("dialogue", [True, False])
def test_the_evaluation_profile_has_the_shared_speech_and_the_grounded_checks(tmp_path, dialogue):
    runner, _ = person(tmp_path, "human.yaml", dialogue)
    qwen = runner.qwen
    if not dialogue:
        for phrase in ("ask for clarification", "request situational help", "timely partner help", "explain a changed plan"):
            assert phrase not in (qwen.prompt + qwen.execution_context).lower()
        assert "offered put-down place" in qwen.prompt
    assert qwen.response_contract is None
    assert runner.human_speech is None
    assert runner.human_coordinator is not None
    assert qwen.model_observation is human_prompt.model_observation
    for word in TYPED:
        assert word not in qwen.prompt
    assert "continue requires a real running/resumable task" in qwen.prompt
    with pytest.raises(ValueError, match="continue requires an actual running/resumable execution"):
        qwen.command_validator(dict(type="continue"), dict(current_execution=None, running_skill=None))
    with pytest.raises(ValueError, match="unchanged failed Park"):
        qwen.command_validator(dict(type="start_task", task_id="ParkHeldSkewer", binding="rod1"),
                               dict(available_skill_definitions={"ParkHeldSkewer": {"item": "rod1"}},
                                    human_coordination=dict(held_chain_options=[
                                        dict(task_id="ParkHeldSkewer", binding="rod1", retry_allowed=False)])))
    with pytest.raises(ValueError, match="Supported commands"):
        qwen.command_validator(dict(type="put_down"), {})
    qwen.command_validator(dict(type="wait", duration_s=3.0), {})


def test_a_plain_reply_goes_out_as_the_shared_partner_message(tmp_path):
    runner, client = person(tmp_path, "human.yaml")
    observation = dict(available_skill_definitions={}, human_engine=dict(available_tasks=[]),
                       human_coordination=dict(snapshot_id="s", facts={}, held_chain_options=[], recovery_events=[]),
                       partner_messages=[dict(t=10.0, speaker="robot", text="Do you like music?")])  # fmt: skip
    response = runner.qwen.decide(observation, [])
    assert response["partner_message"] == "Yes, it was good, thanks."
    assert response.get("speech_draft") is None
    schema = client.sent[0].get("response_schema") or client.schema
    assert schema["properties"]["partner_message"]["type"] in (["string", "null"], ["null", "string"])
    assert not (tmp_path / "human/decision-000/speech_draft.json").exists()


def test_the_evaluation_reads_the_shared_profile_and_its_files_have_no_typed_speech():
    config = (ROOT / "configs/tasks/smores/task.yaml").read_text()
    assert "prompt: configs/tasks/smores/prompts/human.yaml" in config
    context = (ROOT / "configs/tasks/smores/prompts/human_shared_context.md").read_text()
    for word in TYPED + ("typed", "claims; use plain question"):
        assert word not in context
    for requests in (True, False):
        guidance = human_prompt.shared_speech_interface(requests, dialogue=True)["execution_guidance"]
        assert human_prompt.SHARED_SPEECH_GUIDANCE in guidance and "typed" not in guidance
        assert "briefly explain a changed plan" not in human_prompt.quiet_execution_guidance(guidance)
