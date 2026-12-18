"""A person's chat requests recorded in one process and replayed in another (each process has its own chat session
id): the replay builds every request of the person again through the real OpenRouterClient, compares it with the
recording and answers it from there; a planner's recorded requests are not expected; a provider-error retry repeats
the recorded provider skip; a raw reply that differs from the recorded chat reply fails the records check; the
replay repeats the person's recorded wall-time latency."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r'''
import json, os, sys
from pathlib import Path
work, step, case = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
from cooke.agents import openrouter_chat as oc
oc.read_key = lambda *a, **k: "fake"
from cooke.runtime import replay_source as rs
from cooke.human import human_policy as hp

OK = {"choices": [{"message": {"content": "{\"a\": 1}"}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0}}
FAILED = {"error": {"code": 400, "message": "Provider returned error", "metadata": {"provider_name": "Alibaba"}}}


class Response:
    def __init__(self, status, payload):
        self.status_code, self.payload, self.headers = status, payload, {}

    def json(self):
        return self.payload


class Session:
    def __init__(self, replies):
        self.replies = list(replies)

    def post(self, *a, **k):
        return Response(*self.replies.pop(0))


client = hp.OpenRouterClient("qwen/qwen3.5-27b", "candidates", ["A", "B"], 5.0, send_seed=False,
                             provider={"order": ["alibaba", "deepinfra"], "only": ["alibaba", "deepinfra"]})
client.chat.retry_delays, client.chat.sleep = (0.0, 0.0), (lambda s: None)
replies = [(400, FAILED), (200, OK)] if case == "retry" else [(200, OK)]
client.chat.session = Session(replies if step == "record" else [])
body = dict(system="sys", user_text="hello", images=[], max_new_tokens=100)
folder = "human/decision-000"
if step == "record":
    os.environ[rs.CHAT_LOG] = str(work / "rec" / rs.CHAT_FILE)
    (work / "rec" / folder).mkdir(parents=True)
    if case == "planner":  # a planner's chat in the same rollout: recorded, never sent again in a replay
        rs.record_chat("planner.py#0", 0, {"messages": ["plan"]}, payload=OK)
    rs.mark_person(client)
    raw = client(body)
    (work / "rec" / folder / "raw_response.json").write_text(json.dumps(raw))
    if case == "edited":
        raw["answer_text"] = "{\"a\": 2}"
        (work / "rec" / folder / "raw_response.json").write_text(json.dumps(raw))
else:
    os.environ[rs.FROM], os.environ[rs.HERE] = str(work / "rec"), str(work / "here")
    rs.mark_person(client)
    rs.source().person_call(client, body, work / "here" / folder, 0)
    print(client.chat.cache_key)
'''


def _run(tmp_path, case):
    script = tmp_path / "person.py"
    script.write_text(SCRIPT)
    env = {k: v for k, v in os.environ.items() if not k.startswith("COOKE_")}
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{ROOT / 'scripts/run'}"
    for step in ("record", "replay"):
        subprocess.run([sys.executable, str(script), str(tmp_path), step, case], cwd=ROOT, env=env, check=True)
    from cooke.submission import replay_check as rc

    result = rc.replay_events(tmp_path / "here", tmp_path / "rec")
    result.update(prompts=0, prompts_matching=0)
    rows = [json.loads(x) for x in (tmp_path / "rec/chat_calls.jsonl").read_text().splitlines()]
    return result, rc.records_consistent(result), rows


def test_a_person_request_recorded_in_one_process_matches_its_replay_in_another(tmp_path):
    result, consistent, rows = _run(tmp_path, "plain")
    assert [r.get("actor") for r in rows] == ["person"]
    assert result["chat_requests"] == result["chat_requests_matching"] == result["chat_requests_recorded"] == 1
    assert result["person_replies"] == result["person_replies_matching"] == 1 and consistent


def test_a_planner_chat_is_recorded_but_not_expected_in_the_replay(tmp_path):
    result, consistent, rows = _run(tmp_path, "planner")
    assert len(rows) == 2 and result["chat_requests_recorded"] == result["chat_requests"] == 1 and consistent


def test_a_provider_error_retry_replays_the_recorded_provider_skip(tmp_path):
    result, consistent, rows = _run(tmp_path, "retry")
    assert rows[0]["error"]["skip_provider"] == "alibaba" and "payload" in rows[1]
    assert result["chat_requests"] == result["chat_requests_matching"] == result["chat_requests_recorded"] == 2
    assert consistent


def test_a_raw_reply_unlike_the_recorded_chat_reply_fails_the_records_check(tmp_path):
    result, consistent, _ = _run(tmp_path, "edited")
    assert result["chat_requests_matching"] == 1 and result["person_replies_matching"] == 0 and not consistent


def test_the_replay_repeats_the_recorded_person_latency(tmp_path):
    from cooke.runtime import replay_source as rs

    (tmp_path / "rec/human/decision-000").mkdir(parents=True)
    (tmp_path / "rec/human/decision-000/response.json").write_text(json.dumps({"latency_s": 3.21}))
    source = rs.Source(tmp_path / "rec", tmp_path / "here")
    assert source.person_latency(tmp_path / "here/human/decision-000", 0.01) == 3.21
    assert source.person_latency(tmp_path / "here/human/decision-001", 0.01) == 0.01
