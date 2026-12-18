"""Injected no-network clients for bounded native harness checks, never baselines."""

import json
import time


class Robot:
    metadata = {"provider": "diagnostic fake", "model": "local", "route": "no network"}
    calls = 0

    def __init__(self, talk):
        self.talk = talk

    def decide(self, instructions, prompt, jpegs, schema):
        self.calls += 1
        time.sleep(.05)
        result = dict(tool="move_eef", move_eef=dict(targets={}, note="native harness fixture"))
        if self.talk:
            result["say"] = "Can you prepare a shared base?"
        return result, dict(tokens=dict(input=0, output=0, cached_input=0, cost_usd=0.0))

    def spend_summary(self):
        return dict(calls=self.calls, cost_usd=0.)


class Human:
    def __init__(self, talk):
        self.talk, self.calls = talk, 0

    def __call__(self, body):
        self.calls += 1
        response = dict(goal_complete=False, assessment="Bounded no-network harness fixture.",
                        partner_work=[],
                        intent="Hold the current execution and answer the partner.",
                        partner_message="I am available to prepare a shared base." if self.talk else None,
                        command=dict(type="wait", task_id=None, duration_s=.2))
        return dict(answer_text=json.dumps(response), prompt_tokens=0, new_tokens=0, cost_usd=0.)
