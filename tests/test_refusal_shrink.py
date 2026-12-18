"""A provider refusal at a history compaction (model_robot_providers.REFUSAL_FINISH, refusal_keep), free (a
stubbed transport, no network). The call that compacts is refused (finish_reason content_filter, no tool call): it is
not committed, and the next attempt keeps half as many turns (12 -> 6 -> 3); the first usable answer commits the
shorter history and resets the ladder. Another unusable answer (finish_reason length) keeps 12 as before. An episode
without a refusal sends exactly the requests it sent before the change (test_native_compact covers that path)."""

import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from tests import test_frame_history as fh  # noqa: E402
from cooke.agents import openrouter_provider as orp  # noqa: E402
from cooke.robot import eef_interface as ex  # noqa: E402
from cooke.robot import model_robot as mr  # noqa: E402
from cooke.robot import model_robot_eef as me  # noqa: E402
from cooke.robot import model_robot_providers as mp  # noqa: E402


def drive(agent, folder, n, bad, finish):
    """fh.drive with failures: calls in ``bad`` answer with ``finish`` and no tool call; as model_robot does, the robot
    then holds (no answer recorded) and is asked again at the next decision with a new observation."""
    extra = {"api_model": fh.API_MODELS[agent]} if agent in fh.API_MODELS else {}
    provider = mp.make_provider(fh.AGENTS[agent], folder / agent / "inputs", max_cost_usd=100, key=fh.KEY,
                                base_url="http://127.0.0.1:9/api/v1", **extra)  # fmt: skip
    bodies, policy, metas = [], provider.policy, []

    def post(path, body):
        bodies.append(body)
        k = len(bodies) - 1
        out = fh.reply(policy.api, policy.model, k, dict(tool="move_eef", move_eef=dict(note=f"step {k}"), give_up=None))
        if k in bad:
            out["choices"][0].update(finish_reason=finish, native_finish_reason="refusal")
            out["choices"][0]["message"]["tool_calls"] = []
        return out

    policy._post = post
    control = SimpleNamespace(history=None, image_turns=ex.IMAGE_HORIZON, provider=provider)
    run = SimpleNamespace(conversation=ex.Conversation("make the canapes"), cache_breakpoint=None)
    schema = ex.act_schema(ex.bounds({"left": (-0.3, -0.45, 0.765), "right": (0.3, -0.45, 0.765)}, 0.765))
    for k in range(n):
        step = int(round(2.0 * k / me.STEP_S))
        jpegs = {c: hashlib.sha256(f"{k}{c}".encode()).digest() * 8 for c in me.CAMERAS}
        run.conversation.observe(fh.observation(k), step, jpegs)
        prompt, jpegs = mr.ModelRobotControl._prompt(control, run)
        try:
            args, meta = provider.decide("You are the robot.", prompt, jpegs, schema)
        except orp.UnusableAnswer as exc:
            metas.append(exc.meta)
            continue
        metas.append(meta)
        run.conversation.answer(dict(args), f"Accepted: motion {k}.")
    return bodies, metas, provider


def users(body):
    return sum(m.get("role") == "user" for m in body["messages"])


class RefusalShrinkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_ladder(self):
        self.assertEqual([mp.refusal_keep(12, 2, r) for r in range(5)], [12, 6, 3, 2, 2])

    def test_refused_compaction_retries_shorter_then_commits(self):
        bodies, metas, provider = drive("fable-5.2", Path(self.tmp.name), 50, bad={24, 25}, finish="content_filter")
        self.assertEqual([users(bodies[k]) for k in (23, 24, 25, 26)], [24, 12, 6, 3])
        self.assertEqual([metas[k]["history_compaction"]["observations_after"] for k in (24, 25, 26)], [12, 6, 3])
        self.assertEqual([metas[k]["history_compaction"].get("committed") for k in (24, 25)], [False, False])
        self.assertEqual(metas[24]["native_finish_reason"], "refusal")
        self.assertEqual(metas[24]["upstream_provider"], "Fake")
        first = provider.compactions[0]
        self.assertEqual((first["call"], first["observations_after"], first["refused_before"]), (26, 3, 2))
        self.assertEqual(provider._refused, 0)
        self.assertEqual(users(bodies[27]), 4)
        nxt = provider.compactions[1]
        self.assertEqual((nxt["call"], nxt["observations_after"], "refused_before" in nxt), (48, 12, False))

    def test_other_unusable_answer_keeps_the_window(self):
        bodies, metas, provider = drive("fable-5.2", Path(self.tmp.name), 30, bad={24, 25}, finish="length")
        self.assertEqual([users(bodies[k]) for k in (24, 25, 26)], [12, 12, 12])
        self.assertEqual(provider.compactions[0]["call"], 26)
        self.assertNotIn("refused_before", provider.compactions[0])

    def test_no_refusal_same_requests(self):
        """Without a refusal the refusal code changes nothing: compactions at the same calls, 12 turns kept."""
        bodies, metas, provider = drive("fable-5.2", Path(self.tmp.name), 40, bad=set(), finish="content_filter")
        self.assertEqual([c["call"] for c in provider.compactions], [24, 37])
        self.assertTrue(all(c["observations_after"] == 12 and "refused_before" not in c for c in provider.compactions))


class OrdinaryRefusalTest(unittest.TestCase):
    """A refused ordinary call (no window cut due) also cuts the retry's history: 6 turns, then 3."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_refused_ordinary_call_retries_shorter(self):
        bodies, metas, provider = drive("fable-5.2", Path(self.tmp.name), 40, bad={30, 31}, finish="content_filter")
        self.assertEqual([c["call"] for c in provider.compactions][:1], [24])
        self.assertEqual([users(bodies[k]) for k in (29, 30, 31, 32)], [17, 18, 6, 3])
        self.assertIsNone(metas[30].get("history_compaction"))
        self.assertEqual(metas[31]["history_compaction"]["committed"], False)
        forced = provider.compactions[1]
        self.assertEqual((forced["call"], forced["observations_after"], forced["refused_before"], forced["forced"]),
                         (32, 3, 2, True))
        self.assertEqual(provider._refused, 0)
        self.assertEqual(users(bodies[33]), 4)

    def test_three_refusals_still_freeze_rule_unchanged(self):
        """The robot's 3-unusable-answers rule is the controller's: the provider only shortens the history."""
        bodies, metas, provider = drive("fable-5.2", Path(self.tmp.name), 34, bad={30, 31, 32}, finish="content_filter")
        self.assertEqual([users(bodies[k]) for k in (30, 31, 32, 33)], [18, 6, 3, 2])
        self.assertEqual(metas[33]["history_compaction"]["refused_before"], 3)


if __name__ == "__main__":
    unittest.main()
