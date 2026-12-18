import json
from pathlib import Path
import tempfile
import unittest

from cooke.utils import agent_usage as au


def _decisions(latencies, costs=None):
    rows = []
    for i, lat in enumerate(latencies):
        meta = {} if costs is None else dict(cost_usd=costs[i])
        rows.append(dict(kind="decision", k=i, latency_s=lat, meta=meta))
    return rows


ASTRA = dict(provider="openrouter", model="openai/gpt-6-astra", reasoning_effort="medium")


class AgentUsageTest(unittest.TestCase):
    def test_billed_per_call_beats_totals_and_prices(self):
        summary = dict(provider=ASTRA, decisions=3, llm_calls=3, tokens=dict(input=1000, cached_input=800, output=50))
        entry = au.agent_entry(summary, _decisions([1.0, 2.0, 3.0], costs=[0.01, 0.02, 0.03]))
        self.assertAlmostEqual(entry["cost_usd"], 0.06)
        self.assertEqual(entry["cost_source"], "billed_per_call")
        self.assertAlmostEqual(entry["cache_hit_rate"], 0.8)
        self.assertEqual(
            (entry["latency_s"]["p50"], entry["latency_s"]["max"], entry["latency_s"]["sum"]), (2.0, 3.0, 6.0)
        )
        self.assertEqual(entry["effort"], "medium")

    def test_price_table_when_nothing_billed(self):
        tokens = dict(input=1_000_000, cached_input=600_000, cache_write=100_000, output=10_000)
        entry = au.agent_entry(dict(provider=ASTRA, decisions=1, tokens=tokens), _decisions([1.0]))
        self.assertAlmostEqual(entry["cost_usd"], (3.0 + 0.6 + 1.25 + 0.5))
        self.assertEqual(entry["cost_source"], "estimated_from_tokens")

    def test_scripted_agent_costs_nothing_and_does_not_freeze(self):
        scripted = au.agent_entry(dict(provider=dict(provider="scripted", model="scripted"), decisions=4), [])
        robot = au.agent_entry(dict(provider=ASTRA, decisions=2), _decisions([5.0, 7.0], costs=[0.1, 0.2]))
        usage = au.run_usage(dict(robot=robot, human=scripted), sim_s=10.0, wall_s=20.0)
        self.assertEqual(scripted["cost_usd"], 0.0)
        self.assertAlmostEqual(usage["cost_usd"]["total"], 0.3)
        self.assertEqual(usage["timing"]["freeze_s"], 12.0)
        self.assertEqual(usage["timing"]["freeze_source"], "estimated_from_latency")
        self.assertAlmostEqual(usage["timing"]["decision_hz_sim"]["human"], 0.4)
        self.assertAlmostEqual(usage["timing"]["realtime_factor"], 0.5)
        measured = au.run_usage(dict(robot=robot), sim_s=10.0, wall_s=20.0, freeze_s=11.5)
        self.assertEqual((measured["timing"]["freeze_s"], measured["timing"]["freeze_source"]), (11.5, "measured"))

    def test_robodojo_result_gets_the_block_and_keeps_its_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "_result.json").write_text(json.dumps(dict(success_rate=1.0, score=100.0, details={})))
            (run / "layout_1_speed.json").write_text(json.dumps(dict(sim_s=20.0, wall_s=400.0, freeze_s=300.0)))
            for name, provider, costs in (
                ("robot", ASTRA, [0.5, 0.25]),
                ("human", dict(provider="scripted", model="scripted"), None),
            ):
                d = run / "model_policy" / "layout_1" / name
                d.mkdir(parents=True)
                (d / "summary.json").write_text(json.dumps(dict(provider=provider, decisions=2, llm_calls=2)))
                (d / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in _decisions([3.0, 4.0], costs)))
            usage = au.update_robodojo_result(run)
            result = json.loads((run / "_result.json").read_text())
        self.assertEqual(result["score"], 100.0)
        self.assertEqual(result["agent_usage"], usage)
        self.assertEqual(usage["cost_usd"], dict(total=0.75, robot=0.75, human=0.0))
        self.assertEqual(usage["robot"]["model"], "openai/gpt-6-astra (medium)")
        self.assertEqual(usage["robot"]["latency_s"], dict(mean=3.5, p95=4.0))
        self.assertEqual(usage["human"], dict(model="scripted", decisions=2))
        self.assertEqual(usage["time_s"], dict(sim=20.0, wall=400.0, frozen=300.0, frozen_share=0.75))
        self.assertEqual(usage["decisions_per_sim_s"], dict(robot=0.1, human=0.1))
        self.assertNotIn("notes", usage)


if __name__ == "__main__":
    unittest.main()
