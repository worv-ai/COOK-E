"""sanity-report: figures and flags of a synthetic bundle (no physics), the baselines format and its builder."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cooke.submission import sanity

TASK = "sandwich"
MODES = ("latency-free-comm-off", "latency-aware-comm-on")


def _attempt(seq, mode, rollout, campaign, status="complete", start=0, end=600, exit_code=0):
    return dict(
        seq=seq,
        attempt_id=f"a{seq:04d}.{seq:024x}",
        task=TASK,
        mode=mode,
        rollout=rollout,
        seed=203 + rollout,
        campaign=campaign,
        status=status,
        exit_code=exit_code,
        started_utc=f"2026-12-04T10:{start // 60:02d}:{start % 60:02d}.000000Z",
        ended_utc=f"2026-12-04T10:{end // 60:02d}:{end % 60:02d}.000000Z" if status != "aborted" else None,
    )


def _rollout(
    seed_folder: Path, timing: str, latencies, sim_s=120.0, wall_s=500.0, person_reasoning=0, person=(2.0, 4.0)
):
    layout = seed_folder / "robot" / "model_policy" / "layout_68"
    layout.mkdir(parents=True)
    rows = []
    for k, lat in enumerate(latencies):
        rows.append(dict(kind="decision", k=k, t_issue=10.0 * k, t_apply=10.0 * k + (lat if timing == "charged" else 0),
                         latency_s=lat, timing=[timing, None],
                         meta=dict(model="org/model", cost_usd=0.01,
                                   tokens=dict(input=1000, output=100, reasoning=10))))  # fmt: skip
    rows.append(dict(kind="execution", k=0))
    (layout / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (seed_folder / "episode.json").write_text(json.dumps(dict(sim_s=sim_s, wall_s=wall_s, seed=0)))
    log = []
    for n, latency in enumerate(person):
        folder = seed_folder / "human" / f"decision-{n:03d}"
        folder.mkdir(parents=True)
        usage = dict(prompt_tokens=500, completion_tokens=50,
                     completion_tokens_details=dict(reasoning_tokens=person_reasoning))  # fmt: skip
        (folder / "raw_response.json").write_text(json.dumps(dict(latency_s=latency, usage=usage)))
        log.append(dict(event="request", actor="human", call_id=f"{n}:0", wall_time=100.0 + 10 * n))
        log.append(dict(event="response", actor="human", call_id=f"{n}:0", wall_time=100.0 + 10 * n + latency,
                        usage=dict(input=500, output=50, reasoning=person_reasoning, cost_usd=0.002)))  # fmt: skip
    (seed_folder / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    usage = dict(robot=dict(totals=dict(cost_usd=len(latencies) * 0.01)), human=dict(totals=dict(cost_usd=0.004)),
                 total=dict(totals=dict(cost_usd=len(latencies) * 0.01 + 0.004)))  # fmt: skip
    (seed_folder / "usage.json").write_text(json.dumps(usage))


def make_bundle(tmp_path: Path) -> Path:
    """Two modes x two rollouts and an incomplete attempt before free r1. Free r2's calls are timed ``charged``,
    aware r1's attempt is shorter than its episode's wall_s, aware r2's person used 5 reasoning tokens per reply."""
    top = tmp_path / "unpacked" / "demo-20261204"
    top.mkdir(parents=True)
    attempts, rows = [], []
    seq = 0
    for m, mode in enumerate(MODES):
        campaign = f"c{m + 1:04d}-{TASK}-{mode}.{m:012x}"
        for rollout in (1, 2):
            if mode == MODES[0] and rollout == 1:
                seq += 1
                attempts.append(_attempt(seq, mode, rollout, f"c0009-{TASK}-x.{9:012x}", status="incomplete", start=0,
                                         end=60, exit_code=1))  # fmt: skip
            seq += 1
            start = 60 * seq
            end = start + (300 if (mode, rollout) == (MODES[1], 1) else 600)
            attempts.append(_attempt(seq, mode, rollout, campaign, start=start, end=end))
            seed = top / "runs" / campaign / f"seed-{203 + rollout}"
            timing = "free" if mode.startswith("latency-free") else "charged"
            timing_rows = "charged" if (mode, rollout) == (MODES[0], 2) else timing
            _rollout(seed, timing_rows, [1.0, 2.0, 3.0, 4.0 + rollout], wall_s=500.0,
                     person_reasoning=5 if (mode, rollout) == (MODES[1], 2) else 0)  # fmt: skip
            rows.append(dict(attempt_id=attempts[-1]["attempt_id"], task=TASK, mode=mode, rollout=rollout,
                             status="scored", S=-1.0 + 0.5 * rollout + m, B=1.02, W=0.05 * rollout, C=0.2,
                             success=rollout == 1))  # fmt: skip
    (top / "manifest.json").write_text(json.dumps(dict(format="cooke-submission/1", robot=dict(name="demo"),
                                                       attempts=attempts)))  # fmt: skip
    (top / "result.json").write_text(json.dumps(dict(format="cooke-submission/1", robot="demo", rows=rows)))
    return top


def test_figures_per_attempt_and_cell(tmp_path):
    top = make_bundle(tmp_path)
    doc = sanity.report(top)
    assert doc["format"] == sanity.FORMAT and doc["robot"] == "demo"
    assert doc["attempts"]["total"] == 5 and doc["attempts"]["counted"] == 4
    assert doc["attempts"]["by_status"]["incomplete"] == 1
    first = next(r for r in doc["rollouts"] if r["mode"] == MODES[0] and r["rollout"] == 1)
    assert first["robot_calls"] == 4 and first["decisions"] == 4
    assert first["robot_latency_median_s"] == 2.5 and first["robot_latency_max_s"] == 5.0
    assert math.isclose(first["robot_latency_p90_s"], 3.0 + 0.7 * 2.0)
    assert first["robot_input_tokens"] == 4000 and first["robot_reasoning_tokens"] == 40
    assert first["person_calls"] == 2 and first["person_latency_median_s"] == 3.0
    assert first["person_latency_source"] == "raw_response.json latency_s"
    assert first["person_reasoning_tokens"] == 0 and first["person_input_tokens"] == 1000
    assert math.isclose(first["robot_cost_usd"], 0.04) and math.isclose(first["cost_usd"], 0.044)
    assert first["wall_per_sim"] == 500.0 / 120.0 and first["attempt_s"] == 600.0
    assert first["attempt_minus_wall_s"] == 100.0 and first["robot_calls_per_min"] == 2.0
    assert first["robot_timing"] == ["free"] and first["expected_timing"] == "free"
    cell = doc["cells"][f"{TASK}|{MODES[0]}"]
    assert cell["n"] == 2 and cell["success"] == dict(k=1, n=2)
    assert cell["figures"]["S"]["spread"] == 0.5 and cell["figures"]["S"]["mean"] == -0.25
    assert cell["attempt_statuses"] == {"incomplete": 1, "complete": 2}
    timeline = doc["attempts"]["timeline"]
    assert [t["attempt_id"][:5] for t in timeline] == ["a0001", "a0002", "a0003", "a0004", "a0005"]
    assert timeline[1]["idle_before_s"] == 60.0 and timeline[2]["running_at_start"] == 1


def test_flags(tmp_path):
    top = make_bundle(tmp_path)
    doc = sanity.report(top)
    texts = [f"{f['where']}: {f['text']}" for f in doc["flags"]]
    assert any("attempt incomplete" in t for t in texts)
    assert any(f"{MODES[0]} r2" in t and "timed ['charged']" in t for t in texts)
    assert any(f"{MODES[1]} r2" in t and "person reasoning tokens 10 " in t for t in texts)
    assert any(f"{MODES[1]} r1" in t and "less than its episode's wall_s" in t for t in texts)
    assert doc["n_flags"] == len(doc["flags"]) == 4


def test_baselines_builder_and_range_flags(tmp_path):
    runs = []
    for agent in ("a", "b"):
        for r in range(1, 4):
            for mode in MODES:
                runs.append(dict(task=TASK, mode=mode, agent=agent, rollout=r, status="done", scored=True,
                                 provisional=False, S=-1.0 + 0.1 * r, B=1.0 + 0.01 * r, share=0.02 * r, RC=0.1,
                                 success=r != 2, sim=100.0 + r, calls=40 + r, think=1.0 + r, usd=0.5,
                                 human_usd=0.1))  # fmt: skip
    runs.append(dict(task=TASK, mode=MODES[0], agent="a", status="failed", S=50.0))
    runs.append(dict(task=TASK, mode=MODES[0], agent="a", status="done", scored=True, provisional=True, S=50.0))
    source = tmp_path / "final_runs.json"
    source.write_text(json.dumps(dict(note="x", runs=runs)))
    out = tmp_path / "baselines.json"
    assert sanity.main(["--make-baselines", str(source), "--out", str(out), "--pad", "0.1"]) == 0
    base = json.loads(out.read_text())
    assert base["format"] == sanity.BASELINE_FORMAT and base["pad"] == 0.1
    cell = base["cells"][f"{TASK}|{MODES[0]}"]
    assert cell["S"]["n"] == 6 and math.isclose(cell["S"]["min"], -0.9) and math.isclose(cell["S"]["max"], -0.7)
    assert (
        math.isclose(cell["W"]["max"], 0.06) and cell["C"]["min"] == 0.1 and cell["success"]["samples"].count(0.0) == 2
    )
    assert cell["robot_latency_median_s"]["max"] == 4.0 and cell["robot_calls"]["min"] == 41
    assert math.isclose(cell["S_spread"]["max"], 0.2) and cell["S_spread"]["n"] == 2
    only_a = tmp_path / "a.json"
    assert sanity.main(["--make-baselines", str(source), "--agent", "a", "--out", str(only_a)]) == 0
    assert json.loads(only_a.read_text())["cells"][f"{TASK}|{MODES[0]}"]["S"]["n"] == 3
    top = make_bundle(tmp_path)
    report_path = tmp_path / "sanity.json"
    assert sanity.main(["--bundle-dir", str(top.parent), "--baselines", str(out), "--out", str(report_path)]) == 0
    doc = json.loads(report_path.read_text())
    hits = [f for f in doc["flags"] if "baseline" in f]
    figures = {f["baseline"]["figure"] for f in hits}
    assert {"S", "robot_calls", "sim_s"} <= figures
    assert "B" not in figures
    assert all(f["baseline"]["baseline_cell"] == f"{TASK}|{f['where'].split(' ')[2]}" for f in hits
               if f["where"].startswith("a0"))  # fmt: skip


def test_range_rules():
    base = dict(pad=0.0, cells={
        "*|m": {"S": {"samples": [0.0, 1.0]}},
        "t|m": {"B": {"min": 1.0, "max": 2.0, "pad": 0.5}},
        "*|*": {"W": {"min": 0.0, "max": 0.1}},
    })  # fmt: skip
    assert sanity.check_range(base, "t", "m", "S", 0.5) is None
    assert sanity.check_range(base, "t", "m", "S", 1.5)["baseline_cell"] == "*|m"
    assert sanity.check_range(base, "t", "m", "B", 2.4) is None
    assert sanity.check_range(base, "t", "m", "B", 2.6) is not None
    assert sanity.check_range(base, "x", "y", "W", 0.2)["baseline_cell"] == "*|*"
    assert sanity.check_range(base, "t", "m", "C", 99.0) is None
    assert sanity.check_range(base, "t", "m", "S", None) is None


def test_text_table_and_exit_codes(tmp_path, capsys):
    top = make_bundle(tmp_path)
    out = tmp_path / "sanity.json"
    assert sanity.main(["--bundle-dir", str(top), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"{TASK}|{MODES[0]}" in printed and "lat_med" in printed and "flags: 4" in printed
    assert json.loads(out.read_text())["n_flags"] == 4
    assert sanity.main(["--bundle-dir", str(tmp_path / "missing"), "--out", str(tmp_path / "x.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(format="something-else")))
    assert sanity.main(["--bundle-dir", str(top), "--baselines", str(bad), "--out", str(tmp_path / "y.json")]) == 2


def test_quantiles():
    assert sanity.quantile([], 0.5) is None
    assert sanity.quantile([3, 1, 2], 0.5) == 2
    assert math.isclose(sanity.quantile([1, 2, 3, 4], 0.9), 3.7)
    got = sanity.distribution([1, None, float("nan"), 3])
    assert got["n"] == 2 and got["median"] == 2.0 and math.isclose(got["p90"], 2.8) and got["max"] == 3


@pytest.mark.parametrize(
    "missing, text",
    [("result.json", "no row in result.json"), ("episode.json", "no episode.json"), ("trace.jsonl", "no robot calls")],
)
def test_missing_records_are_flagged_not_fatal(tmp_path, missing, text):
    top = make_bundle(tmp_path)
    for path in sorted(top.rglob(missing))[:1]:
        path.unlink()
    doc = sanity.report(top)
    assert any(text in f["text"] for f in doc["flags"])


def test_a_manifest_naming_a_folder_outside_the_bundle_is_not_read(tmp_path):
    top = make_bundle(tmp_path / "deep")
    manifest = json.loads((top / "manifest.json").read_text())
    attempt = dict(next(a for a in manifest["attempts"] if a["status"] == "complete"), campaign="../../../../outside")
    outside = (top / "runs" / attempt["campaign"] / f"seed-{attempt['seed']}").resolve()
    assert outside.is_relative_to(tmp_path) and not outside.is_relative_to(top)
    _rollout(outside, "free", [1.0])
    figures, problems = sanity.rollout(top, attempt, None)
    assert "the manifest names no valid run folder" in problems and figures.get("sim_s") is None
