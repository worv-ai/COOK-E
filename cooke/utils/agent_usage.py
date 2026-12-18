"""What an agent-driven run cost and how fast it ran: one ``agent_usage`` block for every experiment where a model
(GPT-6 Astra, Claude Opus, Qwen, ...) drives the robot or the human (the API cost, how many decisions the robot
and the human each made through the API, latency, freeze time and Hz, for every experiment that uses
agents).

The block (``SCHEMA``)::

    cost_usd:  {total, <agent>: ...}           OpenRouter's billed cost (exact per call), or the price table estimate
    agents:    {<agent>: {provider, model, effort, decisions, llm_calls, cost_usd, cost_source, tokens{...},
                          cache_hit_rate, latency_s{mean, p50, p95, max, sum}}}
    timing:    {sim_s, wall_s, realtime_factor, freeze_s, freeze_share, freeze_source, decision_hz_sim{<agent>},
                decisions_per_wall_min{<agent>}, control_hz, physics_hz}

``freeze_s`` is the wall time the world stood still while agents decided: measured by the runner when it recorded it
(``freeze_source: measured``), else the sum of the agents' latencies (``estimated_from_latency``; an upper bound when two
agents decided at once). Scripted agents count their decisions but cost nothing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA = "agent_usage/v1"
PRICES = {
    "openai/gpt-6-astra": dict(input=10.0, cached_input=1.0, cache_write=12.5, output=50.0),
    "qwen/qwen3.8-27b": dict(input=0.425, cached_input=0.085, cache_write=0.425, output=2.55),
}
TOKEN_KEYS = ("input", "cached_input", "cache_write", "output", "reasoning")


def latency_stats(values: list[float]) -> dict:
    v = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not v:
        return dict(mean=None, p50=None, p95=None, max=None, sum=0.0)

    def pct(q):
        return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]

    return dict(mean=sum(v) / len(v), p50=pct(0.5), p95=pct(0.95), max=v[-1], sum=sum(v))


def _provider_fields(provider) -> dict:
    if isinstance(provider, dict):
        return dict(
            provider=provider.get("provider"),
            model=provider.get("model"),
            effort=provider.get("reasoning_effort") or provider.get("effort"),
        )
    return dict(provider=str(provider) if provider else None, model=None, effort=None)


def price_estimate(model: str | None, tokens: dict) -> float | None:
    p = PRICES.get(model or "")
    if p is None:
        return None
    uncached = max(0, tokens.get("input", 0) - tokens.get("cached_input", 0) - tokens.get("cache_write", 0))
    return (
        uncached * p["input"]
        + tokens.get("cached_input", 0) * p["cached_input"]
        + tokens.get("cache_write", 0) * p["cache_write"]
        + tokens.get("output", 0) * p["output"]
    ) / 1e6


def agent_entry(summary: dict, decisions: list[dict]) -> dict:
    """One agent's entry from its run summary and its decision rows (each may carry ``latency_s`` and ``meta``)."""
    entry = _provider_fields(summary.get("provider"))
    scripted = entry["provider"] in ("scripted", "scripted-standin") or entry["model"] == "scripted"
    tokens = {k: int((summary.get("tokens") or {}).get(k) or 0) for k in TOKEN_KEYS}
    per_call = [(r.get("meta") or {}).get("cost_usd") for r in decisions]
    billed = [c for c in per_call if isinstance(c, (int, float))]
    spend = summary.get("openrouter_spend") or summary.get("spend") or {}
    if scripted:
        cost, source = 0.0, "scripted"
    elif billed:
        cost, source = float(sum(billed)), "billed_per_call"
    elif isinstance(spend.get("cost_usd"), (int, float)):
        cost, source = float(spend["cost_usd"]), "billed_run_total"
    else:
        cost = price_estimate(entry["model"], tokens)
        source = "estimated_from_tokens" if cost is not None else "unknown"
    lat = latency_stats([r.get("latency_s") for r in decisions]) if decisions else None
    if lat is None or lat["mean"] is None:
        s_lat = summary.get("latency_s") or {}
        lat = dict(mean=s_lat.get("mean"), p50=None, p95=None, max=s_lat.get("max"), sum=None)
    entry.update(
        decisions=int(summary.get("decisions") or len(decisions)),
        llm_calls=0 if scripted else int(summary.get("llm_calls") or len(decisions)),
        cost_usd=cost,
        cost_source=source,
        tokens=tokens,
        cache_hit_rate=(tokens["cached_input"] / tokens["input"]) if tokens["input"] else None,
        latency_s=lat,
        gave_up=summary.get("gave_up"),
        errors=summary.get("errors"),
    )
    if isinstance(summary.get("render"), dict):
        entry["render"] = summary["render"]
    return entry


def run_usage(
    agents: dict[str, dict],
    sim_s: float | None,
    wall_s: float | None,
    freeze_s: float | None = None,
    control_hz: float | None = None,
    physics_hz: float | None = None,
) -> dict:
    """Combine agent entries with the run's clocks into the ``agent_usage`` block."""
    costs = {name: a["cost_usd"] for name, a in agents.items()}
    known = [c for c in costs.values() if isinstance(c, (int, float))]
    if freeze_s is not None:
        freeze, source = float(freeze_s), "measured"
    else:
        waits = [a["latency_s"]["sum"] for a in agents.values() if a.get("llm_calls") and a["latency_s"].get("sum")]
        freeze, source = (float(sum(waits)), "estimated_from_latency") if waits else (None, "unknown")
    timing = dict(
        sim_s=sim_s,
        wall_s=wall_s,
        realtime_factor=(sim_s / wall_s) if sim_s and wall_s else None,
        freeze_s=freeze,
        freeze_share=(min(1.0, freeze / wall_s) if freeze is not None and wall_s else None),
        freeze_source=source,
        decision_hz_sim={n: (a["decisions"] / sim_s if sim_s else None) for n, a in agents.items()},
        decisions_per_wall_min={n: (60.0 * a["decisions"] / wall_s if wall_s else None) for n, a in agents.items()},
        control_hz=control_hz,
        physics_hz=physics_hz,
    )
    return dict(
        schema=SCHEMA, cost_usd=dict(total=sum(known) if known else None, **costs), agents=agents, timing=timing
    )


def merge_layouts(per_layout: dict[str, dict]) -> dict:
    """Totals over several layouts (episodes) of one run, plus the per-layout blocks."""
    if len(per_layout) == 1:
        return dict(next(iter(per_layout.values())), layouts=list(per_layout))
    total = dict(schema=SCHEMA, cost_usd={"total": 0.0}, agents={}, timing={}, layouts=per_layout)
    for block in per_layout.values():
        for name, c in block["cost_usd"].items():
            if isinstance(c, (int, float)):
                total["cost_usd"][name] = total["cost_usd"].get(name, 0.0) + c
        for name, a in block["agents"].items():
            agg = total["agents"].setdefault(
                name, dict(decisions=0, llm_calls=0, provider=a["provider"], model=a["model"])
            )
            agg["decisions"] += a["decisions"]
            agg["llm_calls"] += a["llm_calls"]
    for key in ("sim_s", "wall_s", "freeze_s"):
        vals = [b["timing"].get(key) for b in per_layout.values() if b["timing"].get(key) is not None]
        total["timing"][key] = sum(vals) if vals else None
    return total


def _r(value, digits):
    return round(value, digits) if isinstance(value, (int, float)) else value


def compact(usage: dict) -> dict:
    """The short form written into result files ("keep only the key important information"); the full
    per-agent detail stays in each agent's own summary/trace files."""
    if "layouts" in usage and isinstance(usage["layouts"], dict):
        return dict(
            cost_usd={k: _r(v, 2) for k, v in usage["cost_usd"].items()},
            decisions={n: a["decisions"] for n, a in usage["agents"].items()},
            layouts={k: compact(b) for k, b in usage["layouts"].items()},
        )
    out = dict(cost_usd={k: _r(v, 2) for k, v in usage["cost_usd"].items()})
    notes = []
    for name, a in usage["agents"].items():
        model = a.get("model") or a.get("provider") or "unknown"
        entry = dict(model=f"{model} ({a['effort']})" if a.get("effort") and a["effort"] != "none" else model)
        entry["decisions"] = a["decisions"]
        if a.get("llm_calls"):
            if a.get("cache_hit_rate") is not None:
                entry["cache_hit"] = _r(a["cache_hit_rate"], 2)
            lat = a.get("latency_s") or {}
            entry["latency_s"] = {k: _r(lat.get(k), 1) for k in ("mean", "p95") if lat.get(k) is not None}
            if a.get("cost_source", "").startswith("estimated"):
                notes.append(f"{name} cost estimated from tokens")
        if a.get("errors"):
            entry["errors"] = a["errors"]
        render = a.get("render")
        if isinstance(render, dict) and render.get("renderer"):
            entry["render"] = render["renderer"]
            if render.get("mean_s") is not None:
                entry["render_s"] = _r(render["mean_s"], 2)
        out[name] = entry
    t = usage["timing"]
    out["time_s"] = dict(sim=_r(t.get("sim_s"), 1), wall=_r(t.get("wall_s"), 1), frozen=_r(t.get("freeze_s"), 1))
    if t.get("freeze_share") is not None:
        out["time_s"]["frozen_share"] = _r(t["freeze_share"], 2)
    if t.get("freeze_source") == "estimated_from_latency":
        notes.append("frozen time estimated from model latency")
    out["decisions_per_sim_s"] = {n: _r(v, 2) for n, v in (t.get("decision_hz_sim") or {}).items()}
    if notes:
        out["notes"] = notes
    return out


ROBODOJO_CONTROL_HZ = 25.0
ROBODOJO_PHYSICS_HZ = 250.0


def _read_trace(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("kind") == "decision"]


def robodojo_layout_usage(run_dir: Path, layout: str) -> dict | None:
    """The block for one layout of a RoboDojo run folder (``<run>/model_policy/layout_<n>/{robot,human}``)."""
    base = Path(run_dir) / "model_policy" / f"layout_{layout}"
    agents = {}
    for name in ("robot", "human"):
        summary_path = base / name / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            agents[name] = agent_entry(summary, _read_trace(base / name / "trace.jsonl"))
    if not agents:
        return None
    speed_path = Path(run_dir) / f"layout_{layout}_speed.json"
    speed = json.loads(speed_path.read_text()) if speed_path.is_file() else {}
    return run_usage(
        agents,
        speed.get("sim_s"),
        speed.get("wall_s"),
        freeze_s=speed.get("freeze_s"),
        control_hz=ROBODOJO_CONTROL_HZ,
        physics_hz=ROBODOJO_PHYSICS_HZ,
    )


def update_robodojo_result(run_dir: Path) -> dict | None:
    """Add or refresh the short ``agent_usage`` block in ``<run_dir>/_result.json`` (RoboDojo's own keys are left
    untouched) and return it."""
    run_dir = Path(run_dir)
    result_path = run_dir / "_result.json"
    layouts_dir = run_dir / "model_policy"
    if not result_path.is_file() or not layouts_dir.is_dir():
        return None
    per_layout = {}
    for d in sorted(layouts_dir.glob("layout_*")):
        block = robodojo_layout_usage(run_dir, d.name.split("_", 1)[1])
        if block is not None:
            per_layout[d.name.split("_", 1)[1]] = block
    if not per_layout:
        return None
    usage = compact(merge_layouts(per_layout))
    result = json.loads(result_path.read_text())
    result["agent_usage"] = usage
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return usage
