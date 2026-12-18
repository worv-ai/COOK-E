"""Append-only model call records and explicitly partial usage totals."""

import json
from pathlib import Path
import time
import threading

FIELDS = ("input", "output", "cached_input", "reasoning", "cost_usd")


def usage_values(meta):
    raw = meta.get("raw")
    original = raw.get("usage") if isinstance(raw, dict) else None
    if original is not None:
        detail = original.get("prompt_tokens_details") or original.get("input_tokens_details") or {}
        output_detail = original.get("completion_tokens_details") or original.get("output_tokens_details") or {}
        return dict(
            input=original.get("prompt_tokens", original.get("input_tokens")),
            output=original.get("completion_tokens", original.get("output_tokens")),
            cached_input=detail.get("cached_tokens"),
            reasoning=output_detail.get("reasoning_tokens"),
            cost_usd=original.get("cost"),
        )
    normalized = meta.get("tokens") or meta.get("usage") or {}
    return dict(
        input=normalized.get("input", meta.get("prompt_tokens")),
        output=normalized.get("output", meta.get("new_tokens")),
        cached_input=normalized.get("cached_input", meta.get("cached_tokens")),
        reasoning=normalized.get("reasoning", meta.get("reasoning_tokens")),
        cost_usd=None if meta.get("cost_estimated") else normalized.get("cost_usd", meta.get("cost_usd")),
    )


class RunUsage:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / "calls.jsonl").exists() and (self.out / "calls.jsonl").stat().st_size:
            raise ValueError("Output already contains model calls; choose a new run directory")
        self.rows = []
        self.pending = set()
        self.lock = threading.RLock()
        self.save()

    def write(self, event, actor, call_id, **data):
        with self.lock:
            row = dict(event=event, actor=actor, call_id=call_id, wall_time=time.time(), **data)
            with (self.out / "calls.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            if event == "request":
                self.pending.add((actor, call_id))
            elif event == "response":
                self.pending.discard((actor, call_id))
                self.rows.append(row)
            self.save()

    def response(self, actor, call_id, meta, **data):
        self.write("response", actor, call_id, usage=usage_values(meta), model=meta.get("model"), **data)

    def save(self):
        with self.lock:
            return self._save()

    def _save(self):
        actors = sorted({r["actor"] for r in self.rows} | {"human", "robot"})
        result = {}
        for actor in [*actors, "total"]:
            rows = self.rows if actor == "total" else [r for r in self.rows if r["actor"] == actor]
            counts = {k: sum(r["usage"].get(k) is not None for r in rows) for k in FIELDS}
            known = {k: sum(r["usage"].get(k) or 0 for r in rows) for k in FIELDS}
            pending = sum(actor == "total" or a == actor for a, _ in self.pending)
            totals = {k: known[k] if counts[k] == len(rows) and not pending else None for k in FIELDS}
            inp, cached = totals["input"], totals["cached_input"]
            result[actor] = dict(
                responses=len(rows),
                pending=pending,
                totals=totals,
                known_subtotals=known,
                reported_responses=counts,
                cached_share=cached / inp if inp and cached is not None else None,
            )
        result["notes"] = [
            "Cached input is included in input; reasoning is included in output.",
            "Null means unavailable. Transport failures without usage are not billed as zero.",
            "Responses include format-repair attempts. Provider-internal unreported retries are unknown.",
        ]
        tmp = self.out / "usage.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(self.out / "usage.json")
        return result
