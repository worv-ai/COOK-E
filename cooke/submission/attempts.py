"""The attempt list of a submission: every rollout gets an attempt id before it starts, in one hash-chained ledger.

``attempts.jsonl`` holds one JSON object per line, appended in order and never rewritten:

- ``reserve`` (before the rollout's campaign starts): ``seq`` (1, 2, ... with no gap), ``attempt_id``
  (``a<seq:04d>.<24 hex>``, a random token as verify_refs' run tokens), ``task``, ``mode``, ``rollout``, ``seed``,
  ``campaign`` (the folder under ``runs/`` the rollout writes to), ``utc``;
- ``finish`` (after the campaign ended): ``attempt_id``, ``exit_code``, ``status`` (``complete``: the episode wrote
  episode.json and its physics did not fail; ``invalid``: its physics failed; ``incomplete``: no episode record),
  ``utc``.

Each line carries ``prev``, the sha256 of the previous line's bytes (64 zeros for the first), so a removed, reordered
or edited line breaks the chain. An attempt reserved without a ``finish`` line was aborted (the run was killed).

The counting rule is fixed: "first finished counts" (``common.RETRY_RULE``, ``first-complete``; named by
configs/benchmark/submission.yaml ``retry_rule``). For each task, mode and rollout the first attempt whose status is
``complete`` counts, even when its task failed; earlier ``incomplete``, ``invalid`` or aborted attempts are kept and
reported; an attempt after a complete one is refused.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading

from cooke.submission.common import sha256_bytes, utc_now

LEDGER = "attempts.jsonl"
GENESIS = "0" * 64
ATTEMPT_ID = re.compile(r"^a(\d{4,})\.([0-9a-f]{24})$")
CAMPAIGN_ID = re.compile(r"^c(\d{4,})-[a-z0-9-]+\.[0-9a-f]{12}$")
STATUSES = ("complete", "invalid", "incomplete")
RESERVE_KEYS = {"event", "seq", "attempt_id", "task", "mode", "rollout", "seed", "campaign", "utc", "prev"}
FINISH_KEYS = {"event", "attempt_id", "exit_code", "status", "utc", "prev"}


def run_folder(top, attempt: dict):
    """``<top>/runs/<campaign>/seed-<seed>`` of an attempt named in a bundle's manifest, or None when the manifest's
    campaign is not a campaign id, the seed is not an integer or the folder would lie outside the bundle."""
    from pathlib import Path

    campaign, seed = attempt.get("campaign"), attempt.get("seed")
    if not isinstance(campaign, str) or not CAMPAIGN_ID.fullmatch(campaign) or type(seed) is not int:
        return None
    root = Path(top).resolve()
    folder = (root / "runs" / campaign / f"seed-{seed}").resolve()
    return folder if folder.is_relative_to(root) else None


class LedgerError(ValueError):
    pass


def token(nbytes: int) -> str:
    return os.urandom(nbytes).hex()


class Ledger:
    """Append-only writer of ``attempts.jsonl`` (thread-safe; each line is flushed and synced before it counts)."""

    def __init__(self, folder: Path):
        self.path = Path(folder) / LEDGER
        self.lock = threading.Lock()
        lines = read_lines(self.path) if self.path.exists() else []
        self.events = verify_chain(lines)
        self.prev = sha256_bytes(lines[-1]) if lines else GENESIS
        self.seq = max((e["seq"] for e in self.events if e["event"] == "reserve"), default=0)

    def _append(self, event: dict) -> dict:
        event["prev"] = self.prev
        line = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        with open(self.path, "ab") as stream:
            stream.write(line + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.prev = sha256_bytes(line)
        self.events.append(event)
        return event

    def reserve(self, task: str, mode: str, rollout: int, seed: int, campaign: str) -> dict:
        with self.lock:
            self.seq += 1
            return self._append(
                dict(
                    event="reserve",
                    seq=self.seq,
                    attempt_id=f"a{self.seq:04d}.{token(12)}",
                    task=task,
                    mode=mode,
                    rollout=int(rollout),
                    seed=int(seed),
                    campaign=campaign,
                    utc=utc_now(),
                )
            )

    def finish(self, attempt_id: str, exit_code: int | None, status: str) -> dict:
        if status not in STATUSES:
            raise LedgerError(f"status must be one of {STATUSES}")
        with self.lock:
            return self._append(
                dict(event="finish", attempt_id=attempt_id, exit_code=exit_code, status=status, utc=utc_now())
            )


def read_lines(path: Path, limit: int = 64 << 20) -> list[bytes]:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise LedgerError(f"{path.name}: a regular file of at most {limit} bytes")
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise LedgerError(f"{path.name}: the last line is cut off")
    return [line for line in data.split(b"\n")[:-1]] if data else []


def verify_chain(lines: list[bytes]) -> list[dict]:
    """The ledger's events, checked: the hash chain, the fields and types, contiguous reserve numbers from 1, unique
    attempt ids, and at most one finish per attempt (after its reserve). Raises LedgerError on the first problem."""
    prev, events, ids, finished, seq = GENESIS, [], set(), set(), 0
    for n, line in enumerate(lines, 1):
        try:
            event = json.loads(line)
        except ValueError:
            raise LedgerError(f"line {n}: not JSON") from None
        if not isinstance(event, dict) or event.get("prev") != prev:
            raise LedgerError(f"line {n}: the hash chain is broken (a line was removed, reordered or edited)")
        if line != json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False).encode():
            raise LedgerError(f"line {n}: not in the ledger's canonical form")
        prev = sha256_bytes(line)
        kind = event.get("event")
        if kind == "reserve":
            if set(event) != RESERVE_KEYS:
                raise LedgerError(f"line {n}: a reserve has exactly {sorted(RESERVE_KEYS)}")
            m = ATTEMPT_ID.match(str(event["attempt_id"]))
            if type(event["seq"]) is not int or event["seq"] != seq + 1 or not m or int(m.group(1)) != event["seq"]:
                raise LedgerError(f"line {n}: attempt numbers must run 1, 2, 3 ... with no gap (got {event['seq']})")
            if event["attempt_id"] in ids:
                raise LedgerError(f"line {n}: attempt {event['attempt_id']} reserved twice")
            if not (
                isinstance(event["task"], str)
                and isinstance(event["mode"], str)
                and type(event["rollout"]) is int
                and type(event["seed"]) is int
                and isinstance(event["campaign"], str)
                and CAMPAIGN_ID.fullmatch(event["campaign"])
            ):
                raise LedgerError(f"line {n}: bad reserve fields")
            seq = event["seq"]
            ids.add(event["attempt_id"])
        elif kind == "finish":
            if set(event) != FINISH_KEYS or event["status"] not in STATUSES or (event["exit_code"] is not None and type(event["exit_code"]) is not int):
                raise LedgerError(f"line {n}: a finish has exactly {sorted(FINISH_KEYS)} and a known status")
            if event["attempt_id"] not in ids:
                raise LedgerError(f"line {n}: finish of an attempt that was never reserved")
            if event["attempt_id"] in finished:
                raise LedgerError(f"line {n}: attempt {event['attempt_id']} finished twice")
            finished.add(event["attempt_id"])
        else:
            raise LedgerError(f"line {n}: unknown event {kind!r}")
        events.append(event)
    return events


def attempts(events: list[dict]) -> list[dict]:
    """One row per reserved attempt, in order: its reserve fields plus ``status`` (``aborted`` without a finish) and
    ``exit_code``."""
    finish = {e["attempt_id"]: e for e in events if e["event"] == "finish"}
    out = []
    for e in events:
        if e["event"] != "reserve":
            continue
        f = finish.get(e["attempt_id"])
        out.append(
            dict(
                {k: e[k] for k in ("seq", "attempt_id", "task", "mode", "rollout", "seed", "campaign")},
                status=f["status"] if f else "aborted",
                exit_code=f["exit_code"] if f else None,
                started_utc=e["utc"],
                ended_utc=f["utc"] if f else None,
            )
        )
    return out


def counted(rows: list[dict], plan: list[tuple[str, str, int, int]]) -> tuple[dict, list[str]]:
    """({(task, mode, rollout): counted attempt row or None}, problems) under the fixed rule: first finished counts.

    ``plan``: the (task, mode, rollout, seed) cells the bundle must cover. Problems: an attempt outside the plan, an
    attempt whose seed is not its rollout's seed, an attempt after a complete one, a cell with no attempt, and a cell
    whose attempts were all incomplete or aborted (its value is missing)."""
    seeds = {(t, m, r): s for t, m, r, s in plan}
    problems, chosen, by_cell = [], {}, {}
    for row in rows:
        cell = (row["task"], row["mode"], row["rollout"])
        if cell not in seeds:
            problems.append(f"{row['attempt_id']}: {cell} is not a condition of the protocol")
            continue
        if row["seed"] != seeds[cell]:
            problems.append(
                f"{row['attempt_id']}: seed {row['seed']}, but rollout {cell[2]} of {cell[0]} is seed " f"{seeds[cell]}"
            )
        by_cell.setdefault(cell, []).append(row)
    for cell in seeds:
        rows_here = by_cell.get(cell, [])
        if not rows_here:
            problems.append(f"{cell}: no attempt (a gap in the protocol)")
            chosen[cell] = None
            continue
        done = [i for i, r in enumerate(rows_here) if r["status"] == "complete"]
        if done and done[0] != len(rows_here) - 1:
            later = ", ".join(r["attempt_id"] for r in rows_here[done[0] + 1 :])
            problems.append(f"{cell}: attempt(s) {later} after the complete attempt {rows_here[done[0]]['attempt_id']}")
        chosen[cell] = rows_here[done[0]] if done else None
        if not done:
            problems.append(f"{cell}: no complete attempt ({', '.join(r['status'] for r in rows_here)})")
    return chosen, problems
