"""Wall-clock budget checks whose outcome can change an episode, recorded so that a replay takes the same branches.

A few places decide by the wall clock: a planner's time budget (motion_path, the person's recovery planning, Fruit's
plan deadline, S'mores' preview budget) and an episode's wall-clock cap. :func:`expired` makes each such decision:

- normally it returns ``elapsed >= budget`` (``strict``: ``>``), exactly the comparison the call site made before;
- with ``COOKE_WALL_EVENTS=<file>``, every check that returns True is appended to that file as one JSON line
  ``{"proc", "name", "thread", "index"}`` (``proc``: the script's file name; ``index``: the number of earlier checks
  of that name on that thread);
- with ``COOKE_WALL_REPLAY=<file>`` (a file written as above), the wall clock is ignored: a check returns True exactly
  when the same (proc, name, thread, index) returned True in the recording.

Thread names are those of :mod:`threading` (the main thread and the executors' workers keep their names from run to
run). Without either variable nothing is written and nothing else changes.
"""

from __future__ import annotations

import json
import os
import sys
import threading

RECORD = "COOKE_WALL_EVENTS"
REPLAY = "COOKE_WALL_REPLAY"

_lock = threading.Lock()
_counts: dict = {}
_replay: set | None = None


def _replayed() -> set | None:
    global _replay
    path = os.environ.get(REPLAY)
    if not path:
        return None
    if _replay is None:
        fired = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        fired.add((row.get("proc", ""), row["name"], row["thread"], int(row["index"])))
        _replay = fired
    return _replay


def _process() -> str:
    return os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "python"


def expired(name: str, elapsed: float, budget: float, strict: bool = False) -> bool:
    """Whether the wall-clock budget ``budget`` of the check ``name`` is used up at ``elapsed``: ``elapsed >= budget``
    (``strict``: ``elapsed > budget``). Both may also be clock readings (now, deadline)."""
    record, replay = os.environ.get(RECORD), _replayed()
    if record is None and replay is None:
        return elapsed > budget if strict else elapsed >= budget
    thread, proc = threading.current_thread().name, _process()
    with _lock:
        index = _counts.get((name, thread), 0)
        _counts[(name, thread)] = index + 1
    if replay is not None:
        return (proc, name, thread, index) in replay
    fired = elapsed > budget if strict else elapsed >= budget
    if fired:
        line = json.dumps(dict(proc=proc, name=name, thread=thread, index=index), sort_keys=True)
        with _lock, open(record, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    return fired


def reset() -> None:
    """Forget the counts and the loaded recording (tests)."""
    global _replay
    with _lock:
        _counts.clear()
        _replay = None
