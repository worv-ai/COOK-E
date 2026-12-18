"""Answer an episode's model calls from a recorded rollout instead of the models (a replay of that rollout).

With ``COOKE_REPLAY_FROM=<recorded rollout folder>`` and ``COOKE_REPLAY_HERE=<this run's rollout folder>`` (set per
rollout by ``campaign_run.py`` from ``COOKE_REPLAY_ROOT``), :func:`source` returns a :class:`Source`; without them it
returns None and nothing changes. The runner then asks the source instead of calling a model:

- robot agent: :meth:`Source.decision` gives the recorded ``(args, meta)`` and thinking time of the call with the
  same issue number (model_robot); a call whose answer was never applied in the recording gets an empty answer;
- VLA: :meth:`Source.vla_call` gives the recorded unrounded action chunk, inference time and thinking time
  (model_robot_vla); the request the replay built is compared with the recorded ``request_sha256`` and, with
  ``COOKE_REPLAY_SAVE_REQUESTS=1``, saved to ``<here>/vla_requests/<issue>.npz`` when it matches;
- person: :meth:`Source.person` gives the recorded raw reply of the same decision folder (human/human_policy);
  :meth:`Source.person_call` first sends the request through the person's own chat client, whose request is
  compared with the recorded one (a ``chat_request`` event) and answered from the recording; the reply used stays the
  recorded raw reply (its recorded thinking time included), its text compared with the client's (``person_reply``);
- chat clients (the person's and a planner's OpenRouterChat): :meth:`Source.chat` gives the recorded reply of the
  same client and request number from the rollout's ``chat_calls.jsonl`` (written with ``COOKE_CHAT_LOG``);
- wall-clock budgets: ``campaign_run.py`` points ``COOKE_WALL_REPLAY`` at the rollout's ``wall_events.jsonl``
  (wall_clock).

Recorded traces are found by their path below ``model_policy/`` (``layout_<n>/trace.jsonl``). Nothing here calls a
network or runs anything from the recording; the files are read as JSON and npz (no pickle).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import threading
import time

FROM, HERE, SAVE = "COOKE_REPLAY_FROM", "COOKE_REPLAY_HERE", "COOKE_REPLAY_SAVE_REQUESTS"
CHAT_LOG = "COOKE_CHAT_LOG"
CHAT_FILE = "chat_calls.jsonl"

_lock = threading.Lock()
_source = None


class ReplayMissing(RuntimeError):
    """The recording has no answer for a call the replay made."""


def source():
    """The process's :class:`Source`, or None when no replay is set up."""
    global _source
    if not os.environ.get(FROM):
        return None
    with _lock:
        if _source is None:
            _source = Source(Path(os.environ[FROM]), Path(os.environ.get(HERE) or "."))
        return _source


def rollout_env(env: dict, out: Path, seed) -> None:
    """Add to a rollout's environment ``env`` (its folder ``out``, its seed): with ``COOKE_RECORD=1`` the record files
    of the wall-clock budget outcomes and the chat replies in ``out``; with ``COOKE_REPLAY_ROOT=<recorded campaign>``
    the replay of that campaign's ``seed-<seed>`` folder."""
    if env.get("COOKE_RECORD") == "1":
        env.update(COOKE_WALL_EVENTS=str(Path(out) / "wall_events.jsonl"), COOKE_CHAT_LOG=str(Path(out) / CHAT_FILE))
    if env.get("COOKE_REPLAY_ROOT"):
        recorded = Path(env["COOKE_REPLAY_ROOT"]) / f"seed-{seed}"
        env.update(COOKE_REPLAY_FROM=str(recorded), COOKE_REPLAY_HERE=str(out))
        env["COOKE_WALL_REPLAY"] = str(recorded / "wall_events.jsonl")


_chat_ids = itertools.count()


def next_chat_id() -> str:
    """The creation number of a chat client in this process, with the process's script name (the same in a
    replay)."""
    return f"{process_name()}#{next(_chat_ids)}"


def process_name() -> str:
    """The running script's file name: tells apart the processes of one rollout that write the same record file."""
    return os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "python"


SESSION_FIELDS = ("prompt_cache_key", "session_id")


def body_digest(body) -> str:
    """The sha256 of a chat request, without its per-process session id (``SESSION_FIELDS``)."""
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k not in SESSION_FIELDS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def mark_person(client) -> None:
    """Mark the person's chat client (``client.chat``, an OpenRouterChat): its recorded rows say ``actor: person``."""
    from cooke.agents.openrouter_chat import OpenRouterChat

    chat = getattr(client, "chat", None)
    if isinstance(chat, OpenRouterChat):
        chat.record_actor = "person"


def record_chat(chat: str, n: int, body, payload=None, error: BaseException | None = None, actor=None,
                skip_provider=None) -> None:
    """With ``COOKE_CHAT_LOG`` set: one line per chat request (chat client number, request number, the request's
    sha256, the reply payload or the error with the provider the next request skips, the time; ``actor: person``
    for the person's requests)."""
    path = os.environ.get(CHAT_LOG)
    if not path:
        return
    row = dict(chat=chat, n=n, body_sha256=body_digest(body), utc=time.time())
    if actor:
        row["actor"] = actor
    if error is not None:
        row["error"] = dict(
            type=type(error).__name__,
            message=str(error)[:2000],
            status_code=getattr(error, "status_code", None),
            code=getattr(error, "code", None),
        )
        if skip_provider:
            row["error"]["skip_provider"] = skip_provider
    else:
        row["payload"] = payload
    with _lock, open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def _layout_key(path: Path) -> str:
    parts = Path(path).parts
    if "model_policy" in parts:
        return "/".join(parts[parts.index("model_policy") + 1 : -1])
    return Path(path).parent.name


class Source:
    def __init__(self, recorded: Path, here: Path):
        self.recorded, self.here = Path(recorded), Path(here)
        self._rows: dict = {}

    def _trace(self, log_dir: Path) -> dict:
        """{(kind, issue): row} of the recorded trace that matches this run's ``log_dir``."""
        key = _layout_key(Path(log_dir) / "trace.jsonl")
        with _lock:
            if key not in self._rows:
                rows = {}
                hits = [p for p in sorted(self.recorded.rglob("trace.jsonl")) if _layout_key(p) == key]
                if len(hits) > 1:
                    raise ReplayMissing(f"more than one recorded trace for model_policy/{key}")
                for path in hits:
                    with open(path, encoding="utf-8") as stream:
                        for line in stream:
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            if row.get("kind") in ("decision", "vla_call") and "issue" in row:
                                rows[(row["kind"], int(row["issue"]))] = row
                            elif row.get("kind") == "decision" and (row.get("args") or {}).get("tool") == "instruct_vla":
                                raise ReplayMissing(f"{path}: planner decision lacks its request issue number")
                self._rows[key] = rows
            return self._rows[key]

    def decision(self, log_dir: Path, issue: int) -> tuple[tuple, float]:
        """((args, meta), thinking time) of the robot agent's call ``issue``."""
        row = self._trace(log_dir).get(("decision", int(issue)))
        self.event(dict(kind="decision", issue=int(issue), match=row is not None))
        if row is None:
            return (None, dict(error="replay: no recorded answer (dropped in the recording)")), 0.0
        latency = row.get("latency_exact", row.get("latency_s"))
        return (row.get("args"), row.get("meta") or {}), float(latency or 0.0)

    def vla_seed(self, log_dir: Path, issue: int) -> int | None:
        """The recorded noise seed of the VLA call ``issue`` (None when the recording has no such call)."""
        row = self._trace(log_dir).get(("vla_call", int(issue)))
        return int(row["seed"]) if row is not None and isinstance(row.get("seed"), int) else None

    def vla_call(self, log_dir: Path, issue: int, arrays: dict | None = None):
        """(actions or None, meta, thinking time) of the VLA call ``issue``; ``arrays``: the request the replay built."""
        import numpy as np

        from cooke.robot import vla_molmoact2 as vm

        row = self._trace(log_dir).get(("vla_call", int(issue)))
        if arrays is not None:
            digest = vm.request_digest(arrays)
            match = row is not None and row.get("request_sha256") == digest
            self.event(dict(kind="vla_request", issue=int(issue), match=bool(match), sha256=digest))
            if match and os.environ.get(SAVE) == "1":
                folder = self.here / "vla_requests"
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder / f"{int(issue):05d}.npz", **arrays)
        if row is None:
            return None, dict(error="replay: no recorded answer (dropped in the recording)"), 0.0
        latency = float(row.get("latency_exact", row.get("latency_s")) or 0.0)
        if "actions" not in row:
            return None, dict(error=row.get("error") or "replay: recorded call failed"), latency
        meta = {k: row[k] for k in ("infer_s", "wall_s") if k in row}
        return np.asarray(row["actions"], np.float32), meta, latency

    def chat(self, chat: str, n: int, body) -> dict:
        """The recorded reply of chat client ``chat``'s request ``n`` (or its recorded error, raised again)."""
        with _lock:
            if not hasattr(self, "_chats"):
                rows = {}
                for path in sorted(self.recorded.rglob(CHAT_FILE)):
                    with open(path, encoding="utf-8") as stream:
                        for line in stream:
                            if line.strip():
                                row = json.loads(line)
                                rows[(str(row["chat"]), int(row["n"]))] = row
                self._chats = rows
        row = self._chats.get((str(chat), int(n)))
        if row is None:
            raise ReplayMissing(f"no recorded reply for chat {chat} request {n}")
        same = row.get("body_sha256") == body_digest(body)
        self.event(dict(kind="chat_request", chat=str(chat), n=int(n), match=same))
        if "error" in row:
            from cooke.agents import openrouter_chat as oc

            error = row["error"]
            cls = getattr(oc, str(error.get("type")), None)
            cls = cls if isinstance(cls, type) and issubclass(cls, Exception) else RuntimeError
            try:
                exc = cls(error.get("message"), status_code=error.get("status_code"), code=error.get("code"))
            except TypeError:
                exc = cls(error.get("message"))
            exc.skip_provider = error.get("skip_provider")
            raise exc
        return row["payload"]

    def person(self, folder: Path, attempt: int) -> dict:
        """The recorded raw reply of the person's decision folder ``folder`` (attempt 0, or 1 for the repair)."""
        name = "raw_response.json" if attempt == 0 else "raw_response.repair.json"
        path = self._recorded_file(folder, name)
        if path is None:
            raise ReplayMissing(f"no recorded person reply for {Path(folder).parts[-2:]} ({name})")
        return json.loads(path.read_text(encoding="utf-8"))

    def _recorded_file(self, folder: Path, name: str) -> Path | None:
        """The recorded file ``name`` of this run's decision folder ``folder`` (None if the recording has none)."""
        folder = Path(folder)
        try:
            path = self.recorded / folder.resolve().relative_to(self.here.resolve()) / name
        except ValueError:
            path = None
        if path is None or not path.is_file():
            hits = [p for p in self.recorded.rglob(name) if p.parent.parts[-2:] == folder.parts[-2:]]
            path = hits[0] if len(hits) == 1 else None
        return path

    def person_latency(self, folder: Path, measured: float) -> float:
        """The person's recorded ``latency_s`` of decision folder ``folder`` (its response.json). It is a wall time,
        which a replay cannot repeat, and a task may show it back to the person (S'mores' command history), so the
        replay uses the recorded one. ``measured`` when the recording holds none."""
        path = self._recorded_file(folder, "response.json")
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("latency_s") if path is not None else None
        except (OSError, ValueError, AttributeError):
            value = None
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else measured

    def person_call(self, client, body, folder: Path, attempt: int) -> dict:
        """The person's reply in a replay: the recorded raw reply of the decision folder (:meth:`person`), after the
        person's request ``body`` was built again through its chat client (``client.chat``, an OpenRouterChat). The
        client's request is compared with the recorded digest and answered from ``chat_calls.jsonl`` (:meth:`chat`);
        a recorded failure is raised again, as in the recording. The client's reply text is compared with the raw
        reply's (a ``person_reply`` event). A person without a chat client (the scripted stand-in) sends nothing.
        A request the recording does not hold is a mismatch."""
        from cooke.agents.openrouter_chat import OpenRouterChat

        chat, reply = getattr(client, "chat", None), None
        if isinstance(chat, OpenRouterChat):
            try:
                reply = client(body)
            except ReplayMissing as exc:
                self.event(dict(kind="chat_request", chat=str(chat._chat_id), match=False, error=str(exc)[:200]))
                self.event(dict(kind="person_reply", match=False))
        raw = self.person(folder, attempt)
        if reply is not None:
            same = isinstance(reply, dict) and isinstance(raw, dict) and reply.get("answer_text") == raw.get("answer_text")
            self.event(dict(kind="person_reply", match=bool(same)))
        return raw

    def event(self, event: dict) -> None:
        """Append ``event`` to ``<here>/replay_events.jsonl`` (what the replay compared on the way)."""
        self.here.mkdir(parents=True, exist_ok=True)
        with _lock, open(self.here / "replay_events.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
