"""Free stand-in servers for tests of the submission kit (no model, no GPU, no network beyond this machine).

One local HTTP server answers three wires:

- ``GET /health``, ``POST /act``: a VLA that holds still. The reply's ``actions`` are the observed joint state
  repeated (30 steps), so the arms keep their pose; ``/health`` names the VLA ``profile`` it stands in for.
- ``POST <base>/chat/completions`` with ``tools``: an agent. It answers with exactly one call of the requested tool,
  with the smallest arguments its JSON schema allows (for the act tool: every target null, i.e. hold still).
- ``POST <base>/chat/completions`` with ``response_format.json_schema``: the person. It answers with the smallest
  instance of the requested schema (enumerations take their first value).

Run it with ``python scripts/run/cooke_submission.py mock-server --port 8302``; robots/demo-vla and
robots/demo-agent point at it, and ``HRC_PERSON_URL=http://127.0.0.1:8302/api/v1`` sends the person there.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import time

MAX_BODY = 64 << 20
STATE_DIM, CHUNK = 14, 30


def instance(schema, name: str = ""):
    """The smallest value of a JSON schema (the subset our tools use: type, enum, const, properties, required,
    items, minItems, minimum, maxLength, anyOf/oneOf)."""
    if not isinstance(schema, dict):
        return None
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    for key in ("anyOf", "oneOf"):
        if schema.get(key):
            nullable = [s for s in schema[key] if isinstance(s, dict) and s.get("type") == "null"]
            return None if nullable else instance(schema[key][0], name)
    kind = schema.get("type", "object" if "properties" in schema else "string")
    kinds = kind if isinstance(kind, list) else [kind]
    if "null" in kinds:
        return None
    kind = kinds[0]
    if kind == "object":
        props = schema.get("properties") or {}
        keys = list(props) if schema.get("additionalProperties") is False else schema.get("required", list(props))
        return {k: instance(props.get(k, {}), k) for k in keys}
    if kind == "array":
        return [instance(schema.get("items", {}), name) for _ in range(int(schema.get("minItems", 0)))]
    if kind in ("number", "integer"):
        low = schema.get("minimum", schema.get("exclusiveMinimum", 0))
        return int(low) if kind == "integer" else float(low)
    if kind == "boolean":
        return False
    text = f"stand-in {name}".strip() if name in ("note", "reason", "why", "thought") else "stand-in"
    return text[: int(schema.get("maxLength", len(text)))]


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = {"act": 0, "agent": 0, "person": 0, "health": 0, "rejected": 0}

    def add(self, key: str) -> None:
        with self.lock:
            self.counts[key] += 1


def make_handler(profile: str, stats: Stats, move: bool = False):
    """``move``: the VLA answers with small random joint offsets from the state (an unseeded draw, different on every
    call), so the robot moves and a rollout depends on every answer (tests of the replay)."""
    import numpy as np

    rng = np.random.default_rng()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, doc) -> None:
            self._send(code, json.dumps(doc).encode())

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", "/act"):
                stats.add("health")
                self._json(200, dict(status="ok", backend=profile, model="cooke-mock-hold-still", calls=stats.counts))
            else:
                self._json(404, {})

        def _body(self) -> bytes | None:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                stats.add("rejected")
                self._json(413, dict(error=dict(message="body missing or too large")))
                return None
            return self.rfile.read(length)

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            body = self._body()
            if body is None:
                return
            try:
                if path == "/act":
                    self._act(body)
                elif path.endswith("/chat/completions"):
                    self._chat(json.loads(body))
                else:
                    self._json(404, {})
            except Exception as error:
                stats.add("rejected")
                self._json(400, dict(error=dict(message=f"{type(error).__name__}: {error}")))

        def _act(self, body: bytes) -> None:
            started = time.perf_counter()
            with np.load(io.BytesIO(body), allow_pickle=False) as z:
                images = [np.asarray(z[c]) for c in ("top", "left", "right")]
                state = np.asarray(z["state"], np.float32).reshape(-1)
                bytes(np.asarray(z["task"], np.uint8)).decode("utf-8")
            if state.shape != (STATE_DIM,) or any(
                im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8 for im in images
            ):
                raise ValueError("bad observation")
            actions = np.tile(state, (CHUNK, 1)).astype(np.float32)
            if move:
                actions += np.cumsum(rng.uniform(-0.004, 0.004, actions.shape), axis=0).astype(np.float32)
                actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0.0, 1.0)
            buffer = io.BytesIO()
            np.savez(buffer, actions=actions, infer_s=np.array([time.perf_counter() - started]))
            stats.add("act")
            self._send(200, buffer.getvalue(), "application/octet-stream")

        def _chat(self, request: dict) -> None:
            reply = dict(
                id=f"mock-{time.time_ns()}",
                model=request.get("model"),
                provider="cooke-mock",
                usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, cost=0.0),
            )
            tools = request.get("tools") or []
            if tools:
                choice = request.get("tool_choice")
                wanted = (choice.get("function") or {}).get("name") if isinstance(choice, dict) else None
                tool = next((t for t in tools if (t.get("function") or t).get("name") == wanted), tools[0])
                function = tool.get("function") or tool
                arguments = instance(function.get("parameters") or {})
                if isinstance(arguments, dict) and "tool" in arguments:
                    arguments["tool"] = "move_eef" if "move_eef" in arguments else arguments["tool"]
                message = dict(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        dict(
                            id=f"call_{time.time_ns()}",
                            type="function",
                            function=dict(name=function.get("name"), arguments=json.dumps(arguments)),
                        )
                    ],
                )
                reply["choices"] = [dict(index=0, message=message, finish_reason="tool_calls")]
                stats.add("agent")
            else:
                schema = ((request.get("response_format") or {}).get("json_schema") or {}).get("schema") or {}
                content = json.dumps(instance(schema))
                reply["choices"] = [
                    dict(index=0, message=dict(role="assistant", content=content), finish_reason="stop")
                ]
                stats.add("person")
            self._json(200, reply)

    return Handler


def serve(port: int, profile: str = "molmoact2", host: str = "127.0.0.1", ready=None, move: bool = False) -> None:
    """Serve until interrupted. ``ready``: a threading.Event set once listening (tests). ``move``: see
    :func:`make_handler`."""
    stats = Stats()
    server = ThreadingHTTPServer((host, port), make_handler(profile, stats, move))
    print(
        f"COOK-E mock server on http://{host}:{server.server_address[1]} (VLA /act as {profile}; "
        "agent and person at /api/v1/chat/completions)",
        flush=True,
    )
    if ready is not None:
        ready.port = server.server_address[1]
        ready.set()
    try:
        server.serve_forever()
    finally:
        server.server_close()
