"""NPZ transport and process telemetry shared by the two policy servers."""

from http.server import BaseHTTPRequestHandler
import io
import json


def policy_memory(torch, device) -> dict:
    if device != "cuda":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        return dict(device="cpu", threads=torch.get_num_threads(), peak_rss_gib=round(peak, 2))
    return dict(
        allocated_gib=round(torch.cuda.memory_allocated() / 2**30, 2),
        reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 2),
        peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        device=torch.cuda.get_device_name(0),
    )


def action_handler(policy, health):
    import numpy as np

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", "/act"):
                info = health()
                self._send(200, json.dumps(info).encode(), "application/json")
            else:
                self._send(404, b"{}", "application/json")

        def do_POST(self):
            if self.path.rstrip("/") != "/act":
                self._send(404, b"{}", "application/json")
                return
            try:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                with np.load(io.BytesIO(body), allow_pickle=False) as z:
                    images = [np.ascontiguousarray(z[c], np.uint8) for c in ("top", "left", "right")]
                    state = np.asarray(z["state"], np.float32).reshape(-1)
                    task = bytes(np.asarray(z["task"], np.uint8)).decode("utf-8")
                    seed = int(np.asarray(z["seed"]).reshape(())) if "seed" in z.files else None
                if state.shape != (14,) or any(im.ndim != 3 or im.shape[2] != 3 for im in images):
                    raise ValueError(f"bad observation: state {state.shape}, images {[im.shape for im in images]}")
                actions, elapsed = policy.act(images, task, state, seed)
                buffer = io.BytesIO()
                np.savez(buffer, actions=actions, infer_s=np.array([elapsed]))
                self._send(200, buffer.getvalue(), "application/octet-stream")
                print(f"act {policy.calls}: {elapsed * 1000:.0f} ms, task {task[:60]!r}", flush=True)
            except Exception as exc:
                self._send(500, json.dumps(dict(error=f"{type(exc).__name__}: {exc}")).encode(), "application/json")

    return Handler
