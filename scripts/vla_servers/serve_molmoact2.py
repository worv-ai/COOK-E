"""MolmoAct2-BimanualYAM policy server (local HTTP, npz wire format) for the dual I2RT YAM benchmark robot.

Run with the dedicated venv's interpreter in isolated mode (no script-dir or cwd imports), pointing at a local copy of
the Hugging Face snapshot (downloaded weights are data; only the official remote code in the snapshot is loaded, as
the model card's ``trust_remote_code=True`` path does):

    $VENV/bin/python -I scripts/vla_servers/serve_molmoact2.py --model-dir $SNAP --smoke 5    # model card example
    $VENV/bin/python -I scripts/vla_servers/serve_molmoact2.py --model-dir $SNAP --port 8202  # serve

Inference follows the model card exactly (``model.predict_action(processor=..., images=[top, left, right], task,
state, norm_tag="yam_dual_molmoact2", inference_action_mode="continuous", num_steps=10, normalize_language=True,
enable_cuda_graph=...)``). ``--dtype bfloat16`` wraps the call in ``torch.autocast`` as the card says.

Wire (stdlib only on both sides; no pickle): ``POST /act`` with an ``.npz`` body holding ``top``, ``left``, ``right``
(uint8 H x W x 3 RGB), ``state`` (float32 [14]), ``task`` (uint8 bytes of the UTF-8 instruction) and optionally
``seed`` (int64, 0 <= seed < 2**31: the call's flow-matching noise is drawn on the CPU from it, so the same call gives
the same noise on any device; ``cpu_noise``); the reply is an
``.npz`` with ``actions`` (float32 [30, 14], absolute joint targets in robot scale) and ``infer_s`` (float64 [1]).
``GET /health`` returns JSON (model, dtype, GPU memory). The client is
``cooke/robot/vla_molmoact2.py`` ``MolmoAct2Client``.
"""

from __future__ import annotations

import argparse
import contextlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vla_http import action_handler, policy_memory

NORM_TAG = "yam_dual_molmoact2"
SAMPLE_TASK = "Place cups and plate in dishwasher rack, dispose of food waste, and organize remaining items."
SAMPLE_STATE = [
    -0.06656748056411743,
    0.014686808921396732,
    0.016594186425209045,
    -0.08602273464202881,
    -0.014686808921396732,
    0.13904783129692078,
    0.9922363758087158,
    0.19512474536895752,
    0.010872052982449532,
    0.010872052982449532,
    -0.06771191209554672,
    -0.07305257022380829,
    -0.08945601433515549,
    0.9888537526130676,
]  # fmt: skip  (model card "Sample Input": ai2-cortex/31122025-tablebuss-04, episode 0, frame 0)


@contextlib.contextmanager
def cpu_noise(torch, seed: int):
    """Inside the block, ``torch.randn`` draws from a CPU generator seeded with ``seed`` and moves the result to the
    device asked for: the call's flow-matching noise is the same draw on a GPU and on a CPU."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    original = torch.randn

    def randn(*size, device=None, dtype=None, **kwargs):
        kwargs.pop("generator", None)
        out = original(*size, generator=generator, dtype=dtype, **kwargs)
        return out if device is None else out.to(device)

    torch.randn = randn
    try:
        yield
    finally:
        torch.randn = original


def settable_image_token_ids():
    """Newer transformers (5.10) made ``ProcessorMixin.image_token_ids`` a read-only property; the snapshot's remote
    processor sets it in ``__init__``. Let an instance keep the value it sets (the old behaviour). No-op otherwise."""
    from transformers import ProcessorMixin

    prop = ProcessorMixin.__dict__.get("image_token_ids")
    if not isinstance(prop, property) or prop.fset is not None:
        return

    def get(self):
        return self.__dict__["image_token_ids"] if "image_token_ids" in self.__dict__ else prop.fget(self)

    def set_(self, value):
        self.__dict__["image_token_ids"] = value

    ProcessorMixin.image_token_ids = property(get, set_, doc=prop.__doc__)


class Policy:

    def __init__(self, model_dir: Path, dtype: str, cuda_graph: bool, num_steps: int, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.dtype_name, self.num_steps, self.device = torch, dtype, num_steps, device
        self.cuda_graph = bool(cuda_graph) and device == "cuda"
        self.dtype = dict(float32=torch.float32, bfloat16=torch.bfloat16)[dtype]
        started = time.time()
        settable_image_token_ids()
        self.processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(str(model_dir), trust_remote_code=True, dtype=self.dtype)
            .to(device)
            .eval()
        )
        self.load_s = time.time() - started
        self.lock = threading.Lock()
        self.calls = 0

    def act(self, images, task: str, state, seed: int | None = None):
        import numpy as np

        torch = self.torch
        with self.lock:
            self.sync()
            started = time.perf_counter()
            kwargs = dict(
                processor=self.processor,
                images=list(images),
                task=task,
                state=np.asarray(state, np.float32),
                norm_tag=NORM_TAG,
                inference_action_mode="continuous",
                enable_depth_reasoning=False,
                num_steps=self.num_steps,
                normalize_language=True,
                enable_cuda_graph=self.cuda_graph,
            )
            noise = cpu_noise(torch, seed) if seed is not None else contextlib.nullcontext()
            with torch.inference_mode(), noise:
                if self.dtype_name == "bfloat16":
                    with torch.autocast(self.device, dtype=torch.bfloat16):
                        out = self.model.predict_action(**kwargs)
                else:
                    out = self.model.predict_action(**kwargs)
            self.sync()
            elapsed = time.perf_counter() - started
            self.calls += 1
        actions = out.actions
        if hasattr(actions, "detach"):
            actions = actions.detach().float().cpu().numpy()
        actions = np.asarray(actions, np.float32)
        if actions.ndim == 3:
            actions = actions[0]
        return actions, elapsed

    def sync(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def memory(self) -> dict:
        return policy_memory(self.torch, self.device)


def smoke(policy: Policy, model_dir: Path, n: int, out_json: Path | None) -> dict:
    """The model card example (its three sample images, task and state), ``n`` timed calls after three warm-ups."""
    import numpy as np
    from PIL import Image

    images = [Image.open(model_dir / "assets" / f"sample_{c}_rgb.png").convert("RGB") for c in ("top", "left", "right")]
    state = np.asarray(SAMPLE_STATE, np.float32)
    for _ in range(3):
        policy.act(images, SAMPLE_TASK, state)
    times, actions = [], None
    for _ in range(n):
        actions, dt = policy.act(images, SAMPLE_TASK, state)
        times.append(dt)
    report = dict(
        dtype=policy.dtype_name,
        cuda_graph=policy.cuda_graph,
        load_s=round(policy.load_s, 1),
        image_sizes=[im.size for im in images],
        actions_shape=list(actions.shape),
        first_action=actions[0].round(4).tolist(),
        last_action=actions[-1].round(4).tolist(),
        state=state.round(4).tolist(),
        max_abs_first_minus_state=float(np.max(np.abs(actions[0] - state))),
        infer_s=dict(mean=float(np.mean(times)), min=float(np.min(times)), max=float(np.max(times)), n=n),
        memory=policy.memory(),
    )
    print(json.dumps(report, indent=1), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=1))
    return report


def serve(policy: Policy, host: str, port: int, model_dir: Path) -> None:
    def health():
        return dict(status="ok", model=str(model_dir), dtype=policy.dtype_name, calls=policy.calls,
                    norm_tag=NORM_TAG, **policy.memory())

    server = ThreadingHTTPServer((host, port), action_handler(policy, health))
    print(f"MolmoAct2 server on http://{host}:{port}/act ({policy.dtype_name}, load {policy.load_s:.0f} s)", flush=True)
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True, help="local snapshot of allenai/MolmoAct2-BimanualYAM")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--no-cuda-graph", dest="cuda_graph", action="store_false")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu: no CUDA graph, slow")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8202)
    parser.add_argument("--smoke", type=int, default=0, help="run the model card example N timed times")
    parser.add_argument("--smoke-json", type=Path)
    parser.add_argument("--serve", action="store_true", help="serve after --smoke (else --smoke exits)")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    policy = Policy(args.model_dir, args.dtype, args.cuda_graph, args.num_steps, args.device)
    if args.smoke:
        smoke(policy, args.model_dir, args.smoke, args.smoke_json)
        if not args.serve:
            return
    serve(policy, args.host, args.port, args.model_dir)


if __name__ == "__main__":
    main()
