"""π0.5-MolmoAct2-YAM policy server (local HTTP, the SAME npz wire as serve_molmoact2.py) for the dual I2RT YAM robot.

Checkpoint: ``helen9975/pi05-molmoact-yam`` rev ``6b50a13`` (main, 200k steps; Apache-2.0): LeRobot π0.5 fully
fine-tuned from ``lerobot/pi05_base`` on ``allenai/MolmoAct2-BimanualYAM-Dataset``, the data of MolmoAct2-BimanualYAM.
Run with the dedicated LeRobot venv's interpreter in isolated mode, a private ``HF_HOME`` and ``HF_HUB_OFFLINE=1``
(nothing is fetched; the gated PaliGemma tokenizer is a local folder downloaded once with the user's token):

    $VENV/bin/python -I scripts/vla_servers/serve_pi05.py --model-dir $SNAP --tokenizer-dir $TOK --smoke 20
    $VENV/bin/python -I scripts/vla_servers/serve_pi05.py --model-dir $SNAP --tokenizer-dir $TOK --port 8202

Inference is the checkpoint's own LeRobot path (model card): ``PI05Policy.from_pretrained`` +
``make_pre_post_processors(pretrained_path=...)`` (the saved pipelines: quantile normaliser of the state, π0.5 state
discretisation into the prompt ``"Task: <task>, State: <256-bin ids>;\\nAction: "``, PaliGemma tokenizer, 200 tokens),
``predict_action_chunk`` (10 flow steps; images resized with padding to 224 x 224 and scaled to [-1, 1] inside the
model), the saved unnormaliser (quantiles) of the 30 x 14 chunk. Only two settings differ from the checkpoint's saved
config, both inference-only: the tokenizer step reads the local tokenizer folder instead of the Hub name, and
``compile_model`` follows ``--compile`` (the checkpoint trained with torch.compile max-autotune; off by default here,
see the latency notes in configs/benchmark/vla.yaml).

Wire (stdlib only on the client side; no pickle): ``POST /act`` with an ``.npz`` body holding ``top``, ``left``,
``right`` (uint8 H x W x 3 RGB, 640 x 360 as the training videos), ``state`` (float32 [14]: the dataset's
``[left_joint_0..5, left_gripper, right_joint_0..5, right_gripper]``, radians and gripper 0..1) and ``task`` (uint8
bytes of the UTF-8 instruction) and optionally ``seed`` (int64, 0 <= seed < 2**31: the call's flow-matching noise is
drawn on the CPU from it, the same draw on any device); the reply is an ``.npz`` with ``actions`` (float32 [30, 14], absolute joint targets in
robot scale) and ``infer_s`` (float64 [1], preprocessing + model + unnormalising, inside the server's lock). ``GET
/health`` returns JSON. The client is ``cooke/robot/vla_molmoact2.py`` ``MolmoAct2Client`` (the
wire is shared, the backend is named by ``vla_molmoact2.BACKENDS``).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vla_http import action_handler, policy_memory

MODEL_ID = "helen9975/pi05-molmoact-yam"
CAMERAS = ("top", "left", "right")
SAMPLE_TASK = "Fold the cloth"
STATE_DIM = 14


class Policy:
    """The checkpoint on one GPU. Every model call (load, warm-up, inference) runs on ONE dedicated worker thread, so
    torch.compile's CUDA graphs (per-thread state) are recorded once and replayed for every HTTP request thread."""

    def __init__(self, model_dir: Path, tokenizer_dir: Path, dtype: str = "bfloat16", compile_model: bool = False,
                 num_steps: int | None = None, device: str = "cuda"):  # fmt: skip
        from concurrent.futures import ThreadPoolExecutor

        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pi05")
        self.device = device
        self.worker.submit(self._load, model_dir, tokenizer_dir, dtype, compile_model, num_steps).result()
        self.lock = threading.Lock()
        self.calls = 0

    def _load(self, model_dir, tokenizer_dir, dtype, compile_model, num_steps):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        self.torch = torch
        started = time.time()
        config = PreTrainedConfig.from_pretrained(str(model_dir))
        config.device = self.device
        config.compile_model = bool(compile_model)
        # LeRobot >= 0.7 types the field as a torch.dtype (0.6 took the name and refuses a torch.dtype)
        config.dtype = dtype if isinstance(config.dtype, str) else getattr(torch, dtype)
        if num_steps:
            config.num_inference_steps = int(num_steps)
        self.config = config
        self.policy = PI05Policy.from_pretrained(str(model_dir), config=config).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=str(model_dir),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(tokenizer_dir)},
                                    "device_processor": {"device": self.device}},  # fmt: skip
        )
        self.dtype_name, self.compile_model = dtype, bool(compile_model)
        self.load_s = time.time() - started

    def batch(self, images, task: str, state):
        """The LeRobot frame dict of one observation: images [3, H, W] float in [0, 1], state [14], task string."""
        import numpy as np

        torch = self.torch
        frame = {}
        for name, image in zip(CAMERAS, images):
            array = np.ascontiguousarray(np.asarray(image, np.uint8))
            frame[f"observation.images.{name}"] = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
        frame["observation.state"] = torch.as_tensor(np.asarray(state, np.float32).reshape(-1))
        frame["task"] = task
        return frame

    def act(self, images, task: str, state, seed: int | None = None):
        """(actions [30, 14] float32, seconds of preprocessing + model + unnormalising on the worker)."""
        with self.lock:
            actions, elapsed = self.worker.submit(self._act, images, task, state, seed).result()
            self.calls += 1
        return actions, elapsed

    def _act(self, images, task: str, state, seed: int | None):
        import numpy as np

        torch = self.torch
        self.sync()
        started = time.perf_counter()
        with torch.inference_mode():
            batch = self.pre(self.batch(images, task, state))
            kwargs = {}
            if seed is not None:
                generator = torch.Generator(device="cpu").manual_seed(int(seed))
                kwargs["noise"] = torch.randn(
                    (1, self.config.chunk_size, self.config.max_action_dim),
                    generator=generator,
                    dtype=torch.float32,
                ).to(self.device)
            chunk = self.policy.predict_action_chunk(batch, **kwargs)
            actions = self.post(chunk)
        self.sync()
        elapsed = time.perf_counter() - started
        actions = np.asarray(actions.detach().float().cpu().numpy(), np.float32)
        if actions.ndim == 3:
            actions = actions[0]
        return actions, elapsed

    def sync(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def memory(self) -> dict:
        return policy_memory(self.torch, self.device)


def smoke(policy: Policy, n: int, out_json: Path | None, frames: Path | None = None) -> dict:
    """``n`` timed calls after three warm-ups, on recorded dataset frames when ``frames`` (an episode.npz of
    molmoact2_dataset_check.py) is given, else on mid-grey images and a zero state."""
    import numpy as np

    if frames is not None:
        with np.load(frames, allow_pickle=False) as z:
            images = [z[c][0] for c in CAMERAS]
            state, task = np.asarray(z["state"][0], np.float32), str(z["task"])
    else:
        images = [np.full((360, 640, 3), 128, np.uint8) for _ in CAMERAS]
        state, task = np.zeros(STATE_DIM, np.float32), SAMPLE_TASK
    for _ in range(3):
        policy.act(images, task, state)
    times, actions = [], None
    for _ in range(n):
        actions, dt = policy.act(images, task, state)
        times.append(dt)
    report = dict(
        model=MODEL_ID,
        dtype=policy.dtype_name,
        compile_model=policy.compile_model,
        num_inference_steps=policy.config.num_inference_steps,
        load_s=round(policy.load_s, 1),
        task=task,
        actions_shape=list(actions.shape),
        first_action=actions[0].round(4).tolist(),
        last_action=actions[-1].round(4).tolist(),
        state=state.round(4).tolist(),
        max_abs_first_minus_state=float(np.max(np.abs(actions[0] - state))),
        infer_s=dict(
            mean=float(np.mean(times)),
            median=float(np.median(times)),
            min=float(np.min(times)),
            max=float(np.max(times)),
            p95=float(np.percentile(times, 95)),
            n=n,
        ),  # fmt: skip
        memory=policy.memory(),
    )
    print(json.dumps(report, indent=1), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=1))
    return report


def serve(policy: Policy, server, model_dir: Path) -> None:
    """Serve on the already-bound ``server`` (bound in main before the model loads; see there)."""
    def health():
        return dict(status="ok", backend="pi05", model=str(model_dir), dtype=policy.dtype_name,
                    compile_model=policy.compile_model, calls=policy.calls, **policy.memory())

    server.RequestHandlerClass = action_handler(policy, health)
    host, port = server.server_address[:2]
    print(f"pi0.5 server on http://{host}:{port}/act ({policy.dtype_name}, load {policy.load_s:.0f} s)", flush=True)
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True, help="local snapshot of helen9975/pi05-molmoact-yam")
    parser.add_argument("--tokenizer-dir", type=Path, required=True, help="local google/paligemma-3b-pt-224 tokenizer")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--compile", action="store_true", help="torch.compile sample_actions (the saved config's)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="cpu: free checks without a GPU (slow; the latency-aware charge is the fixed vla.yaml value)")
    parser.add_argument("--num-steps", type=int, default=None, help="flow steps (default: the checkpoint's 10)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8202)
    parser.add_argument("--smoke", type=int, default=0, help="N timed calls, then exit (unless --serve)")
    parser.add_argument("--smoke-frames", type=Path, help="episode.npz of molmoact2_dataset_check.py")
    parser.add_argument("--smoke-json", type=Path)
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    server = None
    if args.serve or not args.smoke:
        server = ThreadingHTTPServer((args.host, args.port), BaseHTTPRequestHandler)
    policy = Policy(args.model_dir, args.tokenizer_dir, args.dtype, args.compile, args.num_steps, args.device)
    if args.smoke or args.compile:
        smoke(policy, args.smoke or 1, args.smoke_json, args.smoke_frames)
        if server is None:
            return
    serve(policy, server, args.model_dir)


if __name__ == "__main__":
    main()
