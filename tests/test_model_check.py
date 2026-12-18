"""model-check: sampling, the checkpoint file rules, the z-score arithmetic, the report, and end-to-end runs with
stand-in loaders (no torch). The tests at the end build a tiny random transformers LM and need torch; they run with
pytest where torch is installed, or as ``python tests/test_model_check.py`` (no pytest needed)."""

from __future__ import annotations

import hashlib
import json
import os
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

try:
    import pytest
except ImportError:
    pytest = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cooke.submission import model_check as mc  # noqa: E402

AID = "a0001.0123456789abcdef01234567"
CAMPAIGN = "c0001-sandwich-latency-aware-comm-on.0123456789ab"


def safetensors_bytes(n_values: int = 2) -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [n_values], "data_offsets": [0, 4 * n_values]}}).encode()
    return len(header).to_bytes(8, "little") + header + b"\0" * (4 * n_values)


def llm_folder(path: Path, config=None) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config or {"architectures": ["LlamaForCausalLM"],
                                                            "model_type": "llama"}))  # fmt: skip
    (path / "model.safetensors").write_bytes(safetensors_bytes())
    (path / "tokenizer.json").write_text("{}")
    (path / "chat_template.jinja").write_text("{{ messages }}")
    (path / "README.md").write_text("read me")
    return path


def known(name):
    return name == "LlamaForCausalLM"


def bundle(tmp_path: Path, mode="latency-aware-comm-on") -> tuple[Path, Path]:
    """A bundle folder with one counted attempt (plus an earlier incomplete one) and its model_policy layout."""
    top = tmp_path / "unpacked" / "demo-20261204"
    seed = top / "runs" / CAMPAIGN / "seed-204"
    layout = seed / "robot" / "model_policy" / "layout_68"
    layout.mkdir(parents=True)
    attempts = [
        dict(seq=1, attempt_id="a0001.ffffffffffffffffffffffff", task="sandwich", mode=mode, rollout=1, seed=204,
             campaign="c0000-sandwich-x.000000000000", status="incomplete", exit_code=1),
        dict(seq=2, attempt_id=AID, task="sandwich", mode=mode, rollout=1, seed=204, campaign=CAMPAIGN,
             status="complete", exit_code=0),
    ]  # fmt: skip
    (top / "manifest.json").write_text(json.dumps(dict(format="cooke-submission/1", attempts=attempts)))
    return top, layout


def fake_act(images, task, state, seed):
    """A stand-in VLA: a deterministic function of every input."""
    state = np.asarray(state, np.float64)
    base = np.tile(state, (30, 1)) + 1e-3 * (seed or 0) + 1e-3 * float(np.mean(images[0])) + 1e-4 * len(task)
    return np.asarray(base + np.linspace(0, 0.1, 30)[:, None], np.float32)


class FakeVla:
    threads = 1

    def __init__(self):
        self.calls = []

    def act(self, images, task, state, seed=None):
        self.calls.append(seed)
        return fake_act(images, task, state, seed), 0.01


def vla_request(k: int) -> dict:
    rng = np.random.default_rng(k)
    images = [rng.integers(0, 255, (36, 64, 3), dtype=np.uint8) for _ in range(3)]
    state = rng.normal(size=14).astype(np.float32)
    return dict(top=images[0], left=images[1], right=images[2], state=state,
                task=np.frombuffer(f"task {k}".encode(), np.uint8), seed=np.asarray(100 + k, np.int64))  # fmt: skip


def vla_bundle(tmp_path: Path):
    """Trace rows in order (issue numbers; issue 2 was dropped before its answer, so it has no row): issue 0 exact and
    equal; issue 1 failed (no actions, not a candidate); issue 3 exact but its recorded actions shifted by 0.05;
    issue 4 only JPEG frames; issue 5 a saved request with another digest (frames used). The frames are numbered by
    the row's position among the vla_call rows (0, 1, 2, 3, 4), not by issue."""
    from PIL import Image

    top, layout = bundle(tmp_path)
    replay = tmp_path / "replay"
    saved = replay / AID / "vla_requests"
    saved.mkdir(parents=True)
    frames = layout / "vla_frames"
    frames.mkdir()
    rows = [dict(kind="result", k=0)]
    for k, (issue, ordinal) in enumerate([(0, 0), (3, 2), (4, 3), (5, 4)]):
        if ordinal == 2:
            rows.append(dict(kind="vla_call", k=1, issue=1, error="timeout", latency_s=0.16, t_issue=1, t_apply=1.2))
        req = vla_request(k)
        images = [req[c] for c in mc.CAMERAS]
        actions = fake_act(images, bytes(req["task"]).decode(), req["state"], int(req["seed"]))
        if issue == 3:
            actions = actions + 0.05
        rows.append(dict(kind="vla_call", k=k, issue=issue, seed=int(req["seed"]), request_sha256=mc.request_digest(req),
                         actions=actions.tolist(), state=req["state"].tolist(), instruction=f"task {k}",
                         latency_s=0.16, infer_s=0.01, t_issue=k, t_apply=k + 0.16))  # fmt: skip
        if issue in (0, 3):
            np.savez_compressed(saved / f"{issue:05d}.npz", **req)
        if issue == 5:
            other = dict(req, state=req["state"] + 1)
            np.savez_compressed(saved / f"{issue:05d}.npz", **other)
        if issue in (4, 5):
            for c in mc.CAMERAS:
                Image.fromarray(req[c]).save(frames / f"{ordinal:04d}_{c}.jpg", quality=85)
        if issue == 5:
            for c in mc.CAMERAS:
                Image.fromarray(np.zeros_like(req[c])).save(frames / f"{issue:04d}_{c}.jpg", quality=85)
    (layout / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return top, replay


def test_sampling_is_seeded_and_default_seed_follows_the_manifest(tmp_path):
    items = list(range(100))
    assert mc.sample(items, 10, 7) == mc.sample(items, 10, 7)
    assert mc.sample(items, 10, 7) != mc.sample(items, 10, 8)
    assert sorted(mc.sample(items, 500, 1)) == items
    assert mc.sample([], 5, 1) == [] and mc.sample(items, 0, 1) == []
    top, _ = bundle(tmp_path)
    digest = hashlib.sha256((top / "manifest.json").read_bytes()).hexdigest()
    assert mc.default_seed(top) == int(digest[:15], 16)
    assert mc.bundle_top(top.parent) == top


def test_counted_attempts_take_the_first_complete_one():
    rows = [
        dict(attempt_id="a1", task="t", mode="m", rollout=1, status="incomplete"),
        dict(attempt_id="a2", task="t", mode="m", rollout=1, status="complete"),
        dict(attempt_id="a3", task="t", mode="m", rollout=1, status="complete"),
        dict(attempt_id="a4", task="t", mode="m", rollout=2, status="invalid"),
    ]
    assert [r["attempt_id"] for r in mc.counted_attempts(dict(attempts=rows))] == ["a2"]


def test_a_clean_llm_checkpoint_is_accepted_and_the_load_folder_has_only_config_and_weights(tmp_path):
    folder = llm_folder(tmp_path / "ckpt")
    (folder / "REVISION").write_text("abc\n")
    (folder / ".cache" / "huggingface").mkdir(parents=True)
    (folder / ".cache" / "huggingface" / "x.lock").write_text("")
    scan = mc.scan_checkpoint(folder, "llm", known)
    assert scan["ok"], scan["problems"]
    assert scan["files"]["model.safetensors"] == "weights" and scan["files"]["README.md"] == "doc"
    load = mc.build_load_folder(scan, tmp_path / "load")
    names = sorted(p.name for p in load.iterdir())
    assert names == ["chat_template.jinja", "config.json", "model.safetensors", "tokenizer.json"]
    assert (load / "model.safetensors").is_symlink()
    assert not (load / "config.json").is_symlink()


def _refused(tmp_path, edit, mode="llm", config=None):
    folder = llm_folder(tmp_path / "ckpt", config)
    edit(folder)
    scan = mc.scan_checkpoint(folder, mode, known)
    assert not scan["ok"]
    return " | ".join(scan["problems"])


def test_code_and_pickle_files_are_refused(tmp_path):
    for i, name in enumerate(("modeling_x.py", "pytorch_model.bin", "w.pt", "w.pth", "a.pkl", "m.ckpt", "f.msgpack",
                              "tf_model.h5", "sub/deeper.py", ".cache/huggingface/evil.py")):  # fmt: skip

        def edit(folder, name=name):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"x")

        assert "not accepted" in _refused(tmp_path / str(i), edit)


def test_links_out_of_the_folder_and_unknown_files_are_refused(tmp_path):
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(safetensors_bytes())
    assert "outside the checkpoint" in _refused(tmp_path / "a", lambda f: (f / "w2.safetensors").symlink_to(outside))
    assert "outside the checkpoint" in _refused(tmp_path / "b", lambda f: (f / "dir").symlink_to(tmp_path))
    assert "not accepted" in _refused(tmp_path / "c", lambda f: (f / "weights.dat").write_bytes(b"\0" * 10))
    folder = llm_folder(tmp_path / "d" / "ckpt")
    (folder / "alias.json").symlink_to(folder / "config.json")
    assert mc.scan_checkpoint(folder, "llm", known)["ok"]


def test_remote_code_settings_and_unknown_architectures_are_refused(tmp_path):
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "auto_map": {"AutoModel": "m.M"}}
    assert "auto_map" in _refused(tmp_path / "a", lambda f: None, config=cfg)
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "x": {"trust_remote_code": True}}
    assert "trust_remote_code" in _refused(tmp_path / "b", lambda f: None, config=cfg)
    cfg = {"architectures": ["MyOwnModel"], "model_type": "mine"}
    assert "not a class" in _refused(tmp_path / "c", lambda f: None, config=cfg)
    tok = {"tokenizer_class": "X", "auto_map": {"AutoTokenizer": ["t.T", None]}}
    assert "auto_map" in _refused(tmp_path / "d", lambda f: (f / "tokenizer_config.json").write_text(json.dumps(tok)))
    assert "no *.safetensors" in _refused(tmp_path / "e", lambda f: (f / "model.safetensors").unlink())


def test_broken_safetensors_headers_are_refused(tmp_path):
    def bad_length(folder):
        (folder / "model.safetensors").write_bytes((10**12).to_bytes(8, "little") + b"{}")

    def bad_offsets(folder):
        header = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 4096]}}).encode()
        (folder / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 8)

    def bad_dtype(folder):
        header = json.dumps({"w": {"dtype": "PICKLE", "shape": [1], "data_offsets": [0, 1]}}).encode()
        (folder / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0")

    assert "header length" in _refused(tmp_path / "a", bad_length)
    assert "offsets" in _refused(tmp_path / "b", bad_offsets)
    assert "dtype" in _refused(tmp_path / "c", bad_dtype)


def test_vla_profiles_check_their_configuration(tmp_path):
    def pi05(folder, kind="pi05", step=None):
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"type": kind}))
        (folder / "model.safetensors").write_bytes(safetensors_bytes())
        for name, steps in mc.PI05_STEPS.items():
            entries = [{"registry_name": s, "config": {}} for s in steps]
            if step and name == "policy_preprocessor.json":
                entries.append(step)
            (folder / name).write_text(json.dumps({"name": name, "steps": entries}))
        return folder

    assert mc.scan_checkpoint(pi05(tmp_path / "a"), "pi05")["ok"]
    assert not mc.scan_checkpoint(pi05(tmp_path / "b", kind="pi0"), "pi05")["ok"]
    hostile = {"class": "os.system", "config": {}}
    assert not mc.scan_checkpoint(pi05(tmp_path / "c", step=hostile), "pi05")["ok"]

    def molmo(folder, auto_map):
        folder.mkdir(parents=True)
        config = dict(model_type="molmoact2", architectures=mc.MOLMOACT2_ARCHITECTURES, auto_map=auto_map)
        (folder / "config.json").write_text(json.dumps(config))
        (folder / "model-00001-of-00001.safetensors").write_bytes(safetensors_bytes())
        return folder

    scan = mc.scan_checkpoint(molmo(tmp_path / "d", mc.MOLMOACT2_AUTO_MAP["config.json"]), "molmoact2")
    assert scan["ok"], scan["problems"]
    assert not mc.scan_checkpoint(molmo(tmp_path / "e", {"AutoConfig": "evil.Config"}), "molmoact2")["ok"]
    assert not mc.scan_checkpoint(molmo(tmp_path / "f", mc.MOLMOACT2_AUTO_MAP["config.json"]), "pi05")["ok"]


def test_trusted_code_must_match_the_pinned_hashes(tmp_path):
    folder = tmp_path / "code"
    folder.mkdir()
    for name in mc.MOLMOACT2_CODE_SHA256:
        (folder / name).write_text("# not the official file\n")
    scan = mc.scan_trusted_code(folder)
    assert not scan["ok"] and len(scan["problems"]) == len(mc.MOLMOACT2_CODE_SHA256)
    assert len(mc.MOLMOACT2_CODE_SHA256) == 6 and all(len(v) == 64 for v in mc.MOLMOACT2_CODE_SHA256.values())
    official = Path(os.environ.get("COOKE_MOLMOACT2_SNAPSHOT", "/nonexistent"))
    if official.is_dir():
        assert mc.scan_trusted_code(official)["ok"]


def test_refusal_writes_a_report_and_exits_3(tmp_path):
    top, _ = vla_bundle(tmp_path)
    folder = llm_folder(tmp_path / "ckpt")
    (folder / "modeling.py").write_text("print('x')")
    out = tmp_path / "report.json"
    code = mc.main(["--bundle-dir", str(top), "--checkpoint", str(folder), "--llm", "--out", str(out)],
                   llm_loader=lambda *a: pytest_fail("loaded"), known_architecture=known)  # fmt: skip
    report = json.loads(out.read_text())
    assert code == 3 and report["status"] == "refused" and any("modeling.py" in r for r in report["reasons"])
    code = mc.main(["--bundle-dir", str(top), "--checkpoint", str(folder), "--vla-profile", "molmoact2",
                    "--out", str(out)])  # fmt: skip
    assert code == 3 and any("--trusted-code" in r for r in json.loads(out.read_text())["reasons"])


def pytest_fail(text):
    raise AssertionError(text)


def test_request_digest_matches_the_client_one():
    req = vla_request(3)
    try:
        from cooke.robot import vla_molmoact2 as vm
    except ImportError:
        return
    assert vm.REQUEST_KEYS == mc.REQUEST_KEYS
    assert mc.request_digest(req) == vm.request_digest(req)
    images = [req[c] for c in mc.CAMERAS]
    arrays = vm.request_arrays(images, req["state"], "task 3", 103)
    assert mc.request_digest(arrays) == vm.request_digest(arrays) == mc.request_digest(req)


def test_token_stats_by_hand():
    logits = np.log(np.array([[0.5, 0.25, 0.25], [0.9, 0.05, 0.05]]))
    stats = mc.token_stats(logits, [1, 0], 1.0)
    lp = math.log(0.25) + math.log(0.9)
    h1 = -(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25))
    h2 = -(0.9 * math.log(0.9) + 2 * 0.05 * math.log(0.05))
    v1 = 0.5 * math.log(0.5) ** 2 + 2 * 0.25 * math.log(0.25) ** 2 - h1**2
    v2 = 0.9 * math.log(0.9) ** 2 + 2 * 0.05 * math.log(0.05) ** 2 - h2**2
    assert math.isclose(stats["sum_logp"], lp, rel_tol=1e-12)
    assert math.isclose(stats["sum_entropy"], h1 + h2, rel_tol=1e-12)
    assert math.isclose(stats["sum_var"], v1 + v2, rel_tol=1e-12)
    assert math.isclose(stats["z"], (lp + h1 + h2) / math.sqrt(v1 + v2), rel_tol=1e-12)
    assert stats["argmax_fraction"] == 0.5 and stats["n"] == 2
    hot = mc.token_stats(logits, [1, 0], 2.0)
    p = np.exp(logits[0] / 2) / np.exp(logits[0] / 2).sum()
    assert math.isclose(hot["sum_logp"], math.log(p[1]) + math.log((np.exp(logits[1] / 2) / np.exp(logits[1] / 2)
                                                                     .sum())[0]), rel_tol=1e-12)  # fmt: skip
    greedy = mc.token_stats(logits, [0, 0], 0.0)
    assert greedy["argmax_fraction"] == 1.0 and greedy["z"] is None and greedy["sum_logp"] is None


def test_z_is_small_for_draws_from_the_model_and_large_for_unlikely_tokens():
    rng = np.random.default_rng(0)
    logits = rng.normal(scale=3.0, size=(4000, 50))
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    drawn = np.array([rng.choice(50, p=row) for row in p])
    assert abs(mc.token_stats(logits, drawn, 1.0, chunk=333)["z"]) < 4
    unlikely = np.argmin(logits, axis=1)
    assert mc.token_stats(logits, unlikely, 1.0)["z"] < -20
    cold = np.exp(2 * (logits - logits.max(1, keepdims=True)))
    cold /= cold.sum(1, keepdims=True)
    drawn_cold = np.array([rng.choice(50, p=row) for row in cold])
    assert mc.token_stats(logits, drawn_cold, 1.0)["z"] > 4
    assert abs(mc.token_stats(logits, drawn_cold, 0.5)["z"]) < 4


def test_impossible_tokens_and_pooling():
    logits = np.array([[0.0, -np.inf], [0.0, 0.0]])
    stats = mc.token_stats(logits, [1, 0], 1.0)
    assert stats["impossible_tokens"] == 1 and stats["z"] is None
    with_zero = dict(status="scored", n=2, **{k: stats[k] for k in ("sum_logp", "sum_entropy", "sum_var", "z")},
                     impossible_tokens=1, argmax_fraction=0.5)  # fmt: skip
    zero = mc.pooled([with_zero], 4.0)
    assert zero["pooled_z"] is None and zero["outside_z_limit"] == 1 and zero["calls_with_zero_probability_tokens"] == 1
    rows = [
        dict(status="scored", n=2, sum_logp=-1.0, sum_entropy=1.5, sum_var=1.0, z=0.5, argmax_fraction=0.5),
        dict(status="scored", n=2, sum_logp=-3.0, sum_entropy=1.0, sum_var=3.0, z=-2 / math.sqrt(3), argmax_fraction=1),
        dict(status="skipped", error="images"),
        dict(status="scored", n=4, sum_logp=-30.0, sum_entropy=2.0, sum_var=4.0, z=-14.0, argmax_fraction=0.25),
    ]
    out = mc.pooled(rows, 4.0)
    assert out["scored"] == 3 and out["skipped"] == 1 and out["outside_z_limit"] == 1
    assert math.isclose(out["pooled_z"], (-34.0 + 4.5) / math.sqrt(8.0))
    assert math.isclose(out["argmax_fraction"], (1 + 2 + 1) / 8)


def test_vla_end_to_end_with_a_stand_in_model(tmp_path):
    top, replay = vla_bundle(tmp_path)
    ckpt = tmp_path / "pi05"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"type": "pi05"}))
    (ckpt / "model.safetensors").write_bytes(safetensors_bytes())
    for name, steps in mc.PI05_STEPS.items():
        (ckpt / name).write_text(json.dumps({"steps": [{"registry_name": s} for s in steps]}))
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.model").write_bytes(b"\x00\x01")
    (tok / "tokenizer_config.json").write_text("{}")
    model = FakeVla()
    seen = {}

    def loader(profile, model_dir, tokenizer_dir, dtype, num_steps, root):
        seen.update(profile=profile, dtype=dtype, files=sorted(p.name for p in Path(model_dir).iterdir()),
                    tok=sorted(p.name for p in Path(tokenizer_dir).iterdir()))  # fmt: skip
        return model

    out = tmp_path / "report.json"
    argv = ["--bundle-dir", str(top), "--checkpoint", str(ckpt), "--vla-profile", "pi05", "--tokenizer", str(tok),
            "--replay", str(replay), "--calls", "10", "--out", str(out)]  # fmt: skip
    code = mc.main(argv, vla_loader=loader)
    report = json.loads(out.read_text())
    assert seen["profile"] == "pi05" and seen["dtype"] == "bfloat16" and "model.safetensors" in seen["files"]
    assert seen["tok"] == ["tokenizer.model", "tokenizer_config.json"]
    calls = {c["issue"]: c for c in report["calls"]}
    assert sorted(calls) == [0, 3, 4, 5] and report["candidates"] == 4
    assert [calls[i]["frame_index"] for i in (0, 3, 4, 5)] == [0, 2, 3, 4]
    assert calls[0]["inputs"] == "exact" and calls[0]["max_abs"] == 0.0 and calls[0]["within_tolerance"] is True
    assert calls[3]["inputs"] == "exact" and calls[3]["within_tolerance"] is False
    assert math.isclose(calls[3]["max_abs"], 0.05, abs_tol=1e-6)
    assert calls[4]["inputs"] == "approximate" and calls[4]["within_tolerance"] is None
    assert calls[4]["max_abs"] < 5e-3
    assert calls[5]["inputs"] == "approximate" and any("digest differs" in n for n in calls[5]["notes"])
    assert calls[5]["max_abs"] < 5e-3
    assert sorted(model.calls) == [100, 101, 102, 103]
    summary = report["summary"]
    assert summary["exact_inputs"] == 2 and summary["approximate_inputs"] == 2 and summary["over_tolerance"] == 1
    assert code == 1 and report["status"] == "done" and report["peak_rss_gib"] > 0
    assert report["sampling_seed"] == mc.default_seed(top)
    for key in ("manifest_sha256", "files", "load_s", "summary", "calls"):
        assert key in report
    assert mc.main(argv[:-2] + ["--tolerance", "0.1", "--out", str(out)], vla_loader=loader) == 0
    assert [c["issue"] for c in json.loads(out.read_text())["calls"]] == [c["issue"] for c in report["calls"]]


def test_the_default_vla_loader_uses_the_server_class_on_the_cpu(tmp_path):
    folder = tmp_path / "root" / "scripts/vla_servers"
    folder.mkdir(parents=True)
    (folder / "serve_pi05.py").write_text("class Policy:\n    def __init__(self, *args):\n        self.args = args\n")
    (folder / "serve_molmoact2.py").write_text(
        "class Policy:\n    def __init__(self, *args):\n        self.args = args\n"
    )
    pi05 = mc.load_vla("pi05", Path("m"), Path("t"), "bfloat16", None, tmp_path / "root")
    assert pi05.args == (Path("m"), Path("t"), "bfloat16", False, None, "cpu")
    molmo = mc.load_vla("molmoact2", Path("m"), None, "float32", None, tmp_path / "root")
    assert molmo.args == (Path("m"), "float32", False, 10, "cpu")


class FakeLm:
    """A stand-in for TransformersLm: word tokens, fixed random logits."""

    takes_images = False
    threads = 1
    vocab = 40

    def render(self, messages, tools, add_generation_prompt):
        text = " ".join(f"<{m['role']}> {json.dumps(m.get('content'))} {json.dumps(m.get('tool_calls'))}"
                        for m in messages)  # fmt: skip
        return text + (" <assistant> " if add_generation_prompt else "")

    def encode(self, prompt, full, images):
        def ids(text):
            return [int(hashlib.sha256(w.encode()).hexdigest(), 16) % self.vocab for w in text.split()]

        head = ids(prompt)
        return head + ids(full[len(prompt) :]), len(head), {}

    def answer_logits(self, inputs, n_prompt, n_total):
        return np.random.default_rng(n_total).normal(size=(n_total - n_prompt, self.vocab))


def agent_bundle(tmp_path):
    top, layout = bundle(tmp_path)
    (layout / "trace.jsonl").write_text(json.dumps(dict(kind="decision", k=0)) + "\n")
    inputs = layout / "inputs"
    inputs.mkdir()
    jpeg = b"\xff\xd8 fake jpeg"
    (inputs / "astra_input_00001.jpg").write_bytes(jpeg)
    sha = hashlib.sha256(jpeg).hexdigest()
    tools = [{"type": "function", "function": {"name": "act", "parameters": {"type": "object"}}}]
    lines = []
    for call in range(3):
        content = [{"type": "text", "text": f"turn {call}"}]
        if call == 1:
            content.append({"type": "image_url", "image_url": {"url": f"sha256:{sha}"}})
        body = dict(model="org/open-model", messages=[{"role": "system", "content": "be brief"},
                                                      {"role": "user", "content": content}],
                    tools=tools, temperature=0.7, top_p=0.9)  # fmt: skip
        message = (dict(content=None, tool_calls=[{"id": "c", "type": "function",
                                                   "function": {"name": "act", "arguments": '{"x": 1}'}}])
                   if call != 2 else dict(content="waiting for the person", reasoning="think"))  # fmt: skip
        lines.append(dict(call=call, request=body, images=[{"file": "astra_input_00001.jpg", "sha256": sha}]
                          if call == 1 else []))  # fmt: skip
        lines.append(dict(call=call, response=dict(choices=[dict(message=message)]), latency_s=1.5))
    (layout / "requests").mkdir()
    (layout / "requests" / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return top


def test_llm_end_to_end_with_a_stand_in_model(tmp_path):
    top = agent_bundle(tmp_path)
    ckpt = llm_folder(tmp_path / "ckpt")
    out = tmp_path / "report.json"
    code = mc.main(["--bundle-dir", str(top), "--checkpoint", str(ckpt), "--llm", "--calls", "5", "--seed", "3",
                    "--out", str(out)], llm_loader=lambda folder, dtype, threads: FakeLm(),
                   known_architecture=known)  # fmt: skip
    report = json.loads(out.read_text())
    assert code == 0 and report["status"] == "done" and report["sampling_seed"] == 3
    calls = {c["call"]: c for c in report["calls"]}
    assert calls[1]["status"] == "skipped" and "image" in calls[1]["error"]
    assert calls[0]["status"] == calls[2]["status"] == "scored"
    assert calls[0]["answer_kind"] == "tool_call" and calls[2]["answer_kind"] == "text"
    assert calls[0]["temperature"] == 0.7 and calls[0]["top_p"] == 0.9 and calls[0]["recorded_latency_s"] == 1.5
    assert all(math.isfinite(calls[c]["z"]) for c in (0, 2))
    summary = report["summary"]
    assert summary["scored"] == 2 and summary["skipped"] == 1 and summary["z_limit"] == 4.0
    for key in ("pooled_z", "argmax_fraction", "outside_z_limit", "tokens", "wall_s_per_call"):
        assert key in summary


def test_messages_and_answers_for_the_template(tmp_path):
    jpeg = b"\xff\xd8 another"
    (tmp_path / "a.jpg").write_bytes(jpeg)
    body = dict(messages=[
        {"role": "user", "content": [{"type": "text", "text": "hi"},
                                     {"type": "image_url", "image_url": {"url": "sha256:" + hashlib.sha256(jpeg)
                                                                         .hexdigest()}}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function",
                                                               "function": {"name": "f", "arguments": "{\"a\": 2}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
    ])  # fmt: skip
    messages, images = mc.convert_messages(body, tmp_path)
    assert images == [str(tmp_path / "a.jpg")]
    assert messages[0]["content"][1] == {"type": "image", "path": str(tmp_path / "a.jpg")}
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"a": 2}
    assert messages[2] == {"role": "tool", "tool_call_id": "1", "content": "ok"}
    answer = mc.assistant_turn(dict(choices=[dict(message=dict(content="", reasoning="r", tool_calls=[
        {"type": "function", "function": {"name": "f", "arguments": "not json"}}]))]))  # fmt: skip
    assert answer["tool_calls"][0]["function"]["arguments"] == "not json" and answer["reasoning_content"] == "r"
    assert "reasoning_content" not in mc.assistant_turn(dict(choices=[dict(message=dict(content="x", reasoning="r"))]),
                                                        with_reasoning=False)  # fmt: skip


TINY_TEMPLATE = (
    "{%- if tools %}<tools> {% for t in tools %}{{ t.function.name }} {% endfor %}</tools> {% endif %}"
    "{%- for m in messages %}<{{ m.role }}> "
    "{%- if m.reasoning_content is defined and m.reasoning_content %} <think> {{ m.reasoning_content }} </think>"
    "{%- endif %}"
    "{%- if m.content is string %} {{ m.content }}{% elif m.content %}{% for p in m.content %}"
    "{% if p.type == 'text' %} {{ p.text }}{% endif %}{% endfor %}{% endif %}"
    "{%- if m.tool_calls is defined and m.tool_calls %}{% for c in m.tool_calls %} <call> {{ c.function.name }} "
    "{{ c.function.arguments | tojson }} </call>{% endfor %}{% endif %} </{{ m.role }}> {% endfor %}"
    "{%- if add_generation_prompt %}<assistant> {% endif %}"
)
TINY_WORDS = ("<tools> </tools> <system> </system> <user> </user> <assistant> </assistant> <think> </think> <call> "
              "</call> act be brief turn 0 1 2 x waiting for the person think { } : \" , . ok").split()  # fmt: skip


def tiny_lm(folder: Path) -> Path:
    """A random 2-layer Llama with a word-level tokenizer and a chat template that renders tools and tool calls."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(["[UNK]", "[PAD]", *dict.fromkeys(TINY_WORDS)])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="removed")
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]")
    fast.chat_template = TINY_TEMPLATE
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024)  # fmt: skip
    model = LlamaForCausalLM(config)
    folder.mkdir(parents=True)
    model.save_pretrained(folder, safe_serialization=True)
    fast.save_pretrained(folder)
    return folder


def _torch_or_skip():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        if pytest is not None:
            pytest.skip("torch and transformers are not installed")
        raise


def test_tiny_transformers_lm_end_to_end(tmp_path):
    _torch_or_skip()
    import time

    import torch

    folder = tiny_lm(tmp_path / "tiny")
    scan = mc.scan_checkpoint(folder, "llm")
    assert scan["ok"], scan["problems"]
    top = agent_bundle(tmp_path)
    out = tmp_path / "report.json"
    started = time.perf_counter()
    code = mc.main(["--bundle-dir", str(top), "--checkpoint", str(folder), "--llm", "--dtype", "float32",
                    "--calls", "3", "--out", str(out)])  # fmt: skip
    elapsed = time.perf_counter() - started
    report = json.loads(out.read_text())
    assert code == 0 and report["status"] == "done", report.get("error")
    calls = {c["call"]: c for c in report["calls"]}
    assert calls[1]["status"] == "skipped"
    assert calls[0]["status"] == "scored" and calls[2]["status"] == "scored", calls
    assert calls[2]["reasoning_scored"] is True
    assert all(math.isfinite(calls[c]["z"]) and calls[c]["n"] > 3 for c in (0, 2))
    lm = mc.TransformersLm(folder, "float32")
    layout = next(top.rglob("requests")).parent
    request = mc.read_line(layout / "requests" / "calls.jsonl", 1)["request"]
    response = mc.read_line(layout / "requests" / "calls.jsonl", 2)["response"]
    messages, _ = mc.convert_messages(request, layout / "inputs")
    answer = mc.assistant_turn(response)
    prompt = lm.render(messages, request["tools"], True)
    full = lm.render(messages + [answer], request["tools"], False).rstrip()
    ids = lm.tokenizer(full, add_special_tokens=False)["input_ids"]
    n = len(lm.tokenizer(prompt, add_special_tokens=False)["input_ids"])
    with torch.inference_mode():
        logp = torch.log_softmax(lm.model(input_ids=torch.tensor([ids])).logits[0].double() / 0.7, -1)
    by_hand = sum(float(logp[t - 1, ids[t]]) for t in range(n, len(ids)))
    assert math.isclose(calls[0]["sum_logp"], by_hand, rel_tol=1e-4)
    print(f"tiny LM check: 3 calls in {elapsed:.2f} s (load {report['load_s']} s), "
          f"{report['summary']['wall_s_per_call']}, peak RSS {report['peak_rss_gib']} GiB")  # fmt: skip


def test_a_manifest_naming_a_folder_outside_the_bundle_is_not_read(tmp_path):
    from cooke.submission import attempts as at

    top, _ = bundle(tmp_path / "deep")
    probe = "../../../../outside"
    outside = (top / "runs" / probe / "seed-204").resolve()
    assert outside.is_relative_to(tmp_path) and not outside.is_relative_to(top)
    trace = outside / "robot" / "model_policy" / "layout_68" / "trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text(json.dumps(dict(kind="vla_call", issue=0, request_sha256="0" * 64)) + "\n")
    manifest = json.loads((top / "manifest.json").read_text())
    for row in manifest["attempts"]:
        row["campaign"] = probe
    (top / "manifest.json").write_text(json.dumps(manifest))
    assert at.run_folder(top, manifest["attempts"][-1]) is None
    assert mc.vla_candidates(top) == [] and mc.agent_candidates(top) == []
    assert at.run_folder(top, dict(campaign=CAMPAIGN, seed="204")) is None
    assert at.run_folder(top, dict(campaign=CAMPAIGN, seed=204)) == (top / "runs" / CAMPAIGN / "seed-204").resolve()


def test_llm_mode_needs_transformers_5():
    import types

    saved = sys.modules.get("transformers")
    try:
        sys.modules["transformers"] = types.SimpleNamespace(__version__="4.57.1")
        try:
            mc.require_transformers()
        except RuntimeError as error:
            assert "transformers >= 5" in str(error)
        else:
            raise AssertionError("transformers 4 accepted")
        sys.modules["transformers"] = types.SimpleNamespace(__version__="5.3.0")
        assert mc.require_transformers() == "5.3.0"
    finally:
        if saved is None:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = saved


if __name__ == "__main__":
    failed = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, func in tests:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                func(Path(tmp)) if func.__code__.co_argcount else func()
                print(f"PASS {name}", flush=True)
            except Exception as error:  # noqa: BLE001 - report and continue
                failed += 1
                print(f"FAIL {name}: {type(error).__name__}: {error}", flush=True)
                import traceback

                traceback.print_exc()
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
