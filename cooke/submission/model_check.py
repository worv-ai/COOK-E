"""``model-check``: run a random sample of a bundle's recorded model calls again with an open checkpoint, on the CPU,
and print how close the recomputed outputs are to the recorded ones.

    python scripts/run/cooke_submission.py model-check --bundle-dir DIR --checkpoint CKPT \\
        --vla-profile pi05 --tokenizer TOK [--replay REPLAY] [--calls 20] [--seed S] --out report.json
    python scripts/run/cooke_submission.py model-check --bundle-dir DIR --checkpoint CKPT \\
        --vla-profile molmoact2 --trusted-code CODE [--replay REPLAY] --out report.json
    python scripts/run/cooke_submission.py model-check --bundle-dir DIR --checkpoint CKPT --llm --out report.json

``--bundle-dir`` is an unpacked bundle (the folder with ``manifest.json``). The sample is drawn from the counted
attempts (the first complete attempt of each task, mode and rollout in ``manifest.json``) with ``random.Random(seed)``;
the default seed is the first 15 hex digits of the manifest's sha256, so the same bundle gives the same sample.

Checkpoint files, before anything is loaded: the folder may hold only ``*.safetensors`` weights (their header is
read and checked) and JSON / text configuration and tokenizer files (``*.json``, ``*.txt``, ``*.model``, ``*.jinja``,
``*.tiktoken``, small text files without a suffix); read-me files and images are listed and never loaded. Refused: any
``*.py``, ``*.bin``, ``*.pt``, ``*.pth``, ``*.pkl``, ``*.ckpt``, ``*.msgpack``, ``*.h5`` and similar code or pickle
formats, links that point outside the folder, a JSON file with ``auto_map`` or ``trust_remote_code``, and a
configuration that does not match the chosen mode. A refusal writes the report and exits with code 3. The model is
then loaded from a temporary folder that holds copies of the accepted configuration files and links to the weights
only, so no other file of the checkpoint folder is read by the loader.

VLA mode (``--vla-profile pi05`` or ``molmoact2``): the checkpoint is loaded with the benchmark's own server code
(``scripts/vla_servers/serve_<profile>.py``, ``device="cpu"``). Each sampled ``vla_call`` row is run again with its
recorded ``seed``:

- inputs ``exact``: the request saved by a replay (``--replay``: ``<replay>/<attempt_id>/.../vla_requests/<issue>.npz``,
  read without pickle) whose content digest equals the row's ``request_sha256``; the result is compared with
  ``--tolerance`` (default 0.01 rad, absolute, every value of the 30 x 14 chunk);
- inputs ``approximate``: no matching saved request, so the JPEG copies of the frames (``vla_frames/<n>_*.jpg``, n =
  the row's position among the trace's ``vla_call`` rows) with the recorded state and instruction are used; the
  differences are printed and not compared with the tolerance.

Per call the report gives the largest and mean absolute difference to the recorded actions, the CPU seconds of the
call and whether it is within the tolerance. MolmoAct2 has no checkpoint format without Python code: ``--trusted-code``
names a folder with the official snapshot's ``*.py`` files, whose sha256 must equal the hashes pinned in this module
(``MOLMOACT2_CODE_SHA256``, revision ``MOLMOACT2_REVISION``); the model is loaded from the temporary folder with those
files, so only that code runs.

LLM mode (``--llm``, an open-weight robot agent with a standard ``transformers`` architecture; transformers >= 5 is
required and checked at start; loaded with ``trust_remote_code=False``, ``local_files_only=True``,
``use_safetensors=True``): for each sampled robot call of ``model_policy/layout_<n>/requests/calls.jsonl``, the
recorded request (messages, tools) is rendered with the
checkpoint's own chat template, the recorded answer (its tool calls as the template writes an assistant tool-call turn,
or its text, plus its reasoning text when the template has a place for it) is appended, and ONE forward pass scores
the answer's tokens. At the recorded temperature T (the request's ``temperature``, 1 when it has none; logits / T)
the report gives, summed over the answer's tokens:
log p of the recorded tokens, the entropy H (the expected -log p of a token drawn from the model) and Var[log p];

    z = (sum log p + sum H) / sqrt(sum Var)

per call and pooled over the calls (near 0 when the answers look like draws from this checkpoint at T; strongly
negative when the tokens are much less likely than such draws), and the fraction of tokens that are the model's most
likely token. ``top_p`` / ``top_k`` are reported, not applied. T = 0 reports that fraction only. Calls with images are
skipped when the checkpoint has no image processor. The summary counts the calls with ``|z| > --z-limit`` (default 4).
These numbers are printed for a reader; nothing here decides anything.

Exit codes: 0 the report was written (VLA: every exact-input call within the tolerance), 1 a VLA exact-input call
differs by more than the tolerance or failed, 2 unreadable input or nothing to sample, 3 the checkpoint (or the
``--trusted-code`` folder) was refused before loading. Every report holds the wall seconds per call, the load time
and the process's peak resident memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

FORMAT = "cooke-model-check/1"
EXIT_OK, EXIT_OVER, EXIT_INPUT, EXIT_REFUSED = 0, 1, 2, 3
MANIFEST = "manifest.json"
VLA_PROFILES = ("pi05", "molmoact2")
DEFAULT_DTYPE = {"pi05": "bfloat16", "molmoact2": "float32", "llm": "bfloat16"}
CAMERAS = ("top", "left", "right")
REQUEST_KEYS = ("top", "left", "right", "state", "task", "seed")
STATE_DIM, HORIZON = 14, 30
MAX_JSON_BYTES = 256 << 20
MAX_SAFETENSORS_HEADER = 100 << 20
MAX_PLAIN_TEXT = 1 << 20

MOLMOACT2_REVISION = "8dcbed66f2380e4393189c303ea72488eb9e63c2"
MOLMOACT2_CODE_SHA256 = {
    "configuration_molmoact2.py": "ccc1b24db7ab42b30705414b14de9601b1d82fba6f6d85393b0e9cbe1052fac4",
    "image_processing_molmoact2.py": "bb623a013e7f897ffb938990bd02374b61dabcabd87f9f19d59111ec88ecf675",
    "inference.py": "14a328aa9c8094fe5bf6d99aa98d49d0337485ff48f828cc1944bb66318cc67d",
    "modeling_molmoact2.py": "3e0090b8cc045d59911c0a579815ebd17ce0423f9fdd03be887412df5c7b8b49",
    "processing_molmoact2.py": "61ec88c04cf70844dc98ab518d332911ec32cf5f24f052b7413ddd5d61483109",
    "video_processing_molmoact2.py": "8da721aa638da65aaa35e458920037c16b81dca344a623bb08db2b73f9ce9992",
}
MOLMOACT2_MODEL_TYPE = "molmoact2"
MOLMOACT2_ARCHITECTURES = ["MolmoAct2ForConditionalGeneration"]
MOLMOACT2_AUTO_MAP = {
    "config.json": {
        "AutoConfig": "configuration_molmoact2.MolmoAct2Config",
        "AutoModelForImageTextToText": "modeling_molmoact2.MolmoAct2ForConditionalGeneration",
    },
    "processor_config.json": {"AutoProcessor": "processing_molmoact2.MolmoAct2Processor"},
    "tokenizer_config.json": {"AutoProcessor": "processing_molmoact2.MolmoAct2Processor"},
}
PI05_TYPE = "pi05"
PI05_STEPS = {
    "policy_preprocessor.json": (
        "rename_observations_processor",
        "to_batch_processor",
        "relative_actions_processor",
        "normalizer_processor",
        "pi05_prepare_state_tokenizer_processor_step",
        "tokenizer_processor",
        "device_processor",
    ),
    "policy_postprocessor.json": ("unnormalizer_processor", "absolute_actions_processor", "device_processor"),
}

WEIGHT_SUFFIX = ".safetensors"
CONFIG_SUFFIXES = (".json", ".txt", ".model", ".jinja", ".tiktoken")
DOC_SUFFIXES = (".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")
REFUSED_SUFFIXES = (
    ".py", ".pyc", ".pyo", ".pyd", ".pyx", ".so", ".dll", ".dylib", ".bin", ".pt", ".pth", ".pkl", ".pickle",
    ".ckpt", ".msgpack", ".h5", ".hdf5", ".keras", ".npy", ".npz", ".joblib", ".onnx", ".gguf", ".ggml", ".sh",
    ".ipynb", ".zip", ".tar", ".gz", ".tgz", ".whl", ".egg",
)  # fmt: skip
SAFETENSORS_DTYPES = {"BOOL", "U8", "I8", "I16", "U16", "I32", "U32", "I64", "U64", "F8_E4M3", "F8_E5M2", "F16",
                      "BF16", "F32", "F64", "F8_E8M0", "F4", "F6_E2M3", "F6_E3M2", "C64"}  # fmt: skip
IGNORED_DIRS = (".cache",)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def peak_rss_gib() -> float:
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)


def read_json(path: Path, limit: int = MAX_JSON_BYTES):
    path = Path(path)
    if path.stat().st_size > limit:
        raise ValueError(f"{path.name}: over {limit} bytes")
    return json.loads(path.read_text(encoding="utf-8"))


def request_digest(arrays: dict) -> str:
    """sha256 of a request's content, as ``vla_molmoact2.request_digest`` (each array's name, dtype, shape and bytes
    in REQUEST_KEYS order); repeated here so this module imports without the simulator."""
    import numpy as np

    digest = hashlib.sha256()
    for name in REQUEST_KEYS:
        if name not in arrays:
            continue
        value = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _find_key(doc, key: str, depth: int = 0) -> bool:
    if depth > 32:
        return False
    if isinstance(doc, dict):
        return key in doc or any(_find_key(v, key, depth + 1) for v in doc.values())
    if isinstance(doc, list):
        return any(_find_key(v, key, depth + 1) for v in doc)
    return False


def safetensors_problem(path: Path) -> str | None:
    """None when ``path`` starts with a well-formed safetensors header (JSON of tensors with known dtypes and offsets
    inside the file); the tensor data is not read."""
    size = path.stat().st_size
    with open(path, "rb") as stream:
        head = stream.read(8)
        if len(head) != 8:
            return "shorter than a safetensors header"
        n = int.from_bytes(head, "little")
        if not 2 <= n <= MAX_SAFETENSORS_HEADER or 8 + n > size:
            return f"safetensors header length {n} does not fit the file"
        try:
            header = json.loads(stream.read(n).decode("utf-8"))
        except (UnicodeError, ValueError):
            return "safetensors header is not JSON"
    if not isinstance(header, dict):
        return "safetensors header is not a JSON object"
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(isinstance(v, str) for v in entry.values()):
                return "safetensors metadata must map strings to strings"
            continue
        if not isinstance(entry, dict) or entry.get("dtype") not in SAFETENSORS_DTYPES:
            return f"tensor {name[:60]!r}: unknown dtype"
        offsets = entry.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2 or not all(type(o) is int for o in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= size - 8 - n):  # fmt: skip
            return f"tensor {name[:60]!r}: data offsets outside the file"
    return None


def _plain_text(path: Path) -> bool:
    if path.stat().st_size > MAX_PLAIN_TEXT:
        return False
    try:
        path.read_bytes().decode("utf-8")
    except UnicodeError:
        return False
    return True


def _transformers_has(name: str) -> bool:
    import transformers

    return isinstance(name, str) and name.isidentifier() and isinstance(getattr(transformers, name, None), type)


def scan_checkpoint(folder: Path, mode: str, known_architecture=None) -> dict:
    """The files of ``folder`` by role (weights, config, doc, ignored) and the reasons to refuse it, for ``mode``
    (``llm``, ``pi05``, ``molmoact2`` or ``tokenizer``). Nothing is imported or executed; JSON files are parsed and
    safetensors headers read. ``known_architecture(name) -> bool`` says whether ``transformers`` provides a class
    (default: the installed ``transformers``; ``llm`` only)."""
    folder = Path(folder)
    problems, files, notes = [], {}, []
    if not folder.is_dir() or folder.is_symlink():
        return dict(folder=str(folder), mode=mode, ok=False, problems=[f"{folder}: not a folder"], files={}, notes=[])
    root = folder.resolve()
    for here, dirs, names in os.walk(folder, followlinks=False):
        here = Path(here)
        rel_dir = here.relative_to(folder)
        ignored_dir = bool(rel_dir.parts) and rel_dir.parts[0] in IGNORED_DIRS
        for name in sorted(dirs):
            path = here / name
            if path.is_symlink():
                rel = (rel_dir / name).as_posix()
                target = path.resolve()
                if not target.is_relative_to(root):
                    problems.append(f"{rel}: a link to a folder outside the checkpoint")
                else:
                    files[rel] = "ignored"
                    notes.append(f"{rel}: a linked folder inside the checkpoint, not followed")
        dirs[:] = sorted(d for d in dirs if not (here / d).is_symlink())
        for name in sorted(names):
            path = here / name
            rel = (rel_dir / name).as_posix()
            suffixes = [name.lower()]
            if path.is_symlink():
                target = path.resolve()
                if not target.is_relative_to(root):
                    problems.append(f"{rel}: a link to a file outside the checkpoint")
                    continue
                if not target.is_file():
                    problems.append(f"{rel}: a link to something that is not a file")
                    continue
                suffixes.append(target.name.lower())
            elif not path.is_file():
                problems.append(f"{rel}: not a regular file")
                continue
            if any(s.endswith(REFUSED_SUFFIXES) for s in suffixes):
                problems.append(f"{rel}: code or pickle-based file type is not accepted")
                continue
            if ignored_dir:
                files[rel] = "ignored"
                continue
            lower = name.lower()
            if lower.endswith(WEIGHT_SUFFIX):
                why = safetensors_problem(path)
                if why:
                    problems.append(f"{rel}: {why}")
                else:
                    files[rel] = "weights"
            elif lower.endswith(CONFIG_SUFFIXES):
                files[rel] = "config"
            elif lower.endswith(DOC_SUFFIXES) or lower == ".gitattributes":
                files[rel] = "doc"
            elif "." not in name and _plain_text(path):
                files[rel] = "doc"
            else:
                problems.append(f"{rel}: file type not accepted (weights: *.safetensors; configuration: JSON / text)")
    docs = {}
    for rel, role in files.items():
        if role != "config" or not rel.lower().endswith(".json"):
            continue
        try:
            doc = read_json(folder / rel)
        except (OSError, ValueError) as error:
            problems.append(f"{rel}: unreadable JSON ({type(error).__name__})")
            continue
        docs[rel] = doc
        if _find_key(doc, "trust_remote_code"):
            problems.append(f"{rel}: has a trust_remote_code setting")
        auto_map = doc.get("auto_map") if isinstance(doc, dict) else None
        if isinstance(doc, dict) and "auto_map" in doc:
            if mode == "molmoact2" and auto_map == MOLMOACT2_AUTO_MAP.get(rel):
                notes.append(f"{rel}: auto_map is the official MolmoAct2 one (loaded with the pinned code)")
            else:
                problems.append(f"{rel}: auto_map names custom code")
    if mode in ("llm", "pi05", "molmoact2") and not any(r == "weights" for r in files.values()):
        problems.append("no *.safetensors weights")
    config = docs.get("config.json")
    if mode in ("llm", "pi05", "molmoact2") and not isinstance(config, dict):
        problems.append("no readable config.json")
        config = {}
    if mode == "llm":
        arch = config.get("architectures")
        if not isinstance(arch, list) or not arch or not isinstance(arch[0], str):
            problems.append("config.json: no architectures list")
        else:
            check = known_architecture or _transformers_has
            try:
                known = bool(check(arch[0]))
            except ImportError:
                known = False
                problems.append("transformers is not installed in this interpreter")
            if not known:
                problems.append(f"config.json: architecture {arch[0]!r} is not a class of the installed transformers")
        if not isinstance(config.get("model_type"), str):
            problems.append("config.json: no model_type")
    elif mode == "pi05":
        if config and config.get("type") != PI05_TYPE:
            problems.append(f"config.json: type {config.get('type')!r}, the pi05 profile needs {PI05_TYPE!r}")
        for name, allowed in PI05_STEPS.items():
            doc = docs.get(name)
            steps = doc.get("steps") if isinstance(doc, dict) else None
            if not isinstance(steps, list):
                problems.append(f"{name}: missing or without steps")
                continue
            for k, step in enumerate(steps):
                if not isinstance(step, dict) or "class" in step or step.get("registry_name") not in allowed:
                    problems.append(f"{name} step {k}: not one of the pi05 processor steps {list(allowed)}")
    elif mode == "molmoact2":
        if config and config.get("model_type") != MOLMOACT2_MODEL_TYPE:
            problems.append(f"config.json: model_type {config.get('model_type')!r}, expected {MOLMOACT2_MODEL_TYPE!r}")
        if config and config.get("architectures") != MOLMOACT2_ARCHITECTURES:
            problems.append(f"config.json: architectures {config.get('architectures')!r}, expected "
                            f"{MOLMOACT2_ARCHITECTURES}")  # fmt: skip
    return dict(folder=str(folder), mode=mode, ok=not problems, problems=problems, files=files, notes=notes)


def scan_trusted_code(folder: Path) -> dict:
    """The ``--trusted-code`` folder: exactly the pinned MolmoAct2 *.py files, each with its pinned sha256."""
    folder = Path(folder)
    problems, hashes = [], {}
    if not folder.is_dir():
        return dict(folder=str(folder), ok=False, problems=[f"{folder}: not a folder"], sha256={})
    present = sorted(p.name for p in folder.iterdir() if p.name.endswith(".py"))
    for name in present:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            problems.append(f"{name}: not a regular file")
            continue
        hashes[name] = sha256_file(path)
        if name not in MOLMOACT2_CODE_SHA256:
            problems.append(f"{name}: not one of the pinned MolmoAct2 files")
        elif hashes[name] != MOLMOACT2_CODE_SHA256[name]:
            problems.append(f"{name}: sha256 {hashes[name][:16]}... differs from the pinned {MOLMOACT2_REVISION[:7]}")
    for name in sorted(set(MOLMOACT2_CODE_SHA256) - set(present)):
        problems.append(f"{name}: missing")
    return dict(folder=str(folder), ok=not problems, problems=problems, sha256=hashes, revision=MOLMOACT2_REVISION)


def build_load_folder(scan: dict, dest: Path, trusted_code: Path | None = None) -> Path:
    """A folder for the loader: copies of the accepted configuration files, links to the accepted weights and, with
    ``trusted_code``, copies of the pinned *.py files. Nothing else of the checkpoint folder is in it."""
    source, dest = Path(scan["folder"]), Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for rel, role in sorted(scan["files"].items()):
        if role not in ("weights", "config"):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if role == "weights":
            target.symlink_to((source / rel).resolve())
        else:
            shutil.copyfile((source / rel).resolve(), target)
    if trusted_code is not None:
        for name in sorted(MOLMOACT2_CODE_SHA256):
            shutil.copyfile(Path(trusted_code) / name, dest / name)
            if sha256_file(dest / name) != MOLMOACT2_CODE_SHA256[name]:
                raise ValueError(f"{name}: changed while it was copied")
    return dest


def bundle_top(path: Path) -> Path:
    """The bundle folder (the one with manifest.json): ``path`` itself or its only sub-folder with one."""
    path = Path(path)
    if (path / MANIFEST).is_file():
        return path
    hits = [p for p in path.iterdir() if p.is_dir() and (p / MANIFEST).is_file()] if path.is_dir() else []
    if len(hits) != 1:
        raise ValueError(f"{path}: no unpacked bundle (a folder with {MANIFEST})")
    return hits[0]


def counted_attempts(manifest: dict) -> list[dict]:
    """The first complete attempt of each (task, mode, rollout), in ledger order (the bundle's counting rule)."""
    seen, out = set(), []
    for row in manifest.get("attempts") or []:
        if not isinstance(row, dict) or row.get("status") != "complete":
            continue
        cell = (row.get("task"), row.get("mode"), row.get("rollout"))
        if cell not in seen:
            seen.add(cell)
            out.append(row)
    return out


def default_seed(top: Path) -> int:
    return int(sha256_file(Path(top) / MANIFEST)[:15], 16)


def run_folder(top: Path, attempt: dict) -> Path | None:
    """The attempt's run folder inside the bundle (attempts.run_folder: a campaign id, an integer seed, inside ``top``),
    or None."""
    from cooke.submission.attempts import run_folder as checked

    return checked(top, attempt)


def layout_folders(seed_folder: Path) -> list[Path]:
    """``model_policy/layout_<n>`` folders (the ones with a trace.jsonl) under a rollout, outside ``source/``."""
    out = []
    for path in sorted(Path(seed_folder).rglob("trace.jsonl")):
        parts = path.relative_to(seed_folder).parts
        if "source" in parts or path.is_symlink() or "model_policy" not in parts:
            continue
        out.append(path.parent)
    return out


def _jsonl(path: Path):
    with open(path, encoding="utf-8", errors="replace") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield n, json.loads(line)
                except ValueError:
                    yield n, None


def _where(top: Path, attempt: dict, layout: Path) -> dict:
    return dict(
        attempt_id=attempt.get("attempt_id"),
        task=attempt.get("task"),
        mode=attempt.get("mode"),
        rollout=attempt.get("rollout"),
        layout=layout.relative_to(top).as_posix(),
    )


def vla_candidates(top: Path) -> list[dict]:
    """Every recorded VLA call with actions (``vla_call`` rows without ``error``) of the counted attempts.
    ``frame_index``: the row's position among the trace's ``vla_call`` rows (failed ones included), the number of its
    ``vla_frames/<frame_index>_*.jpg`` files (a call dropped before its answer has no row, and the next call's frames
    replace its frames)."""
    top = Path(top)
    manifest = read_json(top / MANIFEST)
    out = []
    for attempt in counted_attempts(manifest):
        seed_folder = run_folder(top, attempt)
        if seed_folder is None or not seed_folder.is_dir():
            continue
        for layout in layout_folders(seed_folder):
            ordinal = 0
            for line, row in _jsonl(layout / "trace.jsonl"):
                if not isinstance(row, dict) or row.get("kind") != "vla_call":
                    continue
                if "actions" in row and not row.get("error"):
                    out.append(dict(_where(top, attempt, layout), line=line, frame_index=ordinal, row=row))
                ordinal += 1
    return out


def agent_candidates(top: Path) -> list[dict]:
    """Every recorded robot agent call with its request and answer (``requests/calls.jsonl``) of the counted
    attempts. Rows are located by file and line; the bodies are read again for the sampled calls only."""
    top = Path(top)
    manifest = read_json(top / MANIFEST)
    out = []
    for attempt in counted_attempts(manifest):
        seed_folder = run_folder(top, attempt)
        if seed_folder is None or not seed_folder.is_dir():
            continue
        for layout in layout_folders(seed_folder):
            path = layout / "requests" / "calls.jsonl"
            if not path.is_file() or path.is_symlink():
                continue
            requests, responses = {}, {}
            for line, row in _jsonl(path):
                if not isinstance(row, dict) or "call" not in row:
                    continue
                if "request" in row:
                    requests[row["call"]] = line
                elif "response" in row:
                    responses[row["call"]] = line
            for call in sorted(set(requests) & set(responses), key=lambda c: (str(type(c)), c)):
                out.append(dict(_where(top, attempt, layout), call=call, request_line=requests[call],
                                response_line=responses[call]))  # fmt: skip
    return out


def read_line(path: Path, line: int):
    with open(path, encoding="utf-8", errors="replace") as stream:
        for n, text in enumerate(stream, 1):
            if n == line:
                return json.loads(text)
    raise ValueError(f"{path.name}: no line {line}")


def sample(items: list, n: int, seed: int) -> list:
    """``n`` items drawn without replacement with ``random.Random(seed)`` (all of them when there are fewer), in the
    drawn order."""
    if n <= 0 or not items:
        return []
    return random.Random(seed).sample(list(items), min(int(n), len(items)))


def load_request(path: Path) -> dict:
    """A saved request (npz of REQUEST_KEYS arrays), read without pickle, with its arrays' shapes checked."""
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        names = set(z.files)
        if not names <= set(REQUEST_KEYS) or not {"top", "left", "right", "state", "task"} <= names:
            raise ValueError(f"{path.name}: arrays {sorted(names)}, expected {list(REQUEST_KEYS)}")
        arrays = {k: np.asarray(z[k]) for k in REQUEST_KEYS if k in names}
    for name in CAMERAS:
        image = arrays[name]
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"{path.name}: {name} is not a uint8 H x W x 3 image")
    if arrays["state"].dtype != np.float32 or arrays["state"].shape != (STATE_DIM,):
        raise ValueError(f"{path.name}: state is not float32 [{STATE_DIM}]")
    if arrays["task"].dtype != np.uint8 or arrays["task"].ndim != 1:
        raise ValueError(f"{path.name}: task is not uint8 bytes")
    if "seed" in arrays and (arrays["seed"].dtype != np.int64 or arrays["seed"].shape != ()):
        raise ValueError(f"{path.name}: seed is not an int64 scalar")
    return arrays


def vla_inputs(top: Path, entry: dict, replay: Path | None) -> dict:
    """The inputs of one recorded call: ``exact`` (a saved request whose digest is the recorded one) or
    ``approximate`` (the JPEG frames with the recorded state and instruction); ``None`` images when neither exists."""
    import numpy as np

    row = entry["row"]
    issue = row.get("issue")
    notes = []
    if type(issue) is not int:
        issue = None
        notes.append("the call has no issue index")
    wanted = row.get("request_sha256")
    if replay is not None and issue is not None and entry.get("attempt_id"):
        folder = Path(replay) / str(entry["attempt_id"])
        hits = sorted(folder.rglob(f"vla_requests/{issue:05d}.npz")) if folder.is_dir() else []
        for path in hits:
            try:
                arrays = load_request(path)
            except (OSError, ValueError) as error:
                notes.append(f"{path.name}: unreadable ({error})")
                continue
            if wanted and request_digest(arrays) == wanted:
                seed = int(arrays["seed"]) if "seed" in arrays else None
                return dict(
                    inputs="exact",
                    images=[arrays[c] for c in CAMERAS],
                    state=arrays["state"],
                    task=bytes(arrays["task"]).decode("utf-8"),
                    seed=seed,
                    source=str(path),
                    notes=notes,
                )
            notes.append(f"{path.name}: its digest differs from the recorded request_sha256")
        if not hits:
            notes.append("no saved request in the replay folder")
    elif replay is not None:
        notes.append("no issue index or attempt id to find a saved request")
    if not wanted:
        notes.append("the call has no request_sha256")
    frames = Path(top) / entry["layout"] / "vla_frames"
    index = entry.get("frame_index")
    paths = [frames / f"{int(index):04d}_{c}.jpg" for c in CAMERAS] if type(index) is int else []
    seed = row.get("seed") if type(row.get("seed")) is int else None
    base = dict(inputs="approximate", state=np.asarray(row.get("state") or [], np.float32),
                task=str(row.get("instruction") or ""), seed=seed, notes=notes)  # fmt: skip
    if not paths or not all(p.is_file() and not p.is_symlink() for p in paths):
        return dict(base, images=None, source=None, notes=notes + ["no JPEG frames of this call"])
    from PIL import Image

    images = []
    for p in paths:
        with Image.open(p) as image:
            images.append(np.asarray(image.convert("RGB"), np.uint8))
    return dict(base, images=images, source=str(frames), notes=notes + ["JPEG copies (lossy) of the frames"])


def compare_actions(predicted, recorded) -> dict:
    import numpy as np

    a = np.asarray(predicted, np.float64)
    b = np.asarray(recorded, np.float64)
    if a.ndim == 2 and a.shape[1] > STATE_DIM:
        a = a[:, :STATE_DIM]
    if a.shape != b.shape:
        return dict(max_abs=None, mean_abs=None, shape=[list(a.shape), list(b.shape)])
    diff = np.abs(a - b)
    return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()), shape=list(b.shape),
                max_abs_first_step=float(diff[0].max()))  # fmt: skip


def server_module(profile: str, root: Path):
    """``scripts/vla_servers/serve_<profile>.py`` of this checkout, imported by file path."""
    import importlib.util

    path = Path(root) / "scripts/vla_servers" / f"serve_{profile}.py"
    spec = importlib.util.spec_from_file_location(f"cooke_model_check_serve_{profile}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _offline_env(workdir: Path) -> dict:
    """No hub access while loading; remote code modules (MolmoAct2) are copied to a fresh folder. Returns the previous
    values of the changed variables."""
    changed = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if "transformers" not in sys.modules:
        changed["HF_MODULES_CACHE"] = str(Path(workdir) / "hf_modules")
    previous = {k: os.environ.get(k) for k in changed}
    os.environ.update(changed)
    return previous


def _restore_env(previous: dict) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def load_vla(profile: str, model_dir: Path, tokenizer_dir: Path | None, dtype: str, num_steps: int | None, root: Path):
    """The checkpoint behind the benchmark's server class on the CPU: an object with ``act(images, task, state, seed)
    -> (actions [30, 14], seconds)``."""
    module = server_module(profile, root)
    if profile == "pi05":
        return module.Policy(model_dir, tokenizer_dir, dtype, False, num_steps, "cpu")
    return module.Policy(model_dir, dtype, False, num_steps or 10, "cpu")


def run_vla(top, chosen, replay, model, tolerance) -> list[dict]:
    """Each sampled call run again; one report row per call."""
    out = []
    for entry in chosen:
        row = entry["row"]
        item = {k: entry.get(k) for k in ("attempt_id", "task", "mode", "rollout", "layout", "line", "frame_index")}
        item.update(issue=row.get("issue"), seed=row.get("seed"), recorded_infer_s=row.get("infer_s"))
        try:
            inputs = vla_inputs(top, entry, replay)
        except (OSError, ValueError) as error:
            out.append(dict(item, status="error", error=f"{type(error).__name__}: {error}"))
            continue
        item.update(inputs=inputs["inputs"], input_source=inputs["source"], notes=inputs["notes"])
        if inputs["images"] is None:
            out.append(dict(item, status="skipped", error="no inputs of this call in the bundle or the replay"))
            continue
        if inputs["seed"] is None:
            item["notes"] = item["notes"] + ["no recorded seed: the noise differs from the recorded call"]
        started = time.perf_counter()
        try:
            actions, model_s = model.act(inputs["images"], inputs["task"], inputs["state"], inputs["seed"])
        except Exception as error:
            out.append(dict(item, status="error", error=f"{type(error).__name__}: {error}"[:500]))
            continue
        wall = time.perf_counter() - started
        diff = compare_actions(actions, row["actions"])
        exact = inputs["inputs"] == "exact" and inputs["seed"] is not None
        within = None
        if exact and diff["max_abs"] is not None:
            within = diff["max_abs"] <= tolerance
        out.append(dict(item, status="compared" if exact else "report-only", **diff, within_tolerance=within,
                        wall_s=round(wall, 3), model_s=round(float(model_s), 3)))  # fmt: skip
        print(f"  {entry['attempt_id']} {entry['task']} {entry['mode']} issue {item['issue']}: "
              f"{inputs['inputs']}, max |diff| {diff['max_abs']}, {wall:.1f} s", flush=True)  # fmt: skip
    return out


def vla_summary(rows: list[dict], tolerance: float) -> dict:
    compared = [r for r in rows if r.get("status") == "compared"]
    approx = [r for r in rows if r.get("status") == "report-only"]
    over = [r for r in compared if r.get("within_tolerance") is False]
    walls = [r["wall_s"] for r in rows if isinstance(r.get("wall_s"), (int, float))]
    maxes = [r["max_abs"] for r in compared if r.get("max_abs") is not None]
    return dict(
        calls=len(rows),
        exact_inputs=len(compared),
        approximate_inputs=len(approx),
        skipped=sum(r.get("status") == "skipped" for r in rows),
        errors=sum(r.get("status") == "error" for r in rows),
        tolerance=tolerance,
        over_tolerance=len(over),
        largest_max_abs_exact=max(maxes) if maxes else None,
        largest_max_abs_approximate=max((r["max_abs"] for r in approx if r.get("max_abs") is not None), default=None),
        wall_s_per_call=dict(mean=sum(walls) / len(walls), max=max(walls), n=len(walls)) if walls else None,
    )


def token_stats(logits, tokens, temperature: float, chunk: int = 64) -> dict:
    """Per-answer sums over the scored tokens. ``logits[i]`` is the model's next-token logits before ``tokens[i]``.

    At temperature T > 0 (p = softmax(logits / T)): ``sum_logp`` = sum log p(token), ``sum_entropy`` = sum H with
    H = -sum_v p log p, ``sum_var`` = sum Var_{v~p}[log p(v)], ``z`` = (sum_logp + sum_entropy) / sqrt(sum_var).
    Always: ``argmax_fraction`` (the share of tokens that are the most likely one under the raw logits).
    T <= 0 (greedy decoding): only the argmax share and ``n``."""
    import numpy as np

    logits = np.asarray(logits)
    tokens = np.asarray(tokens, np.int64).reshape(-1)
    n = int(tokens.shape[0])
    if logits.ndim != 2 or logits.shape[0] != n:
        raise ValueError(f"logits {logits.shape} for {n} tokens")
    if n and (tokens.min() < 0 or tokens.max() >= logits.shape[1]):
        raise ValueError("a token id is outside the vocabulary")
    hits, sum_lp, sum_h, sum_var, impossible, low = 0, 0.0, 0.0, 0.0, 0, 0
    greedy = temperature is None or float(temperature) <= 0
    for start in range(0, n, chunk):
        x = np.asarray(logits[start : start + chunk], np.float64)
        y = tokens[start : start + chunk]
        rows = np.arange(len(y))
        hits += int(np.sum(np.argmax(x, axis=1) == y))
        if greedy:
            continue
        x = x / float(temperature)
        x = x - np.max(x, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_z = np.log(np.sum(np.exp(x), axis=1, keepdims=True))
            logp = x - log_z
            p = np.exp(logp)
            plogp = np.where(p > 0, p * logp, 0.0)
            plogp2 = np.where(p > 0, p * logp * logp, 0.0)
        h = -np.sum(plogp, axis=1)
        var = np.maximum(np.sum(plogp2, axis=1) - h * h, 0.0)
        lp = logp[rows, y]
        impossible += int(np.sum(~np.isfinite(lp)))
        low += int(np.sum(lp < math.log(1e-4)))
        sum_lp += float(np.sum(lp[np.isfinite(lp)]))
        sum_h += float(np.sum(h))
        sum_var += float(np.sum(var))
    out = dict(n=n, temperature=temperature, argmax_fraction=hits / n if n else None)
    if greedy:
        return dict(out, sum_logp=None, sum_entropy=None, sum_var=None, z=None, impossible_tokens=None)
    z = (sum_lp + sum_h) / math.sqrt(sum_var) if sum_var > 0 and not impossible else None
    return dict(out, sum_logp=sum_lp, sum_entropy=sum_h, sum_var=sum_var, z=z, impossible_tokens=impossible,
                tokens_p_below_1e4=low)  # fmt: skip


def pooled(rows: list[dict], z_limit: float) -> dict:
    """Totals over the scored calls: pooled z = (sum of sum_logp + sum of sum_entropy) / sqrt(sum of sum_var)."""
    scored = [r for r in rows if r.get("status") == "scored"]
    sampled = [r for r in scored if r.get("sum_var") is not None]
    lp = sum(r["sum_logp"] for r in sampled)
    h = sum(r["sum_entropy"] for r in sampled)
    var = sum(r["sum_var"] for r in sampled)
    tokens = sum(r["n"] for r in scored)
    hits = sum(r["argmax_fraction"] * r["n"] for r in scored if r.get("argmax_fraction") is not None)
    impossible = [r for r in sampled if r.get("impossible_tokens")]
    z = (lp + h) / math.sqrt(var) if var > 0 and not impossible else None
    zs = [r["z"] for r in sampled if r.get("z") is not None]
    walls = [r["wall_s"] for r in rows if isinstance(r.get("wall_s"), (int, float))]
    return dict(
        calls=len(rows),
        scored=len(scored),
        skipped=sum(r.get("status") == "skipped" for r in rows),
        errors=sum(r.get("status") == "error" for r in rows),
        tokens=tokens,
        argmax_fraction=hits / tokens if tokens else None,
        pooled_z=z,
        z_limit=z_limit,
        outside_z_limit=sum(abs(v) > z_limit for v in zs) + len(impossible),
        calls_with_zero_probability_tokens=len(impossible),
        z_min=min(zs) if zs else None,
        z_max=max(zs) if zs else None,
        wall_s_per_call=dict(mean=sum(walls) / len(walls), max=max(walls), n=len(walls)) if walls else None,
    )


def _arguments(value):
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else value
        except ValueError:
            return value
    return value


def convert_messages(body: dict, inputs_dir: Path) -> tuple[list, list[str]]:
    """The request's messages for a chat template: text parts kept, image parts (``sha256:<hex>`` references) mapped to
    ``{"type": "image", "path": <file in inputs/>}``, tool-call arguments parsed from JSON. Returns (messages, image
    files in order)."""
    by_sha = {}
    images = []
    if Path(inputs_dir).is_dir():
        for path in sorted(Path(inputs_dir).iterdir()):
            if path.is_file() and not path.is_symlink():
                by_sha[sha256_file(path)] = path

    def part(item):
        if not isinstance(item, dict):
            return dict(type="text", text=str(item))
        kind = item.get("type")
        if kind == "text":
            return dict(type="text", text=str(item.get("text", "")))
        if kind in ("image_url", "input_image", "image"):
            url = item.get("image_url")
            url = url.get("url") if isinstance(url, dict) else (url or item.get("url") or item.get("image"))
            if not isinstance(url, str) or not url.startswith("sha256:"):
                raise ValueError("an image part without a sha256 reference")
            path = by_sha.get(url.split(":", 1)[1])
            if path is None:
                raise ValueError(f"image {url[:23]}... is not in inputs/")
            images.append(str(path))
            return dict(type="image", path=str(path))
        raise ValueError(f"unknown message part type {kind!r}")

    out = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            raise ValueError("a message that is not an object")
        new = {k: v for k, v in message.items() if k in ("role", "name", "tool_call_id")}
        content = message.get("content")
        new["content"] = [part(i) for i in content] if isinstance(content, list) else content
        if message.get("tool_calls"):
            new["tool_calls"] = [_tool_call(c) for c in message["tool_calls"]]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if message.get("role") == "assistant" and isinstance(reasoning, str) and reasoning:
            new["reasoning_content"] = reasoning
        out.append(new)
    return out, images


def _tool_call(call: dict) -> dict:
    function = call.get("function") or {}
    out = dict(
        type="function", function=dict(name=function.get("name"), arguments=_arguments(function.get("arguments")))
    )
    if call.get("id"):
        out["id"] = call["id"]
    return out


def assistant_turn(payload: dict, with_reasoning: bool = True) -> dict:
    """The recorded answer (``choices[0].message``) as an assistant message for the chat template."""
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("the recorded answer has no choices[0]")
    message = choices[0].get("message") or {}
    out = dict(role="assistant", content=message.get("content") or "")
    if message.get("tool_calls"):
        out["tool_calls"] = [_tool_call(c) for c in message["tool_calls"]]
    elif not out["content"]:
        raise ValueError("the recorded answer has neither text nor a tool call")
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if with_reasoning and isinstance(reasoning, str) and reasoning:
        out["reasoning_content"] = reasoning
    return out


MIN_TRANSFORMERS = 5


def require_transformers(minimum: int = MIN_TRANSFORMERS) -> str:
    """The installed transformers version, or a clear error when it is older than ``minimum`` (major version)."""
    import transformers

    version = str(getattr(transformers, "__version__", "0"))
    try:
        major = int(version.split(".")[0])
    except ValueError:
        major = 0
    if major < minimum:
        raise RuntimeError(f"model-check --llm needs transformers >= {minimum} (found {version}); install it in the "
                           "interpreter that runs model-check")
    return version


class TransformersLm:
    """An open-weight causal LM from a load folder with the installed ``transformers`` only (no remote code): its
    chat template renders the prompts, one forward pass gives the logits of the answer positions."""

    def __init__(self, folder: Path, dtype: str = "bfloat16", threads: int | None = None):
        import torch
        import transformers

        require_transformers()
        if threads:
            torch.set_num_threads(int(threads))
        self.torch = torch
        started = time.time()
        common = dict(trust_remote_code=False, local_files_only=True)
        config = transformers.AutoConfig.from_pretrained(str(folder), **common)
        name = (getattr(config, "architectures", None) or [None])[0]
        cls = getattr(transformers, name, None) if isinstance(name, str) else None
        if not isinstance(cls, type):
            raise ValueError(f"architecture {name!r} is not a class of the installed transformers")
        self.model = cls.from_pretrained(
            str(folder), dtype=dict(float32=torch.float32, bfloat16=torch.bfloat16)[dtype], use_safetensors=True,
            **common,
        ).eval()  # fmt: skip
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(folder), **common)
        self.processor = None
        if (Path(folder) / "preprocessor_config.json").is_file() or (Path(folder) / "processor_config.json").is_file():
            try:
                self.processor = transformers.AutoProcessor.from_pretrained(str(folder), **common)
            except (OSError, ValueError, TypeError):
                self.processor = None
        self.takes_images = self.processor is not None and getattr(self.processor, "image_processor", None) is not None
        self.threads = torch.get_num_threads()
        self.load_s = time.time() - started
        self.architecture = name

    def render(self, messages, tools, add_generation_prompt: bool) -> str:
        owner = self.processor if self.processor is not None else self.tokenizer
        return owner.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=add_generation_prompt, tokenize=False
        )

    def encode(self, prompt: str, full: str, images: list) -> tuple[list[int], int, dict]:
        torch = self.torch
        if images:
            from PIL import Image

            pictures = [Image.open(p).convert("RGB") for p in images]
            full_in = self.processor(text=[full], images=pictures, return_tensors="pt")
            prompt_in = self.processor(text=[prompt], images=pictures, return_tensors="pt")
            ids = full_in["input_ids"][0].tolist()
            head = prompt_in["input_ids"][0].tolist()
            if ids[: len(head)] != head:
                raise ValueError("the prompt's tokens are not a prefix of the full conversation's tokens")
            return ids, len(head), dict(full_in)
        head = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids = self.tokenizer(full, add_special_tokens=False)["input_ids"]
        if ids[: len(head)] != head:
            ids = head + self.tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
        return ids, len(head), dict(input_ids=torch.tensor([ids]))

    def answer_logits(self, inputs: dict, n_prompt: int, n_total: int):
        """Logits [n_total - n_prompt, V] (float32 numpy): row i predicts token n_prompt + i."""
        torch = self.torch
        keep = n_total - n_prompt + 1
        with torch.inference_mode():
            try:
                out = self.model(**inputs, logits_to_keep=keep)
                logits = out.logits[0, -keep:-1]
            except TypeError:
                out = self.model(**inputs)
                logits = out.logits[0, n_prompt - 1 : n_total - 1]
        return logits.float().cpu().numpy()


def score_call(lm, body: dict, payload: dict, inputs_dir: Path, with_reasoning: bool = True) -> dict:
    """One recorded robot call scored by ``lm`` (TransformersLm or a stand-in with the same methods)."""
    messages, images = convert_messages(body, inputs_dir)
    if images and not getattr(lm, "takes_images", False):
        return dict(status="skipped", error=f"{len(images)} image(s) in the request; this checkpoint takes text only")
    answer = assistant_turn(payload, with_reasoning)
    tools = body.get("tools") or None
    prompt = lm.render(messages, tools, True)
    full = lm.render(messages + [answer], tools, False).rstrip()
    if not full.startswith(prompt):
        return dict(status="skipped", error="the chat template does not render the prompt as a prefix of the answer")
    ids, n_prompt, inputs = lm.encode(prompt, full, images)
    if n_prompt >= len(ids):
        return dict(status="skipped", error="the answer renders to no tokens")
    logits = lm.answer_logits(inputs, n_prompt, len(ids))
    temperature = body.get("temperature", 1.0)
    temperature = 1.0 if temperature is None else float(temperature)
    stats = token_stats(logits, ids[n_prompt:], temperature)
    answer_text = full[len(prompt) :]
    reasoning = answer.get("reasoning_content")
    return dict(
        status="scored",
        prompt_tokens=n_prompt,
        images=len(images),
        top_p=body.get("top_p"),
        top_k=body.get("top_k"),
        model=body.get("model"),
        answer_kind="tool_call" if answer.get("tool_calls") else "text",
        reasoning_scored=bool(reasoning) and reasoning[:200] in answer_text,
        **stats,
    )


def run_llm(top: Path, chosen: list[dict], lm, with_reasoning: bool) -> list[dict]:
    out = []
    for entry in chosen:
        item = {k: entry[k] for k in ("attempt_id", "task", "mode", "rollout", "layout", "call")}
        layout = Path(top) / entry["layout"]
        started = time.perf_counter()
        try:
            request = read_line(layout / "requests" / "calls.jsonl", entry["request_line"])
            response = read_line(layout / "requests" / "calls.jsonl", entry["response_line"])
            result = score_call(lm, request["request"], response["response"], layout / "inputs", with_reasoning)
            result["recorded_latency_s"] = response.get("latency_s")
        except Exception as error:
            result = dict(status="error", error=f"{type(error).__name__}: {error}"[:500])
        result["wall_s"] = round(time.perf_counter() - started, 3)
        out.append(dict(item, **result))
        print(f"  {entry['attempt_id']} {entry['task']} {entry['mode']} call {entry['call']}: {result['status']}"
              f" z {result.get('z')}, argmax {result.get('argmax_fraction')}, {result['wall_s']} s", flush=True)  # fmt: skip
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py model-check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--bundle-dir", type=Path, required=True, help="an unpacked bundle (the folder with manifest.json)")
    ap.add_argument("--checkpoint", type=Path, required=True, help="the checkpoint folder (safetensors + JSON/text)")
    kind = ap.add_mutually_exclusive_group(required=True)
    kind.add_argument("--vla-profile", choices=VLA_PROFILES, help="re-run sampled VLA calls with this server code")
    kind.add_argument("--llm", action="store_true", help="score sampled robot agent calls with an open-weight LM")
    ap.add_argument("--tokenizer", type=Path, help="pi05: the PaliGemma tokenizer folder (checked as the checkpoint)")
    ap.add_argument("--trusted-code", type=Path, help="molmoact2: folder with the official snapshot's *.py files")
    ap.add_argument("--replay", type=Path, help="VLA: a replay output folder with <attempt_id>/.../vla_requests/*.npz")
    ap.add_argument("--calls", type=int, default=20, help="how many recorded calls to sample (default 20)")
    ap.add_argument("--seed", type=int, help="sampling seed (default: from the sha256 of manifest.json)")
    ap.add_argument("--tolerance", type=float, default=0.01, help="VLA exact inputs: largest |difference| (rad)")
    ap.add_argument("--z-limit", type=float, default=4.0, help="LLM: count the calls with |z| above this (default 4)")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), help="weights dtype (default: the server's default)")
    ap.add_argument("--num-steps", type=int, help="VLA flow steps (default: the checkpoint's)")
    ap.add_argument("--threads", type=int, help="CPU threads for torch (default: torch's choice)")
    ap.add_argument("--no-reasoning", action="store_true", help="LLM: leave the recorded reasoning text out")
    ap.add_argument("--workdir", type=Path, help="where the temporary load folder is made (default: the temp folder)")
    ap.add_argument("--out", type=Path, required=True, help="the report (JSON)")
    return ap


def _write(path: Path, report: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=1, default=str) + "\n")
    temporary.replace(path)


def main(argv=None, vla_loader=None, llm_loader=None, known_architecture=None) -> int:
    """``vla_loader(profile, model_dir, tokenizer_dir, dtype, num_steps, root)`` and ``llm_loader(folder, dtype,
    threads)`` replace the real loaders (tests); ``known_architecture(name) -> bool`` replaces the transformers
    lookup."""
    a = parser().parse_args(argv)
    mode = a.vla_profile or "llm"
    dtype = a.dtype or DEFAULT_DTYPE[mode]
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report = dict(format=FORMAT, mode=mode, started_utc=started_utc, bundle_dir=str(a.bundle_dir),
                  checkpoint=str(a.checkpoint), dtype=dtype)  # fmt: skip
    try:
        top = bundle_top(a.bundle_dir)
        manifest_sha = sha256_file(top / MANIFEST)
        seed = a.seed if a.seed is not None else default_seed(top)
        candidates = vla_candidates(top) if a.vla_profile else agent_candidates(top)
    except (OSError, ValueError) as error:
        report.update(status="unreadable input", error=f"{type(error).__name__}: {error}")
        _write(a.out, report)
        print(f"model-check: {report['error']}", file=sys.stderr)
        return EXIT_INPUT
    report.update(manifest_sha256=manifest_sha, sampling_seed=seed, candidates=len(candidates))
    scans = dict(checkpoint=scan_checkpoint(a.checkpoint, mode, known_architecture))
    if a.vla_profile == "pi05":
        scans["tokenizer"] = (
            scan_checkpoint(a.tokenizer, "tokenizer")
            if a.tokenizer
            else dict(ok=False, problems=["--tokenizer is needed for pi05"])
        )
    if a.vla_profile == "molmoact2":
        scans["trusted_code"] = (
            scan_trusted_code(a.trusted_code)
            if a.trusted_code
            else dict(ok=False, problems=["--trusted-code is needed for molmoact2"])
        )
    report["files"] = {k: {x: v.get(x) for x in ("ok", "problems", "notes", "files", "sha256") if x in v}
                       for k, v in scans.items()}  # fmt: skip
    refused = [f"{k}: {p}" for k, v in scans.items() for p in v["problems"]]
    if refused:
        report.update(status="refused", reasons=refused)
        _write(a.out, report)
        print("model-check: refused before loading\n  " + "\n  ".join(refused[:40]))
        return EXIT_REFUSED
    chosen = sample(candidates, a.calls, seed)
    report["calls_requested"] = a.calls
    if not chosen:
        report.update(status="nothing to sample", error="no recorded calls of this kind in the counted attempts")
        _write(a.out, report)
        print(f"model-check: {report['error']}")
        return EXIT_INPUT
    work = Path(tempfile.mkdtemp(prefix="cooke-model-check-", dir=a.workdir))
    previous_env = _offline_env(work)
    try:
        trusted = a.trusted_code if a.vla_profile == "molmoact2" else None
        folder = build_load_folder(scans["checkpoint"], work / "checkpoint", trusted)
        tokenizer = build_load_folder(scans["tokenizer"], work / "tokenizer") if "tokenizer" in scans else None
        t0 = time.time()
        if a.vla_profile:
            from cooke.submission.common import repo_root

            if a.threads:
                os.environ["OMP_NUM_THREADS"] = str(a.threads)
                try:
                    import torch

                    torch.set_num_threads(int(a.threads))
                except ImportError:
                    pass
            model = (vla_loader or load_vla)(a.vla_profile, folder, tokenizer, dtype, a.num_steps, repo_root())
        else:
            model = (llm_loader or TransformersLm)(folder, dtype, a.threads)
        report["load_s"] = round(time.time() - t0, 1)
        report["threads"] = getattr(model, "threads", None) or _torch_threads()
        print(f"model-check: {mode}, {len(chosen)} of {len(candidates)} recorded calls (seed {seed}), "
              f"loaded in {report['load_s']} s", flush=True)  # fmt: skip
        if a.vla_profile:
            rows = run_vla(top, chosen, a.replay, model, a.tolerance)
            summary = vla_summary(rows, a.tolerance)
        else:
            rows = run_llm(top, chosen, model, not a.no_reasoning)
            summary = pooled(rows, a.z_limit)
    except Exception as error:
        report.update(status="error", error=f"{type(error).__name__}: {error}"[:2000], peak_rss_gib=peak_rss_gib())
        _write(a.out, report)
        print(f"model-check: {report['error']}", file=sys.stderr)
        return EXIT_INPUT
    finally:
        _restore_env(previous_env)
        shutil.rmtree(work, ignore_errors=True)
    report.update(status="done", calls=rows, summary=summary, peak_rss_gib=peak_rss_gib(),
                  finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))  # fmt: skip
    _write(a.out, report)
    print(json.dumps(dict(summary=summary, peak_rss_gib=report["peak_rss_gib"], load_s=report["load_s"]), indent=1))
    if a.vla_profile and (summary["over_tolerance"] or summary["errors"]):
        return EXIT_OVER
    return EXIT_OK


def _torch_threads():
    torch = sys.modules.get("torch")
    return torch.get_num_threads() if torch is not None else None


if __name__ == "__main__":
    sys.exit(main())
