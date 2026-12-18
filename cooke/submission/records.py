"""What a rollout's own records say about the robot's thinking time and the recorded simulator states.

Robot timing (``timing_summary``): every robot call is a row of the run's ``trace.jsonl`` (model_robot: ``kind``
``decision``; a VLA: ``vla_call``) with ``t_issue`` (sim time the call was asked, run clock), ``t_apply`` (sim time its
answer took effect), ``latency_s`` (the thinking time charged: the model's measured latency, or a VLA profile's fixed
charge) and ``timing`` (``free`` or ``charged``). The rule (model_robot.due):

- latency-free (``free``): the world waits for the answer, so it takes effect when it was asked
  (``t_apply == t_issue``);
- latency-aware (``charged``): the world keeps going, and the answer takes effect no earlier than
  ``t_issue + latency_s``.

Every call is checked (to the records' rounding, ``TOLERANCE_S``), and the summary (counts, total and median thinking
time, the largest wait past the due time) is recomputed by the checker and compared with the team's.

States (``states_summary``): each recorded ``states/`` folder (``manifest.json`` and its ``chunk-*.npz``) is read with
``np.load(allow_pickle=False)`` after its zip members' sizes are checked. Checked: the manifest's chunks are the
folder's files, every per-frame array has one row per frame, time increases at the recording rate, values are finite,
and the recording spans the episode (``last_time_s - time_origin_s`` is the episode's ``sim_s``). The physics hash
(time, qpos, qvel, act, ctrl, mocap, eq_active over all frames: verify_refs' ``physics_sha256``) is recorded, so the
videos rendered later are made from the very states that were scored.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import zipfile

TOLERANCE_S = 2e-3
CALL_KINDS = ("decision", "vla_call")
PHYSICS_KEYS = ("time", "qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "eq_active")
CHUNK = re.compile(r"^chunk-\d{5}\.npz$")
MAX_MEMBER_BYTES = 1 << 30
MAX_TRACE_BYTES = 1 << 30


def _num(x):
    return float(x) if type(x) in (int, float) and math.isfinite(x) else None


def action_service_failed(seed_folder: Path) -> bool:
    return any(p.is_file() for p in seed_folder.glob("**/model_policy/*/vla_service_error.json"))


def episode_folder(seed_folder: Path) -> Path | None:
    hits = sorted(
        (p for p in Path(seed_folder).rglob("episode.json") if "source" not in p.relative_to(seed_folder).parts),
        key=lambda p: (len(p.parts), str(p)),
    )
    return hits[0].parent if hits else None


def robot_calls(seed_folder: Path) -> list[dict]:
    """Every robot call row (decision / vla_call) of every trace.jsonl under the rollout, in file order."""
    rows = []
    for path in sorted(Path(seed_folder).rglob("trace.jsonl")):
        if "source" in path.relative_to(seed_folder).parts or path.is_symlink():
            continue
        if path.stat().st_size > MAX_TRACE_BYTES:
            raise ValueError(f"{path.name}: over {MAX_TRACE_BYTES} bytes")
        with open(path, encoding="utf-8", errors="replace") as stream:
            for n, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path.name}, line {n}: unreadable trace record") from error
                if isinstance(row, dict) and row.get("kind") in CALL_KINDS:
                    rows.append(dict(row, _file=str(path.relative_to(seed_folder)), _line=n))
    return rows


def timing_summary(seed_folder: Path, mode_timing: str, vla_charge_s: float | None = None) -> dict:
    """The robot's per-call timing, checked against ``mode_timing`` (``free`` or ``charged``): {calls, decisions,
    vla_calls, timing, thinking_s (total charged), median_latency_s, max_latency_s, max_wait_past_due_s, problems}."""
    rows = robot_calls(seed_folder)
    problems, lat, waits, timings = [], [], [], set()
    for row in rows:
        where = f"{row['_file']}:{row['_line']} {row['kind']} {row.get('k')}"
        t_issue, t_apply, latency = _num(row.get("t_issue")), _num(row.get("t_apply")), _num(row.get("latency_s"))
        timing = row.get("timing")
        mode = timing[0] if isinstance(timing, list) and timing else None
        timings.add(mode)
        if None in (t_issue, t_apply, latency):
            problems.append(f"{where}: no t_issue, t_apply or latency_s")
            continue
        if mode != mode_timing:
            problems.append(f"{where}: timing {mode!r}, the mode's is {mode_timing!r}")
        if (row["kind"] == "vla_call" and vla_charge_s is not None and not row.get("error")
                and abs(latency - vla_charge_s) > TOLERANCE_S):
            problems.append(f"{where}: VLA charge {latency} s differs from the profile {vla_charge_s} s")
        if latency < 0 or t_apply + TOLERANCE_S < t_issue:
            problems.append(f"{where}: negative latency or applied before it was asked")
        if mode_timing == "free" and abs(t_apply - t_issue) > TOLERANCE_S:
            problems.append(f"{where}: latency-free, but applied {t_apply - t_issue:.3f} s after it was asked")
        if mode_timing == "charged":
            due = t_issue + latency
            if t_apply + TOLERANCE_S < due:
                problems.append(f"{where}: applied at {t_apply:.3f} s, before its due time {due:.3f} s")
            waits.append(max(0.0, t_apply - due))
        lat.append(latency)
    return dict(
        calls=len(rows),
        decisions=sum(r["kind"] == "decision" for r in rows),
        vla_calls=sum(r["kind"] == "vla_call" for r in rows),
        timing=sorted(t for t in timings if isinstance(t, str)),
        thinking_s=round(sum(lat), 6) if lat else 0.0,
        median_latency_s=statistics.median(lat) if lat else None,
        max_latency_s=max(lat) if lat else None,
        max_wait_past_due_s=round(max(waits), 6) if waits else None,
        problems=problems[:50],
        n_problems=len(problems),
    )


def _npz_arrays(path: Path, member_limit: int):
    """Read numeric arrays only after checking declared shapes and the total expanded size."""
    import math
    import numpy as np

    import struct
    trailer = struct.Struct("<4s4H2IH")
    with path.open("rb") as raw:
        raw.seek(-trailer.size, 2)
        start = raw.tell()
        signature, disk, directory_disk, count, total, size, offset, comment = trailer.unpack(raw.read(trailer.size))
        if (signature != b"PK\x05\x06" or disk or directory_disk or count != total or not 0 < count <= 128
                or size > 1 << 20 or offset + size != start or comment):
            raise ValueError(f"{path.name}: unsupported state archive directory")
    with zipfile.ZipFile(path) as z:
        items = z.infolist()
        names = set()
        if len(items) > 128 or sum(item.file_size for item in items) > member_limit:
            raise ValueError(f"{path.name}: expanded state chunk exceeds its limit")
        for item in items:
            if (item.flag_bits & 1 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*\.npy", item.filename)
                    or item.filename in names):
                raise ValueError(f"{path.name}: invalid or duplicate state array")
            names.add(item.filename)
            with z.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"{path.name}: unsupported numeric recording format")
                if (dtype.kind not in "fiub" or len(shape) > 32 or any(dim < 0 for dim in shape)
                        or math.prod(shape) * dtype.itemsize != item.file_size - stream.tell()):
                    raise ValueError(f"{path.name}: invalid numeric array shape or dtype")
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def states_summary(seed_folder: Path, state_hz: float, member_limit: int = MAX_MEMBER_BYTES) -> dict:
    """{folders: {relative states folder: {frames, t_first, t_last, physics_sha256}}, problems}."""
    import numpy as np

    seed_folder = Path(seed_folder)
    episode = episode_folder(seed_folder)
    sim_s = None
    if episode is not None:
        try:
            doc = json.loads((episode / "episode.json").read_text())
            sim_s = _num(doc.get("sim_s")) or _num((doc.get("M3_time") or {}).get("sim_s"))
        except (OSError, ValueError, AttributeError):
            pass
    out, problems = {}, []
    folders = sorted(
        p.parent
        for p in seed_folder.rglob("states/manifest.json")
        if "source" not in p.relative_to(seed_folder).parts and not p.is_symlink()
    )
    if len(folders) != 1 or episode is None or folders[0] != episode / "states":
        problems.append("expected the one recorded state series belonging to this episode")
    if sim_s is None or sim_s <= 0:
        problems.append("missing or invalid episode duration")
    for folder in folders:
        rel = str(folder.relative_to(seed_folder))
        try:
            manifest = json.loads((folder / "manifest.json").read_text())
            chunks = manifest.get("chunks") or []
            if not chunks or _num(manifest.get("state_hz")) != state_hz:
                raise ValueError("missing chunks or a different recording rate")
            if chunks != [f"chunk-{i:05d}.npz" for i in range(len(chunks))]:
                raise ValueError("recorded chunks must cover their sequence in order")
            if not all(isinstance(c, str) and CHUNK.match(c) for c in chunks):
                raise ValueError("manifest chunk names are not chunk-NNNNN.npz")
            files = sorted(p.name for p in folder.glob("chunk-*.npz"))
            if files != sorted(chunks):
                raise ValueError(f"manifest lists {len(chunks)} chunks, the folder holds {len(files)}")
            fields = manifest.get("data_fields") or []
            if not set(PHYSICS_KEYS[1:]).issubset(fields):
                raise ValueError("missing standard physics fields in the state manifest")
            per_key, frames = {}, 0
            times = []
            for name in chunks:
                arrays = _npz_arrays(folder / name, member_limit)
                if "time" not in arrays:
                    raise ValueError(f"{name}: no time array")
                if arrays["time"].ndim != 1 or not len(arrays["time"]):
                    raise ValueError(f"{name}: expected a nonempty one-dimensional time series")
                n = len(arrays["time"])
                frames += n
                times.append(np.asarray(arrays["time"], np.float64))
                for key in PHYSICS_KEYS:
                    if key in arrays:
                        a = arrays[key]
                        if a.dtype.kind not in "fiub":
                            raise ValueError(f"{name}/{key}: dtype {a.dtype} is not numeric")
                        if len(a) != n:
                            raise ValueError(f"{name}/{key}: {len(a)} rows for {n} frames")
                        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
                            raise ValueError(f"{name}/{key}: non-finite values")
                        per_key.setdefault(key, []).append(np.ascontiguousarray(a).tobytes())
                for field in fields:
                    if field in arrays and (arrays[field].ndim == 0 or len(arrays[field]) != n):
                        raise ValueError(f"{name}/{field}: missing recorded frames")
                missing = [f for f in fields if f not in arrays]
                if missing:
                    raise ValueError(f"{name}: no {missing}")
            t = np.concatenate(times) if times else np.zeros(0)
            if manifest.get("frames") is not None and manifest["frames"] != frames:
                problems.append(f"{rel}: manifest says {manifest['frames']} frames, the chunks hold {frames}")
            if len(t) > 1:
                step = np.diff(t)
                expected = 1.0 / float(state_hz)
                if np.any(step <= 0):
                    problems.append(f"{rel}: time does not increase")
                elif np.any(step > 1.5 * expected) or np.any(step[:-1] < 0.75 * expected):
                    problems.append(f"{rel}: an interval is outside the recording cadence ({expected:.3f} s)")
            origin = _num(manifest.get("time_origin_s"))
            if not len(t) or origin is None or abs(float(t[0]) - origin) > TOLERANCE_S:
                raise ValueError("first frame disagrees with the recorded time origin")
            span = float(t[-1]) - origin if len(t) else None
            if sim_s is not None and span is not None and folder.parent == episode:
                if abs(span - sim_s) > 1.5 / float(state_hz):
                    problems.append(f"{rel}: the states span {span:.3f} s, the episode {sim_s:.3f} s")
            digest = hashlib.sha256()
            for key in sorted(per_key):
                digest.update(key.encode() + b"\0" + hashlib.sha256(b"".join(per_key[key])).hexdigest().encode())
            out[rel] = dict(
                frames=frames,
                t_first=float(t[0]) if len(t) else None,
                t_last=float(t[-1]) if len(t) else None,
                time_origin_s=origin,
                physics_sha256=digest.hexdigest(),
            )
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            problems.append(f"{rel}: {type(error).__name__}: {error}")
    return dict(folders=out, episode_sim_s=sim_s, problems=problems)


def timing_against_states(timing_rows: list[dict], states: dict, origin_pad_s: float = 1.0) -> list[str]:
    """Each robot call's sim times fall inside the recorded states of its episode (run clock + time origin)."""
    spans = [(v["time_origin_s"], v["t_first"], v["t_last"]) for v in states.get("folders", {}).values() if v["t_last"]]
    if not spans or not timing_rows:
        return []
    origin, first, last = max(spans, key=lambda s: s[2] - s[0])
    out = []
    for row in timing_rows:
        t_issue = _num(row.get("t_issue"))
        if t_issue is not None and origin + t_issue < first - TOLERANCE_S:
            out.append(f"{row['kind']} {row.get('k')}: asked before the recorded run")
        t_apply = _num(row.get("t_apply"))
        if t_apply is not None and origin + t_apply > last + origin_pad_s:
            out.append(f"{row['kind']} {row.get('k')}: applied at {t_apply:.3f} s, after the recorded states end")
    return out[:20]
