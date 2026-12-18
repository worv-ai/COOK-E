#!/usr/bin/env python3
"""Digest of one reference episode tar (standard library only; no numpy, no repository code).

    python3 -I refdigest.py digest --tar run.tar --name cn-solo --seed 0 --out digest.json [--traj DIR]
                                   [--commit SHA --run TOKEN]

digest.json holds
  commit    the commit the episode ran at and run, the token of the ref_run.sh run that made it (its commit.txt says
            the same; `check` fails an episode where they differ)
  outcome   sim_s, success, completion time (task-specific field, when the episode records one)
  states    per recorded states/ folder: frame count, sha256 of each array concatenated over all chunks (data bytes
            only: zip timestamps and chunk boundaries do not count), one 'physics' hash over time/qpos/qvel/act/ctrl/
            mocap/eq_active and one 'render' hash over the rest (geom_rgba_* ...)
  models    sha256 of every .mjb
  files     sha256 + size of every other file (raw bytes) and, for text files, of the text with run-specific tokens
            (job ids in run-<id>, node-local clone paths, host names) replaced, so wall-clock-only differences stand out
--traj DIR writes <label>.f64.gz per states folder: rows x (1 + nq) little-endian float64 (time, qpos), for the
max |qpos| difference between two machines (refdigest.py is the only reader).
"""

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import struct
import sys
import tarfile
import zipfile
from pathlib import Path

BUDGET_MARKERS = re.compile(rb"out of planning time|budget_exhausted|planning_wall_or_exit_budget|\"wall_cap\"|"
                            rb"\"wall_limit\"|no-memory")
PHYSICS_KEYS = ("time", "qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "eq_active")
TEXT_SUFFIXES = (".json", ".jsonl", ".yaml", ".yml", ".xml", ".md", ".txt", ".log", ".csv", ".tsv")
TOKEN_RES = [
    (re.compile(rb"run-\d+"), b"run-JOB"),
    (re.compile(rb"/[^\s\"']*/(hrc-claude|verify-refs)-[A-Za-z0-9]+"), b"/WORK/JOB"),
    (re.compile(rb"(hrc-claude|verify-refs)-[A-Za-z0-9]+"), b"JOB"),
    (re.compile(rb"(DGX-H100-\d+|A100-[A-Za-z]+)"), b"HOST"),
    (re.compile(rb"phys-\d+"), b"phys-JOB"),
]


def norm_path(name):
    """Tar member path without the run-specific job id (run-<digits> -> run-JOB)."""
    return re.sub(r"run-\d+", "run-JOB", name)


LOCAL_RUN_DIR = re.compile(r"(^|/)run-local[0-9]*(?=/|$)")


def canonical_local_path(name):
    return LOCAL_RUN_DIR.sub(r"\1run-JOB", name)


def canonical_local_members(members):
    """Map the runner's local job directory to the same label as a Slurm recording."""
    result = {}
    for name, value in members.items():
        key = canonical_local_path(name)
        if key in result:
            raise ValueError(f"two recording paths refer to {key}")
        result[key] = value
    return result


def canonical_digest(digest):
    for section in ("states", "models", "files", "episodes", "budget_hits"):
        if section in digest:
            digest[section] = canonical_local_members(digest[section])
    if digest.get("episode_json"):
        digest["episode_json"] = canonical_local_path(digest["episode_json"])
    return digest


def parse_npy(buf):
    """(descr, shape, data bytes) of one .npy (format versions 1-3)."""
    if buf[:6] != b"\x93NUMPY":
        raise ValueError("not an npy")
    major = buf[6]
    if major == 1:
        hlen = struct.unpack("<H", buf[8:10])[0]
        start = 10
    else:
        hlen = struct.unpack("<I", buf[8:12])[0]
        start = 12
    header = buf[start:start + hlen].decode("latin1")
    descr = re.search(r"'descr':\s*'([^']*)'", header).group(1)
    shape_txt = re.search(r"'shape':\s*\(([^)]*)\)", header).group(1)
    shape = tuple(int(x) for x in shape_txt.replace(" ", "").split(",") if x)
    if "True" in re.search(r"'fortran_order':\s*(\w+)", header).group(1):
        raise ValueError("fortran-order arrays are not supported")
    return descr, shape, buf[start + hlen:]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def outcome(ep):
    sim = ep.get("sim_s")
    if sim is None:
        sim = (ep.get("M3_time") or {}).get("sim_s")
    ok = ep.get("success", ep.get("M1_success"))
    if ok is None:
        ok = (ep.get("verdict") or {}).get("exact_success")
    done = None
    for path in (("success_hold", "since_s"), ("activity", "actors", "human", "completion_elapsed_s"),
                 ("M3_time", "completion_s"), ("completion_s",), ("done_at_s",)):
        v = ep
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            done = dict(field=".".join(path), value=v)
            break
    return dict(sim_s=sim, success=ok, completion=done)


def members(src):
    """(relative name, bytes) of every regular file in a tar or below a directory (the directory's own name first,
    as in the tar: <NAME>/seed-N/...)."""
    src = Path(src)
    if src.is_dir():
        for p in sorted(src.rglob("*")):
            if p.is_file() and not p.is_symlink():
                yield f"{src.name}/{p.relative_to(src).as_posix()}", p.read_bytes
        return
    with tarfile.open(src) as t:
        for m in t.getmembers():
            if m.isfile():
                yield m.name, (lambda m=m: t.extractfile(m).read())


def digest_tar(tar_path, name, seed, traj_dir=None, commit=None, run=None):
    states = {}
    files, models, episodes, budget_hits = {}, {}, [], {}
    for mname, read in members(tar_path):
        if "/source/" in mname:
            continue
        data = read()
        key = norm_path(mname)
        if "/states/" in mname and mname.endswith(".npz"):
            folder, chunk = key.rsplit("/states/", 1)
            states.setdefault(folder + "/states", {})[chunk] = data
            continue
        if mname.endswith(".mjb"):
            models[key] = dict(sha256=sha(data), size=len(data))
            continue
        row = dict(sha256=sha(data), size=len(data))
        if not mname.endswith((".py", ".xml", ".yaml", ".md", ".sh")):
            hits = BUDGET_MARKERS.findall(data)
            if hits:
                budget_hits[key] = sorted(set(h.decode() for h in hits))
        if mname.endswith(TEXT_SUFFIXES):
            canon = data
            for rx, rep in TOKEN_RES:
                canon = rx.sub(rep, canon)
            row["sha256_canon"] = sha(canon)
        files[key] = row
        if mname.endswith("/episode.json"):
            try:
                episodes.append((key, json.loads(data)))
            except ValueError:
                pass
    out = dict(name=name, seed=int(seed), tar=str(tar_path), episodes={}, states={}, models=models, files=files,
               budget_hits=budget_hits, commit=commit, run=run)
    for key, ep in episodes:
        out["episodes"][key] = outcome(ep)
    main = sorted((k for k, v in out["episodes"].items() if v["sim_s"] is not None), key=lambda k: (k.count("/"), k))
    out["outcome"] = out["episodes"][main[0]] if main else dict(sim_s=None, success=None, completion=None)
    out["episode_json"] = main[0] if main else None
    for folder, chunks in sorted(states.items()):
        per_key, info = {}, {}
        for chunk in sorted(chunks):
            with zipfile.ZipFile(io.BytesIO(chunks[chunk])) as z:
                for member in z.namelist():
                    k = member[:-4] if member.endswith(".npy") else member
                    descr, shape, data = parse_npy(z.read(member))
                    per_key.setdefault(k, []).append(data)
                    inf = info.setdefault(k, dict(descr=descr, tail=list(shape[1:]), rows=0))
                    inf["rows"] += shape[0] if shape else 1
        hashes = {k: sha(b"".join(v)) for k, v in per_key.items()}
        phys = hashlib.sha256()
        rend = hashlib.sha256()
        for k in sorted(hashes):
            (phys if k in PHYSICS_KEYS else rend).update(k.encode() + b"\0" + hashes[k].encode())
        frames = info.get("time", {}).get("rows")
        task = hashlib.sha256()
        for k in sorted(hashes):
            if k not in PHYSICS_KEYS and info[k]["rows"] == frames:
                task.update(k.encode() + b"\0" + hashes[k].encode())
        row = dict(chunks=len(chunks), frames=frames, physics_sha256=phys.hexdigest(), render_sha256=rend.hexdigest(),
                   task_state_sha256=task.hexdigest(),
                   arrays={k: dict(info[k], sha256=hashes[k]) for k in sorted(hashes)})
        if "time" in per_key:
            tb = b"".join(per_key["time"])
            n = len(tb) // 8
            if n:
                row["t_first"], row["t_last"] = struct.unpack("<d", tb[:8])[0], struct.unpack("<d", tb[-8:])[0]
        if traj_dir is not None and "time" in per_key and "qpos" in per_key and info["qpos"]["descr"] == "<f8":
            nq = info["qpos"]["tail"][0] if info["qpos"]["tail"] else 1
            tb, qb = b"".join(per_key["time"]), b"".join(per_key["qpos"])
            rows = len(tb) // 8
            buf = io.BytesIO()
            for i in range(rows):
                buf.write(tb[8 * i:8 * i + 8])
                buf.write(qb[8 * nq * i:8 * nq * (i + 1)])
            label = re.sub(r"[^A-Za-z0-9_.-]+", "_", folder)
            traj_dir.mkdir(parents=True, exist_ok=True)
            with gzip.open(traj_dir / f"{label}.f64.gz", "wb", compresslevel=6) as g:
                g.write(buf.getvalue())
            row["traj"] = dict(file=f"{label}.f64.gz", rows=rows, cols=1 + nq)
        out["states"][folder] = row
    return canonical_digest(out)



TASK_OF = {"sw": "sandwich", "cn": "canape", "cl": "cleanup", "fr": "fruit-skewer", "sm": "smores"}


def load_set(folder):
    """{(name, seed): (digest, run folder)} of one run set (<name>-s<seed>/digest.json)."""
    out = {}
    for d in sorted(Path(folder).glob("*-s*/digest.json")):
        g = canonical_digest(json.loads(d.read_text()))
        out[(g["name"], int(g["seed"]))] = (g, d.parent)
    return out


def load_scores(paths):
    """{(set, task, seed, condition): score row} from refscore.py outputs (rows scored against their own set).

    A score file that is missing, empty, not JSON or not a list of rows stops with an error: scores that were asked
    for must be there."""
    out = {}
    for p in paths or []:
        try:
            rows = json.loads(Path(p).read_text())
        except (OSError, ValueError) as e:
            raise SystemExit(f"score file {p}: cannot read it ({type(e).__name__}: {e})")
        if not isinstance(rows, list) or not rows:
            raise SystemExit(f"score file {p}: no score rows (run verify_refs score first)")
        for r in rows:
            out[(r["set"], r["task"], int(r["seed"]), r["condition"])] = r
    return out


def commit_of(path):
    """The commit (first word of the first line) recorded in a commit.txt, or None."""
    try:
        words = Path(path).read_text().split()
    except OSError:
        return None
    return words[0] if words else None


def run_of(path):
    """The run token in an attempt's commit.txt ("<commit> run <token> variant ..."), or None."""
    try:
        words = Path(path).read_text().split()
    except OSError:
        return None
    return words[words.index("run") + 1] if "run" in words[:-1] else None


def score_attempts_bad(out, name, seed, sc):
    """Why a score row does not count for episode ``name`` seed ``seed`` of run set ``out``, or None: the row must
    record the attempts it was scored from (refscore.py: run, inputs.solo, inputs.pair), and they must be the
    episodes' current attempts (a scorer that ran while `run --force` replaced an episode scored the old one)."""
    short = name.split("-")[0]
    now = dict(run=run_of(Path(out) / f"{name}-s{seed}" / "commit.txt"),
               solo=run_of(Path(out) / f"{short}-solo-s{seed}" / "commit.txt"),
               pair=run_of(Path(out) / f"{short}-pair-s{seed}" / "commit.txt"))
    got = dict(run=sc.get("run"), **{k: (sc.get("inputs") or {}).get(k) for k in ("solo", "pair")})
    if sc.get("ref_set", sc.get("set")) != sc.get("set"):
        return f"scored against another set's references ({sc.get('ref_set')})"
    if not all(got.values()):
        return "the score row does not record the attempts it was scored from (rescore with this verify_refs)"
    diff = [f"{k} {got[k]}, now {now[k]}" for k in ("run", "solo", "pair") if got[k] != now[k]]
    if diff:
        return f"scored from other attempts than the episodes' current ones ({'; '.join(diff)}): rescore"
    return None


@contextlib.contextmanager
def set_lock(out, snapshot=False):
    """Hold run set ``out``'s .lock shared while check or publish reads it: the digests, links, attempt ids and
    scores then come from one state of the set. `run` takes the lock exclusively to switch an episode to a new attempt
    and `score` to check its links and write its scores, so neither can happen in the middle of the reads under concurrent retries.

    The lock is opened read-only (a shared lock needs only read access; on NFS a shared lock on a write-only descriptor fails with EBADF). A missing one is
    created, then opened read-only. A set whose lock can be neither opened nor created is
    refused, because a user who cannot write a set may still read a live one that its owner retries; only
    ``snapshot`` (--snapshot: a frozen copy that no run changes) reads such a set without the lock."""
    p = Path(out) / ".lock"
    f = None
    try:
        f = open(p)
    except FileNotFoundError:
        try:
            open(p, "a").close()
            f = open(p)
        except OSError:
            f = None
    except OSError:
        f = None
    if f is None and not snapshot:
        raise SystemExit(f"cannot lock {p}: a set is read under its lock (a frozen copy that no run can change: "
                         "--snapshot)")
    try:
        if f is not None:
            fcntl.flock(f, fcntl.LOCK_SH)
        yield
    finally:
        if f is not None:
            f.close()


def same_commit(a, b):
    """Two commit ids name the same commit (full sha, or one a prefix of the other of at least 7 hex)."""
    if not a or not b:
        return False
    a, b = a.lower(), b.lower()
    return len(min(a, b, key=len)) >= 7 and (a.startswith(b) or b.startswith(a))


def load_requested(folder):
    """{(name, seed)} that `verify_refs run` was asked for in this run set (its requested.tsv), or None."""
    f = Path(folder) / "requested.tsv"
    if not f.is_file():
        return None
    out = set()
    for line in f.read_text().splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[1].strip().lstrip("-").isdigit():
            out.add((p[0].strip(), int(p[1])))
    return out


FORMAT = "verify_refs/3"


def published_scores(pub, row):
    """{field: value} of a published row's scores, in today's meaning of the field names (B = the paper's B)."""
    out = {k: row.get(k) for k in ("AUC", "S")}
    if pub.get("format") not in ("verify_refs/1", FORMAT):
        raise SystemExit(f"unsupported reference file format {pub.get('format')!r}")
    out["B"] = row.get("B")
    return out


def same_number(a, b):
    """Exactly equal numbers (both None counts as equal; -0.0 == 0.0)."""
    if a is None or b is None:
        return a is None and b is None
    return float(a) == float(b)


def read_traj(path, cols):
    with gzip.open(path, "rb") as g:
        b = g.read()
    n = len(b) // (8 * cols)
    return n, b


def traj_diff(pa, ca, pb, cb):
    """(max |qpos_a - qpos_b| over common frames, first time it is non-zero, frames a, frames b)."""
    if ca != cb:
        return None, None, None, None
    na, ba = read_traj(pa, ca)
    nb, bb = read_traj(pb, cb)
    worst, first = 0.0, None
    row = struct.Struct("<%dd" % ca)
    for i in range(min(na, nb)):
        ra, rb = ba[i * row.size:(i + 1) * row.size], bb[i * row.size:(i + 1) * row.size]
        if ra == rb:
            continue
        va, vb = row.unpack(ra), row.unpack(rb)
        m = max(abs(x - y) for x, y in zip(va[1:], vb[1:]))
        if m > 0 and first is None:
            first = va[0]
        worst = max(worst, m)
    return worst, first, na, nb


PIN_VARS = ("GLIBC_TUNABLES", "NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE")


def dispatch_of(env):
    """The run-time code choice a run's env.json records: the name of the variants/*.env file whose settings it ran
    with (pin-x86-64-v3 is the benchmark's default), "native (unpinned)" when none is set, else
    "custom (see env)"."""
    ran = {k: ((env or {}).get("env") or {}).get(k) for k in PIN_VARS}
    if not any(ran.values()):
        return "native (unpinned)"
    for f in sorted((Path(__file__).resolve().parent / "variants").glob("*.env")):
        pin = dict.fromkeys(PIN_VARS)
        for line in f.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() in pin:
                pin[k.strip()] = v.strip().strip('"')
        if pin == ran:
            return f.stem
    return "custom (see env)"


def key_task_cond(name):
    short, cond = name.split("-", 1)
    return TASK_OF.get(short, short), cond


def cmd_compare(a):
    sets = [(Path(d).name, load_set(d), Path(d)) for d in a.dirs]
    scores = load_scores(a.scores)
    legacy = {}
    if a.legacy_tsv:
        for line in Path(a.legacy_tsv).read_text().splitlines()[1:]:
            p = line.split("\t")
            if len(p) >= 7:
                legacy[(p[0], int(p[1]), p[2])] = (p[5], p[6], p[8][:9] if len(p) > 8 else "")
    keys = sorted(set().union(*[set(s) for _, s, _ in sets]), key=lambda k: (key_task_cond(k[0]), k[1]))
    rows, counts = [], {}
    for name, seed in keys:
        task, cond = key_task_cond(name)
        have = [(sn, s[(name, seed)]) for sn, s, _ in sets if (name, seed) in s]
        base_name, (base, base_dir) = have[0]
        notes, cls = [], "bit-identical"
        sims = [g["outcome"]["sim_s"] for _, (g, _) in have]
        oks = [g["outcome"]["success"] for _, (g, _) in have]
        dones = [(g["outcome"].get("completion") or {}).get("value") for _, (g, _) in have]
        phys = [tuple(sorted((k, v["physics_sha256"]) for k, v in g["states"].items())) for _, (g, _) in have]
        rend = [tuple(sorted((k, v["render_sha256"]) for k, v in g["states"].items())) for _, (g, _) in have]
        mods = [tuple(sorted((k, v["sha256"]) for k, v in g["models"].items())) for _, (g, _) in have]
        aucs = [(scores.get((sn, task, seed, cond)) or {}).get("AUC") for sn, _ in have]
        trs = [(scores.get((sn, task, seed, cond)) or {}).get("trace_sha256") for sn, _ in have]
        same_outcome = len(set(map(str, sims))) == 1 and len(set(oks)) == 1 and len(set(map(str, dones))) == 1
        same_score = len(set(map(str, aucs))) == 1 and len(set(trs)) == 1
        same_phys = len(set(phys)) == 1 and bool(phys[0])
        if not phys[0]:
            notes.append("no states recorded")
        maxdiff = None
        if not same_phys:
            for sn, (g, d) in have[1:]:
                for folder, st in g["states"].items():
                    b0 = base["states"].get(folder)
                    if b0 and b0.get("traj") and st.get("traj") and b0["physics_sha256"] != st["physics_sha256"]:
                        m, first, na, nb = traj_diff(base_dir / "traj" / b0["traj"]["file"], b0["traj"]["cols"],
                                                     d / "traj" / st["traj"]["file"], st["traj"]["cols"])
                        if m is not None:
                            maxdiff = max(maxdiff or 0.0, m)
                            notes.append(f"{sn} vs {base_name}: max|dqpos| {m:.3g} from t={first} ({na}/{nb} frames)")
        if not (same_outcome and same_score):
            cls = "different-outcome" if (len(set(oks)) > 1 or len(set(map(str, sims))) > 1) else "same-outcome-score-differs"
        elif not same_phys and phys[0]:
            cls = "same-scores-float-drift"
        fdiff = set()
        for sn, (g, _) in have[1:]:
            for f, r in g["files"].items():
                r0 = base["files"].get(f)
                if r0 is None or r0.get("sha256_canon", r0["sha256"]) != r.get("sha256_canon", r["sha256"]):
                    fdiff.add(f.split("/", 2)[-1] if f.count("/") >= 2 else f)
        leg = legacy.get((task, seed, cond))
        leg_cmp = ""
        if leg:
            leg_cmp = "same" if (str(leg[0]) == str(sims[0]) and str(leg[1]) == str(oks[0])) else f"DIFF({leg[0]},{leg[1]})"
        counts.setdefault(task, {}).setdefault(cls, 0)
        counts[task][cls] += 1
        rows.append(dict(task=task, seed=seed, condition=cond, sets=[sn for sn, _ in have], cls=cls,
                         sim_s=sims, success=oks, completion=dones, AUC=aucs, trace_same=len(set(trs)) == 1,
                         physics_same=same_phys, render_same=len(set(rend)) == 1, models_same=len(set(mods)) == 1,
                         max_dqpos=maxdiff, legacy=leg_cmp, files_differ=sorted(fdiff), notes=notes))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(sets=[sn for sn, _, _ in sets], rows=rows, counts=counts), indent=1) + "\n")
    print("task\tseed\tcond\tclass\tn_sets\tsim_s\tsuccess\tAUC\tphysics\trender\tmodels\tlegacy\tfiles_differ")
    for r in rows:
        print("\t".join(map(str, (r["task"], r["seed"], r["condition"], r["cls"], len(r["sets"]),
                                  "/".join(sorted(set(map(str, r["sim_s"])))), "/".join(sorted(set(map(str, r["success"])))),
                                  "/".join(sorted(set(map(str, r["AUC"])))), "same" if r["physics_same"] else "DIFF",
                                  "same" if r["render_same"] else "DIFF", "same" if r["models_same"] else "DIFF",
                                  r["legacy"], len(r["files_differ"])))))
        for n in r["notes"]:
            print("   ", n)
    print("\ncounts per task:", json.dumps(counts))


def cmd_publish(a):
    with set_lock(a.out, getattr(a, "snapshot", False)):
        return _publish(a)


def _publish(a):
    runs = load_set(a.out)
    for (name, seed), (g, folder) in sorted(runs.items()):
        if not same_commit(g.get("commit"), a.commit) or g.get("run") != run_of(Path(folder) / "commit.txt"):
            raise SystemExit(f"publish: {name} seed {seed} was not made at --commit {a.commit} by this episode's run "
                             f"(digest commit {g.get('commit')}, run {g.get('run')}): rerun it in a new --out")
    scores = load_scores(a.scores)
    envs = sorted(Path(a.out).glob("*-s*/env.json"))
    env = json.loads(envs[0].read_text()) if envs else {}
    lim = Path(a.scores[0]).with_suffix("").as_posix() + ".limits.json" if a.scores else None
    rows = []
    for (name, seed), (g, _) in sorted(runs.items(), key=lambda kv: (key_task_cond(kv[0][0]), kv[0][1])):
        task, cond = key_task_cond(name)
        sc = scores.get((Path(a.out).name, task, seed, cond)) or {}
        if sc and score_attempts_bad(a.out, name, seed, sc):
            raise SystemExit(f"publish: {name} seed {seed}: {score_attempts_bad(a.out, name, seed, sc)}")
        rows.append(dict(task=task, seed=seed, condition=cond, name=name, sim_s=g["outcome"]["sim_s"],
                         success=g["outcome"]["success"], completion=g["outcome"].get("completion"),
                         AUC=sc.get("AUC"), S=sc.get("S"), B=sc.get("B"), A_H_s=sc.get("A_H_s"),
                         horizon_s=sc.get("horizon_s"),
                         trace_sha256=sc.get("trace_sha256"), trace_points=sc.get("trace_points"),
                         states={k: dict(frames=v["frames"], physics_sha256=v["physics_sha256"],
                                         task_state_sha256=v.get("task_state_sha256"),
                                         render_sha256=v["render_sha256"]) for k, v in g["states"].items()},
                         models=g["models"],
                         files={k: v.get("sha256_canon", v["sha256"]) for k, v in sorted(g["files"].items())}))
    doc = dict(
        format=FORMAT, commit=a.commit,
        what="Free human references of the benchmark: H (one State Engine person) and H-H (two), no model calls.",
        settings=dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PAIR_PHYSICS_THREADS="1",
                      openrouter_key="fake (not-a-real-key)", fruit="--detached-launcher run_detached.sh --case-timeout-s 20000",
                      sandwich="scripts/tools/make_sandwich_condiments.py yellow_cheese eggs before the run",
                      campaign="scripts/run/campaign_run.py <tasks.tsv args> --seeds N --parallel 1",
                      tool="scripts/verify_refs (ref_run.sh)"),
        scoring=dict(limits=json.loads(Path(lim).read_text()) if lim and Path(lim).is_file() else None,
                     fruit_skill="configs/tasks/fruit-skewer/skill_check.json (the final grid's skill-time check)",
                     note="AUC/S/B: each seed's H and H-H scored against themselves (S 0 and 1); trace_sha256 = sha256 "
                          "of the scorer's [t, progress] points as JSON",
                     B="the paper's human burden (hrc_metrics): (A + V(s_end)) / A_H, the person's active skill "
                       "time plus the unfinished work at H's step times, over H's active skill time. For H-H, the "
                       "first person."),
        made_on=dict((k, env.get(k)) for k in ("cpu_model", "kernel", "glibc", "python", "numpy", "mujoco", "scipy")),
        dispatch=dict(variant=dispatch_of(env),
                      numpy_cpu_features_on=env.get("numpy_cpu_features_on"),
                      env={k: v for k, v in (env.get("env") or {}).items()
                           if k in ("GLIBC_TUNABLES", "NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE")},
                      note="glibc libm ifunc, numpy SIMD dispatch and the OpenBLAS kernel are chosen at run time from "
                           "the CPU; each alone changes the physics bits (seen with verify_refs). A rerun is only "
                           "bit-exact on the same dispatch: same CPU level, or the same pin file (variants/*.env)."),
        checks=dict(exact=["sim_s", "success", "completion", "states.*.physics_sha256", "AUC", "S", "B",
                           "trace_sha256"],
                    informational=["states.*.render_sha256 (per-chunk sparse records; chunks flush on wall time, so "
                                   "they differ run to run)", "models (.mjb: absolute clone paths and unseeded collision-"
                                   "geom colours)", "files (text with job ids/paths/hosts replaced; wall-clock fields, "
                                   "uuids and string-set order make some differ on every run)"]),
        runs=rows)
    print(json.dumps(doc, indent=1))


def cmd_check(a):
    """PASS/FAIL per published row; exit 1 on any FAIL, any MISSING row that is required, zero checked rows, or
    scores that the published file has but the check did not get (unless --physics-only). The set is read under its
    shared lock (set_lock)."""
    pub = json.loads(Path(a.published).read_text())
    if not Path(a.out).is_dir():
        print(f"FAIL: no run set folder {a.out}")
        return 1
    with set_lock(a.out, getattr(a, "snapshot", False)):
        return _check(a, pub)


def _check(a, pub):
    runs = load_set(a.out)
    scores = load_scores(a.scores)
    only_present, physics_only = getattr(a, "only_present", False), getattr(a, "physics_only", False)
    requested = load_requested(a.out)
    setname = Path(a.out).name
    set_commit, expect = commit_of(Path(a.out) / "commit.txt"), getattr(a, "commit", None)
    set_bad = []
    if set_commit is None:
        set_bad.append(f"no commit.txt in {a.out}: not a verify_refs run set")
    elif expect and not same_commit(set_commit, expect):
        set_bad.append(f"the run set was made at commit {set_commit}, not the expected --commit {expect}")
    for b in set_bad:
        print(f"FAIL: {b}")
    want = {(r["name"], int(r["seed"])): r for r in pub["runs"]}
    for key in sorted((requested or set()) - set(want)):
        print(f"FAIL: requested run {key[0]} seed {key[1]} is not in the published file")
    n_pass = n_fail = n_missing = 0
    n_bad_request = len((requested or set()) - set(want))
    for (name, seed), r in sorted(want.items(), key=lambda kv: (key_task_cond(kv[0][0]), kv[0][1])):
        if (name, seed) not in runs:
            required = not only_present or (requested is not None and (name, seed) in requested)
            if required:
                n_missing += 1
                print(f"MISSING {r['task']:12s} seed {seed:4d} {r['condition']:4s}"
                      + ("  (requested by verify_refs run: it failed or has no digest.json)" if only_present else ""))
            continue
        g, folder = runs[(name, seed)]
        o = g["outcome"]
        bad, warn = [], []
        ep_commit = commit_of(Path(folder) / "commit.txt")
        if ep_commit is None:
            bad.append("no commit.txt for this episode (which commit made it is unknown)")
        elif set_commit and not same_commit(ep_commit, set_commit):
            bad.append(f"episode recorded at commit {ep_commit[:9]}, the run set is {set_commit[:9]}")
        ep_run = run_of(Path(folder) / "commit.txt")
        if not g.get("commit") or not g.get("run"):
            bad.append("digest.json does not record its commit and run (made by an older verify_refs: rerun it)")
        elif not ep_commit or g["commit"].lower() != ep_commit.lower():
            bad.append(f"digest made at commit {g['commit'][:9]}, not the episode's {(ep_commit or '?')[:9]}")
        elif g["run"] != ep_run:
            bad.append(f"digest made by run {g['run']}, not the episode's run {ep_run} (a replaced run finished late)")
        link = os.readlink(folder) if os.path.islink(folder) else None
        if link is not None and link != f".attempts/{name}-s{seed}.{ep_run}":
            bad.append(f"the episode links to {link}, not to its attempt .attempts/{name}-s{seed}.{ep_run}")
        if str(o["sim_s"]) != str(r["sim_s"]):
            bad.append(f"sim_s {o['sim_s']} != {r['sim_s']}")
        if o["success"] != r["success"]:
            bad.append(f"success {o['success']} != {r['success']}")
        if str((o.get("completion") or {}).get("value")) != str((r.get("completion") or {}).get("value")):
            bad.append("completion time differs")
        for k, st in canonical_local_members(r["states"]).items():
            mine = g["states"].get(k)
            if not mine:
                bad.append(f"no states {k}")
            elif mine["physics_sha256"] != st["physics_sha256"]:
                bad.append(f"physics states differ ({k.split('/')[-2]})")
            elif st.get("task_state_sha256") and mine.get("task_state_sha256") != st["task_state_sha256"]:
                bad.append(f"per-frame task state differs ({k.split('/')[-2]})")
        sc = scores.get((setname, r["task"], seed, r["condition"]))
        if r.get("AUC") is not None and not physics_only:
            if not a.scores:
                bad.append("not scored: the published file has scores (run verify_refs score, then pass --scores; "
                           "--physics-only checks physics alone)")
            elif not sc:
                bad.append("no score row for this run in the score file")
            elif sc.get("status", "scored") != "scored" or sc.get("AUC") is None:
                bad.append(f"not scored ({sc.get('status')}: {sc.get('error')})")
            elif score_attempts_bad(a.out, name, seed, sc):
                bad.append(score_attempts_bad(a.out, name, seed, sc))
            else:
                if str(sc.get("AUC")) != str(r["AUC"]):
                    bad.append(f"AUC {sc.get('AUC')} != {r['AUC']}")
                for k, want_v in published_scores(pub, r).items():
                    if k == "AUC" or want_v is None:
                        continue
                    if k not in sc:
                        bad.append(f"{k} not in the scores (rescore with this verify_refs)")
                    elif not same_number(sc.get(k), want_v):
                        bad.append(f"{k} {sc.get(k)} != {want_v}")
                if sc.get("trace_sha256") != r.get("trace_sha256"):
                    bad.append("progress curve differs")
        elif physics_only and r.get("AUC") is not None:
            warn.append("scores not checked (--physics-only)")
        if g.get("budget_hits"):
            bad.append(f"a wall-clock budget or cap fired ({sorted(g['budget_hits'])[:2]}): machine too slow, rerun")
        score_only = bad and all(b.startswith("physics states differ") for b in bad)
        tag = "PASS" if not bad else ("FAIL(states only: same sim_s/success/AUC)" if score_only else "FAIL")
        n_pass += not bad
        n_fail += bool(bad)
        print(f"{tag:5s} {r['task']:12s} seed {seed:4d} {r['condition']:4s} sim_s {o['sim_s']} success {o['success']}"
              + (f"  [{'; '.join(bad)}]" if bad else "") + (f"  (note: {'; '.join(warn)})" if warn else ""))
    print(f"{n_pass} PASS, {n_fail} FAIL, {n_missing} MISSING (published {pub.get('commit', '?')[:9]})"
          + (" [physics only: scores not checked]" if physics_only else "")
          + (f" -- REJECTED: {'; '.join(set_bad)}" if set_bad else ""))
    made = (pub.get("dispatch") or {}).get("variant")
    if made and n_fail:
        ran = sorted({dispatch_of(json.loads(e.read_text())) for e in Path(a.out).glob("*-s*/env.json")})
        if ran and ran != [made]:
            print(f"NOTE: the published runs used the CPU math mode {made}; these runs used {', '.join(ran)}. "
                  "Physics is bit-exact only in the same mode.")
    if n_pass + n_fail == 0:
        print("FAIL: no run was checked (empty or wrong --out folder?)")
        return 1
    return 1 if (n_fail or n_missing or n_bad_request or set_bad) else 0


SNAPSHOT_HELP = ("the set is a frozen copy that no run changes: read it even when its .lock cannot be opened or "
                 "created (without this, such a set is refused)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("digest")
    d.add_argument("--tar", type=Path, required=True, help="the run tar or the run folder (<NAME>/)")
    d.add_argument("--name", required=True)
    d.add_argument("--seed", required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--traj", type=Path)
    d.add_argument("--commit", help="the commit the episode ran at (ref_run.sh: the clone's HEAD)")
    d.add_argument("--run", help="the token of the ref_run.sh run (its commit.txt says the same)")
    c = sub.add_parser("compare")
    c.add_argument("dirs", nargs="+", help="run-set folders (<name>-s<seed>/digest.json)")
    c.add_argument("--scores", nargs="*", default=[], help="refscore.py outputs")
    c.add_argument("--legacy-tsv", help="a refs_grid.py manifest (sim_s/success only)")
    c.add_argument("--json", help="write the full comparison here")
    pb = sub.add_parser("publish")
    pb.add_argument("--commit", required=True)
    pb.add_argument("--out", required=True, help="the run set to publish")
    pb.add_argument("--scores", nargs="*", default=[])
    pb.add_argument("--snapshot", action="store_true", help=SNAPSHOT_HELP)
    ck = sub.add_parser("check")
    ck.add_argument("--published", required=True)
    ck.add_argument("--out", required=True, help="the rerun set")
    ck.add_argument("--scores", nargs="*", default=[])
    ck.add_argument("--only-present", action="store_true",
                    help="skip published runs that were not rerun (runs that `verify_refs run` was asked for, in "
                         "OUT/requested.tsv, must still be there)")
    ck.add_argument("--commit", help="the commit the reruns must have been made at (default: the set's own commit.txt, "
                                     "which every episode must match)")
    ck.add_argument("--physics-only", action="store_true",
                    help="check outcome and physics only, not the published scores (AUC, S, B, curve)")
    ck.add_argument("--snapshot", action="store_true", help=SNAPSHOT_HELP)
    a = ap.parse_args()
    if a.cmd == "compare":
        return cmd_compare(a)
    if a.cmd == "publish":
        return cmd_publish(a)
    if a.cmd == "check":
        return cmd_check(a)
    if a.cmd == "digest":
        out = digest_tar(a.tar, a.name, a.seed, a.traj, a.commit, a.run)
        a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        o = out["outcome"]
        folders = ", ".join("%s: %s frames" % (k, v["frames"]) for k, v in out["states"].items())
        print(f"{a.name} seed {a.seed}: sim_s {o['sim_s']} success {o['success']}; states {folders}; "
              f"files {len(out['files'])}")


if __name__ == "__main__":
    sys.exit(main())
