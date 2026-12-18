"""Release repository checks: environment record, reference seeds, defaults, locks, private paths and the
verify_refs command. No physics, no model, no stored run."""

import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.runtime import run_env  # noqa: E402


def test_one_blas_thread_and_what_it_changed():
    env = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1"}
    changed = run_env.pin_blas_threads(env)
    assert env == dict.fromkeys(run_env.BLAS_THREADS, "1")
    assert changed == {"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": None}


def test_the_cpu_math_pin_is_set_kept_when_the_caller_set_it_and_recorded(capsys):
    env = {}
    pin = run_env.pin_cpu_dispatch(env, cpu_flags={"avx2", "fma"})
    assert env == run_env.CPU_PIN == pin
    assert "WARNING" not in capsys.readouterr().err
    env = {"OPENBLAS_CORETYPE": "SkylakeX"}
    pin = run_env.pin_cpu_dispatch(env, cpu_flags={"avx2", "fma"})
    assert pin["OPENBLAS_CORETYPE"] == "SkylakeX" and pin["GLIBC_TUNABLES"] == run_env.CPU_PIN["GLIBC_TUNABLES"]
    assert "OPENBLAS_CORETYPE" in capsys.readouterr().err
    run_env.pin_cpu_dispatch({}, cpu_flags={"sse4_2"})
    assert "not x86-64 with AVX2 and FMA" in capsys.readouterr().err
    assert set(run_env.CPU_PIN) <= set(run_env.environment_record(dict(run_env.CPU_PIN, HOME="/h")))


def test_the_cpu_math_pin_is_the_pin_file_and_the_digest_names_it():
    sys.path.insert(0, str(ROOT / "scripts/verify_refs"))
    import refdigest

    assert refdigest.dispatch_of({"env": dict(run_env.CPU_PIN)}) == "pin-x86-64-v3"
    assert refdigest.dispatch_of({"env": {"GLIBC_TUNABLES": None}}) == "native (unpinned)"
    assert refdigest.dispatch_of({"env": {"OPENBLAS_CORETYPE": "Zen"}}) == "custom (see env)"


def test_the_run_record_keeps_behaviour_switches_and_never_a_credential():
    env = {"CLEANUP_REAL_SWEEP": "0", "PAIR_HOLD_GIVE_UP_S": "9", "HRC_REHEARSAL": "1", "FRUIT_PLAN_DEADLINE_S": "45",
           "PAIR_FONT": "/f.otf", "OPENROUTER_API_KEY": "sk-x", "COOKE_INFERENCE_TOKEN": "t", "HRC_KEY_FILE": "/k",
           "HOME": "/home/u", "OMP_NUM_THREADS": "1"}  # fmt: skip
    record = run_env.environment_record(env)
    assert record == {"CLEANUP_REAL_SWEEP": "0", "FRUIT_PLAN_DEADLINE_S": "45", "HRC_REHEARSAL": "1",
                      "OMP_NUM_THREADS": "1", "PAIR_FONT": "/f.otf", "PAIR_HOLD_GIVE_UP_S": "9"}  # fmt: skip
    assert list(record) == sorted(record)
    effective = dict(env, PAIR_HOLD_GIVE_UP_S="30")
    assert run_env.caller_overrides(env, effective) == ["CLEANUP_REAL_SWEEP", "FRUIT_PLAN_DEADLINE_S", "HRC_REHEARSAL"]


def test_neutral_runtime_defaults():
    with mock.patch.dict(os.environ, {"COOKE_RUNTIME": "/site/runtime"}):
        assert run_env.runtime_root() == Path("/site/runtime")
    with mock.patch.dict(os.environ):
        os.environ.pop("COOKE_RUNTIME", None)
        assert run_env.runtime_root() == ROOT.parent / "runtime"
    assert run_env.ffmpeg_exe()
    for name in ("scripts/run/two_human/pair_run.py", "scripts/run/benchmark_run.py", "scripts/run/sandwich/launch.py",
                 "cooke/runtime/native_contacts.py"):  # fmt: skip
        assert "<lab-storage>" not in (ROOT / name).read_text(), name


def test_a_rehearsal_says_who_really_acted():
    from cooke.runtime.run_spec import case_record, write_evaluation

    with tempfile.TemporaryDirectory() as folder:
        path = write_evaluation("cleanup", "latency-free-comm-on", "argon", folder)
        with mock.patch.dict(os.environ):
            for name in ("HRC_REHEARSAL", "HRC_HUMAN_STANDIN", "HRC_IDLE_ROBOT"):
                os.environ.pop(name, None)
            plain = case_record("cleanup", "collab", path)["evaluation"]
            assert "substitution" not in plain and plain["agent"] == "argon"
            os.environ["HRC_REHEARSAL"] = "1"
            rehearsal = case_record("cleanup", "collab", path)["evaluation"]
            del os.environ["HRC_REHEARSAL"]
            os.environ["HRC_HUMAN_STANDIN"] = "1"
            standin = case_record("cleanup", "collab", path)["evaluation"]
            os.environ.pop("HRC_HUMAN_STANDIN")
            os.environ["HRC_IDLE_ROBOT"] = "1"
            idle = case_record("cleanup", "collab", path)["evaluation"]
    assert rehearsal["agent"] == "argon"
    assert (rehearsal["substitution"], rehearsal["effective_robot"], rehearsal["effective_human"]) == (
        ["rehearsal", "human_standin"],
        "stand-in",
        "stand-in",
    )
    assert (standin["substitution"], standin["effective_robot"], standin["effective_human"]) == (
        ["human_standin"],
        "argon",
        "stand-in",
    )
    assert (idle["agent"], idle["substitution"], idle["effective_robot"], idle["requested_agent"]) == (
        "idle",
        ["idle_robot"],
        "idle",
        "argon",
    )


def test_reference_seeds_and_the_mean_rule():
    from cooke.evaluation import references

    doc = references.load()
    assert (doc["rollouts"], doc["aggregate"]) == (5, "mean")
    assert {t: references.reference_seeds(t) for t in doc["tasks"]} == {
        "sandwich": [204, 205, 206, 207, 208], "canape": [0, 1, 2, 3, 4], "fruit-skewer": [7, 8, 9, 10, 11],
        "cleanup": [401, 402, 403, 404, 405], "smores": [0, 1, 2, 3, 4]}  # fmt: skip
    from cooke.runtime.run_spec import task_names

    assert set(doc["tasks"]) == set(task_names())
    assert references.rollout_seed("fruit-skewer", 1) == 7 and references.rollout_seed("cleanup", 5) == 405
    with pytest.raises(ValueError):
        references.rollout_seed("canape", 6)
    assert references.cell_mean([0.3, None, 0.1, 0.2]) == pytest.approx(0.2)
    assert references.cell_mean([0.5, 0.1, 0.0]) == pytest.approx(0.2) and references.cell_mean([None]) is None
    tasks = list(doc["tasks"])
    full = dict(zip(tasks, [0.1, 0.2, 0.3, 0.4, 0.5], strict=True))
    assert references.task_mean(full) == pytest.approx(0.3)
    assert references.task_mean([0.1, 0.2, 0.3, 0.4, 0.5]) == pytest.approx(0.3)
    assert references.task_mean({**full, "cleanup": None}) is None
    assert references.task_mean([0.1, 0.2, None, 0.4, 0.5]) is None
    four = {t: 1.0 for t in tasks if t != "cleanup"}
    from collections import UserDict
    from types import MappingProxyType

    assert references.task_mean(UserDict(dict.fromkeys(tasks, 0.9))) == pytest.approx(0.9)
    assert references.task_mean(MappingProxyType(full)) == pytest.approx(0.3)
    assert references.task_mean(UserDict({**full, "cleanup": None})) is None
    bad_inputs = (four, {**four, "clean-up": 1.0}, {**full, "extra": 1.0}, [1.0] * 4, [1.0] * 6, [], {})
    bad_inputs += (UserDict(dict.fromkeys(range(5), 0.9)), UserDict(four), "12345", b"12345")
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            references.task_mean(bad)
    for line in (ROOT / "scripts/verify_refs/tasks.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            task, _, seeds = line.split("\t")[:3]
            assert [int(s) for s in seeds.split()] == references.reference_seeds(task), task


def test_campaign_default_seeds_are_the_reference_seeds():
    text = (ROOT / "scripts/run/campaign_run.py").read_text()
    assert "201, 202" not in text and "reference_seeds(args.task)" in text


def test_cleanup_default_is_the_benchmark_config_with_no_cross_version_fallback():
    from scripts.run.cleanup import benchmark as cleanup_benchmark
    from cooke.evaluation import cleanup_metrics

    assert cleanup_benchmark.CLEANUP_DEFAULT == cleanup_metrics.DEFAULT_CONFIG == "cleanup"
    assert cleanup_metrics.CALIBRATION.name == "score.json" and cleanup_metrics.CALIBRATION.is_file()
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        assert cleanup_metrics.calibration_for(folder) == cleanup_metrics.CALIBRATION
        (folder / "benchmark.json").write_text(json.dumps({"config": "cleanup_v12"}))
        assert cleanup_metrics.calibration_for(folder).name == "cleanup_v12_score.json"
        (folder / "benchmark.json").write_text(json.dumps({"config": "cleanup_v99"}))
        assert not cleanup_metrics.calibration_for(folder).is_file()


def test_one_environment_lock():
    lock = json.loads((ROOT / "requirements/lock.json").read_text())
    lines = (ROOT / "requirements/benchmark.txt").read_text().splitlines()
    pins = dict(line.split("==") for line in lines if "==" in line)
    assert len(pins) == 55 and len(lines) == 56
    assert lines[-1] == "robosuite @ git+https://github.com/ARISE-Initiative/robosuite.git@5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
    assert lock["kitchen"]["requirements"] == "requirements/benchmark.txt"
    assert not (ROOT / "requirements/kitchen.txt").exists()
    bench = lock["benchmark"]
    assert (bench["python"], bench["requirements"]) == ("3.11.15", "requirements/benchmark.txt")
    assert {k: pins[k] for k in ("mujoco", "numpy", "scipy")} == {k: bench[k] for k in ("mujoco", "numpy", "scipy")}
    assert (pins["mujoco"], pins["numpy"], pins["scipy"]) == ("3.13.0", "1.26.4", "1.17.1")
    runtime = dict(line.split("==") for line in (ROOT / "requirements/runtime.txt").read_text().splitlines()
                   if "==" in line and not line.startswith("#"))  # fmt: skip
    assert runtime["mujoco"] == lock["runtime"]["mujoco"] == "3.13.0"


def test_the_wheel_finds_every_package():
    project = (ROOT / "pyproject.toml").read_text()
    assert "../assets" not in project and 'packages = ["cooke"]' not in project
    for name in ("cooke", "cooke.*"):
        assert f'"{name}"' in project, name


def test_verify_refs_is_portable():
    folder = ROOT / "scripts/verify_refs"
    names = {"verify_refs", "ref_run.sh", "score.sh", "refdigest.py", "refscore.py", "fingerprint.py", "tasks.tsv"}
    assert names <= {p.name for p in folder.iterdir()}
    private = re.compile(r"/mnt/|/home/|step0/|--account")
    for path in sorted(folder.rglob("*")):
        if path.parent.name == "__pycache__" and path.suffix == ".pyc":
            continue
        if path.is_file():
            assert not private.search(path.read_text()), path
    for name in ("verify_refs", "ref_run.sh", "score.sh"):
        assert os.access(folder / name, os.X_OK), name


def test_frozen_reference_files_have_the_verify_refs_format():
    files = sorted((ROOT / "configs/references").glob("refs-*.json"))
    assert files, "no frozen reference file"
    from cooke.evaluation import references

    for path in files:
        doc = json.loads(path.read_text())
        assert doc["format"] in ("verify_refs/1", "verify_refs/3")
        assert re.fullmatch(r"[0-9a-f]{40}", doc["commit"])
        assert path.name == f"refs-{doc['commit'][:9]}.json"
        have = {}
        for row in doc["runs"]:
            have.setdefault(row["task"], {}).setdefault(row["condition"], set()).add(row["seed"])
            assert isinstance(row["sim_s"], float) and isinstance(row["success"], bool)
            assert row["states"] and all(len(s["physics_sha256"]) == 64 for s in row["states"].values())
            if doc["format"] == "verify_refs/3":
                assert [k for k in row if k.startswith("B")] == ["B"] and not any("wait" in k for k in row), path.name
        for task, conds in have.items():
            assert conds == {c: set(references.reference_seeds(task)) for c in ("solo", "pair")}, task
        assert "/mnt/" not in path.read_text()


def test_current_reference_file_carries_the_papers_b():
    """refs-8f1f8d5b9.json (the release references, made in the CPU math mode pin-x86-64-v3) has the paper's
    B = (A + V(s_end)) / A_H: H 1; H-H the first person's, Sandwich 0.4905, S'mores 0.4444, Cleanup 0.873."""
    doc = json.loads((ROOT / "configs/references/refs-8f1f8d5b9.json").read_text())
    assert doc["format"] == "verify_refs/3" and doc["dispatch"]["variant"] == "pin-x86-64-v3"
    assert [k for k in doc["checks"]["exact"] if k.startswith("B")] == ["B"]
    hh = {}
    for row in doc["runs"]:
        if row["condition"] == "solo":
            assert row["B"] == 1.0, (row["task"], row["seed"])
        else:
            hh.setdefault(row["task"], set()).add(round(row["B"], 4))
    assert hh == {"sandwich": {0.4905}, "smores": {0.4444}, "canape": {0.5295, 0.5314, 0.5259, 0.5249, 0.5401},
                  "fruit-skewer": {0.5094, 0.5092, 0.5081, 0.5082, 0.5085}, "cleanup": {0.873}}  # fmt: skip


def _refdigest():
    import importlib.util

    spec = importlib.util.spec_from_file_location("refdigest", ROOT / "scripts/verify_refs/refdigest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("fmt", ["verify_refs/1", "verify_refs/3"])
def test_verify_refs_check_compares_the_papers_b(fmt, capsys):
    """check compares S and B (the paper's) exactly, for the current and the older format."""
    rd = _refdigest()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "set"
        (out / "sw-pair-s204").mkdir(parents=True)
        states = {"sw-pair/seed-204/states": dict(physics_sha256="a" * 64, task_state_sha256="b" * 64, frames=3)}
        digest = dict(name="sw-pair", seed=204, outcome=dict(sim_s=57.21, success=True, completion=None),
                      states=states, budget_hits={}, commit="1" * 40, run="tok")  # fmt: skip
        (out / "sw-pair-s204/digest.json").write_text(json.dumps(digest))
        (out / "commit.txt").write_text("1" * 40 + "\n")
        (out / "sw-pair-s204/commit.txt").write_text("1" * 40 + " host job 1 run tok variant ''\n")
        (out / "sw-solo-s204").mkdir()
        (out / "sw-solo-s204/commit.txt").write_text("1" * 40 + " run tok-h variant ''\n")
        other_b, paper = 0.6112036336105149, 0.48847284542786146
        row = dict(task="sandwich", seed=204, condition="pair", name="sw-pair", sim_s=57.21, success=True,
                   completion=None, AUC=0.7353809500221734, S=1.0, trace_sha256="t", states=states)  # fmt: skip
        row.update(B=paper)
        pub = Path(tmp) / "refs.json"
        pub.write_text(json.dumps(dict(format=fmt, commit="0" * 40, runs=[row])))
        score = dict(set="set", task="sandwich", seed=204, condition="pair", status="scored", AUC=row["AUC"], S=1.0,
                     B=paper, trace_sha256="t", run="tok", inputs=dict(solo="tok-h", pair="tok"))  # fmt: skip
        scores = Path(tmp) / "scores.json"

        def check(**change):
            scores.write_text(json.dumps([dict(score, **change)]))
            args = SimpleNamespace(published=str(pub), out=str(out), scores=[str(scores)], only_present=False)
            return rd.cmd_check(args), capsys.readouterr().out

        rc, text = check()
        assert rc == 0 and "1 PASS, 0 FAIL" in text, text
        rc, text = check(B=0.5)
        assert rc == 1 and "B 0.5 != 0.48847284542786146" in text
        rc, text = check(B=other_b)
        assert rc == 1, text
        rc, text = check(S=0.9)
        assert rc == 1 and "S 0.9 != 1.0" in text


def _check_set(tmp, present=("sw-pair",), requested=None, scores="rows", physics_only=False, only_present=False):
    """A published file with Sandwich seed 204 H and H-H; a rerun set holding ``present``; cmd_check's (rc, text)."""
    rd = _refdigest()
    tmp = Path(tmp)
    out = tmp / "set"
    out.mkdir(parents=True, exist_ok=True)
    (out / "commit.txt").write_text("1" * 40 + "\n")
    rows, score_rows = [], []
    for cond, b in (("solo", 1.0), ("pair", 0.48847284542786146)):
        name = f"sw-{cond}"
        states = {f"{name}/seed-204/states": dict(physics_sha256=cond[0] * 64, frames=3)}
        rows.append(
            dict(
                task="sandwich",
                seed=204,
                condition=cond,
                name=name,
                sim_s=57.21,
                success=True,
                completion=None,
                AUC=0.7,
                S=float(cond == "pair"),
                B=b,
                trace_sha256="t",
                states=states,
            )
        )
        score_rows.append(dict(set="set", task="sandwich", seed=204, condition=cond, status="scored", AUC=0.7,
                               S=float(cond == "pair"), B=b, trace_sha256="t", run=f"tok-{cond}",
                               inputs=dict(solo="tok-solo", pair="tok-pair")))  # fmt: skip
        (out / f"{name}-s204").mkdir(exist_ok=True)
        (out / f"{name}-s204/commit.txt").write_text("1" * 40 + f" host job 1 run tok-{cond} variant ''\n")
        if name in present:
            (out / f"{name}-s204/digest.json").write_text(json.dumps(dict(
                name=name, seed=204, outcome=dict(sim_s=57.21, success=True, completion=None), states=states,
                budget_hits={}, commit="1" * 40, run=f"tok-{cond}")))  # fmt: skip
    if requested is not None:
        (out / "requested.tsv").write_text("".join(f"{n}\t204\n" for n in requested))
    pub = tmp / "refs.json"
    pub.write_text(json.dumps(dict(format="verify_refs/3", commit="0" * 40, runs=rows)))
    paths = []
    if scores is not None:
        f = tmp / "scores.json"
        f.write_text({"rows": json.dumps(score_rows), "empty-file": "", "empty-list": "[]",
                      "other-run": json.dumps(score_rows[:1])}[scores])  # fmt: skip
        paths = [str(f)]
    args = SimpleNamespace(published=str(pub), out=str(out), scores=paths, only_present=only_present,
                           physics_only=physics_only)  # fmt: skip
    return rd.cmd_check(args)


def test_published_task_hash_is_required_in_rerun(tmp_path, capsys):
    assert _check_set(tmp_path, present=("sw-solo", "sw-pair")) == 0
    pub_path = tmp_path / "refs.json"
    pub = json.loads(pub_path.read_text())
    key, state = next(iter(pub["runs"][0]["states"].items()))
    state["task_state_sha256"] = "a" * 64
    pub_path.write_text(json.dumps(pub))
    args = SimpleNamespace(out=str(tmp_path / "set"), published=str(pub_path), scores=[str(tmp_path / "scores.json")])
    rd = _refdigest()
    assert rd.cmd_check(args) == 1
    assert "per-frame task state differs" in capsys.readouterr().out
    digest_path = tmp_path / "set/sw-solo-s204/digest.json"
    digest = json.loads(digest_path.read_text())
    digest["states"][key]["task_state_sha256"] = state["task_state_sha256"]
    digest_path.write_text(json.dumps(digest))
    assert rd.cmd_check(args) == 0


@pytest.mark.parametrize("recorded_dir", ["run-local", "run-local804"])
def test_local_reference_directories_preserve_physics_checks(tmp_path, recorded_dir):
    assert _check_set(tmp_path, present=("sw-solo", "sw-pair")) == 0
    frozen_path = tmp_path / "refs.json"
    frozen = json.loads(frozen_path.read_text())
    out = tmp_path / "set"
    for row in frozen["runs"]:
        digest_path = out / (row["name"] + "-s204") / "digest.json"
        digest = json.loads(digest_path.read_text())
        name, expected = next(iter(row["states"].items()))
        parent = Path(name).parent
        row["states"] = {str(parent / "run-JOB/states"): expected}
        digest["states"] = {str(parent / recorded_dir / "states"): expected}
        digest_path.write_text(json.dumps(digest))
    frozen_path.write_text(json.dumps(frozen))
    args = SimpleNamespace(published=str(frozen_path), out=str(out), scores=[str(tmp_path / "scores.json")],
                           only_present=False, physics_only=False)
    rd = _refdigest()
    assert rd.cmd_check(args) == 0
    next(iter(frozen["runs"][0]["states"].values()))["physics_sha256"] = "e" * 64
    frozen_path.write_text(json.dumps(frozen))
    assert rd.cmd_check(args) == 1


def test_verify_refs_check_fails_on_missing_or_unchecked_runs(capsys):
    """check exits non-zero when a requested run is missing, when no run was checked at all, and passes only the
    exact rows that are there and scored."""
    with tempfile.TemporaryDirectory() as tmp:
        assert _check_set(tmp, present=("sw-solo", "sw-pair")) == 0
        assert "2 PASS, 0 FAIL, 0 MISSING" in capsys.readouterr().out
    with tempfile.TemporaryDirectory() as tmp:
        assert _check_set(tmp, present=("sw-pair",)) == 1
        assert "MISSING sandwich" in capsys.readouterr().out
    with tempfile.TemporaryDirectory() as tmp:
        assert _check_set(tmp, present=("sw-pair",), only_present=True) == 0
        assert _check_set(tmp, present=("sw-pair",), requested=("sw-pair",), only_present=True) == 0
        assert _check_set(tmp, present=("sw-pair",), requested=("sw-solo", "sw-pair"), only_present=True) == 1
        assert "MISSING sandwich     seed  204 solo" in capsys.readouterr().out
    with tempfile.TemporaryDirectory() as tmp:
        assert _check_set(tmp, present=(), only_present=True) == 1
        assert "no run was checked" in capsys.readouterr().out
    rd = _refdigest()
    with tempfile.TemporaryDirectory() as tmp:
        pub = Path(tmp) / "refs.json"
        pub.write_text(json.dumps(dict(format="verify_refs/3", commit="0" * 40, runs=[])))
        args = SimpleNamespace(published=str(pub), out=str(Path(tmp) / "nope"), scores=[], only_present=True)
        assert rd.cmd_check(args) == 1


def test_verify_refs_check_fails_without_the_published_scores(capsys):
    """Scores the published file has must be checked: an absent, empty or partial score file fails."""
    with tempfile.TemporaryDirectory() as tmp:
        assert _check_set(tmp, present=("sw-solo", "sw-pair"), scores=None) == 1
        assert "not scored" in capsys.readouterr().out
        assert _check_set(tmp, present=("sw-solo", "sw-pair"), scores=None, physics_only=True) == 0
        assert "physics only" in capsys.readouterr().out
        assert _check_set(tmp, present=("sw-solo", "sw-pair"), scores="other-run") == 1
        assert "no score row" in capsys.readouterr().out
        for empty in ("empty-file", "empty-list"):
            with pytest.raises(SystemExit, match="score file"):
                _check_set(tmp, present=("sw-solo", "sw-pair"), scores=empty)


def test_verify_refs_scores_count_only_for_the_current_attempts(capsys):
    """a scorer finished after `run --force` replaced the Fruit pair and wrote the old attempt's
    scores; both checks passed them. A score row now records its attempts (run, inputs.solo, inputs.pair), and check
    and publish accept it only when they are the episodes' current attempts."""
    rd = _refdigest()
    with tempfile.TemporaryDirectory() as tmp:
        assert _check_set(tmp, present=("sw-solo", "sw-pair")) == 0
        capsys.readouterr()
        tmp = Path(tmp)
        f, out = tmp / "scores.json", tmp / "set"
        good = json.loads(f.read_text())
        args = SimpleNamespace(published=str(tmp / "refs.json"), out=str(out), scores=[str(f)], only_present=False,
                               physics_only=False)  # fmt: skip
        for change, msg in (
            (dict(inputs=dict(solo="tok-solo", pair="tok-old")), "pair tok-old, now tok-pair"),
            (dict(run="tok-old"), "run tok-old, now tok-pair"),
            (dict(run=None, inputs=None), "does not record the attempts"),
            (dict(ref_set="other"), "another set's references"),
        ):
            f.write_text(json.dumps([good[0], dict(good[1], **change)]))
            assert rd.cmd_check(args) == 1
            text = capsys.readouterr().out
            assert msg in text and "1 PASS, 1 FAIL" in text, text
        f.write_text(json.dumps([dict(g, inputs=dict(solo="tok-solo", pair="tok-old")) for g in good]))
        pub = SimpleNamespace(out=str(out), scores=[str(f)], commit="1" * 40)
        with pytest.raises(SystemExit, match="scored from other attempts"):
            rd.cmd_publish(pub)
        (out / "sw-pair-s204/commit.txt").write_text("1" * 40 + " run tok-new variant ''\n")
        f.write_text(json.dumps(good))
        assert rd.cmd_check(args) == 1
        assert "pair tok-pair, now tok-new" in capsys.readouterr().out


def _fake_verify_refs(tmp, ref_run_exit, body=None):
    """A copy of verify_refs in a scratch git repository, with a one-task tasks.tsv and a ref_run.sh that only
    writes a digest-less folder and exits with ``ref_run_exit``."""
    import shutil
    import subprocess

    repo = Path(tmp) / "repo"
    vr = repo / "vr"
    vr.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for name in ("verify_refs", "refdigest.py"):
        shutil.copy(ROOT / "scripts/verify_refs" / name, vr / name)
    (vr / "tasks.tsv").write_text(
        "smores\tsm\t0 1\t1\t--task smores --condition solo\t--task smores --condition pair\n"
    )
    (vr / "ref_run.sh").write_text(body or f'mkdir -p "$OUTDIR/$NAME-s$SEED"; exit {ref_run_exit}\n')
    return vr / "verify_refs"


@pytest.mark.parametrize("child_exit, want", [(0, 0), (7, 1)])
def test_verify_refs_run_propagates_a_failed_child(child_exit, want):
    """A run that fails (or a submit that fails) makes `verify_refs run` exit non-zero; requested.tsv lists the runs."""
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        vr = _fake_verify_refs(tmp, child_exit)
        out = Path(tmp) / "out"
        p = subprocess.run(["bash", str(vr), "run", "--commit", "0" * 40, "--out", str(out), "--seeds", "0"],
                           capture_output=True, text=True)  # fmt: skip
        assert p.returncode == want, p.stdout + p.stderr
        assert ("FAILED" in p.stdout) == bool(want)
        assert (out / "requested.tsv").read_text() == "sm-solo\t0\nsm-pair\t0\n"
        p = subprocess.run(["bash", str(vr), "run", "--commit", "0" * 40, "--out", str(Path(tmp) / "out2"),
                            "--submit", "false"], capture_output=True, text=True)  # fmt: skip
        assert p.returncode == 1 and "FAILED to submit" in p.stdout


def test_refscore_exits_non_zero_when_a_run_is_not_scored():
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        runs, limits = Path(tmp) / "runs.tsv", Path(tmp) / "limits.json"
        runs.write_text(
            "set\tno-such-task\t0\tsolo\t/nonexistent\t\ttok-h\n" "set\tno-such-task\t0\tpair\t/nonexistent\t\ttok-hh\n"
        )
        limits.write_text("{}")
        p = subprocess.run([sys.executable, str(ROOT / "scripts/verify_refs/refscore.py"), "--runs",
                            str(runs), "--limits", str(limits), "--out", str(Path(tmp) / "s.json")],
                           cwd=tmp, capture_output=True, text=True)  # fmt: skip
        assert p.returncode == 1 and "not scored" in p.stdout, p.stdout + p.stderr
        rows = json.loads((Path(tmp) / "s.json").read_text())
        assert [(r["run"], r["inputs"]) for r in rows] == [
            ("tok-h", dict(solo="tok-h", pair="tok-hh")),
            ("tok-hh", dict(solo="tok-h", pair="tok-hh")),
        ]


_RECORDING_RUN = """O="$OUTDIR/$NAME-s$SEED"; mkdir -p "$O"
echo "$COMMIT host job 1 run t$RANDOM variant ''" > "$O/commit.txt"; echo '{}' > "$O/digest.json"
echo "$NAME $SEED $COMMIT" >> "$OUTDIR/../launches.txt"
"""


def test_verify_refs_run_never_reuses_another_commits_episodes():
    """a folder made at an old commit, rerun with --commit NEW, launched 0 runs, rewrote commit.txt
    and exited 0, and score + check then passed. Now the request is refused before anything is written, also with
    --force; a new folder runs at NEW, a set at
    the same commit resumes, and --force reruns the same commit's episodes."""
    import subprocess

    old, new = "a" * 40, "b" * 40
    with tempfile.TemporaryDirectory() as tmp:
        vr = _fake_verify_refs(tmp, 0, _RECORDING_RUN)
        out, log = Path(tmp) / "out", Path(tmp) / "launches.txt"

        def run(commit, *extra):
            return subprocess.run(["bash", str(vr), "run", "--commit", commit, "--out", str(out), "--seeds", "0",
                                   *extra], capture_output=True, text=True)  # fmt: skip

        assert run(old).returncode == 0 and len(log.read_text().splitlines()) == 2
        p = run(new)
        assert p.returncode == 1 and "REFUSED" in p.stdout, p.stdout + p.stderr
        assert (out / "commit.txt").read_text().split()[0] == old
        assert all((out / f"sm-{c}-s0/commit.txt").read_text().split()[0] == old for c in ("solo", "pair"))
        assert len(log.read_text().splitlines()) == 2
        (out / "commit.txt").write_text(new + "\n")
        p = run(new)
        assert p.returncode == 1 and p.stdout.count("REFUSED") == 2, p.stdout
        (out / "commit.txt").write_text(old + "\n")
        p = run(new, "--force")
        assert p.returncode == 1 and "REFUSED" in p.stdout and "new --out" in p.stdout, p.stdout + p.stderr
        assert (out / "commit.txt").read_text().split()[0] == old
        assert all((out / f"sm-{c}-s0/commit.txt").read_text().split()[0] == old for c in ("solo", "pair"))
        assert len(log.read_text().splitlines()) == 2
        (out / "sm-solo-s0/commit.txt").unlink()
        p = run(new, "--force")
        assert p.returncode == 1 and "sm-solo-s0 in" in p.stdout and "unknown" in p.stdout, p.stdout
        out = Path(tmp) / "out-new"
        assert run(new).returncode == 0
        assert log.read_text().splitlines()[2:] == [f"sm-solo 0 {new}", f"sm-pair 0 {new}"]
        p = run(new)
        assert p.returncode == 0 and "skip sm-solo seed 0 (exists at this commit" in p.stdout
        assert len(log.read_text().splitlines()) == 4
        (out / "sm-pair-s0/commit.txt").unlink()
        p = run(new)
        assert p.returncode == 0 and "skip sm-pair seed 0" in p.stdout and len(log.read_text().splitlines()) == 4
        p = run(new, "--force")
        assert p.returncode == 0 and log.read_text().splitlines()[4:] == [f"sm-solo 0 {new}", f"sm-pair 0 {new}"]


def test_verify_refs_check_rejects_episodes_of_another_commit(capsys):
    """check: every episode must be recorded at the set's commit, the set must say its commit, and --commit must
    match it when given."""
    rd = _refdigest()
    with tempfile.TemporaryDirectory() as tmp:
        assert _check_set(tmp, present=("sw-solo", "sw-pair")) == 0
        pub, out, scores = Path(tmp) / "refs.json", Path(tmp) / "set", Path(tmp) / "scores.json"
        args = lambda **k: SimpleNamespace(
            published=str(pub),
            out=str(out),
            scores=[str(scores)],  # noqa: E731
            only_present=False,
            physics_only=False,
            **k,
        )
        assert rd.cmd_check(args(commit="1" * 40)) == 0
        assert rd.cmd_check(args(commit="1" * 9)) == 0
        capsys.readouterr()
        assert rd.cmd_check(args(commit="3" * 40)) == 1
        text = capsys.readouterr().out
        assert "not the expected --commit" in text.splitlines()[-1] and "REJECTED" in text.splitlines()[-1], text
        ep = out / "sw-pair-s204/commit.txt"
        ep.write_text("2" * 40 + " host job 1 run tok-pair variant ''\n")
        assert rd.cmd_check(args()) == 1
        assert "episode recorded at commit 222222222, the run set is 111111111" in capsys.readouterr().out
        ep.unlink()
        assert rd.cmd_check(args()) == 1
        assert "no commit.txt for this episode" in capsys.readouterr().out
        ep.write_text("1" * 40 + " host job 1 run tok-pair variant ''\n")
        assert rd.cmd_check(args()) == 0
        dg = out / "sw-pair-s204/digest.json"
        good = json.loads(dg.read_text())
        for change, msg in (
            (dict(run="other"), "not the episode's run tok-pair"),
            (dict(commit="2" * 40), "digest made at commit 222222222"),
            (dict(commit=None, run=None), "does not record its commit and run"),
        ):
            dg.write_text(json.dumps(dict(good, **change)))
            assert rd.cmd_check(args(commit="1" * 40)) == 1
            assert msg in capsys.readouterr().out
        dg.write_text(json.dumps(good))
        assert rd.cmd_check(args()) == 0
        (out / "commit.txt").unlink()
        assert rd.cmd_check(args()) == 1
        assert "no commit.txt in" in capsys.readouterr().out


_FAKE_CAMPAIGN = """import json, os, pathlib, sys, time
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
if os.environ.get("VRTEST_FAIL"):
    sys.exit(1)
gate = os.environ.get("VRTEST_GATE")
if gate:
    pathlib.Path(gate + ".started").touch()
    while not os.path.exists(gate):
        time.sleep(0.05)
(out / "seed-0").mkdir(parents=True, exist_ok=True)
sim = float(os.environ.get("VRTEST_SIM") or pathlib.Path("VERSION").read_text())
(out / "seed-0/episode.json").write_text(json.dumps(dict(sim_s=sim, success=True)))
"""


def _stub_repo(tmp):
    """A scratch git repository with the real verify_refs, ref_run.sh and refdigest.py, a stub campaign
    (_FAKE_CAMPAIGN) and two commits (VERSION 1.0, 2.0); returns (old sha, new sha, run(commit, *extra, **env) ->
    (cmd, env)) for `verify_refs run` into tmp/out."""
    import os
    import shutil
    import subprocess

    repo = tmp / "repo"
    vr = repo / "scripts/verify_refs"
    vr.mkdir(parents=True)
    (repo / "scripts/run").mkdir(parents=True)
    for name in ("verify_refs", "ref_run.sh", "refdigest.py", "fingerprint.py"):
        shutil.copy(ROOT / "scripts/verify_refs" / name, vr / name)
    (vr / "tasks.tsv").write_text("smores\tsm\t0\t1\t--task smores --condition solo\t--task smores --condition pair\n")
    (repo / "scripts/run/campaign_run.py").write_text(_FAKE_CAMPAIGN)
    (repo / "scripts/run/run_detached.sh").write_text("")
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)  # noqa
    git("init", "-q")
    shas = []
    for version in ("1.0", "2.0"):
        (repo / "VERSION").write_text(version)
        git("add", "-A")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", version)
        shas.append(git("rev-parse", "HEAD").stdout.strip())
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "VRTEST_"))}
    env.update(TMPDIR=str(tmp), PY=sys.executable)

    def run(commit, *extra, **more):
        cmd = ["bash", str(vr / "verify_refs"), "run", "--commit", commit, "--out", str(tmp / "out"), "--seeds", "0",
               "--conds", "solo", "--repo", str(repo), "--python", sys.executable, *extra]  # fmt: skip
        return cmd, dict(env, **more)

    return shas[0], shas[1], run


def _solo_check(tmp, commit, sim_s):
    """`check --physics-only --only-present --commit` of tmp/out against a one-row published file (sm-solo seed 0)."""
    pub = tmp / f"refs-{sim_s}.json"
    row = dict(task="smores", seed=0, condition="solo", name="sm-solo", sim_s=sim_s, success=True, completion=None,
               AUC=None, states={})  # fmt: skip
    pub.write_text(json.dumps(dict(format="verify_refs/3", commit=commit, runs=[row])))
    args = SimpleNamespace(published=str(pub), out=str(tmp / "out"), scores=[], only_present=True, physics_only=True,
                           commit=commit)  # fmt: skip
    return _refdigest().cmd_check(args)


def _wait_started(gate, proc):
    import time

    t0 = time.time()
    while not Path(str(gate) + ".started").exists():
        assert time.time() - t0 < 60 and proc.poll() is None, proc.stdout.read() if proc.poll() else "slow"
        time.sleep(0.05)


def test_verify_refs_force_while_an_old_run_is_still_going(capsys):
    """`run --force` replaced an episode while its old run was still going; the replacement failed,
    the old run finished and wrote its digest into the replacement's folder, and a pinned check passed it. With the
    real ref_run.sh (stub campaign): --force at another commit is refused while the old run is live; a same-commit
    --force takes the folder over, the old run then discards its result (SUPERSEDED), and check does not pass."""
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, new, run = _stub_repo(tmp)
        out, gate = tmp / "out", tmp / "gate"
        cmd, e = run(old, VRTEST_GATE=str(gate))
        first = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        _wait_started(gate, first)
        ep = out / "sm-solo-s0"
        claim_old = (ep / "commit.txt").read_text()
        assert claim_old.split()[0] == old and " run " in claim_old
        cmd, e = run(new, "--force")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 1 and "REFUSED" in p.stdout, p.stdout + p.stderr
        assert (ep / "commit.txt").read_text() == claim_old
        cmd, e = run(old, "--force", VRTEST_FAIL="1")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 1 and "FAILED: sm-solo seed 0" in p.stdout, p.stdout + p.stderr
        claim_new = (ep / "commit.txt").read_text()
        assert claim_new.split()[0] == old and claim_new != claim_old
        gate.touch()
        text = first.communicate(timeout=120)[0]
        assert first.returncode == 1 and "FAILED: sm-solo seed 0" in text, text
        log = (out / "sm-solo-s0.log").read_bytes().decode(errors="replace")
        assert "SUPERSEDED" in log, log
        assert not (ep / "digest.json").exists(), (ep / "digest.json").read_text()
        assert (ep / "commit.txt").read_text() == claim_new
        assert [a.name for a in (out / ".attempts").iterdir()] == [Path(os.readlink(ep)).name]
        assert _solo_check(tmp, old, 1.0) == 1
        assert "MISSING smores" in capsys.readouterr().out
        cmd, e = run(old, "--force")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr + (out / "sm-solo-s0.log").read_text()
        assert _solo_check(tmp, old, 1.0) == 0, capsys.readouterr().out


def _tar_sim(tar):
    import tarfile

    with tarfile.open(tar) as t:
        m = next(m for m in t.getmembers() if m.name.endswith("episode.json"))
        return json.loads(t.extractfile(m).read())["sim_s"]


_COPY_GATE = """#!/bin/bash
if [[ -n "${VRTEST_COPY_GATE:-}" && "$*" == *stage/run.tar* ]]; then
  touch "$VRTEST_COPY_GATE.started"
  while [[ ! -f "$VRTEST_COPY_GATE" ]]; do sleep 0.05; done
fi
exec /bin/cp "$@"
"""


def test_verify_refs_a_replaced_run_never_writes_the_episode(capsys):
    """a replaced run paused just before copying run.tar, the same-commit replacement finished
    (2.0 s), then the old run copied its 1.0 s archive over the replacement's while the 2.0 s digest stayed, and the
    checks passed. Now each run writes only its own attempt folder: after the replacement, the episode's digest and
    archive are both the replacement's, the old attempt is gone, and a 1.0 s reference does not pass."""
    import os
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, _, run = _stub_repo(tmp)
        out, gate, shim = tmp / "out", tmp / "gate", tmp / "bin"
        shim.mkdir()
        (shim / "cp").write_text(_COPY_GATE)
        (shim / "cp").chmod(0o755)
        cmd, e = run(old, VRTEST_SIM="1.0")
        e.update(VRTEST_COPY_GATE=str(gate), PATH=f"{shim}:{e['PATH']}")
        first = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        _wait_started(gate, first)
        ep = out / "sm-solo-s0"
        first_attempt = os.readlink(ep) if ep.is_symlink() else None
        cmd, e = run(old, "--force", VRTEST_SIM="2.0")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        gate.touch()
        text = first.communicate(timeout=120)[0]
        assert json.loads((ep / "digest.json").read_text())["outcome"]["sim_s"] == 2.0
        assert _tar_sim(ep / "run.tar") == 2.0, "the replaced run's archive is in the episode"
        assert first.returncode == 1 and "FAILED: sm-solo seed 0" in text, text
        assert first_attempt and os.readlink(ep) != first_attempt and not (out / first_attempt).exists()
        assert [a.name for a in (out / ".attempts").iterdir()] == [Path(os.readlink(ep)).name]
        assert _solo_check(tmp, old, 2.0) == 0, capsys.readouterr().out
        assert _solo_check(tmp, old, 1.0) == 1


_QUEUE = """import json, os, sys
name = sys.argv[1]
json.dump(dict(env=dict(os.environ), argv=sys.argv[2:]), open(os.environ["VRTEST_QUEUE"] + "-" + name, "w"))
print(1)
"""


_FAKE_REFSCORE = """import json, os, pathlib, sys, time
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
rows = [(l.split("\\t") + [""] * 7)[:7] for l in pathlib.Path(a["--runs"]).read_text().splitlines() if l.strip()]
att = {(r[0], r[1], r[2], r[3]): r[6] for r in rows}
gate = os.environ.get("VRTEST_SCORE_GATE")
if gate:
    pathlib.Path(gate + ".started").touch()
    while not os.path.exists(gate):
        time.sleep(0.05)
out = [dict(set=r[0], ref_set=r[0], task=r[1], seed=int(r[2]), condition=r[3], status="scored", AUC=0.5,
            trace_sha256="t", run=r[6], inputs=dict(solo=att[(r[0], r[1], r[2], "solo")],
                                                   pair=att[(r[0], r[1], r[2], "pair")]),
            sim_s=json.loads(pathlib.Path(r[4], "episode.json").read_text())["sim_s"]) for r in rows]
pathlib.Path(a["--out"]).write_text(json.dumps(out))
"""


def test_verify_refs_score_keeps_no_scores_of_a_replaced_attempt(capsys):
    """`score` read the Fruit archives, `run --force` replaced the pair meanwhile, and the scorer
    then wrote the old attempt's scores, which both checks passed. Now score.sh writes nothing when an episode was
    switched to another attempt while it ran; a normal score afterwards records the current attempts and passes."""
    import shutil
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, _, run = _stub_repo(tmp)
        out, gate = tmp / "out", tmp / "score-gate"
        vr = tmp / "repo/scripts/verify_refs"
        shutil.copy(ROOT / "scripts/verify_refs/score.sh", vr / "score.sh")
        (vr / "refscore.py").write_text(_FAKE_REFSCORE)
        cmd, e = run(old, "--conds", "solo pair")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        score = ["bash", str(vr / "verify_refs"), "score", "--commit", old, "--out", str(out), "--repo",
                 str(tmp / "repo"), "--python", sys.executable]  # fmt: skip
        late = subprocess.Popen(score, env=dict(e, VRTEST_SCORE_GATE=str(gate)), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)  # fmt: skip
        _wait_started(gate, late)
        cmd, e = run(old, "--force", "--conds", "pair")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        gate.touch()
        text = late.communicate(timeout=120)[0]
        assert late.returncode != 0 and "changed to another attempt" in text, text
        assert not (out / "scores.json").exists()
        p = subprocess.run(score, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        tok = {c: _refdigest().run_of(out / f"sm-{c}-s0/commit.txt") for c in ("solo", "pair")}
        rows = json.loads((out / "scores.json").read_text())
        assert {r["condition"]: (r["run"], r["inputs"]) for r in rows} == {c: (tok[c], tok) for c in tok}
        pub = tmp / "refs.json"
        pub.write_text(json.dumps(dict(format="verify_refs/3", commit=old, runs=[
            dict(task="smores", seed=0, condition=c, name=f"sm-{c}", sim_s=1.0, success=True, completion=None,
                 AUC=0.5, trace_sha256="t", states={}) for c in ("solo", "pair")])))  # fmt: skip
        args = SimpleNamespace(published=str(pub), out=str(out), scores=[str(out / "scores.json")],
                               only_present=True, physics_only=False, commit=old)  # fmt: skip
        capsys.readouterr()
        assert _refdigest().cmd_check(args) == 0, capsys.readouterr().out


def _score_setup(tmp):
    """_stub_repo with the real score.sh and _FAKE_REFSCORE; returns (old sha, run, score(out) -> cmd)."""
    import shutil

    old, _, run = _stub_repo(tmp)
    vr = tmp / "repo/scripts/verify_refs"
    shutil.copy(ROOT / "scripts/verify_refs/score.sh", vr / "score.sh")
    (vr / "refscore.py").write_text(_FAKE_REFSCORE)

    def score(out):
        return ["bash", str(vr / "verify_refs"), "score", "--commit", old, "--out", str(out), "--repo",
                str(tmp / "repo"), "--python", sys.executable]  # fmt: skip

    return old, run, score


def _lockfile(out):
    """The run set's .lock opened read-write (created if missing), as `run` and `score` open it: on NFS a shared or
    exclusive flock needs a descriptor with read or write access."""
    path = Path(out) / ".lock"
    path.touch()
    return open(path, "r+")


def test_verify_refs_two_scorers_in_one_job_keep_their_own_files():
    """two scorers in one Slurm job (same job id) shared one work folder. The live set's scorer
    read its attempt ids, a copied set of the same folder name was then extracted over its files, and the live
    scores were the copy's, tagged with the live ids; both checks and publish accepted them. Each invocation now
    has its own temporary folder: the live set's scores are its own archive's."""
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, run, score = _score_setup(tmp)
        live, copy = tmp / "out", tmp / "copy/out"
        cmd, e = run(old, "--conds", "solo pair", VRTEST_SIM="2.0")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        cmd, e = run(old, "--conds", "solo pair", "--out", str(copy), VRTEST_SIM="1.0")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        g1, g2 = tmp / "live-gate", tmp / "copy-gate"
        one = subprocess.Popen(score(live), env=dict(e, JOB_ID="7", VRTEST_SCORE_GATE=str(g1)),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # fmt: skip
        _wait_started(g1, one)
        two = subprocess.Popen(score(copy), env=dict(e, JOB_ID="7", VRTEST_SCORE_GATE=str(g2)),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # fmt: skip
        _wait_started(g2, two)
        g1.touch()
        text = one.communicate(timeout=120)[0]
        g2.touch()
        text2 = two.communicate(timeout=120)[0]
        assert one.returncode == 0 and two.returncode == 0, text + text2
        rows = json.loads((live / "scores.json").read_text())
        assert sorted(r["sim_s"] for r in rows) == [2.0, 2.0], (rows, text)
        assert sorted(r["sim_s"] for r in json.loads((copy / "scores.json").read_text())) == [1.0, 1.0], text2


def _force_waiting_at_set_lock(tmp, out, commit, run):
    """Confirm the actual writer is contending on this set's held flock before inspecting the set."""
    import os
    import shutil
    import signal
    import subprocess

    def snapshot():
        return (
            os.readlink(out / "sm-pair-s0"),
            (out / "commit.txt").read_bytes(),
            (out / "requested.tsv").read_bytes(),
            sorted(path.name for path in (out / ".attempts").iterdir()),
        )

    before = snapshot()
    gate = tmp / "writer-contended"
    probe = tmp / "lock-probe"
    probe.mkdir()
    wrapper = probe / "flock"
    wrapper.write_text("""#!/bin/sh
set -eu
for fd do :; done
if [ ! -e "$VRTEST_WAIT.started" ] && [ "/proc/self/fd/$fd" -ef "$VRTEST_LOCK" ]; then
    rc=0
    "$VRTEST_FLOCK" -n -E 73 "$@" || rc=$?
    if [ "$rc" != 73 ]; then
        echo "expected flock contention on the held set lock, got $rc" >&2
        exit 1
    fi
    touch "$VRTEST_WAIT.started"
fi
exec "$VRTEST_FLOCK" "$@"
""")
    wrapper.chmod(0o755)
    cmd, env = run(commit, "--force", "--conds", "pair")
    real_flock = shutil.which("flock", path=env["PATH"])
    assert real_flock is not None
    env.update(PATH=str(probe) + os.pathsep + env["PATH"], VRTEST_FLOCK=real_flock,
               VRTEST_LOCK=str(out / ".lock"), VRTEST_WAIT=str(gate))
    writer = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              start_new_session=True)
    try:
        _wait_started(gate, writer)
        assert writer.poll() is None
        assert snapshot() == before, "writer changed the set while another process held the set lock"
    except BaseException:
        if writer.poll() is None:
            os.killpg(writer.pid, signal.SIGKILL)
        writer.communicate()
        raise
    return writer, before[0]


def test_verify_refs_score_and_run_take_turns_at_the_set_lock():
    """a solo retry switched its episode between the scorer's last link check and its final
    rename, and the old scorer then overwrote a valid score file. `run` now switches an episode, and `score` checks
    the links and writes its scores, only while holding the set's .lock."""
    import fcntl
    import os
    import shutil
    import subprocess
    import time

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, run, score = _score_setup(tmp)
        out, gate = tmp / "out", tmp / "gate"
        cmd, e = run(old, "--conds", "solo pair")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        ep = out / "sm-pair-s0"
        with _lockfile(out) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            sc = subprocess.Popen(score(out), env=dict(e, VRTEST_SCORE_GATE=str(gate)), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)  # fmt: skip
            _wait_started(gate, sc)
            gate.touch()
            time.sleep(1.5)
            assert sc.poll() is None and not (out / "scores.json").exists(), "score wrote while the set was locked"
            cur = os.readlink(ep)
            new = cur.rsplit(".", 1)[0] + "." + "ab" * 12
            shutil.copytree(out / cur, out / new, symlinks=True)
            text = (out / cur / "commit.txt").read_text()
            (out / new / "commit.txt").write_text(text.replace(cur.rsplit(".", 1)[1], "ab" * 12))
            os.symlink(new, out / ".link.t")
            os.replace(out / ".link.t", ep)
        text = sc.communicate(timeout=120)[0]
        assert sc.returncode != 0 and "changed to another attempt" in text, text
        assert not (out / "scores.json").exists()
        with _lockfile(out) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ru, before = _force_waiting_at_set_lock(tmp, out, old, run)
        text = ru.communicate(timeout=120)[0]
        assert ru.returncode == 0 and os.readlink(ep) != before, text


def test_verify_refs_publish_and_check_read_one_state_of_the_set():
    """`publish` read the digests, a pair retry was run and scored meanwhile, and it then published
    the old attempt's physics with the retry's B, a row that neither attempt reproduces. `check` and `publish` now
    read the set under its shared .lock: they wait while the lock is held exclusively (a launcher switching an
    episode, a scorer writing), and a launcher waits while they read."""
    import fcntl
    import os
    import subprocess
    import time

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, run, _ = _score_setup(tmp)
        out = tmp / "out"
        cmd, e = run(old, "--conds", "solo pair")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        vr = tmp / "repo/scripts/verify_refs/verify_refs"
        publish = ["bash", str(vr), "publish", "--commit", old, "--out", str(out)]
        with _lockfile(out) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pu = subprocess.Popen(publish, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(1.5)
            assert pu.poll() is None, "publish read the set while it was locked: " + pu.stdout.read()
        text = pu.communicate(timeout=120)[0]
        assert pu.returncode == 0 and len(json.loads(text)["runs"]) == 2, text
        ep = out / "sm-pair-s0"
        with _lockfile(out) as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            ru, before = _force_waiting_at_set_lock(tmp, out, old, run)
        text = ru.communicate(timeout=120)[0]
        assert ru.returncode == 0 and os.readlink(ep) != before, text


def test_verify_refs_readers_lock_a_set_they_cannot_write():
    """with the set's .lock at mode 0444 a publisher could not open it for appending, skipped the
    lock, and published the first attempt's physics with the retry's B. Readers now open the lock read-only and hold
    it shared, so they wait for a writer; a set whose lock can be neither opened nor created is refused unless it is
    read as a frozen copy (--snapshot)."""
    import fcntl
    import os
    import subprocess
    import time

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, run, _ = _score_setup(tmp)
        out = tmp / "out"
        cmd, e = run(old, "--conds", "solo pair")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        vr = tmp / "repo/scripts/verify_refs/verify_refs"
        publish = ["bash", str(vr), "publish", "--commit", old, "--out", str(out)]
        with _lockfile(out) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (out / ".lock").chmod(0o444)
            pu = subprocess.Popen(publish, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(1.5)
            assert pu.poll() is None, "publish read the set while it was locked: " + pu.stdout.read()
        text = pu.communicate(timeout=120)[0]
        (out / ".lock").chmod(0o644)
        assert pu.returncode == 0 and len(json.loads(text)["runs"]) == 2, text
        ep = out / "sm-pair-s0"
        with _lockfile(out) as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            before = os.readlink(ep)
            cmd, e = run(old, "--force", "--conds", "pair")
            ru = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(2.0)
            assert os.readlink(ep) == before, "run switched the episode while the set was being read"
        text = ru.communicate(timeout=120)[0]
        assert ru.returncode == 0 and os.readlink(ep) != before, text
        (out / ".lock").unlink()
        out.chmod(0o555)
        try:
            p = subprocess.run(publish, env=e, capture_output=True, text=True)
            assert p.returncode != 0 and "cannot lock" in p.stdout + p.stderr, p.stdout + p.stderr
            p = subprocess.run(publish + ["--snapshot"], env=e, capture_output=True, text=True)
            assert p.returncode == 0 and len(json.loads(p.stdout)["runs"]) == 2, p.stdout + p.stderr
        finally:
            out.chmod(0o755)


def test_verify_refs_a_queued_run_of_a_replaced_attempt_does_not_start(capsys):
    """a submitted Fruit pair waited in the queue, a same-commit --force retry claimed the episode
    and failed, then the queued job started, claimed the episode again and passed the checks. Now the launcher reserves
    each attempt before it submits it: the queued job of the replaced attempt exits SUPERSEDED without running."""
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old, _, run = _stub_repo(tmp)
        out, q = tmp / "out", tmp / "queue.py"
        q.write_text(_QUEUE)
        cmd, e = run(old, "--submit", f"{sys.executable} {q} {{name}}", VRTEST_QUEUE=str(tmp / "queued"))
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        queued = json.loads((tmp / "queued-vr-sm-solo-s0").read_text())
        cmd, e = run(old, "--force", VRTEST_FAIL="1")
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        assert p.returncode == 1 and "FAILED: sm-solo seed 0" in p.stdout, p.stdout + p.stderr
        assert _solo_check(tmp, old, 1.0) == 1
        late = subprocess.run(["bash", *queued["argv"]], env=queued["env"], capture_output=True, text=True)
        assert late.returncode == 4 and "SUPERSEDED" in late.stdout, late.stdout + late.stderr
        assert not (out / "sm-solo-s0/digest.json").exists()
        assert len(list((out / ".attempts").iterdir())) == 1
        capsys.readouterr()
        assert _solo_check(tmp, old, 1.0) == 1
        assert "MISSING smores" in capsys.readouterr().out
