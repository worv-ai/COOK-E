"""Re-score stored runs with this checkout's committed scorers.

The stored runs are not in the repo. Set HRC_STORED_RUNS to the folder that holds them (the team's runs/ folder, with
phys-335426/{sw,cn,cl,fr}-{solo,pair}.tar, the H-R tars named below and fruit-skillcheck-v5c-327424/episodes/); without
it every test here is skipped. A run is unpacked into a temporary folder (the scorers write into the run folder) with
the same files left out, and scored, as the reference re-score did. The expected numbers are that re-score
(its reference and H-R lists).

- References (H, H-H of): one human S = 0, B = 1 and two humans S = 1, on every task (Canapé: the median
  seed 2, whose B is 0.999, not exactly 1). Fruit is scored against the seed-7 references at T = 444.8 s, the
  simulation_s of configs/tasks/fruit-skewer/task.yaml for the pattern4x4 recipe these stored runs used (the
  types2x2 recipe has its own limit), as the Fruit scoring does.
- One stored H-R run per task: its AUC, S and B pinned. Sandwich's stored H-R runs no longer match the committed
  recipe: the committed score is "unavailable" and the S/B pin is the one with the run's recorded calibration.json.
"""

import atexit
import fnmatch
import functools
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]
ENV = "HRC_STORED_RUNS"
RUNS = Path(os.environ[ENV]) if os.environ.get(ENV) else None
pytestmark = pytest.mark.skipif(RUNS is None or not RUNS.is_dir(), reason=f"{ENV} (the stored runs folder) is not set")

EXCLUDE = ("*/states/*", "*.mp4", "*.npz", "*.jpg", "*.jpeg", "*.png", "*/views/*", "*.mjb*", "*/frames/*",
           "*/scene_cache/*", "*/source/*", "*rack_contacts.jsonl", "*/queue.sqlite*")  # fmt: skip


@functools.lru_cache(maxsize=None)
def scratch() -> Path:
    path = Path(tempfile.mkdtemp(prefix="hrc-stored-runs-"))
    atexit.register(shutil.rmtree, path, True)
    return path


@functools.lru_cache(maxsize=None)
def unpack(tar_name: str) -> Path:
    """The tar's kept members, extracted once per test session."""
    path = RUNS / tar_name
    if not path.is_file():
        pytest.skip(f"{path} is missing")
    out = scratch() / tar_name.replace("/", "_").removesuffix(".tar")
    out.mkdir()
    with tarfile.open(path) as tar:
        for member in tar:
            if not (member.isfile() or member.isdir()) or any(fnmatch.fnmatch(member.name, p) for p in EXCLUDE):
                continue
            try:
                tar.extract(member, out, filter="data")
            except TypeError:
                tar.extract(member, out)
    return out


def run_folder(tar_name: str, seed: str | None = None, marker: str = "engine.jsonl") -> Path:
    """The one run folder in the tar (the folder with ``marker`` and an episode.json), or the one of ``seed``."""
    found = sorted(p.parent for p in unpack(tar_name).rglob(marker) if (p.parent / "episode.json").is_file())
    if seed is not None:
        found = [p for p in found if f"seed-{seed}" in p.parts]
    assert len(found) == 1, (tar_name, seed, found)
    return found[0]


def first(report):
    return (report.get("runs") or [{}])[0]


def sandwich(folder, committed=True):
    from cooke.evaluation import run_metrics as rm

    return rm.score_run(folder, committed=committed)


def canape(folder):
    from cooke.evaluation import canape_metrics as cm

    if (folder / "metrics.json").is_file() and not (folder / "metrics.recorded.json").is_file():
        shutil.copy(folder / "metrics.json", folder / "metrics.recorded.json")
    return first(cm.score_run(folder, committed=True))


FRUIT_PATTERN4X4_LIMIT_S = 444.8


def fruit(folder):
    """fruit_metrics against the seed-7 references (as the Fruit scoring and the reference re-score)."""
    from cooke.evaluation import fruit_metrics as fm

    skill = RUNS / "fruit-skillcheck-v5c-327424" / "episodes"
    if not skill.is_dir():
        pytest.skip(f"{skill} is missing")
    solo, pair = run_folder("phys-335426/fr-solo.tar", "7"), run_folder("phys-335426/fr-pair.tar", "7")
    T = FRUIT_PATTERN4X4_LIMIT_S
    costs = fm.build_costs(solo / "episode.json", sorted(skill.glob("*.json")))
    active = fm.active_work(solo)
    rows = [fm.run_metrics(n, f, costs, T, active) for n, f in (("solo7", solo), ("pair7", pair), ("run", folder))]
    fm.collab_scores(rows, "solo7", "pair7")
    return rows[2]


def close(row, **expected):
    for key, value in expected.items():
        assert row[key] == pytest.approx(value, rel=1e-9, abs=1e-12), (key, row[key], value)


def test_sandwich_references_score_solo_0_1_and_pair_1():
    solo = first(sandwich(run_folder("phys-335426/sw-solo.tar")))
    pair = first(sandwich(run_folder("phys-335426/sw-pair.tar")))
    close(solo, S=0.0, B=1.0, AUC=0.6893917935791753)
    close(pair, S=1.0, AUC=0.7153880642526471, B=0.7769616026711497)
    assert solo["success"] and pair["success"]


def test_canape_references_score_solo_0_1_and_pair_1_on_the_median_seed():
    solo = canape(run_folder("phys-335426/cn-solo.tar", "2"))
    pair = canape(run_folder("phys-335426/cn-pair.tar", "2"))
    close(solo, S=0.0, B=0.9990051730998802, AUC=0.7409856701314631)
    close(pair, S=1.0, AUC=0.85958339782449, B=0.4894548348578581)


def test_fruit_references_score_solo_0_1_and_pair_1():
    solo = fruit(run_folder("phys-335426/fr-solo.tar", "7"))
    pair = fruit(run_folder("phys-335426/fr-pair.tar", "7"))
    close(solo, S=0.0, B=1.0, AUC=0.752233)
    close(pair, S=1.0, AUC=0.863125, B=0.4738)


def test_stored_hr_scores_canape():
    close(canape(run_folder("ov-ca-lft-argon-332270.tar")), AUC=0.7553222696937765, S=0.14097349005935847,
          B=0.9213434811382052)  # fmt: skip


def test_stored_hr_scores_fruit():
    close(fruit(run_folder("paid-fr-lft-328973.tar")), AUC=0.679243, S=-0.6582, B=1.0137)


def test_characterization_stored_hr_scores_sandwich():
    """PINS CURRENT BEHAVIOUR, does not endorse it (scoring-config-tests 10, the Sandwich bottle-placement rescore): the
    stored Sandwich H-R runs no longer match the committed score file's recipe, so the committed
    score is unavailable; the run's own recorded calibration.json still scores it."""
    folder = run_folder("ov-sw-lft-astra-332294.tar")
    committed = sandwich(folder)
    assert committed["status"] == "unavailable: recipe differs from the calibrated sandwich recipe"
    assert first(committed)["S"] is None
    close(first(sandwich(folder, committed=False)), AUC=0.602109642695558, S=-1.7037777576824205,
          B=1.0751879699251603)  # fmt: skip
