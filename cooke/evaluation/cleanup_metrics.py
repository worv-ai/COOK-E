"""Kitchen Cleanup through the shared scorer: cleanup_score's metrics in run_metrics' report format.

The references are this task's own. A run scoring itself uses the reference episodes $CLEANUP_SCORE_REF_SOLO and
$CLEANUP_SCORE_REF_PAIR; without them the report says AUC, S and B are unavailable (the evaluation's in-run call,
cleanup/benchmark.py campaign_finish, sets neither). Every reported number (board, videos, tables) uses
committed=True: the committed reference file configs/tasks/cleanup/score.json (a mean-over-seeds format), the same
file cleanup_score.py --calibration reads. A run that names no config, or the benchmark config ``cleanup``, is scored
with it; a run of another config has no committed reference. Calibration never comes from another task.
"""

import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "cleanup"
CALIBRATION = ROOT / "configs/tasks/cleanup/score.json"


def calibration_for(folder) -> Path:
    """The committed reference file of the run's benchmark config (benchmark.json "config"): configs/tasks/cleanup/
    score.json for the benchmark config or none named; another config has no committed reference."""
    try:
        config = json.loads((Path(folder) / "benchmark.json").read_text()).get("config")
    except (OSError, ValueError):
        config = None
    return CALIBRATION if config in (None, DEFAULT_CONFIG) else ROOT / f"configs/tasks/cleanup/{config}_score.json"


def _number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _reference(score, committed=False, folder=None):
    calibration = calibration_for(folder) if folder is not None else CALIBRATION
    if committed and calibration.is_file():
        return score.load_calibration(calibration)
    solo, pair = os.environ.get("CLEANUP_SCORE_REF_SOLO"), os.environ.get("CLEANUP_SCORE_REF_PAIR")
    return score.make_ref(Path(solo), Path(pair) if pair else None) if solo else None


def _invalid(folder):
    """run_metrics.invalid_report of a run whose physics failed, else None."""
    from .run_metrics import invalid_report
    from .validity import invalid_reason

    path = Path(folder) / "episode.json"
    episode = json.loads(path.read_text()) if path.is_file() else {}
    reason = invalid_reason(episode)
    return invalid_report(folder, episode, reason) if reason is not None else None


def score_reason(result, reference, committed, folder):
    """Why AUC, S or B is missing ("" when all three are there): the scorer's rejection of the reference (its
    notes say the same), no reference at all, or another gap (the scorer's notes)."""
    metrics = result.get("metrics") or {}
    if all(_number(metrics.get(k)) is not None for k in ("AUC", "S", "B")):
        return ""
    if reference is None:
        if committed:
            return (f"no committed Cleanup calibration for this run's config ({calibration_for(folder)}) and no "
                    "CLEANUP_SCORE_REF_SOLO: AUC, S and B not computed")
        return "AUC, S and B need CLEANUP_SCORE_REF_SOLO and CLEANUP_SCORE_REF_PAIR"
    rejected = (result.get("details") or {}).get("reference_rejected")
    if rejected:
        return f"the reference does not apply ({rejected}): AUC, S and B not computed"
    missing = [k for k in ("AUC", "S", "B") if _number(metrics.get(k)) is None]
    notes = "; ".join(result.get("notes") or []) or "no note"
    return f"{', '.join(missing)} not computed ({notes})"


def score_run(folder, calibration=None, *, committed=False):
    sys.path.insert(0, str(ROOT))
    from scripts.run.cleanup import cleanup_score

    folder = Path(folder)
    invalid = _invalid(folder)
    if invalid is not None:
        return invalid
    reference = _reference(cleanup_score, committed, folder)
    result = cleanup_score.score_folder(folder, reference)
    if result.get("error"):
        raise ValueError(result["error"])
    (folder / "score.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    metrics = result.get("metrics") or {}
    episode = json.loads((folder / "episode.json").read_text())
    reason = score_reason(result, reference, committed, folder)
    row = dict(
        run=str(folder),
        source=str(folder),
        success=episode.get("M1_success"),
        observed_s=_number((episode.get("M3_time") or {}).get("sim_s")),
        AUC=_number(metrics.get("AUC")),
        S=_number(metrics.get("S")),
        B=_number(metrics.get("B")),
        trace=[],
        notes=[],
        score_reason=reason,
    )
    path = getattr(reference, "path", None)
    used = dict(
        kind="committed" if path else "reference episodes" if reference else None,
        path=path or (os.environ.get("CLEANUP_SCORE_REF_SOLO") if reference else None),
        sha256=getattr(reference, "sha256", None),
    )
    return dict(
        status="diagnostic estimate; Kitchen Cleanup calibration" if reference else "unavailable: no Cleanup reference",
        references=[],
        limitations=["Full metric catalogue: score.json"],
        runs=[row],
        calibration_file=used,
    )
