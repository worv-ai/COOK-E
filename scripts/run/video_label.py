"""The board video's condition, task, label and title for one recorded episode (read by hrc_videos.sh).

    python scripts/run/video_label.py EPISODE_FOLDER

prints one tab-separated line: condition (robot, solo or pair), task, label, title. The label uses the team's words,
"latency-free" / "latency-aware", never the config values freeze / charged.

Sources, first found wins:
1. ``case.json`` in the episode folder or up to three folders above it. campaign_run writes it into every seed folder:
   the task, the condition and, for an --eval-mode run, the evaluation mode's robot timing and communication.
2. The episode's own fields, for episodes recorded before case.json: Fruit's ``condition``, ``timing``,
   ``task_information``, ``benchmark_setting`` and ``communication.enabled``; the State Engine baselines' ``people``
   (one person: solo, two: pair).
A field no source gives is printed as "unknown", never guessed from defaults.
"""

import json
import sys
from pathlib import Path

TITLES = {
    "sandwich": "Making a sandwich together",
    "fruit-skewer": "Making fruit skewers together",
    "canape": "Making canapés together",
    "cleanup": "Cleaning up the kitchen together",
    "smores": "Making s'mores together",
}


def find_case(folder: Path):
    for directory in [folder, *list(folder.parents)[:3]]:
        if (directory / "case.json").is_file():
            return json.loads((directory / "case.json").read_text())
    return {}


def guess_task(episode: dict, folder: Path):
    """For episodes without case.json: the recorded task or scene file names the task (file names, and the task folder
    of a configs/tasks/<task>/ file, only: a run folder's own name, such as fruit-human-solo-1, is no evidence)."""

    def name(value):
        path = Path(str(value or ""))
        return f"{path.parent.name} {path.name}" if path.parent.parent.name == "tasks" else path.name

    text = " ".join(name(episode.get(k)) for k in ("task", "scenario", "recipe")).lower()
    for key, task in (
        ("fruit", "fruit-skewer"),
        ("canape", "canape"),
        ("cleanup", "cleanup"),
        ("smores", "smores"),
        ("sandwich", "sandwich"),
    ):
        if key in text:
            return task
    if "M2_progress" in episode:
        return "cleanup"
    return "unknown"


def label(folder: Path):
    episode = json.loads((folder / "episode.json").read_text())
    case = find_case(folder)
    task = case.get("task") or episode.get("task")
    if task not in TITLES:
        task = guess_task(episode, folder)
    condition = case.get("condition") or episode.get("condition")
    if condition is None and isinstance(episode.get("people"), list):
        condition = "solo" if len(episode["people"]) == 1 else "pair"
    condition = {"collab": "robot"}.get(condition, condition or "unknown")
    evaluation = case.get("evaluation") or {}
    if evaluation:
        timing = {"freeze": "latency-free", "charged": "latency-aware"}.get(evaluation.get("robot_inference"), "unknown")
        comm = {True: "comm on", False: "comm off"}.get(evaluation.get("communication"), "comm unknown")
        information = (evaluation.get("information") or "unknown").replace("-", " ")
        text = f"{timing} · {information} · {comm}"
    elif condition == "robot":
        timing = {"free": "latency-free", "freeze": "latency-free", "charged": "latency-aware"}.get(
            episode.get("timing"), "unknown"
        )
        info, setting = episode.get("task_information"), episode.get("benchmark_setting")
        talk = (episode.get("communication") or {}).get("enabled")
        comm = "comm off" if talk is False or setting == "shared" and talk is None else "comm on"
        text = f"{timing} · {(info or 'unknown').replace('-', ' ')} · {comm}"
    else:
        text = {"solo": "one human", "pair": "two humans"}.get(condition, "unknown")
    return condition, task, text, TITLES.get(task, "unknown task")


if __name__ == "__main__":
    print("\t".join(label(Path(sys.argv[1]))))
