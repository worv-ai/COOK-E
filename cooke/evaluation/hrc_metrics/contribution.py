"""C, the robot contribution (stdlib only): the robot's share of the subtasks completed in an episode.

C = subtasks completed by the robot / all subtasks completed by either partner. A subtask counts when its result
holds at the end of the episode, and goes to whoever did it. Each task's adapter lists its subtasks and credit rule:
Canape a placed layer; Fruit Skewer a skewer picked, a piece threaded and a skewer served; S'mores a layer in place
and a skewer taken, racked and unracked; Sandwich the items of the final stack, the sauce, and each toasted bread's
loading and lever press; Cleanup the goal conditions met at the end. C is None when the run completed no subtask or
its records are missing.
"""

from __future__ import annotations

from .records import episode_dir


def contribution(run_dir, adapter):
    """{C, C_robot_units, C_units, C_unit, C_error} for one run directory (or episode folder)."""
    try:
        rec = adapter.contribution(episode_dir(run_dir))
    except Exception as e:
        return dict(C=None, C_robot_units=None, C_units=None, C_unit=None, C_error=f"{type(e).__name__}: {e}")
    total, robot = rec.get(adapter.units_field), rec.get("by_robot")
    c = (robot or 0) / total if total and robot is not None else None
    return dict(C=c, C_robot_units=robot, C_units=total, C_unit=rec.get("unit"), C_error=None)
