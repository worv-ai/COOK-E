"""Is a finished episode valid to score? Read-only, standard library only (the scorers import it).

A run whose physics failed (MuJoCo's bad-state warning, or the simulation clock moving backwards when MuJoCo reset
the state) is invalid: no score, never a normal timeout or a task failure. The runners record it as stop
``infra_error_physics`` with a ``physics_failure`` record in episode.json (``physics_guard``). Older runs carry the
same fact under the names the runners used before the shared guard; they are recognised too.
"""

from __future__ import annotations

PHYSICS_STOP = "infra_error_physics"
LEGACY_PHYSICS_STOPS = ("physics_unstable",)
LEGACY_PHYSICS_TEXT = ("physics unstable", "physics went unstable", "mujoco reset the simulation")
PHYSICS_KEYS = ("physics_failure", "physics_reset", "physics_unstable_s")


def physics_failure(episode) -> dict | None:
    """The physics-failure record of an episode.json dict, or None when its physics did not fail.

    Returns the runner's ``physics_failure`` record when present, else a short record built from the legacy markers
    (``{"stop": ..., "source": key}``)."""
    if not isinstance(episode, dict):
        return None
    record = episode.get("physics_failure")
    if isinstance(record, dict):
        return record
    stop = episode.get("stop")
    stop = stop if isinstance(stop, str) else episode.get("stopped")
    stop = stop if isinstance(stop, str) else ""
    if stop == PHYSICS_STOP or stop in LEGACY_PHYSICS_STOPS or any(t in stop.lower() for t in LEGACY_PHYSICS_TEXT):
        return dict(stop=stop, source="stop")
    for key in PHYSICS_KEYS[1:]:
        if episode.get(key) is not None:
            return dict(stop=stop or PHYSICS_STOP, source=key, value=episode.get(key))
    return None


def invalid_reason(episode) -> str | None:
    """Why the episode must not be scored (a physics failure), or None. One line for score rows and notes."""
    record = physics_failure(episode)
    if record is None:
        return None
    message = record.get("message")
    if message:
        return f"invalid: {PHYSICS_STOP}: {message}"
    what = record.get("value", record.get("stop"))
    return f"invalid: {PHYSICS_STOP}: physics failed ({record.get('source')}: {what})"
