"""The one place a recorded episode row becomes visuals: every renderer (live, offline, export) goes through here.

A row of ``states/*.npz`` (or ``initial_state.npz``) holds the MuJoCo state plus scene-rule state that lives outside
MjData: the pour (``pour_stream`` / ``pour_beads``, drawn as the rope and the sauce beads, see
``sauce.trail.apply_pour_visuals``) and the RoboCasa fixtures (``fixtures``).
:func:`apply_recorded_visuals` writes all of it onto a render model; a new scene rule with recorded visuals adds its
step here, not at the call sites. Pork-ribs rule tints are not recorded per tick yet (they would need a
``row["tint_rgba"]``), so replays show the authored colours there.
"""

from __future__ import annotations

import mujoco

STATE_KEYS = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")


def _configuration(metadata: dict | None) -> dict:
    """An episode manifest or its ``configuration`` dict (both are accepted)."""
    metadata = metadata or {}
    return metadata.get("configuration", metadata)


def pour_visual(metadata: dict | None) -> dict | None:
    """The episode's ``pour_visual`` (names and constants to redraw ``pour_*`` rows), or None."""
    return _configuration(metadata).get("pour_visual")


def dynamic_geom_names(metadata: dict | None) -> list[str]:
    """Names of geoms whose colour, pose or size a recorded row changes (pour rope and beads, fixture indicators).

    Pork ribs: none (their tints are not recorded per tick).
    """
    config = _configuration(metadata)
    names = []
    pour = pour_visual(metadata)
    if pour:
        for group in (*pour.get("drops", []), *pour.get("beads", [])):
            names.extend(group)
    names.extend(i["name"] for i in config.get("fixture_visual", {}).get("indicators", []) if i["kind"] == "geom")
    return list(dict.fromkeys(names))


def load_recorded_state(model, data, row: dict, sim_time: float | None = None) -> None:
    """Write a row's MuJoCo state (post-step: ``qpos``, ``qvel``, ...) into ``data`` and run ``mj_forward``."""
    for name in STATE_KEYS:
        if name in row:
            getattr(data, name)[:] = row[name]
    if sim_time is None and "sim_time" in row:
        sim_time = row["sim_time"]
    if sim_time is not None:
        data.time = float(sim_time)
    mujoco.mj_forward(model, data)


def apply_recorded_visuals(model, data, row: dict, metadata: dict | None, cache: dict | None = None) -> None:
    """Draw a row's scene-rule visuals on ``model``; ``data`` must already hold the row's kinematics.

    1. pour: rope and sauce beads from ``pour_stream`` / ``pour_beads`` with the episode's ``pour_visual``;
    2. pork-ribs rule tints: not recorded per tick, nothing to draw;
    3. RoboCasa fixtures: flame/water/coffee/glow levels from ``fixtures`` with the episode's ``fixture_visual``.

    ``metadata`` is the manifest or its ``configuration``. ``cache`` (any dict, reused across rows) keeps name ->
    id lookups per model, since a render model with avatar geoms has other geom ids than the physics model.
    """
    meta = pour_visual(metadata)
    if meta is not None and "pour_beads" in row:
        from cooke.kitchen.effects.trail import apply_pour_visuals

        per_model = {} if cache is None else cache.setdefault(id(model), {})
        apply_pour_visuals(model, data, row, meta, per_model)
    fixture_meta = _configuration(metadata).get("fixture_visual")
    if fixture_meta is not None and "fixtures" in row:
        from cooke.kitchen.fixture_functions import apply_fixture_visuals

        per_model = {} if cache is None else cache.setdefault((id(model), "fixtures"), {})
        apply_fixture_visuals(model, row["fixtures"], fixture_meta, per_model)
