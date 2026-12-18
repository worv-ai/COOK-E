"""The person's cracker approach: half steps toward the plate, the target itself once a move stalls."""

from types import SimpleNamespace

import numpy as np

from scripts.run.canape.visible_stack import cracker_approach_waypoints as approach

TARGET = np.array([0.0, -0.20, 1.10])
GOAL = TARGET - [0.0, 0.0, approach.HOVER_REDUCTION_M]


def phase(start):
    """The wrapped 'over the plate' phase and a person whose measured pinch the test moves."""
    original = dict(
        kind="steps", name="over the plate", steps=[lambda h: {"r": dict(zip(approach.AXES, map(float, TARGET)))}]
    )
    scene = SimpleNamespace(actor_label="person:1")
    lay = approach.wrapped(lambda *a, **k: [original, dict(kind="steps", name="let go", steps=[])])
    over, _ = lay(scene, "cracker_r_3", None, None, release_ready=lambda h: False)
    events = []
    h = SimpleNamespace(
        pinch=np.asarray(start, float),
        frame=SimpleNamespace(point=lambda p: np.asarray(p, float)),
        _emit=lambda kind, **kw: events.append(kw),
    )
    h.measured_pinch = lambda side: h.pinch
    return over, h, events


def command(over, h):
    axes = over["steps"].pop(0)(h)["r"]
    return np.array([axes[k] for k in approach.AXES])


def test_free_approach_keeps_bounded_half_steps():
    over, h, events = phase(GOAL + [0.0, 0.30, 0.20])
    for _ in range(4):
        here = h.pinch.copy()
        point = command(over, h)
        step = np.linalg.norm(point - here)
        assert step <= approach.STEP_CAP_M + 1e-9
        assert step >= min(0.5 * np.linalg.norm(GOAL - here), approach.STEP_CAP_M) - 1e-9
        h.pinch = here + 0.8 * (point - here)
    assert not any(e["stalled_to_target"] for e in events)
    assert not over["until"](h)


def test_stalled_approach_commands_the_target_itself():
    over, h, events = phase(GOAL + [0.0, 0.04, 0.11])
    first = command(over, h)
    assert np.linalg.norm(first - h.pinch) < np.linalg.norm(GOAL - h.pinch)
    h.pinch = h.pinch + 0.2 * (first - h.pinch)
    np.testing.assert_allclose(command(over, h), GOAL)
    assert [e["stalled_to_target"] for e in events] == [False, True]
    h.pinch = GOAL + [0.0, 0.0, 0.02]
    assert over["until"](h)
    assert over["required"] and len(over["steps"]) == approach.MAX_STEPS - 2
