"""canape_skills.held_put_down (Canape H+R): a put_down redirect after a slice placement that stopped in its tip starts
clear of that motion (set 4), ported from the Canape task branch. This branch has no _release_unheld, so
the file holds only the redirect tests."""

from types import SimpleNamespace

import numpy as np

from cooke.tasks.canape import skills as cs


def redirect_executor(**slice_state):
    from unittest import mock  # noqa: F401  (patched by the caller)

    log = []
    h = SimpleNamespace(
        attached={"cracker_r_3": ("l",)}, log=log, queue=["old"], frames=["f"], events=["e"],
        failed="tip the slice down: Standing movement could not be planned: Residuals are not finite in the initial point.",
        blocked_reason=None, recovery_error=None, skill_recovery=None, release_checks={}, tries=2, state="blocked",
        next_ask=0.0, _execution_paused=True, allowed=None, step_toward=True, precise_motion=False,
        placement_path_guard=None, slice_descent_guard=None, carried_path=None, carried_turn={},
        wrist_rotation={"l": "the wrist of the last move", "r": None}, extra_rot={"l": None, "r": None},
        reach_rotation={}, reach_progress=1.0,
    )  # fmt: skip
    for k, v in slice_state.items():
        setattr(h, k, v)
    h.sync_pose = lambda: None
    h.reset_motion_constraints = lambda: None
    h._emit = lambda kind, **kw: log.append((kind, kw))
    ex = SimpleNamespace(
        human=h, scene=SimpleNamespace(), engine=SimpleNamespace(), results=[], data=SimpleNamespace(time=42.83),
        execution_time=42.83,
        current=dict(task="ShiftBase_canape_8", info=dict(item="cracker_r_3"), t_start=23.24, execution_id="e1",
                     attempt_id="a1"),
    )  # fmt: skip
    return ex, h


def put_down_source(ex):
    from unittest import mock

    from cooke.tasks.canape import bowl_motion as canape_bowl_motion
    from cooke.human import human_skills

    offer = dict(item="cracker_r_3", destinations=[dict(on="source", xy=[0.3, -0.2])])
    with mock.patch.object(cs, "held_offer", return_value=offer), \
            mock.patch.object(cs, "_source_drop", return_value=np.array([0.3, -0.2, 0.95])), \
            mock.patch.object(human_skills, "all_bystanders", return_value=[]), \
            mock.patch.object(canape_bowl_motion, "bowl_place", return_value=[dict(kind="steps", name="x")]):
        return cs.held_put_down(ex, "source")


def test_a_redirect_after_a_failed_slice_tip_starts_clear_of_it():
    ex, h = redirect_executor(carried_turn={"l": dict(start=1, target=2)}, carried_path=object(),
                              slice_descent_guard=object(), wrist_rotation={"l": "tipped slice", "r": None})
    assert put_down_source(ex) is None
    assert ex.current["task"] == "PutDownHeld"
    assert (h.carried_path, h.slice_descent_guard, h.placement_path_guard) == (None, None, None)
    assert (h.carried_turn, h.reach_rotation, h.reach_progress) == ({}, {}, 1.0)
    assert h.wrist_rotation == {"l": None, "r": None}
    assert h.attached == {"cracker_r_3": ("l",)}
    assert [k for k, _ in h.log] == ["held_redirect_cleared_slice_motion"]


def test_an_ordinary_redirect_keeps_its_motion_state():
    ex, h = redirect_executor()
    assert put_down_source(ex) is None
    assert h.wrist_rotation == {"l": "the wrist of the last move", "r": None}
    assert h.log == []


def test_a_redirect_at_the_start_of_an_opening_keeps_the_piece_in_the_hand():
    ex, h = redirect_executor()
    h.body = SimpleNamespace(held={"l": None, "r": None})
    assert put_down_source(ex) is None
    assert h.body.held == {"l": "cracker_r_3", "r": None} and h.attached == {"cracker_r_3": ("l",)}
    assert ex.current["task"] == "PutDownHeld" and h.frames == [] and h.events == []
