"""The H+R model person's board spot (human_recovery.SkillRecovery.board_spot): a piece taken off the plate goes to a
free spot of his board, and only what lies on that spot or on the hand's way obstructs it. Off (the H / H-H reference
person): the whole board is the destination, as before."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from cooke.human import human_skills as sk
from cooke.human.human_recovery import SkillRecovery


def recovery(extra=None):
    """His board with a staged slice and the parked ketchup bottle (Fable and Astra runs), the piece on the
    plate beyond it."""
    boxes = {
        "board": ([-0.2, -0.15, -0.02], [0.2, 0.15, 0.0]),
        "piece": ([0.33, -0.02, 0.012], [0.37, 0.02, 0.016]),
        "slice": ([-0.10, -0.14, 0.0], [0.05, 0.01, 0.012]),
        "bottle": ([0.08, 0.07, 0.0], [0.14, 0.13, 0.17]),
    }
    boxes.update(extra or {})
    kinds = dict(piece="filling", slice="bread", bottle="sauce", crumb="bread")
    scene = NS(
        data=NS(time=0),
        board="board",
        plate="board",
        reserved_items=set(),
        items={n: {"kind": kinds[n]} for n in boxes if n != "board"},
        box=lambda n: tuple(np.array(v, float) for v in boxes[n]),
        in_play=lambda n: n in boxes,
        finger_touch=lambda n: False,
        engine=NS(state={"holders": {}}),
    )
    scene.top = lambda n: scene.box(n)[1][2]
    scene.centre = lambda n: sum(scene.box(n)) / 2
    human = NS(attached={}, queue=[])
    human.natural = NS(side_for=lambda *args: "r")
    human.objects_h = lambda: {}
    human.frame = NS(world_point=lambda p: p, world_rotation=lambda rotation: rotation)
    human.body = NS(pinch=lambda side: np.array([0.6, 0.0, 0.3]), T=np.eye(4))
    return SkillRecovery(scene, human, "TakeOff_piece", dict(item="piece", on="board"), lambda: []), boxes


def test_off_by_default_for_the_reference_person():
    assert sk.HumanMotionController.board_spot is False


def test_without_a_spot_the_whole_board_is_the_destination_as_before():
    r, _ = recovery()
    assert r.board_spot() is None
    assert set(r.obstructions(r.human)) == {"slice", "bottle"}
    xy = r.parking("bottle")
    assert np.linalg.norm(xy - r.scene.centre("bottle")[:2]) < 0.05
    r.cleared.append("bottle")
    with pytest.raises(sk.SkillError, match="obstruction bottle persisted after bounded clearing"):
        r.inspect(r.human)


def test_with_a_spot_the_parked_bottle_and_the_staged_slice_do_not_obstruct():
    r, boxes = recovery()
    spot = r.free_board_spot(r.human)
    assert spot is not None
    for name in ("slice", "bottle"):
        assert not r.on_spot(*r.scene.box(name), spot)
    assert np.all(spot > np.array(boxes["board"][0][:2])) and np.all(spot < np.array(boxes["board"][1][:2]))
    r.info["board_spot_xy"] = spot.tolist()
    assert r.obstructions(r.human) == []
    r.inspect(r.human)
    assert r.human.queue == [] and r.events == []


def test_the_spot_is_one_no_bottle_stands_on_the_way_to():
    from cooke.human.adaptive_placement import segment_hits_box

    r, boxes = recovery()
    del boxes["bottle"]
    nearest = r.parking("piece")
    side = 1.0 if nearest[1] > 0 else -1.0
    boxes["bottle"] = ([0.22, min(side * 0.03, side * 0.09), 0.0], [0.28, max(side * 0.03, side * 0.09), 0.17])
    low, high = r.scene.box("bottle")
    assert np.allclose(r.parking("piece"), nearest)
    assert segment_hits_box(r.scene.centre("piece")[:2], nearest, low[:2] - 0.025, high[:2] + 0.025)
    spot = r.free_board_spot(r.human)
    assert not segment_hits_box(r.scene.centre("piece")[:2], spot, low[:2] - 0.025, high[:2] + 0.025)
    r.info["board_spot_xy"] = spot.tolist()
    assert r.obstructions(r.human) == []


def test_what_lies_on_the_spot_still_obstructs_and_is_parked_off_it():
    r, boxes = recovery()
    spot = r.free_board_spot(r.human)
    r.info["board_spot_xy"] = spot.tolist()
    boxes["crumb"] = (np.r_[spot - 0.02, 0.0].tolist(), np.r_[spot + 0.02, 0.01].tolist())
    r.scene.items["crumb"] = dict(kind="bread")
    assert r.obstructions(r.human) == ["crumb"]
    accept = r._parked_clear(r.human, "crumb")
    assert not accept(spot)
    xy = r.parking("crumb", accept=accept)
    assert xy is not None and not r.on_spot(xy - 0.02, xy + 0.02)


def test_a_bottle_on_the_hands_way_is_parked_off_the_way():
    from cooke.human.adaptive_placement import segment_hits_box

    r, boxes = recovery()
    r.human.body = NS(pinch=lambda side: np.array([-0.1, 0.3, 0.3]), T=np.eye(4))
    spot = r.free_board_spot(r.human)
    r.info["board_spot_xy"] = spot.tolist()
    boxes["bottle"] = ([0.10, 0.12, 0.0], [0.16, 0.18, 0.17])
    assert r.obstructions(r.human) == ["bottle"]
    xy = r.parking("bottle", support="board", accept=r._parked_clear(r.human, "bottle"))
    assert xy is not None
    half = np.array([0.03, 0.03])
    for a, b in r._segments(r.human):
        assert not segment_hits_box(a, b, xy - half - 0.025, xy + half + 0.025)
