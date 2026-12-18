"""The H+R model person's first reach of a bowl pick ends above the hover point and then lowers onto it
(bowl_skill_motion.bowl_pick, HumanMotionController.bowl_approach_lift); everyone else's reach is as it was."""

from types import SimpleNamespace as NS

import numpy as np

from cooke.human import bowl_skill_motion as bm
from cooke.human import human_skills as sk


def approach(human):
    scene = NS(plate="plate", items={"swiss_1": dict(kind="cheese")},
               centre=lambda n: np.array([0.6, -0.15, 0.0]), top=lambda n: 0.0)  # fmt: skip
    phases = bm.bowl_pick(scene, human, "swiss_1", {})
    return next(ph for ph in phases if ph.get("name") == "approach above the piece")


def names(phase):
    return [step.__qualname__.split(".")[-1] if step.__qualname__.startswith("bowl_pick") else "to_point"
            for step in phase["steps"]]


def test_off_by_default_for_the_reference_person():
    assert sk.HumanMotionController.bowl_approach_lift == 0.0
    assert names(approach(NS())) == ["out_from_under", "raise_toward"]
    assert names(approach(NS(bowl_approach_lift=0.0))) == ["out_from_under", "raise_toward"]


def test_the_model_person_reaches_high_then_lowers_onto_the_hover_point():
    assert sk.BOWL_APPROACH_LIFT_M == 0.12
    lifted = approach(NS(bowl_approach_lift=sk.BOWL_APPROACH_LIFT_M))
    assert names(lifted) == ["out_from_under", "raise_toward", "to_point"]


def test_only_the_model_person_gets_it():
    import inspect

    from scripts.run import hybrid_run

    src = inspect.getsource(hybrid_run.Episode.model_person_switches)
    assert "bowl_approach_lift = 0.0 if args.human_recipe_engine else sk.BOWL_APPROACH_LIFT_M" in src
