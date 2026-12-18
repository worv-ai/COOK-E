"""The H+R model person lowers a cheese or filling piece level onto the measured stack before releasing it (the
Sandwich task's change, ingredient part; human_skills._plan_ingredient.place_held); everyone else drops it from
above the stack as before."""

import inspect

from cooke.human import human_skills as sk


def test_off_by_default_for_the_reference_person():
    assert sk.HumanMotionController.lowered_placement is False


def test_the_old_drop_is_the_path_when_it_is_off():
    src = inspect.getsource(sk._plan_ingredient)
    assert 'lowered = getattr(human, "lowered_placement", False)' in src
    assert "if not lowered:\n            return [dict(gate)] + bowl_place(scene, item, drop)" in src
    assert "support_z=lambda: stack_top(scene, bottom), orientation=orientation" in src


def test_only_the_model_person_gets_it():
    from scripts.run import hybrid_run

    src = inspect.getsource(hybrid_run.Episode.model_person_switches)
    assert "skills.human.lowered_placement = not args.human_recipe_engine" in src
