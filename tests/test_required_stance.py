"""A required stance step reports a blocked gait instead of silently skipping it (the Sandwich task's change,
tests/test_reach.py); an optional step is unchanged."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

from cooke.human import natural_human as nh


def motion():
    n = object.__new__(nh.NaturalMotion)
    n.home = np.array([0.0, 0.7, -np.pi / 2, 0.96])
    n.stance = lambda: n.home.copy()
    n.stance_ok = lambda _: True
    n.forward_room = lambda: 0.0
    n.d = NS(slowdown=1.0)
    n.sh = NS(IK_DT=0.04)
    n.body = NS(joints=lambda: np.zeros(1))
    n._legs = lambda stances: np.zeros((len(stances), 1))
    n._check_path = Mock(side_effect=ValueError("swing leg hits worktop"))
    return n


def test_required_approach_reports_a_blocked_gait_without_changing_optional_steps():
    n = motion()
    goal = n.home + [0.3, 0.0, 0.0, 0.0]
    with patch.object(nh, "plan_stance", return_value=goal):
        assert n.stance_frames([0.4, 0.0, 1.0], "l") == []
        with pytest.raises(ValueError, match="no safe footstep path"):
            n.stance_frames([0.4, 0.0, 1.0], "l", required=True)
    with patch.object(nh, "plan_stance", return_value=None):
        assert n.stance_frames([0.0, 0.3, 1.0], "l", required=True) == []
    with patch.object(nh, "plan_stance", side_effect=[None, goal]):
        with pytest.raises(ValueError, match="no safe standing pose"):
            n.stance_frames([0.4, 0.0, 1.0], "l", required=True)


def test_the_sauce_approach_is_the_model_persons_only():
    import inspect

    from cooke.human import human_skills as sk

    assert sk.HumanMotionController.sauce_approach is False
    src = inspect.getsource(sk._plan_sauce)
    assert 'prepared = getattr(human, "sauce_approach", False)' in src
    assert "if not prepared:\n            return []" in src
    assert '**(dict(required=True) if ph.get("required") else {})' in inspect.getsource(sk.HumanMotionController._decide)
