"""Regression: the real-sweep pull-back helper was also named ``place_point`` in tasks/cleanup/skills.py, so it
replaced the put-away ``place_point(scene, place)`` module-wide and every v12 put-away (plan_put_away, plan_dump,
plan_pick_up) and a bin-bound PickCrumb (plan_pick_crumb with emptied pans) raised TypeError (the v12 default path's
references crashed on every seed). The helper is now ``hand_point_at``. These tests keep one definition per name in the
Cleanup modules and the put-away target's two-argument form, as v12 and PickCrumb call it."""

import ast
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cooke.tasks.cleanup import skills as cs  # noqa: E402

CLEANUP_MODULES = [
    "cooke/tasks/cleanup/skills.py",
    "cooke/tasks/cleanup/support_geometry.py",
    "cooke/tasks/cleanup/grip_diagnostics.py",
    "cooke/tasks/cleanup/placement_plans.py",
    "cooke/tasks/cleanup/tool_plans.py",
    "cooke/tasks/cleanup/floor_plans.py",
    "cooke/tasks/cleanup/motion_settings.py",
    "cooke/tasks/cleanup/rules.py",
    "cooke/tasks/cleanup/agent.py",
    "cooke/kitchen/effects/cleanup.py",
    "scripts/run/cleanup/cleanup_run.py",
    "scripts/run/cleanup/cleanup_common.py",
    "scripts/run/cleanup/cleanup_collab.py",
    "scripts/run/cleanup/cleanup_score.py",
    "scripts/run/cleanup/score_records.py",
    "scripts/run/cleanup/score_metrics.py",
    "scripts/run/cleanup/score_catalogue.py",
]


def _duplicates(path: Path) -> list[tuple[str, list[int]]]:
    """Names defined more than once in one scope (module or class) of ``path``: the later one silently wins."""
    out = []

    def scan(body, where):
        seen = {}
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                seen.setdefault(node.name, []).append(node.lineno)
                if isinstance(node, ast.ClassDef):
                    scan(node.body, f"{where}.{node.name}")
        out.extend((f"{where}.{name}", lines) for name, lines in seen.items() if len(lines) > 1)

    scan(ast.parse(path.read_text()).body, "module")
    return out


def test_cleanup_modules_define_each_name_once():
    found = {m: _duplicates(ROOT / m) for m in CLEANUP_MODULES if (ROOT / m).exists()}
    assert found and all(not d for d in found.values()), found


def test_put_away_target_keeps_its_two_argument_form():
    assert list(inspect.signature(cs.place_point).parameters) == ["scene", "place"]
    assert list(inspect.signature(cs.hand_point_at).parameters) == ["h", "ahead_m", "left_m", "z_world"]


def _stub_scene(bins=("dustbin",)):
    """The least of a scene place_point and bin_point read: the spec's bins, centres, the person's base frame."""
    centres = {"dustbin": np.array([0.40, -0.30, 0.0]), "dish_tray": np.array([0.55, 0.20, 0.0])}
    model = SimpleNamespace(body=lambda name: SimpleNamespace(id=0))
    data = SimpleNamespace(xpos=np.zeros((1, 3)), xmat=np.eye(3).reshape(1, 9))
    spec = {"places": {b: {"group": "bin"} for b in bins} | {"dish_tray": {}}, "groups": {"bin": list(bins)}}
    return SimpleNamespace(engine=SimpleNamespace(spec=spec), centre=lambda p: centres[p], model=model, data=data,
                           box=lambda p: (centres[p] - 0.1, centres[p] + 0.1))


def test_put_away_target_into_a_place_and_into_a_bin(monkeypatch):
    """v12's put-away and a bin-bound PickCrumb call place_point(scene, dest): a callable world xy (a place's middle;
    a bin's drop point)."""
    scene = _stub_scene()
    monkeypatch.setattr(cs.cr, "bins", lambda spec: ["dustbin"])
    to_tray = cs.place_point(scene, "dish_tray")
    assert callable(to_tray) and np.allclose(to_tray(), [0.55, 0.20])
    to_bin = cs.place_point(scene, "dustbin")
    assert callable(to_bin) and np.allclose(to_bin(), [0.40, -0.30])


def test_put_away_and_pick_crumb_call_the_put_away_target():
    """Every caller that passes the scene first gets the two-argument target, the pull-backs the hand helper."""
    src = "\n".join((ROOT / path).read_text() for path in CLEANUP_MODULES if path.startswith("cooke/tasks/cleanup/"))
    for fn in (cs.plan_put_away, cs.plan_pick_crumb, cs.plan_pick_up, cs.plan_dump):
        assert "place_point(scene, " in inspect.getsource(fn) or "place_point(" not in inspect.getsource(fn), fn
    assert "place_point(h, " not in src
