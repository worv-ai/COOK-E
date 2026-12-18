"""Live pause/reload/retry helpers: in-place reload, identity preservation and command parsing."""

import importlib
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
import weakref

from scripts.run.smores import live_control as lc

BASE = textwrap.dedent('''
    class PlanError(ValueError):
        pass

    class Base:
        def bind(self):
            return "base"

    class Skills(Base):
        def __init__(self):
            # Bound methods captured at construction, like rule binder tables.
            self.table = {{"bind": self.bind}}

        def bind(self):
            return super().bind() + "-{suffix}"

        def plan(self, task):
            {body}
''')
USER = textwrap.dedent('''
    from livepkg_test.base import PlanError, Skills

    class Executor:
        def __init__(self):
            self.skills = Skills()

        def start(self, task):
            try:
                return self.skills.plan(task)
            except PlanError as error:
                return "rejected: " + str(error)
''')
HELPER = "\n    def helper(self):\n        return super().bind() + '!'\n"


def write(path, suffix, body, extra=""):
    path.write_text(BASE.format(suffix=suffix, body=body) + extra)


class ReloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "livepkg_test").mkdir()
        (root / "livepkg_test/__init__.py").write_text("")
        self.base = root / "livepkg_test/base.py"
        write(self.base, "v1", 'raise PlanError("broken")')
        (root / "livepkg_test/user.py").write_text(USER)
        sys.path.insert(0, str(root))
        importlib.invalidate_caches()
        self.user = importlib.import_module("livepkg_test.user")

    def tearDown(self):
        sys.path.remove(self.tmp.name)
        for name in [n for n in sys.modules if n.startswith("livepkg_test")]:
            del sys.modules[name]
        self.tmp.cleanup()

    def test_reload_updates_live_objects_in_place(self):
        executor = self.user.Executor()
        base = sys.modules["livepkg_test.base"]
        old_skills, old_error = base.Skills, base.PlanError
        proxy = weakref.proxy(self.user.Executor)
        self.assertEqual(executor.start("A"), "rejected: broken")
        names = lc.select_modules(("livepkg_test.*",))
        self.assertEqual(lc.dependency_order(names), ["livepkg_test.base", "livepkg_test.user"])
        before = {n: lc._sha(sys.modules[n].__file__) for n in names}
        write(self.base, "v2", 'return "planned " + task')
        report = lc.reload_modules(names, previous_sha=before)
        self.assertEqual(report["failures"], [])
        self.assertEqual(executor.start("A"), "planned A")
        self.assertIs(sys.modules["livepkg_test.base"].Skills, old_skills)
        self.assertIsInstance(executor.skills, sys.modules["livepkg_test.base"].Skills)
        self.assertIs(sys.modules["livepkg_test.base"].PlanError, old_error)
        self.assertIs(sys.modules["livepkg_test.user"].PlanError, old_error)
        self.assertIn("livepkg_test.base.PlanError", report["preserved_classes"])
        self.assertEqual(executor.skills.table["bind"](), "base-v2")
        changed = {row["module"]: row["changed"] for row in report["modules"]}
        self.assertEqual(changed, {"livepkg_test.base": True, "livepkg_test.user": False})
        write(self.base, "v3", 'raise PlanError("broken again")', HELPER)
        lc.reload_modules(names)
        self.assertEqual(executor.start("A"), "rejected: broken again")
        self.assertEqual(executor.skills.helper(), "base!")
        self.assertEqual(executor.skills.table["bind"](), "base-v3")
        del proxy

    def test_syntax_error_leaves_modules_untouched(self):
        executor = self.user.Executor()
        names = lc.select_modules(("livepkg_test.*",))
        self.base.write_text("def broken(:\n")
        with self.assertRaises(SyntaxError):
            lc.reload_modules(names)
        self.assertEqual(executor.start("A"), "rejected: broken")


class ControlLoopTest(unittest.TestCase):
    """Failure -> auto pause -> file commands (retry refused, retry ok) -> resume, with a fake episode."""

    def make(self, tmp):
        from types import SimpleNamespace as NS

        events = []
        human = NS(queue=[], frames=[], attached={})
        executor = NS(current=None, human=human)
        episode = NS(c=NS(data=NS(time=1.5), executor=executor), robot=None, stop="sim_cap", atomic_results=[],
                     recorder=NS(event=lambda *a, **k: events.append((a, k))), operator_stop=None)
        episode.exclude_paused_wall = lambda seconds: events.append((("excluded", seconds), {}))
        outcomes = iter(["still broken", None])
        episode.live_start = lambda command, source: next(outcomes)
        control = lc.LiveControl(episode, Path(tmp) / "control", pause_on_failure=True,
                                 reload_patterns=("livepkg_none.*",), poll_s=.01)
        return episode, control, events

    def test_failure_pause_retry_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode, control, events = self.make(tmp)
            command = dict(type="start_task", task_id="TakeLoadedSkewer", binding="01")
            control.note_start_rejection(command, "injected", "human")
            self.assertEqual(control.last_failure["kind"], "start_rejected")
            self.assertIsNotNone(control.pause_request)
            control.commands_path.write_text("retry\nretry\nresume\n")
            self.assertTrue(control.boundary())
            self.assertEqual([row["ok"] for row in control.history], [False, True, True])
            self.assertIn("still broken", control.history[0]["detail"])
            self.assertEqual(control.retries[1]["command"]["task_id"], "TakeLoadedSkewer")
            self.assertIsNone(control.last_failure)
            self.assertEqual(control.retry_pending, dict(attempt=2, source="live_retry"))
            self.assertEqual(len(control.pauses), 1)
            self.assertTrue(any(a[0] == "excluded" for a, _ in events))
            self.assertTrue(any(a[0] == "live_control_failure" for a, _ in events))
            self.assertIn('"state": "running"', control.status_path.read_text())
            result = dict(task="TakeLoadedSkewer", ok=True, motion_ok=True, task_satisfied=True)
            self.assertFalse(control.note_atomic_result(result))
            self.assertEqual(result["live_control"]["source"], "live_retry")
            meta = control.metadata()
            self.assertTrue(meta["debug_session"])
            self.assertFalse(meta["evaluation_result"])

    def test_resume_without_retry_applies_deferred_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode, control, _ = self.make(tmp)
            control.active_command = dict(type="start_task", task_id="PlaceOnRack", binding="01")
            failed = dict(task="PlaceOnRack", item="01", ok=False, motion_ok=False, task_satisfied=False, result="x")
            self.assertTrue(control.note_atomic_result(failed))
            self.assertEqual(control.last_failure["command"]["task_id"], "PlaceOnRack")
            control.deferred_stop = "human_atomic_failed"
            control.commands_path.write_text("resume\n")
            self.assertFalse(control.boundary())
            self.assertEqual(episode.stop, "human_atomic_failed")

    def test_reload_refused_while_atomic_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode, control, _ = self.make(tmp)
            episode.c.executor.current = dict(task="TakeLoadedSkewer")
            control.commands_path.write_text("pause\nreload\nresume\n")
            self.assertTrue(control.boundary())
            self.assertIn("refused: atomic TakeLoadedSkewer is running", control.history[1]["detail"])

    def test_stop_acts_while_pause_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode, control, _ = self.make(tmp)
            control.commands_path.write_text("pause at=99\nstop\n")
            self.assertTrue(control.boundary())
            self.assertFalse(control.boundary())
            self.assertEqual(episode.stop, "live_stop")


class ParseTest(unittest.TestCase):
    def test_words(self):
        self.assertEqual(lc.LiveControl.parse_words("pause at=2.5"), dict(cmd="pause", at="2.5"))
        self.assertEqual(lc.LiveControl.parse_words("pause idle"), dict(cmd="pause", idle=True))
        self.assertEqual(lc.LiveControl.parse_words("start TakeLoadedSkewer marsh_0"),
                         dict(cmd="start", task="TakeLoadedSkewer", binding="marsh_0"))
        self.assertEqual(lc.LiveControl.parse_words("wait 3"), dict(cmd="wait", seconds="3"))
        self.assertEqual(lc.LiveControl.parse_words("reload a.*,b"), dict(cmd="reload", modules="a.*,b"))

    def test_default_reload_set_excludes_registry_module(self):
        self.assertTrue(any(p == "cooke.tasks.smores.common" for p in lc.DEFAULT_EXCLUDE))


if __name__ == "__main__":
    unittest.main()
