"""S'mores' JobWatch check (Episode.job_startable): a job is "startable" for the shared re-ask rule only
when the person's next observation would offer it, so a job held back by the failed-command retry guard or by the
blocked rule's RetryWhenClear does not wake him every 0.25 s (the S'mores watch-loop review). No API, no
physics step: the production Episode methods on the retry-guard test fixture."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from test_smores_human_retry import fail, guarded, physical_filter  # noqa: E402
from cooke.evaluation.blocked_rule import RetryWhenClear  # noqa: E402

FILTER = "scripts.run.smores.human_timing.HumanTiming.filter"


def offer(e, c, tasks):
    physical = {t: "" for t in tasks}
    c.agent.candidates = lambda **kwargs: dict(physical)
    c.agent.candidate_details = {t: deepcopy(c.offers[t]) for t in physical}


class JobStartable(unittest.TestCase):
    def test_offered_job_is_startable(self):
        e, c, _, _, _ = guarded()
        offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
        with patch(FILTER, side_effect=physical_filter):
            self.assertTrue(e.job_startable())

    def test_park_alone_is_not_a_job(self):
        e, c, _, _, _ = guarded()
        offer(e, c, ["ParkHeldMaterial"])
        with patch(FILTER, side_effect=physical_filter):
            self.assertFalse(e.job_startable())

    def test_retry_guard_hold_is_not_startable_until_it_reopens(self):
        e, c, _, _, ids = guarded()
        fail(e, ids)
        fail(e, ids, now=100.01)
        offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
        with patch(FILTER, side_effect=physical_filter):
            self.assertTrue(e.human_candidates()["PlaceChocolate"].startswith("not offered now"))
            offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
            self.assertFalse(e.job_startable())
            c.executor.human.attached = {}
            self.assertEqual(e.human_candidates()["PlaceChocolate"], "")
            offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
            self.assertTrue(e.job_startable())

    def test_retry_when_clear_hold_is_not_startable_until_released(self):
        e, c, _, _, _ = guarded()
        e.retry_clear = RetryWhenClear()
        e.retry_clear.hold("PlaceChocolate", [], 100.0)
        offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
        with patch(FILTER, side_effect=physical_filter):
            self.assertTrue(e.human_candidates()["PlaceChocolate"])
            offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
            self.assertFalse(e.job_startable())
            released = e.retry_clear.update(101.0, lambda path: True, False)
            released += e.retry_clear.update(102.5, lambda path: True, False)
            self.assertEqual(released, ["PlaceChocolate"])
            self.assertTrue(e.job_startable())

    def test_job_startable_matches_the_offers_he_sees(self):
        """Whatever holds apply, job_startable is True exactly when human_candidates offers a non-park job."""
        for holds in ("none", "guard", "clear"):
            with self.subTest(holds=holds):
                e, c, _, _, ids = guarded()
                if holds == "guard":
                    fail(e, ids)
                    fail(e, ids, now=100.01)
                if holds == "clear":
                    e.retry_clear = RetryWhenClear()
                    e.retry_clear.hold("PlaceChocolate", [], 100.0)
                with patch(FILTER, side_effect=physical_filter):
                    offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
                    seen = e.human_candidates()
                    offer(e, c, ["PlaceChocolate", "ParkHeldMaterial"])
                    startable = e.job_startable()
                jobs = [t for t, why in seen.items() if not why and not t.startswith("Park")]
                self.assertEqual(startable, bool(jobs), seen)


if __name__ == "__main__":
    unittest.main()
