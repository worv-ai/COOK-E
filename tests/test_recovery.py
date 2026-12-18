"""Recovery admission must not override a human wait every control tick."""

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

spec = importlib.util.spec_from_file_location(
    "recovery_runner", Path(__file__).resolve().parents[1] / "scripts/run/hybrid_run.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RecoveryTest(unittest.TestCase):
    def test_fallback_does_not_keep_a_finished_recovery_reservation(self):
        from cooke.human.human_skills import HumanTaskExecutor
        from cooke.tasks.state_rules import manipulated_items

        skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
        skills.human = NS(attached={})
        cur = dict(task="PlaceCheese_swiss", info=dict(item="cheese", recovery_item="bottom_bread"))
        with patch.dict("os.environ", COOKE_PNP_ROUTE="fallback", COOKE_ORIGINAL_PNP_OUTPUT="fixture"):
            self.assertTrue(skills._fallback(cur, dict(ok=False, result="clearance failed")))
        task, info = skills.pending_pnp_fallback
        self.assertEqual(task, cur["task"])
        self.assertEqual(manipulated_items(info), {"cheese"})
        self.assertEqual(cur["info"]["recovery_item"], "bottom_bread")

    def test_adopted_grasp_preserves_measured_fingers_and_opens_continuously(self):
        from cooke.human.natural_human import NaturalMotion

        human = NS(
            attached={"bread": ("r", np.zeros(3), np.eye(3))},
            data=NS(qpos=np.array([0.7, -0.2])),
            model=NS(joint=lambda name: NS(qposadr=[{"rh_J1": 0, "rh_J2": 1}[name]])),
            _hand_pose=lambda side: (np.array([1.0, 2.0, 3.0]), np.eye(3)),
            measured_pinch=lambda side: np.array([1.02, 2.0, 3.03]),
            frame=NS(rotation=lambda r: r, point=lambda p: p),
        )
        body = NS(
            held={"r": None},
            gripper={"r": 1.0},
            closure={"r": 0.0},
            engaged={"r": None},
            ik=NS(shapes={"r": NS(prefix="rh_", names=["J1", "J2"], open=np.array([0.0, 0.1]))}),
        )
        motion = NaturalMotion.__new__(NaturalMotion)
        motion.d, motion.body = human, body
        motion.bowl_grasps, motion.carried_grasps = {}, {}
        motion.classify = Mock()
        saved = human.data.qpos.copy()
        attachment = human.attached["bread"]
        motion.adopt_grasp("r", "bread")
        self.assertEqual(body.held["r"], "bread")
        np.testing.assert_allclose(motion.finger_pose("r"), saved, rtol=0, atol=1e-15)
        np.testing.assert_allclose(motion.grasp_offset("r"), [0.02, 0, 0.03])
        body.closure["r"] = 0.5
        np.testing.assert_allclose(motion.finger_pose("r"), [0.35, -0.05])
        body.closure["r"] = 0
        np.testing.assert_allclose(motion.finger_pose("r"), [0, 0.1])
        np.testing.assert_array_equal(human.data.qpos, saved)
        self.assertIs(human.attached["bread"], attachment)
        with self.assertRaisesRegex(ValueError, "attachment"):
            motion.adopt_grasp("l", "bread")

    def test_blocked_actor_replay_offers_parking_but_worker_transition_does_not(self):
        from cooke.human.human_skills import HumanTaskExecutor

        skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
        skills.human = NS(attached={"cheese": ("r", np.zeros(3), np.eye(3))}, blocked_reason="support moved")
        skills.current = dict(task="PlaceCheese_swiss", info={})
        skills.pnp_replay = NS(external_physics=False)
        skills.scene = NS(items={"cheese": dict(kind="cheese")}, board="board", schedule_peers=[])
        skills.engine = NS(containers={"board": [dict(name="board")]})
        skills.dependency_wait = lambda: None
        skills.parking_reachable = Mock(return_value=True)
        with (
            patch("cooke.human.skill_geometry.all_bystanders", return_value={}),
            patch("cooke.human.human_recovery.SkillRecovery") as recovery,
        ):
            recovery.return_value.parking.return_value = np.array([0.1, 0.2])
            self.assertEqual(
                skills.put_down_offer(),
                dict(item="cheese", destinations=[dict(on="board", xy=[0.1, 0.2], role="your board")]),
            )
            skills.human.blocked_reason = None
            skills.current = dict(task="PutDownHeld", info=dict(on="board"))
            self.assertIsNotNone(skills.put_down_offer())
            skills.pnp_replay.external_physics = True
            self.assertIsNone(skills.put_down_offer())
            skills.pnp_replay.external_physics = False
            skills.parking_reachable.return_value = False
            self.assertIsNone(skills.put_down_offer())
            skills.parking_reachable.return_value = True
            recovery.return_value.parking.return_value = None
            self.assertIsNone(skills.put_down_offer())
            self.assertEqual(list(skills.human.attached), ["cheese"])

    def test_a_board_out_of_reach_is_offered_with_a_stance_step(self):
        """Sandwich H+R regression (a failed place left the person holding the toast 115 s with no
        reachable board): a board out of reach where he stands is offered with a small stance step toward it."""
        from cooke.human.human_skills import HumanTaskExecutor

        skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
        skills.human = NS(attached={"bread_5": ("r", np.zeros(3), np.eye(3))}, blocked_reason="unreachable", failed="x")
        skills.current = dict(task="RemoveToastedBreadAndPlaceOnPlate", info={})
        skills.pnp_replay = None
        skills.scene = NS(items={"bread_5": dict(kind="cheese")}, board="board", schedule_peers=[])
        skills.engine = NS(containers={"board": [dict(name="board"), dict(name="board_2")]})
        reach = {("board", False): False, ("board", True): True, ("board_2", False): True, ("board_2", True): True}
        skills.parking_reachable = Mock(side_effect=lambda item, support, xy, step=False: reach[(support, step)])
        with (
            patch("cooke.human.skill_geometry.all_bystanders", return_value={}),
            patch("cooke.human.human_recovery.SkillRecovery") as recovery,
        ):
            recovery.return_value.parking.return_value = np.array([0.1, 0.2])
            offer = skills.put_down_offer()
            self.assertEqual(
                offer["destinations"],
                [dict(on="board", xy=[0.1, 0.2], role="your board", command_destination="board", stance_step=True),
                 dict(on="board_2", xy=[0.1, 0.2], role="partner board", command_destination="board_2")],
            )  # fmt: skip
            reach[("board", True)] = False
            self.assertEqual([d["on"] for d in skills.put_down_offer()["destinations"]], ["board_2"])

    def test_the_give_up_of_a_failed_job_holding_a_piece_asks_for_a_put_down(self):
        """Rule: the blocked rule's give-up used to return at once when his own move had already failed
        (a recorded run: give-up at 86 s, nothing happened); now he is asked at once to choose a put-down."""
        from tests.sandwich_seat_stub import stub_episode

        events = []
        human = NS(failed="above the destination: right hand pose unreachable", attached={"bread_5": ("r",)},
                   block=Mock())  # fmt: skip
        skills = NS(current=dict(task="RemoveToastedBreadAndPlaceOnPlate"), human=human,
                    put_down_offer=lambda: dict(item="bread_5", destinations=[dict(on="board")]))  # fmt: skip
        episode, p = stub_episode(runner, skills, recorder=NS(event=lambda *a, **k: events.append((a, k))))
        episode.data = NS(time=86.06)
        p.clock = 50.0
        p.seat.next_ask = p.seat.next_reason = None
        self.assertIs(episode.give_up_job(p, "gave up after 15 s"), False)
        self.assertEqual((p.seat.next_ask, p.seat.next_reason), (86.06, "obstruction"))
        self.assertEqual(events[0][1]["held"], ["bread_5"])
        self.assertIs(events[0][1]["put_down"], True)
        human.block.assert_not_called()
        human.attached = {}
        p.seat.next_ask = None
        episode.give_up_job(p, "gave up after 15 s")
        self.assertIsNone(p.seat.next_ask)

    def test_redirect_changes_queued_destination_and_keeps_grasp_and_original_task(self):
        import mujoco
        from cooke.human import human_skills as hs
        from cooke.tasks.sandwich import skills as sandwich_skills
        from cooke.human import skill_geometry

        skills = hs.HumanTaskExecutor.__new__(hs.HumanTaskExecutor)
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        skills.model, skills.data = model, mujoco.MjData(model)
        attached = {"cheese": ("r", np.zeros(3), np.eye(3))}
        skills.human = hs.HumanMotionController.__new__(hs.HumanMotionController)
        skills.human.__dict__.update(
            attached=attached,
            body=NS(names=[], ik=NS(m=model, d=mujoco.MjData(model))),
            queue=["old destination"],
            frames=["old trajectory"],
            release_checks={},
            phase_name="moving",
            failed=None,
            natural=NS(reach_failure="old failure", pending="old planned stance"),
            sync_pose=Mock(),
            force_side="r",
            hold_stance=True,
            stance_goal=np.ones(3),
            straight_reach=True,
            hover_floor=1.4,
            wrist_rotation={"r": np.eye(3), "l": None},
        )
        skills.scene = NS(board="own", items={"cheese": dict(kind="cheese")})
        skills.engine = NS(containers={"board": [dict(name="own"), dict(name="partner")]})
        from cooke.state_engine.core.engine import EvaluationResult

        skills.engine.task_evaluation = Mock(
            return_value=EvaluationResult(False, "live", missing=(("released", "cheese"),))
        )
        skills.current = dict(
            task="PutDownHeld",
            execution_id="old parking",
            t_start=0.0,
            info=dict(
                item="cheese", on="own", interrupted_task="PlaceCheese_swiss", interrupted_execution_id="original"
            ),
        )
        skills.pnp_replay, skills.execution_time = None, 4.0
        skills.results = []
        skills.put_down_offer = lambda: dict(
            item="cheese", destinations=[dict(on="partner", role="partner board", xy=[0.3, 0.2])]
        )
        with (
            patch.object(skill_geometry, "all_bystanders", return_value={}),
            patch.object(sandwich_skills, "recover_phases", side_effect=lambda scene, h, task, info, phases, *args: phases),
            patch("cooke.human.bowl_skill_motion.bowl_place", return_value=["new destination"]),
        ):
            self.assertIsNone(skills.put_down("partner"))
        self.assertEqual(skills.human.queue[0], "new destination")
        self.assertEqual(skills.human.frames, [])
        self.assertIs(skills.human.attached, attached)
        skills.human.sync_pose.assert_called_once()
        self.assertFalse(skills.human.hold_stance)
        self.assertFalse(skills.human.straight_reach)
        self.assertIsNone(skills.human.stance_goal)
        self.assertIsNone(skills.human.hover_floor)
        self.assertIsNone(skills.human.natural.pending)
        np.testing.assert_array_equal(skills.human.wrist_rotation["r"], np.eye(3))
        obs = skills.execution_observation()
        self.assertEqual(obs["destination"], dict(on="partner", role="partner board", xy=[0.3, 0.2]))
        self.assertEqual(obs["interrupted_task"], "PlaceCheese_swiss")
        self.assertEqual(skills.current["info"]["interrupted_execution_id"], "original")
        self.assertEqual(obs["holding"], ["cheese"])
        self.assertFalse(obs["task_evaluation"]["satisfied"])
        self.assertEqual(skills.results[0]["status"], "interrupted")

    def test_repeated_parking_keeps_trajectory_and_obstruction_recovery(self):
        from cooke.human.human_skills import HumanTaskExecutor

        for clearing in (False, True):
            with self.subTest(clearing=clearing):
                skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
                recovery = NS(moving_blocker="pickle") if clearing else None
                skills.human = NS(
                    attached={"pickle": object()},
                    skill_recovery=recovery,
                    failed=None,
                    queue=["lower", "release", "retreat", "resume original pick"],
                    frames=[1, 2],
                )
                skills.scene = NS(board="board")
                skills.current = dict(
                    task="PlaceCheese_swiss" if clearing else "PutDownHeld",
                    info=dict(on="board"),
                    execution_id="same execution",
                )
                queue, frames, current = skills.human.queue, skills.human.frames, skills.current
                skills.put_down_offer = Mock(side_effect=AssertionError("already executing"))
                self.assertIsNone(skills.put_down("board"))
                self.assertIs(skills.human.queue, queue)
                self.assertIs(skills.human.frames, frames)
                self.assertIs(skills.current, current)
                self.assertIs(skills.human.skill_recovery, recovery)
                skills.human.failed = "previous placement failed"
                skills.put_down_offer = Mock(return_value=None)
                self.assertIn("unavailable", skills.put_down("board"))
                skills.put_down_offer.assert_called_once()

    def test_failed_empty_hand_skill_releases_task_but_holding_and_space_wait_do_not(self):
        from cooke.state_engine.core.engine import EvaluationResult
        from cooke.human.human_skills import HumanTaskExecutor

        reason = "actual hand arrival failed"
        for held, failure in (({}, reason), ({"bread": ("r", None)}, reason), ({}, "shared space: partner")):
            with self.subTest(held=bool(held), failure=failure):
                skills = object.__new__(HumanTaskExecutor)
                target = [0.1, 0.2]
                skills.human = NS(
                    attached=held,
                    failed=failure,
                    blocked_reason=failure,
                    state="blocked",
                    motion_contacts={"geoms": ["lever"]},
                    allowed={"bread"},
                    target=target,
                )
                skills.current = dict(task="PressToasterLever", info=dict(half="a"), t_start=13.41)
                skills.data = NS(time=18.88)
                skills.results, skills.pending_pnp_fallback, skills.pnp_replay = [], None, None
                skills._pnp_error = None
                skills.engine = NS(
                    task_evaluation=Mock(
                        return_value=EvaluationResult(
                            satisfied=False,
                            scope="live",
                            missing=(("heating", "a"),),
                            unknown=(),
                            snapshot_id="live:9440",
                        )
                    )
                )
                with patch.dict("os.environ", {"COOKE_PNP_ROUTE": "fallback", "COOKE_ORIGINAL_PNP_OUTPUT": "/tmp/pnp"}):
                    result = skills._blocked_result()
                self.assertFalse(result["ok"])
                self.assertFalse(result["task_satisfied"])
                self.assertEqual(result["result"], failure)
                self.assertIs(skills.human.target, target)
                if held or failure.startswith("shared space:"):
                    self.assertTrue(skills.running())
                    self.assertTrue(result["needs_recovery"])
                    self.assertEqual(skills.human.allowed, {"bread"})
                else:
                    self.assertFalse(skills.running())
                    self.assertFalse(result["needs_recovery"])
                    self.assertTrue(result["replan_required"])
                    self.assertIsNone(skills.human.allowed)
                    self.assertIsNone(skills.human.motion_contacts)
                self.assertIsNone(skills._blocked_result())

    def test_exhausted_recovery_reason_reaches_the_row(self):
        """block()'s empty-hand retreat branch clears blocked_reason and keeps the reason in ``failed``: an exhausted
        recovery's row still names it (seed 507: motion_ok False, motion_error None)."""
        from cooke.state_engine.core.engine import EvaluationResult
        from cooke.human.human_skills import HumanTaskExecutor

        skills = object.__new__(HumanTaskExecutor)
        skills.human = NS(attached={}, failed="recovery budget exhausted", blocked_reason=None, state="returning",
                          motion_contacts=None, allowed=None, target=[0.0])  # fmt: skip
        skills.current = dict(task="PutAway_mustard", info=dict(item="mustard"), t_start=175.13)
        skills.data = NS(time=175.99)
        skills.results, skills.pending_pnp_fallback, skills.pnp_replay = [], None, None
        skills._pnp_error = None
        skills.engine = NS(task_evaluation=Mock(return_value=EvaluationResult(
            satisfied=False, scope="live", missing=(("in", "mustard"),), unknown=(), snapshot_id="live:1")))  # fmt: skip
        row = skills._blocked_result()
        self.assertFalse(row["motion_ok"])
        self.assertEqual(row["motion_error"], "recovery budget exhausted")
        self.assertEqual(row["result"], "recovery budget exhausted")

    def episode(self):
        from cooke.human import human_policy

        from tests.sandwich_seat_stub import stub_episode

        skills = NS(
            pending_pnp_fallback=("PlaceFilling_pickle", {"item": "pickle", "execution_id": "attempt"}),
            running=lambda: False,
            dependency_wait=lambda: None,
            execution_observation=lambda: None,
            human=NS(blocked_reason=None),
        )
        ep, p = stub_episode(runner, skills, timeline=io.StringIO(), recorder=NS(event=Mock()), hp=human_policy)
        p.agent = NS(retry=Mock(return_value="missing released(pickle)"), retry_command={})
        p.seat.next_ask = 0.0
        return ep

    @staticmethod
    def wait(ep, now, seconds=5):
        """His wait command, applied through his seat (PersonSeat.apply with hybrid_run's hooks)."""
        from tests.sandwich_seat_stub import apply_command

        return apply_command(ep, dict(type="wait", duration_s=seconds), now)

    @staticmethod
    def retry_events(ep):
        return [c for c in ep.recorder.event.call_args_list if c.args[0] == "retry_command"]

    def test_blocked_recovery_preserves_wait_then_starts_when_released(self):
        ep = self.episode()
        calls = []
        for tick in range(1600):
            now = tick / 100
            ep.retry_recovery(ep.person, now)
            if now >= ep.seat.next_ask:
                calls.append(now)
                self.wait(ep, now)
        self.assertEqual(calls, [0.0, 5.0, 10.0, 15.0])
        self.assertEqual(ep.seat.next_ask, 20.0)
        events = [json.loads(s) for s in ep.timeline.getvalue().splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["recovery_status"], "waiting")
        self.assertIsNone(events[0]["error"])
        self.assertIsNone(ep.person.last_result["ok"])

        def released():
            ep.skills.pending_pnp_fallback = None
            return None

        ep.person.agent.retry.side_effect = released
        ep.retry_recovery(ep.person, 16.0)
        self.assertEqual(ep.seat.next_ask, 20.0)
        self.assertEqual(json.loads(ep.timeline.getvalue().splitlines()[-1])["recovery_status"], "started")

    def test_terminal_failure_and_retired_request_notify_once(self):
        for status in ("failed", "retired"):
            with self.subTest(status=status):
                ep = self.episode()

                def finish():
                    ep.skills.pending_pnp_fallback = None
                    ep.person.agent.retry_command = {"admission": "retired"} if status == "retired" else {}
                    return "completed elsewhere" if status == "retired" else "planner failed"

                ep.person.agent.retry.side_effect = finish
                ep.retry_recovery(ep.person, 10.0)
                self.assertEqual(ep.seat.next_reason, "recovery_" + status)
                self.wait(ep, 10.0)
                ep.retry_recovery(ep.person, 10.01)
                self.assertEqual(ep.seat.next_ask, 15.0)
                self.assertEqual(len(self.retry_events(ep)), 1)


if __name__ == "__main__":
    unittest.main()
