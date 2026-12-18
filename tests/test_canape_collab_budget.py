"""Robot-side limits retire the robot; only person limits (or a stalled person) end a canape collaboration."""

from types import SimpleNamespace

import pytest

from scripts.run.canape import collab_partner as cp


@pytest.fixture
def partner(monkeypatch):
    monkeypatch.setenv("CANAPE_COLLAB_SETTING", "private")
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.settings = cp.requested_settings()
    meter = cp._meter_class()
    p.meter = meter(p.settings["episode_max_usd"], p.settings["call_reservation_usd"])
    p.human_meter = meter(p.settings["human_max_usd"], p.settings["human_reservation_usd"])
    p.robot_retired = None
    p.qwen = SimpleNamespace(turns=[])
    run = SimpleNamespace(stopped=None, calls=0)
    p.robot = SimpleNamespace(run=run, fatal_error=None, executor=SimpleNamespace(busy=False))
    p.sim_t, p.last_progress_t = 100.0, 95.0
    return p


def spend(meter, usd):
    meter.add(dict(cost_usd=usd, input=0, output=0))


def test_evaluation_robot_can_use_the_last_cents_and_retires_at_its_cap(partner, monkeypatch):
    from cooke.agents.openrouter_provider import SpendCapReached, SpendMeter

    monkeypatch.setenv("CANAPE_COLLAB_CALL_RESERVATION_USD", "0")
    partner.settings = cp.requested_settings()
    partner.settings["robot_end"] = "still"
    partner.meter = cp._robot_meter(partner.settings)
    assert type(partner.meter) is SpendMeter
    cap = partner.settings["episode_max_usd"]
    spend(partner.meter, cap - 0.05)
    partner.meter.check()
    partner.retire_robot()
    assert partner.robot_retired is None
    spend(partner.meter, 0.05)
    with pytest.raises(SpendCapReached):
        partner.meter.check()
    partner.robot.run.stopped = "spend_cap"
    partner.retire_robot()
    assert partner.robot_retired["reason"] == "spend_cap"
    partner.human_meter.check()


def test_robot_spend_cap_retires_robot_and_person_continues(partner):
    spend(partner.meter, partner.settings["episode_max_usd"])
    with pytest.raises(Exception):
        partner.meter.check()
    assert partner.stop_reason() is None
    assert partner.robot_retired["reason"] == "spend_cap"
    partner.human_meter.check()


def test_projected_robot_spend_retires_robot_only(partner):
    spend(partner.meter, 5.0)
    assert partner.stop_reason() is None and partner.robot_retired is None
    spend(partner.meter, 3.0)
    assert partner.stop_reason() is None
    assert partner.robot.run.stopped == "cost_rate"
    assert partner.robot_retired["reason"] == "cost_rate"


@pytest.mark.parametrize("stopped", ["call_cap", "policy_output_error"])
def test_robot_failures_do_not_end_the_episode(partner, stopped):
    partner.robot.run.stopped = stopped
    assert partner.stop_reason() is None
    assert partner.robot_retired["reason"] == stopped


def test_person_limits_end_the_episode(partner):
    partner.last_progress_t = 30.0
    assert partner.stop_reason() is None
    partner.settings["stall_stop_s"] = 60.0
    assert partner.stop_reason() == "early_stop_human_stalled"
    partner.settings["stall_stop_s"] = 0.0
    partner.last_progress_t = 95.0
    partner.qwen.turns = [None] * partner.settings["human_decisions"]
    assert partner.stop_reason() is None
    partner.robot_retired = dict(t=95.0, reason="call_cap")
    assert partner.stop_reason() == "both_stopped"


def test_human_budget_refusal_is_the_budget_stop(partner):
    spend(partner.human_meter, partner.settings["human_max_usd"])
    with pytest.raises(Exception) as exc:
        partner.human_meter.check()
    assert partner.budget_exception(exc.value)
    assert not partner.budget_exception(RuntimeError("other"))
    assert partner.stop_reason() == "human_spend_cap"


def test_robot_infrastructure_errors_still_end_the_episode(partner):
    partner.robot.run.stopped = "provider_error"
    assert partner.stop_reason() == "infra_error_robot_provider_error"


def test_retired_robot_withdraws_arms_to_the_start_pose_at_a_bounded_speed():
    import mujoco

    joints = "".join(
        f'<body name="{s}{i}"><joint name="yam_{s}_joint{i}" type="hinge"/><geom size="0.01"/></body>'
        for s in ("left", "right") for i in range(1, 7))
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{joints}</worldbody></mujoco>")
    data = mujoco.MjData(model)
    data.qpos[:] = 1.0
    p = cp.CollabPartner.__new__(cp.CollabPartner)
    p.model, p.data, p.t0 = model, data, 0.0
    p.robot_retired = dict(t=0.0, reason="spend_cap")
    first = p.park_targets()
    assert first["yam_left_joint1"] == 1.0 and p.robot_retired["parked_t"] == 0.0
    data.time = 1.0
    q = p.park_targets()
    assert q["yam_left_joint1"] == pytest.approx(1.0 - cp.PARK_RAD_S)
    assert q["yam_right_joint2"] == pytest.approx(1.0 - cp.PARK_RAD_S)
    data.time = 10.0
    q = p.park_targets()
    assert q["yam_left_joint1"] == pytest.approx(0.0) and q["yam_right_joint2"] == pytest.approx(0.15)
