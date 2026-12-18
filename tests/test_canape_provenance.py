import pytest

from cooke.evaluation.canape_provenance import layer_provenance


def row(t, *, actor=None, placed=False, slot="canape_1", base="cucumber_h_1", piece="feta_r_2"):
    return dict(t=t, state=dict(holders={piece: [actor, "right"]} if actor else {}, canape=dict(slots={
        slot: dict(plate="plate_2", base=base, members=[piece] if placed else [])})))


def test_realignment_and_logical_id_rebinding_preserve_robot_credit():
    engine = [row(0), row(1, actor="robot"), row(2, placed=True), row(6, placed=True),
              row(7, actor="person"), row(8, placed=True, slot="canape_3"),
              row(12, placed=True, slot="canape_3")]
    result = layer_provenance(engine)["feta_r_2"]
    assert result["placed_by"] == "robot"
    assert result["adjusted_by"] == ["person"]


def test_supply_tag_does_not_name_the_actor():
    result = layer_provenance([row(0), row(1, actor="person:other"), row(2, placed=True), row(6, placed=True)],
                              {"person:other": "person B"})
    assert result["feta_r_2"]["placed_by"] == "person B"


def test_handoff_credits_the_actor_who_actually_releases():
    result = layer_provenance([row(0), row(1, actor="robot"), row(2, actor="person"),
                               row(3, placed=True), row(7, placed=True)])
    assert result["feta_r_2"]["placed_by"] == "person"


def test_held_at_end_is_not_a_placement_even_if_slot_is_stale():
    result = layer_provenance([row(0), row(1, actor="robot", placed=True), row(2, actor="robot", placed=True)])
    assert result["feta_r_2"]["placed_by"] == "unknown"


def test_adjusting_a_preexisting_layer_does_not_invent_its_original_placer():
    result = layer_provenance([row(0, placed=True), row(4, actor="person"), row(5, placed=True), row(9, placed=True)])
    assert result["feta_r_2"]["placed_by"] == "unknown"
    assert result["feta_r_2"]["adjusted_by"] == ["person"]


def test_move_to_different_physical_base_is_a_new_placement():
    result = layer_provenance([row(0), row(1, actor="robot"), row(2, placed=True), row(6, placed=True),
        row(7, actor="person"), row(8, placed=True, base="cucumber_h_2"), row(12, placed=True, base="cucumber_h_2")])
    assert result["feta_r_2"]["placed_by"] == "person"


def test_tied_settling_is_unknown_and_time_order_is_checked():
    engine = [row(0), row(1, actor="robot"), row(2), row(3.5, placed=True), row(5, placed=True)]
    assert layer_provenance(engine)["feta_r_2"]["placed_by"] == "unknown"
    with pytest.raises(ValueError, match="increasing"):
        layer_provenance([row(2), row(1)])


def base_row(t, *, actor=None, placed=False, where="plate:plate_3", slot="canape_7"):
    piece = "cracker_r_5"
    return dict(t=t, state=dict(holders={piece: [actor, "right"]} if actor else {},
                               where={piece: where}, canape=dict(slots={
                                   slot: dict(plate="plate_3", base=piece, members=[])} if placed else {})))


def late_base_trace():
    return [base_row(0, where="bowl:source"), base_row(1, actor="robot"),
            base_row(2), base_row(4.75, placed=True), base_row(5, placed=True), base_row(8, placed=True)]


def test_delayed_base_binding_keeps_observed_releaser_after_confirmation():
    result = layer_provenance(late_base_trace())["cracker_r_5"]
    assert result["placed_by"] == "robot"
    assert result["evidence"][0]["delayed_base_membership"]["confirmed_until_s"] == 7.75


@pytest.mark.parametrize("change", ["left_plate", "insufficient_time", "late_arrival", "binding_lost"])
def test_delayed_base_does_not_bridge_missing_or_contradictory_evidence(change):
    trace = late_base_trace()
    if change == "left_plate":
        trace.insert(3, base_row(3, where="table"))
    elif change == "insufficient_time":
        trace.pop()
    elif change == "late_arrival":
        trace = trace[:3] + [base_row(5.1, placed=True), base_row(9, placed=True)]
    else:
        trace[4] = base_row(5)
    assert layer_provenance(trace)["cracker_r_5"]["placed_by"] == "unknown"


def test_new_person_grasp_and_placement_is_not_credited_to_old_robot_release():
    trace = late_base_trace()
    trace.insert(3, base_row(3, actor="person"))
    trace[4] = base_row(4.75, where="table")
    result = layer_provenance(trace)["cracker_r_5"]
    assert result["placed_by"] == "person"
    assert result["evidence"][0]["classification"] == "released elsewhere"


def test_delayed_topping_is_not_inferred_from_plate_location():
    trace = [row(0), row(1, actor="robot"), row(2), row(4.75, placed=True),
             row(5, placed=True), row(8, placed=True)]
    for sample in trace:
        sample["state"]["where"] = {"feta_r_2": "plate:plate_2"}
    assert layer_provenance(trace)["feta_r_2"]["placed_by"] == "unknown"


def test_delayed_base_credit_survives_later_same_base_adjustment():
    trace = late_base_trace() + [base_row(9, actor="person"), base_row(10, placed=True, slot="canape_9"),
                                base_row(14, placed=True, slot="canape_9")]
    result = layer_provenance(trace)["cracker_r_5"]
    assert result["placed_by"] == "robot"
    assert result["adjusted_by"] == ["person"]
