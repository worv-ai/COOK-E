"""Contact dropout must not change the destination of an in-flight task."""
from cooke.tasks.canape.bindings import retain_bindings


def test_transient_dropout_reserves_identity_but_not_physical_support():
    old = {"canape_5": "cucumber_h_3", "canape_6": "cucumber_h_5"}
    valid = {"canape_5": {}, "canape_6": {"cucumber_h_5": 5}}
    kept, missing = retain_bindings(old, valid, {}, 109.4)
    assert kept == old
    assert valid["canape_5"].get(kept["canape_5"]) is None
    valid = {key: {"cucumber_h_3": 3, "cucumber_h_5": 5} for key in old}
    restored, missing = retain_bindings(kept, valid, missing, 109.6)
    assert restored == old
    assert missing == {}


def test_persistently_removed_base_releases_identity_for_replacement():
    old = {"canape_5": "cucumber_h_3"}
    valid = {"canape_5": {"cucumber_h_5": 5}}
    kept, missing = retain_bindings(old, valid, {}, 10.0)
    assert kept == old
    kept, missing = retain_bindings(kept, valid, missing, 11.01)
    assert kept == missing == {}


def test_missing_timer_is_cleared_when_contact_returns():
    old = {"canape_5": "cucumber_h_3"}
    valid = {"canape_5": {"cucumber_h_3": 3}}
    kept, missing = retain_bindings(old, valid, {"canape_5": 10.0}, 10.8)
    kept, missing = retain_bindings(kept, {"canape_5": {}}, missing, 20.0)
    assert kept == old
    assert missing == {"canape_5": 20.0}


def test_removed_recipe_slot_is_not_reserved():
    assert retain_bindings({"removed": "old"}, {}, {}, 1.0) == ({}, {})


def test_two_bases_recontact_in_reverse_order_without_exchanging_ids():
    old = {"canape_5": "cucumber_h_3", "canape_6": "cucumber_h_5"}
    absent = {key: {} for key in old}
    kept, missing = retain_bindings(old, absent, {}, 10.0)
    first = {key: {"cucumber_h_5": 5} for key in old}
    kept, missing = retain_bindings(kept, first, missing, 10.1)
    assert kept == old
    assert first["canape_5"].get(kept["canape_5"]) is None
    both = {key: {"cucumber_h_3": 3, "cucumber_h_5": 5} for key in old}
    kept, missing = retain_bindings(kept, both, missing, 10.2)
    assert kept == old
    assert missing == {}


def test_partner_base_does_not_take_an_in_flight_placement_id():
    from cooke.tasks.canape.bindings import choose_place

    free = ["canape_2", "canape_3"]
    reserved = {"canape_2": "cracker_h_2"}
    assert choose_place(free, "cracker_r_6", reserved) == "canape_3"
    assert choose_place(free, "cracker_h_2", reserved) == "canape_2"
    assert choose_place(free, "cracker_r_6", {}) == "canape_2"
    assert choose_place(["canape_2"], "cracker_r_6", reserved) == "canape_2"
