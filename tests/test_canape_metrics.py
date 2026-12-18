"""Canape remaining-work model: missing recipe layers by measured per-layer cost, plus finalization."""

import gzip
import hashlib
import json

import pytest

from cooke.evaluation import canape_metrics as cm

DOC = {"canapes": {"salmon": {"base": "cracker", "toppings": {"herb_cheese": 1, "salmon": 1, "cherry_tomato": 1},
                              "order": ["herb_cheese", "salmon", "cherry_tomato"]}},
       "slots": {"canape_1": "salmon", "canape_2": "salmon"}}
W = {"cracker": 9.0, "herb_cheese": 8.0, "salmon": 9.0, "cherry_tomato": 11.0, "finalize": 30.0}


def test_remaining_work_counts_only_missing_layers_of_each_canape():
    layers = cm.recipe_layers(DOC)
    assert layers["salmon"] == ["cracker", "herb_cheese", "salmon", "cherry_tomato"]
    slots = {"canape_1": dict(kind="salmon", base="cracker_r_3", members=["herb_cheese_h_1"]),
             "canape_2": dict(kind="salmon", base=None, members=[])}
    value, _ = cm.remaining_work(slots, layers, W, served=False)
    assert value == (9.0 + 11.0) + (9.0 + 8.0 + 9.0 + 11.0) + 30.0
    assert cm.remaining_work(slots, layers, W, served=True)[0] == 0.0


def test_remaining_work_charges_the_measured_undo_of_each_surplus_layer():
    layers = cm.recipe_layers(DOC)
    clean = {"canape_1": dict(kind="salmon", base="cracker_r_3", members=["herb_cheese_h_1"]),
             "canape_2": dict(kind="salmon", base=None, members=[])}
    surplus = {"canape_1": dict(kind="salmon", base="cracker_r_3", members=["herb_cheese_h_1", "herb_cheese_h_2"]),
               "canape_2": dict(kind="salmon", base=None, members=[])}
    value, reason = cm.remaining_work(clean, layers, W, served=False)
    charged, why = cm.remaining_work(surplus, layers, W, served=False)
    assert charged == pytest.approx(value + cm.TAKEOFF_LAYER_S)
    assert "surplus" not in reason and "1 surplus layer" in why
    assert cm.remaining_work(surplus, layers, dict(W, undo_layer=5.0), served=False)[0] == pytest.approx(value + 5.0)


def test_layer_events_count_each_piece_once_even_if_rebound():
    engine = [dict(t=1.0, state=dict(canape=dict(slots={"canape_1": dict(base="cracker_h_1", members=[])}))),
              dict(t=2.0, state=dict(canape=dict(slots={"canape_2": dict(base="cracker_h_1", members=["herb_cheese_h_1"])})))]
    assert cm.layer_events(engine) == [(1.0, "cracker"), (2.0, "herb_cheese")]


def activity_fixture(tmp_path, *, compressed=False, overlap=False):
    intervals = [(100, 690, "wait"), (690, 710, "active_work"), (710, 760, "recovery")]
    if overlap:
        intervals[1] = (689, 710, "active_work")
    totals = {"wait_s": 590, "active_work_s": 20, "recovery_s": 50, "unknown_s": 0}
    (tmp_path / "episode.json").write_text(json.dumps(dict(sim_s=660, success=False,
        human_activity=dict(actors={"0": totals}))))
    events = [dict(event_type="human_activity", actor_id="0",
                   payload=dict(started_s=start, ended_s=end, category=category))
              for start, end, category in intervals]
    path = tmp_path / ("interfaces.jsonl.gz" if compressed else "interfaces.jsonl")
    with (gzip.open(path, "wt") if compressed else path.open("w")) as stream:
        for event in events:
            stream.write(json.dumps(event) + "\n")
    return [dict(t=0, state=dict(t=100)), dict(t=660, state=dict(t=760))]


@pytest.mark.parametrize("compressed", [False, True])
def test_activity_clips_actual_intervals_with_absolute_clock_offset(tmp_path, compressed):
    engine = activity_fixture(tmp_path, compressed=compressed)
    actors, source = cm.activity_in_horizon(tmp_path, engine, 600, 660)
    assert actors["0"] == dict(wait_s=590, active_work_s=10, recovery_s=0, unknown_s=0)
    assert "clipped" in source


@pytest.mark.parametrize("damage", ["missing", "truncated", "overlap", "clock"])
def test_bad_interval_evidence_does_not_fabricate_burden(tmp_path, damage):
    engine = activity_fixture(tmp_path, overlap=damage == "overlap")
    path = tmp_path / "interfaces.jsonl"
    if damage == "missing":
        path.unlink()
    elif damage == "truncated":
        path.write_text(path.read_text().splitlines()[0] + "\n")
    elif damage == "clock":
        engine[-1]["state"]["t"] += 1
    actors, _ = cm.activity_in_horizon(tmp_path, engine, 600, 660)
    assert actors == {}


def test_finished_before_horizon_preserves_existing_totals(tmp_path):
    engine = activity_fixture(tmp_path)
    actors, _ = cm.activity_in_horizon(tmp_path, engine, 700, 660)
    assert actors["0"]["active_work_s"] + actors["0"]["recovery_s"] == 70


def test_score_burden_uses_same_horizon_as_progress(tmp_path):
    engine = activity_fixture(tmp_path)
    for sample in engine:
        sample["state"]["canape"] = dict(slots={"canape_1": dict(kind="salmon", base=None, members=[])})
    engine[-1]["state"]["canape"]["slots"]["canape_1"].update(base="cracker_h_1", complete=True)
    (tmp_path / "engine.jsonl").write_text("".join(json.dumps(row) + "\n" for row in engine))
    config = dict(horizon_s=600, initial_cost_s=39, weights_s=dict(cracker=9, finalize=30),
                  layers=dict(salmon=["cracker"]), solo_active_s=100, schema=cm.SCHEMA,
                  status="test", limitations=[], references=[
                      dict(trace=[dict(t=0, progress=0), dict(t=500, progress=1)], observed_s=500),
                      dict(trace=[dict(t=0, progress=0), dict(t=200, progress=1)], observed_s=200)])
    report = cm.score_canape_run(tmp_path, config)
    row = report["runs"][0]
    assert row["H_s"] == 10
    assert row["B"] == pytest.approx((10 + 39) / 100)
    assert row["canapes_complete"] == 1
    assert row["scored_canapes_complete"] == 0
    assert "unverified" in report["status"]


@pytest.mark.parametrize("provenance", ["matching", "wrong_scene", "wrong_assets", "modified_xml", "missing", "malformed"])
def test_scene_bound_scores_refuse_mismatched_physics_but_keep_observations(tmp_path, provenance):
    run = tmp_path / "campaign/seed-0/episode/run-1"
    run.mkdir(parents=True)
    engine = activity_fixture(run)
    for sample in engine:
        sample["state"]["canape"] = dict(slots={"canape_1":dict(kind="salmon",base=None,members=[],complete=False)})
    (run/"engine.jsonl").write_text("".join(json.dumps(row)+"\n" for row in engine))
    xml = b'<mujoco><option integrator="implicit"/></mujoco>'
    sha = hashlib.sha256(xml).hexdigest()
    assets = {"salmon.obj":"unchanged-mesh-checksum"}
    asset_sha = hashlib.sha256(json.dumps(assets,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
    cfg = dict(horizon_s=600,initial_cost_s=39,weights_s=dict(cracker=9,finalize=30),
               layers=dict(salmon=["cracker"]),solo_active_s=100,schema=cm.SCHEMA,status="test",limitations=[],
               source=dict(require_scene_match=True,scene_sha256=sha,scene_assets_digest=asset_sha),
               references=[dict(trace=[dict(t=0,progress=0),dict(t=500,progress=1)],observed_s=500),
                           dict(trace=[dict(t=0,progress=0),dict(t=200,progress=1)],observed_s=200)])
    source = run.parents[2]/"source"
    (source/"runtime_inputs").mkdir(parents=True)
    recorded_xml = xml.replace(b'"implicit"',b'"implicitfast"') if provenance=="wrong_scene" else xml
    (source/"runtime_inputs/scene.xml").write_bytes(recorded_xml)
    recorded_assets = {"salmon.obj":"different-collision-mesh"} if provenance=="wrong_assets" else assets
    record = dict(source_sha256={"runtime_inputs/scene.xml":hashlib.sha256(recorded_xml).hexdigest()},
                  external_inputs={"task.compiled_scene":dict(assets_sha256=recorded_assets)})
    if provenance != "missing":
        (source/"source.json").write_text("{broken" if provenance=="malformed" else json.dumps(record))
    if provenance=="modified_xml":
        (source/"runtime_inputs/scene.xml").write_bytes(b"edited after capture")
    report = cm.score_canape_run(run,cfg)
    row = report["runs"][0]
    assert row["H_s"] == 10
    assert row["canapes_complete"] == 0 and row["layers_counted"] == 0
    assert row["layer_provenance"] == {}
    assert report["reference_verified"] is False
    if provenance=="matching":
        assert row["AUC"] is not None and row["S"] is not None
        assert row["B"] == pytest.approx(.49)
        assert row["reference_scene_match"] is True
    else:
        assert row["AUC"] is None and row["S"] is None and row["B"] is None
        assert row["reference_scene_match"] is False
        assert report["status"].startswith("unavailable:")


def test_scene_bound_calibration_needs_both_fingerprints(tmp_path):
    result = cm.calibration_scene_evidence(tmp_path,dict(source=dict(require_scene_match=True,scene_sha256="only-scene")))
    assert not result["matched"] and "lacks" in result["reason"]


def test_legacy_calibration_keeps_explicitly_unverified_status(tmp_path):
    assert cm.calibration_scene_evidence(tmp_path,dict(source=dict(scene_sha256="legacy-scene"))) is None


def test_duplicate_recipe_layers_cannot_get_terminal_served_credit(tmp_path):
    slot = dict(kind="hamcheese",base="cracker_r_5",complete=True,
                members=["cheese_r_3","cheese_r_4","ham_r_1","ham_r_2"])
    engine = [dict(t=10,final=True,state=dict(canape=dict(slots={"canape_8":slot})))]
    episode = dict(sim_s=10,success=True,human_activity=dict(actors={"0":dict(active_work_s=5)}))
    (tmp_path/"engine.jsonl").write_text(json.dumps(engine[0])+"\n")
    original = json.dumps(episode)
    (tmp_path/"episode.json").write_text(original)
    cfg = dict(horizon_s=60,initial_cost_s=33,weights_s=dict(cracker=1,cheese=1,ham=1,finalize=30),
               layers=dict(hamcheese=["cracker","cheese","ham"]),solo_active_s=20,
               schema=cm.SCHEMA,status="test",limitations=[],references=[
                   dict(trace=[dict(t=0,progress=0),dict(t=40,progress=1)],observed_s=40),
                   dict(trace=[dict(t=0,progress=0),dict(t=20,progress=1)],observed_s=20)])
    report = cm.score_canape_run(tmp_path,cfg)
    row = report["runs"][0]
    assert row["recorded_success"] is True and row["success"] is False
    assert row["raw_canapes_complete"] == 1 and row["canapes_complete"] == 0
    assert row["AUC"] is row["S"] is row["B"] is None
    assert row["H_s"] == 5 and row["layer_provenance"]
    assert all(point["progress"] < 1 for point in row["trace"])
    assert "exact recipe quantities" in row["score_reason"]
    assert (tmp_path/"episode.json").read_text() == original


def test_one_piece_cannot_complete_two_canapes_and_recipe_may_require_two():
    row = dict(kind="test",base="cracker_h_1",members=["cheese_h_1","cheese_h_2"],complete=True)
    layers = dict(test=["cracker","cheese","cheese"])
    assert cm.completion_quantities({"one":row}, layers)["all_complete_exact"]
    result = cm.completion_quantities({"one":row,"two":row},layers)
    assert result["raw_complete"] == 2 and result["exact_complete"] == 0
