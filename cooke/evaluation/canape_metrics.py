"""Canape 3x3 episode metrics with the sandwich definitions (run_metrics.score_run), calibrated on canape runs.

Remaining work V(t) is the sum of the measured per-layer costs of every recipe layer the State Engine does not yet
count in its canape rows, plus the measured finalization (top layer to served). Costs come from the recorded
human-only V47 Solo calibration; selecting the same recipe does not verify a matching scene or human method.
AUC integrates progress = 1 - V/V0 on [0, horizon]; S places a run
between the Solo (0) and human Pair (1) reference traces; B = (person's hands-on time + remaining work) / Solo
hands-on time. No model or physics calls: everything comes from the recorded State Engine rows and activity.
"""

import gzip
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from statistics import mean, median

from .progress import efficiency_score, human_burden, progress, progress_auc, reference_report
from .canape_provenance import layer_provenance

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "configs/tasks/canape/score.json"
CALIBRATION_V3 = CALIBRATION


def calibration_path(folder):
    """The calibration of the run's scene (configs/tasks/canape/score.json; see scene_calibration_v3)."""
    return scene_calibration_v3(Path(folder))


SCHEMA = "canape_layer_work_v1"


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def is_canape(folder):
    folder = Path(folder)
    bench = folder / "benchmark.json"
    if bench.is_file() and json.loads(bench.read_text()).get("task_family") == "canape":
        return True
    engine = folder / "engine.jsonl"
    if engine.is_file():
        with engine.open() as stream:
            for line in stream:
                if line.strip():
                    return "canape" in (json.loads(line).get("state") or {})
    return False


def ingredient(name):
    return name.split("_h_")[0].split("_r_")[0]


def recipe_layers(doc):
    """{canape kind: [ingredient, ...]} bottom-up, with topping counts expanded."""
    out = {}
    for kind, recipe in doc["canapes"].items():
        layers = [recipe["base"]]
        for topping in recipe.get("order", list(recipe.get("toppings", {}))):
            layers += [topping] * int(recipe["toppings"][topping])
        out[kind] = layers
    return out


def present_layers(row):
    """Ingredients the State Engine counts in one canape row, bottom-up."""
    if not row.get("base"):
        return []
    return [ingredient(row["base"])] + [ingredient(n) for n in row.get("members", [])]


def completion_quantities(slots, layers):
    """Check raw completion against exact recipe quantities without inventing contact evidence.

    Older six-canape runs could mark doubled cheese/ham complete. Preserve that
    recorded count separately; do not award served credit for a contradiction.
    """
    pieces = {
        place: ([row["base"]] + list(row.get("members", [])) if row.get("base") else []) for place, row in slots.items()
    }
    occurrences = Counter(name for names in pieces.values() for name in names)
    invalid, credited = {}, []
    for place, row in slots.items():
        expected = layers.get(row.get("kind"), [])
        observed = present_layers(row)
        exact = bool(
            expected
            and observed
            and observed[0] == expected[0]
            and Counter(observed) == Counter(expected)
            and all(occurrences[name] == 1 for name in pieces[place])
        )
        if row.get("complete"):
            if exact:
                credited.append(place)
            else:
                invalid[place] = dict(
                    expected=expected,
                    observed=observed,
                    reused_piece_ids=[name for name in pieces[place] if occurrences[name] > 1],
                )
    return dict(
        raw_complete=sum(bool(row.get("complete")) for row in slots.values()),
        exact_complete=len(credited),
        invalid_complete=invalid,
        all_complete_exact=bool(slots) and len(credited) == len(slots),
        scope="Exact recorded quantities only; physical completion still requires State Engine evidence",
    )


TAKEOFF_LAYER_S = 6.73


def remaining_work(slots, layers, weights, served):
    """Measured seconds of the layers still missing in every canape, plus the measured undo of every surplus topping
    layer (a piece the recipe has no place for: TakeOffLayer), plus finalization unless served."""
    if served:
        return 0.0, "recorded State Engine success"
    total, surplus = 0.0, 0
    for row in slots.values():
        need = list(layers.get(row.get("kind"), []))
        for k, name in enumerate(present_layers(row)):
            if name in need:
                need.remove(name)
            elif k > 0:
                surplus += 1
        total += sum(weights[name] for name in need)
    reason = "measured solo per-layer cost of missing layers plus finalization"
    if surplus:
        undo = weights.get("undo_layer", TAKEOFF_LAYER_S)
        total += surplus * undo
        reason += f"; plus the measured TakeOffLayer cost of {surplus} surplus layer(s), {undo:.2f} s each"
    return total + weights["finalize"], reason


def layer_events(engine):
    """(t, ingredient) for every layer the State Engine newly counts, in time order (any canape)."""
    seen, events = set(), []
    for sample in engine:
        slots = ((sample.get("state") or {}).get("canape") or {}).get("slots") or {}
        for place, row in slots.items():
            names = [row.get("base")] + list(row.get("members", [])) if row.get("base") else []
            for name in names:
                if name not in seen:
                    seen.add(name)
                    events.append((float(sample["t"]), ingredient(name)))
    return sorted(events)


def hands_on(folder):
    folder = Path(folder)
    episode = json.loads((folder / "episode.json").read_text())
    activity = episode.get("human_activity", {})
    if (folder / "activity.json").is_file():
        activity = json.loads((folder / "activity.json").read_text())
    actors = activity.get("actors", {})
    return {k: float(a.get("active_work_s", 0)) + float(a.get("recovery_s", 0)) for k, a in actors.items()}, episode


def activity_in_horizon(folder, engine, horizon, end):
    """Recorder intervals clipped in the engine's episode clock, never prorated totals.

    Recorder uses absolute simulation time; engine rows contain both absolute
    state.t and episode-relative t. Missing/truncated/overlapping evidence must
    not silently produce a burden score.
    """
    folder = Path(folder)
    episode = json.loads((folder / "episode.json").read_text())
    summary = (
        json.loads((folder / "activity.json").read_text())
        if (folder / "activity.json").is_file()
        else episode.get("human_activity", {})
    ).get("actors", {})
    if end <= horizon + 1e-6:
        return summary, "Recorder activity totals (entire episode within horizon)"
    origins = [
        float(row["state"]["t"]) - float(row["t"])
        for row in engine
        if isinstance(row.get("state"), dict) and "t" in row["state"]
    ]
    if not origins or max(origins) - min(origins) > 1e-5:
        return {}, "Activity cannot be clipped: missing or inconsistent simulation clock origin"
    origin = origins[0]
    path = next(
        (folder / name for name in ("interfaces.jsonl", "interfaces.jsonl.gz") if (folder / name).is_file()), None
    )
    if path is None:
        return {}, "Activity intervals missing for horizon clipping; totals are not prorated"
    categories = ("active_work", "recovery", "wait", "unknown")
    clipped, full, last_end = {}, {}, {}
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("event_type") != "human_activity":
                    continue
                actor, payload = str(event["actor_id"]), event["payload"]
                start, finish = float(payload["started_s"]), float(payload["ended_s"])
                category = payload["category"]
                if (
                    category not in categories
                    or not all(map(math.isfinite, (start, finish)))
                    or finish < start
                    or start < last_end.get(actor, start) - 1e-6
                ):
                    return {}, "Invalid or overlapping Recorder activity intervals"
                last_end[actor] = finish
                for target in (clipped, full):
                    target.setdefault(actor, {c + "_s": 0.0 for c in categories})
                full[actor][category + "_s"] += finish - start
                clipped[actor][category + "_s"] += max(0.0, min(finish, origin + horizon) - max(start, origin))
    except (ValueError, KeyError, TypeError, OSError, EOFError):
        return {}, "Unreadable Recorder activity intervals"
    if not summary or set(summary) != set(full):
        return {}, "Activity event actors do not match the finalized summary"
    for actor, totals in summary.items():
        for category in categories:
            key = category + "_s"
            if abs(full[actor][key] - float(totals.get(key, 0))) > 1e-4:
                return {}, "Activity intervals do not reproduce the finalized summary"
    return clipped, "Recorder intervals clipped to the scoring horizon"


def trace_for(folder, layers, weights, initial, horizon):
    folder = Path(folder)
    episode = json.loads((folder / "episode.json").read_text())
    engine = rows(folder / "engine.jsonl")
    end = float(engine[-1]["t"] if engine[-1].get("final") else episode.get("sim_s", engine[-1]["t"]))
    final_slots = ((engine[-1].get("state") or {}).get("canape") or {}).get("slots", {})
    success = bool(episode.get("success")) and completion_quantities(final_slots, layers)["all_complete_exact"]
    trace = [dict(t=0.0, V_s=initial, progress=0.0, reason="initial work estimate")]
    for sample in engine:
        t = float(sample["t"])
        if not 0 < t <= min(end, horizon):
            continue
        slots = ((sample.get("state") or {}).get("canape") or {}).get("slots")
        if slots is None:
            continue
        value, reason = remaining_work(slots, layers, weights, served=False)
        if trace[-1]["V_s"] != value:
            trace.append(dict(t=t, V_s=value, progress=progress(value, initial), reason=reason))
    if success and end <= horizon + 1e-6:
        trace.append(
            dict(t=min(end, horizon), V_s=0.0, progress=1.0, status="served", reason="recorded State Engine success")
        )
    return trace, end, success


def calibrate(solo_runs, pair_runs, task_doc, horizon_s, source=None):
    """Per-layer costs, finalization, Solo hands-on time and the Solo/Pair reference traces (median runs)."""
    layers = recipe_layers(task_doc)
    costs, finals, active, durations = {}, [], [], []
    for run in solo_runs:
        run = Path(run)
        episode = json.loads((run / "episode.json").read_text())
        if not episode.get("success"):
            raise ValueError(f"calibration needs successful solo runs: {run}")
        previous = 0.0
        events = layer_events(rows(run / "engine.jsonl"))
        if len(events) != sum(len(v) for v in task_doc_slots_layers(task_doc, layers)):
            raise ValueError(f"solo run {run} does not count every recipe layer once")
        for t, name in events:
            costs.setdefault(name, []).append(t - previous)
            previous = t
        finals.append(float(episode["sim_s"]) - previous)
        durations.append(float(episode["sim_s"]))
        h, _ = hands_on(run)
        active.append(sum(h.values()))
    weights = {name: mean(v) for name, v in costs.items()}
    weights["finalize"] = mean(finals)
    initial = (
        sum(weights[name] for kinds in task_doc_slots_layers(task_doc, layers) for name in kinds) + weights["finalize"]
    )
    references = []
    for label, runs in (("Human solo", solo_runs), ("Human pair", pair_runs)):
        sims = {str(r): json.loads((Path(r) / "episode.json").read_text())["sim_s"] for r in runs}
        mid = median(sims.values())
        chosen = min(sims, key=lambda r: (abs(sims[r] - mid), r))
        trace, end, _ = trace_for(chosen, layers, weights, initial, horizon_s)
        references.append(
            dict(run=chosen, label=label, observed_s=end, trace=trace, cohort_sim_s=sorted(sims.values()))
        )
    return dict(
        schema=SCHEMA,
        status="diagnostic estimate; human-only V47 Solo per-layer calibration on the same scene",
        task=task_doc.get("name", "canape_3x3"),
        horizon_s=horizon_s,
        initial_cost_s=initial,
        solo_active_s=mean(active),
        weights_s=weights,
        layers=layers,
        references=references,
        source=source or {},
        solo_cohort=dict(runs=[str(r) for r in solo_runs], sim_s=durations, hands_on_s=active),
        limitations=[
            "Costs are mean V47 Solo intervals between consecutive layer completions (one person, any interleaving),"
            " not an optimal remaining-time solver; finalization is the mean last-layer-to-served interval.",
            "References are the median-duration V47 Solo and human Pair runs on the same compiled scene.",
            "Only layers the State Engine counts are credited: misplaced, misaligned-but-counted and robot-dropped"
            " food are not modelled separately; clean-up work is not credited.",
            "The horizon is the collaboration simulation cap; runs ending earlier hold their last progress.",
            "B adds the estimated remaining work to the person's recorded hands-on time (work + recovery).",
        ],
    )


def task_doc_slots_layers(task_doc, layers):
    return [layers[kind] for kind in task_doc["slots"].values()]


def scene_content_sha256(scene_xml, asset_sha256):
    """Fingerprint of a captured scene that ignores where its asset files live.

    Every file= becomes the content hash recorded for it. A scene shipped in the repository refers to its assets
    relative to itself and is captured with absolute paths, so its bytes depend on the checkout; the same XML with
    the same asset contents gives the same fingerprint.
    """
    tree = ET.fromstring(scene_xml)
    for element in tree.iter():
        if element.get("file"):
            element.set("file", "sha256:" + asset_sha256[element.get("file")])
    return hashlib.sha256(ET.tostring(tree)).hexdigest()


def recorded_scene(folder):
    """(manifest, recorded scene sha256, captured scene file, asset content hashes) of a campaign run."""
    manifest = Path(folder).resolve().parents[2] / "source/source.json"
    recorded = json.loads(manifest.read_text())
    return (
        manifest,
        recorded["source_sha256"]["runtime_inputs/scene.xml"],
        manifest.parent / "runtime_inputs/scene.xml",
        recorded["external_inputs"]["task.compiled_scene"]["assets_sha256"],
    )


def scene_calibration_v3(folder):
    """The recipe-v3 calibration whose references were recorded on this run's scene, else the default one.

    The score file records the scene its Solo/Pair references were measured on. A repository copy of a scene
    matches by content.
    Scene evidence is still checked when scoring.
    """
    try:
        recorded = json.loads((Path(folder).resolve().parents[2] / "source/source.json").read_text())
        scene_sha = recorded["source_sha256"]["runtime_inputs/scene.xml"]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return in_run_scene_calibration(folder)
    sources = [
        (path, json.loads(path.read_text()).get("source") or {})
        for path in sorted(CALIBRATION_V3.parent.glob("score.json"))
    ]
    for path, source in sources:
        if source.get("scene_sha256") == scene_sha:
            return path
    try:
        _, _, scene, assets = recorded_scene(folder)
        content = scene_content_sha256(scene.read_bytes(), assets)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ET.ParseError):
        return CALIBRATION_V3
    for path, source in sources:
        if source.get("scene_content_sha256") == content:
            return path
    return CALIBRATION_V3


def in_run_scene_evidence(folder):
    """The scene evidence a run recorded about itself at its end (metrics.recorded.json, else metrics.json), for run
    folders unpacked without the campaign source manifest (run tars keep no source/ files)."""
    for name in ("metrics.recorded.json", "metrics.json"):
        try:
            evidence = json.loads((Path(folder) / name).read_text()).get("reference_scene_evidence") or {}
        except (OSError, ValueError, AttributeError):
            continue
        if evidence.get("matched") and evidence.get("recorded_scene_sha256"):
            return evidence
    return None


def in_run_scene_calibration(folder):
    """scene_calibration_v3 without the source manifest: the committed file whose scene the run recorded a match to."""
    evidence = in_run_scene_evidence(folder)
    if evidence is None:
        return CALIBRATION_V3
    for path in sorted(CALIBRATION_V3.parent.glob("score.json")):
        source = json.loads(path.read_text()).get("source") or {}
        if source.get("scene_sha256") == evidence.get("expected_scene_sha256") and (
            source.get("scene_sha256") == evidence["recorded_scene_sha256"]
            or source.get("scene_content_sha256") == evidence.get("recorded_scene_content_sha256")
        ):
            return path
    return CALIBRATION_V3


def in_run_scene_match(folder, expected_scene, expected_assets, expected_content):
    """A scene match taken from the run's own in-run record when its source manifest was not kept, else None."""
    evidence = in_run_scene_evidence(folder)
    if evidence is None:
        return None
    same = evidence["recorded_scene_sha256"] == expected_scene
    same = same and evidence.get("recorded_assets_digest") == expected_assets
    content = expected_content and evidence.get("recorded_scene_content_sha256") == expected_content
    if not (same or content):
        return None
    keep = ("recorded_scene_sha256", "recorded_assets_digest", "recorded_scene_content_sha256")
    return dict(
        {k: evidence.get(k) for k in keep},
        matched=True,
        source="the run's in-run metrics (campaign source manifest not unpacked)",
        reason="recorded scene and asset fingerprints match (taken from the run's in-run record)",
    )


def calibration_scene_evidence(folder, config):
    """Check opt-in reference provenance against the campaign's frozen inputs.

    This verifies recorded scene/assets, not a complete human-method match or
    robustness qualification. Legacy calibrations retain their diagnostic label.
    """
    source = config.get("source") or {}
    if not source.get("require_scene_match"):
        return None
    expected_scene = source.get("scene_sha256")
    expected_assets = source.get("scene_assets_digest")
    evidence = dict(
        matched=False,
        expected_scene_sha256=expected_scene,
        scope="Recorded campaign XML and asset manifest; not live asset or human-method verification",
    )
    if not expected_scene or not expected_assets:
        return dict(evidence, reason="calibration lacks required scene/asset fingerprints")
    folder = Path(folder).resolve()
    try:
        manifest, scene_sha, scene, assets = recorded_scene(folder)
        payload = scene.read_bytes()
        actual_scene_sha = hashlib.sha256(payload).hexdigest()
        assets_digest = hashlib.sha256(json.dumps(assets, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        own = in_run_scene_match(folder, expected_scene, expected_assets, source.get("scene_content_sha256"))
        if own is not None:
            return dict(evidence, **own)
        return dict(evidence, reason="recorded scene provenance unavailable: " + type(exc).__name__)
    evidence.update(
        recorded_scene_sha256=scene_sha,
        scene_file_sha256=actual_scene_sha,
        recorded_assets_digest=assets_digest,
        manifest=str(manifest),
    )
    if actual_scene_sha != scene_sha:
        return dict(evidence, reason="recorded scene file no longer matches its captured checksum")
    if scene_sha == expected_scene and assets_digest == expected_assets:
        return dict(evidence, matched=True, reason="recorded scene and asset fingerprints match")
    expected_content = source.get("scene_content_sha256")
    if expected_content:
        try:
            content = scene_content_sha256(payload, assets)
        except (KeyError, ET.ParseError) as exc:
            return dict(evidence, reason="recorded scene content unreadable: " + type(exc).__name__)
        evidence.update(recorded_scene_content_sha256=content, expected_scene_content_sha256=expected_content)
        if content == expected_content:
            return dict(
                evidence,
                matched=True,
                reason="recorded scene XML and asset contents match; only asset file locations differ",
            )
    return dict(evidence, reason="reference scene or asset manifest differs from this run")


def score_run(folder, calibration=None, *, committed=False):
    """run_metrics' task scorer. Canapé keeps no score file in the run: in-run and offline both read this checkout's
    committed file for the run's scene (calibration_path), so ``committed`` changes nothing here."""
    return score_canape_run(folder, calibration)


def score_canape_run(folder, calibration=None):
    folder = Path(folder).resolve()
    from .run_metrics import invalid_report
    from .validity import invalid_reason

    episode = json.loads((folder / "episode.json").read_text()) if (folder / "episode.json").is_file() else {}
    if invalid_reason(episode) is not None:
        return invalid_report(folder, episode, invalid_reason(episode))
    if calibration is None and not calibration_path(folder).is_file():
        reason = "no calibration for this recipe yet: " + calibration_path(folder).name
        episode = json.loads((folder / "episode.json").read_text()) if (folder / "episode.json").is_file() else {}
        engine = rows(folder / "engine.jsonl") if (folder / "engine.jsonl").is_file() else []
        slots = ((engine[-1].get("state") or {}).get("canape") or {}).get("slots", {}) if engine else {}
        task = {}
        if calibration_path(folder) == CALIBRATION_V3:
            import yaml

            task = yaml.safe_load(
                (ROOT / "configs/tasks/canape/engine/task.yaml").read_text()
            )
        layers = recipe_layers(task) if task else {}
        row = dict(
            run=str(folder),
            source=str(folder),
            success=episode.get("success"),
            stop=episode.get("stop"),
            observed_s=engine[-1]["t"] if engine else None,
            AUC=None,
            S=None,
            B=None,
            H_s=None,
            R_work_estimate_s=None,
            trace=[],
            notes=[],
            score_reason=reason,
            canapes_complete=sum(bool(r.get("complete")) for r in slots.values()),
            canapes_total=len(task.get("slots", slots)),
            layers_counted=sum(len(present_layers(r)) for r in slots.values()),
            layers_total=sum(len(layers[k]) for k in task.get("slots", {}).values()) if task else None,
        )
        if layers:
            quantity = completion_quantities(slots, layers)
            row.update(
                raw_canapes_complete=row["canapes_complete"],
                canapes_complete=quantity["exact_complete"],
                completion_quantity_evidence=quantity,
                recorded_success=row["success"],
            )
            if row["success"] is True and not quantity["all_complete_exact"]:
                row["success"] = False
                row["notes"].append("Recorded success contradicts exact recipe quantities.")
        if episode:
            actors, _ = hands_on(folder)
            row["H_s"] = actors.get("0", actors.get("human"))
            row["H_all_people_s"] = sum(actors.values())
        try:
            row["layer_provenance"] = layer_provenance(engine) if engine else None
        except ValueError as exc:
            row["layer_provenance"] = None
            row["notes"].append(str(exc))
        return dict(
            schema=SCHEMA,
            status="unavailable: " + reason,
            runs=[row],
            references=[],
            horizon_s=None,
            initial_cost_s=None,
            solo_active_s=None,
            solo_completion_s=None,
            pair_completion_s=None,
            reference_verified=False,
            progress_transform="identity",
            smoothing=False,
            limitations=[reason],
        )
    path = None if calibration is not None else calibration_path(folder)
    content = path.read_bytes() if path is not None else None
    config = calibration if calibration is not None else json.loads(content.decode())
    used = dict(
        kind="explicit" if path is None else "committed",
        path=None if path is None else str(path),
        sha256=None if path is None else hashlib.sha256(content).hexdigest(),
    )
    horizon, initial, weights = config["horizon_s"], config["initial_cost_s"], config["weights_s"]
    layers = config["layers"]
    report, row = reference_report(config, folder)
    report.update(runs=[row], limitations=config["limitations"], calibration_file=used)

    def unavailable(reason):
        row["score_reason"] = reason
        report["status"] = "unavailable: " + reason
        return report

    if not (folder / "episode.json").is_file():
        return unavailable("episode.json missing; run has not finalized")
    if not (folder / "engine.jsonl").is_file():
        return unavailable("engine.jsonl missing; progress cannot be reconstructed")
    episode = json.loads((folder / "episode.json").read_text())
    engine = rows(folder / "engine.jsonl")
    if not engine:
        return unavailable("engine.jsonl empty; progress cannot be reconstructed")
    trace, end, success = trace_for(folder, layers, weights, initial, horizon)
    activity, activity_source = activity_in_horizon(folder, engine, horizon, end)
    actors = {k: float(a.get("active_work_s", 0)) + float(a.get("recovery_s", 0)) for k, a in activity.items()}
    row["success"] = episode.get("success") if isinstance(episode.get("success"), bool) else None
    row["stop"] = episode.get("stop")
    person = actors.get("0", actors.get("human"))
    if person is not None:
        a = activity.get("0", activity.get("human", {}))
        row.update(
            H_s=person,
            work_s=a.get("active_work_s"),
            recovery_s=a.get("recovery_s", 0),
            wait_s=a.get("wait_s"),
            unknown_s=a.get("unknown_s"),
            human_time_source=activity_source,
            H_all_people_s=sum(actors.values()),
        )
        if len(actors) > 1:
            row["notes"].append("Two people: H_s is person 0; H_all_people_s sums both.")
    else:
        row["notes"].append(activity_source + "; B is unavailable.")
    row["observed_s"] = end
    if end < 0:
        return unavailable("episode duration is negative")
    if end > horizon + 0.1:
        trace = [p for p in trace if p["t"] <= horizon]
        row["notes"].append(f"Episode ran {end:.0f} s; scored on the first {horizon:.0f} s (calibration horizon).")
    metric = progress_auc(trace, horizon, coverage_end_s=min(end, horizon), terminal_policy="hold_last")
    auc = metric["AUC"]
    solo, pair = (ref["AUC"] for ref in report["references"])
    score = efficiency_score(auc, solo, pair)
    remaining = trace[-1]["V_s"]
    burden = human_burden(row["H_s"], remaining, config["solo_active_s"])
    final = ((engine[-1].get("state") or {}).get("canape") or {}).get("slots", {})
    scored_rows = [sample for sample in engine if float(sample["t"]) <= horizon]
    scored = ((scored_rows[-1].get("state") or {}).get("canape") or {}).get("slots", {}) if scored_rows else {}
    row.update(
        AUC=auc,
        S=score,
        B=burden,
        trace=trace,
        R_work_estimate_s=remaining,
        canapes_complete=completion_quantities(final, layers)["exact_complete"],
        raw_canapes_complete=sum(1 for r in final.values() if r.get("complete")),
        completion_quantity_evidence=completion_quantities(final, layers),
        layers_counted=sum(len(present_layers(r)) for r in final.values()),
        layers_total=(
            sum(len(v) for v in task_doc_slots_layers(dict(slots={k: r.get("kind") for k, r in final.items()}), layers))
            if final
            else None
        ),
        human_burden_estimate=dict(B=burden, H_s=row["H_s"], R_s=remaining),
        B_verified=None,
        reference_verified=False,
        terminal_extension_s=metric["extension_s"],
        scored_canapes_complete=completion_quantities(scored, layers)["exact_complete"],
        scored_layers_counted=sum(len(present_layers(r)) for r in scored.values()),
        score_reason="canape per-layer solo work model; raw progress; held terminal tail; scene match unverified",
    )
    report["status"] = "diagnostic estimate; calibration scene match unverified"
    row["notes"].append(
        "Recipe selects the calibration; matching physics/scene and human execution method have not been verified."
    )
    try:
        row["layer_provenance"] = layer_provenance(engine)
    except ValueError as exc:
        row["layer_provenance"] = None
        row["notes"].append(f"Layer attribution unavailable: {exc}")
    evidence = calibration_scene_evidence(folder, config)
    if evidence is not None:
        report["reference_scene_evidence"] = evidence
        row["reference_scene_match"] = evidence["matched"]
        if evidence["matched"]:
            report["status"] = "diagnostic estimate; recorded calibration scene/assets match"
            row["score_reason"] = (
                "canape per-layer solo work model; recorded scene/assets match; human-method equivalence unverified"
            )
            row["notes"] = [note for note in row["notes"] if not note.startswith("Recipe selects the calibration;")]
            row["notes"].append(
                "Recorded scene/assets match; this does not certify human-method equivalence or cohort robustness."
            )
        else:
            row.update(
                AUC=None,
                S=None,
                B=None,
                R_work_estimate_s=None,
                trace=[],
                human_burden_estimate=dict(B=None, H_s=row["H_s"], R_s=None),
                score_reason=evidence["reason"],
            )
            report["status"] = "unavailable: " + evidence["reason"]
    row["recorded_success"] = row["success"]
    if row["success"] is True and not row["completion_quantity_evidence"]["all_complete_exact"]:
        reason = "recorded success contradicts exact recipe quantities; independent completion review required"
        row.update(
            success=False,
            AUC=None,
            S=None,
            B=None,
            R_work_estimate_s=None,
            human_burden_estimate=dict(B=None, H_s=row["H_s"], R_s=None),
            score_reason=reason,
        )
        report["status"] = "unavailable: " + reason
        row["notes"].append("Raw episode success is preserved in recorded_success; original files are unchanged.")
    return report
