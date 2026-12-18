"""Read-only coordination evidence; no preview, scheduling or physics writes."""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import hashlib
import json
from math import dist, isfinite
from pathlib import Path
import re

import numpy as np


def _numeric_json(value):
    """Native numeric values retain their types and precision on the wire."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported coordination value: {type(value).__name__}")


def numeric_wire(value):
    """Detach the explicit observation mapping; reject unknown/nonfinite data."""
    return json.loads(json.dumps(value, default=_numeric_json, allow_nan=False))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     default=_numeric_json, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class HumanCoordinationSnapshot:
    snapshot_id: str
    scene_token: str
    generation: int | str
    captured_sim_time: float
    actor_id: str
    aliases: dict
    thermal: dict
    objects: dict
    offers: object
    held_chain_options: list
    recovery_events: list
    facts: dict

    def to_dict(self):
        return asdict(self)


def _xyz(row):
    value = row.get("position", row.get("xyz"))
    if value is None and isinstance(row.get("pose"), dict):
        value = row["pose"].get("position", row["pose"].get("xyz"))
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if any(type(x) not in (int, float) or not isfinite(x) for x in value):
        return None
    return value


def scene_aliases(objects, landmarks, actor_id):
    """Only unique measured references; ties and missing coordinates stay unresolved.

    Input units are metres. Exact ties (within 1e-6 m, a numerical tolerance,
    not a new placement predicate) never select an arbitrary object.
    """
    aliases = {}
    held = [ref for ref, row in objects.items() if row.get("holder") == actor_id]
    if len(held) == 1:
        row = objects[held[0]]
        noun = {"skewer": "skewer", "cracker": "cracker", "chocolate": "chocolate"}.get(row.get("kind"))
        if noun:
            aliases[held[0]] = f"the {noun} in my hand"
    speaker = (landmarks.get("actors") or {}).get(actor_id) or landmarks.get("speaker", {})
    anchors = ((landmarks.get("shared_board", {}), "the shared board"),
               (landmarks.get("heater", {}), "the overhead heater"), (speaker, "me"))
    for landmark, name in anchors:
        anchor = _xyz(landmark)
        if anchor is None:
            continue
        for kind, noun in (("skewer", "skewer"), ("marshmallow", "marshmallow"),
                           ("cracker", "cracker"), ("chocolate", "chocolate")):
            ranked = sorted((dist(anchor, xyz), ref) for ref, row in objects.items()
                            if row.get("kind") == kind and row.get("visible") is not False
                            and (xyz := _xyz(row)) is not None)
            for index, (distance, ref) in enumerate(ranked):
                tied_before = index > 0 and distance - ranked[index - 1][0] <= 1e-6
                tied_after = index + 1 < len(ranked) and ranked[index + 1][0] - distance <= 1e-6
                if tied_before or tied_after:
                    continue
                ordinal = _ordinal(index + 1)
                if ordinal:
                    aliases.setdefault(ref, f"the {noun} nearest {name}" if index == 0
                                       else f"the {ordinal} closest {noun} to {name}")
    return aliases


def _ordinal(number):
    special = ("", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
               "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
               "seventeenth", "eighteenth", "nineteenth")
    if number < len(special):
        return special[number]
    tens = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}
    base = number // 10 * 10
    if base not in tens:
        return None
    return tens[base][:-1] + "ieth" if number % 10 == 0 else tens[base] + "-" + special[number % 10]


class HumanCoordinator:
    """Own retry memory, never motion state. C supplies coherent scene generations."""

    def __init__(self):
        self.failed_attempts = {}
        self._seen_events = set()

    def snapshot(self, context, offers, pose_snapshot, held_chain_options=(), recovery_events=()):
        pose = deepcopy(pose_snapshot)
        token = str(pose["scene_token"])
        generation = pose["generation"]
        valid_generation = (type(generation) is int and generation >= 0) or (isinstance(generation, str) and bool(generation))
        if not valid_generation or not token:
            raise ValueError("coherent scene_token and nonempty generation required")
        actor = str(context["actor_id"])
        objects = pose.get("objects", {})
        if not isinstance(objects, dict):
            raise ValueError("pose objects must be keyed by stable reference")
        for defect in pose.get("defects", []):
            code = {"unsupported_face": "not_flat", "route_interference": "route_interference"}.get(defect.get("kind"))
            if code:
                for ref in defect.get("object_ids", []):
                    if ref in objects:
                        objects[ref].setdefault("defects", []).append(code)
        events = deepcopy(list(recovery_events))
        for event in events:
            eid = event.get("event_id")
            if not eid or eid in self._seen_events:
                continue
            self._seen_events.add(eid)
            if event.get("actor") == actor and event.get("phase") == "failed":
                fingerprint = event.get("fingerprint")
                if fingerprint and event.get("item") is not None:
                    self.failed_attempts[(str(event["item"]), digest(fingerprint))] = event.get("plan_token")
        chains = deepcopy(list(held_chain_options))
        for option in chains:
            option["retry_allowed"] = self.retry_allowed(option)
        captured = float(pose["captured_sim_time"])
        payload = dict(scene_token=token, generation=generation, captured_sim_time=captured,
                       actor_id=actor, aliases=scene_aliases(objects, pose.get("landmarks", {}), actor),
                       thermal=deepcopy((context.get("human_thermal") or {}).get("items", {})),
                       objects=objects, offers=deepcopy(offers), held_chain_options=chains,
                       recovery_events=events,
                       facts=deepcopy({k: context.get(k) for k in (
                           "ready_bases", "missing_layers", "claims", "remaining_commitment",
                           "deadlines", "current_execution", "partner_work")}
                                 | {k: context[k] for k in ("item_keys", "slot_phrases") if k in context}))
        payload = numeric_wire(payload)
        return HumanCoordinationSnapshot(snapshot_id=digest(payload), **payload)

    def retry_allowed(self, option):
        fingerprint = option.get("fingerprint")
        if not fingerprint or option.get("item") is None:
            return None
        key = (str(option["item"]), digest(fingerprint))
        if key not in self.failed_attempts:
            return True
        old_plan, new_plan = self.failed_attempts[key], option.get("plan_token")
        return bool(new_plan and new_plan != old_plan and option.get("feasibility") == "verified")


def verified_tail(options, scene_token, item=None):
    """A selected certified branch only; unknown never becomes finite success."""
    selected = [row for row in options if row.get("selected") is True
                and (item is None or str(row.get("item")) == str(item))]
    if len(selected) != 1:
        return float("inf")
    row = selected[0]
    seconds = row.get("estimated_remaining_s")
    if (row.get("feasibility") != "verified" or row.get("scene_token") != scene_token
            or not row.get("plan_token") or not row.get("estimate_basis")
            or row.get("retry_allowed") is False or row.get("cancel_status") not in (None, "none")
            or type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0):
        return float("inf")
    return float(seconds)



RETRY_POLICY_PATH = "configs/tasks/smores/human_retry.yaml"
GEOM_REF = re.compile(r"@geom:(\d+)")
ROBOT_BODY_PREFIXES = ("yam_", "panda_")
HAND_TOKENS = ("gripper", "tip", "pad", "finger", "hand", "jaw")
FIXTURE_KINDS = (
    (("counter", "island", "worktop"), "fixed_worktop",
     "the fixed worktop (the counter surface under the boards)"),
    (("grill_foot", "heater_foot"), "fixed_heater",
     "a stand foot of the heater, resting low on the worktop at the heater's base "
     "(not its hot plate or overhead lamp; a fixed appliance part)"),
    (("grill_leg", "heater_leg"), "fixed_heater",
     "a stand leg of the heater, low between the worktop and the heater's plate "
     "(not its hot plate or overhead lamp; a fixed appliance part)"),
    (("grill_rack", "heater_rack"), "fixed_heater",
     "the rack the skewer rests on (a fixed skewer rack on the heater plate, under the lamp)"),
    (("grill", "heater"), "fixed_heater", "the overhead heater (a fixed appliance)"),
    (("flat_board", "assembly"), "fixed_board", "the shared assembly board itself (fixed)"),
    (("supply_board",), "fixed_supply_board", "a loaded-skewer supply board (fixed)"),
    (("dish",), "fixed_dish", "an ingredient dish (fixed)"),
    (("ingredient_mat",), "fixed_mat", "an ingredient mat lying on the worktop (fixed)"),
    (("wall", "floor"), "fixed_room", "a kitchen wall or the floor (fixed)"),
)
ROLE_FAMILY = dict(robot="robot", partner="robot", fixture="fixed", worktop="fixed", counter="fixed",
                   table="fixed", heater="fixed", material="material", item="material", object="material",
                   ingredient="material", human="own_body", self="own_body", own="own_body",
                   heat_apparatus="fixed", fixed_heater="fixed", movable="material")
NON_GEOMETRIC = (
    ("kept your way blocked", "partner_blocked_give_up",
     "your partner's body stayed in the way of this motion for the whole wait limit, so the job was given up; "
     "it is offered again once the way is clear"),
    ("support_invalidated", "support_changed",
     "the receiving layer under your destination changed or moved, so the placement no longer had valid support"),
    ("time_budget", "recovery_time_exhausted", "the skill's bounded correction time ran out before it could finish"),
    ("incompatible_held_payload", "held_payload_mismatch", "you were holding something the skill did not expect"),
    ("did not reach the task goal", "effect_not_reached",
     "the motion ended but the placement goal was not reached"),
)


@dataclass(frozen=True)
class RetryPolicy:
    unchanged_retry_limit_movable: int
    unchanged_retry_limit_fixed: int
    clear_displacement_m: float
    near_destination_m: float
    motion_window_s: float
    motion_sample_s: float
    moving_displacement_m: float
    conditional_wait_hard_cap_s: float | None
    conditional_wait_min_s: float
    conditional_wait_motion_s: float
    conditional_wait_robot_cycles: float
    conditional_wait_cycles_with_alternatives: float
    conditional_wait_latency_samples: float
    robot_hand_near_material_m: float


def conditional_wait_limit(policy, *, replan_s, latencies=(), latency_charged=False, alternatives=False):
    """Observation-based upper bound of one conditional wait on a Robot blocker (sim seconds).

    Robot response time = its replan interval plus, when inference is charged to the
    world clock (latency-aware), the median of its recently measured decision latencies.
    The Human waits for about `cycles` Robot responses plus one hand move; with other
    offered work it waits fewer cycles and then decides again (and returns when the
    spot clears). Floored at min; an optional hard cap (default off) bounds it. Elapsed time alone never re-offers a command.
    """
    samples = [float(x) for x in latencies if type(x) in (int, float) and isfinite(x) and x >= 0]
    samples = samples[-max(1, int(policy.conditional_wait_latency_samples)):]
    median = sorted(samples)[len(samples) // 2] if samples else None
    latency = median if latency_charged and median is not None else 0.
    cycles = policy.conditional_wait_cycles_with_alternatives if alternatives else policy.conditional_wait_robot_cycles
    raw = policy.conditional_wait_motion_s + cycles * (float(replan_s) + latency)
    bound = max(raw, policy.conditional_wait_min_s)
    cap = policy.conditional_wait_hard_cap_s
    if cap is not None:
        bound = min(bound, cap)
    return dict(max_s=round(bound, 3), basis=dict(
        robot_replan_s=float(replan_s), latency_charged=bool(latency_charged),
        measured_robot_latency_s=None if median is None else round(median, 3), latency_samples=len(samples),
        robot_cycles=cycles, hand_move_s=policy.conditional_wait_motion_s, other_work_offered=bool(alternatives),
        unclamped_s=round(raw, 3), floor_s=policy.conditional_wait_min_s, hard_cap_s=cap))


def load_retry_policy(path):
    """Explicit numeric limits; every key is required and finite (comments hold the basis)."""
    import yaml

    path = Path(path)
    content = path.read_bytes()
    data = yaml.safe_load(content.decode()) or {}
    names = {f.name for f in fields(RetryPolicy)}
    if data.get("version") != 1 or set(data) - names - {"version"} or names - set(data):
        raise ValueError(f"invalid Human retry policy {path}: requires version 1 and exactly {sorted(names)}")
    values = {}
    for name in names:
        value = data[name]
        if name == "conditional_wait_hard_cap_s" and value is None:
            values[name] = None
            continue
        if name.startswith("unchanged_retry_limit"):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        elif type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        values[name] = value if name.startswith("unchanged_retry_limit") else float(value)
    if values["motion_sample_s"] > values["motion_window_s"]:
        raise ValueError("motion_sample_s cannot exceed motion_window_s")
    return RetryPolicy(**values), hashlib.sha256(content).hexdigest()


def _noun(name):
    text = str(name or "")
    for noun in ("chocolate", "cracker", "marshmallow", "skewer"):
        if noun in text:
            return noun
    return "item"


class GeomCatalog:
    """Public identity of a collision geom from the native model's body tree and names."""

    def __init__(self, model, manipulable_roots):
        from cooke.human.contact_rules import _geometry_roles

        self.model = model
        _, self.actor = _geometry_roles(model)
        roots = {int(body): name for name, body in manipulable_roots.items()}
        self.owner = {}
        for body in range(model.nbody):
            node = body
            while node and node not in roots:
                node = int(model.body_parentid[node])
            if node in roots:
                self.owner[body] = roots[node]
        self.robot_geoms = [g for g in range(model.ngeom)
                            if self.identity(g)["family"] == "robot"]

    def identity(self, geom):
        model = self.model
        if not 0 <= int(geom) < model.ngeom:
            return dict(family="unknown", cause="unidentified", label="an unidentified object", movable=None)
        geom = int(geom)
        body = int(model.geom_bodyid[geom])
        names = [(model.body(body).name or "").lower(), (model.geom(geom).name or "").lower()]
        if self.actor[geom]:
            node = body
            while node:
                if (model.body(node).name or "").startswith(ROBOT_BODY_PREFIXES):
                    break
                node = int(model.body_parentid[node])
            if node:
                arm = re.match(r"(?:yam|panda)_(left|right)(?:_|$)", model.body(node).name or "")
                side = arm.group(1) if arm else None
                part = "hand" if any(t in names[0] + " " + names[1] for t in HAND_TOKENS) else "arm"
                own = f"the robot's own {side}" if side else "the robot's"
                view = ("; on your right as you face the robot" if side == "left" else
                        "; on your left as you face the robot" if side == "right" else "")
                label = f"{own} {part} ({'its gripper/fingers' if part == 'hand' else 'its arm links'}{view})"
                return dict(family="robot", cause=f"robot_{side or 'unknown'}_{part}", label=label, movable=True,
                            side=side, part=part)
            return dict(family="own_body", cause="own_body", label="your own arm or body", movable=None)
        if body in self.owner:
            name = self.owner[body]
            return dict(family="material", cause="other_material", item=name, movable=True,
                        label=f"another {_noun(name)} ({name})")
        text = " ".join(names)
        for tokens, cause, label in FIXTURE_KINDS:
            if any(token in text for token in tokens):
                if cause == "fixed_supply_board" and "human" in text:
                    label = "your loaded-skewer supply board (fixed)"
                return dict(family="fixed", cause=cause, label=label, movable=False)
        return dict(family="fixed", cause="fixed_fixture", label="a fixed kitchen fixture", movable=False)


def _blocker_evidence(result):
    """Structured fields first; then '@geom:N' in reason text; then the latest recovery blockers."""
    role = result.get("blocker_role")
    geoms, names = [], []

    def take(value, allow_names=True):
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, (list, tuple, set)):
            for entry in value:
                take(entry, allow_names)
        elif isinstance(value, (int, np.integer)):
            geoms.append(int(value))
        elif isinstance(value, str):
            found = GEOM_REF.findall(value)
            if found:
                geoms.extend(int(x) for x in found)
            elif value.isdigit():
                geoms.append(int(value))
            elif allow_names:
                names.append(value)

    take(result.get("blocker_geom"))
    take(result.get("blocker_geoms"))
    source = "structured" if geoms or role else None
    if not geoms and not names:
        for key in ("motion_error", "result", "reason"):
            value = result.get(key)
            if isinstance(value, str):
                geoms.extend(int(x) for x in GEOM_REF.findall(value))
        if not geoms:
            for event in reversed(result.get("recovery_events") or ()):
                if not isinstance(event, dict):
                    continue
                rows = event.get("blockers") or ()
                rows = rows if isinstance(rows, (list, tuple)) else [rows]
                plain = [row for row in rows if not isinstance(row, dict)]
                described = [row.get("geom") if row.get("geom") is not None else row.get("owner")
                             for row in rows if isinstance(row, dict)]
                if plain or any(v is not None for v in described) or event.get("blocker_geom") is not None:
                    role = role or event.get("blocker_role")
                    take(plain)
                    take([v for v in described if v is not None])
                    if not geoms and not names:
                        take(event.get("blocker_geom"))
                    break
        if geoms or names:
            source = source or "reason_text"
    unique = lambda values: list(dict.fromkeys(values))
    return role, unique(geoms), unique(names), source


def classify_failure(result, *, task, item, catalog=None, plate=None, destination=None,
                     destination_xy=None, geom_xpos=None, near_destination_m=None, known_items=(),
                     source_xy=None, source_label=None, holding_item=False, reported_stage=None):
    """Public cause category for one failed Human atomic; internal ids stay out of the text.

    reported_stage: the skill's obstruction stage (pickup/carry/descent/release) when known.
    """
    role, geoms, names, source = _blocker_evidence(result)
    identities = [catalog.identity(g) for g in geoms] if catalog is not None else []
    for name in names:
        if name in known_items and name != item:
            identities.append(dict(family="material", cause="other_material", item=name, movable=True,
                                   label=f"another {_noun(name)} ({name})"))
    family = ROLE_FAMILY.get(str(role).lower()) if role else None
    if family:
        matching = [row for row in identities if row["family"] == family]
        identities = matching or [dict(family=family, cause=f"{family}_reported", movable=family in ("robot", "material"),
                                       label=dict(robot="the robot's arm or hand", fixed="a fixed fixture",
                                                  material="another ingredient or skewer",
                                                  own_body="your own arm or body")[family])]
    elif role:
        identities = identities or [dict(family="other", cause="other_reported", movable=None,
                                         label="an obstacle the skill did not identify publicly")]
    rank = dict(robot=0, material=1, own_body=2, fixed=3, other=4, unknown=5)
    primary = min(identities, key=lambda row: rank.get(row["family"], 9)) if identities else None
    reason_text = " ".join(str(result.get(key) or "") for key in ("motion_error", "result", "reason"))
    noun = _noun(item)
    where = f" ({destination})" if destination else ""
    failure = dict(task=task, item=item, plate=plate, destination=destination, blocker_role=role,
                   blocker_geoms=geoms, blocker_names=[row["item"] for row in identities if row.get("item")],
                   evidence_source=source or "none", native_reason=reason_text.strip() or None)
    if primary is not None:
        failure.update(family=primary["family"], cause=primary["cause"], movable=primary.get("movable"),
                       blocker_label=primary["label"], robot_side=primary.get("side"), robot_part=primary.get("part"))
        if primary["family"] == "robot":
            spots = [geom_xpos[g] for g in geoms if geom_xpos is not None and catalog is not None
                     and catalog.identity(g)["family"] == "robot"]

            def gap(xy):
                if not spots or xy is None:
                    return None
                return min(float(np.linalg.norm(np.asarray(p[:2], float) - np.asarray(xy[:2], float))) for p in spots)

            dest_gap, source_gap = gap(destination_xy), gap(source_xy)
            near = None
            if dest_gap is not None and near_destination_m is not None:
                near = dest_gap <= near_destination_m
            stage = None
            if not holding_item and source_gap is not None and (dest_gap is None or source_gap < dest_gap):
                stage = "pickup"
            elif dest_gap is not None and (source_gap is None or dest_gap <= source_gap):
                stage = "place"
            if stage is None and reported_stage == "pickup" and not holding_item:
                stage = "pickup"
            elif stage is None and reported_stage in ("carry", "descent", "release"):
                stage = "place" if near else "carry"
            failure.update(robot_at_destination=near if stage != "pickup" else False, stage=stage,
                           robot_gap_to_destination_m=None if dest_gap is None else round(dest_gap, 3),
                           robot_gap_to_item_m=None if source_gap is None else round(source_gap, 3),
                           reported_stage=reported_stage)
            hand = (f"the robot's {primary['side']} {primary.get('part') or 'hand'}" if primary.get("side")
                    else "the robot's hand or arm")
            if stage == "pickup":
                spot = f" ({source_label})" if source_label else ""
                position = f"is right next to the {noun} you were picking up{spot}, not at your destination"
                failure["robot_location"] = f"next to the {noun} being picked up" + spot
                failure["robot_where"] = f"{hand} is next to the {noun} you are picking up" + spot
            elif stage == "carry" and not near:
                position = f"is in your way while you carry the {noun}{where}"
                failure["robot_location"] = "in your way while you carry the item" + where
                failure["robot_where"] = f"{hand} is in your way while you carry the {noun}" + where
            elif near:
                position = f"is at your destination{where}"
                failure["robot_location"] = "at your destination" + where
                failure["robot_where"] = f"{hand} is at the spot where you are placing the {noun}" + where
            elif near is False:
                position = f"is in the path to your destination{where}"
                failure["robot_location"] = "in the path to your destination" + where
                failure["robot_where"] = f"{hand} is in the path to your destination" + where
            else:
                position = "is in the way of this motion"
                failure["robot_location"] = "in the way of this motion"
                failure["robot_where"] = f"{hand} is in the way of this motion"
            failure["text"] = (f"{task} stopped: {primary['label']} {position}. "
                               "The robot can move it; this is not a fixed obstacle.")
        elif primary["family"] == "fixed":
            failure["text"] = (f"{task} stopped: the planned path of the {noun} would run into {primary['label']}. "
                               "It is a static fixture, not the robot, and it will not move by itself.")
        elif primary["family"] == "material":
            failure["text"] = f"{task} stopped: {primary['label']} is in the way of this motion{where}."
        else:
            failure["text"] = f"{task} stopped: {primary['label']} is in the way of this motion."
        return failure
    for token, cause, text in NON_GEOMETRIC:
        if token in reason_text:
            break
    else:
        cause, text = "unidentified", "the skill stopped without an identified obstacle"
    failure.update(family="non_geometric", cause=cause, movable=None, blocker_label=None,
                   text=f"{task} stopped: {text}{where}.")
    if cause == "effect_not_reached":
        missing = ((result.get("task_evaluation") or {}).get("missing") or [])
        failure["missing_conditions"] = [row[0] if isinstance(row, (list, tuple)) and row else row for row in missing]
    return failure


def failure_signature(failure):
    return (failure["task"], failure["item"], failure["cause"], failure.get("blocker_label"))


class GeomMotion:
    """Bounded recent geom positions; answers whether a blocker moved within the window."""

    def __init__(self, window_s, sample_s):
        self.window_s, self.sample_s, self.samples = float(window_s), float(sample_s), deque()

    def sample(self, now, xpos):
        if self.samples and now - self.samples[-1][0] < self.sample_s - 1e-9:
            return
        self.samples.append((float(now), np.array(xpos, dtype=float, copy=True)))
        while self.samples and now - self.samples[0][0] > self.window_s + 1e-9:
            self.samples.popleft()

    def displacement(self, geoms, xpos):
        geoms = [int(g) for g in geoms]
        if not geoms or not self.samples or xpos is None:
            return None
        now = np.asarray(xpos, float)[geoms]
        return max(float(np.max(np.linalg.norm(old[geoms] - now, axis=1))) for _, old in self.samples)


def _max_shift(before, point):
    shifts = []
    for key, old in before.items():
        new = point(key)
        if old is not None and new is not None:
            shifts.append(float(np.max(np.linalg.norm(np.atleast_2d(np.asarray(new, float))
                                                      - np.atleast_2d(np.asarray(old, float)), axis=1))))
    return max(shifts) if shifts else None


class HumanRetryGuard:
    """Same-signature failure memory. Never starts, cancels or alters motion.

    A record blocks the identical (task, item) offer when more than the
    family's unchanged_retry_limit_* consecutive same-signature failures occurred and no
    relevant witness changed: held items, offered destination, blocker or item
    position, or (for failures without an identified blocker) the robot pose.

    Robot-caused failures (in an H+R run at sim 51.8-52.6 s the robot hand
    moved 3 cm but still blocked, and the Human retried every 0.2 s): a blocker
    displacement of clear_displacement_m is only the trigger to re-check. With a
    ``path_probe`` installed, the change counts only when a dry run of the same
    binding's nominal obstruction check finds no Robot geom in the path any more.
    Without a probe, or when the probe cannot answer, the displacement rule stays
    (recorded as basis=displacement_fallback). Elapsed time is never a change.
    """

    PATH_CLEAR = "the robot's hand/arm is no longer in this command's path (path re-checked)"

    def __init__(self, policy, source=None, path_probe=None, emit=None):
        self.policy, self.source = policy, source or {}
        self.records, self.last, self.log = {}, None, []
        self.path_probe, self.emit, self.path_log = path_probe, emit, []

    def record_failure(self, failure, witness):
        key, signature = (failure["task"], failure["item"]), failure_signature(failure)
        old = self.records.get(key)
        same = old is not None and old["signature"] == signature
        record = dict(key=key, signature=signature, count=old["count"] + 1 if same else 1,
                      first_t=old["first_t"] if same else witness["t"], failure=failure, witness=witness)
        self.records[key], self.last = record, record
        self.log.append(dict(t=witness["t"], task=key[0], item=key[1], cause=failure["cause"],
                             blocker=failure.get("blocker_label"), consecutive=record["count"],
                             evidence_source=failure["evidence_source"]))
        return record

    def record_success(self, task, item):
        for key in [key for key in self.records if key[1] == item or key == (task, item)]:
            del self.records[key]
        if self.last is not None and self.last["key"] not in self.records:
            self.last = None

    def changes(self, record, *, holding, plate, point):
        p, witness, failure = self.policy, record["witness"], record["failure"]
        out = []
        if tuple(holding) != tuple(witness["holding"]):
            out.append("your held items changed")
        if plate is not None and witness.get("plate") is not None and plate != witness["plate"]:
            out.append("a different destination is offered")
        moved = _max_shift(witness["blocker_points"], point)
        if failure["family"] == "robot" and self.path_probe is not None:
            if self.path_check(record, moved)["clear"]:
                out.append(self.PATH_CLEAR)
        elif moved is not None and moved >= p.clear_displacement_m:
            out.append(dict(robot="the robot's blocking hand/arm moved away from where it blocked you",
                            material="the blocking item moved").get(failure["family"], "the blocking object moved"))
        item_moved = _max_shift(witness["item_point"], point)
        if item_moved is not None and item_moved >= p.clear_displacement_m:
            out.append(f"the {_noun(failure['item'])} moved")
        if failure["family"] in ("non_geometric", "other", "own_body"):
            robot = _max_shift(witness["robot_points"], point)
            if robot is not None and robot >= p.clear_displacement_m:
                out.append("the robot moved")
        return out

    def path_check(self, record, moved):
        """Robot-caused failure: is the identical command's path clear of every Robot geom now?

        The probe runs only after the recorded blocker moved clear_displacement_m
        (cheap necessary condition); an unmoved blocker still blocks. The latest
        verdict is kept on the record and every change of verdict is emitted.
        """
        p = self.policy
        shift = None if moved is None else round(float(moved), 4)
        if moved is None or moved < p.clear_displacement_m:
            verdict = dict(clear=False, basis="blocker_not_moved", blocker_shift_m=shift,
                           trigger_m=p.clear_displacement_m)
        else:
            try:
                probed = self.path_probe(record)
                error = None
            except Exception as exc:
                probed, error = None, type(exc).__name__ + ": " + str(exc)
            if probed is None or probed.get("clear") is None:
                verdict = dict(clear=True, basis="displacement_fallback", blocker_shift_m=shift,
                               trigger_m=p.clear_displacement_m,
                               probe_unavailable=error or (probed or {}).get("reason") or "no path check for this task")
            else:
                verdict = dict(deepcopy(probed), clear=bool(probed["clear"]), basis="path_dry_run",
                               blocker_shift_m=shift, trigger_m=p.clear_displacement_m)
        previous = record.get("path_check")
        record["path_check"] = verdict
        signature = lambda row: None if row is None else (row["clear"], row["basis"], tuple(row.get("robot_blockers") or ()))
        if signature(previous) != signature(verdict):
            row = dict(task=record["key"][0], item=record["key"][1], consecutive=record["count"], **verdict)
            self.path_log.append(row)
            if self.emit is not None:
                self.emit(row)
        return verdict

    def still_blocked(self, record):
        """Latest verdict says a Robot geom still blocks this command (None when never checked)."""
        check = record.get("path_check")
        return None if check is None else not check["clear"]

    def limit(self, failure):
        """Movable blockers wait on a stated condition; fixed/unidentified causes may retry once (skill assistance)."""
        return (self.policy.unchanged_retry_limit_movable if failure["family"] in ("robot", "material")
                else self.policy.unchanged_retry_limit_fixed)

    def blocker_shift(self, record, point):
        return _max_shift(record["witness"]["blocker_points"], point)

    def check(self, task, item, *, holding, plate, point):
        record = self.records.get((task, item))
        if record is None:
            return None
        changed = self.changes(record, holding=holding, plate=plate, point=point)
        failure = record["failure"]
        blocked = record["count"] > self.limit(failure) and not changed
        verdict = dict(blocked=blocked, consecutive_failures=record["count"], cause=failure["cause"],
                       changes_since_failure=changed)
        if blocked:
            verdict["reason"] = (f"not offered now: it failed {record['count']} time(s) in a row for the same cause "
                                 f"({failure.get('blocker_label') or failure['cause'].replace('_', ' ')}) and nothing "
                                 f"relevant has changed since; it is offered again when {self.reopen_condition(failure)}")
        return verdict

    def reopen_condition(self, failure):
        cm = round(self.policy.clear_displacement_m * 100)
        robot = (f"a re-check of this command's path finds the robot's hand/arm out of it (re-checked whenever it "
                 f"moves about {cm} cm or more), or your held items change" if self.path_probe is not None else
                 f"the robot's blocking hand/arm moves about {cm} cm or more from that spot, or your held items change")
        return dict(
            robot=robot,
            material=f"that item moves about {cm} cm or more, or your held items change",
            fixed="your held items or the offered destination change (for example after parking and taking it "
                  "again); the fixture itself never moves",
        ).get(failure["family"], "your held items, the item, the destination or the robot's position change")

    def active(self, holding, offered):
        record = self.last
        if record is None or self.records.get(record["key"]) is not record:
            return None
        task, item = record["key"]
        return record if item in holding or task in offered else None

    def summary(self):
        return dict(policy=asdict(self.policy), source=self.source, failures=self.log[-400:],
                    failures_total=len(self.log), path_checks=self.path_log[-400:],
                    path_checks_total=len(self.path_log), path_probe=self.path_probe is not None)


def failure_feedback(record, *, now, changes, obstacle_shift_m, offered_now, blocked_reason, robot_moving_now,
                     blocker_moving_recently,
                     available, dialogue_enabled, policy, conditional_wait=None, woken_by=None, offered_items=None,
                     wait_bound=None, still_blocked=None):
    """Human-model view of the latest unresolved failure; no internal geom ids or slot numbers.

    still_blocked: set when the robot's motion ended while its hand/arm still
    blocks this command (dict with ``t``); the view says so and, with
    communication ON, offers asking the robot again.
    """
    failure, witness = record["failure"], record["witness"]
    movable = failure["family"] in ("robot", "material")
    view = dict(
        task=failure["task"], item=failure["item"], what_happened=failure["text"],
        cause_category=failure["cause"],
        obstacle=failure.get("blocker_label"),
        obstacle_can_move=bool(failure.get("movable")) if failure.get("movable") is not None else None,
        destination=failure.get("destination"),
        failed_at_sim_time_s=round(float(witness["t"]), 3), seconds_since_failure=round(float(now - witness["t"]), 3),
        same_cause_consecutive_failures=record["count"],
        robot_moving_now=robot_moving_now,
        obstacle_moving_recently=blocker_moving_recently if movable else (False if failure["family"] == "fixed" else None),
        obstacle_moved_since_failure=((obstacle_shift_m is not None and obstacle_shift_m >= policy.clear_displacement_m)
                                      if movable else (False if failure["family"] == "fixed" else None)),
        changes_since_failure=list(changes),
        same_command_offered_now=bool(offered_now),
    )
    check = record.get("path_check") if failure["family"] == "robot" else None
    if check is not None:
        view["path_clear_now"] = bool(check["clear"])
        view["path_check_basis"] = dict(
            path_dry_run="the same command's path was re-checked against the robot's current pose",
            blocker_not_moved="the robot's blocking hand/arm has not moved off that spot",
            displacement_fallback="no path re-check for this task; the blocker moved off that spot",
        ).get(check["basis"], check["basis"])
    if still_blocked:
        view["still_blocked"] = ("the robot's motion ended but its hand/arm is still in this command's path "
                                 f"(checked at sim {float(still_blocked['t']):.2f} s)")
    if failure.get("missing_conditions"):
        view["missing_conditions"] = failure["missing_conditions"]
    if blocked_reason:
        view["same_command_blocked_reason"] = blocked_reason
    held = [task for task in ("ParkHeldMaterial", "ParkHeldSkewer") if task in available and not available[task]]
    others = [task for task, why in available.items() if not why and task not in held
              and task not in ("wait", "continue", "inspect", "Wait", "Continue", "Inspect")]
    options = []
    if others:
        items = offered_items or {}
        options.append("start another offered task: " + ", ".join(
            f"{task} ({items[task]})" if items.get(task) else task for task in others))
    if held:
        options.append("set the held item down temporarily with " + " or ".join(held))
    bound = (wait_bound or {}).get("max_s", getattr(policy, "conditional_wait_hard_cap_s", None) or 6.)
    if failure.get("stage"):
        view["stage"] = failure["stage"]
    if failure.get("robot_location"):
        view["robot_location"] = failure["robot_location"]
    if failure.get("robot_where"):
        view["robot_where"] = failure["robot_where"]
    if failure["family"] == "robot":
        if dialogue_enabled:
            options.append(("it stopped moving but still blocks you: ask the robot again (partner_message) to move its "
                            "hand/arm away from where it actually is: " if still_blocked else
                            "ask the robot (partner_message) to move its hand/arm away from where it actually is: ")
                           + (failure.get("robot_where") or failure.get("robot_location") or "in the way of this motion"))
        if record["count"] >= 2 and not others:
            options.append("the same spot stays blocked: set the held item down when that is offered, and the "
                           "command is offered again as soon as the destination or the blocker changes")
        options.append(f"command wait: you are woken as soon as that hand/arm of the robot moves away or the robot's current "
                       f"motion ends, at most {bound:g} s; then decide again"
                       + ("; other offered work comes first" if others else ""))
    elif failure["family"] == "fixed":
        options.append("waiting does not change a fixed obstacle")
        options.append("the robot cannot move a fixed fixture; choose other offered work or set the held item down")
    elif dialogue_enabled and failure["family"] == "material":
        options.append("tell the robot about the problem if you need its help")
    view["options_now"] = options
    if failure["family"] == "robot":
        view["conditional_wait"] = dict(
            how="choose command.type=wait", max_s=bound,
            bound_basis=(wait_bound or {}).get("basis", "configured upper bound"),
            wakes_when=["that hand/arm of the robot moves away from the blocking spot", "the robot's current motion ends",
                        "your held items change"] + (["a partner message arrives"] if dialogue_enabled else []),
            active=conditional_wait is not None)
    if woken_by:
        view["woken_by"] = woken_by
    return view
