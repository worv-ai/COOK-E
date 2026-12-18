"""Opt-in typed Human speech, rendered only after actual command admission.

This checks a bounded public language, not arbitrary natural-language truth.
No model transport is created here; C explicitly supplies its metered transport.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import re

from .human_coordination import digest
from .human_prompt import limit_schema


ACTS = ("answer", "correct", "ask", "help_request", "plan", "progress", "outcome")
KINDS = ("thermal", "plan", "progress", "outcome", "defect", "availability", "request", "cannot", "move_request")
SCENE_FREE_KINDS = ("request", "cannot", "move_request")


def _scene_free(claim, receipt):
    from .human_requests import cannot_text, decline_text

    if claim["kind"] == "request":
        return decline_text(claim, receipt)
    if claim["kind"] == "cannot":
        return cannot_text(claim, receipt)
    evidence = (receipt or {}).get("move_request")
    if not evidence:
        return None, "move request without a measured robot blocker"
    return evidence["text"], None
TASK_ACTIONS = {
    "TakeLoadedSkewer": ("take", "from the supply"),
    "PlaceOnRack": ("place", "under the heater"),
    "RemoveFromRack": ("retrieve", "from the heat"),
    "PlaceBottomCracker": ("place", "as a cracker base"),
    "PlaceChocolate": ("place", "as the chocolate layer"),
    "AssembleSkewer": ("assemble", "on the prepared base"),
    "PlaceTopCracker": ("place", "as the top cracker"),
    "DiscardSkewer": ("discard", ""),
    "ParkHeldSkewer": ("place safely on a support", ""),
    "ParkHeldMaterial": ("place safely on a support", ""),
    "RecoverReleasedSkewer": ("recover", "for further work"),
    "TakeOffSmoresLayer": ("remove", "from the assembly"),
}
PRIVATE = re.compile(r"\d|[_{}<>]|\b(?:dose|cooked_ready|task_satisfied|motion_ok|"
                     r"rack(?!s?\b)\w*|slot\w*|rod\w*|fixture\w*|RemoveFromRack|ParkHeldSkewer|"
                     r"AssembleSkewer|scene_token|yaw|coordinates?)\b", re.I)
UNSAFE_PROSE = re.compile(
    r"\b(?:done|finished|parked|placed|fixed|corrected|ready|cooked|raw|brown\w*|"
    r"underdone|fallen|held|holding|moving|retrieving|starting|stopped|blocked|"
    r"will|shall|i am|i'm|i have|i've|already|now|left|right|nearest|behind|"
    r"hot|cold|safe|unsafe|tilted|upright|flat|seconds?|minutes?|degrees?)\b", re.I)


def _object(properties, nullable=False):
    return dict(type=["object", "null"] if nullable else "object", properties=properties,
                required=list(properties), additionalProperties=False)


CLAIM_SCHEMA = _object(dict(id=dict(type="string"), kind=dict(type="string", enum=list(KINDS)),
                            ref=dict(type="string"), value=dict(type="string"),
                            event_id=dict(type=["string", "null"])))
DRAFT_SCHEMA = _object(dict(
    act=dict(type="string", enum=list(ACTS)),
    references=dict(type="array", items=dict(type="string")),
    claims=dict(type="array", items=CLAIM_SCHEMA),
    depends_on_command=dict(type="boolean"),
    requires_event_ids=dict(type="array", items=dict(type="string")),
    fragments=dict(type="array", items=_object(dict(
        kind=dict(type="string", enum=["text", "reference", "claim", "quantity"]),
        value=dict(type="string")))),
), nullable=True)


def _check(value, schema, path="speech"):
    """Strict subset of JSON Schema used above, including closed repair objects."""
    types = schema["type"]
    types = types if isinstance(types, list) else [types]
    matches = dict(null=value is None, object=isinstance(value, dict),
                   array=isinstance(value, list), string=isinstance(value, str),
                   boolean=type(value) is bool)
    if not any(matches.get(kind, False) for kind in types):
        raise ValueError(f"{path}: wrong type")
    if value is None:
        return
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: unknown enum")
    if isinstance(value, dict):
        if set(value) != set(schema["required"]):
            raise ValueError(f"{path}: missing or extra fields")
        for key, child in value.items():
            _check(child, schema["properties"][key], path + "." + key)
    if isinstance(value, list):
        for child in value:
            _check(child, schema["items"], path + "[]")


@dataclass(frozen=True)
class ContractView:
    schema: dict
    private_context: dict
    snapshot_id: str


class HumanResponseContract:
    """Injected into QwenHuman; speech errors never invalidate valid commands."""

    def prepare(self, observation, base_schema):
        snapshot = observation.get("human_coordination")
        if not isinstance(snapshot, dict) or not snapshot.get("snapshot_id"):
            raise ValueError("grounded profile requires fresh human_coordination observation")
        schema = limit_schema(deepcopy(base_schema))
        schema["properties"]["partner_message"] = deepcopy(DRAFT_SCHEMA)
        return ContractView(schema, dict(snapshot_id=snapshot["snapshot_id"],
            snapshot_source="CURRENT OBSERVATION.human_coordination", instructions=(
            "partner_message is a typed speech draft or null. Use current references and typed claims for "
            "every fact/action/outcome. Thermal claim.value must be current; rendering corrects it from the measured facts. "
            "text fragments contain only connectors or questions, no facts, actions, IDs or numbers. "
            "Render an action with a claim fragment whose value is its claim id; that claim uses the "
            "current item reference, the exact skill id as value, and event_id null. A claim in the claims "
            "list does not authorize declarative text fragments. Ordinary public words such as rack are allowed. "
            "quantity uses one/two/three/four only. Independent help/thermal answers need no command promise. "
            "Use null for routine narration. Speech review occurs after the actual guard; it cannot change command."
            + (" To explain why you cannot do a blocked task, use a claim kind cannot, ref the task id from "
            "human_engine.blocked_tasks, value one of hands_full/no_target/blocked_by_robot/fixed_obstacle/busy/"
            "not_available that matches its reason, event_id null, rendered by a claim fragment. Ask the robot "
            "to move only when failure_feedback shows the robot's hand/arm blocked you: claim kind move_request, "
            "ref robot, value move. A draft that cannot be grounded is withheld, not replaced."
               if getattr(self, "dialogue_enabled", True) else "")
            + (" To decline an open partner request, use a claim kind request, ref its partner_requests id, "
               "value one of its decline_codes, event_id null, rendered by a claim fragment; it needs no "
               "references entry." if observation.get("partner_requests") else ""))),
            str(snapshot["snapshot_id"]))

    def split(self, raw_response, view):
        if not isinstance(raw_response, dict):
            raise ValueError("the answer must be a JSON object")
        result = deepcopy(raw_response)
        draft = result.get("partner_message")
        errors = []
        try:
            _check(draft, DRAFT_SCHEMA)
        except ValueError as exc:
            errors.append(str(exc))
        result["partner_message"] = None
        return result, deepcopy(draft), errors

    def validate_command(self, command, observation):
        current = observation.get("current_execution")
        if command.get("type") == "continue" and (current and current.get("resumable") is False or not (
                observation.get("running_skill") or current)):
            raise ValueError("continue requires an actual running/resumable execution; choose admitted work or wait")
        if command.get("type") != "start_task":
            return
        task = str(command.get("task_id", ""))
        if "ParkHeld" not in task:
            return
        offered = (observation.get("available_skill_definitions") or {}).get(task, {})
        binding = command.get("binding", offered.get("item"))
        options = (observation.get("human_coordination") or {}).get("held_chain_options", [])
        matching = [row for row in options if (row.get("task_id") == task or row.get("branch") == "park")
                    and (binding is None or row.get("binding", row.get("item")) == binding)]
        if any(row.get("retry_allowed") is False for row in matching):
            raise ValueError("unchanged failed Park fingerprint; new admitted plan or actual state change required")


@dataclass
class SpeechVerdict:
    draft: object
    snapshot: object
    receipt: dict
    events: list
    delivered_candidate: str | None
    reasons: list
    claim_ids: list
    event_ids: list
    repair_attempts: int = 0
    repair_record: dict = field(default_factory=dict)
    committed: bool = False
    event_bindings: list = field(default_factory=list)

    @property
    def command_digest(self):
        return digest(self.receipt)


class HumanSpeechController:
    def __init__(self):
        self.events = []
        self._committed_decisions = set()
        self._repaired_decisions = set()
        self._repair_records = {}

    def review(self, draft, fresh_snapshot, command_receipt, recovery_events=()):
        receipt = deepcopy(command_receipt)
        events = deepcopy(list(recovery_events))
        reasons, pieces, claims_used, event_ids = [], [], [], []
        verdict = SpeechVerdict(deepcopy(draft), fresh_snapshot, receipt, events, None,
                                reasons, claims_used, event_ids)
        decision = receipt.get("decision_id")
        verdict.repair_attempts = int(decision in self._repaired_decisions)
        verdict.repair_record = deepcopy(self._repair_records.get(decision, {}))
        try:
            _check(draft, DRAFT_SCHEMA)
        except ValueError as exc:
            reasons.append(str(exc))
            return verdict
        if draft is None:
            return verdict
        snap = fresh_snapshot
        if (receipt.get("scene_token") != snap.scene_token
                or receipt.get("generation") != snap.generation
                or not receipt.get("decision_id")):
            reasons.append("stale or unidentified actual command receipt")
            return verdict
        by_event = {row.get("event_id"): row for row in events if row.get("event_id")}
        required = draft["requires_event_ids"]
        if any(eid not in by_event for eid in required):
            reasons.append("missing required recovery event")
            return verdict
        claims = {row["id"]: deepcopy(row) for row in draft["claims"]}
        if len(claims) != len(draft["claims"]) or len(set(draft["references"])) != len(draft["references"]):
            reasons.append("duplicate claim or reference")
            return verdict
        actual_matches = bool(receipt.get("accepted") and receipt.get("actual_command") is not None
                              and receipt.get("requested_command") == receipt.get("actual_command"))
        for claim in claims.values():
            if (claim["event_id"] is not None or claim["kind"] not in ("plan", "progress", "outcome")
                    or claim["ref"] not in draft["references"] or claim["ref"] not in snap.aliases):
                continue
            candidates = []
            for event_id in by_event:
                candidate = dict(claim, event_id=event_id)
                text, _, _ = self._claim(candidate, snap.aliases[claim["ref"]], snap, receipt, by_event, actual_matches)
                if text:
                    candidates.append(event_id)
            selected = candidates[0] if len(candidates) == 1 else None
            verdict.event_bindings.append(dict(claim_id=claim["id"], original_event_id=None,
                                                bound_event_id=selected, candidates=candidates,
                                                basis="unique actual receipt/event/native validation"))
            if selected:
                claim["event_id"] = selected
        for fragment in draft["fragments"]:
            kind, value = fragment["kind"], fragment["value"]
            text = None
            if kind == "text":
                if draft["depends_on_command"] and not actual_matches:
                    reasons.append("dependent prose suppressed after command rejection/change")
                    continue
                if PRIVATE.search(value) or UNSAFE_PROSE.search(value) or len(value.split()) > 20:
                    reasons.append("untyped/private assertion in prose")
                    continue
                question = bool(re.search(r"^(?:please|could (?:you|I)|can (?:you|I)|would (?:you|I)|should (?:you|I)|"
                                          r"may I|which|where|what|how|why|is|are|do|does)\b",
                                          value.strip(), re.I))
                connector = value.strip().lower() in ("", ",", ";", ".", "?", "and", "but", "because", "please")
                if not question and not connector:
                    reasons.append("declarative prose requires a typed claim")
                    continue
                from .human_requests import MOVE_REQUEST
                if MOVE_REQUEST.search(value) and not receipt.get("move_request"):
                    reasons.append("move request without a measured robot blocker")
                    continue
                if value.strip() and draft["act"] in ("ask", "help_request") and not (
                        "?" in value or re.search(r"\b(?:please|could you|can you|would you|help)\b", value, re.I)):
                    reasons.append("untyped statement in question/request")
                    continue
                text = value
            elif kind == "quantity":
                if value in ("one", "two", "three", "four"):
                    text = value
                else:
                    reasons.append("quantity must use supported everyday count")
            elif kind == "reference":
                if value in draft["references"]:
                    text = snap.aliases.get(value)
                if text is None:
                    reasons.append("ambiguous or unresolved reference")
            elif kind == "claim":
                claim = claims.get(value)
                if claim is not None and claim["kind"] in SCENE_FREE_KINDS:
                    text, reason = _scene_free(claim, receipt)
                    if reason:
                        reasons.append(reason)
                    if text:
                        claims_used.append(claim["id"])
                        pieces.append(text)
                    continue
                if claim is None or claim["ref"] not in draft["references"]:
                    reasons.append("unbound claim")
                    continue
                alias = snap.aliases.get(claim["ref"])
                if alias is None:
                    reasons.append("ambiguous or unresolved claim reference")
                    continue
                text, reason, eid = self._claim(claim, alias, snap, receipt, by_event, actual_matches)
                if reason:
                    reasons.append(reason)
                if text:
                    claims_used.append(claim["id"])
                    if eid:
                        event_ids.append(eid)
            if text:
                pieces.append(text.strip())
        candidate = " ".join(pieces).strip()
        hard_errors = [r for r in reasons if not r.startswith(("dependent ", "command-dependent "))]
        if hard_errors:
            independent = []
            claims_used.clear()
            event_ids.clear()
            for claim in draft["claims"]:
                if (claim["kind"] == "thermal" and claim["ref"] in draft["references"]
                        and claim["ref"] in snap.aliases):
                    text = self._claim(claim, snap.aliases[claim["ref"]], snap, receipt, by_event, actual_matches)[0]
                    if text:
                        independent.append(text)
                        claims_used.append(claim["id"])
                elif claim["kind"] in SCENE_FREE_KINDS:
                    text = _scene_free(claim, receipt)[0]
                    if text:
                        independent.append(text)
                        claims_used.append(claim["id"])
            candidate = " ".join(independent)
            if not candidate and any("ambiguous or unresolved" in reason for reason in reasons):
                reasons.append("withheld unresolved own draft; no substitute question")
        if candidate and not PRIVATE.search(candidate):
            verdict.delivered_candidate = candidate
        elif candidate:
            reasons.append("public-output private token check failed")
        return verdict

    @staticmethod
    def _claim(claim, alias, snapshot, receipt, events, matches):
        kind, ref = claim["kind"], claim["ref"]
        if kind == "thermal":
            facts = snapshot.thermal.get(ref)
            if not isinstance(facts, dict):
                return None, "missing current thermal evidence", None
            if facts.get("fallen") or facts.get("unusable"):
                text = f"{alias} cannot be used"
            elif facts.get("cooked_ready") is True:
                text = f"{alias} is ready to take off the heat"
            elif facts.get("cooked_ready") is False:
                text = (f"{alias} has some colour but is still underdone"
                        if facts.get("stage") == "browning" else f"{alias} is still underdone")
            else:
                return None, "unknown current cooking state", None
            return text, None, None
        if kind == "availability":
            current = snapshot.facts.get("current_execution") or {}
            running_ref = receipt.get("running_item", (current.get("info") or {}).get("item"))
            if (claim["value"] == "busy" and receipt.get("currently_running") is True
                    and running_ref == ref):
                return f"I am busy working with {alias}", None, None
            if (claim["value"] == "cannot_now" and receipt.get("accepted") is False
                    and receipt.get("actual_command") is None and receipt.get("item") == ref
                    and receipt.get("rejection_reason")):
                return f"I cannot start the requested work with {alias} under the current conditions", None, None
            return None, "missing measured availability/rejection evidence", None
        event = events.get(claim["event_id"])
        identity = bool(event and event.get("item") == ref and str(event.get("actor")) == snapshot.actor_id
                     and event.get("attempt_id") is not None
                     and event.get("attempt_id") == receipt.get("attempt_id"))
        fresh = (event or {}).get("fresh_verification") or {}
        fresh_effect = bool(identity and kind == "outcome" and event.get("phase") == "effect_verified"
                            and fresh.get("current_scene_token") == snapshot.scene_token
                            and fresh.get("current_generation") == snapshot.generation
                            and fresh.get("source_event_id") == event.get("event_id")
                            and str(fresh.get("actor")) == snapshot.actor_id
                            and fresh.get("item") == ref and fresh.get("attempt_id") == receipt.get("attempt_id")
                            and fresh.get("task_satisfied") is True and fresh.get("history_preserved") is True)
        valid = identity and (event.get("scene_token") == snapshot.scene_token or fresh_effect)
        if kind in ("plan", "progress", "outcome"):
            if not matches or ref != receipt.get("item"):
                return None, "command-dependent claim suppressed after rejection/change or item mismatch", None
            phases = dict(plan=("plan_admitted",), progress=("started",), outcome=("effect_verified",))
            if not valid or event.get("phase") not in phases[kind]:
                return None, "missing matching current execution event", None
            if kind == "outcome":
                proof = event.get("verification") or {}
                if proof.get("task_satisfied") is not True or proof.get("history_preserved") is not True:
                    return None, "native effect/history verification required", None
                if event.get("scene_token") != snapshot.scene_token and not fresh_effect:
                    return None, "fresh native effect revalidation required", None
            correction = event.get("actual_correction")
            labels = {"park": "place safely on a support", "flatten": "lay flat", "clear_route": "move clear"}
            action = labels.get(correction)
            task = event.get("task", event.get("original_task"))
            receipt_task = receipt.get("task", (receipt.get("actual_command") or {}).get("task_id"))
            ordinary = (claim["value"] in TASK_ACTIONS and task == claim["value"] and receipt_task == task)
            if ordinary:
                verb, destination = TASK_ACTIONS[task]
                action = f"{verb} {alias} {destination}".strip()
                if kind == "progress" and receipt.get("currently_running") is not True:
                    return None, "ordinary progress requires current running execution", None
                if kind == "plan":
                    text = f"I plan to {action}"
                elif kind == "progress":
                    text = f"I am working to {action}"
                else:
                    if task.startswith("ParkHeld") and (proof.get("support_valid") is not True
                            or event.get("scene_token") != snapshot.scene_token and fresh.get("support_valid") is not True):
                        return None, "native ordinary Park support verification required", None
                    text = f"I have completed the work to {action}"
                return text, None, event["event_id"]
            if action is None or claim["value"] != correction:
                return None, "unknown or mismatched actual task/correction code", None
            if kind == "plan":
                text = f"I plan to {action} {alias}"
            elif kind == "progress":
                text = f"I am working to {action} {alias}"
            else:
                if correction == "park" and proof.get("support_valid") is not True:
                    return None, "native support verification required", None
                if correction == "park" and event.get("scene_token") != snapshot.scene_token and fresh.get("support_valid") is not True:
                    return None, "fresh native support revalidation required", None
                text = {"park": f"{alias} is safely supported", "flatten": f"{alias} is lying flat",
                        "clear_route": f"{alias} is clear of the work area"}[correction]
            return text, None, event["event_id"]
        if kind == "defect":
            obj = snapshot.objects.get(ref, {})
            defects = obj.get("defects", [])
            labels = {"not_flat": "is not lying flat", "route_interference": "is blocking the work area"}
            if claim["value"] in labels and claim["value"] in defects:
                return f"{alias} {labels[claim['value']]}", None, None
            return None, "unobserved defect", None
        return None, "unsupported claim", None

    def repair_speech(self, verdict, frozen_command_digest, repair_transport):
        if frozen_command_digest != verdict.command_digest:
            raise ValueError("physical command receipt changed before speech repair")
        decision = verdict.receipt.get("decision_id")
        if (verdict.committed or verdict.repair_attempts or decision in self._repaired_decisions
                or decision in self._committed_decisions or not decision):
            raise ValueError("at most one speech-only repair before commit")
        verdict.repair_attempts = 1
        self._repaired_decisions.add(decision)
        original_receipt = deepcopy(verdict.receipt)
        request = dict(response_schema=_object(dict(speech=deepcopy(DRAFT_SCHEMA))),
                       phase="speech_repair", frozen_command_digest=frozen_command_digest,
                       draft=deepcopy(verdict.draft), reasons=list(verdict.reasons),
                       snapshot=verdict.snapshot.to_dict(), actual_command_receipt=deepcopy(verdict.receipt),
                       instructions=("Keep questions and requests as text fragments. Never replace a question with "
                           "an action promise. Facts/actions require claim fragments, not declarative prose. "
                           "For the accepted ordinary action only, use a plan/progress claim whose ref is the "
                           "actual_command_receipt.item, value is actual_command_receipt.task, and event_id is null; "
                           "include that ref in references and render its claim id with a claim fragment. "
                           "Do not promise another task, expose internal IDs in text, or invent native success. "
                           "Use speech null when the intended statement cannot be grounded."))
        try:
            response = repair_transport(deepcopy(request))
        except Exception as exc:
            verdict.repair_record = dict(request=request, error=type(exc).__name__)
            self._repair_records[decision] = deepcopy(verdict.repair_record)
            verdict.receipt = original_receipt
            raise
        try:
            _check(response, request["response_schema"], "repair")
            if verdict.command_digest != frozen_command_digest:
                raise ValueError("physical command receipt changed during speech repair")
            result = self.review(response["speech"], verdict.snapshot, verdict.receipt, verdict.events)
            result.repair_attempts = 1
            result.repair_record = dict(request=request, response=deepcopy(response))
            self._repair_records[decision] = deepcopy(result.repair_record)
            return result
        except (ValueError, TypeError) as exc:
            verdict.repair_record = dict(request=request, error=type(exc).__name__)
            self._repair_records[decision] = deepcopy(verdict.repair_record)
            verdict.receipt = original_receipt
            verdict.reasons.append("speech repair failed: " + type(exc).__name__)
            return verdict

    def commit(self, verdict, comm_enabled):
        decision = verdict.receipt.get("decision_id")
        if verdict.committed or decision in self._committed_decisions or not decision:
            raise ValueError("speech commit requires a unique identified decision")
        verdict.committed = True
        self._committed_decisions.add(decision)
        text = verdict.delivered_candidate if comm_enabled else None
        event = dict(event_id=f"human-speech:{decision}", decision_id=decision,
                     draft=deepcopy(verdict.draft), claim_ids=list(verdict.claim_ids),
                     references=(verdict.draft or {}).get("references", []) if isinstance(verdict.draft, dict) else [],
                     snapshot_id=verdict.snapshot.snapshot_id, scene_token=verdict.snapshot.scene_token,
                     observed_gt=deepcopy(verdict.snapshot.thermal), command_receipt=deepcopy(verdict.receipt),
                     recovery_event_ids=list(verdict.event_ids), validation_reasons=list(verdict.reasons),
                     recovery_evidence=[deepcopy(e) for e in verdict.events if e.get("event_id") in verdict.event_ids],
                     event_bindings=deepcopy(verdict.event_bindings),
                     repair_attempts=verdict.repair_attempts, repair_record=deepcopy(verdict.repair_record),
                     delivered_text=text, delivered_sim_time=verdict.snapshot.captured_sim_time if text else None,
                     source=(("recovery_fact" if any(e.get("kind") == "human_recovery_motion"
                                                     and e.get("event_id") in verdict.event_ids for e in verdict.events)
                              else "rendered_fact") if verdict.claim_ids
                             or "rendered clarification for unresolved reference" in verdict.reasons else "model"),
                     comm_enabled=bool(comm_enabled))
        self.events.append(event)
        return dict(delivered_text=text, speech_event=event)
