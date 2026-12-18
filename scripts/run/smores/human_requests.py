"""Rule-based tracking of the Robot's requests to the Human (H+R, communication ON only).

No model call and no physics: incoming Robot lines are split into clauses, a
clause that asks the Human to act becomes a partner request, and each request
is linked to the Human skills that could serve it. Linking is re-evaluated
against the current scene at every Human decision (in latency-aware runs the
world has moved on since the Robot spoke), so a request whose target vanished
is closed as obsolete and its age is reported. The Human model makes the final
choice; this module only offers candidates and measured reasons.

Communication OFF: the tracker is disabled and produces no observation,
guidance or events (there are no Robot messages and the Human cannot speak).
The Robot side, completion predicates and skill admission are untouched.
"""

from copy import deepcopy
import re

ACTIVE = ("open", "answered")
CLOSED = ("done", "declined", "obsolete", "superseded")

INTENTS = {
    "transfer": dict(label="move a toasted marshmallow onto a chocolate base",
                     steps=("RemoveFromRack", "AssembleSkewer")),
    "toast": dict(label="put a marshmallow skewer under the heater", steps=("TakeLoadedSkewer", "PlaceOnRack")),
    "retrieve": dict(label="take a marshmallow off the heat", steps=("RemoveFromRack",)),
    "top_cracker": dict(label="put a top cracker on", steps=("PlaceTopCracker",)),
    "bottom_cracker": dict(label="place a cracker on the board", steps=("PlaceBottomCracker",)),
    "chocolate": dict(label="add a chocolate layer", steps=("PlaceChocolate",)),
    "discard": dict(label="discard a marshmallow", steps=("DiscardSkewer",)),
    "wait": dict(label="wait", steps=(), command="wait"),
    "heater_on": dict(label="switch the heater on", steps=(), unsupported="heater_always_on"),
    "move_away": dict(label="step out of the way", steps=(), unsupported="no_skill"),
    "unknown": dict(label="do that", steps=()),
}
HAND_FREE = {"TakeLoadedSkewer", "RemoveFromRack", "PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker",
             "TakeOffSmoresLayer", "RecoverReleasedSkewer"}

DECLINE_TEXT = {
    "heater_always_on": "The heater is always on, so there is nothing for me to switch on",
    "no_skill": "I cannot {label}; it is not one of my skills",
    "hands_full": "My hands are full, so I cannot {label} right now",
    "no_target": "I cannot find a usable item to {label} right now",
    "busy": "I am busy with my current work, so I cannot {label} yet",
    "not_available_now": "I cannot {label} under the current conditions",
}

_CUE = re.compile(r"\b(?:please|could you|can you|would you|will you|would you mind|feel free to|go ahead and|"
                  r"you can|you could|you may|make sure|be sure to|don'?t forget to|need you to)\b", re.I)
_VERBS = (r"place|put|move|take|start|toast|roast|remove|add|grab|pick|turn|switch|set|hand|give|assemble|"
          r"finish|discard|throw|retrieve|bring|transfer|wait|hold|stop|lift|load|cap|focus|step|back|pull|get")
_IMPERATIVE = re.compile(r"^(?:and\s+|then\s+|also\s+|now\s+|so\s+)?(?:" + _VERBS + r")\b", re.I)
_SELF_PLAN = re.compile(r"^(?:i|i'?ll|i'?m|i've|we|we'?ll|we'?re|my|thanks|thank you|great|nice|got it)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
_DASH = re.compile(r"\s*[—–]\s*|\s+-\s+")
_AND_VERB = re.compile(r",?\s+(?:and|then|or)\s+(?=(?:" + _VERBS + r"|keep)\b)", re.I)
_OWN_TAIL = re.compile(r"\s*,?\s*\b(?:while|and|as|since|so)\s+(?:i|i'?ll|i'?m|we|we'?ll)\b.*$", re.I)
_MONITOR = re.compile(r"\bkeep (?:an eye|watching|toasting the|roasting the|toasting those|roasting those)\b", re.I)

_MARSH_OBJ = re.compile(r"\b(?:marshmallows?|skewers?|it|that|this|one|ones)\b", re.I)
_BASE_DEST = re.compile(r"\b(?:on|onto|to|into|over)\s+(?:[\w'-]+\s+){0,5}?(?:chocolates?|board|crackers?|base|s'?mores?)\b", re.I)
_HEATER_ON = re.compile(r"\b(?:turn|switch)\w*\s+on\b|\b(?:turn|switch)\w*\s+(?:the\s+)?(?:heater|heat|hood|lamp)\s+on\b", re.I)
_MOVE_AWAY = re.compile(r"\bout of (?:my|the) way\b|\b(?:step|move|lean)\w*\s+(?:back|away|aside)\b|"
                        r"\bgive me (?:room|space)\b", re.I)
_TOP = re.compile(r"\btop cracker|\bcap (?:it|the|that)\b|\bfinish (?:the|that|it|a|this) s'?more", re.I)
_TOAST = re.compile(r"\b(?:start|begin|keep|focus on)\s+(?:\w+\s+)?(?:toasting|roasting)\b|\b(?:toast|roast)\s+"
                    r"(?:the|a|another|more|some|your)\b|\b(?:put|place|load|set|add)\s+(?:[\w'-]+\s+){0,4}?"
                    r"(?:skewers?|marshmallows?)\s+(?:under|on|onto|beneath|in)\s+(?:the\s+)?(?:heater|heat|hood)", re.I)
_RETRIEVE = re.compile(r"\b(?:take|remove|pull|lift|get|retrieve)\w*\b.*\b(?:off|out of|from)\s+(?:the\s+)?"
                       r"(?:heat|heater|hood|rack)\b|\bretrieve\b", re.I)
_CRACKER = re.compile(r"\b(?:place|put|set|add|lay|start|begin)\w*\s+(?:up\s+)?(?:[\w'-]+\s+){0,3}?crackers?\b", re.I)
_CHOC = re.compile(r"\b(?:place|put|set|add|lay|start|begin)\w*\s+(?:up\s+)?(?:[\w'-]+\s+){0,5}?chocolates?\b", re.I)
_DISCARD = re.compile(r"\b(?:discard|throw (?:it |that |them )?away|toss|bin)\b", re.I)
_WAIT = re.compile(r"^(?:please\s+)?(?:wait|hold on|hold off|pause|stop)\b", re.I)

_COOKED = re.compile(r"\b(?:toasted|brown\w*|ready|roasted|done|golden)\b", re.I)
_RAW = re.compile(r"\b(?:fresh|raw|new|another|underdone)\b", re.I)
_SPATIAL = re.compile(r"\b(?:left|right|middle|center|centre|front|back|far|near|nearest|closer|closest)\b", re.I)


def _clauses(text):
    """(clause, is_request) for each request-shaped clause of one Robot line."""
    rows = []
    for sentence in _SENTENCE.split(" ".join(str(text or "").split())):
        if not sentence:
            continue
        question = sentence.rstrip().endswith("?")
        parts, buffer = [], ""
        for piece in _DASH.split(sentence):
            if buffer and (_CUE.match(piece) or _IMPERATIVE.match(piece)):
                parts.append(buffer)
                buffer = piece
            else:
                buffer = (buffer + " " + piece).strip() if buffer else piece
        if buffer:
            parts.append(buffer)
        for part in parts:
            cue = bool(_CUE.search(part)) or (question and re.search(r"\byou\b", part, re.I) is not None)
            subs = _AND_VERB.split(part)
            own_plan = bool(subs) and bool(_SELF_PLAN.match(subs[0].strip())) and not _CUE.search(subs[0])
            for index, sub in enumerate(subs):
                sub = sub.strip(" ,.!?;")
                if not sub:
                    continue
                cut = _OWN_TAIL.sub("", sub) if _CUE.search(sub) or _IMPERATIVE.match(sub) else sub
                request = (cue or bool(_IMPERATIVE.match(sub))) and not (
                    _SELF_PLAN.match(sub) and not _CUE.search(sub)) and not _MONITOR.search(sub) and not (
                    own_plan and not _CUE.search(sub))
                rows.append((cut or sub, request))
    return rows


def classify_intents(clause):
    """Ordered rule list; a clause yields one or more intents (cracker+chocolate)."""
    text = clause
    if _HEATER_ON.search(text):
        return ["heater_on"]
    if _MOVE_AWAY.search(text):
        return ["move_away"]
    if _WAIT.search(text):
        return ["wait"]
    dest = _BASE_DEST.search(text)
    if dest and re.search(r"\b(?:move|place|put|transfer|bring|assemble|set|lay|take)\w*\b", text, re.I):
        before = text[:dest.start()]
        layer_object = _CRACKER.search(before) or _CHOC.search(before)
        if re.search(r"\b(?:marshmallows?|skewers?)\b", before, re.I) or (_MARSH_OBJ.search(before) and not layer_object):
            return ["transfer"]
    if _TOP.search(text):
        return ["top_cracker"]
    if _TOAST.search(text):
        return ["toast"]
    if _RETRIEVE.search(text):
        return ["retrieve"]
    if _DISCARD.search(text):
        return ["discard"]
    intents = []
    if _CRACKER.search(text):
        intents.append("bottom_cracker")
    if _CHOC.search(text):
        intents.append("chocolate")
    return intents or ["unknown"]


def extract_requests(text):
    """[{clause, intents, hints}] for each request clause of one Robot line; [] if none."""
    rows = []
    for clause, is_request in _clauses(text):
        if not is_request:
            continue
        intents = classify_intents(clause)
        rows.append(dict(clause=clause, intents=intents, hints=dict(
            wants_cooked=bool(_COOKED.search(text)) and "transfer" in intents or
                         bool(_COOKED.search(clause)) and "retrieve" in intents,
            wants_fresh=bool(_RAW.search(clause)) and "toast" in intents,
            spatial_terms=sorted({m.lower() for m in _SPATIAL.findall(text)}))))
    return rows


def _norm(text):
    return " ".join(re.sub(r"[^a-z' ]", " ", str(text or "").lower()).split())


class PartnerRequestTracker:
    """Owns request state; the runner supplies scene facts at each decision."""

    def __init__(self, *, dialogue_enabled, world_continues=False, evaluation_mode=None, max_active=6,
                 emit=None):
        self.enabled = bool(dialogue_enabled)
        self.world_continues = bool(world_continues)
        self.evaluation_mode = evaluation_mode
        self.max_active = int(max_active)
        self.emit = emit or (lambda event: None)
        self.requests = []
        self.serial = 0
        self.last_robot_t = None
        self.last_own_speech_t = None
        self.asked = {}
        self.last_view = None

    def _event(self, phase, request, now, **extra):
        self.emit(dict(kind="human_partner_request", phase=phase, t=float(now), request_id=request["id"],
                       status=request["status"], intents=[row["intent"] for row in request["intents"]],
                       text=request["text"], **extra))

    def _close(self, request, status, now, reason, **extra):
        if request["status"] in CLOSED:
            return
        request.update(status=status, closed_at_s=float(now), close_reason=reason)
        self._event("close", request, now, reason=reason, **extra)

    def ingest(self, lines, now):
        """New Robot lines (talk_channel rows); opens requests. No-op when communication is OFF."""
        if not self.enabled:
            return []
        opened = []
        for line in lines:
            t = float(getattr(line, "t", now))
            self.last_robot_t = t
            for row in extract_requests(getattr(line, "text", "")):
                self.serial += 1
                request = dict(id=f"req-{self.serial}", said_at_s=t, text=row["clause"], line=line.text,
                               status="open", hints=row["hints"], clarification_asked=False,
                               intents=[dict(intent=name, label=INTENTS[name]["label"],
                                             steps=list(INTENTS[name]["steps"])) for name in row["intents"]],
                               linked=[])
                for old in self.requests:
                    if old["status"] in ACTIVE and [r["intent"] for r in old["intents"]] == row["intents"] \
                            and row["intents"] != ["unknown"]:
                        self._close(old, "superseded", t, "the partner repeated or updated this request",
                                    superseded_by=request["id"])
                self.requests.append(request)
                self._event("open", request, t, clause=row["clause"])
                opened.append(request)
        active = [r for r in self.requests if r["status"] in ACTIVE]
        for old in active[:-self.max_active] if len(active) > self.max_active else []:
            self._close(old, "superseded", now, "too many newer open requests")
        return opened

    def note_start(self, task, now, source="human"):
        if not self.enabled or not task:
            return
        for request in self.requests:
            if request["status"] in ACTIVE and any(task in row["steps"] for row in request["intents"]):
                request["status"] = "answered"
                request["linked"].append(dict(task=task, t=float(now), phase="started", source=source))
                self._event("answered", request, now, linked_task=task, result="started")

    def note_result(self, task, ok, now):
        if not self.enabled or not task:
            return
        for request in self.requests:
            if request["status"] not in ACTIVE or not any(row.get("task") == task and row["phase"] == "started"
                                                          for row in request["linked"]):
                continue
            request["linked"].append(dict(task=task, t=float(now), phase="succeeded" if ok else "failed"))
            final = any(row["steps"] and row["steps"][-1] == task for row in request["intents"])
            if ok and final:
                self._close(request, "done", now, "linked task succeeded", linked_task=task, result="succeeded")
            elif not ok:
                request["status"] = "open"
                self._event("reopened", request, now, linked_task=task, result="failed")

    def note_command(self, command, now):
        """An accepted wait/stop serves a 'wait' request."""
        if not self.enabled or (command or {}).get("type") not in ("wait", "stop"):
            return
        for request in self.requests:
            if request["status"] in ACTIVE and [r["intent"] for r in request["intents"]] == ["wait"]:
                self._close(request, "done", now, "accepted " + command["type"], result=command["type"])

    def decline(self, request_id, code, now):
        for request in self.requests:
            if request["id"] == request_id and request["status"] in ACTIVE:
                self._close(request, "declined", now, "Human explained: " + code, decline_code=code)
                return True
        return False

    def note_speech(self, text, now, *, act=None):
        """A delivered Human question marks open requests heard since the last own speech."""
        if not self.enabled or not text:
            return
        question = text.rstrip().endswith("?") or act in ("ask",)
        if question:
            self.asked[_norm(text)] = float(now)
            for request in self.requests:
                if request["status"] == "open" and (self.last_own_speech_t is None
                                                    or request["said_at_s"] >= self.last_own_speech_t):
                    request.update(status="answered", clarification_asked=True, clarification_t=float(now))
                    self._event("answered", request, now, result="clarification_asked")
        self.last_own_speech_t = float(now)

    def is_repeat_question(self, text):
        """Same question already delivered and the partner has not spoken since."""
        if not self.enabled or not text or not text.rstrip().endswith("?"):
            return False
        asked = self.asked.get(_norm(text))
        return asked is not None and (self.last_robot_t is None or self.last_robot_t <= asked)

    def evaluate(self, *, now, available, details, holding, running_task, thermal, reference=None, aliases=None):
        """Re-check every active request against the CURRENT scene; return the observation view or None."""
        if not self.enabled:
            self.last_view = None
            return None
        reference = reference or (lambda item: item)
        aliases = aliases or {}
        thermal = thermal or {}
        holding = list(holding or ())
        on_heat = [key for key, row in thermal.items() if isinstance(row, dict) and row.get("phase") == "on_rack"
                   and not row.get("fallen") and not row.get("unusable")]
        held_cooked = [key for key, row in thermal.items() if isinstance(row, dict) and row.get("cooked_ready")
                       and str(row.get("phase", "")).startswith("held")]
        rows = []
        for request in self.requests:
            if request["status"] not in ACTIVE:
                continue
            names = [row["intent"] for row in request["intents"]]
            if set(names) <= {"transfer", "retrieve"} and not on_heat and not held_cooked and not any(
                    running_task in row["steps"] for row in request["intents"]):
                self._close(request, "obsolete", now, "no marshmallow is under the heater or toasted in hand anymore")
                continue
            intents = [self._intent_view(request, row, available, details, holding, running_task, thermal,
                                         reference, aliases) for row in request["intents"]]
            codes = sorted({code for row in intents for code in (row.get("cannot_do_now") or {}).get("codes", [])})
            view = dict(id=request["id"], said_at_s=round(request["said_at_s"], 2),
                        age_s=round(float(now) - request["said_at_s"], 2), text=request["text"],
                        status=request["status"], intents=intents, decline_codes=codes)
            if request["clarification_asked"]:
                replied = self.last_robot_t is not None and self.last_robot_t > request.get("clarification_t", 0.)
                view["clarification"] = ("you already asked; the partner replied since - use its reply"
                                         if replied else "you already asked and the partner has not replied: do not "
                                         "ask the same question again; act on the best offered candidate or explain")
            if request["hints"].get("spatial_terms"):
                view["partner_spatial_terms"] = request["hints"]["spatial_terms"]
            rows.append(view)
        closed = [dict(id=r["id"], status=r["status"], reason=r.get("close_reason"),
                       closed_at_s=round(r["closed_at_s"], 2)) for r in self.requests if r["status"] in CLOSED][-3:]
        self.last_view = dict(
            basis="the robot's requests to you, extracted by fixed rules from its messages and re-checked against the "
                  "scene at this decision; candidates are offered skills, not commands",
            world_time=("latency-aware: the world kept moving after the partner spoke; age_s is the sim time since. "
                        "Trust the current measured scene over the request's description"
                        if self.world_continues else
                        "latency-free: the world paused during model calls; age_s is the sim time since it was said"),
            open=rows, recently_closed=closed)
        return deepcopy(self.last_view)

    def _intent_view(self, request, row, available, details, holding, running_task, thermal, reference, aliases):
        spec = INTENTS[row["intent"]]
        view = dict(intent=row["intent"], label=row["label"], skills=list(row["steps"]))
        if spec.get("command"):
            view["can_do_now"] = dict(command=spec["command"])
            return view
        if spec.get("unsupported"):
            view["cannot_do_now"] = dict(codes=[spec["unsupported"]], detail="no Human skill serves this request" + (
                "; the heater is always on" if spec["unsupported"] == "heater_always_on" else
                "; wait or stop keeps you still instead"))
            return view
        steps = row["steps"]
        if running_task and running_task in steps:
            view["in_progress"] = running_task
            if running_task != steps[-1]:
                view["next_step"] = steps[steps.index(running_task) + 1]
            return view
        if not steps:
            view["cannot_do_now"] = dict(codes=["no_skill"], detail="the request does not match any of your skills; "
                                         "decide from the text, ask once, or explain")
            return view
        for index in range(len(steps) - 1, -1, -1):
            task = steps[index]
            if task in available and not available[task]:
                detail = details.get(task) or {}
                item = detail.get("material") or detail.get("item")
                ref = reference(item) if item is not None else None
                candidate = dict(task_id=task, step=("completes the request" if index == len(steps) - 1 else
                                                     f"first step; then {steps[index + 1]}"),
                                 binding_reference=aliases.get(ref) if ref is not None else None,
                                 target_match=self._target_match(request, item, ref, thermal, aliases))
                view["can_do_now"] = candidate
                return view
        codes, details_text = [], []
        if running_task:
            codes.append("busy")
        if holding and steps[0] in HAND_FREE:
            codes.append("hands_full")
        reasons = [str(available.get(task) or "not offered now") for task in steps]
        details_text = [f"{task}: {why}" for task, why in zip(steps, reasons)]
        if not holding and any(re.search(r"no natively admitted target|no held|eligible|no .*target", why)
                                for why in reasons):
            codes.append("no_target")
        codes = codes or ["not_available_now"]
        view["cannot_do_now"] = dict(codes=codes, detail="; ".join(details_text))
        return view

    @staticmethod
    def _target_match(request, item, ref, thermal, aliases):
        text = request["line"].lower()
        named = [key for key, alias in aliases.items()
                 if alias and re.sub(r"^the ", "", alias.lower()) in text]
        if named:
            return "matches the item the partner named" if ref in named else (
                "differs: the partner named " + aliases[named[0]] + "; only the offered binding can be started")
        facts = thermal.get(item) if item is not None else None
        hints = request["hints"]
        if hints.get("wants_cooked") and isinstance(facts, dict):
            if facts.get("cooked_ready"):
                return "matches: the offered marshmallow is measured cooked-ready"
            return "differs: the partner called it toasted but the offered marshmallow is measured still underdone"
        if hints.get("spatial_terms"):
            return ("unclear: the partner used " + "/".join(hints["spatial_terms"]) +
                    " from its own viewpoint; the offered binding is the measured candidate")
        return "unspecified: any offered binding serves the request"

    def speech_view(self):
        """{request id: {codes, label}} for typed decline claims, from the latest decision view."""
        if not self.enabled or not self.last_view:
            return {}
        result = {}
        for row in self.last_view["open"]:
            if row["decline_codes"]:
                label = next((i["label"] for i in row["intents"] if i.get("cannot_do_now")), "do that")
                result[row["id"]] = dict(codes=list(row["decline_codes"]), label=label)
        return result

    def summary(self):
        if not self.enabled:
            return dict(enabled=False)
        counts = {}
        for request in self.requests:
            counts[request["status"]] = counts.get(request["status"], 0) + 1
        return dict(enabled=True, world_continues=self.world_continues, evaluation_mode=self.evaluation_mode,
                    counts=counts, requests=deepcopy(self.requests))


def decline_text(claim, receipt):
    """Render a typed request-decline claim from measured request state; (text, reason)."""
    views = (receipt or {}).get("partner_requests") or {}
    row = views.get(claim.get("ref"))
    if row is None:
        return None, "unknown or closed partner request"
    code = claim.get("value")
    if code not in row["codes"] or code not in DECLINE_TEXT:
        return None, "decline reason not measured for this request"
    if code == "busy" and receipt.get("currently_running") is not True:
        return None, "busy decline requires a running execution"
    return DECLINE_TEXT[code].format(label=row["label"]), None


def world_continues(spec):
    """Latency-aware when either agent's inference time is charged to the world clock (experiment keys)."""
    return spec.get("timing") == "charged" or spec.get("human_timing", "freeze") != "freeze"


MOVE_REQUEST = re.compile(r"\b(?:move|step|pull|take)\w*\s+(?:your\s+)?(?:\w+\s+)?(?:hand|arm|gripper)s?\b|"
                          r"\bout of (?:my|the) way\b|\bmove (?:away|aside|back)\b|\bgive me (?:room|space)\b", re.I)


def move_request_text(failure, task, still=False):
    """Fixed public template from the measured stage/location; no ids, numbers or slot names.

    still=True: the Robot stopped moving but its hand/arm is still in this path (re-sent request).
    """
    lead = "You stopped, but your hand is still in my way. " if still else ""
    side = failure.get("robot_side")
    hand = f"your {side} hand" if side in ("left", "right") else "your hand"
    noun = next((n for n in ("cracker", "chocolate", "marshmallow", "skewer") if n in str(failure.get("item") or "")),
                "item")
    if failure.get("stage") == "pickup":
        location = str(failure.get("robot_location") or "")
        container = "ingredient mat" if "ingredient mat" in location else "ingredient dish"
        where = f" on your {container}" if "robot's" in location.lower() else ""
        return lead + f"Could you move {hand} away from the {noun} I am reaching for{where}?"
    if failure.get("robot_at_destination"):
        return lead + f"Could you move {hand} away from where I am placing the {noun}?"
    return lead + f"Could you move {hand} out of my path?"


TASK_LABELS = {
    "TakeLoadedSkewer": "take a new skewer", "PlaceOnRack": "put a skewer under the heater",
    "RemoveFromRack": "take a marshmallow off the heat", "PlaceBottomCracker": "place a cracker base",
    "PlaceChocolate": "add a chocolate layer", "AssembleSkewer": "put a marshmallow on a base",
    "PlaceTopCracker": "put a top cracker on", "DiscardSkewer": "discard a marshmallow",
    "ParkHeldSkewer": "set the skewer down", "ParkHeldMaterial": "set what I hold down",
    "RecoverReleasedSkewer": "recover a dropped skewer", "TakeOffSmoresLayer": "take a layer off",
}
CANNOT_TEXT = {
    "hands_full": "my hands are full", "no_target": "there is nothing suitable for it right now",
    "blocked_by_robot": "your hand is in my way", "fixed_obstacle": "a fixed part of the kitchen is in the way",
    "busy": "I am busy with my current work", "not_available": "it is not possible yet",
}


def cannot_codes(task, why, *, holding=(), running=False):
    """Measured reason codes for one blocked Human task (from its admission reason text)."""
    why = str(why or "")
    codes = []
    if running or "execution running" in why:
        codes.append("busy")
    if holding and task in HAND_FREE:
        codes.append("hands_full")
    if "not offered now" in why and re.search(r"\bRobot\b|\bthe robot\b", why):
        codes.append("blocked_by_robot")
    elif "not offered now" in why and ("fixture" in why or "worktop" in why or "fixed" in why):
        codes.append("fixed_obstacle")
    if re.search(r"no natively admitted target|no held|eligible", why) and not holding:
        codes.append("no_target")
    return codes or ["not_available"]


def cannot_text(claim, receipt):
    """Render a typed 'cannot' claim (ref = blocked task id, value = measured code); (text, reason)."""
    rows = (receipt or {}).get("cannot") or {}
    codes = rows.get(claim.get("ref"))
    if codes is None:
        return None, "cannot claim needs a currently blocked task"
    if claim.get("value") not in codes or claim.get("value") not in CANNOT_TEXT:
        return None, "cannot reason not measured for this task"
    label = TASK_LABELS.get(claim["ref"])
    if label is None:
        return None, "unknown task for cannot claim"
    return f"I cannot {label} right now because {CANNOT_TEXT[claim['value']]}", None
