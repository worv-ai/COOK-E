"""Kitchen Cleanup, Human + model-driven Robot (the H-R condition): the parts of the runner that need no scene.

The runner is scripts/run/cleanup/cleanup_collab.py (the person: CleanupSkills + CleanupAgent, as cleanup_run.py;
the robot: model_robot.ModelRobotControl on the dual YAM of the same solo scene). Here, testable on synthetic inputs:

- **Texts and the information boundary** (task README section 5). Language ON: the robot's goal is
  only :data:`ROBOT_GOAL_ON`, the job in general terms; it learns the household's rules from the person. Language OFF:
  :func:`robot_goal` is the household's rules
  (``cleanup.rules.instructions(spec, "robot", language=False)``, the person's own card) as its recipe, read once in
  the conversation's goal block; every turn's ``Instruction:`` line is :data:`TURN_INSTRUCTION_OFF` instead
  (ModelRobotControl ``turn_instruction``). The robot never gets facts, goal status or GT destinations.
  :func:`leak_hits` / :func:`audit_robot_texts` look for every rule sentence, the sorting sentence, object, stain and
  zone labels and place / group / tool names in what the harness shows the robot.
- **Who holds what** (:class:`ContactPass`, :class:`RobotHands`): one pass over ``data.contact`` per tick; an object is
  held by a YAM hand when two of its finger bodies touch it within 1 mm (state_base's rule, kitchen_robots.
  finger_owner), with a grace of 0.3 s, or 1.0 s while a finger still touches it.
- **Knocks** (:class:`KnockTracker`): each object's rest pose; one that settles again more than 3 cm away without
  having been held in between was knocked, by whoever touched it on its way (a robot geom, an object the robot or the
  person held, an object already knocked by someone), else "physics".
- **Who did what** (:class:`AttributionLedger`): the goal facts diffed every tick; a fact that turns true is credited
  by the table in the design: the object's last holder (else its last toucher) for at / empty / tool_returned,
  the majority holder of the broom that pushed the zone's crumbs into a pan for swept, the holder of the moving towel
  for clean, the actor running AlignBoard for aligned.
- **The person's model** (:class:`CollabQwenSelector`): QwenSelector's prompt plus a paragraph on the robot, what it
  holds and where it works, with ON the lines it said, the person's own recent lines and the remaining jobs; the
  answer may be ``"wait"`` and, with ON, carry ``say`` and ``ask_robot``. The local Qwen server is the default; the
  opt-in OpenRouter route (:data:`PERSON_OPENROUTER`, the team's human model settings, checked by
  :func:`person_settings`) sends the same prompt with :func:`person_schema` as structured output, logs every request's
  tokens, cost and latency and stops the episode at its call or cost cap. :class:`TalkProtocol` delivers lines at once
  (as on every task); :class:`ScriptedTalker` is a plumbing talker (no model).
- **The robot's images** (:class:`SyncedRobotCameras`): the robot renders from a deep copy of the scene holding only
  recorded state; the stains' fading (cleanup_effects WipeEffect._apply: geom/material colours) and the board turned by
  cleanup_effects.Aligner (fixed bodies' pose) live in the physics model, so they are copied into the copy first.
- **Ending well** (:class:`StopRun`, :class:`SignalStop`, :func:`guarded`, :func:`write_json_atomic`), the paid-run
  gates (:func:`key_file_check`, :func:`preflight`; the paid person's too).
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import time
from collections import Counter
from pathlib import Path

import numpy as np

from cooke.runtime import talk_channel

from . import rules as cr
from .agent import QwenSelector

ROBOT_GOAL_ON = "Work with the person across the table to clean up the kitchen table: sweep and wipe the table."
ROBOT_GOAL_OFF = "Work with the person across the table to clean up the kitchen table. The household rules:"
TURN_INSTRUCTION_OFF = "Clean up the table by the household rules in the goal above."
ROBOT_GOAL_PUBLIC_ON = ROBOT_GOAL_OFF
OFF_WAIT_NOTE = f"To wait, set every target to null: the arms hold still for {talk_channel.TALK_HOLD_S:g} s."
HANDS_NOTE = (
    "Each gripper opens to about 9 cm between its jaws: an object wider than that where the jaws would close cannot be "
    "taken that way. When the same object has slipped, been knocked or been refused three times, leave it and do "
    "something else first; come back to it later."
)
ON_ACT_NOTE = (
    "Do not stand still waiting for an answer: while no job has been agreed, work on what clearly needs doing on your "
    "side of the table, and say what you are doing. A hand-over is the exception: once you hold something out to the "
    "person, keep holding it still until they take it, unless they say they do not want it now: then put it back "
    "where it was and offer it again only when they ask for it."
)
ON_ACT_NOTE_SET_DOWN = (
    "Do not stand still waiting for an answer: while no job has been agreed, work on what clearly needs doing on your "
    "side of the table, and say what you are doing. Once you have set something down for the person, leave it where "
    "it is."
)
RELEASE_NOTE = (
    "The person can take an object out of your gripper: once the person's hand holds what one of your grippers holds, "
    "that gripper opens by itself. To hand something to the person, say so, bring it over the table on their side "
    "(world y between 0.00 and 0.20, z about 1.10) and hold it completely still there, with no turning or small "
    "corrections, until they take it: they first finish what their hands are doing, which can take 20 s. To leave "
    "something for the person instead, set it down at world y of at least 0.00, where they can reach it."
)
RELEASE_NOTE_SET_DOWN = (
    "The person does not take objects out of your gripper. To give the person something, set it down on the table on "
    "their side, at world y between 0.05 and 0.20 (their reach ends near y -0.05; they stand at y about 0.72), open "
    "your gripper and move your arm back, then leave it there."
)


CONTAINER_NOTE = (
    "Containers standing on the table, anything open-topped that things are put into, stay where they stand: put "
    "things into them, but do not lift, push or carry them."
)


def robot_extra_notes(language: bool) -> str:
    """What the cleanup adds to the robot's notes after the talk note (ON) and OFF_WAIT_NOTE."""
    import os

    if os.environ.get("CLEANUP_HAND_TO_HAND") == "1":
        return HANDS_NOTE + " " + RELEASE_NOTE + " " + CONTAINER_NOTE + (" " + ON_ACT_NOTE if language else "")
    return HANDS_NOTE + " " + RELEASE_NOTE_SET_DOWN + " " + CONTAINER_NOTE + (" " + ON_ACT_NOTE_SET_DOWN if language else "")


def robot_policy_notes(language: bool) -> str:
    """What the cleanup appends to the robot's policy instructions (ModelRobotControl.policy_instructions; the runtime
    contract, robot_contract.instructions, describes the embodiment and holds no task content): TALK_NOTE with ON, how
    to wait (OFF_WAIT_NOTE: the runner's opt-in idle hold, talk_channel.TALK_HOLD_S), the hands and release notes."""
    return "\n".join([*([talk_channel.TALK_NOTE] if language else []), OFF_WAIT_NOTE, robot_extra_notes(language)])


CAMERA3_NOTE = (
    "A fourth camera, cam_corner_left, gives a view from above and behind you, looking across the table at the person."
)
PERSON_ROBOT = "A two-armed robot works across the table from you at the same time, using the set on its side."
PERSON_ON = (
    'It hears you and may talk to you. When it asks you something (robot_said), answer it in "say" with the specifics, '
    "as a person would from what you know: which tool a job needs, where a thing goes back. When it asks "
    "what it should do, give it one of the remaining jobs on its side of the table: say which object and where it "
    'goes, and put that job\'s id in "ask_robot". The robot sees only through its cameras and may call things by '
    "wrong names or ask about things that are not there: then tell it the right names you know (for example: \"That "
    'is the grey towel for wiping spills.") and never play along. Keep what you say to one '
    'short sentence (<=20 words, everyday names) in "say", or null. When "obstruction" says its arm is in your way '
    "(your hand stopped short of it, or its arm is over what you need), ask it in say to move its arm; "
    "if you already asked (you_asked) and it has not replied or moved, wait quietly rather "
    "than repeat; a reply alone does not clear the way, your motion resumes when the space is clear."
)
PERSON_BLOCKED = ("You are in the middle of: {busy}, and the robot's arm is in your way ({how}); your hand waits "
                  "{wait_s:g} s now. Answer with task wait. Ask it in say, in one short sentence as a person would, "
                  "to move its arm (say what you are reaching for){again}.")  # fmt: skip
PERSON_BLOCKED_AGAIN = (" You asked already (\"{asked}\", {s_ago:g} s ago) and it has not cleared the way: ask "
                       "again briefly, or say null to wait")  # fmt: skip
PERSON_BUSY = ("You are in the middle of: {busy}. You keep doing it; answer with task wait. The robot just said to "
               "you: \"{said}\" Reply to it now in say, in one short sentence, as a person would (do not leave say "
               "null): if it asked a question, answer it; if it asked what to do, name one remaining job on its side "
               "and put that job's id in ask_robot; if it offered you something, accept and ask it to put it down within "
               "your reach, unless the notes say you cannot use it yet: then answer as the notes say.")  # fmt: skip
PERSON_OFF = 'When "obstruction" says its arm is in your way, wait or choose other work.'
PERSON_PASS = ("If it asks you for the {can}, hand it over: choose its PassTool action and say where you laid it (for "
               "example: \"I put the {first} at {where}.\"). It cannot take the {cannot} from you: if it asks for "
               "one, say that you will do that job yourself, and do it.")  # fmt: skip
PERSON_TAKE = ("When the robot offers to hand you something you need, accept it: say yes and where to hold it out (for "
               "example: \"Yes please, hold it out to me {where}.\"), with no job in ask_robot; when it holds it out "
               "within your reach, take it (its TakeFromRobot action). If a tool you need lies out of your reach, say "
               "that you need it. What you see may have notes about the cleaning tools: "
               "follow them.")  # fmt: skip


PERSON_TAKE_SET_DOWN = ("When the robot offers to give you something you need, accept it: say only \"Yes please.\", "
                        "with no job in ask_robot; once it lies on the table within your reach, take it with your own "
                        "job for it. If a tool you need lies out of your reach, say that you need it. What you see may "
                        "have notes about the cleaning tools: follow them.")  # fmt: skip


def person_take(spec: dict) -> str:
    """:data:`PERSON_TAKE_SET_DOWN` (hand-overs are set down); CLEANUP_HAND_TO_HAND=1: :data:`PERSON_TAKE`
    with where a hand-over meets (the first tool hand-off spot's label, else the table's middle, which both reach)."""
    import os

    if os.environ.get("CLEANUP_HAND_TO_HAND") != "1":
        return PERSON_TAKE_SET_DOWN
    spots = [cr.handoff_of(spec, t) for t in spec["tools"] if cr.handoff_of(spec, t)]
    where = f"at {spec['places'][spots[0]].get('label') or 'the hand-off spot'}" if spots else "over the middle of the table"
    return PERSON_TAKE.format(where=where)


def person_pass(spec: dict) -> str:
    """:data:`PERSON_PASS` for the spec's tools: those with a hand-off spot it can be given, the person's others not
    (the robot's own, ``_r``, left out); "" when no tool has a hand-off spot."""

    def label(tool):
        return (spec["tools"].get(tool) or {}).get("label") or tool.replace("_", " ")

    can = [t for t in spec["tools"] if cr.handoff_of(spec, t)]
    if not can:
        return ""
    cannot = [label(t) for t in spec["tools"] if not cr.handoff_of(spec, t) and not t.endswith("_r")]
    place = spec["places"][cr.handoff_of(spec, can[0])]
    return PERSON_PASS.format(can=" or the ".join(label(t) for t in can), first=label(can[0]),
                              where=place.get("label") or "its hand-off spot",
                              cannot=" or the ".join(cannot) or "other tools")  # fmt: skip
PERSON_CHOICE = 'Choose one action, or "wait" to leave nearby work to the robot for a moment.'
ROBOT_FEASIBLE = (("at", "mayonnaise_2"), ("at", "hot_sauce"), ("at", "sauce_bowl_7"), ("at", "sauce_bowl_4"),
                  ("at", "fork"), ("at", "bread_2"), ("at", "spatula"), ("swept", "board_far"),
                  ("clean", "stain_2"))  # fmt: skip
ACTORS = ("person", "robot")


def robot_goal(spec: dict, language: bool, recipe: bool = False) -> str:
    """The robot's goal: ON, :data:`ROBOT_GOAL_ON` alone; OFF, :data:`ROBOT_GOAL_OFF` and the household's rules.
    ``recipe`` (the public recipe): the rules with ON too, after :data:`ROBOT_GOAL_PUBLIC_ON`."""
    if language and not recipe:
        return ROBOT_GOAL_ON
    head = ROBOT_GOAL_PUBLIC_ON if language else ROBOT_GOAL_OFF
    return head + "".join(f"\n- {line}" for line in cr.instructions(spec, "robot", language=False))


def turn_instruction(language: bool, recipe: bool = False, shared: bool = False) -> str | None:
    """The state block's ``Instruction:`` line (ModelRobotControl ``turn_instruction``): None (the goal) with ON, the
    rules' line with OFF or the public recipe. ``shared`` (the H+R evaluation, --robot-prompt): None,
    the whole goal on every turn, as on the other four tasks (before, the short :data:`TURN_INSTRUCTION_OFF`)."""
    return None if shared or (language and not recipe) else TURN_INSTRUCTION_OFF


def robot_texts(spec: dict, language: bool, mounts: dict, table_z: float | None = None, max_calls: int = 150,
                robot: str = "yam", human_camera: bool = False, recipe: bool = False) -> dict:  # fmt: skip
    """What the harness adds to the robot model's texts before its first observation (the goal, the turn instruction,
    the policy notes the runner appends, :func:`robot_policy_notes`, the act schema with ``say`` with ON, the act
    description): for the leak test and the preflight without a scene. The rest of the system message is the runtime
    contract (robot_contract.instructions), generated from the live scene with no task content; the runner audits the
    full live text (``ModelRobotControl.instructions``). ``mounts``: {side: [x, y, z, qw, qx, qy, qz]} of the arm
    bases in the task frame (model_robot_eef.mount_poses). ``max_calls``, ``robot``, ``human_camera``: kept for the
    callers (the contract states the call budget)."""
    from cooke.robot import model_robot_eef as me

    table_z = me.TABLE_Z if table_z is None else float(table_z)
    notes = robot_policy_notes(language) + (("\n" + CAMERA3_NOTE) if human_camera else "")
    schema = me.act_schema(me.bounds(mounts, table_z))
    if language:
        schema = talk_channel.extend_schema(schema)
    return dict(goal=robot_goal(spec, language, recipe), turn_instruction=turn_instruction(language, recipe), notes=notes,
                system=notes, schema=schema,
                tool_description=me.ACT_DESCRIPTION + (talk_channel.ACT_SUFFIX if language else ""))  # fmt: skip


_SENTENCE = re.compile(r"(?<=[.;:])\s+")


def _names(name: str) -> list[str]:
    """A spec key as written and as words, with a robot-side ``_r`` dropped (hand_brush_r: "hand brush")."""
    base = name[:-2] if name.endswith("_r") else name
    return sorted({name, base, base.replace("_", " ")})


def leak_strings(spec: dict) -> dict[str, list[str]]:
    """What the robot must not be told with the language channel on, by category: ``rule`` (every sentence of the
    rules), ``sorting`` (the household's sauce sorting and its colour clauses), ``label`` (object, stain and zone labels
    and their nouns, the cutting board), ``place`` (places, their groups, the cleaning tools)."""
    rules = []
    for line in cr.instructions(spec, "person")[: -1 if cr.preference_text(spec) else None]:
        text = " ".join(str(line).split())
        rules += [text] + [s for s in _SENTENCE.split(text) if len(s) >= 20]
    sorting = []
    text = cr.preference_text(spec)
    if text:
        sorting = [" ".join(text.split()), "red bins", "green bins", "red bin", "green bin"]
    labels = {o["label"] for o in spec["objects"].values()}
    labels |= {str(c.get("label")) for c in spec["stains"].values() if c.get("label")}
    labels |= {str(c.get("label")) for c in spec["crumbs"]["zones"].values() if c.get("label")}
    nouns = {w for label in labels for w in re.findall(r"[a-z]+", label.lower()) if len(w) >= 4}
    nouns -= {"side", "near", "half", "among", "with", "beside", "under", "open", "middle", "clean", "piece", "right",
              "left", "small"}
    labels |= nouns | {"cutting board", "crumb", "stain", "leftover", "sauce", "broom", "towel"}
    places = set()
    for place in spec["places"]:
        places |= set(_names(place)) | set(_names(cr.group_of(spec, place)))
    for tool in spec["tools"]:
        places |= set(_names(tool))
    places |= {"sauce bin", "bread rack", "dish tray", "utensil cup", "dustbin", "bin"}
    return dict(rule=sorted(set(rules)), sorting=sorted(set(sorting)), label=sorted(labels), place=sorted(places))


def _pattern(text: str) -> str:
    words = [re.escape(w) for w in re.split(r"[\s_]+", text.strip()) if w]
    return r"(?<![A-Za-z0-9])" + r"[\s_]+".join(words) + r"(?:e?s)?(?![A-Za-z0-9])"


def leak_hits(text, spec: dict, categories=("rule", "sorting", "label", "place")) -> list[dict]:
    """[{category, string, context}] of every leak string found in ``text`` (case-insensitive, whole words, ``_`` and
    spaces alike, plural endings allowed)."""
    norm = " ".join(str(text or "").split())
    hits = []
    for category, strings in leak_strings(spec).items():
        if category not in categories:
            continue
        for s in strings:
            for m in re.finditer(_pattern(s), norm, flags=re.I):
                hits.append(dict(category=category, string=s, context=norm[max(0, m.start() - 40) : m.end() + 40]))
    return hits


PERSON_LINE = "The person said"


def audit_robot_texts(spec: dict, language: bool, goal: str, system: str, schema, turn: str | None,
                      blocks=(), recipe: bool = False) -> dict:  # fmt: skip
    """The leak audit of what the robot was shown. ``blocks``: the conversation's text blocks (prompts.jsonl
    ``new_blocks``; the first is the goal). Harness texts must be clean: with ON the goal, system message, schema and
    the observations (its own state, arrival and execution lines; the person's lines excluded); with OFF the same but
    the goal, which is the recipe on purpose. Tool results are reported apart (``noted``): a refusal names the bodies
    in the way (left as they are). The robot's own calls are its words, not the harness's."""
    from cooke.runtime import talk_protocol as at

    harness = dict(system=system, schema=json.dumps(schema), turn_instruction=turn or "")
    private = language and not recipe
    if private:
        harness["goal"] = goal
    out = dict(language="on" if language else "off", recipe="public" if recipe or not language else "private",
               harness={k: leak_hits(v, spec) for k, v in harness.items()})  # fmt: skip
    observed, noted = [], []
    for k, block in enumerate(blocks):
        text = str(block)
        if k == 0 and text.startswith("Goal:"):
            continue
        if text.startswith("--- your tool call ---"):
            continue
        if text.startswith("--- tool result ---"):
            noted += leak_hits(text, spec)
            continue
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith(PERSON_LINE)]
        noted += leak_hits("\n".join(ln for ln in lines if ln.strip().startswith("Execution:")), spec)
        observed += leak_hits("\n".join(ln for ln in lines if not ln.strip().startswith("Execution:")), spec)
    out.update(observations=observed, noted_tool_results=noted)
    out["priming_lint"] = dict(goal=at.priming_lint(goal if private else ""),
                               turn_instruction=at.priming_lint(turn or ""),
                               harness=at.priming_lint(system))  # fmt: skip
    out["ok"] = not any(out["harness"].values()) and not observed and not out["priming_lint"]["goal"]
    out["note"] = ("priming_lint.harness lists the system message's own terms (talk_channel.TALK_NOTE asks the "
                   "robot not to repeat questions); it is reported, not judged. Refusal texts name props (noted).")
    return out


def audit_run_folder(log_dir, spec: dict, language: bool, goal: str, turn: str | None, recipe: bool = False) -> dict:
    """:func:`audit_robot_texts` on a model_robot run folder (instructions.txt, tool_schema.json, prompts.jsonl)."""
    log_dir = Path(log_dir)
    system = (log_dir / "instructions.txt").read_text() if (log_dir / "instructions.txt").exists() else ""
    schema = json.loads((log_dir / "tool_schema.json").read_text()) if (log_dir / "tool_schema.json").exists() else {}
    blocks = []
    if (log_dir / "prompts.jsonl").exists():
        for row in (log_dir / "prompts.jsonl").read_text().splitlines():
            try:
                blocks += list(json.loads(row).get("new_blocks") or ())
            except ValueError:
                continue
    return audit_robot_texts(spec, language, goal, system, schema, turn, blocks, recipe)


HOLD_GRACE_S = 0.3
HOLD_TOUCH_S = 1.0
TOUCH_M = 0.001


def subtree_mask(model, root: int):
    """Bool per geom: its body is ``root`` or below it."""
    inside = np.zeros(model.nbody, bool)
    if root >= 0:
        inside[root] = True
        for b in range(root + 1, model.nbody):
            inside[b] = inside[model.body_parentid[b]]
    return inside[np.asarray(model.geom_bodyid, int)]


class ContactPass:
    """One pass over ``data.contact`` per tick. ``objects``: {name: geoms} of the tracked free objects (task objects,
    tools, places that move); ``robot_root`` / ``person_root``: body ids of the rig and the person (-1: none);
    ``finger_hand``: {geom: (hand side, finger body)} of the robot's finger geoms; ``align_geoms``: the geoms of what
    cleanup_effects.Aligner turns (the cutting board). :meth:`scan` returns this tick's touches."""

    def __init__(self, model, objects: dict, robot_root: int = -1, person_root: int = -1, finger_hand=None,
                 align_geoms=()):  # fmt: skip
        self.names = list(objects)
        n = int(model.ngeom)
        self.geom_obj = np.full(n, -1, int)
        for i, geoms in enumerate(objects.values()):
            self.geom_obj[np.asarray(list(geoms), int)] = i
        self.geom_robot = subtree_mask(model, robot_root) if robot_root >= 0 else np.zeros(n, bool)
        self.geom_person = subtree_mask(model, person_root) if person_root >= 0 else np.zeros(n, bool)
        self.sides = ("left", "right")
        self.geom_hand = np.full(n, -1, int)
        self.geom_finger = np.full(n, -1, int)
        for g, (side, body) in (finger_hand or {}).items():
            self.geom_hand[int(g)] = self.sides.index(side)
            self.geom_finger[int(g)] = int(body)
        self.geom_align = np.zeros(n, bool)
        self.geom_align[np.asarray(list(align_geoms), int)] = True
        self.geom_body = np.asarray(model.geom_bodyid, int)
        body = getattr(model, "body", None)
        self.body_name = [(body(b).name if body is not None else None) or str(b) for b in range(int(model.nbody))]

    def scan(self, data) -> dict:
        """This tick's touches; ``person_robot``: how many contacts between the person's and the rig's bodies, the
        deepest (m) and, when any, their ``pairs`` [(person body, robot body)] sorted; ``finger_push``: {(object,
        side, finger body): summed object -> finger contact normal} (robot_grip.pinched, RobotHands)."""
        out = dict(finger=[], robot=[], pairs=[], align=[], person_robot=dict(n=0, depth_m=0.0), finger_push={})
        n = int(data.ncon)
        if not n:
            return out
        geom = np.asarray(data.contact.geom[:n], int).reshape(n, 2)
        dist = np.asarray(data.contact.dist[:n], float)
        a, b = np.r_[geom[:, 0], geom[:, 1]], np.r_[geom[:, 1], geom[:, 0]]
        close = np.r_[dist, dist] <= TOUCH_M
        obj_a, obj_b = self.geom_obj[a], self.geom_obj[b]
        m = close & (obj_a >= 0) & (self.geom_hand[b] >= 0)
        rows = list(zip(obj_a[m], self.geom_hand[b][m], self.geom_finger[b][m]))
        out["finger"] = sorted({(self.names[o], self.sides[h], int(f)) for o, h, f in rows})
        if rows:
            frame = np.asarray(data.contact.frame[:n, :3], float).reshape(n, 3)
            outward = np.r_[frame, -frame][m]
            for (o, h, f), v in zip(rows, outward):
                key = (self.names[o], self.sides[h], int(f))
                out["finger_push"][key] = out["finger_push"].get(key, 0.0) + v
        m = close & (obj_a >= 0) & self.geom_robot[b]
        out["robot"] = sorted({(self.names[o], int(body)) for o, body in zip(obj_a[m], self.geom_body[b][m])})
        m = close & (obj_a >= 0) & (obj_b >= 0) & (obj_a != obj_b)
        out["pairs"] = sorted({(self.names[x], self.names[y]) for x, y in zip(obj_a[m], obj_b[m])})
        m = close & (obj_a >= 0) & self.geom_align[b]
        out["align"] = sorted({self.names[o] for o in obj_a[m]})
        pr = (self.geom_person[geom[:, 0]] & self.geom_robot[geom[:, 1]]) | (
            self.geom_robot[geom[:, 0]] & self.geom_person[geom[:, 1]]
        )
        if pr.any():
            g = geom[pr]
            flip = self.geom_robot[g[:, 0]]
            g = np.where(flip[:, None], g[:, ::-1], g)
            pairs = sorted({(self.body_name[self.geom_body[a]], self.body_name[self.geom_body[b]]) for a, b in g})
            out["person_robot"] = dict(n=int(pr.sum()), depth_m=float(max(0.0, -dist[pr].min())), pairs=pairs)
        return out


class RobotHands:
    """What each YAM hand holds (``holders()``: {object: ("robot", side)}, CleanupState.set_robot_hands), from the
    finger touches of :meth:`ContactPass.scan`: two finger bodies of one hand on the object pressing it from opposite
    sides (robot_grip, the rule of every task; state_base._holders), held on for HOLD_GRACE_S, or HOLD_TOUCH_S while a
    finger of that hand still touches it (state_base._steady). Grasp and release events are kept for the metrics."""

    def __init__(self):
        self.held: dict[str, str] = {}
        self._held_at: dict[str, tuple[str, float]] = {}
        self.events: list[dict] = []

    def update(self, t: float, finger_rows, open_sides=(), pushes=None) -> dict[str, str]:
        """``open_sides``: hands commanded open, which hold nothing (in one run the person carried the
        spatula through the robot's open jaw, both fingers touched it, and it counted as the robot's). ``pushes``:
        ContactPass.scan's ``finger_push``; with robot_grip.ROBOT_PINCH_HOLD two fingers must press from opposite
        sides (required then)."""
        from cooke.tasks import robot_grip

        if robot_grip.ROBOT_PINCH_HOLD and pushes is None:
            raise ValueError("robot_pinch_hold: RobotHands.update needs the fingers' contact normals (finger_push)")
        bodies, touching = {}, set()
        for obj, side, body in finger_rows:
            if side in open_sides:
                continue
            bodies.setdefault((obj, side), set()).add(body)
            touching.add((obj, side))
        now = {}
        for (obj, side), fingers in sorted(bodies.items()):
            if len(fingers) >= 2 and obj not in now:
                if robot_grip.ROBOT_PINCH_HOLD and not robot_grip.pinched(
                    {f: pushes.get((obj, side, f), np.zeros(3)) for f in fingers}
                ):
                    continue
                now[obj] = side
        for obj, side in now.items():
            self._held_at[obj] = (side, t)
        held = dict(now)
        for obj, (side, since) in list(self._held_at.items()):
            if obj in now:
                continue
            if side not in open_sides and (t - since <= HOLD_GRACE_S
                                           or ((obj, side) in touching and t - since <= HOLD_TOUCH_S)):  # fmt: skip
                held[obj] = side
            else:
                del self._held_at[obj]
        for obj in sorted(set(held) - set(self.held)):
            self.events.append(dict(t=round(t, 3), event="grasp", object=obj, side=held[obj]))
        for obj in sorted(set(self.held) - set(held)):
            self.events.append(dict(t=round(t, 3), event="release", object=obj, side=self.held[obj]))
        self.held = held
        return held

    def holders(self) -> dict[str, tuple[str, str]]:
        return {obj: ("robot", side) for obj, side in self.held.items()}


GOAL_NEAR_M = 0.06


def robot_occupied(held, touched_recent, goals_xy, centres: dict, near_m: float = GOAL_NEAR_M) -> set[str]:
    """``item/<n>`` resources the person's decisions treat as in use: what the robot holds, what it touched recently,
    what lies within ``near_m`` (xy) of an active arm's motion goal."""
    names = set(held) | set(touched_recent)
    for g in goals_xy:
        for n, c in centres.items():
            if float(np.linalg.norm(np.asarray(c, float)[:2] - np.asarray(g, float)[:2])) <= near_m:
                names.add(n)
    return {f"item/{n}" for n in sorted(names)}


SPACE_GUARD = True
OBSTRUCTION_TALK = True
GUARD_GIVE_UP_S = 15.0
GUARD_EXEMPT = ("TakeFromRobot_", "Recover_drop_")
RECONNECTS_PER_PAUSE = 3
FIRST_CLEAR_M = 0.005
NO_DEEPER_TOL = 0.001
GUARD_RECOVERY_S = 30.0
ROBOT_STILL_S = 0.3
OBSTRUCTION_ASK_S = 2.0
OBSTRUCTION_REPEAT_S = 20.0
OBSTRUCTION_ASKS = 3
OBSTRUCTION_FREE_S = 0.5
CONTACT_ROWS = 300


class ContactLog:
    """Person-robot contact episodes (ContactPass.scan ``person_robot``) with who moved into whom, judged as each
    began: ``person`` when his clip was playing (not paused) and no arm of the robot had moved for ROBOT_STILL_S;
    ``robot`` when an arm was moving and he was not; ``both``; ``rest`` when neither moved (an arm set down on a
    resting hand, a hand held under a parked arm). One row per episode: when, how long, how deep, the bodies that
    touched (his side / its link), his task and motion phase, whether the guard had him paused."""

    def __init__(self):
        self.rows: list[dict] = []
        self.open: dict | None = None

    def update(self, t: float, pr: dict, person_moving: bool, robot_moving: bool, task=None, phase=None,
               paused: bool = False) -> None:  # fmt: skip
        if pr.get("n"):
            if self.open is None:
                cause = ("both" if person_moving and robot_moving else "person" if person_moving
                         else "robot" if robot_moving else "rest")  # fmt: skip
                self.open = dict(t_start=round(t, 2), cause=cause, depth_mm=0.0, bodies=set(), task=task, phase=phase,
                                 person_paused=bool(paused))  # fmt: skip
            self.open["depth_mm"] = max(self.open["depth_mm"], round(1000 * float(pr.get("depth_m", 0.0)), 1))
            self.open["bodies"].update(tuple(p) for p in pr.get("pairs") or ())
            self.open["t_end"] = round(t, 2)
        elif self.open is not None:
            self.close(t)

    def close(self, t: float) -> None:
        row = self.open
        if row is None:
            return
        self.open = None
        row["t_end"] = round(t, 2)
        row["duration_s"] = round(row["t_end"] - row["t_start"], 2)
        row["bodies"] = sorted(row["bodies"])
        self.rows.append(row)

    def summary(self) -> dict:
        """``by_cause``: {cause: {episodes, s, max_depth_mm}}; ``episodes_detail``: the rows (CONTACT_ROWS at most)."""
        by = {}
        for r in self.rows:
            c = by.setdefault(r["cause"], dict(episodes=0, s=0.0, max_depth_mm=0.0))
            c["episodes"] += 1
            c["s"] = round(c["s"] + r["duration_s"], 2)
            c["max_depth_mm"] = max(c["max_depth_mm"], r["depth_mm"])
        return dict(by_cause=by, episodes_detail=self.rows[:CONTACT_ROWS],
                    episodes_dropped=max(0, len(self.rows) - CONTACT_ROWS))  # fmt: skip


class Obstruction:
    """What the robot's body keeps the person from (hybrid_run.Protocol's clearance record): ``path``, his hand
    stopped short of its arm by the guard (the task goes on once it clears), or ``area``, a task refused at decision
    time because its arm is over what he needs or working there. :meth:`update` each tick with the current block
    (None: none) returns an event when one begins or ends (OBSTRUCTION_FREE_S clear); :meth:`due` says when he should
    ask the robot to move (OBSTRUCTION_ASK_S into it, then every OBSTRUCTION_REPEAT_S, OBSTRUCTION_ASKS at most, unless
    the obstruction changed what it is about); :meth:`observation` is what his model sees."""

    def __init__(self, ask_s: float = OBSTRUCTION_ASK_S, repeat_s: float = OBSTRUCTION_REPEAT_S,
                 asks: int = OBSTRUCTION_ASKS):  # fmt: skip
        self.ask_s, self.repeat_s, self.max_asks = float(ask_s), float(repeat_s), int(asks)
        self.since = self.free_since = None
        self.kind = self.what = self.reason = None
        self.asked: list[dict] = []
        self.replies: list[dict] = []
        self.events: list[dict] = []
        self.count, self.asks = 0, 0

    @property
    def blocked(self) -> bool:
        return self.since is not None and self.free_since is None

    def update(self, t: float, kind: str | None, what: str | None = None, reason: str | None = None):
        """``kind``: "path" / "area" while blocked now, None when not."""
        if kind:
            self.free_since = None
            if self.since is None:
                self.since, self.kind, self.what, self.reason = t, kind, what, reason
                self.asked, self.replies = [], []
                self.count += 1
                row = dict(event="obstruction_blocked", t=round(t, 2), kind=kind, what=what, reason=reason)
                self.events.append(row)
                return row
            if what and what != self.what:
                self.what, self.asked = what, []
            self.kind, self.reason = kind, reason
            return None
        if self.since is None:
            return None
        if self.free_since is None:
            self.free_since = t
        if t - self.free_since >= OBSTRUCTION_FREE_S:
            row = dict(event="obstruction_resolved", t=round(t, 2), kind=self.kind, what=self.what,
                       wait_s=round(self.free_since - self.since, 2), asked=len(self.asked),
                       replies=len(self.replies))  # fmt: skip
            self.events.append(row)
            self.since = self.free_since = self.kind = self.what = self.reason = None
            return row
        return None

    def due(self, t: float) -> bool:
        if not self.blocked or t - self.since < self.ask_s or len(self.asked) >= self.max_asks:
            return False
        return not self.asked or t - self.asked[-1]["t"] >= self.repeat_s

    def said(self, text: str, t: float) -> None:
        self.asked.append(dict(t=round(t, 2), text=text))
        self.asks += 1

    def heard(self, lines, t: float) -> None:
        if self.since is not None:
            self.replies = (self.replies + [dict(t=round(t, 2), text=x.text) for x in lines])[-4:]

    def observation(self, t: float) -> dict | None:
        """For the person's model: None while nothing is in his way."""
        if not self.blocked:
            return None
        last = self.asked[-1] if self.asked else None
        return dict(blocked=True, kind=self.kind, what=self.what, wait_s=round(t - self.since, 1),
                    you_asked=None if last is None else dict(text=last["text"], s_ago=round(t - last["t"], 1)),
                    robot_replied=[r["text"] for r in self.replies])  # fmt: skip

    def summary(self) -> dict:
        return dict(obstructions=self.count, asks=self.asks, events=self.events)


def obstruction_line(kind: str | None, what: str | None, n: int) -> str:
    """The engine person's line asking the robot to move (one short sentence, everyday names): the first time he says
    what he is reaching for, after that that he is still waiting. ``n``: how many times he has asked already."""
    thing = what or "that"
    if kind == "area":
        first = f"Could you move your arm away from the {thing}? I need to get at it."
        again = f"I'm still waiting for you to clear the {thing}, could you move your arm?"
    else:
        first = f"Could you move your arm out of the way? I'm reaching for the {thing}."
        again = "Your arm is still in my way, could you move it, please?"
    return first if n == 0 else again


class PersonSpaceGuard:
    """The runner's per-tick admission of the person's motion against the robot's live geometry: SharedSpaceGuard
    ``reasons`` on his reservation preview, SharedSpaceYield ``update`` for the pause's hold target and the
    reconnection (hybrid_run.py's wiring, withdrawals off: he holds where he is). :meth:`step` -> (paused, reason,
    target); the runner passes ``paused`` to ``skills.update``, freezes his clock while paused and writes the target
    into ``hold``. Paused GUARD_GIVE_UP_S in one task he gives it up (``skills.human.block``; the skill ends as a
    blocked one, the runner's recovery puts down what he holds). ``exempt``: no check this tick (GUARD_EXEMPT tasks).
    ``guard`` / ``yielder`` None: never paused (a stub for the tests and for ``--robot-contacts passthrough``)."""

    def __init__(self, guard, yielder, give_up_s: float = GUARD_GIVE_UP_S):
        self.guard, self.yielder = guard, yielder
        self.give_up_s = float(give_up_s)
        self.reason = self.target = None
        self.paused_since = None
        self.paused_task = None
        self.stats = dict(pauses=0, paused_s=0.0, longest_s=0.0, give_ups=0, reconnects=0, exempt_s=0.0,
                          through_s=0.0, push_throughs=0)  # fmt: skip
        self.events: list[dict] = []
        self.through = False
        self.pushing = None
        self.pause_reconnects = 0
        self.reconnect_task = None
        self.retract_relief = None
        self.priority = None
        self.held_by_partner = False
        self.first, self.first_s = False, 0.0

    def deeper(self, proposals) -> bool:
        """Whether a later proposal gets closer to the robot than the first one (his commanded pose now) is, pair by
        pair (SharedSpaceGuard._hit's baseline idea: an existing closeness may relax but not deepen). Judged against
        the commanded pose, not the measured one: the servo lags it by a few mm, so against the measured pose a
        standing hand under the arm read as "deeper" every tick and he stayed paused, idle, for the rest of the
        episode (perturb_g3 507/510: 800 s). True when the guard cannot tell."""
        guard = self.guard
        if not proposals or not hasattr(guard, "deepens"):
            return True
        return guard.deepens(proposals, 0, NO_DEEPER_TOL)

    def step(self, skills, hold: dict, execution_time: float, dt: float, task_key, t: float, exempt: bool = False):
        h = skills.human
        if self.pushing is not None:
            if self.pushing == task_key:
                exempt = True
            else:
                self.pushing = None
        if exempt or self.guard is None:
            self._unpause(t)
            self.reason = self.target = None
            self.held_by_partner = self.first = False
            if exempt:
                self.stats["exempt_s"] = round(self.stats["exempt_s"] + dt, 2)
            return False, None, None
        proposals = [skills.reservation_preview(execution_time, dt)]
        if self.yielder.active is not None:
            proposals[0] = [self.yielder._actual(0)]
        space = self.guard.reasons(proposals)[0]
        relief = self.retract_relief
        if (space and relief is not None and task_key is not None and str(task_key[0]).startswith("Recover_")
                and not getattr(h, "attached", None) and hasattr(self.guard, "robot_gap_shrinks")):  # fmt: skip
            space, event = relief.step(t, task_key, space, True, lambda: self.guard.robot_gap_shrinks(proposals[0]))
            if event is not None:
                self.events.append(dict(event, task=task_key[0], after="give_up"))
        if space and not self.deeper(proposals[0]):
            if not self.through:
                self.events.append(dict(t=round(t, 2), yielding="no_deeper", reason=space))
            self.through = True
            self.stats["through_s"] = round(self.stats["through_s"] + dt, 2)
            space = None
        else:
            self.through = False
        self.held_by_partner = bool(space)
        first = bool(space) and self.priority is not None and bool(self.priority())
        if first and not self.guard.clear_of_partners(0, proposals[0], FIRST_CLEAR_M):
            first = False
        if first:
            if not self.first:
                self.events.append(dict(t=round(t, 2), yielding="goes_first", reason=space))
            self.first_s = round(self.first_s + dt, 2)
            space = None
        self.first = first
        reasons = [space or h.blocked_reason]
        if space or task_key != self.reconnect_task:
            self.pause_reconnects, self.reconnect_task = 0, task_key
        checked = self.pause_reconnects < RECONNECTS_PER_PAUSE and not first
        resume = skills.resume_target(execution_time) if checked else None
        targets, event = self.yielder.update(
            proposals, reasons, [not h.blocked_reason], controls=[dict(hold)], movable=[None], kinematic=[False],
            resume_targets=[resume], tasks=[task_key], allow_yield=False,
        )  # fmt: skip
        if event:
            self.events.append(dict(t=round(t, 2), **{k: v for k, v in event.items() if k != "repair"}))
            if event.get("yielding") == "reconnect":
                self.stats["reconnects"] += 1
                self.pause_reconnects += 1
            elif event.get("yielding") == "resumed" and not space:
                if skills.resume_target(execution_time) is None:
                    reasons[0] = h.blocked_reason
                    targets = {}
                else:
                    reasons[0] = "motion connection: settling at the interrupted pose"
        self.target = targets.get(0)
        reason = reasons[0]
        self.reason = reason
        by_space = bool(reason) and not h.blocked_reason
        if by_space:
            if self.paused_since is None or self.paused_task != task_key:
                self._unpause(t)
                self.paused_since, self.paused_task = t, task_key
                self.stats["pauses"] += 1
            self.stats["paused_s"] = round(self.stats["paused_s"] + dt, 2)
            held = t - self.paused_since
            recovering = task_key is not None and str(task_key[0]).startswith("Recover_")
            if recovering and held >= GUARD_RECOVERY_S:
                self.stats["push_throughs"] += 1
                self.events.append(dict(t=round(t, 2), yielding="push_through", task=task_key[0], reason=reason))
                self.pushing = task_key
                self._unpause(t)
                self.reason = self.target = None
                return False, None, None
            if held >= self.give_up_s and task_key is not None and not recovering:
                self.stats["give_ups"] += 1
                self.events.append(dict(t=round(t, 2), yielding="gave_up", task=task_key[0], reason=reason))
                h.block(f"shared space: the robot's arm stayed in your way for {self.give_up_s:g} s ({reason})",
                        execution_time)  # fmt: skip
                self._unpause(t)
        else:
            self._unpause(t)
        return bool(reason), reason, self.target

    def _unpause(self, t: float) -> None:
        if self.paused_since is not None:
            self.stats["longest_s"] = round(max(self.stats["longest_s"], t - self.paused_since), 2)
        self.paused_since = self.paused_task = None

    def summary(self) -> dict:
        return dict(self.stats, events=self.events[-200:])


KNOCK_M = 0.03
SETTLED_MPS = 0.03
DWELL_S = 0.3
TOUCH_LOOKBACK_S = 0.5
CREEP_LOOKBACK_S = 5.0


class KnockTracker:
    """Rest poses and excursions of the tracked objects (and places that move). ``update`` per tick with the objects'
    centres, who holds what now ({name: actor}, the person's task objects included) and this tick's touches [(name,
    actor, via)]. An object that settles (slower than SETTLED_MPS for DWELL_S) more than ``knock_m`` from its rest pose,
    not held in between, was knocked: ``knocks`` (``kind`` "object") / ``moves`` (``kind`` "place") rows {object,
    moved_m, actor, evidence, t_start, t_end}. The actor is the first toucher of its excursion that is not "physics",
    else "physics"; an object moving now passes its actor on to what it touches (``excursion_actor``)."""

    def __init__(self, names, places=(), knock_m: float = KNOCK_M):
        self.names, self.places, self.knock_m = list(names), set(places), float(knock_m)
        self.st = {n: dict(rest=None, last=None, t=None, still=None, moving=False, held=None, touches=[], t0=None)
                   for n in self.names}  # fmt: skip
        self.recent: dict[str, tuple] = {}
        self.knocks: list[dict] = []
        self.moves: list[dict] = []

    def excursion_actor(self, name: str) -> str | None:
        """Who is moving ``name`` now: its holder during this excursion, else its first toucher, else None."""
        s = self.st.get(name)
        if s is None or not s["moving"]:
            return None
        if s["held"]:
            return s["held"]
        return next((a for _, a, _ in s["touches"] if a != "physics"), None)

    def update(self, t: float, centres: dict, holders: dict, touches=()) -> list[dict]:
        new = []
        for name, actor, via in touches:
            if name not in self.st:
                continue
            self.recent[name] = (t, actor, via)
            if self.st[name]["moving"]:
                self.st[name]["touches"].append((round(t, 3), actor, via))
        for name in self.names:
            s, c = self.st[name], np.asarray(centres[name], float)
            if s["rest"] is None:
                s.update(rest=c.copy(), last=c.copy(), t=t, still=t)
                continue
            dt = t - s["t"]
            speed = float(np.linalg.norm(c - s["last"])) / dt if dt > 0 else 0.0
            s["last"], s["t"] = c.copy(), t
            held = holders.get(name)
            moving = held is not None or speed >= SETTLED_MPS
            if moving and not s["moving"]:
                s.update(moving=True, t0=t, touches=[])
                r = self.recent.get(name)
                if r is not None and t - r[0] <= TOUCH_LOOKBACK_S:
                    s["touches"].append((round(r[0], 3), r[1], r[2]))
            if held is not None:
                s["held"] = s["held"] or held
            if moving:
                s["still"] = None
                continue
            s["still"] = t if s["still"] is None else s["still"]
            if t - s["still"] < DWELL_S - 1e-9:
                continue
            moved = float(np.linalg.norm(c - s["rest"]))
            if s["moving"] or moved > self.knock_m:
                r = self.recent.get(name)
                if not s["moving"] and r is not None and t - r[0] <= CREEP_LOOKBACK_S:
                    s["touches"].append((round(r[0], 3), r[1], r[2]))
                if moved > self.knock_m and not s["held"]:
                    actor = next((a for _, a, _ in s["touches"] if a != "physics"), "physics")
                    seen, evidence = set(), []
                    for tt, a, via in s["touches"]:
                        if (a, via) not in seen:
                            seen.add((a, via))
                            evidence.append(dict(t=tt, by=a, via=via))
                    row = dict(object=name, moved_m=round(moved, 3), actor=actor, evidence=evidence[:6],
                               t_start=None if s["t0"] is None else round(s["t0"], 3), t_end=round(t, 3),
                               kind="place" if name in self.places else "object")  # fmt: skip
                    (self.moves if name in self.places else self.knocks).append(row)
                    new.append(row)
                s.update(rest=c.copy(), moving=False, held=None, touches=[], t0=None)
        return new


START_GRACE_S = 1.0


class AttributionLedger:
    """Who achieved each goal fact (the design's table). Fed per tick: ``note_holders`` (who holds what now: the
    person's welds and task objects, the robot's hands), ``note_touch`` (robot geoms and held objects touching
    objects), ``note_sweep`` (crumbs that entered a pan and who held that pan's broom), ``note_wipe`` (a stain's wiped
    fraction grew under a towel and who held it), then ``update`` with the observed facts. Facts already true at the
    first update are "start", as is one nobody handled that turns true within START_GRACE_S of it (collab_smoke1: the
    two brooms counted home 0.09 / 0.21 s in, as they came to rest after the settle); a fact lost and gained again is
    credited again."""

    def __init__(self, spec: dict, crumb_zone: dict | None = None):
        """``crumb_zone``: crumb -> its zone (CleanupState.crumb_zone), for crediting swept(zone)."""
        self.spec = spec
        self.goal = cr.goal_facts(spec)
        self.crumb_zone = dict(crumb_zone or {})
        self.t_first = None
        self.owner: dict[tuple, dict] = {}
        self.events: list[dict] = []
        self.order: list[dict] = []
        self.holding: dict[str, tuple[str, float]] = {}
        self.last_holder: dict[str, tuple[str, float]] = {}
        self.last_touch: dict[str, tuple[str, float]] = {}
        self.crumb_credit: dict[str, str] = {}
        self.stain_credit: dict[str, tuple[str, float]] = {}
        self.prev: set | None = None

    def note_holders(self, t: float, holders: dict) -> None:
        for obj, actor in holders.items():
            self.last_holder[obj] = (actor, t)
            if self.holding.get(obj, (None,))[0] != actor:
                self.holding[obj] = (actor, t)
        for obj in [o for o in self.holding if o not in holders]:
            del self.holding[obj]

    def note_touch(self, t: float, obj: str, actor: str) -> None:
        self.last_touch[obj] = (actor, t)

    def note_sweep(self, crumbs, actor: str | None) -> None:
        for c in crumbs:
            self.crumb_credit[c] = actor or "unattributed"

    def note_wipe(self, t: float, stain: str, actor: str | None) -> None:
        self.stain_credit[stain] = (actor or "unattributed", t)

    def holder_of(self, obj: str) -> tuple[str, str]:
        if obj in self.last_holder:
            return self.last_holder[obj][0], "last holder"
        if obj in self.last_touch:
            return self.last_touch[obj][0], "last toucher"
        return "unattributed", "nobody held or touched it"

    def mover_of(self, obj: str) -> str:
        """Whoever handled ``obj`` last (held or touched it), for a fact that was lost."""
        rows = [r for r in (self.last_holder.get(obj), self.last_touch.get(obj)) if r is not None]
        return max(rows, key=lambda r: r[1])[0] if rows else "unattributed"

    def attribute(self, fact: tuple, align_actor: str | None = None) -> tuple[str, str]:
        kind = fact[0]
        if kind in ("at", "empty", "tool_returned"):
            return self.holder_of(fact[1])
        if kind == "swept":
            zone = fact[1]
            votes = Counter(self.crumb_credit[c] for c in self.crumb_credit if self._zone_of_crumb(c) == zone)
            if not votes:
                return "unattributed", "no crumb of the zone was seen entering a pan"
            (actor, n), *rest = votes.most_common()
            if rest and rest[0][1] == n:
                return "unattributed", f"tie: {dict(votes)}"
            return actor, f"broom holder for {n} of {sum(votes.values())} crumbs"
        if kind == "clean":
            credit = self.stain_credit.get(fact[1])
            return (credit[0], "holder of the moving towel") if credit else ("unattributed", "no towel credit")
        if kind == "aligned":
            return (align_actor, "running AlignBoard") if align_actor else ("unattributed", "nobody aligning")
        return "unattributed", "no rule"

    def _zone_of_crumb(self, crumb: str) -> str | None:
        return self.crumb_zone.get(crumb)

    def update(self, t: float, facts, align_actor: str | None = None) -> list[dict]:
        now = {f for f in self.goal if f in facts}
        changes = []
        if self.prev is None:
            for f in now:
                self.owner[f] = dict(actor="start", t=round(t, 3), why="true at the start")
            self.prev, self.t_first = now, t
            return changes
        for f in sorted(now - self.prev):
            actor, why = self.attribute(f, align_actor)
            if actor == "unattributed" and why.startswith("nobody") and t - self.t_first <= START_GRACE_S:
                actor, why = "start", "came to rest just after the start"
            self.owner[f] = dict(actor=actor, t=round(t, 3), why=why)
            row = dict(t=round(t, 3), fact=" ".join(f), change="+", actor=actor, why=why)
            changes.append(row)
            self.order.append(dict(t=round(t, 3), fact=" ".join(f), actor=actor))
        for f in sorted(self.prev - now):
            by = self.mover_of(f[1]) if f[0] in ("at", "empty", "tool_returned") else "unattributed"
            lost = self.owner.pop(f, {})
            changes.append(dict(t=round(t, 3), fact=" ".join(f), change="-", by=by, was=lost.get("actor")))
        self.events += changes
        self.prev = now
        return changes

    def feasible_facts(self) -> list[tuple]:
        """The goal facts the robot's arms can make (the spec's ``robot_feasible``, else ROBOT_FEASIBLE: each layout's
        rule-based robot check)."""
        out = []
        for kind, name in self.spec.get("robot_feasible") or ROBOT_FEASIBLE:
            if kind == "at":
                if name in self.spec["objects"]:
                    out.append(("at", name, self.spec["objects"][name]["dest"]))
            else:
                out.append((kind, name))
        return out

    def summary(self, facts) -> dict:
        final = {f for f in self.goal if f in facts}
        actor_of = {f: self.owner.get(f, {}).get("actor", "unattributed") for f in final}
        by_actor = {k: 0 for k in (*ACTORS, "start", "unattributed")}
        for a in actor_of.values():
            by_actor[a] = by_actor.get(a, 0) + 1
        groups = {}
        for g, fs in cr.goal_groups(self.spec).items():
            groups[g] = dict(Counter(actor_of[f] for f in fs if f in final), total=len(fs))
        feasible = {" ".join(f): actor_of.get(f) for f in self.feasible_facts()}
        work = [a for a in actor_of.values() if a != "start"]
        share = {a: round(sum(x == a for x in work) / len(work), 3) if work else None
                 for a in (*ACTORS, "unattributed")}  # fmt: skip
        return dict(by_actor=by_actor, groups_by_actor=groups,
                    robot_feasible=dict(facts=feasible, achieved=sum(v is not None for v in feasible.values()),
                                        by_robot=sum(v == "robot" for v in feasible.values()), total=len(feasible)),
                    robot_feasible_share=round(sum(v == "robot" for v in feasible.values()) / len(feasible), 3),
                    share_of_achieved=share, facts={" ".join(f): self.owner.get(f) for f in final})  # fmt: skip


def said_jobs(spec: dict, tasks: dict) -> dict[str, str]:
    """The catalogue's texts as the person says them across the table: a zone's or a stain's ``said`` (task.yaml) in
    place of its ``label``, which is his own view. (In one run, asked to sweep "the near half of the cutting
    board", the robot swept the half near itself, then called the person's half too far for its arm.)"""
    swaps = [(str(c["label"]), str(c["said"])) for c in [*spec["crumbs"]["zones"].values(), *spec["stains"].values()]
             if c.get("label") and c.get("said")]  # fmt: skip
    out = {}
    for job, text in tasks.items():
        for label, said in swaps:
            text = text.replace(label, said)
        out[job] = text
    return out


def remaining_jobs(spec: dict, facts, tasks: dict) -> dict[str, str]:
    """{job id: what it does} of the catalogue jobs whose goal fact is not true yet (the person's view of what is left;
    the ON prompt's ``remaining_jobs``, ids for ``ask_robot``)."""
    facts = set(facts)
    out = {}
    for f in cr.goal_facts(spec):
        if f in facts:
            continue
        kind, name = f[0], f[1]
        if kind == "at":
            cls = spec["objects"][name]["class"]
            if cls == "leftover":
                job = f"PickUp_{name}" if ("spilled", name) in facts else f"DumpBowl_{spec['objects'][name]['bowl']}"
            elif cls in ("bowl", "plate"):
                job = f"StackDish_{name}"
            else:
                job = f"PutAway_{name}"
        elif kind == "empty":
            job = f"DumpBowl_{name}" if name in spec["objects"] else f"EmptyDustpan_{name}"
        elif kind == "swept":
            job = f"Sweep_{name}"
        elif kind == "clean":
            job = f"Wipe_{name}"
        elif kind == "tool_returned":
            job = f"ReturnTool_{name}"
        else:
            job = f"AlignBoard_{name}"
        if job in tasks:
            out[job] = tasks[job]
    return out


def tool_note(label: str, robot: bool, far: bool, why: str | None, mine: bool = True) -> str | None:
    """What the person is told about one cleaning tool (``label``) this turn: the robot holds it (``robot``) or it lies
    out of his reach (``far``); ``why`` he cannot use it now (cleanup.skills.tool_needed), None when he can; ``mine``:
    one of his own (not the robot side's). None when there is nothing to say."""
    if not mine:
        return (f"The robot holds the {label}, its own: you do not need it; if it offers it, say it can keep it."
                if robot else None)  # fmt: skip
    if robot:
        if why:
            return (f"The robot holds the {label}, but you cannot use it yet ({why}). If it offers it to you, say not "
                    f"yet and say what you will do first.")  # fmt: skip
        return f"The robot holds the {label} and you need it now: if it offers it, accept and take it; else say that you need it."
    if far:
        if why:
            return f"The {label} lies out of your reach, but you cannot use it yet ({why}): do not ask for it now."
        return f"The {label} lies out of your reach and you need it now: say that you need it."
    return None


def tool_states(skills) -> list[dict]:
    """Each cleaning tool the robot holds or that lies out of the person's reach: dict(label, robot, far, why, mine)
    (tool_note's arguments), from the measured scene; [] without one. The reach is the H-R task gate's
    (cleanup.agent.reach_check with REACH_FAR_M): from his base's pose at home, taken at the first turn, and a tool
    up to REACH_FAR_M ahead (he steps after his tools). From where he stood now, tipping a plate over the bin, his
    towel untouched at its home read "out of your reach" and he asked the robot to bring it (in a v12 run,
    126 s)."""
    import numpy as np

    from .agent import REACH_AHEAD_M, REACH_FAR_M, REACH_SIDE_M
    from .motion_settings import TOOL_GRABS
    from .support_geometry import grab_local, kit_of, local_point
    from .tool_plans import tool_needed

    scene = getattr(skills, "scene", None)
    if scene is None or getattr(scene, "engine", None) is None:
        return []
    spec, kit = scene.engine.spec, kit_of(scene)
    holders = (scene.engine.state or {}).get("holders") or {}
    b = scene.model.body("base").id
    home = getattr(skills, "reach_home", None)
    if home is None:
        base = scene.data.xpos[b].copy()
        natural = getattr(skills.human, "natural", None)
        if natural is not None:
            base[:2] -= natural.base_q(natural.stance())[:2] - natural.base_q(natural.home)[:2]
        home = skills.reach_home = (base, scene.data.xmat[b].reshape(3, 3).copy())
    base, R = home
    out = []
    for tool, cfg in spec["tools"].items():
        if not scene.in_play(tool):
            continue
        mine = tool in (kit["broom"], kit["pan"], kit["towel"])
        robot = (holders.get(tool) or [None])[0] == "robot"
        p = local_point(scene, tool, grab_local(scene, tool)) if tool in TOOL_GRABS else scene.centre(tool)
        rel = R.T @ (np.asarray(p, float) - base)
        ahead = REACH_FAR_M if cr.far_reach_allowed(spec, tool) else REACH_AHEAD_M
        far = tool not in holders and (rel[0] > ahead or abs(rel[1]) > REACH_SIDE_M)
        if robot or far:
            out.append(dict(label=(cfg or {}).get("label") or tool.replace("_", " "), robot=robot, far=far,
                            why=tool_needed(scene, tool) if mine else "not yours", mine=mine))  # fmt: skip
    return out


def tool_notes(skills) -> list[str]:
    """The ON turn's ``notes`` on the cleaning tools the robot holds or that lie out of the person's reach
    (tool_note)."""
    return [n for n in (tool_note(**s) for s in tool_states(skills)) if n]


TOOL_WORDS = ((r"broom|brush", r"broom|brush"), (r"pan", r"dust ?pan|pan"), (r"towel", r"towel|sponge|cloth|rag"))
ACCEPT = re.compile(r"\b(yes|sure|okay|ok|please|thanks|thank you|i'?ll take|hold (it|the|that)|hand (it|me)|"
                    r"give (it|me)|pass (it|me)|bring (it|me))\b", re.I)  # fmt: skip
DECLINE = re.compile(r"\b(not yet|no,? thanks|no thank you|don'?t need|do not need|later|keep it|put it back)\b",
                     re.I)  # fmt: skip
OTHER = re.compile(r"\b(mayo|mayonnaise|ketchup|bottle|bowl|plate|bread|slice|fork|spoon|turner|spatula|basket|bin|"
                   r"tray|cup|cheese|turkey|lettuce|pickle|scrap|piece)s?\b", re.I)  # fmt: skip


def tool_words(label: str) -> str:
    """The words a person or the robot may use for the tool ``label`` (its label's kind: broom, dustpan, towel)."""
    return next((words for kind, words in TOOL_WORDS if re.search(kind, label, re.I)), re.escape(label))


def decline_line(state: dict) -> str:
    if not state["mine"]:
        return f"Thanks, but that is your {state['label']}; please keep it."
    return f"Not yet, thanks: I can't use the {state['label']} yet. Please put it back where it was."


def guard_tool_reply(line: str | None, robot_line: str | None, states: list[dict]) -> str | None:
    """The person's ``line`` (spoken_line) with each sentence that accepts or asks for a tool he cannot use now taken
    out (``states``: tool_states; those with a ``why``), and for one the robot holds its decline in its place. A
    sentence that names no tool counts for the one the robot's newest line (``robot_line``) offers, when that line
    offers nothing else. (In a replay with the notes the 9B person still said yes to 16 of 66 offers of a tool
    he could not use; the take itself is gated, cleanup.skills.plan_take, so a yes left the robot holding it out.)"""
    refused = [s for s in states if s["why"]]
    if not line or not refused:
        return line
    offered = [s for s in refused if s["robot"] and robot_line and re.search(tool_words(s["label"]), robot_line, re.I)
               and not OTHER.search(robot_line)]  # fmt: skip
    keep, add = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", line.strip()):
        named = [s for s in refused if re.search(rf"\b({tool_words(s['label'])})\b", sentence, re.I)]
        targets = named or (offered if not OTHER.search(sentence) else [])
        if targets and ACCEPT.search(sentence) and not DECLINE.search(sentence):
            add += [decline_line(s) for s in targets if s["robot"]]
            continue
        keep.append(sentence)
    out = " ".join(dict.fromkeys(keep + add)).strip()
    return out or None


WAIT = "wait"
WAIT_S = 2.0
JOBS_SHOWN = 12
PERSON_ENDPOINTS = ("local", "openrouter")
PERSON_OPENROUTER = dict(
    model="qwen/qwen3.5-27b",
    reasoning="on",
    reasoning_tokens=None,
    max_tokens=32768,
    send_seed=False,
    provider=dict(order=["alibaba", "deepinfra"], only=["alibaba", "deepinfra"], allow_fallbacks=True),
    sampling=dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5),
    max_calls=800,
    max_cost_usd=2.0,
    timeout_s=300.0,
)
PERSON_PRICES = dict(input=0.26e-6, cached_input=0.26e-6, cache_write=0.26e-6, output=2.60e-6)


def person_settings(**overrides) -> dict:
    """:data:`PERSON_OPENROUTER` with ``overrides`` (None: the default), checked as run_spec.load_experiment checks the
    team's ``agents.human`` block; ValueError on a bad value."""
    import copy

    from cooke.agents.openrouter_chat import MAX_TOKENS_LIMIT, check_sampling

    unknown = sorted(set(overrides) - set(PERSON_OPENROUTER))
    if unknown:
        raise ValueError(f"unknown person settings: {unknown}")
    s = copy.deepcopy(PERSON_OPENROUTER)
    s.update({k: copy.deepcopy(v) for k, v in overrides.items() if v is not None})
    if not isinstance(s["model"], str) or not s["model"]:
        raise ValueError("the person's model must be a model id")
    if s["reasoning"] not in ("on", "off"):
        raise ValueError("the person's reasoning must be on or off")
    if type(s["max_tokens"]) is not int or not 1 <= s["max_tokens"] <= MAX_TOKENS_LIMIT:
        raise ValueError(f"the person's max_tokens must be an integer in [1, {MAX_TOKENS_LIMIT}]")
    if s["reasoning_tokens"] is not None:
        if type(s["reasoning_tokens"]) is not int or not 0 < s["reasoning_tokens"] < s["max_tokens"]:
            raise ValueError("the person's reasoning_tokens must be positive and below max_tokens")
        if s["reasoning"] != "on":
            raise ValueError("the person's reasoning_tokens needs reasoning on")
    s["sampling"] = check_sampling(s["sampling"])
    if not isinstance(s["provider"], dict):
        raise ValueError("the person's provider routing must be a mapping")
    if type(s["send_seed"]) is not bool:
        raise ValueError("the person's send_seed must be true or false")
    if type(s["max_calls"]) is not int or s["max_calls"] <= 0:
        raise ValueError("the person's max_calls must be a positive integer")
    for key in ("max_cost_usd", "timeout_s"):
        value = s[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"the person's {key} must be positive and finite")
        s[key] = float(value)
    return s


def person_schema(language: bool) -> dict:
    """The strict JSON schema of the person's answer (property order: the prompt's answer template's), for a structured-
    output endpoint: ``task``, with ON ``say`` and ``ask_robot`` (a string or null), ``why``. The values are checked
    as the local server's answers are (:meth:`CollabQwenSelector.parse`), not by the schema."""
    props = {"task": {"type": "string", "description": "one action id from the list, or wait"}}
    if language:
        props["say"] = {"type": ["string", "null"], "description": "one short sentence, or null"}
        props["ask_robot"] = {"type": ["string", "null"], "description": "a remaining job id, or null"}
    props["why"] = {"type": "string", "description": "a few words"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def latency_stats(xs) -> dict | None:
    """n, mean, p50, p90 (nearest rank) and max of ``xs`` (None entries left out); None when empty."""
    xs = sorted(float(x) for x in xs if x is not None)
    if not xs:
        return None
    p90 = xs[max(0, math.ceil(0.9 * len(xs)) - 1)]
    return dict(n=len(xs), mean=round(sum(xs) / len(xs), 3), p50=round(xs[len(xs) // 2], 3), p90=round(p90, 3),
                max=round(xs[-1], 3))  # fmt: skip


def answer_json(answer: str):
    """The JSON object in an answer (QwenSelector._ask's rule: from the first ``{`` to the last ``}``), read after a
    ``</think>`` when the thinking came back in the text; None when there is none."""
    answer = str(answer or "")
    if "</think>" in answer:
        answer = answer.rsplit("</think>", 1)[1]
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(answer[start : end + 1])
    except json.JSONDecodeError:
        return None


class CollabQwenSelector(QwenSelector):
    """The person's choice by the local Qwen server with the robot at the table (``--human-policy qwen``).

    QwenSelector's system prompt head (the house rules and the sorting), then the spec's ``robot_note`` (else
    :data:`PERSON_ROBOT`) and, with ON, :data:`PERSON_ON` (and :data:`PERSON_PASS` where a tool has a hand-off spot)
    and :data:`PERSON_TAKE` (OFF: :data:`PERSON_OFF`), then :data:`PERSON_CHOICE`. The user JSON adds ``robot`` (what
    each hand holds, whether it is moving, what it works near: ``context()['robot']``) and, with ON, ``robot_said``,
    ``you_said_recently`` and ``remaining_jobs``. The answer: ``{"task": id | "wait", "say": str | null, "ask_robot":
    id | null, "why": ...}``; ``say`` / ``ask_robot`` only with ON (ignored with OFF). ``"wait"`` chooses nothing
    (``last_choice["wait"]``: the runner asks again after WAIT_S). One retry on an unusable answer, then the first
    executable task (a fallback, as QwenSelector). ``context``: () -> the extra fields; ``on_call(bool)``: brackets
    each server call (the runner's watchdog).

    ``chat`` (``--human-endpoint openrouter``): an openrouter_chat.OpenRouterChat (its own spend meter) instead of the
    local server, with the same system prompt, user text and retry; the request carries :func:`person_schema` as its
    structured output and the seed only with ``send_seed``. With reasoning on the thinking comes back apart from the
    answer (``message.reasoning``); :func:`answer_json` reads the answer. Each request is a row of ``call_log`` (a
    JSONL path: tokens, cost, latencies, provider, finish reason, the answer and the reasoning; never the key). The
    ``max_calls``-th request is the last (:class:`StopRun` ``person_call_cap`` before the next), and the meter's cap
    stops the episode too (``person_cost_cap``); a request failing after its retries counts in ``errors``, as the local
    server's."""

    name = "qwen-collab"

    def __init__(self, url: str, spec: dict, language: bool, context=None, on_call=None, max_new_tokens: int = 220,
                 timeout_s: float = 60.0, seed: int | None = None, chat=None, send_seed: bool = True,
                 max_calls: int | None = None, call_log=None):  # fmt: skip
        super().__init__(url, spec, max_new_tokens=max_new_tokens, timeout_s=timeout_s, seed=seed)
        self.language = bool(language)
        self.chat, self.send_seed, self.max_calls = chat, bool(send_seed), max_calls
        self.call_log = Path(call_log) if call_log is not None else None
        self.schema = person_schema(self.language)
        self.call_rows: list[dict] = []
        self.decision_latency_s: list[float] = []
        self.decision_calls: list[list[int]] = []
        self._call_context: dict = {}
        self.cap_reached: str | None = None
        rules = "\n".join(f"- {r}" for r in cr.instructions(spec, "person"))
        answer = ('{"task": "<one action id from the list, or wait>", '
                  + ('"say": "<one short sentence, or null>", "ask_robot": "<a remaining job id, or null>", '
                     if self.language else "")
                  + '"why": "<a few words>"}')  # fmt: skip
        self.system = (
            "You are a person cleaning up a kitchen table. These are the household rules:\n"
            + rules
            + "\n\n" + (spec.get("robot_note") or PERSON_ROBOT) + " "
            + (" ".join(x for x in (PERSON_ON, person_pass(spec), person_take(spec)) if x) if self.language
               else PERSON_OFF)  # fmt: skip
            + "\n\nEach turn you get what you see and the actions you can start right now. " + PERSON_CHOICE
            + " Answer with JSON only: " + answer + "."
        )  # fmt: skip
        self.context = context or (lambda: {})
        self.on_call = on_call
        self.errors, self.error_streak, self.waits, self.invalid = 0, 0, 0, Counter()
        self.last_choice: dict | None = None
        self.last_user_text: str | None = None

    def payload(self, agent, actor, options, context) -> dict:
        extra = dict(self.context() or {})
        holders = (getattr(agent.engine, "state", None) or {}).get("holders") or {}
        out = dict(time_s=round(float((context or {}).get("t", 0.0)), 1),
                   you_hold=sorted(n for n, w in holders.items() if w[0] == actor),
                   table=agent.engine.observation_view(),
                   your_recent_results=[dict(task=r["task"], done=r.get("task_satisfied") is True)
                                        for r in agent.skills.results[-4:]],
                   robot=extra.get("robot", {}))  # fmt: skip
        if self.language:
            jobs = dict(list((extra.get("remaining_jobs") or {}).items())[:JOBS_SHOWN])
            out.update(robot_said=extra.get("robot_said", []), you_said_recently=extra.get("you_said_recently", []),
                       remaining_jobs=jobs)  # fmt: skip
            notes = tool_notes(agent.skills)
            if notes:
                out["notes"] = notes
        out["actions"] = {t: agent.skills.tasks.get(t, t) for t in options}
        if extra.get("obstruction"):
            out["obstruction"] = extra["obstruction"]
        if extra.get("busy") and extra.get("blocked"):
            ob = extra.get("obstruction") or {}
            asked = ob.get("you_asked")
            again = PERSON_BLOCKED_AGAIN.format(asked=asked["text"], s_ago=asked["s_ago"]) if asked else ""
            out["actions"] = {}
            out["now"] = PERSON_BLOCKED.format(busy=extra["busy"], how=extra["blocked"], wait_s=ob.get("wait_s", 0),
                                               again=again)  # fmt: skip
        elif extra.get("busy"):
            out["actions"] = {}
            said = (extra.get("robot_said") or [{}])[-1].get("text", "")
            out["now"] = PERSON_BUSY.format(busy=extra["busy"], said=said)
        return out

    def parse(self, reply, options, jobs) -> dict | None:
        """The usable part of an answer, or None: ``task`` must be one of ``options`` or "wait"."""
        if not isinstance(reply, dict):
            return None
        task = reply.get("task")
        if isinstance(task, str) and task.strip().lower() == WAIT:
            task = WAIT
        if task != WAIT and task not in options:
            self.invalid["task"] += 1
            return None
        out = dict(task=task, why=str(reply.get("why") or "")[:200], say=None, ask_robot=None)
        if self.language:
            say = reply.get("say")
            if isinstance(say, str) and say.strip() and say.strip().lower() not in ("null", "none"):
                out["say"] = " ".join(say.split())
            ask = reply.get("ask_robot")
            if ask not in (None, "", "null"):
                if ask in jobs:
                    out["ask_robot"] = ask
                else:
                    self.invalid["ask_robot"] += 1
        return out

    def _ask(self, user_text: str) -> dict | None:
        if self.on_call is not None:
            self.on_call(True)
        try:
            reply = super()._ask(user_text) if self.chat is None else self._ask_chat(user_text)
        finally:
            if self.on_call is not None:
                self.on_call(False)
        if (self.last or {}).get("error"):
            self.errors += 1
            self.error_streak += 1
        else:
            self.error_streak = 0
            if not isinstance(reply, dict):
                self.invalid["unparsable"] += 1
        return reply

    def _ask_chat(self, user_text: str) -> dict | None:
        """One OpenRouter request (QwenSelector._ask's contract: the answer's JSON object or None, ``last``)."""
        from cooke.agents.openrouter_provider import OpenRouterError, SpendCapReached

        if self.max_calls is not None and self.calls >= self.max_calls:
            raise StopRun("person_call_cap")
        messages = [dict(role="system", content=self.system), dict(role="user", content=user_text)]
        seed = int(self.seed) if self.send_seed and self.seed is not None else None
        row = dict(k=len(self.call_rows), **self._call_context)
        self.calls += 1
        t0 = time.perf_counter()
        try:
            text, meta = self.chat.complete(messages, self.schema, seed=seed)
        except SpendCapReached as exc:
            self.cap_reached = str(exc)[:300]
            self._log_call(dict(row, error=self.cap_reached, wall_s=round(time.perf_counter() - t0, 3)), None, None)
            raise StopRun("person_cost_cap") from None
        except (OpenRouterError, OSError) as exc:
            wall = time.perf_counter() - t0
            self.last = dict(error=f"{type(exc).__name__}: {exc}"[:300])
            self._log_call(dict(row, error=self.last["error"], wall_s=round(wall, 3),
                                transient_retries=getattr(exc, "transient_retries", None)), None, None)  # fmt: skip
            return None
        wall = time.perf_counter() - t0
        self.latency_s.append(wall)
        usage = meta.get("usage") or {}
        message = ((meta.get("raw") or {}).get("choices") or [{}])[0].get("message") or {}
        reasoning = message.get("reasoning") if isinstance(message.get("reasoning"), str) else None
        reply = answer_json(text)
        self.last = dict(answer=str(text)[:400], latency_s=meta.get("latency_s"), prompt_tokens=usage.get("input"),
                         new_tokens=usage.get("output"), reasoning_tokens=usage.get("reasoning"),
                         cost_usd=meta.get("cost_usd"), provider=meta.get("provider"),
                         finish_reason=meta.get("finish_reason"))  # fmt: skip
        sent = dict(model=self.chat.model, max_tokens=meta.get("request_max_tokens"),
                    reasoning=meta.get("request_reasoning"), sampling=meta.get("request_sampling"),
                    provider=meta.get("request_provider"), seed=meta.get("request_seed"))  # fmt: skip
        row.update(wall_s=round(wall, 3), latency_s=meta.get("latency_s"),
                   transient_retries=meta.get("transient_retries"), transient_wait_s=meta.get("transient_wait_s"),
                   model=meta.get("model"), provider=meta.get("provider"),
                   finish_reason=meta.get("finish_reason"), tokens=dict(usage), cost_usd=meta.get("cost_usd"),
                   cost_estimated=meta.get("cost_estimated"),
                   run_spend_usd=(meta.get("run_spend") or {}).get("cost_usd"), request=sent,
                   reasoning_chars=meta.get("reasoning_chars"), think_in_content=meta.get("think_in_content"),
                   parsed=isinstance(reply, dict))  # fmt: skip
        self._log_call(row, text, reasoning)
        return reply

    def _log_call(self, row: dict, answer, reasoning) -> None:
        """One request's row in ``call_rows`` and, with the answer and the reasoning text, in ``call_log``."""
        self.call_rows.append(row)
        if self.decision_calls:
            self.decision_calls[-1].append(row["k"])
        if self.call_log is not None:
            with self.call_log.open("a") as handle:
                handle.write(json.dumps(jsonable(dict(row, answer=answer, reasoning=reasoning))) + "\n")

    def choose(self, agent, actor, options, context, offer=None):
        """(task id | None, reason) and ``last_choice``; asks the server (once more on an unusable answer). The wall
        time of the whole decision goes to ``decision_latency_s``."""
        started = time.perf_counter()
        self.decision_calls.append([])
        try:
            return self._choose(agent, actor, options, context, offer)
        finally:
            self.decision_latency_s.append(time.perf_counter() - started)
            self._call_context = {}

    def _choose(self, agent, actor, options, context, offer=None):
        payload = self.payload(agent, actor, options, context)
        jobs = set(payload.get("remaining_jobs") or ())
        text = json.dumps(payload, indent=1)
        self.last_user_text = text
        parsed = None
        t = round(float((context or {}).get("t", 0.0)), 2)
        for attempt in range(2):
            self._call_context = dict(decision=len(self.decision_calls) - 1, attempt=attempt, t=t, actions=len(options))
            hint = '\nAnswer with one action id from the list, or "wait".' if options else '\nAnswer "wait".'
            parsed = self.parse(self._ask(text if attempt == 0 else text + hint), set(options), jobs)
            if parsed is not None:
                break
        if parsed is None:
            self.fallbacks += 1
            first = (offer or [None])[0] if options else None
            self.last_choice = dict(task=None if first is None else first.split(":", 1)[-1], fallback=True, say=None,
                                    ask_robot=None, why="", wait=first is None)  # fmt: skip
            return first, "qwen gave no usable answer: the first executable task in the schedule order"
        parsed["wait"] = parsed["task"] == WAIT
        self.last_choice = parsed
        if parsed["wait"]:
            self.waits += 1
            return None, f"qwen: wait: {parsed['why']}"
        return f"{actor}:{parsed['task']}", f"qwen: {parsed['why']}"

    def bind(self, agent, plans, context):
        def select(actor, offer, prefs, view, ctx):
            self.last_choice = None
            options = [t.split(":", 1)[1] for t in offer]
            heard = bool((self.context() or {}).get("robot_said")) if self.language else False
            if not options and not heard:
                return None, "idle: no executable task"
            return self.choose(agent, actor, options, context, offer)

        return select

    def reply(self, agent, actor, context) -> dict | None:
        """A talk-only turn while the person's skill runs (ON: the robot said something new): the say / ask_robot of
        the answer, its task ignored. None when the answer was unusable."""
        self.last_choice = None
        self.choose(agent, actor, [], context)
        return self.last_choice

    def summary(self) -> dict:
        out = super().summary()
        out.update(errors=self.errors, waits=self.waits, invalid=dict(self.invalid), language=self.language,
                   decisions=len(self.decision_latency_s),
                   decision_latency_s=latency_stats(self.decision_latency_s))  # fmt: skip
        if self.chat is not None:
            out.update(self.usage())
        return out

    def usage(self) -> dict:
        """The OpenRouter requests' totals: the spend (the meter's), latencies (wall s with the retries, and the
        provider's), tokens per request and per decision (its requests summed: a retry's too), the providers and finish
        reasons that answered, the settings sent and the caps (the key is never part of it)."""
        answered = [r for r in self.call_rows if "tokens" in r]
        keys = ("input", "cached_input", "output", "reasoning")
        decisions = []
        for ks in self.decision_calls:
            rows = [self.call_rows[k] for k in ks if "tokens" in self.call_rows[k]]
            if rows:
                decisions.append(dict(requests=len(rows), cost_usd=sum(float(r.get("cost_usd") or 0.0) for r in rows),
                                      **{key: sum(int(r["tokens"].get(key) or 0) for r in rows) for key in keys}))

        def means(rows, names):
            return {name: round(sum(r[name] for r in rows) / len(rows), 1) if rows else None for name in names}

        per_request = [{key: int(r["tokens"].get(key) or 0) for key in keys} for r in answered]
        metadata = getattr(self.chat, "metadata", lambda: {})()
        return dict(endpoint="openrouter", model=metadata.get("model"), settings=metadata, send_seed=self.send_seed,
                    max_calls=self.max_calls, spend=getattr(self.chat, "spend_summary", lambda: {})(),
                    requests=len(self.call_rows), failed_requests=sum("error" in r for r in self.call_rows),
                    request_wall_s=latency_stats(r.get("wall_s") for r in answered),
                    provider_latency_s=latency_stats(r.get("latency_s") for r in answered),
                    tokens_per_request=means(per_request, keys),
                    tokens_per_decision=dict(means(decisions, keys), n=len(decisions),
                                             max_output=max((d["output"] for d in decisions), default=None)),
                    cost_per_decision_usd=round(sum(d["cost_usd"] for d in decisions) / len(decisions), 6)
                    if decisions else None,
                    providers=dict(Counter(str(r.get("provider")) for r in answered)),
                    finish_reasons=dict(Counter(str(r.get("finish_reason")) for r in answered)),
                    unparsed_answers=sum(not r.get("parsed") for r in answered),
                    cost_estimated_requests=sum(bool(r.get("cost_estimated")) for r in answered),
                    think_in_content=sum(bool(r.get("think_in_content")) for r in answered),
                    cap_reached=self.cap_reached)  # fmt: skip


def spoken_line(choice: dict | None, tasks: dict) -> str | None:
    """What the person says aloud for an answer: its ``say``, and a job it hands over (``ask_robot``) asked for in
    words, from the job's catalogue text, unless the ``say`` already says it. (In a replay, told to give
    the robot a job, the person put it in ask_robot with say null 8 times in 15; the robot hears only what is said.)"""
    say = " ".join(str((choice or {}).get("say") or "").split())
    job = (choice or {}).get("ask_robot")
    text = tasks.get(job) if job else None
    if text and text.lower() not in say.lower():
        say = (say + " " if say else "") + f"Could you {text}?"
    return say or None


def delivery_time(t_said: float, text: str, speaker: str) -> float:
    """When a message reaches the listener: at once, as on every task. The listener sees it at its next observation."""
    return round(float(t_said), 3)


def person_activity(skills, paused_reason: str | None = None) -> dict:
    """The person's executor activity for episode_runtime.Recorder.activity (the ``human_activity`` intervals of
    interfaces.jsonl.gz, as Sandwich's hybrid_run and pair_run record them): human_skills.HumanTaskExecutor.activity,
    a Recover_* task counted as recovery work, a pause by the shared-space guard as a wait with its reason. Recording
    only."""
    context = skills.activity()
    task = context.get("task") or ""
    if str(task).startswith("Recover_"):
        context["recovery"] = True
    if paused_reason:
        context.update(category="wait", wait_reason=paused_reason)
    return context


class TalkProtocol:
    """The person <-> robot talk (hybrid_run.Protocol): a line reaches the other side's channel at once
    (:func:`delivery_time`); over 40 words is delivered whole and logged as a transport violation. Every line is
    delivered (no task-specific speech rule: an identical consecutive person line is kept
    even when the robot has not spoken since)."""

    def __init__(self, channel):
        from cooke.runtime import talk_protocol as ace_talk

        self.at, self.channel = ace_talk, channel
        self.pending: list[tuple] = []
        self.robot_seen = 0
        self.robot_pending: list = []
        self.violations: list[dict] = []
        self.sent: list[dict] = []

    def person_says(self, text: str, now: float, ask_robot: str | None = None, speaker: str = "person") -> bool:
        """``speaker``: the seat's talk label ("person" in H-R; "person_0" / "person_1" with two model persons)."""
        text = " ".join(str(text or "").split())
        if not text:
            return False
        v = self.at.transport_violation(text, speaker, now)
        if v:
            self.violations.append(v)
        due = delivery_time(now, text, speaker)
        self.pending.append((due, text, now, speaker))
        self.sent.append(dict(speaker=speaker, text=text, said_t=round(now, 3), delivered_t=due,
                              words=self.at.word_count(text), ask_robot=ask_robot))  # fmt: skip
        self.deliver(now)
        return True

    def deliver(self, now: float) -> list[tuple]:
        due = [x for x in self.pending if x[0] <= now + 1e-9]
        self.pending = [x for x in self.pending if x[0] > now + 1e-9]
        for t, text, _, speaker in due:
            self.channel.say(speaker, text, t)
        return due

    def robot_lines(self, now: float) -> list:
        """Robot lines the person has heard by now (at once: each at the time it was said), read with this
        protocol's own cursor. The runners read with the person's seat cursor instead (:meth:`partner_lines`)."""
        new = [x for x in self.channel.lines[self.robot_seen :] if x.who == "robot"]
        self.robot_seen = len(self.channel.lines)
        return self.partner_lines(new, now)

    def partner_lines(self, new, now: float) -> list:
        """``new``: the partner's lines a seat just read from the channel (PersonSeat's cursor). A robot's lines are
        logged here as they are heard (its lines reach the channel from model_robot, not through this protocol); a
        person's were logged when he said them (:meth:`person_says`). Returns those heard by ``now``."""
        from cooke.runtime.talk_channel import Line

        if any(x.who != "robot" for x in new):
            return [x for x in new if x.t <= now + 1e-9]
        for line in new:
            v = self.at.transport_violation(line.text, "robot", line.t)
            if v:
                self.violations.append(v)
            due = delivery_time(line.t, line.text, "robot")
            self.robot_pending.append(Line(due, "robot", line.text))
            self.sent.append(dict(speaker="robot", text=line.text, said_t=round(line.t, 3), delivered_t=due,
                                  words=self.at.word_count(line.text)))  # fmt: skip
        out = [x for x in self.robot_pending if x.t <= now + 1e-9]
        self.robot_pending = [x for x in self.robot_pending if x.t > now + 1e-9]
        return out

    def summary(self, language: bool, t0: float = 0.0) -> dict:
        """S4: messages and words per speaker, transport violations, robot questions answered (a robot line with a
        question mark followed by a person line within 20 s), delegations (ask_robot)."""
        if not language:
            return dict(messages=0, words={a: 0 for a in ACTORS}, transport_violations=[], robot_questions=0,
                        robot_questions_answered=0, delegations=0,
                        note="language off: no channel; each acts on what it sees")  # fmt: skip
        per = {a: [m for m in self.sent if m["speaker"] == a] for a in ACTORS}
        questions = [m for m in per["robot"] if "?" in m["text"]]
        answered = sum(any(0 <= p["said_t"] - q["delivered_t"] <= 20.0 for p in per["person"]) for q in questions)
        return dict(messages=len(self.sent), by_speaker={a: len(v) for a, v in per.items()},
                    words={a: sum(m["words"] for m in v) for a, v in per.items()},
                    transport_violations=self.violations, robot_questions=len(questions),
                    robot_questions_answered=answered,
                    delegations=sum(1 for m in per["person"] if m.get("ask_robot")),
                    log=[dict(m, said_t=round(m["said_t"] - t0, 2), delivered_t=round(m["delivered_t"] - t0, 2))
                         for m in self.sent])  # fmt: skip


class ScriptedTalker:
    """A plumbing talker (``--talker scripted``, no model): one opening line handing the robot the mayonnaise (into its
    side's bin of the household's colour), then a fixed short answer to each new robot line. Tests the channel, not the
    communication."""

    def __init__(self, spec: dict, item: str = "mayonnaise_2", at_s: float = 1.0):
        if item not in spec["objects"]:
            share = [n for kind, n in spec.get("robot_feasible") or () if kind == "at"]
            bottles = [n for n, o in spec["objects"].items() if o.get("class") == "sauce_bottle"]
            item = next((n for n in share if n in bottles), bottles[0])
        dest = spec["objects"][item]["dest"]
        label = spec["objects"][item]["label"].removesuffix(" bottle")
        place = (spec.get("places") or {}).get(dest) or {}
        if place.get("label"):
            self.opening = f"Hi! Could you put the {label} onto the {place['label']}?"
        else:
            self.opening = f"Hi! Could you put the {label} into the {dest.split('_')[0]} bin on your side?"
        self.job, self.at_s, self.opened = f"PutAway_{item}", float(at_s), False

    def lines(self, t: float, heard) -> list[tuple[str, str | None]]:
        """[(text, ask_robot)] the person says now."""
        if not self.opened and t >= self.at_s:
            self.opened = True
            return [(self.opening, self.job)]
        return [("Yes, please." if "?" in line.text else "Okay, thanks.", None) for line in list(heard)[-1:]]


class HoldOutStandIn:
    """The scripted stand-in of the hand-over test (``cleanup_collab.py --standin-hold-out``; free, a plumbing run). It
    takes its item by the first grasp whose every waypoint the IK probe reaches (the robot check's level side grasp,
    cleanup_robot_check.side_grasp, at a few heights up the bottle; else from above, 6 cm under its top, the hand
    pitched 0-40 deg at any yaw), lifts it, carries it to ``hold_at`` (world; the reachable point nearest it on the
    way) and holds it there still (all-null turns) while its jaw stays closed; once the jaw has opened (the person took
    it: the release on pull) it goes back to its start pose (drawing back 5 cm up was out of reach there, and the arm
    left over the table caught the person's broom: handover_e) and gives up "done". ``robot``: the ModelRobotControl it
    answers for (a test stand-in reads its world model, task frame and IK probe directly)."""

    SIDE_BACK, SIDE_FRACS, TOP_BELOW, LIFT, OPEN, EMPTY = 0.10, (0.55, 0.45, 0.65), 0.06, 0.06, 0.9, 0.05

    def __init__(self, item: str, hold_at, robot):
        self.item, self.hold_at, self.robot = item, np.asarray(hold_at, float), robot
        self.side, self.pitch, self.yaw, self.queue, self.phase, self.tries = None, 0.0, 0.0, None, None, 0
        self.grasp = self.start = None
        self.privileged = None
        self.metadata = dict(provider="scripted", model="scripted-standin-hold-out", effort="none", item=item,
                             to=f"held out at {np.round(self.hold_at, 3).tolist()} (world)")  # fmt: skip

    def _box(self):
        from cooke.kitchen.props import geom_points

        m, d = self.robot.model, self.robot.data
        root = int(m.body_rootid[m.body(f"prop_{self.item}").id])
        geoms = [g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == root
                 and (m.geom_contype[g] or m.geom_conaffinity[g])]  # fmt: skip
        pts = geom_points(m, d, geoms)
        return pts.min(axis=0), pts.max(axis=0)

    def _values(self, p_world, pitch, yaw):
        p = self.robot.frame.point(p_world)
        return dict(x=float(p[0]), y=float(p[1]), z=float(p[2]), pitch_deg=float(pitch), roll_deg=0.0,
                    yaw_deg=float(yaw))  # fmt: skip

    def _reaches(self, probe, p_world, pitch, yaw) -> bool:
        from cooke.robot import model_robot_eef as me

        values = self._values(p_world, pitch, yaw)
        return bool(probe(self.side, *me.tcp_from_values(self.robot.frame, self.robot.robot, values)))

    def _move(self, p_world=None, gripper=None, note="", values=None):
        from cooke.robot import eef_interface as ex

        targets = {label: None for label in ex.labels()}
        if p_world is not None or values is not None:
            v = values if values is not None else self._values(p_world, self.pitch, self.yaw)
            for axis in ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg"):
                targets[f"{self.side}_{axis}"] = round(float(v[axis]), 4)
        if gripper is not None:
            targets[f"{self.side}_gripper"] = float(gripper)
        return dict(tool="move_eef", move_eef=dict(targets=targets, note=f"scripted: {note}"), give_up=None), {}

    def _plan(self) -> bool:
        """The arm nearer the item and the first reachable grasp: ``queue`` of (phase, world point, gripper)."""
        from cooke.robot import model_robot_eef as me
        from cooke.robot.kitchen_robots import arm_base_xy

        robot = self.robot
        lo, hi = self._box()
        c = (lo + hi) / 2
        bases = dict(zip([a.side for a in robot.spec.arms], arm_base_xy(robot.model, robot.data, robot.spec)))
        self.side = min(bases, key=lambda s: float(np.linalg.norm(bases[s] - c[:2])))
        self.start = me.values_from_tcp(robot.frame, robot.robot, *robot.executor.measured_tcp(self.side))
        bearing = (c[:2] - bases[self.side]) / np.linalg.norm(c[:2] - bases[self.side])

        def axis(yaw):
            values = dict(x=0.0, y=0.0, z=0.0, pitch_deg=90.0, roll_deg=0.0, yaw_deg=float(yaw))
            return me.tcp_from_values(robot.frame, robot.robot, values)[1][:, 0]

        level = float(max(range(-180, 181, 5), key=lambda y: float(axis(y)[:2] @ bearing)))
        cands = []
        for frac in self.SIDE_FRACS:
            g = np.r_[c[:2], lo[2] + frac * (hi[2] - lo[2])]
            pre = g - np.r_[bearing, 0.0] * self.SIDE_BACK
            cands.append(([("open behind it", pre + [0, 0, 0.03], 1.0), ("level with it", pre, None),
                           ("in around it", g, None)], 90.0, level, f"side, {frac:.0%} up"))  # fmt: skip
        top = np.r_[c[:2], hi[2] - self.TOP_BELOW]
        for pitch in (0.0, 20.0, 40.0):
            for yaw in (0.0, 90.0, -90.0, 45.0, -45.0, 135.0, -135.0, 180.0):
                cands.append(([("open over it", top + [0, 0, 0.06], 1.0), ("down to it", top, None)], pitch, yaw,
                              f"from above, pitch {pitch:.0f} yaw {yaw:.0f}"))  # fmt: skip
        probe = robot.executor.probe()
        for steps, pitch, yaw, what in cands:
            if all(self._reaches(probe, p, pitch, yaw) for _, p, _ in steps):
                self.pitch, self.yaw, self.grasp = pitch, yaw, what
                self.queue = steps + [("close", None, 0.0), ("lift", None, None), ("carry", None, None),
                                      ("hold", None, None), ("back", None, None)]  # fmt: skip
                return True
        return False

    def decide(self, instructions, prompt, jpegs, schema):
        from cooke.robot import model_robot_eef as me

        robot, info = self.robot, self.privileged or {}
        if self.queue is None and not self._plan():
            return me.StandIn._give_up(f"scripted hold-out: no grasp of the {self.item} reaches it")
        last = str(info.get("last", ""))
        gripper = float((info.get("grippers") or {}).get(self.side, 0.0))
        if self.phase == "hold" and gripper < self.OPEN:
            return self._move(note="holding it out to the person")
        if self.phase not in (None, "hold") and not last.startswith("Accepted"):
            self.tries += 1
            if self.tries > 3:
                return me.StandIn._give_up(f"scripted hold-out: {self.phase} refused 4 times ({self.grasp})")
        else:
            self.tries = 0
            if self.phase is not None:
                self.queue.pop(0)
        if not self.queue:
            return me.StandIn._give_up("scripted hold-out done: the person took it")
        self.phase, point, jaw = self.queue[0]
        here = robot.executor.measured_tcp(self.side)[0]
        up = np.array([0.0, 0.0, 0.02 * self.tries])
        if point is not None:
            return self._move(point + up, jaw, f"{self.phase} ({self.grasp})")
        if self.phase == "close":
            return self._move(gripper=0.0, note="close")
        if self.phase == "lift":
            if gripper < self.EMPTY:
                return me.StandIn._give_up(f"scripted hold-out: the jaw closed on nothing (gripper {gripper:.2f})")
            return self._move(here + [0, 0, self.LIFT / 2**self.tries], note="lift")
        if self.phase == "carry":
            probe = robot.executor.probe()
            way = [here + u * (self.hold_at - here) for u in np.linspace(1.0, 0.0, 11)]
            target = next((p for p in way if self._reaches(probe, p, self.pitch, self.yaw)), here)
            return self._move(target + up, note="hold it out to the person")
        if self.phase == "hold":
            return self._move(note="holding it out to the person")
        return self._move(values=self.start, note="back to its start pose")


class SyncedRobotCameras:
    """``ModelRobotControl.render`` with the live model's run-time visuals copied into its render copy before each
    render: the geoms' and materials' colours (the stains fade and vanish, cleanup_effects WipeEffect._apply), the
    geoms' poses (the board squared up by cleanup_effects.Aligner) and the fixed bodies' poses. The copy holds only the recorded state
    (qpos), so without this the robot saw every stain at full colour and the board as it lay at the start. The index
    maps are avatar_video.AvatarView's (the copy may wear the avatar). Everything else is the wrapped cameras'. A
    failed render is marked ``render_failed`` (the robot's run stops on it, model_robot._ask)."""

    def __init__(self, inner, physics_model):
        from cooke.human.avatar_video import AvatarView

        self.inner = inner
        self.view = AvatarView(physics_model, inner.model)
        self.syncs = 0

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def sync(self) -> None:
        v, rm = self.view, self.inner.model
        m = v.physics
        rm.geom_rgba[v.dst] = m.geom_rgba[v.src]
        rm.geom_pos[v.dst] = m.geom_pos[v.src]
        rm.geom_quat[v.dst] = m.geom_quat[v.src]
        rm.geom_sameframe[v.dst] = m.geom_sameframe[v.src]
        rm.mat_rgba[: v.nmat] = m.mat_rgba
        if len(v.fixed_dst):
            rm.body_pos[v.fixed_dst] = m.body_pos[v.fixed_src]
            rm.body_quat[v.fixed_dst] = m.body_quat[v.fixed_src]
        self.syncs += 1

    def render(self, row):
        try:
            self.sync()
            return self.inner.render(row)
        except Exception as exc:  # noqa: BLE001  re-raised, marked
            exc.render_failed = True
            raise


class StopRun(BaseException):
    """Ends the episode loop with ``reason`` (a signal, the watchdog, a failed preflight); the runner's ``finally``
    still writes the metrics. A BaseException so that no ``except Exception`` on the way swallows it."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class SignalStop:
    """SIGTERM / SIGUSR1 (Slurm's --signal=B:USR1@<s>, forwarded by the batch script) stop the episode: the first one
    raises StopRun("signal:<NAME>") in the main thread; later ones (or any after :meth:`disarm`, while the metrics are
    written) only record themselves."""

    def __init__(self, signals=(signal.SIGTERM, signal.SIGUSR1)):
        self.signals, self.received, self.armed, self.previous = tuple(signals), [], True, {}

    def install(self) -> "SignalStop":
        for s in self.signals:
            self.previous[s] = signal.signal(s, self._handler)
        return self

    def _handler(self, signum, frame):
        name = signal.Signals(signum).name
        self.received.append(name)
        if self.armed:
            self.armed = False
            raise StopRun(f"signal:{name}")

    def disarm(self) -> None:
        self.armed = False

    def restore(self) -> None:
        for s, h in self.previous.items():
            signal.signal(s, h)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json_atomic(path, obj) -> None:
    """``path`` written whole or not at all (a temporary file beside it, then replaced): a reader, or a run killed while
    writing, never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1, default=str))
    os.replace(tmp, path)


def guarded(blocks) -> tuple[dict, list]:
    """{name: value} of ``blocks`` [(name, fn)], each computed in its own guard: a block that raises becomes {error}
    (listed in the second return value) and the others are still computed."""
    out, errors = {}, []
    for name, fn in blocks:
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001  one broken metric never costs the others
            out[name] = dict(error=f"{type(exc).__name__}: {exc}"[:500])
            errors.append(dict(block=name, error=out[name]["error"]))
    return out, errors


KEY_FILE = Path.home() / ".config/openrouter/api_key"


def key_file_check(path=None) -> dict:
    """The OpenRouter key file exists, is a non-empty regular file and is not readable by others. Only its metadata is
    looked at (os.stat): the key is never read, printed or logged here. ``path`` None: the file the providers read
    (openrouter_provider.read_key: ``OPENROUTER_KEY_FILE`` when set, else :data:`KEY_FILE`)."""
    path = Path(path if path is not None else os.environ.get("OPENROUTER_KEY_FILE") or KEY_FILE)
    try:
        st = path.stat()
    except OSError:
        return dict(ok=False, why=f"no key file at {path}")
    if not path.is_file() or st.st_size == 0:
        return dict(ok=False, why=f"{path} is not a non-empty file")
    if st.st_mode & 0o077:
        return dict(ok=False, why=f"{path} is readable by others (mode {oct(st.st_mode & 0o777)}): chmod 600 it")
    return dict(ok=True, why=None)


def preflight(*, paid: bool, cap_usd: float, cache_guard: bool, key: dict | None, qwen: str | None,
              leak: dict | None, cache_mode: str | None = None, history=None, person: dict | None = None,
              evaluation: bool = False) -> dict:  # fmt: skip
    """The checks before the robot's first call (a failed one aborts the run, nothing sent). ``key``: key_file_check
    (paid runs); ``qwen``: None when the person's server answers, else why not ("skipped" when not used); ``leak``: the
    ON texts' audit (audit_robot_texts) or None. With ``cache_mode`` ``none`` (no provider cache) a history window
    (``history``) stands in for the cache guard.
    ``person``: the paid person's gates (``--human-endpoint openrouter``; None: the local server or the engine):
    ``key`` (key_file_check), ``max_calls`` and ``max_cost_usd`` (person_settings' caps, both needed).
    ``evaluation``: the H+R evaluation (the runner's --robot-prompt), whose settings switch the cache guard off
    (--no-cache-guard), so the guard is not required; the cost cap still is."""
    checks = []

    def add(name, ok, why=None):
        checks.append(dict(check=name, ok=bool(ok), why=why))

    if person is not None:
        key_ = person.get("key") or {}
        add("person: openrouter key file", key_.get("ok"), key_.get("why"))
        calls, cost = person.get("max_calls"), person.get("max_cost_usd")
        add("person: call cap and cost cap positive",
            type(calls) is int and calls > 0 and isinstance(cost, (int, float)) and math.isfinite(cost) and cost > 0,
            f"--human-max-calls {calls}, --human-max-cost-usd {cost}")  # fmt: skip

    if paid:
        add("openrouter key file", key and key.get("ok"), (key or {}).get("why"))
        add("cost cap 0 (none) or positive", cap_usd >= 0, f"--robot-max-cost-usd {cap_usd:g}")
        if cache_mode == "none":
            add("history window bounds the prompt (cache mode none)", history is not None,
                None if history is not None else "--robot-history-turns is needed with --cache-mode none")
        elif not evaluation:
            add("cache guard on", cache_guard, None if cache_guard else "--no-cache-guard")
    if qwen != "skipped":
        add("person's Qwen server healthy", qwen is None, qwen)
    if leak is not None:
        add("robot texts free of task information (language on)", leak.get("ok"),
            None if leak.get("ok") else json.dumps(dict(harness=leak.get("harness"),
                                                        priming=leak.get("priming_lint", {}).get("goal")))[:600])
    return dict(ok=all(c["ok"] for c in checks), checks=checks)
