from __future__ import annotations

import json
import os
from pathlib import Path
import re



HUMAN_WORD = os.environ.get("REPLAY_HUMAN_WORD") == "1"
TITLE = os.environ.get("REPLAY_TITLE") or None
CONDITION_LABEL = os.environ.get("REPLAY_CONDITION") or None
PROGRESS_TASK = os.environ.get("REPLAY_TASK") or None
PROGRESS_REF = os.environ.get("REPLAY_PROGRESS_REF") or None
PROGRESS_SKILL_CHECK = os.environ.get("REPLAY_PROGRESS_SKILL_CHECK") or None
_HUMAN_WORDS = tuple(
    (form(word), form("human"))
    for word in ("person",)
    for form in (lambda w: w.upper() + "S", str.upper, lambda w: w.title() + "s", str.title, lambda w: w + "s", str)
)


def tool_args(args: dict, name) -> dict:
    """A robot row's arguments for its tool, always a dict with a dict ``targets``: a model may return the arguments as
    one JSON string (as Opus 5.5 did), which is decoded, else shown as the note."""
    tool = args.get(name) or {}
    if isinstance(tool, str):
        try:
            tool = json.loads(tool)
        except ValueError:
            tool = {"note": tool}
    tool = dict(tool) if isinstance(tool, dict) else {}
    tool["targets"] = tool.get("targets") if isinstance(tool.get("targets"), dict) else {}
    return tool


def human_word(text: str) -> str:
    """A label with the person called the human (REPLAY_HUMAN_WORD; also the older word for him in old records);
    unchanged otherwise."""
    if not HUMAN_WORD or not isinstance(text, str):
        return text
    for old, new in _HUMAN_WORDS:
        text = re.sub(rf"(?<![A-Za-z_]){old}(?![a-z_])", new, text)
    for old, new in (
        ("latency charged", "latency-aware"),
        ("latency freeze", "latency-free"),
        ("private-recipe", "comm on"),
        ("public-recipe", "comm off"),
    ):
        text = text.replace(old, new)
    return (
        text.replace("her order", "the order")
        .replace("RulePerson", "rule-based")
    )


def qwen_decisions(run):
    """The shared QwenHuman's decisions as timeline rows (t, k, command, choice, assessment, intent, partner_message,
    available, running_skill), read from its human/decision-NNN/ input.json and response.json. For runners that write no
    timeline.jsonl (Cleanup). [] when the run has no such folders."""
    out = []
    for k, folder in enumerate(sorted(Path(run).glob("human/decision-*/"))):
        try:
            seen = json.loads((folder / "input.json").read_text())
            said = json.loads((folder / "response.json").read_text())
        except (OSError, ValueError):
            continue
        command = said.get("command") or {}
        out.append(dict(
            t=float(seen.get("sim_time_s", 0.0)), k=k, command=command,
            choice=command.get("task_id") or command.get("type"), assessment=said.get("assessment"),
            intent=said.get("intent"), partner_message=said.get("partner_message"),
            available=(seen.get("human_engine") or {}).get("available_tasks", []), running_skill=seen.get("running_skill"),
            latency_s=said.get("latency_s"), goal_complete=said.get("goal_complete"), source=said.get("command_source"),
        ))  # fmt: skip
    return out


def task_timeline(run):
    """Cleanup's per-actor skill rows (tasks.jsonl) in the other tasks' people form: task, ok, result, t_start, t_end.
    Rows without a start (its recovery entries) are skipped. {} when the run has no tasks.jsonl."""
    path = Path(run) / "tasks.jsonl"
    actors = {}
    for row in rows(path) if path.is_file() else []:
        if "t_start" not in row or "t_end" not in row:
            continue
        ok = bool(row.get("task_satisfied")) and row.get("motion_ok", True) is not False
        actors.setdefault(row.get("actor", "person"), []).append(
            dict(
                task=row["task"],
                ok=ok,
                result=row.get("result") or "",
                t_start=float(row["t_start"]),
                t_end=float(row["t_end"]),
            )
        )
    return actors


def rows(path):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def fruit_cards(sample, tr, partner="robot"):
    """The fruit-skewer header (opt-in by data, see compose): one card per skewer of her current order with the
    closest skewer on the table now, her never list against the plate, what the hands hold, the plate."""
    target = sample.get("target") or {}
    goals = [list(g) for g in target.get("skewers") or []]
    stacks = [(s.get("where", ""), list(s.get("stack") or [])) for s in (sample.get("skewers") or {}).values()]
    verdict = sample.get("verdict") or {}
    names = lambda fruits: ", ".join(f.replace("_", " ") for f in fruits) or "empty"

    def prefix(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    four = target.get("setup") == "pattern4x4"
    people = list(target.get("people") or [])
    strict = list(target.get("strict") or [])

    def met_4x4(stack, goal, i):
        from collections import Counter

        st = strict[i] if i < len(strict) else []
        bad = set(target.get("must_not") or [])
        return (Counter(stack) == Counter(goal) and not set(stack) & bad
                and all(j < len(stack) and stack[j] == goal[j] for j in st))  # fmt: skip

    cards, used = [], set()
    for i, goal in enumerate(goals[:4]):
        options = [(where == "plate" and (met_4x4(stack, goal, i) if four else stack == goal), prefix(stack, goal), j)
                   for j, (where, stack) in enumerate(stacks) if stack and j not in used]  # fmt: skip
        best = max(options, default=None)
        if best is None or (not best[0] and best[1] == 0):
            now, met = "not started", False
        else:
            used.add(best[2])
            where, stack = stacks[best[2]]
            if where == "plate" or where == "held_person":
                place = where.replace("held_", "")
            elif where.startswith("held"):
                place = partner
            else:
                place = where.replace("robot", partner).replace("_", " ")
            now, met = f"{names(stack)} ({human_word(place)})", bool(best[0])
        counted = i < len(people) and " #" in people[i]
        title = (
            people[i].upper() if four and i < len(people) and not counted else tr(f"SKEWER {i + 1}", f"꼬치 {i + 1}")
        )
        cards.append((title, names(goal), now, met))
    banned = verdict.get("banned_on_plate") or []
    cards.append((tr("NEVER", "금지"), names(target.get("must_not") or []) if target.get("must_not") else "none",
                  ("on the plate: " + names(banned)) if banned else "none on the plate", not banned))  # fmt: skip
    person = [names(st) for w, st in stacks if w == "held_person"]
    robot = [names(st) for w, st in stacks if w.startswith("held") and w != "held_person"]
    cards.append((tr("IN HANDS", "손에 든 것"), human_word("person: ") + ("; ".join(person) or "nothing"),
                  f"{human_word(partner)}: " + ("; ".join(robot) or "nothing"), None))  # fmt: skip
    cards.append((tr("SERVED", "서빙"), tr(f"{len(goals)} skewers", f"꼬치 {len(goals)}개"),
                  f"{verdict.get('served', 0)} on the plate", bool(verdict.get("finished"))))  # fmt: skip
    if four:
        ok, order = verdict.get("ok_skewers", 0), verdict.get("order_score")
        order_text = f" · order {order:.2f}" if isinstance(order, (int, float)) else ""
        return tr(f"Right {ok}/{len(goals)}{order_text}", f"충족 {ok}/{len(goals)}{order_text}"), cards
    return (
        tr(
            f"Met {verdict.get('exact_skewers', 0)}/{len(goals)}",
            f"충족 {verdict.get('exact_skewers', 0)}/{len(goals)}",
        ),
        cards,
    )


def story_evidence(run, robot_dir, episode, decisions, language):
    """Read this run's evidence; the presentation specification supplies no experiment facts."""
    tr = lambda en, ko: human_word(ko if language == "ko" else en)
    rule_human = (
        not decisions
        and episode.get("robot_model") is None
        and episode.get("condition") in ("solo", "pair")
        and str(episode.get("human_model") or "").startswith("engine")
    )
    if (isinstance(episode.get("people"), list) and episode.get("policy") or rule_human) and not decisions:
        people = episode.get("people") or [None] * int(episode.get("n_people") or 1)
        episode = dict(episode, policy=episode.get("policy") or episode.get("human_model"))
        profile = episode.get("profile") or episode.get("engine", {}).get("profile", {})
        return dict(
            scenes=[
                dict(
                    role="PERSON",
                    title=tr("Recorded human baseline", "기록된 사람 기준선"),
                    minimum_s=2,
                    settings=dict(people=len(people), policy=episode["policy"]),
                    sections=[
                        ("POLICY · episode.json", episode["policy"], False),
                        ("RECIPE · engine.profile", json.dumps(profile, indent=2), True),
                    ],
                    images=[],
                    source="episode.json: policy, people, engine.profile",
                )
            ],
            missing=[],
            conflicts=[],
            updates=[],
            robot_dir=str(robot_dir),
            skill_count=(
                sum(len(skills) for skills in people)
                if not rule_human or episode.get("people")
                else len((episode.get("human") or {}).get("skills") or [])
            ),
            conditions=dict(timing=episode.get("timing"), task_information="shared recipe", profile=profile),
        )
    missing, conflicts = [], []

    def read(path, label, structured=False):
        if not path.exists():
            missing.append(label)
            return {} if structured else "missing: " + label
        return json.loads(path.read_text()) if structured else path.read_text()

    request = read(robot_dir / "requests/first_request.json", "robot first request", True)
    summary = read(robot_dir / "summary.json", "robot configuration", True)
    provider = summary.get("provider") or {}
    static = read(run / "human/static_prompt.txt", "human system prompt")
    first = read(run / "human/decision-000/input.json", "human first observation", True)
    human_raw = read(run / "human/decision-000/raw_response.json", "human response metadata", True)
    human_response = read(run / "human/response.schema.json", "human response schema")
    prompts = rows(robot_dir / "prompts.jsonl")
    schema = read(robot_dir / "tool_schema.json", "robot tool schema", True)
    instructions = read(robot_dir / "instructions.txt", "robot instructions")
    system = next((m.get("content") for m in request.get("messages", []) if m.get("role") == "system"), instructions)
    if system != instructions and not instructions.startswith("missing:"):
        conflicts.append(dict(field="robot system prompt", request=system, instructions=instructions))
    messages = [m for m in request.get("messages", []) if m.get("role") == "user"]
    content = messages[0].get("content", []) if messages else []
    user_text = (
        content
        if isinstance(content, str)
        else "\n\n".join(c.get("text", "") for c in content if c.get("type") == "text")
    )
    if not user_text:
        user_text = "\n\n".join(prompts[0].get("new_blocks", [])) if prompts else "missing: robot first user message"
    paragraphs = re.split(r"\n\s*\n", static)
    skill_parts = [part for part in paragraphs if "Your skills (task ids" in part]
    skill_text = "\n\n".join(skill_parts) or "missing: skill list"
    skill_lines = [line for part in skill_parts for line in part.splitlines() if re.match(r"^[A-Za-z][\w<>]*:", line)]
    human_system = "\n\n".join(
        tr("SKILLS: listed in the next scene", "스킬 목록: 다음 장면") if part in skill_parts else part
        for part in paragraphs
    )
    camera_names = re.findall(r"camera ['\"]([^'\"]+)", user_text)
    camera_names = list(dict.fromkeys(camera_names))
    images = []
    submission = os.environ.get("COOKE_SUBMISSION_REPLAY") == "1"
    for name in camera_names:
        candidates = [] if submission else sorted((robot_dir / "frames").glob(f"000_{name}.*"))
        images.append(dict(label=name, path=str(candidates[0]) if candidates else None))
    image_manifest = read(run / "human/decision-000/images.json", "human image manifest", True)
    human_images = []
    for name in image_manifest if isinstance(image_manifest, list) else []:
        image_path = Path(name)
        if submission:
            human_images.append(dict(label=image_path.name, path=None))
            continue
        if not image_path.exists():
            image_path = run / "human/frames" / image_path.name
        human_images.append(dict(label=image_path.name, path=str(image_path) if image_path.exists() else None))
    cap_match = re.search(r"(\d+) LLM calls", instructions)
    cap = episode.get("robot_call_cap", episode.get("call_cap"))
    benchmark = read(run / "benchmark.json", "run configuration", True)
    settings = benchmark.get("experiment_settings") or {}
    argv = benchmark.get("argv", [])

    def flag(name):
        return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None

    cap = flag("--robot-calls") or settings.get(
        "robot_calls", benchmark.get("robot_calls", benchmark.get("robot_call_cap", cap))
    )
    configured_robot = (benchmark.get("configuration") or {}).get("robot")
    if configured_robot and flag("--robot-model") and configured_robot != flag("--robot-model"):
        conflicts.append(dict(field="robot route", configuration=configured_robot, argv=flag("--robot-model")))
    if cap is None:
        missing.append("configured robot call cap")
    prompt_cap = int(cap_match[1]) if cap_match else None
    if cap is not None and prompt_cap is not None and int(cap) != prompt_cap:
        conflicts.append(dict(field="call cap", config=cap, system_prompt=prompt_cap))

    def value(label, val):
        if val is None:
            missing.append(label)
            return "missing: " + label
        return str(val)

    robot_settings = dict(
        model=value("robot model", request.get("model", provider.get("model"))),
        effort=value("effort", (request.get("reasoning") or {}).get("effort", provider.get("effort"))),
        via=value("via", provider.get("route", provider.get("provider"))),
        call_cap=value("call cap", cap),
        rung=value("rung", episode.get("rung", benchmark.get("rung"))),
    )
    human_settings = dict(
        model=value("human model", episode.get("human_model", human_raw.get("model"))),
        weights=value("weights", benchmark.get("human_weights")),
        temperature=value("temperature", flag("--temperature") or benchmark.get("human_temperature")),
        thinking=value("thinking", benchmark.get("human_thinking")),
    )
    updates = [
        r for r in rows(run / "timeline.jsonl") if r.get("kind") in ("card_update", "target_update", "recipe_update")
    ]
    if not updates:
        missing.append("card update event")
    timing = summary.get("timing", decisions[0].get("timing") if decisions else None)
    timing_raw = timing
    if settings.get("human_timing") is not None and settings.get("timing") is not None:
        robot_timing = "freeze" if settings["timing"] == "free" else settings["timing"]
        timing = f"Human {settings['human_timing']} / Robot {robot_timing}"
    information = episode.get("task_information")
    if (
        HUMAN_WORD
        and information == "public-recipe"
        and episode.get("benchmark_setting") != "shared"
        and (episode.get("communication") or {}).get("enabled", True)
    ):
        information = "public recipe · comm on"
    conditions = dict(
        timing=timing,
        timing_raw=timing_raw,
        task_information=information,
        profile=episode.get("profile"),
        human_camera=first.get("camera_calibration"),
        robot_cameras=camera_names,
        prompt_call_cap=prompt_cap,
    )
    groups = {}
    for line in skill_lines:
        key = line.split(":", 1)[0].split("_", 1)[0]
        groups.setdefault(key, []).append(line)
    catalogue = "\n\n".join(f"{key} ({len(lines)})\n" + "\n".join(lines) for key, lines in groups.items())
    if sum(map(len, groups.values())) != len(skill_lines):
        raise ValueError("Skill catalogue count mismatch")
    tool_text = json.dumps(schema, ensure_ascii=False, indent=2) if schema else "missing: robot tool schema"
    update_text = json.dumps(updates, ensure_ascii=False, indent=2) if updates else "missing: card update event"
    scene_defs = [
        (
            "ROBOT",
            tr("What the robot receives: system prompt", "로봇 입력: 시스템 프롬프트"),
            2,
            robot_settings,
            [("SYSTEM PROMPT · raw", system, False)],
            [],
            "requests/first_request.json; instructions.txt",
        ),
        (
            "ROBOT",
            tr("What the robot receives: first turn", "로봇 입력: 첫 턴"),
            2,
            robot_settings,
            [("TURN 1 · raw user message", user_text, False)],
            images,
            "requests/first_request.json; frames/000_*",
        ),
        (
            "PERSON",
            tr("What the human receives: system prompt", "사람 입력: 시스템 프롬프트"),
            2,
            human_settings,
            [("SYSTEM PROMPT · raw", human_system, False), ("CARD UPDATE · raw event", update_text, True)],
            [],
            "human/static_prompt.txt; timeline.jsonl",
        ),
        (
            "PERSON",
            tr("The recorded skill list", "기록된 스킬 목록"),
            2,
            human_settings,
            [(f"SKILLS · {len(skill_lines)} · original order", skill_text, True)],
            [],
            "human/static_prompt.txt",
        ),
        (
            "PERSON",
            tr("What the human receives each turn", "사람 입력: 턴별 메시지"),
            2,
            human_settings,
            [
                ("OBSERVATION · raw JSON", json.dumps(first, ensure_ascii=False, indent=2), True),
                ("RESPONSE FORMAT · raw schema", human_response, True),
            ],
            human_images,
            "human/decision-000/input.json; images.json; response.schema.json",
        ),
        (
            "SKILLS",
            tr("What each partner can do", "두 행위자가 할 수 있는 행동"),
            2,
            dict(
                robot_executor=summary.get("mode", "missing"),
                human_skills=len(skill_lines),
                robot_tools=", ".join((schema.get("properties", {}).get("tool", {}) or {}).get("enum", [])),
            ),
            [
                ("PERSON · grouped catalogue, raw descriptions", catalogue, True),
                ("ROBOT · raw tool schema", tool_text, True),
            ],
            [],
            "human/static_prompt.txt; tool_schema.json",
        ),
    ]
    return dict(
        scenes=[
            dict(role=r, title=t, minimum_s=d, settings=c, sections=parts, images=im, source=src)
            for r, t, d, c, parts, im, src in scene_defs
        ],
        missing=sorted(set(missing)),
        conflicts=conflicts,
        conditions=conditions,
        updates=updates,
        robot_dir=str(robot_dir),
        skill_count=len(skill_lines),
    )
