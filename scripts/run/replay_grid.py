"""Replay Recorder scenes as a camera grid or a Pretendard dialogue video."""

from __future__ import annotations

import argparse
import bisect
from contextlib import ExitStack
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cooke.evaluation.progress import progress_area  # noqa: E402

from scripts.run import replay_frames
from scripts.run.replay_frames import (
    ENCODER_PRESETS,
    HUMAN_ROW,
    ROBOT_CAMS,
    StateFrames,
    TABLE_VIEW,
    VIDEO_PROFILES,
    camera_replay,
    output_size,
    playback_frames,
    replay,
    video_settings,
    video_writer,
)
from scripts.run.replay_evidence import (
    CONDITION_LABEL,
    PROGRESS_REF,
    PROGRESS_SKILL_CHECK,
    PROGRESS_TASK,
    TITLE,
    fruit_cards,
    human_word,
    qwen_decisions,
    rows,
    story_evidence,
    task_timeline,
    tool_args,
)


FONT = Path(os.environ.get("PAIR_FONT") or ROOT.parent / "runtime/assets/Pretendard-Regular.otf")
W, H = 1920, 1080
ROBOTCAMS_H = 1270


@lru_cache(None)
def font(size):
    from PIL import ImageFont

    if FONT.is_file():
        return ImageFont.truetype(str(FONT), size)
    return ImageFont.load_default(size=size)


@lru_cache(1024)
def line_mask(value, size):
    """Reuse unchanged glyphs across frames, including dialogue and decision cards."""
    from PIL import Image

    mask, offset = font(size).getmask2(value, mode="L")
    if not all(mask.size):
        return None, offset
    return Image.frombytes("L", mask.size, bytes(mask)), offset


def draw_line(draw, value, xy, size, fill):
    mask, (dx, dy) = line_mask(value, size)
    if mask is not None:
        draw.bitmap((xy[0] + dx, xy[1] + dy), mask, fill=fill)


@lru_cache(4096)
def wrap(text, width, size):
    """Wrap words first; split only a single token wider than the text column."""
    f = font(size)
    lines = []
    for paragraph in str(text).split("\n"):
        line = ""
        for token in re.findall(r"\S+\s*|\s+", paragraph):
            if f.getlength(line + token.rstrip()) <= width:
                line += token
                continue
            if line.strip():
                lines.append(line.rstrip())
                line = ""
            for char in token:
                if f.getlength(line + char) > width:
                    lines.append(line.rstrip())
                    line = ""
                line += char
        if line.strip() or not paragraph:
            lines.append(line)
    return tuple(lines)


def dialogue(
    run: Path,
    out: Path,
    *,
    start=0.0,
    end=None,
    limit=None,
    speed=3.0,
    preview=False,
    metrics_json=None,
    language="en",
    video=None,
    hide_stations=False,
    camera_videos=False,
) -> int:
    """Replay the three-column sandwich_video presentation with current recorded evidence."""
    from cooke.evaluation.run_metrics import write_metrics

    recorded = run / "metrics.json"
    if recorded.is_file() and not (run / "metrics.recorded.json").exists():
        shutil.copyfile(recorded, run / "metrics.recorded.json")
    automatic_metrics = write_metrics(run, committed=True)
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("dialogue speed must be positive")
    timeline = rows(run / "timeline.jsonl")
    robot_dir = next(iter(sorted((run / "robot/model_policy").glob("layout_*"))), run / "robot/model_policy")
    trace = rows(robot_dir / "trace.jsonl")
    decisions = sorted(
        (r for r in trace if r.get("kind") == "decision"), key=lambda r: float(r.get("t_apply", r.get("t_issue", 0)))
    )
    episode_path = run / "episode.json"
    episode = json.loads(episode_path.read_text()) if episode_path.exists() else {}
    if episode.get("task") == "smores" and episode.get("atomic_results"):
        steps = [r for r in episode["atomic_results"] if "t_start" in r and "t_end" in r]
        mine = [r for r in steps if str(r.get("actor", "0")) == "0"]
        episode["human"] = dict(episode.get("human") or {}, skills=mine)
        if episode.get("condition") == "pair":
            episode.update(n_people=2, people=[[r for r in steps if str(r.get("actor")) == a] for a in ("0", "1")])
    episode.setdefault("profile", episode.get("engine", {}).get("profile", {}))
    robot_name = next((r["meta"]["model"] for r in decisions if (r.get("meta") or {}).get("model")), None)
    robot_name = robot_name or episode.get("robot_model")
    human_name = episode.get("human_model")
    labels = {
        "human": human_word("사람" if language == "ko" else "PERSON") + (f" · {human_name}" if human_name else ""),
        "robot": ("로봇" if language == "ko" else "ROBOT") + (f" · {robot_name}" if robot_name else ""),
    }
    if not decisions:
        labels["robot"] = (
            ("사람 B" if language == "ko" else "HUMAN B")
            if episode.get("n_people") == 2
            else ("반대편 작업 시점" if language == "ko" else "Opposite-side view")
        )
    records = {"human": sorted((r for r in timeline if "k" in r), key=lambda r: float(r["t"])), "robot": decisions}
    if not records["human"]:
        records["human"] = qwen_decisions(run)
        timeline = timeline + [r for r in records["human"] if r.get("partner_message")]
    events = []
    for r in trace:
        if r.get("kind") == "result" and r.get("action") == "say" and r.get("result"):
            events.append(dict(t=float(r["t"]), actor="robot", text=r["result"]))
    for r in timeline:
        if r.get("partner_message"):
            events.append(dict(t=float(r["t"]), actor="human", text=r["partner_message"]))
    messages_path = run / "messages.json"
    if messages_path.exists():
        events = [
            dict(t=float(m["t"]), actor="robot" if m["who"] == "robot" else "human", text=m["text"])
            for m in json.loads(messages_path.read_text())
        ]
    human_inputs = []
    for path in sorted((run / "human").glob("decision-*/input.json")):
        human_inputs.append(json.loads(path.read_text()))
    prompt_inputs = rows(robot_dir / "prompts.jsonl")
    for event in events:
        event["sent_t"] = event["t"]
        received = []
        if event["actor"] == "robot":
            for obs in human_inputs:
                if any(message.get("text") == event["text"] for message in obs.get("partner_messages", [])):
                    received.append(float(obs["sim_time_s"]))
        else:
            for prompt in prompt_inputs:
                if any(event["text"] in block and "observation" in block for block in prompt.get("new_blocks", [])):
                    match = next((d for d in decisions if d.get("k") == prompt.get("k")), None)
                    if match:
                        received.append(float(match.get("t_issue", 0)))
        received = [t for t in received if t >= event["sent_t"] - 1e-6]
        event["received_t"] = min(received) if received else None
        event["t"] = event["received_t"] if received else event["sent_t"]
    events.sort(key=lambda e: e["t"])
    for event in events:
        matches = [
            r
            for r in records[event["actor"]]
            if ((r.get("args") or {}).get("say") if event["actor"] == "robot" else r.get("partner_message"))
            == event["text"]
            and float(r.get("t_issue", r.get("t", 0))) <= event["t"] + 1e-6
        ]
        if matches:
            decision = matches[-1]
            event["decision"] = int(decision["k"]) + 1
            event["decision_t"] = float(decision.get("t_issue", decision.get("t", 0)))
    sources = []
    if episode.get("goal") or episode.get("profile"):
        sources.append(
            dict(
                title="공유 과제 · 저장된 명세",
                source="episode.json",
                text=episode.get("goal", "")
                + "\n\n"
                + json.dumps(episode.get("profile", {}), ensure_ascii=False, indent=2),
            )
        )
    for title, path in (
        ("사람에게 주어진 지시 · 전체 스킬 목록 포함", run / "human/static_prompt.txt"),
        ("로봇에게 주어진 지시", robot_dir / "instructions.txt"),
        ("로봇의 실제 제어 도구", robot_dir / "tool_schema.json"),
    ):
        if path.exists():
            sources.append(dict(title=title, source=str(path.relative_to(run)), text=path.read_text()))
    first_path = run / "human/decision-000/input.json"
    if first_path.exists():
        first = json.loads(first_path.read_text())
        available = first.get("human_engine", {}).get("available_tasks", [])
        sources.insert(
            1,
            dict(
                title="사람의 첫 관측에서 실행 가능한 스킬",
                source=str(first_path.relative_to(run)),
                text=f"Observation time: {first.get('sim_time_s')} s\n\n"
                + json.dumps(available, ensure_ascii=False, indent=2),
            ),
        )
    prompt_rows = rows(robot_dir / "prompts.jsonl")
    if prompt_rows and prompt_rows[0].get("new_blocks"):
        sources.insert(
            1,
            dict(
                title="로봇에게 전달된 실제 과제",
                source=str((robot_dir / "prompts.jsonl").relative_to(run)) + " · first new_blocks[0]",
                text=str(prompt_rows[0]["new_blocks"][0]),
            ),
        )
    evidence = dict(
        episode=episode,
        engine=rows(run / "engine.jsonl"),
        sources=sources,
        robot_trace=trace,
        story=story_evidence(run, robot_dir, episode, decisions, language),
        language=language,
    )
    metrics = json.loads(metrics_json.read_text()) if metrics_json is not None else automatic_metrics
    matches = [
        row
        for row in metrics.get("runs", [])
        if str(row["run"]) in (str(run.resolve()), str(run), run.name) or f"state-engine-{row['run']}" in run.parts
    ]
    if len(matches) != 1:
        raise ValueError("metrics JSON must contain exactly one matching run")
    evidence["metrics"] = dict(
        source=str(metrics_json or run / "metrics.json"),
        method={k: v for k, v in metrics.items() if k != "runs"},
        run=matches[0],
    )
    video = video or video_settings()
    with replay_frames.StateFrames(run, presentation=True, camera_size=video["camera_size"], hide_stations=hide_stations) as scene:
        return compose(
            scene,
            run,
            out,
            events,
            records,
            labels,
            evidence,
            start=start,
            end=end,
            limit=limit,
            speed=speed,
            preview=preview,
            video=video,
            camera_videos=camera_videos,
        )


def compose(
    scene,
    run,
    out,
    events,
    records,
    labels,
    evidence,
    *,
    start,
    end,
    limit,
    speed,
    preview=False,
    video=None,
    camera_videos=False,
):
    """Human left, robot right; small overhead and scrolling dialogue in the centre.

    Geometry and colours follow the earlier sandwich_video.Layout.dashboard, scaled
    to 1080p. Only current recorded messages/commands replace the old task fields.
    """
    from PIL import Image, ImageDraw, ImageFont

    video = video or video_settings()
    fps = video["fps"]
    FH = ROBOTCAMS_H if ROBOT_CAMS else H
    if ROBOT_CAMS and video["height"] == H:
        video = dict(video, height=FH)
    dimensions = output_size(W, FH, video["height"])
    render_started = time.perf_counter()
    language = evidence.get("language", "en")
    tr = lambda en, ko: human_word(ko if language == "ko" else en)
    story = evidence["story"]
    duration = scene.duration
    goal_progress = evidence["episode"].get("M2_progress") or {}
    goal_timeline = [row for row in goal_progress.get("timeline") or [] if "t" in row and "done" in row]
    goal_total = goal_progress.get("total")
    if not goal_timeline and isinstance(evidence["episode"].get("goal_progress"), list):
        rows = evidence["episode"]["goal_progress"]
        goal_timeline = [dict(t=float(row["t"]), done=int(row["completed"])) for row in rows if "completed" in row]
        goal_total = (evidence["episode"].get("native_goal") or {}).get("N")
    events = [event for event in events if 0 <= event["t"] <= duration]
    times = [event["t"] for event in events]
    record_times = {
        actor: [float(r.get("t_issue", r.get("t", 0))) for r in values] for actor, values in records.items()
    }
    colors = {"human": "#118777", "robot": "#3563df"}
    episode = evidence["episode"]
    engine = list(evidence["engine"])
    if any(row.get("state") and not row.get("item_progress") for row in engine):
        from cooke.tasks.state_rules import slot_steps, item_progress

        engine = [
            (
                dict(
                    row,
                    recipe_progress=slot_steps(episode["profile"], row["state"]),
                    item_progress=item_progress(episode["profile"], row["state"]),
                )
                if row.get("state") and not row.get("item_progress")
                else row
            )
            for row in engine
        ]
    headline = (episode.get("report") or {}).get("headline") or (episode.get("engine") or {}).get("headline") or {}
    if engine and "success" in headline and "served" in headline:
        final_row = json.loads(json.dumps(engine[-1]))
        final_row["t"] = duration
        final_row["sandwich"] = (episode.get("engine") or {}).get("sandwich", final_row.get("sandwich"))
        detail = final_row.get("item_progress")
        if detail:
            detail["finalization"].update(served=headline["served"], success=headline["success"])
            if headline["success"]:
                for step in detail["steps"].values():
                    if step.get("needed"):
                        step["done"] = True
        engine = [row for row in engine if float(row["t"]) < duration] + [final_row]
    engine_times = [float(row["t"]) for row in engine]
    fruit = bool(engine) and "skewers" in engine[0]
    skills = (episode.get("human") or {}).get("skills", [])
    if not skills and isinstance(episode.get("people"), list):
        skills = [skill for person in episode["people"] for skill in person]
    metrics = evidence.get("metrics")
    metric_row = metrics["run"] if metrics else {}
    metric_method = metrics["method"] if metrics else {}
    if str(metric_method.get("status", "")).startswith("unavailable:"):
        metric_method = dict(metric_method, references=[])
    metric_trace = metric_row.get("trace", [])
    chat_height = 333
    progress_note = None
    if PROGRESS_TASK:
        from cooke.evaluation import task_progress

        try:
            points, info = task_progress.trace(PROGRESS_TASK, run, PROGRESS_REF, PROGRESS_SKILL_CHECK)
            metric_trace = [dict(t=float(t), progress=float(p)) for t, p in points]
        except Exception as exc:  # noqa: BLE001  shown as text, never a made-up curve
            info, metric_trace = dict(horizon_s=task_progress.horizon_s(PROGRESS_TASK)), []
            progress_note = str(exc).splitlines()[0][:80] if str(exc) else type(exc).__name__
        metric_method, metric_row = dict(horizon_s=info.get("horizon_s"), references=[], scores_pending=True), {}
    if metrics:
        metrics = dict(
            metrics,
            activity_definition="human and robot: decision issue times; not activity durations or food contribution",
            unknown_activity="unrecorded or unfinished human spans remain unclassified",
            graph_definition="provided remaining-time progress trace, shown only through current replay time",
        )
    final_inside = (episode.get("engine") or {}).get("sandwich", {}).get("inside", {})
    requested = dict((episode.get("profile") or {}).get("fillings", {}))
    cleanup_unmeasured = (
        bool(metrics)
        and not metric_method.get("scores_pending")
        and (
            metric_row.get("cleanup_unmeasured", False)
            or any(final_inside.get(name, 0) > amount for name, amount in requested.items())
        )
    )
    if metrics:
        metrics["cleanup_unmeasured"] = cleanup_unmeasured
        metrics["score_display"] = (
            "conditional cleanup-zero bound within the same approximation" if cleanup_unmeasured else "estimate"
        )
    robot_cap = None
    for source in evidence["sources"]:
        if source["source"].endswith("instructions.txt"):
            match = re.search(r"(\d+) LLM calls", source["text"])
            if match:
                robot_cap = int(match[1])
    meta = dict(
        run=str(run),
        end_sim_s=duration,
        speed=speed,
        source="Recorder state replay",
        continuous_motion=True,
        messages=events,
        time_origin_s=scene.origin,
        layout_source="sandwich_video.Layout.dashboard",
        dialogue_hold_s=0.5,
        unknown_delivery_count=sum(event.get("received_t") is None for event in events),
        intro_sources=evidence["sources"],
        language=language,
        story=story,
        fps=fps,
        dimensions=list(dimensions),
        video=video,
        metrics=metrics,
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    def text(draw, value, xy, width, size=24, color="#192331", max_lines=None):
        lines = wrap(str(value), width, size)
        if max_lines is not None and len(lines) > max_lines:
            lines = (*lines[: max_lines - 1], lines[max_lines - 1].rstrip() + " …")
        for index, line in enumerate(lines):
            draw_line(draw, line, (xy[0], xy[1] + index * math.ceil(size * 1.32)), size, color)
        return len(lines) * math.ceil(size * 1.32)

    def card(draw, box, fill="white"):
        draw.rounded_rectangle(box, radius=16, fill=fill, outline="#dce2ea", width=1)

    def draw_metrics(draw, t):
        draw.line((638, 843, 1282, 843), fill="#dce2ea")
        text(
            draw,
            (
                tr("Progress · cumulative-max corrected", "진행 · 누적 최댓값 보정")
                if metric_method.get("smoothing")
                else tr("Team progress V (estimate) · so far", "공동 V 진행(근사) · 현재까지")
            ),
            (640, 850),
            360,
            16,
        )
        left, right, top, bottom = 758, 1280, 878, 919
        x_at = lambda stamp: left + (right - left) * min(duration, max(0, stamp)) / max(duration, 1e-9)
        y_at = lambda progress: bottom - (bottom - top) * min(1, max(0, progress))
        draw.line((left, top, left, bottom, right, bottom), fill="#b7c2d0")
        text(draw, "1", (736, top - 8), 20, 13, "#667384")
        text(draw, "0", (736, bottom - 8), 20, 13, "#667384")
        for ref, ref_color in zip(metric_method.get("references", []), ("#94a3b8", "#159a82")):
            ref_known = [r for r in ref["trace"] if r["t"] <= t]
            ref_points = []
            for i, r in enumerate(ref_known):
                stop = min(t, ref_known[i + 1]["t"] if i + 1 < len(ref_known) else t)
                ref_points.extend(((x_at(r["t"]), y_at(r["progress"])), (x_at(stop), y_at(r["progress"]))))
            if len(ref_points) > 1:
                draw.line(ref_points, fill=ref_color, width=2)
        known = [row for row in metric_trace if row["t"] <= t]
        area, points = progress_area(known, t), []
        for index, row in enumerate(known):
            end_t = min(t, known[index + 1]["t"] if index + 1 < len(known) else t)
            points.extend(((x_at(row["t"]), y_at(row["progress"])), (x_at(end_t), y_at(row["progress"]))))
        if len(points) > 1:
            draw.line(points, fill="#445064", width=3)
            draw.ellipse((points[-1][0] - 3, points[-1][1] - 3, points[-1][0] + 3, points[-1][1] + 3), fill="#445064")
            final_auc = metric_row.get("AUC") if t >= duration - 0.05 else None
            auc_text = (
                tr("AUC: pending", "AUC: 보류")
                if metric_method.get("scores_pending")
                else (
                    f"AUC ({float(metric_method.get('horizon_s', 300)):g}s) · {final_auc:.3f}"
                    if final_auc is not None
                    else (
                        f"AUC so far · {area / float(metric_method.get('horizon_s', 300)):.3f}"
                        if area is not None
                        else "AUC so far · unknown"
                    )
                )
            )
            text(
                draw,
                auc_text,
                (1010, 850),
                272,
                17,
                "#445064",
            )
        else:
            text(
                draw,
                progress_note or tr("no progress trace recorded", "진행 기록 없음"),
                (1000, 850),
                282,
                17,
                "#667384",
            )
        text(draw, "0s", (left, 922), 55, 12, "#667384")
        text(draw, f"{duration:.0f}s", (right - 45, 922), 45, 12, "#667384")
        for actor, y in (("human", 946), ("robot", 968)):
            text(
                draw,
                (
                    tr("Human", "사람") if actor == "human" else tr("Robot", "로봇")
                ),
                (640, y - 5),
                110,
                15,
                colors[actor],
            )
            draw.line((left, y + 3, right, y + 3), fill="#e5e9ef", width=8)
            for stamp in record_times[actor]:
                if stamp <= t:
                    draw.line((x_at(stamp), y - 2, x_at(stamp), y + 8), fill=colors[actor], width=1)
        draw.line((x_at(t), top, x_at(t), 980), fill="#be3434", width=1)
        score = metric_row.get("C", metric_row.get("S"))
        score_text = (f"{score:+.2f}" if score is not None else "N/A") if t >= duration - 0.05 else "at end"
        if metric_method.get("scores_pending"):
            score_text = tr("pending", "보류")
        horizon = metric_method.get("horizon_s")
        horizon_text = f"{horizon:g}" if isinstance(horizon, (int, float)) else "missing"
        text(
            draw,
            tr(f"Terminal S({horizon_text}s): {score_text}", f"종료 상태 S({horizon_text}s): {score_text}")
            + ("*" if cleanup_unmeasured else " ~"),
            (640, 986),
            642,
            19,
            "#445064",
        )
        note = (
            tr("*Cleanup cost = 0 in this estimate", "*동일 근사에서 복구비용 0 기준")
            if cleanup_unmeasured
            else (
                tr(f"Time limit {horizon_text}s (this task's own)", f"시간 상한 {horizon_text}s (이 과제 기준)")
                if metric_method.get("scores_pending")
                else tr(f"Last state held to {horizon_text}s", f"{horizon_text}s까지 종료 상태 유지 가정")
            )
        )
        burden = metric_row.get("human_burden_estimate", {})
        b_value = burden.get("B", metric_row.get("B"))
        b_text = (f"{100*b_value:.1f}%" if b_value is not None else "N/A") if t >= duration - 0.05 else "at end"
        if metric_method.get("scores_pending"):
            b_text = tr("pending", "보류")
        text(
            draw,
            tr("Human burden ~ ", "사람 부담 추정 ") + b_text + ("*" if cleanup_unmeasured else ""),
            (1015, 986),
            266,
            19,
            colors["human"],
        )
        text(
            draw,
            "Grey: solo · Green: two humans · Dark: this run" if metric_method.get("references") else note,
            (640, 1015),
            642,
            15,
            "#667384",
        )

    mono_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    intro_pages = []
    scene_table = []

    def raw_lines(value, width, monospace, size):
        f = ImageFont.truetype(str(mono_path), size) if monospace and mono_path.exists() else font(size)
        if monospace and value.lstrip().startswith(("{", "[")):
            try:
                value = json.dumps(json.loads(value), ensure_ascii=False, separators=(", ", ": "))
            except json.JSONDecodeError:
                pass
        if not monospace:
            value = "\n\n".join(re.sub(r"(?<!\n)\n(?!\n)", " ", part) for part in re.split(r"\n\s*\n", value))
        output = []
        for paragraph in value.split("\n"):
            line = ""
            for token in re.findall(r"\S+\s*|\s+", paragraph):
                if f.getlength(line + token) <= width:
                    line += token
                else:
                    if line:
                        output.append(line.rstrip())
                    line = ""
                    for char in token:
                        if f.getlength(line + char) > width:
                            output.append(line)
                            line = ""
                        line += char
            output.append(line.rstrip())
        return output

    def intro_columns(sections, width, size):
        line_height = max(size + 2, math.ceil(size * 1.3))
        lines = []
        for heading, raw, monospace in sections:
            lines.append((heading, False, True))
            lines.extend((line, monospace, False) for line in raw_lines(raw, width, monospace, size))
            lines.append(("", False, False))
        return lines, line_height, 765 // line_height

    for scene_no, spec in enumerate(story["scenes"], 1):
        columns = 3 if scene_no in (4, 5) else 2
        area_width = 1230 if spec["images"] else 1800
        column_width = (area_width - (columns - 1) * 26) // columns
        for size in range(22, 3, -1):
            lines, line_height, per_column = intro_columns(spec["sections"], column_width, size)
            if len(lines) <= per_column * columns:
                break
        else:
            size = 12
            lines, line_height, per_column = intro_columns(spec["sections"], column_width, size)

        capacity = per_column * columns
        pages = max(1, math.ceil(len(lines) / capacity))
        page_seconds = float(spec["minimum_s"])
        scene_table.append(
            dict(
                scene=scene_no,
                title=spec["title"],
                seconds=pages * page_seconds,
                pages=pages,
                source=spec["source"],
                raw_font_px=size,
            )
        )
        for index in range(pages):
            start_line = index * capacity
            intro_pages.append(
                dict(
                    spec=spec,
                    scene=scene_no,
                    page=index + 1,
                    pages=pages,
                    lines=lines[start_line : start_line + capacity],
                    columns=columns,
                    column_width=column_width,
                    seconds=page_seconds,
                    size=size,
                    line_height=line_height,
                    per_column=per_column,
                )
            )
    meta["scenes"] = scene_table
    meta["crossfade_s"] = 0.4
    meta["raw_text_min_px"] = min(page["size"] for page in intro_pages)
    meta["intro_layout"] = "Static pages preserve the full text. Long scenes continue on the next page."

    def intro_base(page):
        spec = page["spec"]
        image = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(image)
        color = {"ROBOT": colors["robot"], "PERSON": colors["human"], "SKILLS": "#192331"}[spec["role"]]
        d.rounded_rectangle((36, 26, 165, 73), radius=9, fill=color)
        text(d, human_word(spec["role"]), (52, 35), 110, 24, "white")
        text(d, spec["title"], (185, 28), 1670, 34)
        settings = "   |   ".join(f"{key} {val}" for key, val in spec["settings"].items())
        text(d, settings, (40, 91), 1830, 20, color)
        text(d, spec["source"], (40, 132), 1840, 18, "#667384")
        text(
            d,
            tr(
                "Original text; presentation labels added. Missing evidence is marked.",
                "원문을 그대로 표시합니다. 설명 라벨만 추가하며 누락은 missing으로 표시합니다.",
            ),
            (40, 163),
            1830,
            18,
            "#667384",
        )
        for index, (line, monospace, heading) in enumerate(page["lines"]):
            column, row = divmod(index, page["per_column"])
            x, y = 48 + column * (page["column_width"] + 26), 222 + row * page["line_height"]
            highlight = any(
                term in line.lower()
                for term in (
                    "goal:",
                    "shared recipe",
                    "private",
                    "talking",
                    "llm calls",
                    "available_tasks",
                    "blocked_tasks",
                    "progress",
                    "still_needed",
                )
            )
            if highlight:
                d.rectangle(
                    (x - 4, y - 2, x + page["column_width"], y + page["line_height"]),
                    fill="#edf2ff" if spec["role"] == "ROBOT" else "#eaf6f2",
                )
            f = (
                ImageFont.truetype(str(mono_path), page["size"])
                if monospace and mono_path.exists()
                else font(page["size"])
            )
            d.text(
                (x, y), line, font=f, fill=color if heading else "#89929f" if line.startswith("TakeOff_") else "#192331"
            )
        images = spec["images"]
        for index, item in enumerate(images):
            width, height = (260, 255) if len(images) > 1 else (550, 410)
            x, y = 1325 + (index % 2) * 280, 232 + (index // 2) * 300
            if len(images) == 1:
                x = 1325
            if item["path"]:
                with Image.open(item["path"]) as source:
                    tile = source.convert("RGB")
                    tile.thumbnail((width, height))
                    image.paste(tile, (x, y))
            else:
                text(d, "missing: " + item["label"], (x, y), width, 20)
            text(d, item["label"], (x, y + height + 8), width, 18, color)
        text(
            d,
            f"{page['scene']:02d} / 06" + (f" · {page['page']}/{page['pages']}" if page["pages"] > 1 else ""),
            (40, 1025),
            900,
            20,
            "#667384",
        )
        if story["conflicts"]:
            conflict = story["conflicts"][0]
            text(d, "CONFLICT: " + json.dumps(conflict, ensure_ascii=False), (780, 1025), 1090, 18, "#192331", 1)
        return image

    intro_cache = {}

    def draw_intro(page, elapsed=0.0):
        key = (page["scene"], page["page"])
        if key not in intro_cache:
            intro_cache.clear()
            intro_cache[key] = intro_base(page)
            if FH != H:
                padded = Image.new("RGB", (W, FH), "white")
                padded.paste(intro_cache[key], (0, (FH - H) // 2))
                intro_cache[key] = padded
        return intro_cache[key].copy()

    bubbles = []
    for event in events:
        lines = wrap(event["text"], 574, 24)
        bubbles.append((event, lines, 83 + len(lines) * 32))

    def base_frame(t, scroll_offset=0.0):
        image = Image.new("RGB", (W, H), "#f3f5f9")
        d = ImageDraw.Draw(image)
        title = TITLE or (tr("Making fruit skewers together", "함께 과일 꼬치 만들기") if fruit else None)
        d.text(
            (24, 20), title or tr("Making a sandwich together", "함께 샌드위치 만들기"), font=font(30), fill="#192331"
        )
        conditions = story["conditions"]
        timing_value = conditions.get("timing")
        timing_mode = timing_value[0] if isinstance(timing_value, (list, tuple)) and timing_value else timing_value
        timing_text = f"latency {timing_mode}" if fruit and timing_mode in ("free", "charged") else str(timing_value)
        text(
            d,
            CONDITION_LABEL or human_word(timing_text + " · " + str(conditions.get("task_information"))),
            (640, 28),
            700,
            18,
            "#667384",
        )
        d.text((1390, 25), f"{t:05.1f} / {duration:.1f}s  ·  {speed:g}×", font=font(27), fill="#667384")
        engine_index = bisect.bisect_right(engine_times, t) - 1
        progress = engine[engine_index].get("recipe_progress", {}) if engine_index >= 0 else {}
        detail = engine[engine_index].get("item_progress", {}) if engine_index >= 0 else {}
        preparation = detail.get("preparation", {})
        if preparation.get("status") == "observed":
            stages = preparation["stages"]
            counts = [
                f"{stages[key]['observed']}/{stages[key]['required']}" for key in ("loaded", "toasted", "retrieved")
            ]
            text(
                d,
                tr(
                    f"Bread prep: loaded {counts[0]} · toasted {counts[1]} · out {counts[2]}",
                    f"빵 준비: 투입 {counts[0]} · 굽기 {counts[1]} · 꺼냄 {counts[2]}",
                ),
                (640, 46),
                700,
                15,
                "#3563df",
                1,
            )
        shown_progress = detail.get("steps", progress)
        needed = [(name, value) for name, value in shown_progress.items() if value.get("needed") and name != "served"]
        if fruit and engine_index >= 0:
            met_text, cards = fruit_cards(
                engine[engine_index], tr, "person B" if episode.get("n_people") == 2 else "robot"
            )
            text(d, met_text, (24, 65), 140, 21, "#667384")
            width = (W - 170 - 24) // len(cards) - 10
            for index, (name, target, current, met) in enumerate(cards):
                x = 170 + index * (width + 10)
                d.rounded_rectangle((x, 62, x + width, 131), radius=8, fill="#eaf6f2" if met else "#f1f3f5")
                text(d, name + (" ✓" if met else " ○"), (x + 7, 65), width - 14, 16, "#118777" if met else "#667384")
                text(d, target, (x + 7, 86), width - 14, 16, max_lines=1)
                text(d, "now: " + current, (x + 7, 109), width - 14, 14, "#667384", 1)
        elif needed:
            done = sum(bool(value.get("done")) for _, value in needed)
            text(d, tr(f"Assembly {done}/{len(needed)}", f"조립 {done}/{len(needed)}"), (24, 65), 180, 21, "#667384")
            sample = engine[engine_index]
            sandwich = sample.get("sandwich") or (sample.get("state") or {}).get("sandwich") or {}
            profile = dict(episode.get("profile") or {})
            changes = [event for event in story["updates"] if float(event.get("t", math.inf)) <= t]
            for change in changes:
                profile.update(change.get("profile", change.get("target", {})))
            inside = sandwich.get("inside", {})
            cards = [
                (
                    tr("BREAD", "빵"),
                    profile.get("bread"),
                    sandwich.get("bread_colours"),
                    progress.get("bottom_bread", {}).get("done"),
                ),
                (
                    tr("TOAST", "굽기"),
                    profile.get("toast"),
                    sandwich.get("toast"),
                    progress.get("toast", {}).get("done"),
                ),
                (
                    tr("CHEESE", "치즈"),
                    profile.get("cheese"),
                    {k: v for k, v in inside.items() if k in ("swiss", "cheddar")},
                    progress.get("cheese", {}).get("done"),
                ),
                (
                    tr("SAUCE", "소스"),
                    profile.get("sauces"),
                    sandwich.get("sauces"),
                    progress.get("sauce", {}).get("done"),
                ),
                (
                    tr("FILLINGS", "속재료"),
                    profile.get("fillings"),
                    {k: inside.get(k, 0) for k in profile.get("fillings", {})},
                    progress.get("fillings", {}).get("done"),
                ),
                (tr("NEVER", "금지"), profile.get("must_not"), "missing: safety history", None),
                (
                    tr("CLOSED / SERVED", "닫기 / 서빙"),
                    True,
                    sandwich.get("closed"),
                    progress.get("served", {}).get("done"),
                ),
            ]

            if detail:
                cards = [
                    (name.replace("_", " ").upper(), row.get("ingredient", name), row["done"], row["done"])
                    for name, row in needed
                ]
                layers = {}
                for name, row in needed:
                    item, _, layer = name.partition("/")
                    if layer:
                        layers.setdefault(item, []).append(row)
                if layers and len(cards) > 10:
                    steps = dict(needed)
                    text(
                        d, tr(f"{len(layers)} in the recipe", f"레시피 {len(layers)}개"), (24, 100), 140, 15, "#667384"
                    )
                    cards = [
                        (
                            item.replace("_", " ").upper(),
                            ", ".join(str(row.get("ingredient")) for row in rows),
                            f"{sum(bool(row.get('done')) for row in rows)}/{len(rows)} placed",
                            bool((steps.get(item) or {}).get("done")),
                        )
                        for item, rows in layers.items()
                    ]
                final = detail["finalization"]
                cards.append(
                    (
                        tr("FINAL", "최종 완료"),
                        tr("served and held", "서빙 후 유지"),
                        (
                            tr("done", "완료")
                            if final.get("success")
                            else (
                                tr("served, holding", "서빙됨, 유지 확인 중")
                                if final.get("served")
                                else tr("not yet served", "아직 서빙 전")
                            )
                        ),
                        final.get("success"),
                    )
                )

            def compact(value):
                if value is None:
                    return "missing"
                if isinstance(value, dict):
                    return ", ".join(f"{k}×{v}" for k, v in value.items()) or "none"
                if isinstance(value, list):
                    return ", ".join(str(v) for v in value) or "none"
                return str(value)

            for index, (name, target, current, met) in enumerate(cards):
                width = min(246, 1722 / len(cards))
                x = 170 + index * width
                d.rounded_rectangle((x, 62, x + width - 10, 131), radius=8, fill="#eaf6f2" if met else "#f1f3f5")
                text(d, name + (" ✓" if met else " ○"), (x + 7, 65), width - 24, 16, "#118777" if met else "#667384")
                text(d, compact(target), (x + 7, 85), width - 24, 18, max_lines=1)
                text(d, "now: " + compact(current), (x + 7, 109), width - 24, 14, "#667384", 1)
        elif goal_timeline:
            done = next(
                (row["done"] for row in reversed(goal_timeline) if float(row["t"]) <= t), goal_timeline[0]["done"]
            )
            text(
                d, tr(f"Goals {done}/{goal_total} met", f"목표 {done}/{goal_total} 달성"), (24, 65), 500, 21, "#667384"
            )
        else:
            text(d, tr("missing: progress state", "현재 진척 기록 없음"), (24, 65), 500, 21, "#667384")
        panels = scene.panels_at(t)
        for actor, x in (("human", 24), ("robot", 1326)):
            text(d, labels[actor], (x + 8, 138), 554, 25, colors[actor], 1)
            if ROBOT_CAMS:
                caption = (tr("Robot head camera (cam_head)", "로봇 헤드캠 (cam_head)") if actor == "robot" else
                           tr("Robot wrist cameras · left | right", "로봇 손목캠 · 왼쪽 | 오른쪽"))  # fmt: skip
            else:
                caption = tr(
                    "Head-camera replay · input views shown in intro", "헤드캠 재생 · 실제 입력 뷰는 도입부 참조"
                )
            text(d, caption, (x + 8, 174), 554, 19, "#667384")
            if ROBOT_CAMS and actor == "human":
                for i, name in enumerate(("cam_left_wrist", "cam_right_wrist")):
                    tile = Image.fromarray(panels[name]).resize((252, 252), Image.Resampling.LANCZOS)
                    image.paste(tile, (x + 30 + i * 258, 329))
                    text(d, name, (x + 30 + i * 258, 586), 252, 17, "#667384", 1)
            else:
                image.paste(Image.fromarray(panels[actor]).resize((510, 510), Image.Resampling.LANCZOS), (x + 30, 200))
            frozen_at = episode.get("robot_frozen_at_s") if actor == "robot" else None
            if isinstance(frozen_at, (int, float)) and t >= frozen_at:
                d.rounded_rectangle((x + 30, 200, x + 540, 250), radius=10, fill="#be3434")
                text(
                    d,
                    tr(
                        f"FROZEN at call cap · {frozen_at:.1f}s · no more calls, arms held",
                        f"호출 한도에서 정지 · {frozen_at:.1f}s · 추가 호출 없음, 팔 고정",
                    ),
                    (x + 44, 211),
                    490,
                    20,
                    "white",
                )
            card(d, (x, 738, x + 570, 1048))
            index = bisect.bisect_right(record_times[actor], t) - 1
            if index < 0:
                text(d, tr("No recorded decision yet", "아직 기록된 모델 판단 없음"), (x + 20, 758), 530, 24, "#667384")
                continue
            row = records[actor][index]
            issued = float(row.get("t_issue", row.get("t", 0)))
            text(
                d,
                tr(
                    f"Decision #{int(row.get('k', index)) + 1:03d} · {issued:.2f}s",
                    f"판단 #{int(row.get('k', index)) + 1:03d} · {issued:.2f}s",
                ),
                (x + 20, 755),
                530,
                25,
                colors[actor],
            )
            if actor == "human":
                command = row.get("command") or {}
                command_text = command.get("task_id") or command.get("type") or row.get("running_skill") or "—"
                if command_text == "continue" and row.get("running_skill"):
                    command_text += " · " + row["running_skill"]
                note, _note_label = row.get("assessment"), tr("assessment · raw", "모델 assessment")
                row.get("result")
            else:
                args = row.get("args") or {}
                command_text = args.get("tool", "—")
                tool = tool_args(args, command_text)
                targets = tool["targets"]
                note, _note_label = tool.get("note"), tr("plan note · raw", "모델 note")
                active = sorted({key.split("_", 1)[0] for key, value in targets.items() if value is not None})
                if active:
                    command_text += " · " + ", ".join(active)
            thought = row.get("latency_s")
            thought_text = f"{thought:.2f}s" if isinstance(thought, (int, float)) else "missing"
            text(
                d,
                tr("Observed", "관측") + f" {issued:.2f}s · " + tr("thought", "추론") + f" {thought_text}",
                (x + 20, 790),
                530,
                18,
                "#667384",
            )
            applying = float(row.get("t_apply", issued))
            if actor == "robot" and t < applying:
                detail = f"Still thinking; output available at {applying:.2f}s"
            elif actor == "human":
                detail = "\n".join(
                    [
                        "motion: " + str(row.get("motion_phase", "missing")),
                        "can start now: " + json.dumps(row.get("available", "missing"), ensure_ascii=False),
                        "assessment: " + str(row.get("assessment", "missing")),
                        "intent: " + str(row.get("intent", "missing")),
                        "choice: "
                        + json.dumps(
                            {
                                k: v
                                for k, v in (row.get("command") or {}).items()
                                if k in ("type", "task_id", "duration_s")
                            }
                            or row.get("choice"),
                            ensure_ascii=False,
                        ),
                        "result: " + str(row.get("result", "missing")),
                    ]
                )
            else:
                next_issue = record_times[actor][index + 1] if index + 1 < len(records[actor]) else math.inf
                results = [
                    r
                    for r in evidence["robot_trace"]
                    if r.get("kind") == "result"
                    and applying <= float(r.get("t", -1)) < next_issue
                    and float(r.get("t", 0)) <= t
                    and r.get("action") != "say"
                ]
                detail = "\n".join(
                    [
                        "plan note: " + str(note or "missing"),
                        "step: " + json.dumps({"tool": command_text, "targets": tool["targets"]}, ensure_ascii=False),
                        "result: " + str(results[-1].get("result") if results else "missing: action result"),
                        "motion finished: missing (acceptance is not completion)",
                    ]
                )
            for detail_size in range(20, 7, -1):
                detail_lines = wrap(detail, 530, detail_size)
                detail_height = math.ceil(detail_size * 1.3)
                if len(detail_lines) * detail_height <= 218:
                    break
            for line_no, line in enumerate(detail_lines):
                d.text((x + 20, 820 + line_no * detail_height), line, font=font(detail_size), fill="#192331")

        if TABLE_VIEW == "side":
            text(d, tr("SHARED TABLE · side replay", "공유 작업대 · 옆에서 본 장면"), (656, 141), 608, 23, "#667384")
        elif TABLE_VIEW == "diagonal":
            text(
                d,
                tr("SHARED TABLE · diagonal replay", "공유 작업대 · 비스듬히 본 장면"),
                (656, 141),
                608,
                23,
                "#667384",
            )
        else:
            text(
                d, tr("SHARED TABLE · overhead replay", "공유 작업대 · 위에서 본 장면"), (656, 141), 608, 23, "#667384"
            )
        image.paste(Image.fromarray(panels["top"]).resize((245, 245), Image.Resampling.LANCZOS), (838, 177))
        card(d, (618, 442, 1302, 1048))
        text(d, tr("DIALOGUE", "대화"), (640, 457), 400, 27)
        count = bisect.bisect_right(times, t)
        text(d, f"{count} / {len(events)}", (1190, 462), 90, 21, "#667384")
        chat = Image.new("RGB", (682, chat_height), "white")
        cd = ImageDraw.Draw(chat)
        visible, total = [], 0
        for bubble in reversed(bubbles[:count]):
            visible.append(bubble)
            total += bubble[2] + 14
            if total > chat_height + scroll_offset:
                break
        y = chat_height - 13 - total + scroll_offset
        for event, lines, height in reversed(visible):
            actor = event["actor"]
            x = 12 if actor == "human" else 56
            card(cd, (x, y, x + 612, y + height), "#eaf6f2" if actor == "human" else "#edf2ff")
            text(
                cd,
                tr("PERSON", "사람") if actor == "human" else tr("ROBOT", "로봇"),
                (x + 18, y + 12),
                574,
                21,
                colors[actor],
            )
            for number, line in enumerate(lines):
                draw_line(cd, line, (x + 18, y + 43 + number * 32), 24, "#192331")
            stamp = tr(f"Said {event.get('sent_t', event['t']):.2f}s", f"발화 {event.get('sent_t', event['t']):.2f}s")
            if "decision" in event:
                stamp += tr(
                    f" · decision #{event['decision']:03d} {event['decision_t']:.2f}s",
                    f" · 판단 #{event['decision']:03d} {event['decision_t']:.2f}s",
                )
            if event.get("received_t") is not None:
                stamp += tr(f" · heard {event['received_t']:.2f}s", f" · 수신 {event['received_t']:.2f}s")
            else:
                stamp += tr(" · not heard by the partner yet", " · 아직 상대에게 전달 안 됨")
            if 0 <= t - event["t"] <= 3 * speed:
                cd.rounded_rectangle((x, y, x + 612, y + height), radius=16, outline=colors[actor], width=3)
            text(cd, stamp, (x + 18, y + height - 28), 574, 16, "#667384")
            y += height + 14
        if not count:
            text(cd, tr("No recorded speech yet", "아직 발화 없음"), (22, 30), 630, 25, "#667384")
        image.paste(chat, (619, 500))
        draw_metrics(d, t)
        for update in story["updates"]:
            if "t" in update and 0 <= t - float(update["t"]) <= 3:
                d.rectangle((24, 1020, W - 24, 1050), fill="#fff0f0")
                text(
                    d,
                    "CARD UPDATE: "
                    + str(update.get("text", update.get("message", json.dumps(update, ensure_ascii=False)))),
                    (35, 1024),
                    1850,
                    18,
                    "#be3434",
                    1,
                )
        human_count = bisect.bisect_right(record_times["human"], t)
        robot_count = bisect.bisect_right(record_times["robot"], t)
        finished = [skill for skill in skills if float(skill["t_end"]) <= scene.origin + t + 1e-8]
        passed = sum(bool(skill.get("task_satisfied", skill.get("ok"))) for skill in finished)
        stats = tr(
            f"Human decisions {human_count} · skills passed {passed} / failed {len(finished)-passed}",
            f"사람 판단 {human_count} · 완료 스킬 성공 {passed} / 실패 {len(finished) - passed}",
        )
        stats += tr(f"     Robot calls {robot_count}", f"     로봇 판단 {robot_count}") + (
            f"/{robot_cap}" if robot_cap else ""
        )
        if robot_count:
            spend = records["robot"][robot_count - 1].get("meta", {}).get("run_spend", {})
            if "cost_usd" in spend:
                stats += f" · API ${spend['cost_usd']:.3f}"
        if metrics and metric_row.get("C", metric_row.get("S")) is not None:
            solo_s, pair_s = metric_method.get("solo_completion_s"), metric_method.get("pair_completion_s")
            reference = (
                tr(
                    f"solo measured {solo_s:g}s / pair measured {pair_s:g}s",
                    f"solo 실측 {solo_s:g}s / pair 실측 {pair_s:g}s",
                )
                if solo_s is not None and pair_s is not None
                else tr("solo measured / pair measured", "solo 실측 / pair 실측")
            )
            reference = metric_method.get("calibration_label") or reference
            stats += tr(
                f"     S estimate: {reference} · last state held to {metric_method['horizon_s']:g}s",
                f"     S 추정: {reference} · T{metric_method['horizon_s']:g} 종료 상태 유지",
            )
        else:
            stats += (
                tr("     AUC and S: pending", "     AUC, S: 보류")
                if metric_method.get("scores_pending")
                else tr("     S: N/A · see metrics report", "     협업 점수 N/A · 점수 보고서 확인")
            )
        text(d, stats, (24, 1053), 1872, 18, "#667384")
        d.rectangle((0, H - 4, int(W * t / max(duration, 1e-9)), H), fill=colors["robot"])
        return image

    @lru_cache(maxsize=64)
    def bold(size):
        bold_path = FONT.with_name("Pretendard-Bold.otf")
        return ImageFont.truetype(str(bold_path), size) if bold_path.is_file() else font(size)

    tints = {"human": "#e4f4ef", "robot": "#e7eefc"}
    ok_style, bad_style = ("#e6f5ec", "#11734f"), ("#fdeceb", "#b42318")
    thinking_style = ("#fff1cc", "#8a5a00")
    paused_style = ("#ffe8dc", "#9c3b12")
    space_holds = [h for h in (episode.get("person_space_holds") or []) if "t" in h]

    def chip(d, xy, label, fill="#1f2a37", color="white", size=17):
        w = d.textlength(label, font=font(size)) + 20
        d.rounded_rectangle((xy[0], xy[1], xy[0] + w, xy[1] + size + 14), radius=8, fill=fill)
        d.text((xy[0] + 10, xy[1] + 6), label, font=font(size), fill=color)

    def tile(image, d, pixels, box, label):
        x0, y0, x1, y1 = box
        image.paste(Image.fromarray(pixels).resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))
        chip(d, (x0 + 10, y0 + 10), label)

    def arm_text(targets, side):
        v = {k.split("_", 1)[1]: val for k, val in (targets or {}).items() if k.startswith(side + "_")}
        if all(val is None for val in v.values()):
            return f"{side}: hold"
        parts = [f"{axis} {v[axis]:+.2f}" for axis in ("x", "y", "z") if isinstance(v.get(axis), (int, float))]
        parts += [f"{name} {v[name + '_deg']:.0f}°" for name in ("roll", "pitch", "yaw")
                  if isinstance(v.get(name + "_deg"), (int, float))]  # fmt: skip
        if isinstance(v.get("gripper"), (int, float)):
            parts.append(f"grip {v['gripper']:.2f}")
        return f"{side}: " + "  ".join(parts)

    def decision_fields(actor, t):
        """(title line, sub line, [(label, value, style)]) for the latest decision of actor at t."""
        index = bisect.bisect_right(record_times[actor], t) - 1
        if index < 0:
            return None
        row = records[actor][index]
        issued = float(row.get("t_issue", row.get("t", 0)))
        thought = row.get("latency_s")
        sub = (
            tr("decided at", "판단")
            + f" {issued:.1f}s · "
            + tr("thought", "추론")
            + (f" {thought:.1f}s" if isinstance(thought, (int, float)) else " —")
        )
        title = tr(f"Decision #{int(row.get('k', index)) + 1:03d}", f"판단 #{int(row.get('k', index)) + 1:03d}")
        fields = []
        if actor == "human":
            hold = next((h for h in space_holds if float(h["t"]) <= t < float(h.get("t_end", math.inf))), None)
            if hold is not None:
                fields.append((tr("STATUS", "상태"), tr(f"PAUSED… {t - float(hold['t']):.0f} s · his next move would touch "
                                                       "the robot", f"멈춤… {t - float(hold['t']):.0f}초째 · 다음 동작이 로봇에 "
                                                       "닿음"), paused_style))  # fmt: skip
            command = row.get("command") or {}
            kind = command.get("type") or row.get("choice") or "—"
            chose = {
                "start_task": f"start {command.get('task_id')}",
                "continue": "continue the running skill",
                "wait": f"wait {command.get('duration_s') or ''} s".replace("  ", " "),
            }.get(kind, str(kind))
            fields.append((tr("DOING", "진행 중"), row.get("running_skill") or tr("nothing (idle)", "없음"), None))
            fields.append((tr("SEES", "판단"), row.get("assessment") or "—", None))
            fields.append((tr("PLANS", "의도"), row.get("intent") or "—", None))
            fields.append((tr("CHOSE", "선택"), chose, "strong"))
            if row.get("partner_message"):
                fields.append((tr("SAYS", "발화"), f"“{row['partner_message']}”", None))
            last = row.get("result")
            if isinstance(last, dict) and last.get("task"):
                good = bool(last.get("ok"))
                fields.append((tr("LAST SKILL RESULT", "직전 스킬 결과"),
                               f"{last['task']} {'OK' if good else 'FAILED'} · {last.get('result', '')}",
                               ok_style if good else bad_style))  # fmt: skip
            if row.get("available"):
                fields.append((tr("COULD START", "시작 가능"), ", ".join(map(str, row["available"])), "muted"))
            return title, sub, fields
        args = row.get("args") or {}
        tool_name = args.get("tool") or "—"
        tool = tool_args(args, tool_name)
        applying = float(row.get("t_apply", issued))
        if t < applying:
            return title, sub, [(tr("STATUS", "상태"), tr(f"THINKING… {t - issued:.0f} s so far · answer at {applying:.1f}s",
                                                       f"추론 중… {t - issued:.0f}초째 · {applying:.1f}s에 출력"),
                                 thinking_style)]  # fmt: skip
        if tool.get("note"):
            fields.append((tr("PLAN", "계획"), tool["note"], None))
        if tool_name == "move_eef":
            targets = tool["targets"]
            fields.append((tr("MOVE", "동작"), arm_text(targets, "left") + "\n" + arm_text(targets, "right"), "strong"))
        else:
            fields.append((tr("ACTION", "동작"), tool_name, "strong"))
        if args.get("say"):
            fields.append((tr("SAYS", "발화"), f"“{args['say']}”", None))
        next_issue = record_times[actor][index + 1] if index + 1 < len(records[actor]) else math.inf
        results = [r for r in evidence["robot_trace"] if r.get("kind") == "result" and r.get("action") != "say"
                   and applying <= float(r.get("t", -1)) < next_issue and float(r.get("t", 0)) <= t]  # fmt: skip
        if results:
            outcome = str(results[-1].get("result"))
            good = outcome.startswith("Accepted")
            fields.append((tr("RESULT", "결과"), outcome, ok_style if good else bad_style))
        return title, sub, fields

    def decision_card(image, d, box, actor, t):
        x0, y0, x1, y1 = box
        card(d, box)
        d.rounded_rectangle((x0, y0, x1, y0 + 84), radius=16, fill=tints[actor])
        d.rectangle((x0, y0 + 60, x1, y0 + 84), fill=tints[actor])
        d.line((x0, y0 + 84, x1, y0 + 84), fill="#dce2ea")
        label, room = labels[actor], x1 - x0 - 32
        size = next((s for s in range(21, 13, -1) if d.textlength(label, font=bold(s)) <= room), 14)
        while d.textlength(label, font=bold(size)) > room and len(label) > 4:
            label = label[:-2].rstrip() + "…"
        d.text((x0 + 18, y0 + 12 + (21 - size) // 2), label, font=bold(size), fill=colors[actor])
        content = decision_fields(actor, t)
        if content is None:
            d.text((x0 + 18, y0 + 48), tr("No decision yet", "아직 판단 없음"), font=font(17), fill="#667384")
            return
        title, sub, fields = content
        d.text((x0 + 18, y0 + 46), title, font=bold(19), fill="#192331")
        sub_x = x0 + 26 + d.textlength(title, font=bold(19))
        sub_size = next((s for s in range(16, 11, -1) if sub_x + d.textlength(sub, font=font(s)) <= x1 - 14), 12)
        d.text((sub_x, y0 + 49 + (16 - sub_size)), sub, font=font(sub_size), fill="#667384")
        inner = x1 - x0 - 36
        for size in range(23, 11, -1):
            plan, y = [], y0 + 100
            for label, value, style in fields:
                vsize = size - 2 if style == "muted" else size
                pad = 10 if isinstance(style, tuple) else 0
                lines = wrap(str(value), inner - 2 * pad, vsize)
                height = 20 + len(lines) * math.ceil(vsize * 1.38) + 2 * pad
                plan.append((label, lines, style, vsize, pad, y))
                y += height + 10
            if y <= y1 - 6:
                break
        for label, lines, style, vsize, pad, y in plan:
            d.text((x0 + 18, y), label, font=bold(13), fill="#8794a6")
            y += 20
            color, weight = "#192331", font(vsize)
            if isinstance(style, tuple):
                fill, color = style
                d.rounded_rectangle((x0 + 14, y - 2, x1 - 14, y + len(lines) * math.ceil(vsize * 1.38) + 2 * pad - 2),
                                    radius=8, fill=fill)  # fmt: skip
            elif style == "strong":
                weight = bold(vsize)
            elif style == "muted":
                color = "#667384"
            for line in lines:
                if y + pad + vsize > y1 - 4:
                    return
                d.text((x0 + 18 + pad, y + pad), line, font=weight, fill=color)
                y += math.ceil(vsize * 1.38)

    def cover(pixels, w, h):
        """Scale to fill w x h without distortion, cropping the centre."""
        im = Image.fromarray(pixels)
        s = max(w / im.width, h / im.height)
        im = im.resize((math.ceil(im.width * s), math.ceil(im.height * s)), Image.Resampling.LANCZOS)
        left, upper = (im.width - w) // 2, (im.height - h) // 2
        return im.crop((left, upper, left + w, upper + h))

    persons = {f"person {k}": v.get("skills") or [] for k, v in (episode.get("pair_persons") or {}).items()}
    if not persons and isinstance(episode.get("people"), list):
        people = episode["people"]
        persons = {"person" if len(people) == 1 else f"person {chr(65 + i)}": rows for i, rows in enumerate(people)}
    if not persons:
        actors = task_timeline(run)
        if "partner" in actors:
            persons = {"person A": actors.get("person", []), "person B": actors["partner"]}
        elif actors.get("person"):
            persons = {"person": actors["person"]}
    persons = persons or {"person": skills}
    if not skills:
        skills = [skill for rows in persons.values() for skill in rows]
    person_colors = {"person": colors["human"], "person A": colors["human"], "person B": "#a0661c"}
    person_tints = {"person": "#e4f4ef", "person A": "#e4f4ef", "person B": "#f8eedd"}

    def person_card(image, d, box, who, now):
        x0, y0, x1, y1 = box
        card(d, box)
        d.rounded_rectangle((x0, y0, x1, y0 + 52), radius=16, fill=person_tints[who])
        d.rectangle((x0, y0 + 32, x1, y0 + 52), fill=person_tints[who])
        d.line((x0, y0 + 52, x1, y0 + 52), fill="#dce2ea")
        model = labels["human"].partition(" · ")[2].removesuffix(" x 2")
        name = labels["human"] if who == "person" else human_word(who.upper() + (f" · {model}" if model else ""))
        d.text((x0 + 18, y0 + 13), name, font=bold(20), fill=person_colors[who])
        sk = persons[who]
        done = [s for s in sk if float(s["t_end"]) <= now]
        running = next((s for s in sk if float(s["t_start"]) <= now < float(s["t_end"])), None)
        y, inner = y0 + 66, x1 - x0 - 36
        d.text((x0 + 18, y), tr("NOW", "진행 중"), font=bold(13), fill="#8794a6")
        y += 20
        current = (running["task"] + tr(f"  (since {float(running['t_start']):.0f} s)", f"  ({float(running['t_start']):.0f}초부터)")
                   if running else tr("idle", "대기"))  # fmt: skip
        d.text((x0 + 18, y), current, font=bold(21), fill="#192331")
        y += 36
        if done and y + 60 < y1:
            last, good = done[-1], bool(done[-1].get("ok"))
            fill, color = ok_style if good else bad_style
            d.text((x0 + 18, y), tr("LAST RESULT", "직전 결과"), font=bold(13), fill="#8794a6")
            y += 20
            lines = wrap(f"{last['task']} {'OK' if good else 'FAILED'} · {last.get('result', '')}", inner - 20, 16)
            lines = lines[: max(1, (y1 - y - 40) // 22)]
            d.rounded_rectangle((x0 + 14, y - 2, x1 - 14, y + len(lines) * 22 + 12), radius=8, fill=fill)
            for i, line in enumerate(lines):
                d.text((x0 + 26, y + 5 + i * 22), line, font=font(16), fill=color)
            y += len(lines) * 22 + 24
        if y + 24 < y1:
            passed = sum(bool(s.get("ok")) for s in done)
            d.text((x0 + 18, y), tr(f"SKILLS SO FAR   {passed} OK · {len(done) - passed} failed",
                                    f"지금까지 스킬   성공 {passed} · 실패 {len(done) - passed}"), font=bold(14), fill="#8794a6")  # fmt: skip
            y += 26
        for s in reversed(done[:-1]):
            if y + 22 > y1 - 8:
                break
            d.ellipse((x0 + 20, y + 6, x0 + 30, y + 16), fill="#2f9e6e" if s.get("ok") else "#d9534f")
            d.text(
                (x0 + 38, y),
                f"{s['task']}  ·  {max(0.0, float(s['t_start'])):.0f}–{float(s['t_end']):.0f} s",
                font=font(15),
                fill="#192331",
            )
            y += 24

    if HUMAN_ROW and not ROBOT_CAMS:
        skill_span = max([duration] + [float(s["t_end"]) - scene.origin for sk in persons.values() for s in sk]) or 1.0

    def skill_timeline(d, box, now):
        x0, y0, x1, y1 = box
        card(d, box)
        d.text((x0 + 18, y0 + 12), tr("SKILL TIMELINE", "스킬 타임라인"), font=bold(17), fill="#192331")
        d.text((x0 + 200, y0 + 15), tr("green = passed · red = failed · grey = running", "초록 = 성공 · 빨강 = 실패 · 회색 = 진행 중"),
               font=font(14), fill="#667384")  # fmt: skip
        left, right = x0 + 110, x1 - 24
        X = lambda stamp: left + (right - left) * min(max(stamp - scene.origin, 0), skill_span) / skill_span
        lane_h = (y1 - y0 - 80) / max(len(persons), 1)
        for i, (who, sk) in enumerate(persons.items()):
            yy = y0 + 50 + i * lane_h
            d.text((x0 + 18, yy + lane_h / 2 - 10), human_word(who), font=bold(16), fill=person_colors[who])
            d.rounded_rectangle((left, yy + 6, right, yy + lane_h - 6), radius=6, fill="#f1f3f5")
            for s in sk:
                start, end = float(s["t_start"]), min(float(s["t_end"]), now)
                if start > now:
                    continue
                fill = "#9aa5b1" if float(s["t_end"]) > now else ("#2f9e6e" if s.get("ok") else "#d9534f")
                d.rounded_rectangle(
                    (X(start) + 1, yy + 8, max(X(end) - 1, X(start) + 3), yy + lane_h - 8), radius=4, fill=fill
                )
                if X(end) - X(start) > 70:
                    short = (
                        s["task"]
                        .replace("SkewerPiece_", "")
                        .replace("ServeSkewer", "Serve")
                        .replace("PickSkewer", "Pick")
                    )
                    d.text((X(start) + 6, yy + lane_h / 2 - 9), short, font=font(13), fill="white")
        d.line((X(now), y0 + 44, X(now), y1 - 26), fill="#be3434", width=2)
        step = 100 if skill_span <= 1200 else 200
        for tick in range(0, int(skill_span) + 1, step):
            d.text((X(tick + scene.origin) - 8, y1 - 24), f"{tick}s", font=font(12), fill="#667384")

    def progress_chart(d, box, t):
        x0, y0, x1, y1 = box
        card(d, box)
        d.text((x0 + 18, y0 + 12), tr("TEAM PROGRESS", "팀 진행도"), font=bold(17), fill="#192331")
        legend = (
            tr(
                "dark = this run · grey = person alone · green = two people",
                "진한 선 = 이 실행 · 회색 = 사람 단독 · 초록 = 사람 둘",
            )
            if metric_trace and not metric_method.get("scores_pending")
            else (
                tr(
                    "dark = this run (the task's own scorer) · AUC and S pending",
                    "진한 선 = 이 실행 (과제 자체 채점) · AUC, S 보류",
                )
                if metric_trace
                else progress_note or tr("no progress trace recorded", "진행 기록 없음")
            )
        )
        d.text((x0 + 190, y0 + 15), legend,
               font=font(14), fill="#667384")  # fmt: skip
        refs = metric_method.get("references", [])
        horizon = max([duration] + [r["trace"][-1]["t"] for r in refs if r.get("trace")])
        left, right, top, bottom = x0 + 44, x1 - 24, y0 + 48, y1 - 30
        X = lambda stamp: left + (right - left) * min(max(stamp, 0), horizon) / horizon
        Y = lambda value: bottom - (bottom - top) * min(1, max(0, value))
        d.line((left, top, left, bottom, right, bottom), fill="#b7c2d0")
        for v in (0, 1):
            d.text((x0 + 22, Y(v) - 8), str(v), font=font(13), fill="#667384")

        def steps(trace, until, color, width):
            points = []
            for i, row in enumerate(trace):
                if row["t"] > until:
                    break
                stop = min(until, trace[i + 1]["t"] if i + 1 < len(trace) else until)
                points += [(X(row["t"]), Y(row["progress"])), (X(stop), Y(row["progress"]))]
            if len(points) > 1:
                d.line(points, fill=color, width=width)

        for ref, color in zip(refs, ("#94a3b8", "#159a82")):
            steps(ref.get("trace", []), horizon, color, 2)
        steps(metric_trace, t, "#445064", 4)
        d.line((X(t), top, X(t), bottom), fill="#be3434", width=2)
        step = 100 if horizon <= 1200 else 200
        for tick in range(0, int(horizon) + 1, step):
            d.text((X(tick) - 8, bottom + 6), f"{tick}s", font=font(12), fill="#667384")

    def human_row_frame(t, base):
        image = Image.new("RGB", (W, H), "#f3f5f9")
        d = ImageDraw.Draw(image)
        image.paste(base.crop((0, 0, W, 134)), (0, 0))
        panels = scene.panels_at(t)
        g, top, cw = 12, 142, (W - 32 - 24) // 3
        ch = cw * 3 // 4
        pair = len(persons) == 2
        third = (
            (panels["robot"], tr("person B's eyes", "사람 B 시점"), "#a0661c")
            if pair
            else (
                (
                    panels.get("rc_cam_head", panels["robot"]),
                    tr("robot head camera (robot parked)", "로봇 헤드캠 (로봇 대기)"),
                    "#2b59c3",
                )
                if "above" not in panels
                else (
                    panels["above"],
                    tr("table from above (no robot in this run)", "위에서 본 작업대 (로봇 없음)"),
                    "#5b6675",
                )
            )
        )
        views = [(panels["human"], tr("person A's eyes", "사람 A 시점") if pair else tr("person's eyes", "사람 시점"), "#1f2a37"),
                 (panels["top"], tr("shared table", "공유 작업대"), "#5b6675"), third]  # fmt: skip
        for i, (pixels, label, fill) in enumerate(views):
            x = 16 + i * (cw + g)
            image.paste(cover(pixels, cw, ch), (x, top))
            chip(d, (x + 10, top + 10), label, fill=fill)
        y0, y1 = top + ch + g, H - 35
        now = scene.origin + t
        if pair:
            mid = (y0 + y1) // 2
            person_card(image, d, (16, y0, 600, mid - 6), "person A", now)
            person_card(image, d, (16, mid + 6, 600, y1), "person B", now)
        else:
            person_card(image, d, (16, y0, 600, y1), "person", now)
        mid = (y0 + y1) // 2
        skill_timeline(d, (612, y0, W - 16, mid - 6), now)
        progress_chart(d, (612, mid + 6, W - 16, y1), t)
        image.paste(base.crop((0, 1050, W, H)), (0, H - 30))
        return image

    def draw_frame(t, scroll_offset=0.0):
        base = base_frame(t, scroll_offset)
        if HUMAN_ROW and not ROBOT_CAMS:
            return human_row_frame(t, base)
        if not ROBOT_CAMS:
            return base
        image = Image.new("RGB", (W, FH), "#f3f5f9")
        d = ImageDraw.Draw(image)
        image.paste(base.crop((0, 0, W, 134)), (0, 0))
        panels = scene.panels_at(t)
        g, top, cw = 12, 142, (W - 32 - 24) // 3
        ch = cw * 3 // 4
        for i, (name, label) in enumerate(
            (("cam_left_wrist", tr("robot left wrist", "로봇 왼쪽 손목캠")),
             ("cam_head", tr("robot head camera", "로봇 헤드캠")),
             ("cam_right_wrist", tr("robot right wrist", "로봇 오른쪽 손목캠")))
        ):  # fmt: skip
            x = 16 + i * (cw + g)
            tile(
                image, d, panels.get("rc_" + name, panels.get(name, panels["robot"])), (x, top, x + cw, top + ch), label
            )
        frozen_at = episode.get("robot_frozen_at_s")
        if isinstance(frozen_at, (int, float)) and t >= frozen_at:
            x = 16 + cw + g
            chip(d, (x + 10, top + ch - 44), tr(f"FROZEN at call cap · {frozen_at:.1f}s · arms held",
                                                f"호출 한도에서 정지 · {frozen_at:.1f}s · 팔 고정"), fill="#be3434")  # fmt: skip
        y0 = top + ch + g
        y1 = y0 + 606
        widths = (380, 394, 684, 394)
        xs = [16]
        for w in widths[:-1]:
            xs.append(xs[-1] + w + g)
        solo = not records["human"]
        table_w = widths[0] + (g + widths[1] if solo else 0)
        table_px = Image.fromarray(panels["top"])
        aspect = table_w / (y1 - y0)
        crop_w = min(table_px.width, int(table_px.height * aspect))
        left = (table_px.width - crop_w) // 2
        crop_h = min(table_px.height, int(crop_w / aspect))
        top_px = (table_px.height - crop_h) // 2
        table_px = table_px.crop((left, top_px, left + crop_w, top_px + crop_h))
        image.paste(table_px.resize((table_w, y1 - y0), Image.Resampling.LANCZOS), (xs[0], y0))
        chip(d, (xs[0] + 10, y0 + 10), tr("shared table", "공유 작업대"), fill="#5b6675")
        if not solo:
            decision_card(image, d, (xs[1], y0, xs[1] + widths[1], y1), "human", t)
        image.paste(base.crop((618, 442, 1302, 442 + (y1 - y0))), (xs[2], y0))
        decision_card(image, d, (xs[3], y0, xs[3] + widths[3], y1), "robot", t)
        image.paste(base.crop((0, 1050, W, H)), (0, FH - 30))
        return image

    run_seconds = max(0, (min(end or duration, duration) - start) / speed) + 0.5 * len(events) + 3
    meta["scenes"].append(dict(scene=7, title="Run replay", seconds=run_seconds))
    meta["total_seconds_estimate"] = sum(row["seconds"] for row in meta["scenes"])
    report = [
        "# Renderer evidence report",
        "",
        f"Run: `{run}`",
        f"Language: `{language}`",
        "",
        "| Scene | Title | Seconds |",
        "|---|---|---:|",
    ]
    report.extend(f"| {row['scene']} | {row['title']} | {row['seconds']:.2f} |" for row in meta["scenes"])
    report += [
        "",
        "## Missing",
        *["- " + item for item in story["missing"]],
        "",
        "## Conflicts",
        *["- " + json.dumps(item, ensure_ascii=False) for item in story["conflicts"]],
        "",
        "Recorded prompts, decisions and speech retain their original language.",
        "Scene 7 replays head cameras; actual attached images are shown in scenes 2 and 5.",
        f"Messages without a verified recipient observation: {meta['unknown_delivery_count']}",
        "Missing recipient time: the bubble appears at sent time and is explicitly marked.",
    ]
    out.with_suffix(".md").write_text("\n".join(report) + "\n")
    if preview:
        if start > duration:
            raise ValueError("preview start exceeds recording duration")
        image = draw_frame(start)
        image.resize(dimensions, Image.Resampling.LANCZOS).save(out)
        preview_dir = out.with_suffix("")
        preview_dir.mkdir(parents=True, exist_ok=True)
        for old_page in preview_dir.glob("scene-??-page-??.png"):
            old_page.unlink()
        for page in intro_pages:
            draw_intro(page).save(preview_dir / f"scene-{page['scene']:02d}-page-{page['page']:02d}.png")
        for stamp in sorted(set([start, 30.0, 62.0, 70.0, duration])):
            if start <= stamp <= duration:
                draw_frame(stamp).save(preview_dir / f"scene-07-{stamp:07.2f}.png")
        meta["preview_directory"] = str(preview_dir)
        out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        return 1

    update_times = [
        float(event["t"]) for event in story["updates"] if "t" in event and 0 <= float(event["t"]) <= duration
    ]
    frames = playback_frames(duration, speed, fps, times, update_times)
    frames = [t for t in frames if t >= start and (end is None or t < end)]
    if limit is not None:
        frames = frames[:limit]
    if not frames:
        raise ValueError("no recorded states cover the requested interval")
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    intro_frames = 0
    with ExitStack() as stack:
        stream = stack.enter_context(video_writer(out, W, FH, fps, video=video))
        cameras = {}
        if camera_videos:
            camera_shapes = {actor: scene.panels_at(frames[0])[actor].shape[:2] for actor in ("human", "robot")}
            for actor in ("human", "robot"):
                camera_path = out.with_name(f"{out.stem}-{actor}.mp4")
                cameras[actor] = stack.enter_context(
                    video_writer(
                        camera_path,
                        camera_shapes[actor][1],
                        camera_shapes[actor][0],
                        fps,
                        video=dict(video, height=camera_shapes[actor][0]),
                    )
                )
            meta["camera_videos"] = {
                actor: dict(
                    path=str(out.with_name(f"{out.stem}-{actor}.mp4")),
                    view="reconstructed head-camera replay",
                    dimensions=list(reversed(camera_shapes[actor])),
                )
                for actor in cameras
            }
        previous_image = None
        if start == 0 and limit is None:
            for page in intro_pages:
                for k in range(round(page["seconds"] * fps)):
                    image = draw_intro(page, k / fps)
                    if previous_image is not None and k < round(0.4 * fps):
                        image = Image.blend(previous_image, image, k / (0.4 * fps))
                    stream.write(image.tobytes())
                    intro_frames += 1
                previous_image = image
        last_count, animation_start, distance = bisect.bisect_right(times, frames[0]), -fps, 0
        for frame_index, t in enumerate(frames):
            count = bisect.bisect_right(times, t)
            if count != last_count:
                distance = sum(bubbles[i][2] + 14 for i in range(last_count, count))
                animation_start, last_count = frame_index, count
            elapsed = (frame_index - animation_start) / (fps * 0.3)
            offset = distance * max(0.0, 1.0 - elapsed) ** 2
            image = draw_frame(t, offset)
            if cameras:
                panels = scene.panels_at(t)
                for actor, camera_stream in cameras.items():
                    camera_stream.write(panels[actor].tobytes())
            if frame_index == len(frames) // 2:
                image.resize(dimensions, Image.Resampling.LANCZOS).save(out.with_suffix(".jpg"))
            if frame_index < round(0.4 * fps) and previous_image is not None:
                image = Image.blend(previous_image, image, frame_index / (0.4 * fps))
            stream.write(image.tobytes())
        for _ in range(3 * fps):
            stream.write(image.tobytes())
            for actor, camera_stream in cameras.items():
                camera_stream.write(panels[actor].tobytes())
    if cameras:
        meta["camera_dialogue_offset_s"] = intro_frames / fps
        meta["camera_output_seconds"] = (len(frames) + 3 * fps) / fps
    count = 3 * fps + intro_frames + len(frames)
    meta["render_wall_s"] = time.perf_counter() - render_started
    meta["output_frames"] = count
    meta["output_seconds"] = count / fps
    meta["output_bytes"] = out.stat().st_size
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="episode folder containing states/manifest.json")
    parser.add_argument(
        "--language",
        choices=("en", "ko"),
        default="en",
        help="Presentation language; recorded raw text is never translated",
    )
    parser.add_argument(
        "--hide-stations",
        action="store_true",
        help="Hide visual station markings in replay; recorded input images remain original",
    )
    parser.add_argument(
        "--camera-videos",
        action="store_true",
        help="Also export synchronized head-camera replay videos (dialogue mode)",
    )
    parser.add_argument("--mode", choices=("grid", "dialogue", "camera"), default="grid")
    parser.add_argument(
        "--video-profile",
        choices=tuple(VIDEO_PROFILES),
        default="standard",
        help="standard: existing quality; share: 720p/15fps; preview: 540p/10fps (dialogue)",
    )
    parser.add_argument("--timing-json", type=Path, help="existing dialogue metadata for synchronized camera export")
    parser.add_argument("--camera", default="cam_head", help="named MuJoCo camera for camera mode")
    parser.add_argument("--fps", type=int, help="output frames per video second; playback speed is unchanged")
    parser.add_argument("--height", type=int, help="output height; width follows the existing layout aspect ratio")
    parser.add_argument("--camera-size", type=int, help="dialogue camera render side length before composition")
    parser.add_argument("--crf", type=int, help="H.264 quality 0–51; higher produces smaller, lower-quality files")
    parser.add_argument("--preset", choices=ENCODER_PRESETS, help="H.264 encoder speed/compression trade-off")
    parser.add_argument("--out", type=Path, help="output MP4; default: FOLDER/views/MODE_replay.mp4")
    parser.add_argument("--speed", type=float, help="playback multiplier (default: grid 1, dialogue 3)")
    parser.add_argument("--start", type=float, default=0.0, help="start seconds relative to time_origin_s (inclusive)")
    parser.add_argument("--end", type=float, help="end seconds relative to time_origin_s (exclusive)")
    parser.add_argument("--limit", type=int, help="maximum output frame count")
    parser.add_argument(
        "--metrics-json", type=Path, help="optional comparison report override; run metrics are always computed"
    )
    parser.add_argument(
        "--preview-only", action="store_true", help="save a dialogue PNG at --start and the first intro PNG"
    )
    args = parser.parse_args()
    try:
        video = video_settings(
            args.video_profile,
            mode=args.mode,
            fps=args.fps,
            height=args.height,
            camera_size=args.camera_size,
            crf=args.crf,
            preset=args.preset,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if (
        not math.isfinite(args.start)
        or args.start < 0
        or (args.end is not None and (not math.isfinite(args.end) or args.end <= args.start))
    ):
        parser.error("start must be nonnegative and end must be later than start")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.camera_videos and args.mode != "dialogue":
        parser.error("--camera-videos requires --mode dialogue")
    if args.preview_only and args.mode != "dialogue":
        parser.error("--preview-only requires --mode dialogue")
    if args.metrics_json is not None and args.mode != "dialogue":
        parser.error("--metrics-json requires --mode dialogue")
    if args.mode == "camera" and args.timing_json is None:
        parser.error("camera mode requires --timing-json")
    filename = "human_grid_replay.mp4" if args.mode == "grid" else "dialogue_replay.mp4"
    if args.preview_only:
        filename = "dialogue_preview.png"
    out = args.out or args.folder / "views" / filename
    options = dict(start=args.start, end=args.end, limit=args.limit, video=video, hide_stations=args.hide_stations)
    started = time.perf_counter()
    if args.mode == "camera":
        out = args.out or args.folder / "views" / f"{args.camera}.mp4"
        count = camera_replay(
            args.folder,
            out,
            timing_json=args.timing_json,
            camera=args.camera,
            video=video,
            hide_stations=args.hide_stations,
        )
    elif args.mode == "dialogue":
        count = dialogue(
            args.folder,
            out,
            speed=args.speed if args.speed is not None else 3.0,
            preview=args.preview_only,
            metrics_json=args.metrics_json,
            language=args.language,
            camera_videos=args.camera_videos,
            **options,
        )
    else:
        from cooke.evaluation.run_metrics import write_metrics

        write_metrics(args.folder, committed=True)
        count = replay(args.folder, out, speed=args.speed if args.speed is not None else 1.0, **options)
    elapsed = time.perf_counter() - started
    sidecar = out.with_suffix(".json")
    metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    metadata.update(video=video, total_wall_s=elapsed, output_frames=count, output_bytes=out.stat().st_size)
    if args.mode == "grid":
        actual_fps = video["fps"] or json.loads((args.folder / "states/manifest.json").read_text())["state_hz"]
        metadata.update(
            fps=actual_fps, dimensions=list(output_size(640, 480, video["height"])), output_seconds=count / actual_fps
        )
    sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"{out}: {count} frames, {out.stat().st_size / 1e6:.2f} MB, {elapsed:.1f} s wall")


if __name__ == "__main__":
    main()
