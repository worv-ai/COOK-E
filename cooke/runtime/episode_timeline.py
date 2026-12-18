"""Save an event-based HRI timeline as HTML, SVG, PNG, and JPEG.

Times are simulated seconds relative to episode start. Bars describe operator
annotations, not measured motion; completion markers come from physical checks.
"""

import html
import json
from pathlib import Path
from textwrap import fill

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

COLORS = {"human": "#287f83", "robot": "#5377bd", "wait": "#d9a441", "yield": "#d9a441"}
PROCESS_COLORS = {"completed": "#4d8b61", "cancelled": "#c98255", "open_at_end": "#8b7355"}
INK = "#233345"
MUTED = "#64748b"
BACKGROUND = "#fafaf7"
OBJECT_LABELS = {"salad1": "green block", "salad2": "red block"}


def read_intervals(events: list[dict], duration: float) -> list[dict]:
    """Pair annotation events, retaining the actual reason each interval ended."""
    opened = {}
    intervals = []
    for event in events:
        actor = event.get("actor")
        kind = event["type"]
        if kind in ("subgoal_start", "activity_start"):
            if actor in opened:
                raise ValueError(f"Overlapping annotation starts for {actor}")
            opened[actor] = {
                "actor": actor,
                "activity": event["activity"],
                "start": float(event["episode_time"]),
            }
            for key in ("role", "joint_id"):
                if event.get(key) is not None:
                    opened[actor][key] = event[key]
            if event.get("source") is not None:
                opened[actor]["start_source"] = event["source"]
        elif kind in ("subgoal_end", "activity_end"):
            if actor not in opened:
                raise ValueError(f"Annotation end without start for {actor}")
            interval = opened.pop(actor)
            if interval["activity"] != event["activity"]:
                raise ValueError(f"Mismatched annotation end for {actor}")
            intervals.append(
                {
                    **interval,
                    "end": float(event["episode_time"]),
                    "reason": event["reason"],
                    "source": event.get("source"),
                }
            )
    for interval in opened.values():
        intervals.append({**interval, "end": duration, "reason": "open_at_end"})
    return sorted(intervals, key=lambda interval: interval["start"])


def _initial_processes(runtime_initial: dict | None) -> set[str]:
    """Processes already active when a staged recording began."""
    state = runtime_initial or {}
    active = set()
    if float(state.get("grill_side_a_seconds", 0.0)) > 0 and not state.get("seared", False):
        active.add("GrillingSideA")
    if (
        float(state.get("grill_side_b_seconds", 0.0)) > 0
        and state.get("flipped", False)
        and not state.get("cooked", False)
    ):
        active.add("GrillingSideB")
    return active


def read_process_intervals(events: list[dict], duration: float, runtime_initial: dict | None = None) -> list[dict]:
    """Pair physical background-process events without inventing missing starts.

    A declared prepared start may already be partway through grilling.  That
    interval is clipped to recording time zero and marked ``continued``; an
    otherwise orphaned process end is omitted because its start is unknown.
    """
    opened = {
        process: {
            "process": process,
            "start": 0.0,
            "continued": True,
            "continuation": "recording_start",
        }
        for process in _initial_processes(runtime_initial)
    }
    intervals = []
    for event in events:
        kind = event["type"]
        timestamp = float(event["episode_time"])
        if kind == "step_retry":
            for interval in opened.values():
                intervals.append({**interval, "end": timestamp, "reason": "retry"})
            opened.clear()
            continue
        if kind == "runtime_restored":
            restored = event.get("hotdog_process_state")
            if not isinstance(restored, dict):
                continue
            for process in _initial_processes(restored):
                opened[process] = {
                    "process": process,
                    "start": timestamp,
                    "continued": True,
                    "continuation": "retry",
                }
            continue
        if kind not in ("process_start", "process_end"):
            continue
        process = event.get("process")
        if not process:
            continue
        if kind == "process_start":
            if process in opened:
                raise ValueError(f"Overlapping background process starts for {process}")
            opened[process] = {
                "process": process,
                "start": timestamp,
                "continued": False,
                "continuation": None,
            }
        elif process in opened:
            interval = opened.pop(process)
            intervals.append(
                {
                    **interval,
                    "end": timestamp,
                    "reason": event.get("reason", "ended"),
                }
            )
    for interval in opened.values():
        intervals.append({**interval, "end": duration, "reason": "open_at_end"})
    return sorted(intervals, key=lambda interval: (interval["start"], interval["process"]))


def end_description(interval: dict) -> str:
    """Distinguish a completed fetch from an attempt or a waiting annotation."""
    reason = interval["reason"]
    if reason == "completed":
        return (
            "Completed (operator acknowledged)"
            if interval.get("source") == "operator_acknowledgement"
            else "Physically completed"
        )
    if reason == "role_done":
        return "Role done; partner still working"
    if interval["activity"] in ("wait", "yield"):
        return "Waiting annotation ended"
    return {
        "target_changed": "Switched away; not completed in this attempt",
        "episode_saved": "Recording ended; attempt incomplete",
        "failed": "Attempt marked failed",
        "completed_by_partner": "Physically completed by the partner; this label was not executed",
        "open_at_end": "Still open at recording end",
    }.get(reason, f"Attempt ended: {reason}")


def visualize(directory: Path, output: Path, *, jpg_only: bool = False) -> dict:
    """Save a labeled timeline; ``jpg_only`` writes just timeline.jpg (no HTML/SVG/PNG)."""
    manifest = json.loads((directory / "manifest.json").read_text())
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines() if line.strip()]
    duration = max((float(event["episode_time"]) for event in events), default=0.0)
    intervals = read_intervals(events, duration)
    task = manifest["configuration"]["hri_task"]
    schema = manifest["configuration"].get("hri_schema", {})
    process_intervals = read_process_intervals(
        events, duration, manifest["configuration"].get("hotdog_runtime_initial")
    )
    scenario = manifest["configuration"].get("scenario", "scene")
    scenario_title = scenario.replace("-", " ").title()
    show_process_lane = scenario == "hotdog" or bool(process_intervals)
    tasks = {entry["id"]: entry for entry in task["subgoals"]}
    completed = manifest.get("completed_subgoals", [])
    foreground = schema.get("foreground_subgoals") or [
        task_id for task_id, entry in tasks.items() if not entry.get("recovery", False)
    ]
    foreground_completed = [task_id for task_id in foreground if task_id in completed]
    completion_events = [event for event in events if event["type"] == "subgoal_completed"]
    if any(event.get("source") == "retrospective_review" for event in events):
        attribution = (
            "Includes retrospective labels reconstructed from video and controller activity; "
            "see annotation_revision.json."
        )
    elif (
        any(event.get("source") == "state_engine" for event in events)
        or manifest["configuration"].get("recording_provenance") == "engine_directed"
    ):
        attribution = (
            "Task labels were assigned by the local state engine (source state_engine, operator overrides marked); "
            "completion attribution comes from physical holders."
        )
    else:
        attribution = "Human/robot attribution comes from operator labels."

    def label(interval):
        activity = interval["activity"]
        if activity in tasks:
            object_id = tasks[activity].get("object", activity)
            name = OBJECT_LABELS.get(object_id, object_id.replace("_", " "))
            role = f" · {interval['role']}" if interval.get("role") else ""
            return f"{activity} · {name}{role}"
        return activity.upper()

    lanes = ("human", "robot", "process") if show_process_lane else ("human", "robot")
    table_rows = []
    for task_id, entry in tasks.items():
        instruction = entry.get("instruction", label({"activity": task_id}))
        for object_id, object_label in OBJECT_LABELS.items():
            instruction = instruction.replace(f"Fetch {object_id} ", f"Fetch the {object_label} ")
        attempts = [row for row in intervals if row["activity"] == task_id]
        declared = "\n".join(
            f"{'Human' if row['actor'] == 'human' else 'Panda'}: {row['start']:.2f}–{row['end']:.2f} s"
            for row in attempts
        )
        table_rows.append(
            [
                task_id,
                fill(instruction, 70),
                declared or ("MISSING TASK LABEL" if task_id in completed else "Not annotated"),
                "Completed" if task_id in completed else "Not completed",
            ]
        )

    line_height, cell_padding = 0.19, 0.16
    row_heights = [line_height + cell_padding] + [
        max(cell.count("\n") + 1 for cell in row) * line_height + cell_padding for row in table_rows
    ]
    sections = {
        "header": 2.2,
        "overview": 0.55 + len(lanes) * 0.5 + 0.45,
        "detail": 0.9 + max(1, len(intervals)) * 0.45 + 0.8,
        "table": 0.6 + sum(row_heights) if table_rows else 0.0,
        "footer": 1.3,
    }
    height = sum(sections.values())
    fig = Figure(figsize=(16, height))
    canvas = FigureCanvasAgg(fig)
    renderer = canvas.get_renderer()
    fig.patch.set_facecolor(BACKGROUND)
    left, right = 0.25, 0.97

    def from_top(inches):
        return 1 - inches / height

    def axes_at(top, rows_height, x0=left, x1=right):
        return fig.add_axes([x0, from_top(top + rows_height), x1 - x0, rows_height / height])

    def bar_label(ax, start, end, y, text, **style):
        """Label a bar only where the text fits inside it; the detail rows name every interval anyway."""
        artist = ax.text((start + end) / 2, y, text, ha="center", va="center", **style)
        x0, x1 = ax.transData.transform([(start, y), (end, y)])[:, 0]
        if artist.get_window_extent(renderer).width > x1 - x0 - 8:
            artist.remove()

    fig.text(
        0.035, from_top(0.3), f"{scenario_title}: who chose what, when", fontsize=23, weight="bold", color=INK, va="top"
    )
    fig.text(
        0.035,
        from_top(0.95),
        f"{duration:.2f} s recorded  /  {len(foreground_completed)} of {len(foreground)} goal tasks completed  /  "
        f"{'Goal complete' if manifest.get('task_success') else 'Partial episode'}",
        fontsize=12,
        color=MUTED,
        va="top",
    )
    fig.text(0.035, from_top(1.3), f"Episode {directory.name}", fontsize=10, color=MUTED, va="top")
    legend = [
        Patch(color=COLORS["human"], label="Human task annotation"),
        Patch(color=COLORS["robot"], label="Panda task annotation"),
        Patch(
            color=COLORS["wait"],
            label="WAIT / YIELD" if any(row["activity"] == "yield" for row in intervals) else "WAIT",
        ),
    ]
    if show_process_lane:
        legend.append(Patch(color="#8b7355", label="Background cooking process"))
    legend.append(Patch(facecolor="#e8ebef", label="Unlabeled time"))
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.03, from_top(1.6)),
        ncol=len(legend),
        frameon=False,
        fontsize=9,
    )

    top = sections["header"] + 0.55
    overview = axes_at(top, len(lanes) * 0.5)
    top += sections["overview"] - 0.55 + 0.9
    detail = axes_at(top, max(1, len(intervals)) * 0.45)
    top += sections["detail"] - 0.9
    xmax = max(1.0, duration * 1.025)
    tick = 5 if duration <= 30 else 10 if duration <= 90 else 30 if duration <= 240 else 60
    for ax in (overview, detail):
        ax.set_facecolor(BACKGROUND)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(MultipleLocator(tick))
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:g} s")
        ax.grid(axis="x", color="#dfe4e8", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, labelcolor=MUTED, pad=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for y, actor in enumerate(("human", "robot")):
        overview.barh(y, duration, height=0.6, color="#e8ebef")
        for interval in (item for item in intervals if item["actor"] == actor):
            width = interval["end"] - interval["start"]
            color = COLORS.get(interval["activity"], COLORS[actor])
            overview.barh(y, width, left=interval["start"], height=0.6, color=color, edgecolor=BACKGROUND)
            bar_label(
                overview,
                interval["start"],
                interval["end"],
                y,
                interval["activity"].upper(),
                color=INK if interval["activity"] == "wait" else "white",
                weight="bold",
                fontsize=9,
            )
    if show_process_lane:
        overview.barh(2, duration, height=0.6, color="#e8ebef")
        for interval in process_intervals:
            width = interval["end"] - interval["start"]
            color = PROCESS_COLORS.get(interval["reason"], PROCESS_COLORS["open_at_end"])
            overview.barh(2, width, left=interval["start"], height=0.6, color=color, edgecolor=BACKGROUND)
            short = interval["process"].replace("Grilling", "Grill ").replace("Side", "side ")
            if interval["continued"]:
                short += " · continued"
            bar_label(overview, interval["start"], interval["end"], 2, short, color="white", weight="bold", fontsize=8)
        overview.set_yticks([0, 1, 2], ["Human / GR1", "Robot / Panda", "Cooking / background"])
    else:
        overview.set_yticks([0, 1], ["Human / GR1", "Robot / Panda"])
    overview.set_ylim(len(lanes) - 0.5, -0.5)
    overview.set_title("Actor timeline", loc="left", color=INK, fontsize=12, pad=14)
    for event in completion_events:
        if event.get("actor") in ("human", "robot"):
            y = 0 if event["actor"] == "human" else 1
            overview.plot(event["episode_time"], y, marker="D", color="#185e45", markeredgecolor="white", zorder=5)
    for y, interval in enumerate(intervals):
        color = COLORS.get(interval["activity"], COLORS[interval["actor"]])
        width = interval["end"] - interval["start"]
        detail.barh(y, width, left=interval["start"], height=0.6, color=color)
        bar_label(
            detail,
            interval["start"],
            interval["end"],
            y,
            f"{width:.2f} s",
            fontsize=9,
            color=INK if interval["activity"] == "wait" else "white",
        )
        if interval["reason"] == "completed":
            detail.plot(interval["end"], y, marker="D", color="#185e45", markeredgecolor="white", zorder=5)
    detail.set_yticks(
        range(len(intervals)),
        [f"{'Human' if row['actor'] == 'human' else 'Panda'} · {label(row)}" for row in intervals],
    )
    detail.set_ylim(max(1, len(intervals)) - 0.5, -0.5)
    if not intervals:
        detail.text(0.5, 0.5, "No task annotations recorded", transform=detail.transAxes, ha="center", color=MUTED)
    detail.set_title(
        "Annotated attempts and waiting · duration of each interval", loc="left", color=INK, fontsize=12, pad=14
    )
    detail.set_xlabel("Simulated time since recording started", color=MUTED, labelpad=12)
    if table_rows:
        top += 0.6
        annotations = axes_at(top, sum(row_heights), x0=0.035)
        top += sum(row_heights)
        annotations.set_axis_off()
        annotations.set_title("Subgoal annotations", loc="left", color=INK, fontsize=12, pad=14)
        table = annotations.table(
            cellText=table_rows,
            colLabels=["Subgoal", "Task instruction", "Recorded actor / interval", "Final task status"],
            colWidths=[0.18, 0.44, 0.22, 0.16],
            cellLoc="left",
            loc="center",
            bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (row, col), cell in table.get_celld().items():
            cell.set_height(row_heights[row] / sum(row_heights))
            cell.set_edgecolor("#dfe4e8")
            cell.set_facecolor("#edf0f1" if row == 0 else BACKGROUND)
            cell.set_text_props(color=INK, weight="bold" if row == 0 else "normal")
            if row and col == 2 and table_rows[row - 1][col] == "MISSING TASK LABEL":
                cell.set_facecolor("#fff0cc")
                cell.set_text_props(color="#8a4500", weight="bold")
    fig.text(
        0.035,
        from_top(top + 0.4),
        "Bars show declared intent, not verified movement. Diamonds mark "
        + ("physical" if manifest.get("automatic_success_checked", True) else "operator-acknowledged")
        + " task completion.",
        color=MUTED,
        va="top",
    )
    fig.text(
        0.035,
        from_top(top + 0.75),
        "Overlapping bars mean overlapping annotations; they do not establish joint action.\n" + attribution,
        color=MUTED,
        fontsize=9,
        va="top",
    )
    output.mkdir(parents=True, exist_ok=True)
    try:
        for extension in ("jpg",) if jpg_only else ("svg", "png", "jpg"):
            temporary = output / f"timeline.{extension}.tmp"
            try:
                fig.savefig(temporary, format=extension, dpi=180, facecolor=BACKGROUND)
                temporary.replace(output / f"timeline.{extension}")
            finally:
                temporary.unlink(missing_ok=True)
    finally:
        fig.clear()
    result = {
        "duration_seconds": round(duration, 2),
        "intervals": intervals,
        "process_intervals": process_intervals,
        "foreground_completed": len(foreground_completed),
        "foreground_total": len(foreground),
        "output": str(output),
    }
    if jpg_only:
        return result

    rows = []
    for interval in intervals:
        rows.append(
            "<tr>"
            f"<td>{html.escape(interval['actor'].title())}</td><td>{html.escape(label(interval))}</td>"
            f"<td>{interval['start']:.2f} s</td><td>{interval['end']:.2f} s</td>"
            f"<td>{interval['end'] - interval['start']:.2f} s</td>"
            f"<td>{html.escape(end_description(interval))}</td></tr>"
        )
    process_rows = []
    for interval in process_intervals:
        if interval.get("continuation") == "recording_start":
            start = "Recording start (already active)"
        elif interval.get("continuation") == "retry":
            start = f"{interval['start']:.2f} s (restored active after retry)"
        else:
            start = f"{interval['start']:.2f} s"
        process_rows.append(
            "<tr>"
            f"<td>{html.escape(interval['process'])}</td><td>{html.escape(start)}</td>"
            f"<td>{interval['end']:.2f} s</td><td>{interval['end'] - interval['start']:.2f} s</td>"
            f"<td>{html.escape(interval['reason'].replace('_', ' ').title())}</td></tr>"
        )
    process_body = "".join(process_rows) or '<tr><td colspan="5">No background process intervals recorded.</td></tr>'
    process_table = (
        '<h2>Background processes</h2><div class="scroll"><table>'
        "<thead><tr><th>Process</th><th>Start</th><th>End</th><th>Recorded duration</th>"
        "<th>End status</th></tr></thead>"
        f"<tbody>{process_body}</tbody>"
        "</table></div>"
        if show_process_lane
        else ""
    )
    svg = (output / "timeline.svg").read_text()
    svg = svg[svg.index("<svg") :]
    title = html.escape(f"{scenario_title} timeline · {directory.name}")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
body {{ margin:0; background:#f1f3f4; color:{INK}; font:15px/1.6 system-ui,sans-serif; }}
main {{ max-width:1320px; margin:32px auto; padding:24px; background:{BACKGROUND}; border-radius:16px; }}
svg {{ width:100%; height:auto; display:block; }}
h2 {{ font-size:18px; }} p {{ color:{MUTED}; }}
.scroll {{ overflow-x:auto; }} table {{ width:100%; border-collapse:collapse; font-size:14px; }}
th,td {{ padding:12px; border-bottom:1px solid #dde3e8; text-align:left; }} th {{ background:#edf0f1; }}
a {{ color:#315d97; }} .note {{ padding:14px 18px; border-left:4px solid #d9a441; background:#fff5df; }}
</style></head><body><main>{svg}
<p>{html.escape(task['goal'])}</p>
<p class="note">These are measured annotation intervals, not successful task durations.
Final {'physical' if manifest.get('automatic_success_checked', True) else 'operator-acknowledged'} completion: <strong>{html.escape(', '.join(completed) or 'none')}</strong>.
Unlabeled gaps are not automatically WAIT. {html.escape(attribution)}</p>
<h2>Exact intervals</h2><div class="scroll"><table>
<thead><tr><th>Actor</th><th>Annotation</th><th>Start</th><th>End</th><th>Duration</th><th>End status</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
{process_table}
<p>Source: events.jsonl and manifest.json in episode <code>{html.escape(directory.name)}</code>.
All times are simulated seconds relative to episode start.</p>
<p><a href="timeline.png" download>Download PNG</a> · <a href="timeline.jpg" download>Download JPG</a> ·
<a href="timeline.svg" download>Download SVG</a></p>
</main></body></html>"""
    (output / "timeline.html").write_text(document)
    return result
