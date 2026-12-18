"""W, the human delayed time caused by the robot (stdlib only).

W is the sum of three disjoint parts, each a share of H's completion time (the one-human reference of the same seed):

- **blocked**: the human's skill is paused because the robot's arm or a held item is in the way, or the human waits
  for the robot to clear a shared space. Source: the shared blocked record (episode.json ``human_blocked`` pause
  intervals, BlockClock) united with the activity log's robot waits (the task's wording, see the adapters);
- **fixing**: the human redoes work the robot left wrong (the task's repair steps whose item the robot held last) or
  puts an item down because of the robot (a recovery step after a ``put_down`` issued while a skill was running),
  without the time already counted as blocked;
- **waiting**: the human has no job it can start (activity ``no_running_task``, or Fruit's explicit "waiting for the
  robot") while the robot holds a task item.

Counting stops at the robot's last command (``robot_frozen_at_s``, else the last robot decision's ``sim_issue``), so
a robot that stops early is not charged for the rest of the episode. Idle time with no robot-held item (no work left
or nothing to do) is not counted; it is reported as ``idle_other_s``. Blocked and fixing time are also cut at the
score horizon recorded in the run (its metrics.json ``horizon_s`` when that file has a progress trace; Fruit: the task
limit; Cleanup: its score.json reference time), as in the paper's numbers.
"""

from __future__ import annotations

import os

from .intervals import cut, length, minus, union
from .records import episode_end, find, load_json, load_jsonl


def blocked_record(ep, end):
    """The pause intervals of the shared blocked record (episode.json ``human_blocked``; first human), or None."""
    hb = (ep or {}).get("human_blocked")
    if isinstance(hb, list):
        hb = hb[0] if hb else None
    if not isinstance(hb, dict):
        return None
    out = []
    for x in hb.get("events", []):
        if "t_end" in x:
            out.append((float(x["t"]), float(x["t_end"]) if x["t_end"] is not None else end))
        elif "give_up" in x and x.get("held_s"):
            out.append((float(x["t"]) - float(x["held_s"]), float(x["t"])))
    return out


def last_robot_command(run_dir, ep):
    """The robot's last command time: ``robot_frozen_at_s``, else the last robot decision's ``sim_issue``."""
    if isinstance(ep.get("robot_frozen_at_s"), (int, float)):
        return float(ep["robot_frozen_at_s"])
    tr = find(run_dir, "trace.jsonl")
    ds = [r for r in load_jsonl(tr) if r.get("kind") == "decision"] if tr else []
    return float(ds[-1].get("sim_issue") or 0) if ds else None


def commands(run_dir):
    """The human's commands from timeline.jsonl: [{t, type, task, binding, running}]."""
    out = []
    for r in load_jsonl(find(run_dir, "timeline.jsonl") or ""):
        c = r.get("command")
        if isinstance(c, dict) and isinstance(r.get("t"), (int, float)):
            out.append(dict(t=float(r["t"]), type=c.get("type"), task=c.get("task_id"), binding=c.get("binding"),
                            running=r.get("running_skill")))  # fmt: skip
    return out


def score_horizon(run_dir, adapter, ep, end, limit, solo_s):
    """The score horizon recorded in the run (module docstring), else ``end``."""
    m = load_json(find(run_dir, "metrics.json") or "", {}) or {}
    r = (m.get("runs") or [{}])[0] if isinstance(m, dict) else {}
    h = m.get("horizon_s") if r.get("trace") else adapter.horizon_fallback(run_dir, ep, limit, solo_s)
    return float(h or (limit if adapter.horizon_uses_limit else None) or end)


def robot_hold_intervals(holders, end):
    """The intervals during which the robot holds at least one task item."""
    out, start = [], None
    for t, h in holders:
        busy = any(v == "robot" for v in h.values())
        if busy and start is None:
            start = t
        if not busy and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, end))
    return union(out)


def delayed_time(run_dir, adapter, *, solo_s, limit=None, end=None, success=None):
    """W and its parts for one run.

    ``run_dir``: the run directory; ``adapter``: the task adapter; ``solo_s``: H's completion time on the run's seed
    (the denominator); ``limit``: the task time limit; ``end``: the episode end in simulated seconds (default: from
    episode.json); ``success``: the run finished the task (only for the ``robot_stopped_early`` flag).
    """
    run_dir = str(run_dir)
    ep = load_json(find(run_dir, "episode.json") or "", {}) or {}
    if end is None:
        end = episode_end(ep)
    rows = adapter.activity(run_dir)
    if end is None:
        end = float(max([e for _, _, e, *_ in rows] or [0]))
    end = float(end)
    horizon = score_horizon(run_dir, adapter, ep, end, limit, solo_s)
    last_cmd = last_robot_command(run_dir, ep)
    human = [x for x in rows if x[0] in ("human", "0")]
    cmds = commands(run_dir)
    holders = adapter.holders_timeline(run_dir)

    rec = blocked_record(ep, end)
    act = union([(s, e) for _, s, e, c, _tk, wr, pr in human if adapter.robot_block_row(c, wr, pr)])
    if rec is None:
        block = act
    elif adapter.block_needs_activity:
        block = union(minus(union(rec), minus(union(rec), act)))
    else:
        block = union(rec + act)
    repair, putdown, idle = [], [], []
    for _, s, e, c, tk, wr, _pr in human:
        if c == "wait" and (wr == "no_running_task" or str(wr).startswith("waiting for the robot")):
            idle.append((s, e))
        elif c != "wait" and adapter.repair and adapter.repair.search(tk):
            if adapter.repair_owner(tk, s, cmds, holders) == "robot":
                repair.append((s, e))
        elif c == "recovery":
            p = [x for x in cmds if x["type"] == "put_down" and x["t"] <= s + 0.5]
            if p and p[-1]["running"]:
                putdown.append((s, e))
    rr = union(minus(repair, block))
    pd = union(minus(putdown, union(block + rr)))
    pre = min(last_cmd if last_cmd is not None else horizon, horizon)
    blocked = length(cut(block, 0, pre))
    fixing = length(cut(rr, 0, pre)) + length(cut(pd, 0, pre))
    stop_at = min(last_cmd, end) if last_cmd is not None else end
    idle = union(idle)
    rob = robot_hold_intervals(holders, end)
    w_iv = cut(union([(max(a, c), min(b, e)) for a, b in idle for c, e in rob if min(b, e) > max(a, c)]), 0, stop_at)
    waiting = length(w_iv)
    idle_other = length(cut(idle, 0, stop_at)) - waiting
    total = blocked + waiting + fixing
    share = (lambda x: x / solo_s) if solo_s else (lambda x: None)
    return dict(W=share(total), W_blocked=share(blocked), W_waiting=share(waiting), W_fixing=share(fixing),
                W_s=total, blocked_s=blocked, waiting_s=waiting, fixing_s=fixing, idle_other_s=idle_other,
                H_s=solo_s, end_s=end, w_horizon_s=horizon, robot_last_s=last_cmd,
                robot_stopped_early=bool(last_cmd is not None and last_cmd < end - 10 and success is not True),
                run_dir_name=os.path.basename(run_dir.rstrip("/")))  # fmt: skip
