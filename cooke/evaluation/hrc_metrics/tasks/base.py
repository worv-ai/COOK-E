"""The task adapter interface: everything task-specific that the five paper metrics need.

Each task module (``sandwich``, ``canape``, ``fruit``, ``smores``, ``cleanup``) defines one ``Adapter`` subclass.
The generic code (``delayed_time``, ``contribution``, ``efficiency``) calls only the hooks below.
"""

from __future__ import annotations

import os
import re


from ..records import find, load_json, load_jsonl

ROBOT_IN_SHARED_SPACE = re.compile(r"/ yam_|partner passage")


class Adapter:
    """Defaults shared by all tasks; a task overrides what differs."""

    name = ""
    repair = None
    robot_wait = None
    block_needs_activity = False
    horizon_uses_limit = False
    units_field = ""

    def activity(self, run_dir):
        """[(actor, start, end, category, task, wait_reason, paused_reason)] from interfaces.jsonl.gz."""
        rows = []
        p = find(run_dir, "interfaces.jsonl.gz")
        for r in load_jsonl(p) if p else []:
            if r.get("event_type") != "human_activity":
                continue
            a = r.get("payload") or {}
            rows.append((str(r.get("actor_id")), float(a["started_s"]), float(a["ended_s"]), a.get("category"),
                         a.get("task") or "", a.get("wait_reason") or "", ""))  # fmt: skip
        return rows

    def robot_block_row(self, category, wait_reason, paused_reason):
        """Is this human activity row a wait caused by the robot's body or a held item in the way?"""
        if category != "wait":
            return False
        if wait_reason.startswith("shared space:") and ROBOT_IN_SHARED_SPACE.search(wait_reason):
            return True
        return bool(self.robot_wait and self.robot_wait.search(wait_reason))

    def holders_timeline(self, run_dir):
        """[(t, {item: holder})], the holders of the task items over time ("robot" / "person" / ...)."""
        return []

    def repair_owner(self, task, start, commands, holders):
        """Who caused the repair step ``task`` that started at ``start``: "robot", "person" or "unk"."""
        return "unk"

    def horizon_fallback(self, run_dir, ep, limit, solo_s):
        """The W horizon when the run's metrics.json has no progress trace (None: not known). ``solo_s``: H's time."""
        return None

    def contribution(self, episode_dir):
        """The progress record: a dict with ``units_field`` (all units done) and ``by_robot`` (robot units)."""
        raise NotImplementedError

    def efficiency_scorer(self, solos, pairs, limit, options):
        """A function ``episode_folder -> (row, horizon_s, scorer_status)`` scored against these references. The row
        holds the scorer's ``B`` (the paper's human burden) and ``A_H``, the reference's active time B divides by."""
        raise NotImplementedError

    @staticmethod
    def read(episode_dir, name):
        """The text of a file of the episode folder, or None."""
        p = os.path.join(str(episode_dir), name)
        if not os.path.isfile(p):
            return None
        with open(p, "rb") as f:
            return f.read().decode("utf-8", "replace")

    @staticmethod
    def engine_holders(run_dir, fruit=False):
        """Holders from engine.jsonl: ``holders`` or ``state.holders``; Fruit's ``held`` {person, robot}."""
        out = []
        for r in load_jsonl(find(run_dir, "engine.jsonl") or ""):
            t = r.get("t")
            h = r.get("holders")
            if h is None and isinstance(r.get("state"), dict):
                h = r["state"].get("holders")
            if fruit and isinstance(r.get("held"), dict):
                h = {i: who for who, items in r["held"].items() for i in items}
            if isinstance(h, dict) and isinstance(t, (int, float)):
                out.append((float(t), {k: (v[0] if isinstance(v, list) and v else v) for k, v in h.items()}))
        return out

    @staticmethod
    def json_file(run_dir, name, default=None):
        return load_json(find(run_dir, name) or "", default)


def last_holder(holders, item, t, window=None):
    """The last holder of ``item`` (or of an item whose name contains it) seen before ``t`` (within ``window`` s)."""
    who = None
    for ht, h in holders:
        if ht >= t:
            break
        if window is not None and ht < t - window:
            continue
        for k, v in h.items():
            if v and (k == item or (item and item in k)):
                who = v
    return who or "none"


def start_task_owner(task, start, commands, holders):
    """Last holder of the item bound to the human's latest ``start_task`` command for this task (Sandwich, Canape)."""
    st = [x for x in commands if x["type"] == "start_task" and x["task"] == task and x["t"] <= start + 0.5]
    return last_holder(holders, st[-1]["binding"], st[-1]["t"]) if st and st[-1]["binding"] else "unk"
