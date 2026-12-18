"""R, the robot response (stdlib only): seconds per decision, the median over the decisions of an episode.

A decision is one line of kind ``decision`` in the robot's ``model_policy/*/trace.jsonl``; its ``latency_s`` is the
time from sending the robot's observation to the model until the answer arrives (in the latency-aware mode the world
keeps moving for this time). For a VLA alone (MolmoAct 2, pi0.5), a decision is one action-chunk inference (kind
``vla_call``, its ``latency_s`` = the time charged on the simulation clock). When an agent chooses the VLA's
subtasks, R is the agent's time (a failed call counts with its time); a scripted State Engine plan (decisions
a zero token count and no model) is not an agent, so R is then the VLA's time.
"""

from __future__ import annotations

import glob
import json
import os
import statistics


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _scripted(d):
    """A decision of a scripted planner (the State Engine plan): a zero token count, no model and no error. An agent's
    decision names its model, or (a failed call) carries the error."""
    m = d.get("meta") or {}
    tokens = m.get("tokens")
    return (isinstance(tokens, dict) and not any(tokens.get(k) for k in ("input", "output")) and not m.get("model")
            and not m.get("error"))  # fmt: skip


def response(run_dir):
    """{R, R_agent, R_vla, R_decisions, R_vla_calls} for one run directory."""
    agent, vla = [], []
    for tr in sorted(glob.glob(os.path.join(str(run_dir), "**", "model_policy", "*", "trace.jsonl"), recursive=True)):
        with open(tr) as f:
            for line in f:
                if '"kind": "decision"' not in line and '"kind": "vla_call"' not in line:
                    continue
                d = json.loads(line)
                if d.get("kind") == "decision" and _num(d.get("latency_s")) and not _scripted(d):
                    agent.append(d["latency_s"])
                elif d.get("kind") == "vla_call" and _num(d.get("latency_s")):
                    vla.append(d["latency_s"])
    r_agent = statistics.median(agent) if agent else None
    r_vla = statistics.median(vla) if vla else None
    return dict(R=r_agent if r_agent is not None else r_vla, R_agent=r_agent, R_vla=r_vla, R_decisions=len(agent),
                R_vla_calls=len(vla))  # fmt: skip
