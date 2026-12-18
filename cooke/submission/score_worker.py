"""The isolated scoring worker of the submission kit (started by scoring.run_worker; not a user command).

    python -I score_worker.py --root REPO --request request.json --out rows.json

It scores each run of the request with hrc_metrics (S, B, W, C, R; each run against the H and H-H of its own seed)
and writes one row per run. It imports only the repository at ``--root`` (given explicitly: ``-I`` keeps the
environment's paths, the user site and the script's folder off the import path), works in an empty folder, has its
network switched off before any scorer is imported, and runs under memory and CPU time limits. The runs' files are
read as data only.
"""

from __future__ import annotations

import argparse
import json
import resource
import socket
import sys
import traceback


def finite(value):
    """JSON-safe: a non-finite float becomes None (the row's value is then missing, as a scorer's None)."""
    if isinstance(value, float) and value != value or value in (float("inf"), float("-inf")):
        return None
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def _no_network(*args, **kwargs):
    raise OSError("the scoring worker has no network")


def block_network() -> None:
    socket.socket = _no_network  # type: ignore[assignment,misc]
    socket.create_connection = _no_network  # type: ignore[assignment]
    socket.getaddrinfo = _no_network  # type: ignore[assignment]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the repository whose scorers are used")
    ap.add_argument("--request", required=True, help="JSON {runs, references, timing_of, state_hz}")
    ap.add_argument("--out", required=True, help="where the rows are written")
    ap.add_argument("--memory-gib", type=int, default=24)
    ap.add_argument("--cpu-s", type=int, default=7200)
    a = ap.parse_args(argv)
    limit = a.memory_gib << 30
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_s, a.cpu_s))
    block_network()
    sys.path[:0] = [a.root, f"{a.root}/scripts/run"]
    with open(a.request) as stream:
        request = json.load(stream)

    from cooke.evaluation.hrc_metrics.__main__ import default_limits, score_one
    from cooke.evaluation.hrc_metrics.efficiency import Efficiency
    from cooke.evaluation.hrc_metrics.records import episode_end, load_json
    from cooke.evaluation.hrc_metrics.tasks import adapter
    from cooke.submission.records import (
        robot_calls,
        states_summary,
        timing_against_states,
        timing_summary,
    )

    if any(run.get("task") == "cleanup" for run in request["runs"]):
        from pathlib import Path
        from scripts.run.cleanup import cleanup_score

        cleanup_score.pin_submission_config(Path(a.root))
    timing_of = request.get("timing_of") or {}
    state_hz = float(request.get("state_hz") or 10.0)

    refs = []
    for r in request["references"]:
        ep = load_json(f"{r['folder']}/episode.json", {}) or {}
        refs.append(
            dict(
                task=adapter(r["task"]).name,
                seed=int(r["seed"]),
                condition=r["condition"],
                folder=r["folder"],
                sim_s=episode_end(ep),
            )
        )
    tasks = {adapter(r["task"]).name for r in request["runs"]}
    limits = default_limits(tasks)
    eff = Efficiency(refs, limits, "own-seed", None)
    rows = []
    for run in request["runs"]:
        try:
            row = score_one(
                run["attempt_id"],
                run["task"],
                int(run["seed"]),
                run["run_dir"],
                ["S", "B", "W", "C", "R"],
                refs,
                limits,
                eff,
            )
        except Exception as error:
            row = dict(status="error", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
        row.update(attempt_id=run["attempt_id"], task=run["task"], seed=int(run["seed"]))
        try:
            row["robot_timing"] = timing_summary(run["run_dir"], timing_of.get(run.get("mode"), "?"),
                                                (request.get("vla_charges") or {}).get(run.get("vla_profile")))
            row["states"] = states_summary(run["run_dir"], state_hz)
            row["states"]["problems"] += timing_against_states(robot_calls(run["run_dir"]), row["states"])
        except Exception as error:
            row["robot_timing"] = row.get("robot_timing") or dict(problems=[f"{type(error).__name__}: {error}"])
            row.setdefault("states", dict(folders={}, problems=[f"{type(error).__name__}: {error}"]))
        rows.append(finite(json.loads(json.dumps(row, default=str))))
    with open(a.out, "w") as stream:
        json.dump(rows, stream, allow_nan=False, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
