"""COOK-E model submissions (SUBMISSION.md): check a robot adapter, run the official protocol, check a bundle.

    python scripts/run/cooke_submission.py check-robot robots/<name>/robot.yaml --out OUT
    python scripts/run/cooke_submission.py evaluate --robot robots/<name>/robot.yaml --refs REFS --out OUT
    python scripts/run/cooke_submission.py verify-submission BUNDLE.cooke.tar.gz --refs REFS --out verdict.json
    python scripts/run/cooke_submission.py render-submission BUNDLE --verdict verdict.json --models M --out V
    python scripts/run/cooke_submission.py mock-server --port 8302     # free stand-ins for tests
    python scripts/run/cooke_submission.py render --eval OUT --out VIDEOS    # videos of your counted rollouts
    python scripts/run/cooke_submission.py check-entries [--base REF]  # the leaderboard entry files

Organiser tools (CPU, offline): ``replay-check`` (re-run recorded rollouts with their recorded model replies and
compare the states), ``model-check`` (re-run recorded model calls with a public checkpoint), ``sanity-report``
(statistics of a bundle).

Run each command with ``--help`` for its options. REFS is a reference set made with
``scripts/verify_refs/verify_refs run`` and ``score`` (README: "Reproduce the references").
"""

import sys

COMMANDS = (
    "check-robot",
    "evaluate",
    "verify-submission",
    "render",
    "render-submission",
    "mock-server",
    "check-entries",
    "replay-check",
    "model-check",
    "sanity-report",
)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    command, rest = argv[0], argv[1:]
    if command == "check-robot":
        from cooke.submission.check_robot import main as run
    elif command == "evaluate":
        from cooke.submission.evaluate import main as run
    elif command == "verify-submission":
        from cooke.submission.verify import main as run
    elif command == "render-submission":
        from cooke.submission.render import main as run
    elif command == "check-entries":
        from cooke.submission.leaderboard import main as run
    elif command == "render":
        from cooke.submission.render import team_main as run
    elif command == "replay-check":
        from cooke.submission.replay_check import main as run
    elif command == "model-check":
        from cooke.submission.model_check import main as run
    elif command == "sanity-report":
        from cooke.submission.sanity import main as run
    else:
        import argparse

        from cooke.submission.mock_servers import serve

        ap = argparse.ArgumentParser(
            prog="cooke_submission.py mock-server",
            description="Free stand-in VLA, agent and person on one local port (tests).",
        )
        ap.add_argument("--port", type=int, default=8302)
        ap.add_argument("--profile", default="molmoact2", help="the VLA profile /health names (molmoact2 or pi05)")
        ap.add_argument("--move", action="store_true", help="the VLA answers with small random moves (not still)")
        a = ap.parse_args(rest)
        serve(a.port, a.profile, move=a.move)
        return 0
    return run(rest)


if __name__ == "__main__":
    sys.exit(main())
