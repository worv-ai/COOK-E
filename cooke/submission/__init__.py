"""COOK-E model submissions: the team-side kit and our checker (SUBMISSION.md).

- ``robot_spec``: ``robots/<name>/robot.yaml``, the robot adapter standard (a VLA ``POST /act`` server, or an agent:
  an OpenRouter model id or an OpenAI-compatible endpoint with our act tool).
- ``check_robot``: interface checks of one robot, then one short free episode.
- ``evaluate``: the full official protocol for one robot, every rollout under an attempt id, packed into a bundle.
- ``verify``: our check of a bundle (re-score every trace, attempt list, commit and version, claimed numbers).
- ``mock_servers``: free stand-in servers for tests (a VLA that holds still, an agent and a person that answer with
  schema-valid replies).
- ``leaderboard``: the check of the leaderboard entry files (``leaderboard/entries/<model>_<date>.json``).

Command line: ``python scripts/run/cooke_submission.py --help``.
"""
