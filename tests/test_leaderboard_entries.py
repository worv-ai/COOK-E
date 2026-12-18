"""The leaderboard intake check (cooke/submission/leaderboard.py, leaderboard/): the entry
schema, the file names, the organisers' review and the rules for teams' pull requests. JSON and a local Git repository
only: no network, no model call."""

import copy
import datetime as dt
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.submission import leaderboard as lb  # noqa: E402

TODAY = dt.date(2026, 12, 1)
IDENTITY = {
    "checkpoint": {
        "url": "https://huggingface.co/team/vla",
        "revision": "a" * 40,
        "weights": [{"file": "model-00001-of-00002.safetensors", "sha256": "1" * 64}],
    },
    "inference_code": {"repository": "https://github.com/team/server", "commit": "2" * 40},
}
ENTRY = {
    "format": "cooke-leaderboard-entry/1",
    "model": "my-vla+planner",
    "date": "2026-11-20",
    "track": "vla",
    "base_model": "an open VLA, version 2",
    "method_url": "https://arxiv.org/abs/0000.00000",
    "contact": "team-handle",
    "model_identity": IDENTITY,
    "robot_yaml_sha256": "a" * 64,
    "code": {"commit": "b" * 40, "cooke_version": "1.0"},
    "bundle": {"url": "https://example.org/b.cooke.tar.gz", "sha256": "c" * 64},
    "videos": {"url": "https://example.org/v.videos.tar", "sha256": "e" * 64},
    "evaluation_runs": 2,
}
NAME = "my-vla+planner_2026-11-20.json"
LISTED = {"status": "listed", "reviewed_on": "2026-11-25"}


def _schema():
    return lb.load_schema(ROOT)


def _errors(entry, name=NAME):
    return lb.entry_errors(name, json.dumps(entry).encode(), _schema(), TODAY)


def _root(tmp_path, entries):
    """A checkout with the repository's schema and the given {file name: entry or raw bytes}."""
    (tmp_path / "leaderboard/schema").mkdir(parents=True)
    shutil.copyfile(ROOT / lb.SCHEMA, tmp_path / lb.SCHEMA)
    (tmp_path / lb.ENTRIES).mkdir()
    for name, entry in entries.items():
        data = entry if isinstance(entry, bytes) else json.dumps(entry, indent=1).encode()
        (tmp_path / lb.ENTRIES / name).write_bytes(data)
    return tmp_path


def _git(root, *args):
    env = dict(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t.invalid", GIT_COMMITTER_NAME="t")
    env.update(GIT_COMMITTER_EMAIL="t@t.invalid", HOME=str(root), PATH="/usr/bin:/bin")
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, env=env)


def test_the_repository_folder_passes():
    assert lb.check(ROOT, today=TODAY) == []
    assert lb.organiser_fields(_schema()) == ["review"]


def test_the_readme_template_is_a_valid_entry():
    text = (ROOT / "leaderboard/README.md").read_text()
    block = re.search(r"```json\n(.*?)```", text, re.S)[1]
    entry = json.loads(block)
    assert "review" not in entry
    day = dt.date.fromisoformat(entry["date"])
    assert lb.entry_errors(f"{entry['model']}_{entry['date']}.json", block.encode(), _schema(), day) == []


def test_the_schema_is_valid_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = _schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    assert not list(validator.iter_errors(dict(ENTRY, review=LISTED)))
    bad = dict(ENTRY, contact="a@b.org", extra=1)
    assert len(list(validator.iter_errors(bad))) == len(_errors(bad)) - 1


def test_a_complete_entry_passes_with_or_without_a_pending_review():
    assert _errors(ENTRY) == []
    assert _errors(dict(ENTRY, review={"status": "pending"})) == []
    assert _errors(dict(ENTRY, track="agent", model_identity={"api_model": "vendor/model-x"})) == []


@pytest.mark.parametrize(
    "change, expect",
    [
        (dict(track="robot"), "track: must be one of"),
        (dict(model="My Robot"), "model: does not match"),
        (dict(date="2027-02-30"), "date: must be a date"),
        (dict(contact="someone@example.org"), "contact: does not match"),
        (dict(contact="-bad"), "contact: does not match"),
        (dict(method_url="http://arxiv.org/abs/1"), "method_url: does not match"),
        (dict(robot_yaml_sha256="A" * 64), "robot_yaml_sha256: does not match"),
        (dict(code={"commit": "b" * 12, "cooke_version": "1.0"}), "code.commit: does not match"),
        (dict(code={"commit": "b" * 40}), "code: missing field cooke_version"),
        (dict(bundle={"url": "https://x.org/b", "sha256": "c" * 64, "size": 1}), "bundle.size: unknown field"),
        (dict(score=0.9), "score: unknown field"),
        (dict(format="cooke-leaderboard-entry/2"), "format: must be"),
        (dict(base_model=""), "base_model: at least 1"),
        (dict(evaluation_runs=0), "evaluation_runs: at least 1"),
        (dict(evaluation_runs="2"), "evaluation_runs: must be of type integer"),
        (dict(videos={"url": "https://x.org/v"}), "videos: missing field sha256"),
        (dict(model_identity=dict(IDENTITY, checkpoint=dict(IDENTITY["checkpoint"], weights=[]))), "model_identity"),
        (dict(model_identity={"checkpoint": IDENTITY["checkpoint"]}), "model_identity: a checkpoint needs"),
        (dict(model_identity={"api_model": "vendor/model-x"}), "model_identity: a VLA names its checkpoint"),
        (dict(track="agent", model_identity={}), "model_identity: a checkpoint with inference_code, or api_model"),
    ],
)
def test_schema_problems(change, expect):
    errors = _errors(dict(ENTRY, **change))
    assert any(e.startswith(expect) for e in errors), errors


def test_missing_fields_are_named():
    entry = {k: v for k, v in ENTRY.items() if k not in ("bundle", "videos", "evaluation_runs", "model_identity")}
    errors = _errors(entry)
    for field in ("bundle", "videos", "evaluation_runs", "model_identity"):
        assert f"(top): missing field {field}" in errors


def test_file_name_date_and_email_rules():
    assert any(
        "file name: must be my-vla+planner_2026-11-20.json" in e for e in _errors(ENTRY, "other_2026-11-20.json")
    )
    assert any("file name: must be <model>_" in e for e in _errors(ENTRY, "my-vla+planner.json"))
    future = dict(ENTRY, date="2026-12-10")
    assert "date: in the future" in _errors(future, "my-vla+planner_2026-12-10.json")
    hidden = dict(ENTRY, base_model="ask me at someone@example.org")
    assert any("e-mail address" in e for e in _errors(hidden))
    assert lb.entry_errors(NAME, b"{not json", _schema(), TODAY)[0].startswith("not valid UTF-8 JSON")
    assert lb.entry_errors(NAME, b"[]", _schema(), TODAY) == ["(top): must be of type object"]


def test_the_schema_reader_refuses_keywords_it_does_not_know():
    schema = copy.deepcopy(_schema())
    schema["properties"]["model"]["oneOf"] = [{"type": "string"}]
    with pytest.raises(lb.SchemaError, match="oneOf"):
        lb.schema_errors(ENTRY, schema, schema)


def test_review_rules():
    assert _errors(dict(ENTRY, review=LISTED)) == []
    assert _errors(dict(ENTRY, review={"status": "not listed", "reviewed_on": "2026-11-21", "note": "x"})) == []
    assert "review: pending holds nothing else (found note)" in _errors(
        dict(ENTRY, review={"status": "pending", "note": "x"})
    )
    assert "review: a review needs reviewed_on" in _errors(dict(ENTRY, review={"status": "listed"}))
    early = dict(LISTED, reviewed_on="2026-11-01")
    assert "review.reviewed_on: before the entry's date" in _errors(dict(ENTRY, review=early))
    assert any("review.status: must be one of" in e for e in _errors(dict(ENTRY, review={"status": "gold"})))
    assert any("review.score: unknown field" in e for e in _errors(dict(ENTRY, review=dict(LISTED, score=1))))


def test_public_files_name_no_review_rules():
    words = re.compile(r"verified|verification|self-run|label|receipt|spot.check|replay|rerun|confirmation", re.I)
    for path in ("leaderboard/README.md", "leaderboard/schema/entry.schema.json", "SUBMISSION.md", "robots/README.md"):
        hits = [line for line in (ROOT / path).read_text().splitlines() if words.search(line)]
        assert not hits, (path, hits)


def test_team_changes():
    plain = json.dumps(ENTRY).encode()
    reviewed = json.dumps(dict(ENTRY, review=LISTED)).encode()
    edited = json.dumps(dict(ENTRY, base_model="other")).encode()
    other = "other_2026-11-21.json"
    assert lb.change_errors({}, {NAME: plain}, organiser=False) == []
    assert lb.change_errors({NAME: plain}, {NAME: edited}, organiser=False) == []
    assert lb.change_errors({NAME: reviewed}, {NAME: reviewed, other: plain}, organiser=False) == []
    assert lb.change_errors({}, {NAME: reviewed}, organiser=False) == [
        f"{NAME}: review is filled by the organisers only (leave it out)"
    ]
    assert lb.change_errors({NAME: plain}, {NAME: reviewed}, organiser=False) == [
        f"{NAME}: review is filled by the organisers only (leave it out)"
    ]
    changed = json.dumps(dict(ENTRY, base_model="other", review=LISTED)).encode()
    assert lb.change_errors({NAME: reviewed}, {NAME: changed}, organiser=False) == [
        f"{NAME}: already reviewed; send a new entry file instead"
    ]
    assert lb.change_errors({NAME: plain}, {}, organiser=False) == [
        f"{NAME}: removed or renamed (only organisers remove entries)"
    ]
    for base, head in (({}, {NAME: reviewed}), ({NAME: reviewed}, {NAME: changed}), ({NAME: plain}, {})):
        assert lb.change_errors(base, head, organiser=True) == []


def test_check_against_a_base_commit(tmp_path):
    root = _root(tmp_path, {NAME: ENTRY, ".gitkeep": b""})
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    assert lb.check(root, base="HEAD", today=TODAY) == []
    (root / lb.ENTRIES / NAME).write_text(json.dumps(dict(ENTRY, review=LISTED)))
    assert lb.check(root, base="HEAD", today=TODAY) == [
        f"{lb.ENTRIES}/{NAME}: review is filled by the organisers only (leave it out)"
    ]
    assert lb.check(root, base="HEAD", organiser=True, today=TODAY) == []
    _git(root, "commit", "-q", "-am", "checked")
    (root / lb.ENTRIES / NAME).unlink()
    assert lb.check(root, base="HEAD", today=TODAY) == [
        f"{lb.ENTRIES}/{NAME}: removed or renamed (only organisers remove entries)"
    ]


def test_folder_rules_and_command_line(tmp_path, capsys):
    root = _root(tmp_path, {NAME: ENTRY, "notes.txt": b"x"})
    (root / lb.ENTRIES / "sub").mkdir()
    problems = lb.check(root, today=TODAY)
    assert problems == [
        f"{lb.ENTRIES}/notes.txt: only <model>_<date>.json entry files belong here",
        f"{lb.ENTRIES}/sub: only <model>_<date>.json entry files belong here",
    ]
    assert lb.main(["--root", str(root)]) == 1
    (root / lb.ENTRIES / "notes.txt").unlink()
    (root / lb.ENTRIES / "sub").rmdir()
    assert lb.main(["--root", str(root)]) == 0
    assert capsys.readouterr().out.strip().endswith("1 entry file(s): PASS")
    assert lb.main(["--root", str(root), "--base", "no-such-commit"]) == 2
