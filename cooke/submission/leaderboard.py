"""``check-entries``: the leaderboard intake check (leaderboard/README.md, SUBMISSION.md "Submit").

    python scripts/run/cooke_submission.py check-entries [--base REF] [--organiser]

Every submission is one file ``leaderboard/entries/<model>_<YYYY-MM-DD>.json``. This command checks every entry file:

- **name**: the file is ``<model>_<date>.json`` with the entry's own ``model`` and ``date``; nothing but entry files
  (and ``.gitkeep``) is in the folder;
- **schema**: the fields of ``leaderboard/schema/entry.schema.json`` (types, required fields, patterns, no unknown
  field). The schema is read with a small built-in JSON Schema reader (the keywords this schema uses), so the check
  needs only Python;
- **contact**: no e-mail address anywhere in the entry (the contact is a GitHub handle);
- **model identity**: ``model_identity`` names a checkpoint with its inference code (both), or a hosted model's
  ``api_model`` (agent track); a VLA names its checkpoint and inference code;
- **review**: the ``review`` block (``readOnly`` in the schema) is filled by the organisers: ``pending``, or
  ``listed`` / ``not listed`` with ``reviewed_on`` (not before ``date``).

With ``--base REF`` (a pull request's base commit) it also compares the entries with ``REF``. A team's pull request
may add entry files without a review and edit its entries that are still pending. It may not fill or change a
review, edit a reviewed entry (send a new entry file instead), or remove or rename an entry. ``--organiser`` allows
those changes (the workflow passes it for organisers' pull requests only).

The check reads JSON files and the local Git history only: no network, no keys, and nothing from an entry is run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import sys

ENTRIES = Path("leaderboard/entries")
SCHEMA = Path("leaderboard/schema/entry.schema.json")
FILE_NAME = re.compile(r"^(?P<model>[a-z0-9][a-z0-9._+-]{0,63})_(?P<date>\d{4}-\d{2}-\d{2})\.json$")
ALLOWED_OTHER = {".gitkeep"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
MAX_ENTRY_BYTES = 1 << 20

PENDING = "pending"
REVIEWED = ("listed", "not listed")

ANNOTATIONS = {"$schema", "$id", "$comment", "title", "description", "readOnly", "examples", "default", "$defs"}
KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "enum",
    "const",
    "pattern",
    "minLength",
    "maxLength",
    "items",
    "minItems",
    "uniqueItems",
    "format",
    "minimum",
    "$ref",
}
TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


class SchemaError(ValueError):
    """The schema file uses something the built-in reader does not understand."""


def _date(text) -> dt.date | None:
    if not isinstance(text, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return None
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


def schema_errors(value, schema: dict, root: dict, where: str = "") -> list[str]:
    """The ways ``value`` breaks ``schema`` (``root`` holds ``$defs``), as ``where: problem`` lines."""
    unknown = set(schema) - KEYWORDS - ANNOTATIONS
    if unknown:
        raise SchemaError(f"{where or '(top)'}: unsupported schema keyword(s) {sorted(unknown)}")
    at = where or "(top)"
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/") or ref[8:] not in root.get("$defs", {}):
            raise SchemaError(f"{at}: unsupported $ref {ref}")
        return schema_errors(value, root["$defs"][ref[8:]], root, where)
    if "type" in schema and not TYPES[schema["type"]](value):
        return [f"{at}: must be of type {schema['type']}"]
    errors = []
    if "const" in schema and value != schema["const"]:
        errors.append(f"{at}: must be {json.dumps(schema['const'])}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{at}: must be one of {', '.join(json.dumps(v) for v in schema['enum'])}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{at}: at least {schema['minLength']} character(s)")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{at}: at most {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{at}: does not match {schema['pattern']}")
        if schema.get("format") == "date" and _date(value) is None:
            errors.append(f"{at}: must be a date YYYY-MM-DD")
        elif schema.get("format") not in (None, "date"):
            raise SchemaError(f"{at}: unsupported format {schema['format']}")
    if "minimum" in schema and TYPES["number"](value) and value < schema["minimum"]:
        errors.append(f"{at}: at least {schema['minimum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{at}: at least {schema['minItems']} item(s)")
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) != len(value):
            errors.append(f"{at}: items must be unique")
        for k, item in enumerate(value):
            errors += schema_errors(item, schema.get("items", {}), root, f"{where}[{k}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{at}: missing field {key}")
        for key, item in value.items():
            path = f"{where}.{key}" if where else key
            if key in props:
                errors += schema_errors(item, props[key], root, path)
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unknown field")
    return errors


def load_schema(root: Path) -> dict:
    schema = json.loads((root / SCHEMA).read_text(encoding="utf-8"))
    if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema" or schema.get("type") != "object":
        raise SchemaError(f"{SCHEMA}: a draft 2020-12 schema of an object")
    return schema


def organiser_fields(schema: dict) -> list[str]:
    """The top-level fields only organisers fill: the ones the schema marks ``readOnly``."""
    return sorted(k for k, v in schema.get("properties", {}).items() if v.get("readOnly"))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def review_errors(entry: dict) -> list[str]:
    """The rules of the organisers' review block that the schema cannot say (see the module help)."""
    review = entry.get("review")
    if not isinstance(review, dict):
        return []
    if review.get("status") == PENDING:
        extra = sorted(set(review) - {"status"})
        return [f"review: pending holds nothing else (found {', '.join(extra)})"] if extra else []
    errors = []
    if review.get("status") in REVIEWED and "reviewed_on" not in review:
        errors.append("review: a review needs reviewed_on")
    reviewed, submitted = _date(review.get("reviewed_on")), _date(entry.get("date"))
    if reviewed and submitted and reviewed < submitted:
        errors.append("review.reviewed_on: before the entry's date")
    return errors


def identity_errors(entry: dict) -> list[str]:
    """``model_identity``: a checkpoint with its inference code, or (agent track) a hosted model's id."""
    identity = entry.get("model_identity")
    if not isinstance(identity, dict):
        return []
    weights = "checkpoint" in identity and "inference_code" in identity
    if ("checkpoint" in identity) != ("inference_code" in identity):
        return ["model_identity: a checkpoint needs its inference_code, and inference_code its checkpoint"]
    if entry.get("track") == "vla" and not weights:
        return ["model_identity: a VLA names its checkpoint and inference_code"]
    if not weights and "api_model" not in identity:
        return ["model_identity: a checkpoint with inference_code, or api_model"]
    return []


def entry_errors(name: str, data: bytes, schema: dict, today: dt.date | None = None) -> list[str]:
    """Every problem of one entry file (its name and its bytes), without the comparison with a base commit."""
    if len(data) > MAX_ENTRY_BYTES:
        return [f"larger than {MAX_ENTRY_BYTES} bytes"]
    try:
        entry = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        return [f"not valid UTF-8 JSON: {error}"]
    errors = schema_errors(entry, schema, schema)
    if not isinstance(entry, dict):
        return errors
    match = FILE_NAME.match(name)
    if not match:
        errors.append("file name: must be <model>_<YYYY-MM-DD>.json")
    elif (match["model"], match["date"]) != (entry.get("model"), entry.get("date")):
        errors.append(f"file name: must be {entry.get('model')}_{entry.get('date')}.json (the entry's model and date)")
    submitted = _date(entry.get("date"))
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if submitted and submitted > today + dt.timedelta(days=1):
        errors.append("date: in the future")
    if any(EMAIL.search(text) for text in _strings(entry)):
        errors.append("an e-mail address: give a GitHub handle as contact and send private details by e-mail")
    return errors + identity_errors(entry) + review_errors(entry)


def _review(entry) -> dict:
    """The review block, with "no block" read as pending."""
    review = entry.get("review") if isinstance(entry, dict) else None
    return review if isinstance(review, dict) else {"status": PENDING}


def change_errors(base: dict[str, bytes], head: dict[str, bytes], organiser: bool) -> list[str]:
    """The changes a team's pull request may not make (``base``/``head``: {file name: bytes} of the entries)."""
    if organiser:
        return []
    errors = []
    for name in sorted(set(base) - set(head)):
        errors.append(f"{name}: removed or renamed (only organisers remove entries)")

    def parse(data):
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None

    for name in sorted(head):
        new = parse(head[name])
        old = parse(base[name]) if name in base else None
        if name in base and base[name] == head[name]:
            continue
        if _review(old).get("status") != PENDING:
            errors.append(f"{name}: already reviewed; send a new entry file instead")
        elif _review(new) != {"status": PENDING}:
            errors.append(f"{name}: review is filled by the organisers only (leave it out)")
    return errors


def entry_files(root: Path) -> tuple[dict[str, bytes], list[str]]:
    """({file name: bytes} of the entry files, problems with other files in the folder)."""
    folder = root / ENTRIES
    files, problems = {}, []
    if not folder.is_dir():
        return files, [f"{ENTRIES}: missing"]
    for path in sorted(folder.iterdir()):
        if path.name in ALLOWED_OTHER:
            continue
        if path.is_symlink() or not path.is_file() or path.suffix != ".json":
            problems.append(f"{ENTRIES / path.name}: only <model>_<date>.json entry files belong here")
            continue
        files[path.name] = path.read_bytes()
    return files, problems


def base_files(root: Path, ref: str) -> dict[str, bytes]:
    """{file name: bytes} of the entry files at commit ``ref`` (local Git history only)."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "--name-only", ref, f"{ENTRIES.as_posix()}/"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    out = {}
    for path in listed:
        name = Path(path).name
        if name.endswith(".json"):
            out[name] = subprocess.run(
                ["git", "-C", str(root), "show", f"{ref}:{path}"], check=True, capture_output=True
            ).stdout
    return out


def check(root: Path, base: str | None = None, organiser: bool = False, today: dt.date | None = None) -> list[str]:
    """Every problem of the leaderboard folder of the checkout ``root`` (empty: all good)."""
    schema = load_schema(root)
    if organiser_fields(schema) != ["review"]:
        raise SchemaError(f"{SCHEMA}: exactly one organisers' (readOnly) field, review")
    head, problems = entry_files(root)
    for name, data in head.items():
        problems += [f"{ENTRIES / name}: {p}" for p in entry_errors(name, data, schema, today)]
    if base:
        problems += [f"{ENTRIES}/{p}" for p in change_errors(base_files(root, base), head, organiser)]
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py check-entries",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--root", type=Path, default=Path("."), help="the COOK-E checkout (default: the current folder)")
    ap.add_argument("--base", help="compare with this commit (a pull request's base): the rules for teams' changes")
    ap.add_argument("--organiser", action="store_true", help="the change comes from an organiser: reviews allowed")
    a = ap.parse_args(argv)
    try:
        problems = check(a.root.resolve(), a.base, a.organiser)
    except (SchemaError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"FAIL cannot check: {error}")
        return 2
    count = len(entry_files(a.root.resolve())[0])
    for line in problems:
        print(f"FAIL {line}")
    print(f"{count} entry file(s): {'PASS' if not problems else f'{len(problems)} problem(s)'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
