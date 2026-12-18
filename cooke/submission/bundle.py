"""The submission bundle: what a team sends, how it is packed, and how the checker opens it safely.

A bundle is one ``.tar.gz`` of a folder::

    manifest.json        commit, cooke_version, env lock, robot file hash, person, attempt list, every file's sha256
    robot.yaml           the robot adapter that ran
    attempts.jsonl       the hash-chained attempt ledger (attempts.py)
    result.json          the team's own scores: one row per counted attempt and the 3b aggregates (results.py)
    references.json      the reference set the team scored against and its check against the frozen file
    runs/<campaign>/campaign.json, source/source.json, source/experiment.yaml, seed-<N>/...   the raw run records

The run records keep everything the scorers read (episode, metrics, activity, engine and interface logs, the
person's and robot's decision records with each robot call's timing) and the recorded simulator states
(``states/*.npz``: checked against the records and replayed into videos). They leave out the compiled MuJoCo models
(never read from a bundle), camera frames, videos and caches (configs/benchmark/submission.yaml ``bundle.exclude``).

Opening a bundle (:func:`safe_extract`) treats it as hostile: regular files and folders only, relative names without
``..``, no duplicates, size and count limits checked while reading, files written with ``O_NOFOLLOW | O_EXCL``. No
member is ever executed, imported or unpickled.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile

from cooke.submission.common import sha256_file

MANIFEST = "manifest.json"
SAFE_NAME = re.compile(r"^[A-Za-z0-9._+@=,:~-]+$")
MAX_NAME = 512


class BundleError(ValueError):
    pass


def excluded(relative: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(relative, p) for p in patterns)


def copy_run(source: Path, target: Path, patterns, keep_source) -> list[str]:
    """Copy one campaign folder into the bundle: its records without the excluded files; of ``source/`` only the
    files in ``keep_source``. Links are never followed or copied. Returns the relative names skipped as links."""
    source, target = Path(source), Path(target)
    skipped = []
    for folder, dirs, files in os.walk(source, followlinks=False):
        here = Path(folder)
        rel_dir = here.relative_to(source).as_posix()
        for name in [d for d in dirs if (here / d).is_symlink()]:
            skipped.append(name if rel_dir == "." else f"{rel_dir}/{name}")
        dirs[:] = sorted(d for d in dirs if not (here / d).is_symlink())
        if rel_dir == "source":
            dirs[:] = []
        for name in sorted(files):
            path = here / name
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            if path.is_symlink():
                skipped.append(rel)
                continue
            if rel_dir == "source":
                if name not in keep_source:
                    continue
            elif excluded("/" + rel, patterns) or Path(rel).parts[-2:] == ("states", "chunks.tar"):
                continue
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    return skipped


def file_list(folder: Path) -> dict:
    """{relative name: {bytes, sha256}} of every file under ``folder`` except the manifest (sorted)."""
    folder = Path(folder)
    out = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise BundleError(f"{path.relative_to(folder)}: a link in the bundle folder")
        if path.is_file():
            rel = path.relative_to(folder).as_posix()
            if rel != MANIFEST:
                out[rel] = dict(bytes=path.stat().st_size, sha256=sha256_file(path))
    return out


def pack(folder: Path, archive: Path, top: str | None = None) -> Path:
    """``folder`` as a .tar.gz whose members are its files under one top folder (``top``, default its name)."""
    folder, archive = Path(folder), Path(archive)
    top = top or folder.name
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(folder.rglob("*")):
            rel = path.relative_to(folder).as_posix()
            info = tar.gettarinfo(str(path), arcname=f"{top}/{rel}")
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if path.is_dir() else 0o644
            if path.is_file():
                with open(path, "rb") as stream:
                    tar.addfile(info, stream)
            elif path.is_dir():
                tar.addfile(info)
    return archive


def _check_name(name: str) -> PurePosixPath:
    if not name or len(name) > MAX_NAME or "\\" in name or "\x00" in name:
        raise BundleError(f"member name {name[:80]!r}: empty, too long or with a backslash")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise BundleError(f"member {name[:80]!r}: not a plain relative name (absolute, '.', '..')")
    if not all(SAFE_NAME.fullmatch(part) for part in path.parts):
        raise BundleError(f"member {name[:80]!r}: characters outside [A-Za-z0-9._+@=,:~-]")
    return path


PAX_LIMIT = 16 << 10
PAX_TOTAL_LIMIT = 256 << 20
BLOCK = tarfile.BLOCKSIZE


def check_archive_file(archive: Path, limits: dict) -> None:
    if archive.is_symlink() or not archive.is_file():
        raise BundleError("submission must be a regular archive")
    bound = limits["max_total_bytes"] + limits["max_members"] * (4 * BLOCK) + PAX_TOTAL_LIMIT + tarfile.RECORDSIZE
    if archive.stat().st_size > bound:
        raise BundleError("compressed archive exceeds the submission size limits")


def snapshot_archive(archive: Path, target: Path, limits: dict) -> str:
    """Hash exactly the capped input bytes that will be unpacked from a private copy."""
    import hashlib

    bound = limits["max_total_bytes"] + limits["max_members"] * (4 * BLOCK) + PAX_TOTAL_LIMIT + tarfile.RECORDSIZE
    digest = hashlib.sha256()
    total = 0
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(archive, flags), "rb") as raw, target.open("xb") as out:
            status = os.fstat(raw.fileno())
            if not stat.S_ISREG(status.st_mode) or status.st_size > bound:
                raise BundleError("submission must be a regular archive within the size limit")
            while block := raw.read(1 << 20):
                total += len(block)
                if total > bound:
                    raise BundleError("archive exceeds the submission size limit")
                digest.update(block)
                out.write(block)
    except OSError as error:
        raise BundleError(f"cannot stage submitted archive ({type(error).__name__})") from None
    return digest.hexdigest()


def _pax_path(data: bytes) -> str | None:
    pos = 0
    seen = set()
    path = None
    while pos < len(data):
        end = data.find(b" ", pos, pos + 8)
        if end < 0 or not data[pos:end].isdigit():
            raise BundleError("invalid PAX record length")
        length = int(data[pos:end])
        stop = pos + length
        if stop <= end + 2 or stop > len(data) or data[stop - 1] != 10:
            raise BundleError("invalid PAX record boundary")
        key, eq, value = data[end + 1:stop - 1].partition(b"=")
        if not eq or key not in {b"path", b"mtime", b"atime", b"ctime", b"uid", b"gid", b"uname", b"gname"} or key in seen:
            raise BundleError("unsupported or repeated PAX metadata")
        seen.add(key)
        if key == b"path":
            path = value.decode("utf-8")
        pos = stop
    return path


def safe_extract(archive: Path, destination: Path, limits: dict) -> Path:
    """Stream regular POSIX members into a fresh private directory with limits before every allocation."""
    import gzip
    from contextlib import ExitStack
    import zlib

    archive, destination = Path(archive), Path(destination)
    check_archive_file(archive, limits)
    destination.mkdir(parents=True, exist_ok=False)
    destination.chmod(stat.S_IRWXU)
    seen, tops = set(), set()
    total = pax_total = 0
    pending = False
    pending_name = None

    def read_exact(stream, size):
        data = stream.read(size)
        if len(data) != size:
            raise BundleError("truncated archive")
        return data

    try:
        with ExitStack() as resources:
            raw = resources.enter_context(archive.open("rb"))
            magic = raw.read(2)
            raw.seek(0)
            stream = resources.enter_context(gzip.GzipFile(fileobj=raw)) if magic == b"\x1f\x8b" else raw
            while True:
                header = read_exact(stream, BLOCK)
                if header == bytes(BLOCK):
                    if pending or read_exact(stream, BLOCK) != bytes(BLOCK):
                        raise BundleError("incomplete end of archive")
                    tail = stream.read(tarfile.RECORDSIZE + 1)
                    if len(tail) > tarfile.RECORDSIZE or any(tail):
                        raise BundleError("unexpected data after archive")
                    break
                member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
                size = member.size
                if size < 0:
                    raise BundleError("negative archive member size")
                if member.type == tarfile.XHDTYPE:
                    pax_total += size
                    if pending or not 0 < size <= PAX_LIMIT or pax_total > PAX_TOTAL_LIMIT:
                        raise BundleError("PAX metadata exceeds the submission size limits")
                    pending_name = _pax_path(read_exact(stream, size))
                    read_exact(stream, -size % BLOCK)
                    pending = True
                    continue
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE):
                    raise BundleError("not a regular file or folder")
                name = pending_name if pending_name is not None else member.name
                path = _check_name(name.removesuffix("/") if member.isdir() else name)
                pending, pending_name = False, None
                if path in seen:
                    raise BundleError(f"member {str(path)!r} appears twice")
                seen.add(path)
                if len(seen) > limits["max_members"]:
                    raise BundleError("too many archive members")
                tops.add(path.parts[0])
                if len(tops) > 1:
                    raise BundleError("more than one top folder")
                target = destination.joinpath(*path.parts)
                if member.isdir():
                    if size:
                        raise BundleError("directory has a payload")
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                relative = "/" + "/".join(path.parts[1:])
                if (path.name.lower().endswith((".mjb", ".mjb.gz"))
                        or excluded(relative, limits.get("exclude", ()))
                        or path.parts[-2:] == ("states", "chunks.tar")):
                    raise BundleError("file is excluded from the submission format")
                if size > limits["max_file_bytes"]:
                    raise BundleError(f"{path.name}: {size} bytes exceeds the per-file limit")
                total += size
                if total > limits["max_total_bytes"]:
                    raise BundleError("archive exceeds the total size limits")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.parent.is_symlink() or not target.parent.resolve().is_relative_to(destination.resolve()):
                    raise BundleError("destination escapes extraction root")
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                with os.fdopen(os.open(target, flags, 0o600), "wb") as out:
                    remaining = size
                    while remaining:
                        block = read_exact(stream, min(1 << 20, remaining))
                        out.write(block)
                        remaining -= len(block)
                read_exact(stream, -size % BLOCK)
    except (OSError, EOFError, UnicodeError, tarfile.TarError, zlib.error) as exc:
        raise BundleError(f"invalid archive ({type(exc).__name__})") from None
    if len(tops) != 1:
        raise BundleError("archive must have one top folder")
    top = destination / tops.pop()
    if not top.is_dir():
        raise BundleError("top entry is not a folder")
    return top
