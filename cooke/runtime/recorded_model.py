"""Load an exact recorded MJB, optionally stored with lossless gzip compression."""
import gzip
import hashlib
from pathlib import Path

import mujoco


def load_recorded_model(path):
    path = Path(path)
    if not path.exists() and path.suffix == '.mjb':
        path = path.with_suffix('.mjb.gz')
    if path.suffix == '.gz':
        raw = gzip.decompress(path.read_bytes())
        name = path.stem
        return mujoco.MjModel.from_binary_path(name, assets={name: raw})
    return mujoco.MjModel.from_binary_path(str(path))


def stream_sha256(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        checksum.update(block)
    return checksum.hexdigest()


def recorded_file_digest(path):
    """Preserve pre-archive MJB hashes when only lossless storage changes."""
    path = Path(path)
    if not path.exists() and path.suffix == '.mjb':
        with gzip.open(path.with_suffix('.mjb.gz'), 'rb') as stream:
            return stream_sha256(stream)
    with path.open('rb') as stream:
        return stream_sha256(stream)
