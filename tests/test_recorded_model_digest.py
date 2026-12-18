import gzip
import hashlib
import io

from cooke.runtime.recorded_model import recorded_file_digest
from scripts.run.canape.recording import digest, file_digest


def test_raw_and_compressed_model_hashes_without_file_digest(tmp_path, monkeypatch):
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    payload = bytes(range(256)) * 5000
    expected = hashlib.sha256(payload).hexdigest()
    model = tmp_path / "physics.mjb"
    model.write_bytes(payload)
    assert digest(io.BytesIO(payload)) == file_digest(model) == recorded_file_digest(model) == expected
    model.with_suffix(".mjb.gz").write_bytes(gzip.compress(payload))
    model.unlink()
    assert recorded_file_digest(model) == expected
