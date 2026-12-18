"""Lossless new-run model compression; preserve physics, avatar and all states."""
import gzip
import fcntl
import json
import shutil

import os
from pathlib import Path

import numpy as np

from cooke.runtime.episode_runtime import Recorder, _publish_json
from cooke.runtime.recorded_model import stream_sha256 as digest
from cooke.utils.path_utils import link_or_copy


def file_digest(path):
    with path.open("rb") as stream:
        return digest(stream)


def share_model(path, cache):
    """Share a compiled model after verifying its size and digest."""
    checksum = file_digest(path)
    cache.mkdir(parents=True, exist_ok=True)
    canonical = cache / (checksum + ".mjb")
    try:
        link_or_copy(path, canonical)
    except FileExistsError:
        pass
    replaced = not os.path.samefile(path, canonical)
    if replaced:
        if path.stat().st_size != canonical.stat().st_size or file_digest(canonical) != checksum:
            raise RuntimeError(f"Shared MJB content mismatch: {canonical}")
        temporary = path.with_suffix(".shared-model.tmp")
        link_or_copy(canonical, temporary)
        temporary.replace(path)
    return dict(
        sha256=checksum,
        canonical=str(canonical),
        bytes=path.stat().st_size,
        identical_model_shared=replaced,
    )


class CompressedAvatarRecorder(Recorder):
    def __init__(self, out, model, *args, **kwargs):
        cache = os.environ.get('COOKE_MODEL_CACHE')
        if not cache:
            raise ValueError('COOKE_MODEL_CACHE must name one shared cache before launching a pilot')
        extra = dict(kwargs.pop('extra_model_indices', {}) or {})
        extra.setdefault('geom_friction', np.arange(model.geom_friction.size))
        kwargs.setdefault('flush_seconds', 30)
        super().__init__(out, model, *args, extra_model_indices=extra, **kwargs)
        self.model_cache = Path(cache)

    def save_model(self, render_model=None):
        self.model_cache.mkdir(parents=True, exist_ok=True)
        with (self.model_cache / '.model-save.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            return self._save_model(render_model)

    def _save_model(self, render_model=None):
        Recorder.save_model(self, render_model)
        names = {self.state_meta['physics_model'], self.state_meta['render_model']}
        rows = []
        for name in sorted(names):
            original = self.state_dir / name
            target = self.state_dir / (name + '.gz')
            temporary = target.with_suffix('.gz.tmp')
            with original.open('rb') as src, temporary.open('wb') as dst:
                with gzip.GzipFile(filename='', fileobj=dst, mode='wb', compresslevel=1, mtime=0) as compressed:
                    shutil.copyfileobj(src, compressed, 1024*1024)
            with original.open('rb') as raw, gzip.open(temporary, 'rb') as restored:
                raw_sha = digest(raw)
                if raw_sha != digest(restored):
                    raise ValueError('compressed model does not reproduce original bytes')
            temporary.replace(target)
            rows.append(dict(file=target.name, original_bytes=original.stat().st_size,
                             original_sha256=raw_sha, compressed_bytes=target.stat().st_size,
                             **share_model(target, self.model_cache)))
        with self.state_lock:
            for key in ('physics_model', 'render_model'):
                self.state_meta[key] += '.gz'
            self.state_meta['model_bytes'] = {row['file']: row['compressed_bytes'] for row in rows}
            self.state_meta['model_storage'] = 'gzip lossless; original SHA256 in model_storage.json'
            _publish_json(self.state_dir / 'manifest.json', self.state_meta)
        (self.out/'model_storage.json').write_text(json.dumps(dict(
            policy='gzip lossless, byte-verified; all recorded states and avatar preserved', models=rows), indent=2)+'\n')
        for name in names:
            (self.state_dir / name).unlink()
