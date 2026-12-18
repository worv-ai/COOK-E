"""Reuse object-local grasp proposals only across identical collision geometry.

Derived files are run artifacts. Static rescoring and physical preflight remain
mandatory; identical shape does not imply an unobstructed grasp in the scene.
"""
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from . import enclosure as en
from .trace import save, sha
from cooke.human.gr1_pick_place.robot_model import body_matrix


def same_geometry(model, data, source, target):
    def geometry(name):
        body, geoms = en._target_geoms(model, name)
        if body < 0 or not geoms:
            return []
        frame = np.linalg.inv(body_matrix(data, body))
        rows = []
        for g in geoms:
            pose = np.eye(4)
            pose[:3, :3] = data.geom_xmat[g].reshape(3, 3)
            pose[:3, 3] = data.geom_xpos[g]
            vertices = faces = None
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(model.geom_dataid[g])
                a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = model.mesh_vert[a:a+n]
                a, n = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
                faces = model.mesh_face[a:a+n]
            rows.append((model.geom_type[g], model.geom_size[g], frame @ pose, vertices, faces))
        return rows
    a, b = geometry(source), geometry(target)
    return bool(a) and len(a) == len(b) and all(
        x[0] == y[0]
        and all(np.allclose(x[k], y[k], rtol=0, atol=1e-8) for k in (1, 2))
        and all(np.array_equal(x[k], y[k]) for k in (3, 4))
        for x, y in zip(a, b)
    )


def derive_bowl_inputs(model, data, item, sources, destination):
    """Bind an existing shape-compatible pool to the selected exposed instance."""
    sources, destination = Path(sources), Path(destination)
    candidates = [p for p in sorted(sources.iterdir()) if (p / 'pinch_pool.json').is_file()
                  and same_geometry(model, data, p.name, item)]
    if not candidates:
        raise ValueError(f'No geometry-equivalent original bowl grasp inputs for {item}')
    source = candidates[0]
    patch = json.loads((source / 'patch.json').read_text())
    if en._digest({k: v for k, v in patch.items() if k != 'sha256'}) != patch['sha256']:
        raise ValueError('Original patch checksum mismatch')
    _, geoms = en._target_geoms(model, source.name)
    expected = patch.get('compiled_collision_geometry_sha256') or (
        patch.get('part_annotation') or {}).get('compiled_collision_geometry_sha256')
    actual = en._geometry_digest(model, geoms)
    if actual != expected:
        zeros = [(g, k) for g in geoms for k in range(3) if model.geom_pos[g, k] == 0]
        original = model.geom_pos.copy()
        matched = False
        try:
            if len(zeros) <= 12:
                for signs in itertools.product((0., -0.), repeat=len(zeros)):
                    for (g, k), value in zip(zeros, signs):
                        model.geom_pos[g, k] = value
                    if en._geometry_digest(model, geoms) == expected:
                        matched = True
                        break
        finally:
            model.geom_pos[:] = original
        if not matched:
            raise ValueError('Original source geometry differs from frozen patch')

    def bind(value):
        if isinstance(value, list):
            return [bind(v) for v in value]
        if isinstance(value, dict):
            return {k: item if k in ('object_name', 'object') and v == source.name else bind(v)
                    for k, v in value.items()}
        return value

    folder = destination / item
    for path in source.rglob('*.json'):
        if path.name == 'r9_order.json':
            continue
        save(folder / path.relative_to(source), bind(json.loads(path.read_text())))
    patch = bind(patch)
    _, target_geoms = en._target_geoms(model, item)
    patch['model_geometry_signature'] = en._digest(
        [(int(g), model.geom(g).name, int(model.geom_type[g])) for g in target_geoms])
    if 'compiled_collision_geometry_sha256' in patch:
        patch['compiled_collision_geometry_sha256'] = en._geometry_digest(model, target_geoms)
    if patch.get('part_annotation'):
        patch['part_annotation']['compiled_collision_geometry_sha256'] = en._geometry_digest(model, target_geoms)
        patch['part_annotation_sha256'] = en._digest(patch['part_annotation'])
    patch['sha256'] = en._digest({k: v for k, v in patch.items() if k != 'sha256'})
    save(folder / 'patch.json', patch)
    save(folder / 'instance_binding.json', dict(source=str(source), target=item,
         original_patch_file_sha256=sha(source / 'patch.json'), geometry_equivalent=True,
         validation='original static rescore and physical preflight still required'))
    return destination
