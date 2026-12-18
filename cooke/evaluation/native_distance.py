"""Read-only GJK geom-distance queries inside a legacy-physics MuJoCo scene.

MuJoCo documents legacy MPR mj_geomDistance as inaccurate except at very small
relative gaps; native CCD uses GJK. Only the query bit is temporarily changed.
No physics step or state recomputation occurs here.
https://mujoco.readthedocs.io/en/stable/computation/#geom-distance
"""

from __future__ import annotations

from contextlib import contextmanager

import mujoco

_NATIVECCD_DISABLED = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)


@contextmanager
def native_distance_queries(model):
    """Restore the exact original disable flags, including on query failure."""
    original = int(model.opt.disableflags)
    model.opt.disableflags = original & ~_NATIVECCD_DISABLED
    try:
        yield
    finally:
        model.opt.disableflags = original


def native_geom_distance(model, data, geom_a, geom_b, distmax=0.10):
    """Signed native GJK distance for one compiled geom pair."""
    with native_distance_queries(model):
        return float(mujoco.mj_geomDistance(model, data, int(geom_a), int(geom_b), float(distmax), None))


def closest_native_geom_gap(model, data, geoms_a, geoms_b, distmax=0.10):
    """Minimum signed native distance across two nonempty geom groups."""
    if not len(geoms_a) or not len(geoms_b):
        raise ValueError("closest_native_geom_gap needs two nonempty geom groups")
    best = float("inf")
    with native_distance_queries(model):
        for geom_a in geoms_a:
            for geom_b in geoms_b:
                best = min(
                    best,
                    float(
                        mujoco.mj_geomDistance(
                            model,
                            data,
                            int(geom_a),
                            int(geom_b),
                            float(distmax),
                            None,
                        )
                    ),
                )
    return best
