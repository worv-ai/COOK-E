"""Collision geometry for named Canapé ingredients."""

import numpy as np

from cooke.kitchen.props import geom_points


class InvalidSetup(ValueError):
    """The ingredient has no usable collision geometry."""


def descendants(model, body):
    ids = {int(body)}
    for child in range(int(body) + 1, model.nbody):
        if int(model.body_parentid[child]) in ids:
            ids.add(child)
    return ids


def collision_geoms(model, body):
    ids = np.flatnonzero(np.isin(model.geom_bodyid, list(descendants(model, body))))
    return ids[(model.geom_contype[ids] != 0) | (model.geom_conaffinity[ids] != 0)]


def collision_cloud(model, data, body):
    points = geom_points(model, data, collision_geoms(model, body))
    if not len(points):
        raise InvalidSetup(f"No collision geometry for body: {model.body(body).name}")
    return points
