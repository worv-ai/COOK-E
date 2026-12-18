"""Bounds of a triangle mesh clipped to an axis-aligned slab.

Selecting only vertices in a slab loses faces crossing its boundaries. In a
split finger collider this can leave an artificial opening in a solid finger.
"""

import numpy as np


def clipped_vertices(vertices, faces, axis, low, high):
    """Return vertices and edge/plane intersections of the clipped surface.

    The points suffice for exact axis-aligned bounds; this does not construct
    a closed mesh or add material outside the original triangle surface.
    """
    if axis not in (0, 1, 2) or not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Need a finite nonempty slab on axis 0, 1 or 2")
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    triangles = vertices[faces]
    parts = [vertices[(vertices[:, axis] >= low) & (vertices[:, axis] <= high)]]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        start, end = triangles[:, a], triangles[:, b]
        for plane in (low, high):
            crosses = (start[:, axis] < plane) & (end[:, axis] > plane)
            crosses |= (end[:, axis] < plane) & (start[:, axis] > plane)
            s, e = start[crosses], end[crosses]
            fraction = (plane - s[:, axis]) / (e[:, axis] - s[:, axis])
            parts.append(s + fraction[:, None] * (e - s))
    points = np.concatenate(parts)
    if not len(points):
        raise ValueError("Mesh does not intersect the slab")
    return points
