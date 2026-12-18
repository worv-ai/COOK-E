"""Regression: sparse mesh vertices must not leave a hole between colliders."""
import unittest

import numpy as np

from cooke.kitchen.mesh_slice_bounds import clipped_vertices


class MeshSliceBoundsTests(unittest.TestCase):
    def test_long_triangle_crossing_slab_with_no_vertices_inside(self):
        vertices = np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.]])
        points = clipped_vertices(vertices, [[0, 1, 2]], 0, 4., 6.)
        np.testing.assert_allclose(points.min(0), [4., 0., 0.])
        np.testing.assert_allclose(points.max(0), [6., 6., 0.])

    def test_adjacent_colliders_share_the_actual_mesh_cross_section(self):
        vertices = np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.]])
        left = clipped_vertices(vertices, [[0, 1, 2]], 0, 0., 5.)
        right = clipped_vertices(vertices, [[0, 1, 2]], 0, 5., 10.)
        np.testing.assert_allclose(left[left[:, 0] == 5.].min(0), right[right[:, 0] == 5.].min(0))
        np.testing.assert_allclose(left[left[:, 0] == 5.].max(0), right[right[:, 0] == 5.].max(0))

    def test_plane_vertices_and_parallel_edges(self):
        vertices = [[0., 1., 0.], [0., 3., 0.], [2., 2., 0.]]
        points = clipped_vertices(vertices, [[0, 1, 2]], 0, 0., 1.)
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(points.min(0), [0., 1., 0.])
        np.testing.assert_allclose(points.max(0), [1., 3., 0.])

    def test_empty_and_invalid_slabs_rejected(self):
        vertices = [[0., 1., 0.], [0., 3., 0.], [2., 2., 0.]]
        for low, high in ((4., 5.), (2., 1.), (1., 1.)):
            with self.assertRaises(ValueError):
                clipped_vertices(vertices, [[0, 1, 2]], 0, low, high)
