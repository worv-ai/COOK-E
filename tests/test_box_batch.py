"""BoxBatch: the vectorised nearest keep-out box gives the scalar loop's result bit for bit (human_retarget)."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_retarget import Box, BoxBatch, Counter


def scalar(boxes, p):
    return min((box.distance(p) for box in boxes), key=lambda dn: dn[0])


class BoxBatchTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.cases = []
        for trial in range(60):
            boxes = [Box(rng.normal(0, 0.5, 3), Rotation.random(random_state=int(rng.integers(1e9))).as_matrix(),
                         np.abs(rng.normal(0.1, 0.05, 3)) + 0.01) for _ in range(int(rng.integers(1, 30)))]  # fmt: skip
            if trial % 4 == 0:
                boxes.append(Box(boxes[0].centre.copy(), boxes[0].R.copy(), boxes[0].half.copy()))
            self.cases.append((boxes, rng.normal(0, 0.6, (15, 3))))

    def test_nearest_is_the_scalar_loop_bit_for_bit(self):
        for boxes, points in self.cases:
            batch = BoxBatch(boxes)
            for p in points:
                d, n = batch.nearest(p)
                d0, n0 = scalar(boxes, p)
                self.assertEqual(d, d0)
                self.assertTrue(np.array_equal(n, n0))

    def test_nearest_many_is_the_scalar_loop_bit_for_bit(self):
        for boxes, points in self.cases:
            for p, (d, n) in zip(points, BoxBatch(boxes).nearest_many(points)):
                d0, n0 = scalar(boxes, p)
                self.assertEqual(d, d0)
                self.assertTrue(np.array_equal(n, n0))

    def test_points_inside_and_on_faces(self):
        box = Box(np.zeros(3), np.eye(3), np.array([0.1, 0.2, 0.3]))
        batch = BoxBatch([box])
        for p in (np.zeros(3), np.array([0.1, 0.0, 0.0]), np.array([0.05, -0.2, 0.3]), np.array([0.5, 0.5, 0.5])):
            self.assertEqual(batch.nearest(p)[0], box.distance(p)[0])
            self.assertTrue(np.array_equal(batch.nearest(p)[1], box.distance(p)[1]))

    def test_a_counter_is_measured_with_its_own_distance(self):
        counter = Counter(np.zeros(3), np.eye(3), np.array([0.5, 0.5, 0.5]), slab=0.05)
        inner = Box(np.array([0.0, 0.0, 0.4]), np.eye(3), np.array([0.2, 0.2, 0.2]))
        p = np.array([0.0, 0.0, 0.4])
        for boxes in ([inner, counter], [counter, inner]):
            d, n = BoxBatch(boxes).nearest(p)
            self.assertEqual((d, n.tolist()), (scalar(boxes, p)[0], scalar(boxes, p)[1].tolist()))
            self.assertEqual(d, -0.5)
        rng = np.random.default_rng(11)
        for boxes, points in self.cases[:20]:
            mixed = [Counter(b.centre, b.R, b.half, slab=0.02) if i % 3 == 0 else b for i, b in enumerate(boxes)]
            batch = BoxBatch(mixed)
            points = np.vstack([points, rng.normal(0, 0.2, (10, 3))])
            for p, (d, n) in zip(points, batch.nearest_many(points)):
                d0, n0 = scalar(mixed, p)
                self.assertEqual(d, d0)
                self.assertTrue(np.array_equal(n, n0))
                self.assertEqual(batch.nearest(p)[0], d0)


if __name__ == "__main__":
    unittest.main()
