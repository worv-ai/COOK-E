import unittest
from types import SimpleNamespace as NS
import numpy as np
from cooke.human.human_skills import top_plate_item


class TopPlateCompatibility(unittest.TestCase):
    def test_legacy_engine_without_private_order_method(self):
        items = [dict(name="bread", kind="bread"), dict(name="cheese", kind="cheese")]
        engine = NS(
            items=items,
            state={"where": {"bread": "serving_plate", "cheese": "serving_plate"}},
            item_bodies=np.array([0, 1]),
            item_centres=np.zeros((2, 3)),
        )
        scene = NS(
            engine=engine,
            items={"bread": items[0], "cheese": items[1]},
            in_play=lambda n: True,
            finger_touch=lambda n: False,
            data=NS(xmat=np.tile(np.eye(3).reshape(9), (2, 1)), xpos=np.array([[0, 0, 0], [0, 0, 0.02]])),
            box=lambda n: (
                np.array([-0.1, -0.1, 0 if n == "bread" else 0.02]),
                np.array([0.1, 0.1, 0.01 if n == "bread" else 0.03]),
            ),
        )
        self.assertEqual(top_plate_item(scene), "cheese")
        engine._order_food = lambda food, pos: list(reversed(food))
        self.assertIsNone(top_plate_item(scene))
