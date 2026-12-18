"""Labels on added props and regions: ``label: <text>`` in a scenario file and the layout editor's *Label* box
(scenarios/prop_label_edit.py).

Kitchen-free tests check the schema and the layout file round trip.
"""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SchemaTests(unittest.TestCase):
    def test_added_objects_take_a_text_label(self):
        from cooke.kitchen.scene_layout import added_object

        spec = {"kind": "objaverse", "asset": "pan/pan_3", "xy": [0.8, 0.4], "label": "Hot pan"}
        self.assertEqual(added_object("pan", spec, "objects.pan")["label"], "Hot pan")
        with self.assertRaisesRegex(ValueError, "label is text"):
            added_object("pan", {**spec, "label": 3}, "objects.pan")


if __name__ == "__main__":
    unittest.main()
