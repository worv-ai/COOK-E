"""The X5 published interface (cooke/robot/eef_interface.py) and its OpenRouter cache packing."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cooke.robot import eef_interface as ex

REPO = Path(__file__).resolve().parents[1]
ROBOPROBE_POSE = REPO / "third_party" / "RoboProbe" / "policy" / "RoboDojo_Agent_L3_Inspect_EEF" / "pose.py"


def _roboprobe_pose():
    spec = importlib.util.spec_from_file_location("roboprobe_pose", ROBOPROBE_POSE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PoseTest(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            values = dict(
                x=rng.uniform(-0.5, 0.5),
                y=rng.uniform(-0.4, 0.3),
                z=rng.uniform(0.9, 1.3),
                pitch_deg=rng.uniform(-170, 170),
                roll_deg=rng.uniform(-80, 80),
                yaw_deg=rng.uniform(-170, 170),
            )
            back = ex.pose_to_values(ex.values_to_pose(values))
            for key, value in values.items():
                self.assertAlmostEqual(back[key], value, places=6)

    @unittest.skipUnless(ROBOPROBE_POSE.is_file(), "third_party/RoboProbe not cloned")
    def test_matches_roboprobe(self):
        rp = _roboprobe_pose()
        self.assertEqual(rp.GRASP_POINT_OFFSET_M, ex.GRASP_POINT_OFFSET_M)
        self.assertEqual(tuple(rp.TOP_DOWN_QUAT_WXYZ), ex.TOP_DOWN_QUAT_WXYZ)
        self.assertEqual(rp.labels(), ex.labels())
        rng = np.random.default_rng(1)
        for _ in range(50):
            values = dict(
                x=rng.uniform(-0.5, 0.5),
                y=rng.uniform(-0.4, 0.3),
                z=rng.uniform(0.9, 1.3),
                pitch_deg=rng.uniform(-170, 170),
                roll_deg=rng.uniform(-80, 80),
                yaw_deg=rng.uniform(-170, 170),
            )
            np.testing.assert_allclose(ex.values_to_pose(values), rp.values_to_pose(values), atol=1e-9)
            pose = rp.values_to_pose(values)
            ours, theirs = ex.pose_to_values(pose), rp.pose_to_values(pose)
            for key in theirs:
                self.assertAlmostEqual(ours[key], theirs[key], places=9)
        bases = {arm: np.asarray(origin) for arm, origin in rp.ARM_BASE_ORIGIN.items()}
        limits = ex.bounds(bases, rp.TABLE_SURFACE_Z)
        for label in rp.labels():
            self.assertEqual(tuple(limits[label]), tuple(rp.bounds(label)), label)

    @unittest.skipUnless(ROBOPROBE_POSE.is_file(), "third_party/RoboProbe not cloned")
    def test_notes_match_roboprobe_text(self):
        docs = (ROBOPROBE_POSE.parent / "docs.py").read_text()
        theirs = docs.split('ARX_X5_EEF_DOCS = f"""', 1)[1].split('"""', 1)[0]
        mount = {"left": [-0.3, -0.45, 0.765, 0.707, 0, 0, 0.707], "right": [0.3, -0.45, 0.765, 0.707, 0, 0, 0.707]}
        ours = ex.embodiment_notes(0.765, mount)
        dropped = ("Most of these tasks also score", "the episode in, with", "until both arms", "last step of the",
                   "steps in hand to make it.", "Getting home is")  # fmt: skip
        for line in theirs.splitlines():
            if "{" in line or any(line.startswith(d) or d in line for d in dropped):
                continue
            self.assertIn(line, ours)


class ConversationTest(unittest.TestCase):
    def test_blocks_are_append_only(self):
        conv = ex.Conversation("Put all the items you can reach into the basket.")
        previous = None
        for turn in range(5):
            conv.observe(f"state {turn}", turn * 10, {c: f"{c}{turn}".encode() for c in ex.CAMERAS})
            conv.answer({"tool": "move_eef"}, "Accepted")
            blocks, index, images = conv.render()
            if previous is not None:
                self.assertEqual(blocks[: len(previous)], previous)
            previous = blocks
            self.assertEqual(len(images), 3 * min(turn + 1, ex.IMAGE_HORIZON))
        self.assertIn("image 1: [image turn 4 cam_head]", index)
        self.assertEqual(images[0], b"cam_head3")

    def test_history_window(self):
        self.assertEqual([ex.history_window(n, 4, 3) for n in range(1, 13)], [0, 0, 0, 0, 0, 0, 3, 3, 3, 6, 6, 6])
        self.assertEqual(ex.history_window(50, None, 3), 0)
        conv = ex.Conversation("Clean up the table.")
        previous, hidden_before = None, 0
        for turn in range(12):
            conv.observe(f"state {turn}", turn, {c: f"{c}{turn}".encode() for c in ex.CAMERAS})
            conv.answer({"tool": "move_eef"}, "Accepted")
            blocks, index, images = conv.render(4, 3)
            hidden = ex.history_window(turn + 1, 4, 3)
            shown = [b for b in blocks if b.startswith("\n--- observation (turn")]
            self.assertTrue(4 <= len(shown) <= 6 or turn < 4)
            self.assertEqual(len(shown), turn + 1 - hidden)
            if hidden:
                self.assertEqual(blocks[1], f"--- turns 1-{hidden} left out to save context (your earlier "
                                            "observations, calls and results) ---")  # fmt: skip
            if previous is not None and hidden == hidden_before:
                self.assertEqual(blocks[: len(previous)], previous)
            previous, hidden_before = blocks, hidden
            self.assertEqual(len(images), 3 * min(turn + 1, ex.IMAGE_HORIZON))
        blocks, index, images = conv.render(4, 3, image_turns=1)
        self.assertEqual(images, [f"{c}11".encode() for c in ex.CAMERAS])
        self.assertIn("image 1: [image turn 12 cam_head]", index)
        self.assertEqual(conv.render()[0][1], "\n--- observation (turn 1) ---\nstate 0\n"
                         "camera 'cam_head' (step 0): [image turn 1 cam_head]\n"
                         "camera 'cam_left_wrist' (step 0): [image turn 1 cam_left_wrist]\n"
                         "camera 'cam_right_wrist' (step 0): [image turn 1 cam_right_wrist]")  # fmt: skip

    def test_cached_request(self):
        from cooke.agents.openrouter_provider import CachedPrompt, OpenRouterPolicy

        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "a.jpg"
            image.write_bytes(b"\xff\xd8jpeg")
            policy = OpenRouterPolicy(key="test-key", session=object(), base_url="http://127.0.0.1:1/")
            prompt = CachedPrompt(["goal", "turn 1", "call", "result", "turn 2"], "index", [3, 4])
            body = policy.request(prompt, dict(type="function", name="act", parameters={}), "rules", [image])
        content = body["input"][0]["content"]
        self.assertEqual([p.get("text") for p in content[:6]], ["goal", "turn 1", "call", "result", "turn 2", "index"])
        self.assertEqual([k for k, p in enumerate(content) if "prompt_cache_breakpoint" in p], [3, 4])
        self.assertEqual(content[-1]["type"], "input_image")
        self.assertEqual(body["prompt_cache_options"], {"mode": "explicit"})
        self.assertNotIn("test-key", json.dumps(body))


class ParseTest(unittest.TestCase):
    def test_parse_and_steps(self):
        mount = {"left": np.array([-0.3, -0.45, 0.95]), "right": np.array([0.3, -0.45, 0.95])}
        limits = ex.bounds(mount, 0.95)
        named = {label: None for label in ex.labels()}
        named.update(left_z=1.0, right_gripper=0.0)
        by_arm, error = ex.parse_targets({"targets": named}, limits)
        self.assertIsNone(error)
        self.assertEqual(by_arm, {"left": {"z": 1.0}, "right": {"gripper": 0.0}})
        _, error = ex.parse_targets({"targets": {**named, "left_z": 5.0}}, limits)
        self.assertIn("outside", error)
        path = np.zeros((10, 6))
        path[:, 0] = np.linspace(0, 0.5, 10)
        self.assertEqual(ex.arm_steps({"left": path}), 10)
        self.assertEqual(ex.gripper_steps({"right": (1.0, 0.0)}), 6)
        resampled = ex.resample_path(path, 10)
        self.assertAlmostEqual(float(resampled[-1, 0]), 0.5)
        self.assertGreater(float(resampled[0, 0]), 0.0)


AVATAR = Path.home() / ".cache" / "cooke/motion_human/avatar_Male_Adult_01"


class HumanEefTest(unittest.TestCase):
    def test_parse_and_schema(self):
        from cooke.human import human_eef as he

        limits = he.human_bounds((0.0, 0.70), 0.95)
        schema = he.act_schema(limits)
        self.assertEqual(list(schema["properties"]["move_eef"]["properties"]["targets"]["properties"]), list(he.LABELS))
        named = {label: None for label in he.LABELS}
        named.update(right_x=0.05, right_gripper=0.0)
        by_hand, error = he.parse_targets({"targets": named}, limits)
        self.assertIsNone(error)
        self.assertEqual(by_hand, {"r": {"x": 0.05, "gripper": 0.0}})
        _, error = he.parse_targets({"targets": {**named, "left_y": 3.0}}, limits)
        self.assertIn("outside", error)

    @unittest.skipUnless((AVATAR / "parts.json").is_file(), "human avatar not exported")
    def test_live_body_grab_carry_release(self):
        from cooke.human.human_eef import LiveHuman
        from cooke.human.human_planner import _records, layout_path

        task = "collab_pick_place_x5_mid"
        if not layout_path(task, 0, 1).is_file():
            self.skipTest("collab_pick_place_x5_mid layouts not built")
        records = {e["label"]: e for _, _, e in _records(json.loads(layout_path(task, 0, 1).read_text()))}
        objects = {label: list(e["default_pos"]) + list(e["default_ori"]) for label, e in records.items()}
        body = LiveHuman(task, 0, 1, AVATAR)
        p = np.asarray(records["item0"]["default_pos"], float)
        clip, _ = body.move({"r": dict(x=p[0], y=p[1], z=p[2] + 0.08)}, objects)
        self.assertIsNotNone(clip)
        clip, _ = body.move({"r": dict(z=p[2], gripper=0.0)}, objects)
        self.assertEqual(body.held["r"], "item0")
        self.assertEqual([h["label"] for h in clip["meta"]["holds"]], ["item0"])
        before = body.pinch("r")
        clip, text = body.move({"r": dict(y=-0.15, z=1.0)}, objects)
        self.assertIsNone(clip)
        self.assertIn("unreachable", text)
        np.testing.assert_allclose(body.pinch("r"), before, atol=1e-9)
        clip, _ = body.move({"r": dict(x=0.0, y=0.05, z=1.08)}, objects)
        clip, _ = body.move({"r": dict(gripper=1.0)}, objects)
        hold = clip["meta"]["holds"][0]
        self.assertLess(hold["release"], len(clip["poses"]))
        self.assertIsNone(body.held["r"])


if __name__ == "__main__":
    unittest.main()
