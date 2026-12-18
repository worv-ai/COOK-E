"""Opt-in image window for the native Gemini robot history (settings.yaml robot.image_window): old turns'
camera images become a text note in the wire copy only, step turns at a time; unset keeps every view."""

import unittest
from unittest import mock

from cooke.robot import model_robot_providers as mrp


def chat(turns):
    msgs = [dict(role="system", content="rules")]
    for t in range(turns):
        msgs.append(dict(role="user", content=[dict(type="text", text=f"obs {t}")]
                         + [dict(type="image_url", image_url=dict(url=f"data:{t}-{c}")) for c in range(3)]))  # fmt: skip
        if t < turns - 1:
            msgs += [dict(role="assistant", content="", tool_calls=[dict(id=f"c{t}")]), dict(role="tool", content="ok")]
    return msgs


def images(msgs):
    return [sum(p.get("type") == "image_url" for p in m["content"]) for m in msgs if m["role"] == "user"]


class ImageWindowTests(unittest.TestCase):
    def test_no_cut_until_keep_plus_step(self):
        for n in (1, 30, 31, 59):
            msgs = chat(n)
            self.assertIs(mrp.windowed_images(msgs, 30, 30), msgs)

    def test_cut_moves_in_steps(self):
        out = mrp.windowed_images(chat(60), 30, 30)
        self.assertEqual(images(out), [0] * 30 + [3] * 30)
        self.assertEqual(images(mrp.windowed_images(chat(89), 30, 30)), [0] * 30 + [3] * 59)
        self.assertEqual(images(mrp.windowed_images(chat(90), 30, 30)), [0] * 60 + [3] * 30)
        note = out[1]["content"]
        self.assertEqual(note[0]["text"], "obs 0")
        self.assertEqual([p["text"] for p in note[1:]], [mrp.IMAGE_OMITTED] * 3)

    def test_prefix_stable_between_cuts(self):
        a, b = mrp.windowed_images(chat(61), 30, 30), mrp.windowed_images(chat(62), 30, 30)
        self.assertEqual(a[:-1], b[: len(a) - 1])

    def test_history_not_mutated(self):
        msgs = chat(70)
        mrp.windowed_images(msgs, 30, 30)
        self.assertEqual(images(msgs), [3] * 70)

    def test_setting(self):
        """The window is the experiment's agents.robot.image_window (settings.yaml), passed to the provider."""
        self.assertIsNone(mrp.window_pair(None))
        self.assertIsNone(mrp.window_pair(""))
        self.assertEqual(mrp.window_pair("30,30"), (30, 30))
        with self.assertRaises(ValueError):
            mrp.window_pair("0,30")


OBS = "\n".join(
    [
        "",
        "--- observation (turn 5) ---",
        "Instruction: make skewers",
        "left_x=-0.3650",
        "right_gripper=1.00",
        mrp.JOINTS_HEADER,
        "left_joint1=0.2583",
        "right_joint6=-0.0007",
        'Camera calibration: {"cameras":{"cam_head":{"K":[[1,0,0]]}}}',
        "Arrival check for the previous move_eef target: right 1 mm and 0.2 deg away.",
        "Partner says: please hand me the kiwi",
        "Env steps remaining before the episode ends: 43000",
    ]
)


def native(turns):
    msgs = [dict(role="system", content="rules")]
    for t in range(turns):
        msgs.append(dict(role="user", content=[dict(type="text", text=OBS)]
                         + [dict(type="image_url", image_url=dict(url=f"data:{t}"))]))  # fmt: skip
        if t < turns - 1:
            msgs += [dict(role="assistant", content="", reasoning="think", reasoning_details=[dict(type="reasoning.text", text="think")],
                          tool_calls=[dict(id=f"c{t}")]), dict(role="tool", tool_call_id=f"c{t}", content="Accepted")]  # fmt: skip
    return msgs


class TextTrimTests(unittest.TestCase):
    def test_observation_keeps_everything_but_joints_and_calibration(self):
        out = mrp._trim_observation(OBS).split("\n")
        self.assertNotIn(mrp.JOINTS_HEADER, out)
        self.assertFalse(
            [l for l in out if l != mrp.TEXT_TRIMMED and ("joint" in l or l.startswith("Camera calibration"))]
        )
        for kept in (
            "left_x=-0.3650",
            "Partner says: please hand me the kiwi",
            "Arrival check for the previous move_eef target: right 1 mm and 0.2 deg away.",
        ):
            self.assertIn(kept, out)
        self.assertEqual(out[-1], mrp.TEXT_TRIMMED)
        self.assertEqual(mrp._trim_observation("no bulk here"), "no bulk here")

    def test_old_turns_trimmed_new_turns_whole(self):
        msgs = native(60)
        out = mrp.trimmed_text(mrp.windowed_images(msgs, 30, 30), 30, 30)
        users = [m for m in out if m["role"] == "user"]
        self.assertNotIn("left_joint1", users[29]["content"][0]["text"])
        self.assertEqual(users[30]["content"][0]["text"], OBS)
        first_kept = out.index(users[30])
        old_a = [m for m in out[:first_kept] if m["role"] == "assistant"]
        new_a = [m for m in out[first_kept:] if m["role"] == "assistant"]
        self.assertTrue(old_a and all("reasoning" not in m and m["reasoning_details"] for m in old_a))
        self.assertTrue(all(m["reasoning"] == "think" for m in new_a))
        self.assertEqual([m.get("tool_calls") for m in out], [m.get("tool_calls") for m in msgs])
        self.assertIn("left_joint1", [m for m in msgs if m["role"] == "user"][0]["content"][0]["text"])
        short = native(40)
        self.assertIs(mrp.trimmed_text(short, 30, 30), short)

    def test_prefix_stable_between_cuts(self):
        f = lambda n: mrp.trimmed_text(mrp.windowed_images(native(n), 30, 30), 30, 30)  # noqa: E731
        a, b = f(61), f(62)
        self.assertEqual(a[:-1], b[: len(a) - 1])


if __name__ == "__main__":
    unittest.main()


def conversation(turns, cameras=("left", "right")):
    """A flat robot conversation (robot.eef_interface.Conversation) of ``turns`` observations, each with joint angles and a
    camera calibration line (what the text trim removes), one call and its result."""
    from cooke.robot import eef_interface as ex

    conv = ex.Conversation("make the dish")
    for t in range(turns):
        text = "\n".join([f"state {t}", mrp.JOINTS_HEADER, "left_joint1=0.1", "right_joint1=0.2",
                          mrp.CALIBRATION_PREFIX + '"x": 1}', f"partner said {t}"])  # fmt: skip
        conv.observe(text, t, {c: f"jpeg-{t}-{c}".encode() for c in cameras})
        if t < turns - 1:
            conv.answer({"tool": "wait", "t": t}, f"done {t}")
    return conv


class FlatWindowTests(unittest.TestCase):
    """The flat CachedPrompt history (Astra, Opus 5.5, Fable 5.1) under the native window's rule."""

    def flat(self, turns, keep=3, step=6, trim=True):
        from cooke.agents.openrouter_provider import CachedPrompt

        blocks, index, jpegs = conversation(turns).render(None, 1, keep + step - 1)
        paths = [j.decode() for j in jpegs]
        prompt = CachedPrompt(blocks, index, [len(blocks) - 2, len(blocks) - 1])
        return prompt, mrp.windowed_flat(prompt, paths, keep, step, trim)

    @staticmethod
    def turns_with_images(prompt):
        return sorted({int(p.split("-")[1]) + 1 for paths in prompt.block_images.values() for p in paths})

    def test_images_of_the_newest_3_to_8_turns(self):
        for n, shown in (
            (2, [1, 2]),
            (8, list(range(1, 9))),
            (9, [7, 8, 9]),
            (14, list(range(7, 15))),
            (15, [13, 14, 15]),
        ):
            with self.subTest(turns=n):
                _, (out, rest) = self.flat(n)
                self.assertEqual(rest, [])
                self.assertEqual(self.turns_with_images(out), shown)
                listed = [line for line in out.index.split("\n") if line.startswith("image ")]
                self.assertEqual(len(listed), 2 * len(shown))
                self.assertTrue(listed[0].startswith("image 1: [image turn %d " % shown[0]))

    def test_one_more_cache_point_at_the_end_of_the_old_turns(self):
        """Rule: a cache point after the last old (trimmed, image-less) turn keeps that prefix cached when
        the cut moves; the text and images sent are unchanged."""
        before, (out, _) = self.flat(10)
        first_new = next(i for i, b in enumerate(out.blocks) if b.startswith("\n--- observation (turn 7) ---"))
        self.assertEqual(set(out.breakpoints), set(before.breakpoints) | {first_new - 1})
        self.assertLessEqual(len(out.breakpoints), 4)
        _, (later, _) = self.flat(16)
        ends = {next(i for i, x in enumerate(later.blocks) if x.startswith(f"\n--- observation (turn {t}) ---")) - 1
                for t in (7, 13)}  # fmt: skip
        self.assertTrue(ends <= set(later.breakpoints))
        self.assertLessEqual(len(later.breakpoints), 4)
        self.assertEqual(out.blocks, self.flat(10)[1][0].blocks)
        self.assertEqual(out.block_images, self.flat(10)[1][0].block_images)
        before, (early, _) = self.flat(8)
        self.assertEqual(early.breakpoints, before.breakpoints)
        a, b = self.flat(14)[1][0], self.flat(15)[1][0]
        old6 = next(i for i, x in enumerate(a.blocks) if x.startswith("\n--- observation (turn 7) ---")) - 1
        self.assertEqual(a.blocks[: old6 + 1], b.blocks[: old6 + 1])

    def test_each_image_follows_its_own_observation(self):
        _, (out, _) = self.flat(10)
        for k, paths in out.block_images.items():
            turn = int(mrp.OBSERVATION_HEADER.match(out.blocks[k]).group(1))
            self.assertEqual(paths, (f"jpeg-{turn - 1}-left", f"jpeg-{turn - 1}-right"))

    def test_text_trim_on_old_turns_only_and_full_text_otherwise(self):
        before, (out, _) = self.flat(10)
        self.assertEqual(len(out.blocks), len(before.blocks))
        self.assertTrue(set(before.breakpoints) <= set(out.breakpoints))
        for old, new in zip(before.blocks, out.blocks):
            match = mrp.OBSERVATION_HEADER.match(old)
            if match and int(match.group(1)) <= 6:
                self.assertNotIn("left_joint1", new)
                self.assertNotIn(mrp.CALIBRATION_PREFIX, new)
                self.assertIn("partner said", new)
                self.assertTrue(new.endswith(mrp.TEXT_TRIMMED))
            else:
                self.assertEqual(new, old)
        _, (untrimmed, _) = self.flat(10, trim=False)
        self.assertEqual(untrimmed.blocks, before.blocks)

    def test_prefix_stable_between_cuts(self):
        _, (a, _) = self.flat(10)
        _, (b, _) = self.flat(11)
        self.assertEqual(a.blocks[:-1], b.blocks[: len(a.blocks) - 1])
        self.assertEqual({k: v for k, v in b.block_images.items() if k < len(a.blocks) - 1},
                         {k: v for k, v in a.block_images.items() if k < len(a.blocks) - 1})  # fmt: skip

    def test_request_puts_images_after_their_block_and_keeps_breakpoints(self):
        import tempfile
        from pathlib import Path

        from cooke.agents import openrouter_provider as orp

        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("a", "b"):
                path = Path(folder) / f"{name}.jpg"
                path.write_bytes(b"\xff\xd8" + name.encode())
                paths.append(str(path))
            prompt = orp.CachedPrompt(
                ["goal", "obs 1", "result", "obs 2"], "index", [1, 3], {1: [paths[0]], 3: [paths[1]]}
            )
            for model, marker in (("openai/gpt-6-astra", "prompt_cache_breakpoint"),
                                  ("anthropic/claude-opus-5.5", "cache_control")):  # fmt: skip
                with self.subTest(model=model):
                    policy = orp.OpenRouterPolicy(key="sk-or-v1-TEST", model=model, api="chat")
                    parts = policy.request(prompt, dict(type="function", name="act", description="d",
                                                        parameters={"type": "object"}), "system")["messages"][1]["content"]  # fmt: skip
                    self.assertEqual(
                        [p["type"] for p in parts], ["text", "text", "image_url", "text", "text", "image_url", "text"]
                    )
                    self.assertEqual([marker in p for p in parts], [False, True, False, False, True, False, False])
                    self.assertEqual(parts[-1]["text"], "index")
            plain = orp.CachedPrompt(["goal", "obs"], "index", [1])
            self.assertEqual(plain.block_images, {})

    def test_astra_provider_takes_the_window_for_its_flat_history(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            history = dict(history=mrp.WINDOW_HISTORY, image_window="3,6", text_trim=True)
            if True:
                for name in ("astra", "opus-openrouter", "fable-openrouter"):
                    fake_write = mock.patch.object(mrp, "_write_images", lambda *a: ["p"] * len(a[3]))
                    with self.subTest(provider=name), fake_write:
                        provider = mrp.make_provider(name, folder, max_cost_usd=1.0, key="sk-or-v1-TEST", **history)
                        self.assertTrue(provider.flat_window and provider.text_trim)
                        self.assertEqual(provider.image_turns_needed, 8)
                        self.assertEqual(provider.metadata["history_format"], "flat-window-v1")
                        seen = {}
                        provider.policy.decide_tool = lambda prompt, tool, instr, image_paths=(), **kw: (
                            seen.update(prompt=prompt, paths=list(image_paths)) or ({"tool": "wait"}, {})
                        )
                        blocks, index, jpegs = conversation(10).render(None, 1, 8)
                        from cooke.agents.openrouter_provider import CachedPrompt

                        provider.decide("system", CachedPrompt(blocks, index, [len(blocks) - 1]), jpegs, {})
                        self.assertEqual(seen["paths"], [])
                        self.assertEqual(sum(len(v) for v in seen["prompt"].block_images.values()), 2 * 4)
                argon = mrp.make_provider("gemini-openrouter", folder, max_cost_usd=1.0, key="sk-or-v1-TEST", **history)
                self.assertTrue(argon.native_history)
                self.assertFalse(argon.flat_window)
                self.assertIsNone(argon.image_turns_needed)
                self.assertEqual(argon.image_window, (3, 6))
            if True:
                provider = mrp.make_provider("astra", folder, max_cost_usd=1.0, key="sk-or-v1-TEST",
                                             history=mrp.WINDOW_HISTORY)  # fmt: skip
                self.assertFalse(provider.flat_window)
                self.assertIsNone(provider.image_turns_needed)


class TextWindowTests(unittest.TestCase):
    """FRUIT_ROBOT_TEXT_WINDOW: the native history drops whole old turns, step at a time, keeping the goal."""

    @staticmethod
    def native(n):
        """system, then n turns of user observation / assistant call / tool result (the first user turn holds the goal)."""
        out = [{"role": "system", "content": "sys"}]
        for k in range(1, n + 1):
            text = ("Goal: tidy\n" if k == 1 else "") + f"obs {k}"
            out += [{"role": "user", "content": [{"type": "text", "text": text}]},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{k}"}]},
                    {"role": "tool", "tool_call_id": f"c{k}", "content": f"result {k}"}]  # fmt: skip
        return out

    def test_no_cut_until_keep_plus_step(self):
        msgs = self.native(62)
        self.assertIs(mrp.windowed_text(msgs, 51, 12, "Goal: tidy"), msgs)

    def test_cut_drops_whole_turns_and_keeps_the_goal(self):
        msgs = self.native(63)
        wire = mrp.windowed_text(msgs, 51, 12, "Goal: tidy")
        users = [m for m in wire if m["role"] == "user"]
        self.assertEqual(len(users), 51)
        self.assertEqual(wire[0], {"role": "system", "content": "sys"})
        self.assertTrue(users[0]["content"][0]["text"].startswith("Goal: tidy\n[the 12 oldest turns"))
        self.assertEqual(users[0]["content"][1]["text"], "obs 13")
        ids = {m["tool_call_id"] for m in wire if m["role"] == "tool"}
        calls = {c["id"] for m in wire if m["role"] == "assistant" for c in m["tool_calls"]}
        self.assertEqual(ids, calls)
        self.assertEqual(len(msgs), 1 + 63 * 3)

    def test_prefix_stable_between_cuts(self):
        a = mrp.windowed_text(self.native(63), 51, 12, "Goal: tidy")
        b = mrp.windowed_text(self.native(74), 51, 12, "Goal: tidy")
        self.assertEqual(b[: len(a) - 2], a[: len(a) - 2])

    def test_setting(self):
        """settings.yaml robot.text_window (null today) reaches the provider as text_window."""
        self.assertEqual(mrp.window_pair("51,12", "text_window"), (51, 12))
        self.assertIsNone(mrp.window_pair(None, "text_window"))
        with self.assertRaises(ValueError):
            mrp.window_pair("0,12", "text_window")


class ReasoningTrimTests(unittest.TestCase):
    """FRUIT_ROBOT_REASONING_TRIM: only the latest assistant reply keeps its reasoning (native history)."""

    def test_only_the_latest_reply_keeps_its_reasoning(self):
        msgs = [{"role": "system", "content": "sys"}]
        for k in range(3):
            msgs += [{"role": "user", "content": f"obs {k}"},
                     {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{k}"}], "reasoning": f"r{k}",
                      "reasoning_details": [{"type": "reasoning.encrypted", "data": f"e{k}"}]},
                     {"role": "tool", "tool_call_id": f"c{k}", "content": "ok"}]  # fmt: skip
        wire = mrp.reasoning_trimmed(msgs)
        replies = [m for m in wire if m["role"] == "assistant"]
        self.assertTrue(all("reasoning" not in m and "reasoning_details" not in m for m in replies[:-1]))
        self.assertEqual(replies[-1]["reasoning_details"][0]["data"], "e2")
        self.assertEqual(
            [m["tool_calls"] for m in replies], [m["tool_calls"] for m in msgs if m["role"] == "assistant"]
        )
        self.assertIn("reasoning", msgs[2])

    def test_with_the_image_window_only_replies_before_its_cut_lose_reasoning(self):
        """The evaluation: the replies before the image window's cut (the text trim's turns) lose
        their reasoning; later replies keep it, so the sent prefix changes only when the cut moves."""

        def history(n):
            out = [{"role": "system", "content": "sys"}]
            for k in range(n):
                out += [{"role": "user", "content": f"obs {k}"},
                        {"role": "assistant", "tool_calls": [{"id": f"c{k}"}], "reasoning": f"r{k}",
                         "reasoning_details": [{"d": k}]},
                        {"role": "tool", "tool_call_id": f"c{k}", "content": "ok"}]  # fmt: skip
            return out

        wire = mrp.reasoning_trimmed(history(10), 3, 6)
        replies = [m for m in wire if m["role"] == "assistant"]
        self.assertEqual(["reasoning_details" in m for m in replies], [False] * 6 + [True] * 4)
        self.assertEqual(["reasoning" in m for m in replies], [False] * 6 + [True] * 4)
        calls = [m["tool_calls"] for m in history(10) if m["role"] == "assistant"]
        self.assertEqual([m["tool_calls"] for m in replies], calls)
        self.assertEqual(mrp.reasoning_trimmed(history(8), 3, 6), history(8))
        a, b = mrp.reasoning_trimmed(history(10), 3, 6), mrp.reasoning_trimmed(history(11), 3, 6)
        self.assertEqual(b[: len(a)], a)

    def test_prefix_before_the_previous_reply_is_stable(self):
        def history(n):
            out = [{"role": "system", "content": "sys"}]
            for k in range(n):
                out += [{"role": "user", "content": f"obs {k}"},
                        {"role": "assistant", "tool_calls": [{"id": f"c{k}"}], "reasoning_details": [{"d": k}]},
                        {"role": "tool", "tool_call_id": f"c{k}", "content": "ok"}]  # fmt: skip
            return out

        a, b = mrp.reasoning_trimmed(history(5)), mrp.reasoning_trimmed(history(6))
        self.assertEqual(b[: len(a) - 2], a[: len(a) - 2])
