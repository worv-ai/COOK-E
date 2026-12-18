"""Robot history compaction trims old reasoning and constant observation lines, never the latest turn."""

from scripts.run.canape.collab_partner import compact_history


def _obs(k):
    text = "\n".join([f"--- observation (turn {k}) ---", "Instruction: make nine canapes", "left_x=0.1",
                      "Arm joint angles, radians, for context; not commandable:", "left_joint1=0.6",
                      "right_joint1=0.2", 'Camera calibration: {"cameras": {}}', "camera 'cam_head'"])
    return {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": "x"}}]}


def _reply(k):
    return {"role": "assistant", "content": None, "reasoning": f"think {k}", "reasoning_details": [{"data": "sig"}],
            "tool_calls": [{"id": f"c{k}", "function": {"name": "move_eef", "arguments": "{}"}}]}


def test_compaction_trims_old_turns_and_keeps_the_latest():
    messages = [{"role": "system", "content": "sys"}]
    for k in range(30):
        messages += [_obs(k), _reply(k), {"role": "tool", "tool_call_id": f"c{k}", "content": "ok"}]
    out, compacted = compact_history(messages, max_turns=24, keep_turns=12, keep_images=2)
    assert compacted
    replies = [m for m in out if m["role"] == "assistant"]
    assert all("reasoning" not in m and "reasoning_details" not in m for m in replies[:-1])
    assert replies[-1]["reasoning"] == "think 29" and replies[-1]["tool_calls"][0]["id"] == "c29"
    users = [m for m in out if m["role"] == "user"]
    texts = ["\n".join(p["text"] for p in u["content"] if p["type"] == "text") for u in users]
    assert all("left_joint1" not in t and "Camera calibration" not in t and "Instruction:" not in t for t in texts[:-1])
    assert all("left_x=0.1" in t for t in texts)
    assert "left_joint1=0.6" in texts[-1] and "Camera calibration" in texts[-1] and "Instruction:" in texts[-1]
    assert sum(p["type"] == "image_url" for u in users for p in u["content"]) == 2


def test_no_compaction_leaves_history_byte_identical():
    messages = [{"role": "system", "content": "sys"}, _obs(0), _reply(0)]
    out, compacted = compact_history(messages, max_turns=24, keep_turns=12, keep_images=2)
    assert not compacted and out is messages
