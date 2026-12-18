"""S'mores' quiet talk turn: the execution guidance of a quiet talk turn (human_prompt.quiet_execution_guidance).
No physics, no model call."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from scripts.run.smores import human_prompt  # noqa: E402


def test_the_execution_guidance_of_a_quiet_talk_turn_invites_no_announcement():
    for requests in (True, False):
        guidance = human_prompt.grounded_interface(requests, dialogue=True)["execution_guidance"]
        quiet = human_prompt.quiet_execution_guidance(guidance)
        assert "explain necessary coordination changes" in guidance and ("say so briefly" in guidance) is requests
        assert "explain necessary coordination changes" not in quiet and "say so briefly" not in quiet
        assert "Use\nactual observed claims. A rejected command did not execute." in quiet
        assert ("do it and decline the request in a few words, without adding other plans. " in quiet) is requests
        back = quiet
        for old, new in human_prompt.QUIET_EXECUTION_REPLACEMENTS:
            back = back.replace(new, old)
        assert back == guidance
    with pytest.raises(RuntimeError, match="update QUIET_EXECUTION_REPLACEMENTS"):
        human_prompt.quiet_execution_guidance("another guidance")


def test_the_runner_rewords_the_turn_guidance_in_quiet_talk_only():
    source = (ROOT / "scripts/run/smores/run.py").read_text()
    assert 'if s["dialogue_enabled"]:  # the quiet rule\'s wording of each turn\'s execution guidance' in source
    assert "            execution_guidance = quiet_execution_guidance(execution_guidance)" in source
    assert "self.qwen.execution_context = worded(execution_guidance)" in source
    assert "interface=human_interface)" in source


def test_quiet_talk_never_asks_him_to_announce_a_changed_plan_or_request_help():
    """Release rule (the no-assign and quiet rules of every task, talk only): the changed-plan sentence of
    POLICY_GUIDANCE is gone from the quiet turn guidance and system prompt, and the context file's "request situational
    help" becomes a need stated once as a fact; the silent prompt keeps both (no partner speech there)."""
    for requests in (True, False):
        guidance = human_prompt.grounded_interface(requests, dialogue=True)["execution_guidance"]
        assert "briefly explain a changed plan" in guidance
        assert "briefly explain a changed plan" not in human_prompt.quiet_execution_guidance(guidance)
    context = (ROOT / "configs/tasks/smores/prompts/human_dialogue.md").read_text()
    system = human_prompt.quiet_system_prompt(human_prompt.POLICY_GUIDANCE + "\n" + context)
    assert "briefly explain a changed plan" not in system and "request situational help" not in system
    assert "state that specific problem once, as a short fact, when timing permits" in system
    assert human_prompt.quiet_system_prompt(human_prompt.POLICY_GUIDANCE).count("commitments when feasible. ") == 1
    with pytest.raises(RuntimeError, match="update QUIET_CHANGED_PLAN"):
        human_prompt.quiet_system_prompt("another prompt")
    source = (ROOT / "scripts/run/smores/run.py").read_text()
    assert "self.qwen.prompt = quiet_system_prompt(self.qwen.prompt)" in source
