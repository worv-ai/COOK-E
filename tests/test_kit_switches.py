"""The submission kit's record and replay switches reach every task's episodes: the launchers that clear inherited
task variables by prefix keep them (run_env.KIT_SWITCHES). On a tree whose task prefixes include the kit's own
prefix this is what keeps a bundle's records complete and a replay answered from them."""

from cooke.runtime import replay_source, wall_clock
from cooke.runtime.run_env import KIT_SWITCHES


def _environ(prefixes):
    env = dict.fromkeys(KIT_SWITCHES, "1")
    env.update({f"{prefix}TASK_SETTING_X": "1" for prefix in prefixes})
    env["UNRELATED_SETTING"] = "1"
    return env


def test_the_kit_switches_are_named_once():
    assert KIT_SWITCHES == {
        "COOKE_RECORD", replay_source.CHAT_LOG, wall_clock.RECORD,
        "COOKE_REPLAY_ROOT", replay_source.FROM, replay_source.HERE, replay_source.SAVE, wall_clock.REPLAY,
    }  # fmt: skip


def test_canape_launcher_keeps_the_kit_switches():
    from scripts.run.canape import campaign

    kept = campaign.inherited_env(_environ(campaign.TASK_PREFIXES))
    assert KIT_SWITCHES <= set(kept) and "UNRELATED_SETTING" in kept
    assert not [key for key in kept if key.endswith("TASK_SETTING_X")]


def test_smores_launcher_keeps_the_kit_switches():
    from scripts.run.smores import launch

    env = _environ(launch.FOREIGN)
    kept = launch.without_foreign(env)
    assert KIT_SWITCHES <= set(kept) and "UNRELATED_SETTING" in kept
    assert not [key for key in kept if key.endswith("TASK_SETTING_X")]
    launch.campaign_env(None, None, env)
    assert KIT_SWITCHES <= set(env) and not [key for key in env if key.endswith("TASK_SETTING_X")]
