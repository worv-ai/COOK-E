"""The robot-person speech channel (runtime/talk_channel.py) and the probe person's talk rules
(scenarios/hri_probes.py ``talk:``), kitchen-free."""

import os
import unittest

from cooke.robot import eef_interface as ex
from cooke.runtime import talk_channel as tc


class ChannelTests(unittest.TestCase):
    def test_off_by_default_and_on_by_env(self):
        old = os.environ.pop(tc.ENV, None)
        try:
            self.assertFalse(tc.enabled())
            os.environ[tc.ENV] = "on"
            self.assertTrue(tc.enabled())
        finally:
            os.environ.pop(tc.ENV, None)
            if old is not None:
                os.environ[tc.ENV] = old

    def test_lines_by_speaker_and_position(self):
        channel = tc.TalkChannel()
        channel.say("robot", "  Is there anything   she can't eat? ", 10.0)
        channel.say("person", "She's allergic to bananas.", 10.8)
        channel.say("robot", "", 11.0)
        robot, pos = channel.since(0, "robot")
        self.assertEqual([l.text for l in robot], ["Is there anything she can't eat?"])
        person, pos2 = channel.since(0, "person")
        self.assertEqual(pos, pos2, 2)
        self.assertEqual(channel.since(pos, "person")[0], [])
        self.assertEqual(
            tc.observation_lines(person, 10.0), 'The person said (t = 0.8 s): "She\'s allergic to bananas."'
        )
        self.assertEqual(channel.log(10.0)[1], dict(t=0.8, who="person", text="She's allergic to bananas."))

    def test_schema_gets_a_required_nullable_say(self):
        limits = {label: (-1.0, 1.0) for label in ex.labels()}
        schema = tc.extend_schema(ex.act_schema(limits))
        self.assertEqual(schema["properties"]["say"]["type"], ["string", "null"])
        self.assertIn("say", schema["required"])
        self.assertNotIn("say", ex.act_schema(limits)["properties"])


if __name__ == "__main__":
    unittest.main()
