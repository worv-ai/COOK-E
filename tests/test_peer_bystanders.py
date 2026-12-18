"""Partner transport must not be labelled collateral movement."""
import unittest
from types import SimpleNamespace as NS
import numpy as np
from cooke.human.human_skills import track_bystanders

class PeerBystanderTest(unittest.TestCase):
    def setUp(self):
        self.peer = NS(human=NS(attached={"bread": ("l",)}))
        self.scene = NS(schedule_peers=[self.peer], body=lambda n: 0,
            data=NS(xpos=np.zeros((1, 3)), xmat=np.eye(3).reshape(1, 9)))
        self.before = {"bread": (np.zeros(3), np.array([0., 0., 1.]))}
        self.track = {}

    def test_transport_then_release_then_disturbance(self):
        self.scene.data.xpos[0, 0] = .8
        track_bystanders(self.scene, self.before, self.track)
        self.assertEqual(self.track["knocked"], [])
        self.assertEqual(self.track["peer_carried_items"], ["bread"])
        self.assertEqual(self.track["bystander_max_move_m"], 0)
        self.peer.human.attached.clear()
        track_bystanders(self.scene, self.before, self.track)
        self.assertEqual(self.track["knocked"], [])
        self.scene.data.xpos[0, 2] -= .03
        track_bystanders(self.scene, self.before, self.track)
        self.assertEqual(self.track["knocked"], ["bread"])

    def test_pickup_does_not_erase_earlier_hit(self):
        self.track["knocked"] = ["bread"]
        track_bystanders(self.scene, self.before, self.track)
        self.assertEqual(self.track["knocked"], ["bread"])

    def test_unheld_or_only_assigned_item_is_still_monitored(self):
        self.peer.human.attached.clear()
        self.peer.current = {"info": {"item": "bread"}}
        self.scene.data.xpos[0, 0] = .03
        track_bystanders(self.scene, self.before, self.track)
        self.assertEqual(self.track["knocked"], ["bread"])
