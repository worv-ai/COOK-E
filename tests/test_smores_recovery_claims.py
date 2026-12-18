"""An H+R run (60 s): a hot RecoverReleasedSkewer for displaced rod 02 bound rack 3, which rod 03 occupied, and
``begin`` raised ClaimConflict, ending the episode. Recoveries ignore other rods' occupancy; any remaining claim
conflict is reported before anything moves instead of raising."""
import unittest

from cooke.tasks.smores.repair import RepairRuntime
from cooke.tasks.smores.common import OCCUPANCY, TRANSIENT, ClaimManager
from cooke.tasks.smores.runtime import GrillRuntime


class _Line:
    def keys(self, index):
        return [f"rack/{int(index)}"]


class _Runtime(RepairRuntime, GrillRuntime):
    def __init__(self):
        self.claims = ClaimManager()
        self.items = {"01": {}, "02": {}, "03": {}}
        self.rack_line = _Line()


class RecoveryClaims(unittest.TestCase):
    def setUp(self):
        self.rt = _Runtime()
        self.rt.claims.reserve("item:03", ["rack/3"], kind=OCCUPANCY)
        self.binding = dict(actor="0", item="02", rack=3, resources=["rack/3", "actor-motion/0"])

    def test_recovery_ignores_other_rod_occupancy(self):
        self.assertEqual(self.rt.begin_conflicts("RecoverReleasedSkewer", "02", self.binding), [])

    def test_normal_task_still_reports_occupancy(self):
        found = self.rt.begin_conflicts("RemoveFromRack", "02", self.binding)
        self.assertEqual(found[0]["holders"], ["item:03"])

    def test_partner_lease_still_blocks_recovery(self):
        self.rt.claims.reserve("actor:1", ["rack/3"], kind=TRANSIENT, ignore_owners=("item:03",))
        found = self.rt.begin_conflicts("RecoverReleasedSkewer", "02", self.binding)
        self.assertEqual(found[0]["holders"], ["actor:1"])


if __name__ == "__main__":
    unittest.main()
