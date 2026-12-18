"""Human-held bodies never push finished/in-progress s'more pieces (pair-limited, Human-only exclusion)."""

from types import SimpleNamespace as NS
import unittest

import mujoco

from cooke.tasks.smores.product_guard import ProductGuard

XML = """<mujoco><worldbody>
  <body name="p_held" pos="0 0 .05"><freejoint/><geom name="held" type="box" size=".02 .02 .02"/></body>
  <body name="p_choc" pos=".03 0 .05"><freejoint/><geom name="choc" type="box" size=".02 .02 .005"/></body>
  <body name="p_bottom" pos=".03 0 .04"><freejoint/><geom name="bottom" type="box" size=".02 .02 .005"/></body>
  <body name="p_far" pos="1 1 .05"><freejoint/><geom name="far" type="box" size=".02 .02 .005"/></body>
</worldbody></mujoco>"""


class Policy:
    def __init__(self):
        self.explicit, self.sets = set(), []

    def set_pairs(self, owner, pairs):
        self.sets.append((owner, set(pairs)))

    def release(self, owner):
        self.sets.append((owner, set()))


def scene(task=None, plate=None, robot_held=()):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    human = NS(attached={"held": ("r", None, None)})
    rt = NS(
        model=model,
        data=data,
        prefix="p_",
        events=[],
        items={},
        external_held=set(robot_held),
        sandwiches={
            1: dict(bottom="bottom", chocolate="choc", skewer=None, top=None),
            2: dict(bottom="far", chocolate=None, skewer=None, top=None),
        },
    )
    rt.body = lambda name: model.body("p_" + name).id
    rt.attached = lambda: set(human.attached)
    rt.goal = lambda held=None: dict(slots={})
    policy = Policy()
    binding = (lambda: dict(task=task, plate=plate)) if task else (lambda: None)
    guard = ProductGuard(rt, human, policy, dict(id="0"), binding=binding, config=dict(refresh_s=0.0))
    return rt, human, policy, guard, model


class ProductGuardTest(unittest.TestCase):
    def names(self, model, pairs):
        return {tuple(sorted(model.geom(g).name for g in p)) for p in pairs}

    def test_held_body_near_a_base_is_excluded_from_it_only(self):
        rt, human, policy, guard, model = scene()
        guard.tick(0.0)
        self.assertEqual(self.names(model, guard.pairs), {("choc", "held"), ("bottom", "held")})
        self.assertEqual(policy.sets[-1][0], "smores_product_guard/0")

    def test_stack_being_placed_onto_stays_physical(self):
        rt, human, policy, guard, model = scene(task="PlaceChocolate", plate=1)
        guard.tick(0.0)
        self.assertEqual(guard.pairs, set())

    def test_robot_held_piece_is_never_touched(self):
        rt, human, policy, guard, model = scene(robot_held=("choc",))
        guard.tick(0.0)
        self.assertEqual(self.names(model, guard.pairs), {("bottom", "held")})

    def test_route_checks_may_ignore_only_products_the_held_body_already_touches(self):
        from cooke.human.human_recovery_pair_lease import recovery_pair_excluded

        rt, human, policy, guard, model = scene()
        human.smores_product_guard = guard
        g = {name: model.geom(name).id for name in ("held", "choc", "far", "bottom")}
        self.assertTrue(recovery_pair_excluded(human, g["held"], g["choc"]))
        self.assertFalse(recovery_pair_excluded(human, g["held"], g["far"]))
        self.assertFalse(recovery_pair_excluded(human, g["choc"], g["bottom"]))
        rt.external_held.add("choc")
        self.assertFalse(guard.covers(g["held"], g["choc"]))

    def test_overlapping_pair_lingers_after_release_then_ends(self):
        rt, human, policy, guard, model = scene()
        guard.tick(0.0)
        human.attached.clear()
        guard.tick(0.5)
        self.assertTrue(guard.pairs)
        guard.tick(3.0)
        self.assertEqual(guard.pairs, set())
        self.assertEqual([e["kind"] for e in rt.events], ["human_product_guard"])
        self.assertLess(rt.events[0]["max_overlap_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
