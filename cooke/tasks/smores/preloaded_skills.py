"""Human-only motion bindings for the shared preloaded s'more task.

Uses the existing measured grasp, natural standing/walking, payload transfer,
contact policy and native-release stack. Food stays dynamic after release.
"""

import numpy as np

from cooke.human.human_skills import SkillError, grip, holder, up
from .roast_skills import MarshSkills, R_AXIS
from .hr_recovery import (SUPPORT_ROLES, capture_support, support_invalidation, support_settle_only,
                                 support_settle_phases)


class PreloadedSkills(MarshSkills):
    @staticmethod
    def adopt_retained_grasps(h):
        for side in "lr":
            name = next((name for name, grasp in h.attached.items() if grasp[0] == side), None)
            if name is not None:
                h.natural.adopt_grasp(side, name)

    def plan(self, task, item, binding):
        if task in SUPPORT_ROLES and "support_expectation" not in binding:
            capture_support(self.runtime, task, binding)
        phases = [self.call(self.adopt_retained_grasps), *super().plan(task, item, binding)]
        if task not in SUPPORT_ROLES:
            return phases
        payload = self.runtime.items[item]["skewer"] if task == "AssembleSkewer" else binding["material"]

        def release_reason():
            invalid = support_invalidation(self.runtime, task, item, binding)
            return "support_invalidated: " + str(invalid) if invalid else None

        def fail_if_invalid(h, invalid):
            if invalid:
                raise SkillError("support_invalidated: " + str(invalid))

        def check_support(h):
            invalid = support_invalidation(self.runtime, task, item, binding)
            if invalid and support_settle_only(self.runtime, invalid):
                h.queue[:0] = support_settle_phases(self, task, item, binding, invalid, fail_if_invalid,
                                                    "phase_boundary")
                return
            fail_if_invalid(h, invalid)

        out = [self.call(lambda h: h.release_checks.__setitem__(payload, release_reason))]
        for phase in phases:
            out.extend((self.call(check_support), phase))
        return out

    def _plan(self, task, item, binding):
        if task == "TakeLoadedSkewer":
            skewer = self.runtime.items[item]["skewer"]
            R = self.band.rod_hand
            return [
                *self.walk_to_work(lambda h: h.frame.point(self.site(skewer + "_grasp")), hand=R, grasp=True),
                *self.safe_pick(skewer, R),
                self.steps("lift preloaded skewer clear of holder", [up(holder(skewer), 0.10)], item=skewer),
            ]
        if task == "PlaceOnRack":
            phases = super()._plan(task, item, binding)
            first = next(i for i, phase in enumerate(phases) if phase.get("name") == "lift loaded skewer")
            return phases[first:]
        if task in ("PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker"):
            return self.material_plan(task, binding)
        if task == "AssembleSkewer":
            skewer = self.runtime.items[item]["skewer"]
            slot = self.runtime.assembly_slots[int(binding["plate"])]
            target = self.w(slot["skewer_center_xyz_m"])
            R = self.band.rod_hand
            return [
                *self.walk_to_work(lambda h: h.frame.point(self.grasp_point(target)), item=skewer),
                self.lane("carry whole loaded skewer above shared base", skewer, lambda h: target + [0, 0, 0.10]),
                self.tolerance(0.005),
                self.steps(
                    "lower marshmallow onto chocolate with rod retained",
                    [self.object_to(skewer, lambda h: target + [0, 0, 0.003], object_rotation=R_AXIS)],
                    item=skewer,
                ),
                self.tolerance(None),
                self.call(lambda h: setattr(h, "retract", False)),
                self.steps("release loaded skewer on shared base", [grip(holder(skewer), 1.0)], item=skewer),
                self.steps("withdraw empty hand from retained rod", [up(lambda h: R, 0.10)]),
                self.call(lambda h: setattr(h, "retract", True)),
                self.dwell(
                    "golden marshmallow stably supported by chocolate", self.satisfied(task, item, binding), 0.5, 4.0
                ),
            ]
        return super()._plan(task, item, binding)

    def material_plan(self, task, binding):
        name, plate = binding["material"], int(binding["plate"])
        role = dict(PlaceBottomCracker="bottom_xyz_m", PlaceChocolate="chocolate_xyz_m", PlaceTopCracker="top_xyz_m")[
            task
        ]
        target = self.w(self.runtime.assembly_slots[plate][role])
        hand = self.human.attached[name][0] if name in self.human.attached else self.band.food_hand
        self.human.grab_points[name] = lambda: self.position(name) + [0, 0, 0.004]
        state = {}

        def destination(j):
            def at(h):
                if "start" not in state:
                    state["start"] = self.position(name)
                    state["height"] = max(state["start"][2], target[2]) + 0.12
                start, z = state["start"], state["height"]
                if j == 0:
                    return np.array([start[0], start[1], z])
                if j < 4:
                    point = start + (target - start) * j / 3
                    return np.array([point[0], point[1], z])
                return target + [0, 0, 0.001]

            return at

        acquisition = [] if name in self.human.attached else [
            *self.walk_to_work(lambda h: h.frame.point(self.position(name)), hand=hand, grasp=True),
            *self.safe_pick(name, hand),
        ]
        return [
            *acquisition,
            self.steps("raise ingredient clear of supply", [up(holder(name), 0.08)], item=name),
            dict(kind="stance", point=lambda h: target, side=lambda h: hand, max_step=0.55),
            self.steps(
                "carry ingredient above shared assembly",
                [self.object_to(name, destination(j), object_rotation=np.eye(3)) for j in range(5)],
                item=name,
            ),
            self.call(lambda h: setattr(h, "retract", False)),
            self.steps("release ingredient", [grip(holder(name), 1.0)], item=name),
            self.steps("withdraw empty hand above assembly", [up(lambda h: hand, 0.10)]),
            self.call(lambda h: setattr(h, "retract", True)),
            self.dwell(
                "ingredient released and physically supported", self.satisfied(task, f"s{plate:02d}", binding), 0.5, 4.0
            ),
        ]
