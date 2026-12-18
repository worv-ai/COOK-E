"""Native YAM grasp facts extracted from the verified task donor; no assistance."""

HOLD_S = .2


class RobotGrip:
    def __init__(self, model, data, executor, prop_bodies):
        self.model, self.data = model, data
        self.finger_of = {model.body(name).id: arm.spec.side for arm in executor.tracker.arms
                          for name in arm.spec.finger_bodies}
        self.props = set(map(int, prop_bodies))
        self.raw, self.since, self.held, self.lost_since = {}, {}, {}, {}

    def touching(self):
        result = {}
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist > .0005:
                continue
            left, right = map(int, self.model.geom_bodyid[[contact.geom1, contact.geom2]])
            for finger, prop in ((left, right), (right, left)):
                side = self.finger_of.get(finger)
                if side is not None and prop in self.props:
                    result.setdefault(prop, {}).setdefault(side, set()).add(finger)
        return result

    def update(self, now):
        raw = {body: side for body, sides in self.touching().items()
               for side, fingers in sides.items() if len(fingers) >= 2}
        for body, side in raw.items():
            if self.raw.get(body) != side:
                self.since[body] = now
            if body not in self.held and now-self.since.get(body, now) >= HOLD_S-1e-9:
                self.held[body] = side
            self.lost_since.pop(body, None)
        for body in list(self.held):
            if body not in raw and now-self.lost_since.setdefault(body, now) >= HOLD_S-1e-9:
                self.held.pop(body)
                self.lost_since.pop(body, None)
        self.raw = raw
        return self.held
