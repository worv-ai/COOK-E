"""Native YAM observations for Grill. No scripted motion or success effects."""

from .common import OCCUPANCY

HAND_PHASES = ("taking", "held_loaded", "removing", "held_removed")


class GrillHRObserver:
    def __init__(self, runtime, grip):
        self.runtime, self.grip = runtime, grip
        self.robot_held, self.events = {}, []

    def step(self, now, human_attached=()):
        rt = self.runtime
        self.robot_held = {rt.model.body(body).name.removeprefix(rt.prefix): side
                           for body, side in self.grip.update(float(now)).items()}
        rt.external_held = set(self.robot_held)
        held = set(rt.attached()) | set(human_attached) | set(self.robot_held)
        active = {a["current"]["item"] for a in rt.actors if a.get("current")}
        for key, it in rt.items.items():
            if key in active:
                continue
            f = rt.facts(key, held)
            rt.terminal_material(key)
            before = it["phase"]
            if it["skewer"] in self.robot_held and f["mounted"]:
                if before in ("supply", "taking") and f["out_of_holder"]:
                    it.update(phase="held_loaded", actor="external_robot", t_take=float(now))
                elif before == "on_rack" and f["off_rack"] and not f["heated"]:
                    it.update(phase="held_removed", actor="external_robot", t_out=float(now),
                              dose_out=rt.sessions.exit_dose(key), rack=None)
                    rt._drop("item:" + key, "rack", now, "measured YAM removal")
                elif before == "displaced" and not any(f["rack_contacts"]):
                    it.update(phase="held_removed" if rt.heat_started(key) else "held_loaded", actor="external_robot")
            elif f["on_rack_geometry"] and not f["skewer_held"] and not f["marsh_held"]:
                if f["rack_target_error_m"] < rt.rack_line.position(f["rack_target"]).half_width:
                    rack = int(f["rack_target"])
                    occupants = rt.rack_line.blocked_by(rt.rack_observed(held))[rack]
                    own = "item:" + key
                    free = not (rt.claims.owners(f"rack/{rack}") - {own}) and all(other == key for other in occupants)
                    keys = rt.rack_line.keys(rack)
                    if (before != "on_rack" and free and not rt.claims.conflicts(own, keys)
                            and rt.history.stable(rt.data, rt.body(it["skewer"]))):
                        if it.get("rack") != rack or own not in rt.claims.owners(f"rack/{rack}"):
                            rt._drop(own, "rack", now, "re-observed resting on the rack")
                            rt._reserve(own, keys, OCCUPANCY, now, "rack")
                        it.update(phase="on_rack", rack=rack, t_in=float(now), plate=None)
            elif (before != "parked" and f["in_discard"] and not f["skewer_held"]
                  and rt.history.stable(rt.data, rt.body(it["skewer"]))):
                it.update(phase="discarded", outcome="discarded")
                rt.terminal_material(key)
            elif (before in HAND_PHASES and not f["skewer_held"] and not f["marsh_held"]
                  and not any(f["rack_contacts"]) and rt.history.stable(rt.data, rt.body(it["skewer"]))):
                if it.get("rack") is not None:
                    rt._drop("item:" + key, "rack", now, "rod at rest off the rack, released")
                it.update(phase="displaced", rack=None, plate=None)
            if before != it["phase"]:
                event = dict(kind="grill_hr_native_observation", t=float(now), item=key,
                             before=before, after=it["phase"], evidence=f)
                rt.events.append(event)
                self.events.append(event)
        for slot, observed in rt.goal(attached=held)["slots"].items():
            actual = observed["observed_binding"]
            if slot in rt.sandwiches and not rt.claims.owners(f"assembly/{slot}"):
                rt.sandwiches[slot].update(actual)
            for role in ("bottom", "chocolate", "top"):
                if actual.get(role):
                    rt.material_used.add(actual[role])
            if actual.get("skewer") and actual["skewer"] not in active:
                rt.items[actual["skewer"]].update(phase="assembled", plate=slot)
