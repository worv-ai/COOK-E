"""Physical runtime for ``smores_base``: observed facts, claims, heat sessions, native goal.

Only observations establish placement and success (contacts, poses, welds, measured grasps). The Human may use
the existing assisted grasp; neither actor receives a symbolic success or thermal correction. The heat model is
``smores.heat.GrillHeatRuntime`` behind :class:`ThermalComposite` (task 2 adds its chocolate extension there).

Task 2 subclasses :class:`GrillRuntime` or passes its own :class:`SupportProvider` / thermal extensions.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from cooke.evaluation.placement import placement_status
from cooke.evaluation.stability import PoseWindow
from . import heat as zh
from . import real_objects as real
from .common import (
    OCCUPANCY, REPICK, TRANSIENT, ClaimConflict, ClaimManager, DropLedger, HeatSessionTracker,
    MaterialMeasure, MaterialRecovery, PlateFloorSupport, RackLine,
    SceneInterface, ThermalComposite,
)

ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = ROOT / "configs/tasks/smores/engine"
ATOMICS = ("TakeLoadedSkewer", "PlaceOnRack", "RemoveFromRack", "PlaceBottomCracker", "PlaceChocolate",
           "AssembleSkewer", "PlaceTopCracker", "DiscardSkewer")
MATERIAL_TASKS = ("PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker")
ASSEMBLY_TASKS = (*MATERIAL_TASKS, "AssembleSkewer")
CONTACT_M = 0.001
SETTLED_SPEED = 0.05
SLOT_XY_M = 0.012
HUMAN_SOURCE_HEIGHT_TIE_M = 0.001
HUMAN_PARTNER_SUPPLY = dict(cracker=False, chocolate=False)


def load_package(task_dir=None, atomics=ATOMICS) -> dict:
    path = Path(task_dir or TASK_DIR)
    out = {key: yaml.safe_load((path / f"{key}.yaml").read_text()) for key in ("task", "atomics", "runtime")}
    missing = set(atomics) - set(out["atomics"]["atomics"])
    if missing:
        raise ValueError(f"{path.name}/atomics.yaml lacks {sorted(missing)}")
    out["task_dir"] = str(path)
    return out


def compat_resolved(resolved: dict) -> dict:
    """Keys the inherited marsh motion layer reads (``band_for``, ``MarshSkills``), derived from the resolved layout.

    No geometry is invented: the heater centre is the Grill centre, the rack long axis is the across axis, the
    marshmallow 'radius' is half its length along the rod (used only for protrusion/clearance arithmetic).
    """
    out = copy.copy(resolved)
    z = resolved["grill"]
    out.setdefault("heater", dict(center_xy_m=list(z["center_xy_m"]),
                                  long_axis_xy=list(resolved.get("across_xy", [1.0, 0.0]))))
    marsh = dict(resolved["marshmallow"])
    marsh.setdefault("radius_m", float(marsh["size_m"][0]) / 2)
    marsh.setdefault("height_m", float(marsh["size_m"][2]))
    out["marshmallow"] = marsh
    return out


class GrillRuntime:
    task_id = "smores_base"
    atomics = ATOMICS

    def __init__(self, model, data, resolved, surface, *, package=None, N=6, K=4, sides=("human",), support=None,
                 extensions=(), params=None, recovery=None, supply_need_per_side=None):
        import mujoco

        self.mj, self.model, self.data = mujoco, model, data
        self.package = package or load_package(atomics=self.atomics)
        rt, task = self.package["runtime"], self.package["task"]
        if N not in task["parameters"]["N"]["domain"] or K not in task["parameters"]["K"]["domain"]:
            raise ValueError(f"N={N}, K={K} outside the task domains")
        self.N, self.K, self.sides = int(N), int(K), tuple(sides)
        self.resolved = compat_resolved(resolved)
        self.surface = float(surface)
        self.prefix = resolved["prefix"]
        self.interface = SceneInterface(rt["scene_interface"], resolved)
        spares = int(task["parameters"]["spares_per_side"])
        need = None if supply_need_per_side is None else int(supply_need_per_side(N, spares))
        self.supply_need_per_side = need
        per_smore = 2 if bool((rt.get("process") or {}).get("top_cracker", True)) else 1
        self.interface_report = self.interface.check_counts(N, K, self.sides, spares, need_per_side=need,
                                                            crackers_per_smore=per_smore)
        self.interface_report.update(self.interface.check_model(
            lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0,
            lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, n) >= 0,
            lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) >= 0, sides=("human", "robot")))
        self.support = support or PlateFloorSupport(rt["scene_interface"].get("assembly_support", "plating_tray_floor"))
        rack_cfg = rt["rack"]
        food = resolved["marshmallow"]["size_m"]
        self.rack_line = RackLine.from_resolved(resolved, food_across_m=float(food[1]),
                                                sag_clearance_m=float(rack_cfg["sag_clearance_m"]),
                                                clearance_m=float(rack_cfg["clearance_m"]))
        self.rack_cfg = rack_cfg
        self.rack_slots = {int(s["index"]): s for s in resolved["rack"]["slots"]}
        self.claims = ClaimManager(rt.get("claims", {}).get("capacity", {}))
        self.params = params or zh.load_grill_params()
        stages = self.params.stages
        self.success_s, self.fall_s = float(stages.success_start_s), float(stages.fall_s)
        self.items, self.order, self.events = {}, [], []
        for row in self.interface.loaded_items():
            key = f"{'R' if row['side'] == 'robot' else ''}{row['k']:02d}"
            self.items[key] = dict(item=key, side=row["side"], k=row["k"], skewer=row["skewer"],
                                   marshmallow=row["marshmallow"], weld=row["weld"], spare=row["spare"],
                                   phase="supply", actor=None, rack=None, plate=None, t_take=None, t_in=None,
                                   t_out=None, dose_out=None, outcome=None, failure=None, replaced_by=None)
            self.order.append(key)
        marsh_bodies = [self.prefix + it["marshmallow"] for it in self.items.values()]
        self.heat_marsh = zh.GrillHeatRuntime(model, data, marsh_bodies, self.params, prefix=self.prefix)
        self.heat = ThermalComposite(self.heat_marsh, extensions)
        self.sessions = HeatSessionTracker(list(self.items), self.success_s, self.fall_s,
                                          allow_underdone_reheat=rt.get("policy", {}).get("reheat") == "intact_underdone")
        self._marsh_key = {self.prefix + it["marshmallow"]: key for key, it in self.items.items()}
        self.assembly_slots = {int(s["index"]): s for s in resolved["plating_slots"]}
        self.sandwiches = {i: dict(bottom=None, chocolate=None, skewer=None, top=None) for i in range(1, N + 1)}
        self.materials = {s["name"]: s for s in resolved["sources"]}
        self.material_used = set()
        self.history = PoseWindow(model=model)
        self.discard = resolved["discard"]
        geom_names = [model.geom(g).name or "" for g in range(model.ngeom)]
        self.rack_geoms = [{g for g, n in enumerate(geom_names) if n.startswith(self.prefix + pfx)}
                           for pfx in rt["rack_support_geom_prefixes"]]
        if len(self.rack_geoms) != 2 or not all(self.rack_geoms):
            raise ValueError(f"rack support geoms not found for {rt['rack_support_geom_prefixes']}")
        self.actors = []
        self.last_t = float(data.time)
        self.fail = None
        self.tick_s = float(rt.get("control_tick_s", 0.01))
        self.leases = {}
        self._cache = {}
        self.recovery = recovery or MaterialRecovery(float(rt.get("recovery", {}).get("upright_min_cos", 0.94)))
        self.drops = DropLedger()
        self._next_reconcile = 0.0
        self.chocolate_enabled = bool((rt.get("process") or {}).get("chocolate", True))
        self.top_cracker_enabled = bool((rt.get("process") or {}).get("top_cracker", True))
        tilt = float(rt.get("assembly", {}).get("axis_tilt_max_deg", 2.866))
        self.axis_tilt_max_sin = float(np.sin(np.radians(tilt)))

    def body(self, name):
        return self.model.body(self.prefix + name).id

    def pos(self, name):
        return self.data.xpos[self.body(name)].copy()

    def rel(self, xyz):
        p = np.asarray(xyz, float).copy()
        p[2] -= self.surface
        return p

    def world(self, rel_xyz):
        return np.array([rel_xyz[0], rel_xyz[1], rel_xyz[2] + self.surface], float)

    def speed(self, name):
        joint = int(self.model.body_jntadr[self.body(name)])
        dof = int(self.model.jnt_dofadr[joint])
        return float(np.linalg.norm(self.data.qvel[dof:dof + 3]))

    def weld_id(self, key):
        return self.model.equality(self.prefix + self.items[key]["weld"]).id

    def marsh_full(self, key):
        return self.prefix + self.items[key]["marshmallow"]

    def item_dose(self, key):
        return float(self.heat_marsh.dose(self.marsh_full(key)))

    def item_rate(self, key):
        return float(self.heat_marsh.last_rates.get(self.marsh_full(key), 0.0))

    def item_stage(self, key):
        return self.heat_marsh.stage(self.marsh_full(key))

    def item_fallen(self, key):
        return bool(self.heat_marsh.judge(self.marsh_full(key))["fallen"])

    def heat_started(self, key):
        return self.sessions.started(key)

    def roast_ok(self, key):
        return not self.terminal_material(key) and self.sessions.roast_ok_at_exit(key, self.item_fallen(key))

    def terminal_material(self, key):
        """Preserve terminal identity even if an observer later changes a physical location phase."""
        if not self.sessions.allow_underdone_reheat:
            return self.item_fallen(key)
        reason = ("failed_roast" if self.item_fallen(key) else
                  "detached" if not self.data.eq_active[self.weld_id(key)] else
                  "discarded" if self.items[key]["phase"] == "discarded" else None)
        if reason:
            previous = self.sessions.state[key]["terminal"]
            self.sessions.mark_unusable(key, reason, float(self.data.time))
            if previous is None:
                self.events.append(dict(self.sessions.events[-1]))
        return self.sessions.state[key]["terminal"] is not None

    def recoverable_underdone(self, key):
        return not self.terminal_material(key) and self.sessions.recoverable_underdone(key)

    def rack_eligible(self, key):
        return not self.terminal_material(key) and (not self.heat_started(key) or self.recoverable_underdone(key)
                                                    or self.held_in_admitted_heat(key))

    def held_in_admitted_heat(self, key):
        """A held rod whose food is inside the heat zone in an admitted, still open interval (no violation).

        The placement carry can bring the food under the lamp before the rod is released (an H+R run: a failed
        PlaceOnRack left the held food under the lamp, 24.26 s). The interval's entry admission persists until the
        food leaves the zone, so finishing the placement is the same admitted heating; refusing it would strand the
        rod cooking in the hand. Only for a held rod; a rod resting on the rack keeps the ordinary rules."""
        s = self.sessions.state.get(key) or {}
        intervals = s.get("intervals") or ()
        return bool(s.get("heated") and intervals and intervals[-1].get("admitted") and intervals[-1].get("exit_t") is None
                    and not s.get("violations") and s.get("terminal") is None
                    and self.items[key]["skewer"] in self.attached())

    def usable_material(self, key):
        return not self.terminal_material(key) and (
            not self.failed_or_underdone(key) or self.recoverable_underdone(key))

    def item_outcome(self, key):
        self.terminal_material(key)
        return self.sessions.outcome(key, self.item_fallen(key))

    def failed_or_underdone(self, key):
        return self.item_outcome(key) in ("failed_roast", "underdone", "invalid_heat_history", "detached", "discarded")

    def thermal_context(self, dt):
        from .common import ThermalContext

        holds = {str(a["id"]): sorted(a["human"].attached) for a in self.actors}
        return ThermalContext(t=float(self.data.time), dt=dt, observed_supports={}, measured_holds=holds,
                              claims={lid: dict(owner=l.owner, keys=list(l.keys)) for lid, l in
                                      self.claims.leases.items()}, frozen=dt <= 0)

    def advance_thermal(self, now):
        """World-clock heating at physics cadence; no expensive goal discovery."""
        dt = max(0.0, float(now) - self.last_t)
        self.last_t = float(now)
        events = self.heat.update(dt, self.thermal_context) if dt > 0 else []
        for ev in events:
            ev = dict(ev, sim_t=float(now))
            key = self._marsh_key.get(ev.get("item"))
            if key is not None:
                ev["task_item"] = key
                if ev["kind"] == "fall":
                    it = self.items[key]
                    it["failure"] = dict(kind="fall", t=ev["t"], phase=it["phase"])
            self.events.append(ev)
        heated = {key: bool(self.heat_marsh.last_heated[self.marsh_full(key)]) for key in self.items}
        doses = {key: self.item_dose(key) for key in self.items}
        for key in self.items:
            self.terminal_material(key)
        for ev in self.sessions.update(float(now), heated, doses, self.tick_s):
            self.events.append(dict(ev, sim_t=float(now)))
        return events

    def update(self, now):
        events = self.advance_thermal(now)
        for name in [*self.materials, *(it["skewer"] for it in self.items.values()),
                     *(it["marshmallow"] for it in self.items.values())]:
            self.history.stable(self.data, self.body(name))
        if float(now) >= self._next_reconcile and self.actors:
            self.reconcile_slots(now)
            self._next_reconcile = float(now) + 0.25
            self.check_supply(now, materials=True)
        else:
            self.check_supply(now)
        return events

    def attached(self):
        held = set().union(*(set(a["human"].attached) for a in self.actors)) if self.actors else set()
        if not hasattr(self, "_contact_actor_bodies"):
            bodies = set()
            for body in range(1, self.model.nbody):
                root = body
                while int(self.model.body_parentid[root]) != 0:
                    root = int(self.model.body_parentid[root])
                root_name, name = self.model.body(root).name or "", self.model.body(body).name or ""
                if root_name in ("base", "other__base") or (
                        name.startswith("yam_") and ("_tip_" in name or "_gripper" in name)):
                    bodies.add(body)
            self._contact_actor_bodies = bodies
            self._object_names = set(self.materials) | {n for it in self.items.values()
                                                        for n in (it["skewer"], it["marshmallow"])}
        for contact in self.data.contact[: self.data.ncon]:
            if contact.dist > 0.001:
                continue
            a, b = map(int, self.model.geom_bodyid[[contact.geom1, contact.geom2]])
            other = b if a in self._contact_actor_bodies else a if b in self._contact_actor_bodies else None
            if other is not None:
                name = (self.model.body(other).name or "").removeprefix(self.prefix)
                if name in self._object_names:
                    held.add(name)
        return held

    @staticmethod
    def inside(xy, center, size, margin=0.0):
        return abs(xy[0] - center[0]) <= size[0] / 2 - margin and abs(xy[1] - center[1]) <= size[1] / 2 - margin

    def rack_contacts(self, skewer):
        shaft = {self.model.geom(f"{self.prefix}{skewer}_{part}").id for part in ("shaft", "tip", "transition")
                 if self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_GEOM, f"{self.prefix}{skewer}_{part}") >= 0}
        found = [False, False]
        for c in self.data.contact[: self.data.ncon]:
            if c.dist > CONTACT_M:
                continue
            other = c.geom2 if c.geom1 in shaft else c.geom1 if c.geom2 in shaft else None
            if other is None:
                continue
            for r in (0, 1):
                if other in self.rack_geoms[r]:
                    found[r] = True
        return found

    def rack_coord(self, skewer):
        return float(self.pos(skewer)[self.rack_line.axis])

    def facts(self, key, attached) -> dict:
        it = self.items[key]
        s, m = it["skewer"], it["marshmallow"]
        sp = self.rel(self.pos(s))
        side = self.resolved["sides"][it["side"]]
        rail_h = float(side["holder"]["rail_height_m"])
        contacts = self.rack_contacts(s)
        coord = self.rack_coord(s)
        target, err = self.rack_line.nearest(coord)
        rod_z = float(self.resolved["rack"]["rod_axis_z_m"])
        D = self.discard
        heated = bool(self.heat_marsh.last_heated[self.marsh_full(key)])
        fallen = self.item_fallen(key)
        on_rack_geom = all(contacts) and abs(float(sp[2]) - rod_z) < float(self.rack_cfg["support_tolerance_m"])
        return dict(
            skewer_held=s in attached, marsh_held=m in attached,
            mounted=bool(self.data.eq_active[self.weld_id(key)]) and not fallen,
            fallen=fallen, skewer_rel=sp.round(4).tolist(), skewer_speed=self.speed(s),
            out_of_holder=bool(sp[2] > rail_h + 0.04),
            rack_contacts=contacts, rack_coord_m=coord, rack_target=target, rack_target_error_m=err,
            on_rack_geometry=bool(on_rack_geom), heated=heated, heat_rate=self.item_rate(key),
            in_discard=bool(self.inside(sp[:2], D["center_xy_m"], D["size_xyz_m"])
                            and sp[2] < D["size_xyz_m"][2] + 0.03),
            off_rack=bool(not any(contacts) and sp[2] > rod_z + 0.02),
        )

    def grasp_held(self):
        """Names actually held by a grasp: every Human's attachments plus the Robot's measured grip.

        ``attached()`` also counts any Human-body / YAM-gripper contact as held (conservative for admission and
        safety). A phase is re-derived from real grasps instead: in an H+R run (58.42 s) the Robot gripper merely
        touching rod 01 on the rack made a failed RemoveFromRack record it as ``held_removed``.
        """
        held = set().union(*(set(a["human"].attached) for a in self.actors)) if self.actors else set()
        return held | set(getattr(self, "external_held", ()) or ())

    def observed_rod_phase(self, key, held=None):
        """(phase, facts) of a rod from its measured state alone: in a hand (``held_removed`` once heat started,
        else ``held_loaded``), resting on the rack (``on_rack``: any rack contact, unheld), in the put-down /
        discard zone (``discarded``), otherwise ``displaced`` (released elsewhere, e.g. on the table)."""
        held = self.grasp_held() if held is None else held
        f = self.facts(key, held)
        if f["skewer_held"]:
            return ("held_removed" if self.heat_started(key) else "held_loaded"), f
        if any(f["rack_contacts"]):
            return "on_rack", f
        if f["in_discard"]:
            return "discarded", f
        return "displaced", f

    def rack_observed(self, attached=None):
        """Released rods actually resting across both racks: {item: coordinate along the rack line}."""
        held = self.attached() if attached is None else attached
        out = {}
        for key, it in self.items.items():
            if it["skewer"] in held:
                continue
            contacts = self.rack_contacts(it["skewer"])
            if any(contacts):
                out[key] = self.rack_coord(it["skewer"])
        return out

    def rack_free(self, index, attached=None):
        if self.claims.owners(f"rack/{int(index)}"):
            return False
        blocked = self.rack_line.blocked_by(self.rack_observed(attached))
        return not blocked[int(index)]

    def rack_occupancy(self):
        return {int(k.split("/")[1]): owner for lease in self.claims.leases.values() if lease.kind == OCCUPANCY
                for k in lease.keys if k.startswith("rack/") for owner in [lease.owner]}

    def support_geoms(self, name):
        if self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_GEOM, self.prefix + name) >= 0:
            return {self.model.geom(self.prefix + name).id}
        body = self.body(name)
        start, count = int(self.model.body_geomadr[body]), int(self.model.body_geomnum[body])
        return set(range(start, start + count))

    def placed(self, name, support, attached=None):
        held = self.attached() if attached is None else attached
        evidence = placement_status(self.model, self.data, SimpleNamespace(body_id=self.body(name)),
                                    released=name not in held,
                                    required_support_geoms=self.support.support_geoms(self, support),
                                    history=self.history)
        from .pose_contract import material_face_status

        face = material_face_status(self, name, support)
        if face["enabled"]:
            evidence["broad_face"] = face
            evidence["physical_placement_satisfied"] = evidence["satisfied"]
            if not face["satisfied"]:
                evidence.update(satisfied=False, reason=face["reason"], status="invalid_face")
        return evidence

    def covered(self, name):
        p = self.pos(name)
        size = np.asarray(self.materials[name]["size_xyz_m"])
        for other, entry in self.materials.items():
            if other == name:
                continue
            q = self.pos(other)
            half = (size[:2] + np.asarray(entry["size_xyz_m"][:2])) / 2
            if q[2] > p[2] + 0.001 and np.all(np.abs(q[:2] - p[:2]) < half - 0.002):
                return True
        return False

    def material_on_food(self, name):
        """This piece rests on other food: a native contact below its centre with another ingredient, a rod or a
        marshmallow. Reads only."""
        body = self.body(name)
        food = {self.body(n) for n in self.materials if n != name}
        for it in self.items.values():
            food |= {self.body(it["skewer"]), self.body(it["marshmallow"])}
        centre = float(self.pos(name)[2])
        model, data = self.model, self.data
        for contact in data.contact[:data.ncon]:
            b1, b2 = int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])
            if ((b1 == body and b2 in food) or (b2 == body and b1 in food)) and float(contact.dist) <= .002 \
                    and float(contact.pos[2]) <= centre + .001:
                return True
        return False

    def material_in_supply(self, name):
        src = self.materials[name]
        tray = real.supply_region(src, self.resolved)
        return self.inside(self.pos(name)[:2], tray["center_xy_m"], tray["size_xyz_m"])

    def in_assembly(self, name):
        return any(name in entry.values() for entry in self.sandwiches.values())

    def material_measure(self, name):
        p = self.pos(name)
        up = float(self.data.xmat[self.body(name)].reshape(3, 3)[2, 2])
        table = self.resolved["table"]
        on_table = self.inside(p[:2], table["center_xy_m"], table["size_xy_m"], 0.02)
        rel_z = float(p[2] - self.surface)
        zone = self.heat_marsh.zone
        D = self.discard
        in_discard = bool(self.inside(p[:2], D["center_xy_m"], D["size_xyz_m"]) and rel_z < D["size_xyz_m"][2] + 0.03)
        reachable = bool(on_table and -0.005 < rel_z < 0.06 and not zone.contains(p) and not in_discard)
        return MaterialMeasure(name=name, in_supply=self.material_in_supply(name), upright_cos=up,
                               settled=self.speed(name) < SETTLED_SPEED, reachable_surface=reachable,
                               in_discard=in_discard, hot=self.recovery.is_hot(self, name))

    def material_recovery_state(self, name, attached=None):
        """in_supply | held | assembled | repick | waste | moving."""
        held = self.attached() if attached is None else attached
        if name in held:
            return "held", ""
        if self.in_assembly(name):
            return "assembled", ""
        return self.recovery.classify(self.material_measure(name))

    def material_accessible(self, name, attached=None):
        held = self.attached() if attached is None else attached
        if self.claims.owners(f"material/{name}") or name in held or name in self.material_used:
            return False
        if self.material_in_supply(name):
            return not self.covered(name)
        return self.material_recovery_state(name, held)[0] == REPICK

    def partner_supply_withheld(self, name, side):
        """A Human may not take this raw kind from the partner's own supply unless the partner asked.

        Rule (smores.partner_access): only the partner's raw supply is restricted, for a Robot or a
        Human partner alike; an open explicit partner request for that kind (communication ON) or the runtime.yaml
        human_partner_supply opt-in opens it. A piece already out of its supply (on the shared board, dropped,
        misplaced) is shared work and stays available to recovery and re-pick. Derived from the material's source
        side and whether it still lies in its supply, never from identifiers.
        """
        material = self.materials.get(name) or {}
        owner = material.get("source_side")
        if side is None or owner is None or owner == side or not self.material_in_supply(name):
            return False
        from .partner_access import robot_side, withheld
        human_partner = any(str(actor.get("side")) == str(owner) and actor.get("kind", "human") == "human"
                            for actor in (getattr(self, "actors", None) or ()))
        if robot_side(self, owner) or human_partner:
            return withheld(self, side, owner, material.get("kind"))
        allowed = dict(HUMAN_PARTNER_SUPPLY, **dict(self.package["runtime"].get("human_partner_supply") or {}))
        return not bool(allowed.get(material.get("kind"), True))

    def material_name(self, kind, side=None, attached=None, *, human_proxy=False):
        """Choose a prospective source without rewriting any existing binding.

        Explicit Human proxies may prefer a settled broad face among fresh
        sources at the same height. Robot/unknown callers retain exact legacy
        ordering, as do cold re-picks ahead of any fresh supply.
        """
        entries = [n for n, v in self.materials.items() if v["kind"] == kind and self.material_accessible(n, attached)]
        if human_proxy:
            entries = [n for n in entries if not self.partner_supply_withheld(n, side)]
            entries = [n for n in entries if self.material_in_supply(n) or not self.material_on_food(n)]
        def legacy(n):
            return (self.material_in_supply(n), self.materials[n]["source_side"] != side,
                    -float(self.pos(n)[2]), n)
        if not human_proxy or not entries:
            return min(entries, key=legacy, default=None)
        ranks = {n: legacy(n) for n in entries}
        priority = min(row[:2] for row in ranks.values())
        if not priority[0]:
            return min(entries, key=ranks.__getitem__)
        sources = [n for n in entries if ranks[n][:2] == priority]
        cfg = self.package["runtime"].get("human_source_selection", {})
        tolerance = float(cfg.get("height_tie_m", HUMAN_SOURCE_HEIGHT_TIE_M))
        if not np.isfinite(tolerance) or not 0. <= tolerance <= HUMAN_SOURCE_HEIGHT_TIE_M:
            raise ValueError("human source height_tie_m must be finite and between 0 and 0.001 m")
        highest = max(-ranks[n][2] for n in sources)
        peers = [n for n in sources if highest + ranks[n][2] <= tolerance]

        def quality(n):
            dimensions = np.asarray(self.materials[n]["size_xyz_m"], float)
            rotation = self.data.xmat[self.body(n)].reshape(3, 3)
            speed = self.speed(n)
            if (dimensions.shape != (3,) or np.any(dimensions <= 0)
                    or not np.all(np.isfinite(dimensions)) or not np.all(np.isfinite(rotation))
                    or not np.isfinite(speed)):
                raise ValueError("Human source selection requires finite native geometry and speed")
            broad_face_up = abs(float(rotation[2, int(np.argmin(dimensions))]))
            return (speed >= SETTLED_SPEED, -broad_face_up, n)

        return min(peers, key=quality)

    def note_drop(self, name, slot, role, now, cause):
        state, reason = self.material_recovery_state(name)
        row = self.drops.record(name, slot, role, now, state, reason, cause)
        self.material_used.discard(name)
        self.events.append(dict(kind="material_drop", t=float(now), material=name, slot=slot, role=role,
                                state=state, reason=reason, cause=cause))
        return row

    def reconcile_slots(self, now, attached=None):
        """Assembly layers no longer natively at their slot (dropped/pushed off) leave the bookkeeping."""
        held = self.attached() if attached is None else attached
        for slot, entry in self.sandwiches.items():
            if entry["skewer"] is not None or self.claims.owners(f"assembly/{slot}"):
                continue
            anchor = np.asarray(self.support.slot_anchor_xy(self, slot), float)
            for role in ("bottom", "chocolate"):
                name = entry[role]
                if name is None or name in held:
                    continue
                away = np.linalg.norm(self.pos(name)[:2] - anchor) > SLOT_XY_M
                if away or (role == "chocolate" and entry["bottom"] is None):
                    entry[role] = None
                    self.note_drop(name, slot, role, now, "left its assembly slot")
                    if role == "bottom" and entry["chocolate"] is not None:
                        choc = entry["chocolate"]
                        entry["chocolate"] = None
                        self.note_drop(choc, slot, "chocolate", now, "support left its assembly slot")
        for row in self.drops.open_drops():
            if row["state"] in ("moving", REPICK) and row["name"] not in held:
                self.drops.classify_again(row["name"], *self.material_recovery_state(row["name"], held))

    def materials_feasible(self):
        """Can the remaining layers of N slots still be built from supply + re-pickable pieces?"""
        need = dict(cracker=0, chocolate=0)
        open_slots = 0
        top = getattr(self, "top_cracker_enabled", True)
        for slot, entry in self.sandwiches.items():
            if entry["top"] is not None or (not top and entry["skewer"] is not None):
                continue
            open_slots += 1
            need["cracker"] += (entry["bottom"] is None) + top
            need["chocolate"] += entry["chocolate"] is None and self.chocolate_enabled
        have = dict(cracker=0, chocolate=0)
        held = self.attached()
        for name, src in self.materials.items():
            if name in self.material_used or self.in_assembly(name):
                continue
            if name in held or self.material_in_supply(name) or self.material_recovery_state(name, held)[0] in (
                    REPICK, "moving"):
                have[src["kind"]] += 1
        return all(have[k] >= need[k] for k in need), dict(need=need, have=have, open_slots=open_slots)

    def slot_location_valid(self, slot, name):
        anchor = np.asarray(self.support.slot_anchor_xy(self, slot), float)
        return bool(np.linalg.norm(self.pos(name)[:2] - anchor) < SLOT_XY_M)

    def discover_slot(self, slot, attached):
        """Infer the actual stack from native poses/supports, independent of atomic bookkeeping."""
        anchor = np.asarray(self.support.slot_anchor_xy(self, slot), float)
        near = [n for n in self.materials if np.linalg.norm(self.pos(n)[:2] - anchor) < SLOT_XY_M]
        crackers = [n for n in near if self.materials[n]["kind"] == "cracker"]
        chocolates = [n for n in near if self.materials[n]["kind"] == "chocolate"]
        floor = self.support.bottom_support(slot)
        bottom = next((n for n in sorted(crackers, key=lambda n: self.pos(n)[2])
                       if self.placed(n, floor, attached)["satisfied"]), None)
        chocolate = next((n for n in chocolates if bottom and self.chocolate_enabled
                          and self.placed(n, bottom, attached)["satisfied"]), None)
        base = chocolate if self.chocolate_enabled else bottom
        rod = next((key for key, it in self.items.items()
                    if base and np.linalg.norm(self.pos(it["marshmallow"])[:2] - anchor) < SLOT_XY_M
                    and self.placed(it["marshmallow"], base, attached)["satisfied"]), None)
        top = next((n for n in crackers if n != bottom and rod and getattr(self, "top_cracker_enabled", True)
                    and self.placed(n, self.items[rod]["marshmallow"], attached)["satisfied"]), None)
        return dict(bottom=bottom, chocolate=chocolate, skewer=rod, top=top)

    def sandwich_facts(self, slot, attached=None, entry=None):
        held = self.attached() if attached is None else attached
        entry = self.sandwiches[slot] if entry is None else entry
        bottom, chocolate, rod_id, top = (entry[k] for k in ("bottom", "chocolate", "skewer", "top"))
        top_enabled = getattr(self, "top_cracker_enabled", True)
        if not top_enabled:
            top = None
        floor = self.support.bottom_support(slot)
        checks, evidence = {}, {}
        for key, name, support in (("bottom", bottom, floor), ("chocolate", chocolate, bottom)):
            evidence[key] = self.placed(name, support, held) if name and support else {}
            checks[key] = evidence[key].get("satisfied", False)
        if not self.chocolate_enabled:
            evidence["chocolate"], checks["chocolate"] = dict(disabled=True), True
        marsh_base = chocolate if self.chocolate_enabled else bottom
        if rod_id:
            rod = self.items[rod_id]
            marsh, skewer = rod["marshmallow"], rod["skewer"]
            evidence["marsh"] = self.placed(marsh, marsh_base, held) if marsh_base else {}
            checks["marsh"] = evidence["marsh"].get("satisfied", False)
            checks["roast_ok_at_exit"] = self.roast_ok(rod_id)
            checks["mounted"] = bool(self.data.eq_active[self.weld_id(rod_id)]) and not self.item_fallen(rod_id)
            checks["rod_released"] = skewer not in held and marsh not in held
            checks["rod_stable"] = self.history.stable(self.data, self.body(skewer))
            axis = self.data.xmat[self.body(skewer)].reshape(3, 3)[:, 0]
            mp, sp = self.pos(marsh), self.pos(skewer)
            offset = float(np.dot(mp - sp, axis))
            radial = float(np.linalg.norm((mp - sp) - offset * axis))
            mount_x = float(self.resolved["skewer"]["local_sites_x_m"]["mount"])
            checks["mounted_geometry"] = radial < 0.004 and abs(offset - mount_x) < 0.004
            half = float(self.resolved["skewer"]["length_m"]) / 2
            food_half = float(self.resolved["marshmallow"]["size_m"][0]) / 2
            checks["both_rod_ends_protrude"] = half - offset - food_half > 0.005 and half + offset - food_half > 0.005
            from .material_shape import half_extent
            cookie_half = max((float(half_extent(self.model, self.data, self.body(n), self.materials[n]["size_xyz_m"],
                                                 axis)) for n in (bottom, top) if n),
                              default=food_half)
            checks["rod_protrudes_past_cookies"] = (half - offset - cookie_half > 0.005
                                                    and half + offset - cookie_half > 0.005)
            checks["axis_horizontal"] = abs(float(axis[2])) < self.axis_tilt_max_sin
            checks["outside_heat"] = self.item_rate(rod_id) <= 0
            if top_enabled:
                evidence["top"] = self.placed(top, marsh, held) if top else {}
                checks["top"] = evidence["top"].get("satisfied", False)
            else:
                evidence["top"], checks["top"] = dict(disabled=True), True
            names = [n for n in (bottom, chocolate, marsh, top) if n]
            heights = [self.pos(n)[2] for n in names]
            layers = 2 + bool(self.chocolate_enabled) + bool(top_enabled)
            checks["layer_order"] = len(heights) == layers and all(a < b for a, b in zip(heights, heights[1:]))
            checks["slot_xy"] = self.slot_location_valid(slot, marsh)
            checks["all_released"] = not ({bottom, chocolate, top, marsh, skewer} - {None}) & set(held)
            forbidden = {self.body(n) for n in (bottom, chocolate, top) if n}
            rod_body = self.body(skewer)
            pens = [float(c.dist) for c in self.data.contact[: self.data.ncon]
                    if ((int(self.model.geom_bodyid[c.geom1]) == rod_body
                         and int(self.model.geom_bodyid[c.geom2]) in forbidden)
                        or (int(self.model.geom_bodyid[c.geom2]) == rod_body
                            and int(self.model.geom_bodyid[c.geom1]) in forbidden)) and c.dist < -0.003]
            checks["no_rod_cookie_penetration"] = not pens
            evidence["rod_cookie_penetrations_m"] = pens
            evidence["mounted_radial_error_m"] = radial
            evidence["rod_tilt_deg"] = float(np.degrees(np.arcsin(min(1.0, abs(float(axis[2]))))))
            evidence["heat"] = dict(exit_dose=self.sessions.exit_dose(rod_id), outcome=self.item_outcome(rod_id))
        else:
            checks.update(marsh=False, top=False)
        checks.update({k: bool(v) for k, v in self.support.extra_slot_checks(self, slot, entry, held).items()})
        checks = {name: bool(value) for name, value in checks.items()}
        return dict(satisfied=bool(checks and all(checks.values())), checks=checks, evidence=evidence,
                    observed_binding=dict(entry))

    def goal(self, attached=None):
        held = self.attached() if attached is None else attached
        key = (float(self.data.time), self.data.qpos.tobytes(), self.data.eq_active.tobytes(), tuple(sorted(held)),
               tuple(self.item_outcome(i) for i in self.items))
        if self._cache.get("goal_key") == key:
            return self._cache["goal"]
        slots = {slot: self.sandwich_facts(slot, held, self.discover_slot(slot, held)) for slot in self.sandwiches}
        used = [v["observed_binding"][role] for v in slots.values() if v["satisfied"]
                for role in ("bottom", "chocolate", "skewer", "top") if v["observed_binding"][role] is not None]
        distinct = len(used) == len(set(used))
        completed = sum(v["satisfied"] for v in slots.values()) if distinct else 0
        out = dict(satisfied=distinct and completed >= self.N, slots=slots, completed=completed, N=self.N,
                   distinct_objects=distinct,
                   binding_source="native pose/support recognition; no atomic-complete metadata")
        self._cache.update(goal_key=key, goal=out)
        return out

    def check_supply(self, now, materials=False):
        if self.fail is not None or not hasattr(self, "sandwiches"):
            return
        live = sum(it["side"] in self.sides and it["phase"] != "discarded" and self.usable_material(k)
                   and (it["phase"] != "displaced" or ((self.recoverable_underdone(k) or not self.heat_started(k))
                        and self.pos(it["skewer"])[2] >= self.surface - .04))
                   and it["phase"] != "assembled" for k, it in self.items.items())
        done = sum(it["phase"] == "assembled" and self.roast_ok(k) for k, it in self.items.items())
        if done + live < self.N:
            self.fail = dict(reason="supply_exhausted", t=float(now), assembled=done, usable=live, N=self.N)
            self.events.append(dict(kind="fail", **self.fail))
            return
        if materials:
            ok, detail = self.materials_feasible()
            if not ok:
                self.fail = dict(reason="materials_exhausted", t=float(now), **detail)
                self.events.append(dict(kind="fail", **self.fail))

    def satisfied(self, task, item, attached, binding=None):
        binding = binding or {}
        from .hr_recovery import support_invalidation

        if task in ASSEMBLY_TASKS:
            invalid = support_invalidation(self, task, item, binding, attached)
            if invalid is not None:
                return False, invalid
        if task in MATERIAL_TASKS:
            slot, name = int(binding["plate"]), binding["material"]
            entry = self.sandwiches[slot]
            support = {"PlaceBottomCracker": self.support.bottom_support(slot), "PlaceChocolate": entry["bottom"],
                       "PlaceTopCracker": self.items[entry["skewer"]]["marshmallow"] if entry["skewer"] else None}[task]
            evidence = self.placed(name, support, attached) if support else dict(satisfied=False)
            anchor = np.asarray(self.support.slot_anchor_xy(self, slot), float)
            evidence["slot_xy"] = self.slot_location_valid(slot, name)
            return bool(evidence["satisfied"] and evidence["slot_xy"]), evidence
        if task == "AssembleSkewer":
            slot, it = int(binding["plate"]), self.items[item]
            support = self.sandwiches[slot]["chocolate" if self.chocolate_enabled else "bottom"]
            evidence = self.placed(it["marshmallow"], support, attached) if support else dict(satisfied=False)
            evidence["roast_ok_at_exit"] = self.roast_ok(item)
            ok = evidence["satisfied"] and it["skewer"] not in attached and evidence["roast_ok_at_exit"]
            return bool(ok), evidence
        f = self.facts(item, attached)
        if task == "TakeLoadedSkewer":
            ok = f["skewer_held"] and f["out_of_holder"] and f["mounted"]
        elif task == "PlaceOnRack":
            r = int(binding["rack"])
            f["target_error_m"] = abs(f["rack_coord_m"] - self.rack_line.position(r).coord)
            ok = (f["on_rack_geometry"] and not f["skewer_held"] and f["mounted"]
                  and f["target_error_m"] < float(self.rack_cfg["target_tolerance_m"]))
        elif task == "RemoveFromRack":
            ok = f["skewer_held"] and f["off_rack"] and (not f["heated"] or f["fallen"])
        elif task == "DiscardSkewer":
            ok = not f["skewer_held"] and f["in_discard"] and f["skewer_speed"] < SETTLED_SPEED
        else:
            raise ValueError(task)
        return bool(ok), f

    def _reserve(self, owner, keys, kind, now, purpose, ignore_owners=()):
        lease = self.claims.reserve(owner, keys, kind=kind, t=now, note=purpose, ignore_owners=ignore_owners)
        self.leases[(owner, purpose)] = lease.lease_id
        return lease

    def _drop(self, owner, purpose, now, reason):
        lid = self.leases.pop((owner, purpose), None)
        if lid is not None and lid in self.claims.leases:
            self.claims.release(lid, now, reason)

    def begin_ignore_owners(self, task, item, binding):
        return (f"item:{item}",)

    def begin_conflicts(self, task, item, binding):
        """The claim conflicts ``begin`` would raise, checked before anything moves (seen in an H+R run at 60 s)."""
        actor = str(binding.get("actor", "0"))
        found = self.claims.conflicts(f"actor:{actor}", list(binding.get("resources", ())),
                                      ignore_owners=self.begin_ignore_owners(task, item, binding))
        if not found and task == "PlaceOnRack" and binding.get("rack") is not None:
            found = self.claims.conflicts(f"item:{item}", self.rack_line.keys(int(binding["rack"])),
                                          ignore_owners=(f"actor:{actor}",))
        return found

    def begin(self, task, item, now, binding):
        from .hr_recovery import capture_support

        actor = str(binding.get("actor", "0"))
        capture_support(self, task, binding)
        keys = list(binding.get("resources", ()))
        try:
            self._reserve(f"actor:{actor}", keys, TRANSIENT, now, "atomic",
                          ignore_owners=self.begin_ignore_owners(task, item, binding))
            if task == "PlaceOnRack":
                self._reserve(f"item:{item}", self.rack_line.keys(int(binding["rack"])), OCCUPANCY, now, "rack",
                              ignore_owners=(f"actor:{actor}",))
        except ClaimConflict:
            self._drop(f"actor:{actor}", "atomic", now, "partial rollback")
            raise
        it = self.items.get(item)
        if it is not None:
            it["actor"] = actor
        if task == "TakeLoadedSkewer":
            it["phase"] = "taking"
        elif task == "PlaceOnRack":
            it["rack"] = int(binding["rack"])
        elif task == "RemoveFromRack":
            it["phase"] = "removing"
        elif task == "DiscardSkewer":
            it["phase"] = "discarding"
        self.events.append(dict(kind="atomic_start", task=task, item=item, t=now, binding=dict(binding)))

    def complete(self, task, item, now, evidence, binding=None):
        binding = binding or {}
        actor = str(binding.get("actor", "0"))
        if task in ASSEMBLY_TASKS:
            slot = int(binding["plate"])
            role = dict(PlaceBottomCracker="bottom", PlaceChocolate="chocolate", PlaceTopCracker="top",
                        AssembleSkewer="skewer")[task]
            self.sandwiches[slot][role] = item if role == "skewer" else binding["material"]
            if role == "skewer":
                self.items[item].update(phase="assembled", plate=slot, outcome="assembled")
            else:
                self.material_used.add(binding["material"])
                for row in self.drops.resolve(slot, role, now, binding["material"]):
                    self.events.append(dict(kind="drop_recovered", t=float(now), **{k: row[k] for k in (
                        "name", "slot", "role", "recovery", "recovered_with", "recovery_s")}))
        else:
            it = self.items[item]
            if task == "TakeLoadedSkewer":
                it.update(phase="held_loaded", t_take=now)
            elif task == "PlaceOnRack":
                it.update(phase="on_rack", t_in=now)
            elif task == "RemoveFromRack":
                it.update(phase="held_removed", t_out=now, dose_out=self.sessions.exit_dose(item))
                self._drop(f"item:{item}", "rack", now, "rod physically off the rack")
                it["rack"] = None
            elif task == "DiscardSkewer":
                it.update(phase="discarded", outcome="discarded:" + self.item_outcome(item))
                self.terminal_material(item)
        self._drop(f"actor:{actor}", "atomic", now, "atomic complete")
        self.events.append(dict(kind="atomic_done", task=task, item=item, t=now, evidence=evidence))

    def on_recoverable_failure(self, task, item, now, binding, reason, human):
        """Runner callback (hook §9): a ``TaskSpec.recoverable_atomics`` atomic ended without native success after
        ``SkillRecovery`` gave up (or its completion predicates failed). The runner has already cancelled the stale
        motion with every measured grasp kept. Default: :meth:`abort` (claims back, drop recorded, phase
        re-observed); the next decision replans from observation. Task 2 overrides this to mark a hot base as
        waste and clear its slot for a rebuild. Returns the abort record."""
        self.abort(task, item, now, binding, reason)
        return dict(task=task, item=item, reason=reason, retained_grasps=sorted(human.attached))

    def abort(self, task, item, now, binding, reason):
        """Atomic failed: return transient claims, keep physical occupancy, re-observe the phase."""
        actor = str(binding.get("actor", "0"))
        self._drop(f"actor:{actor}", "atomic", now, "atomic failed: " + reason)
        observed = None
        it = self.items.get(item)
        if it is not None:
            observed, f = self.observed_rod_phase(item)
            if observed == "on_rack":
                index, err = self.rack_line.nearest(f["rack_coord_m"])
                if it["rack"] is None:
                    it["rack"] = index
                own = f"item:{item}"
                if own not in self.claims.owners(f"rack/{int(it['rack'])}"):
                    try:
                        self._drop(own, "rack", now, "re-observed on another rack position")
                        self._reserve(own, self.rack_line.keys(int(it["rack"])), OCCUPANCY, now, "rack")
                    except ClaimConflict:
                        pass
            elif observed == "discarded" and task == "ParkHeldSkewer":
                from .repair import parkable_rod
                observed = "parked" if parkable_rod(self, item) else "discarded"
            if observed != "on_rack" and it.get("rack") is not None and (
                    task == "PlaceOnRack" or observed not in ("held_loaded", "held_removed")):
                self._drop(f"item:{item}", "rack", now, "rod not on the rack after a failed atomic")
                it["rack"] = None
            it["phase"] = observed
            self.terminal_material(item)
        if task in MATERIAL_TASKS and binding.get("material") and binding["material"] not in self.attached():
            role = dict(PlaceBottomCracker="bottom", PlaceChocolate="chocolate", PlaceTopCracker="top")[task]
            observed = self.note_drop(binding["material"], int(binding["plate"]), role, now,
                                      f"{task} failed: {reason}")["state"]
        self.events.append(dict(kind="atomic_failed", task=task, item=item, t=now, reason=reason,
                                reobserved_phase=observed))

    def observe(self):
        goal = self.goal()
        facts = {("heater_on",)}
        if goal["satisfied"]:
            facts.add(("goal_met",))
        return dict(t=float(self.data.time), tick=round(float(self.data.time) / self.tick_s), goal=goal), facts

    FIXED_TAGS = ("grill_", "discard_tray_", "holder_rail", "_wall_")
    SURFACE_LIMIT_M, FIXED_LIMIT_M = 0.010, 0.005

    def penetration_scan(self, worst: dict) -> list:
        if not hasattr(self, "_item_bodies"):
            self._item_bodies = {self.body(n) for it in self.items.values() if it["side"] in self.sides
                                 for n in (it["skewer"], it["marshmallow"])}
            actor = set()
            for b in range(1, self.model.nbody):
                root = b
                while int(self.model.body_parentid[root]) != 0:
                    root = int(self.model.body_parentid[root])
                rn = self.model.body(root).name or ""
                if rn in ("base", "other__base") or rn.startswith("yam"):
                    actor.add(b)
            self._actor_bodies = actor
        m, out = self.model, []
        for c in self.data.contact[: self.data.ncon]:
            if c.dist >= -0.002:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            mine1, mine2 = b1 in self._item_bodies, b2 in self._item_bodies
            if mine1 == mine2:
                continue
            other_geom, other_body = (c.geom2, b2) if mine1 else (c.geom1, b1)
            if other_body in self._actor_bodies:
                continue
            item_geom = c.geom1 if mine1 else c.geom2
            name = m.geom(other_geom).name or f"geom{other_geom}"
            fixed = any(tag in name for tag in self.FIXED_TAGS)
            limit = self.FIXED_LIMIT_M if fixed else self.SURFACE_LIMIT_M
            pair = f"{m.geom(item_geom).name}|{name}"
            depth = -float(c.dist)
            worst[pair] = max(worst.get(pair, 0.0), depth)
            if depth > limit:
                out.append(dict(pair=pair, depth_m=depth, limit_m=limit, kind="fixed" if fixed else "surface"))
        return out

    def manipulable_items(self):
        """Bodies a Human may grasp (runner hook). Task 2 extends with its turners; food on a turner keeps
        native contact physics (no group attachment)."""
        return [*(it["skewer"] for it in self.items.values()), *(it["marshmallow"] for it in self.items.values()),
                *self.materials]

    def supported_items(self, *args, **kwargs):
        return []

    containers: dict = {}

    def record(self, now):
        goal = self.goal()
        return dict(
            t=round(float(now), 3), fail=self.fail,
            rack={str(k): v for k, v in sorted(self.rack_occupancy().items())},
            thermal=self.heat.record(),
            items={k: dict(phase=it["phase"], stage=self.item_stage(k), dose=round(self.item_dose(k), 3),
                           outcome=self.item_outcome(k), rack=it["rack"],
                           skewer_rel=self.rel(self.pos(it["skewer"])).round(4).tolist())
                   for k, it in self.items.items() if it["phase"] != "supply" or self.item_dose(k) > 0},
            goal=dict(completed=goal["completed"], satisfied=goal["satisfied"],
                      slots={str(s): dict(satisfied=v["satisfied"], checks=v["checks"]) for s, v in
                             goal["slots"].items()}))

    def heat_report(self):
        rows = {}
        for key, it in self.items.items():
            self.terminal_material(key)
            s = self.sessions.state[key]
            j = self.heat_marsh.judge(self.marsh_full(key))
            if s["entry_t"] is None and j["dose"] <= 0:
                continue
            rows[key] = dict(side=it["side"], spare=it["spare"], phase=it["phase"], entry_t=s["entry_t"],
                             exit_t=s["exit_t"], exit_dose=s["exit_dose"], reentries=s["reentries"],
                             latest_exit_t=s["latest_exit_t"], latest_exit_dose=s["latest_exit_dose"],
                             intervals=copy.deepcopy(s["intervals"]), violations=list(s["violations"]),
                             terminal=copy.deepcopy(s["terminal"]),
                             dose_now=j["dose"], stage_now=j["stage"], fallen=j["fallen"], fall_t=j["fall_t"],
                             success_t=j["success_t"], outcome=self.item_outcome(key), failure=it["failure"],
                             plate=it["plate"])
        return dict(items=rows, quantisation=dict(control_tick_s=self.tick_s,
                                                  note="exit dose latched at the first tick measured outside; "
                                                       "error <= one tick of exposure"),
                    thresholds=dict(success_start_s=self.success_s, fall_s=self.fall_s,
                                    source=getattr(self.params, "source", None)),
                    falls=sum(r["fallen"] for r in rows.values()),
                    reheat_policy="intact_underdone" if self.sessions.allow_underdone_reheat else "forbidden",
                    replacements=sum(not self.usable_material(k) for k in rows),
                    material_drops=self.drops.summary(), recovery_policy=self.recovery.describe())
