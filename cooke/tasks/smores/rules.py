"""Observed predicates, bindings and deadline policy for ``smores_base``.

The shared predicate engine evaluates the authored YAML; this adapter never applies symbolic effects nor alters
dose, poses or goal evidence. Extension points for task 2:

* ``binders``: {atomic: method(aid, base, attached, held) -> list of candidate bindings}; add new atomics here.
* ``kind_of(task, info)``: candidate kind for the authored priority (``policy.priority``).
* ``actor_plans(now, aid, commit_s)``: earliest-free per actor for deadline admission (task 2 adds hold time).
* ``extra_facts(facts, attached)``: more observed predicates; ``ground_mapping``: more YAML variables.
* ``resources(task, info)``: claim keys; ``slot_resources`` covers assembly neighbours.

This module also registers the task (``TaskSpec``) with lazy factories, so importing it needs no MuJoCo.
"""

from __future__ import annotations

import math

from cooke.state_engine.core.predicates import parse_pred
from cooke.state_engine.core.schema import AtomicTask, Recipe

from . import deadline_policy as zp
from .common import CapabilityHook, PlateFloorSupport, TaskSpec, register_task
from .predicate_engine import ObservedTaskRules

TASK_ID = "smores_base"
TASK_DIR = "cooke/state_engine/tasks/smores_base"
KIND = dict(RemoveFromRack="urgent_retrieval", PlaceOnRack="finish_held_chain", AssembleSkewer="finish_held_chain",
            DiscardSkewer="finish_held_chain", PlaceTopCracker="ready_top", PlaceChocolate="base_preparation",
            PlaceBottomCracker="base_preparation", TakeLoadedSkewer="take_loaded")
ROLE = dict(PlaceBottomCracker="bottom", PlaceChocolate="chocolate", PlaceTopCracker="top", AssembleSkewer="skewer")
INTERLEAVED_BASE_PROJECTION = "actor_interleaved_edf"


class BindingUnavailable(ValueError):
    pass


def rack_rod_unusable(rt, key):
    """A rod on the rack whose food can no longer make a s'more: fallen, terminal or with a heat violation
    (human_timing.thermal_facts' "unusable"). Reads only: no session mark is written here."""
    if not hasattr(rt, "item_fallen") or not hasattr(rt, "sessions"):
        return False
    session = rt.sessions.state.get(key) or {}
    return bool(rt.item_fallen(key) or session.get("terminal") is not None or session.get("violations"))


class GrillTaskRules(ObservedTaskRules):
    def __init__(self, runtime, actors, spec=None):
        self.runtime, self.actors, self.spec = runtime, actors, spec
        self.model, self.data, self.items = runtime.model, runtime.data, runtime.items
        self.document = runtime.package["atomics"]["atomics"]
        self.tasks = tuple(task for task in self.document
                           if task != "PlaceTopCracker" or getattr(runtime, "top_cracker_enabled", True))
        cfg = runtime.package["runtime"]
        self.durations, self.admission_s, self.policy_cfg = cfg["durations"], cfg["admission_s"], cfg["policy"]
        self.recipe = Recipe(runtime.task_id, tasks={}, goal=[("goal_met",)])
        self.selection_trace = {}
        self.binding_diagnostics = {}
        self.binding_trace = {}
        self.backoff_s = float(self.policy_cfg.get("failure_backoff_s", 0.0) or 0.0)
        self.blocked = {}
        self.capabilities = CapabilityHook(dict(human=dict(allow=["*"])), self.tasks)
        self.binders = dict(TakeLoadedSkewer=self.bind_take, PlaceOnRack=self.bind_rack,
                            RemoveFromRack=self.bind_remove, DiscardSkewer=self.bind_discard,
                            PlaceBottomCracker=self.bind_assembly, PlaceChocolate=self.bind_assembly,
                            PlaceTopCracker=self.bind_assembly, AssembleSkewer=self.bind_assembly)

    @staticmethod
    def person_half(scene):
        return scene.actor_label

    @staticmethod
    def loading_resources(task, half, loading_halves):
        return set()

    @staticmethod
    def manipulated_items(info):
        return {str(info["item"])} | ({info["material"]} if info.get("material") else set())

    @staticmethod
    def plan_details(scene, info, task=None, phases=()):
        return dict(binding=info["item"], plate=info.get("plate"), rack=info.get("rack"),
                    material=info.get("material"), feasibility="observed YAML predicates and shared claims")

    def actor(self, aid):
        return next(a for a in self.actors if str(a["id"]) == str(aid))

    def actor_kind(self, aid):
        return self.actor(aid).get("kind", "human")

    def holding(self, aid):
        attached = set(self.actor(aid)["human"].attached)
        return next((key for key, it in self.items.items() if it["skewer"] in attached), None)

    def duration(self, aid, task):
        samples = self.actor(aid).get("observed", {}).get(task, ())
        return sum(samples) / len(samples) if samples else float(self.durations[task])

    def admission(self, aid, task):
        """Conservative chain estimate: max(observed mean, configured admission value)."""
        samples = self.actor(aid).get("observed", {}).get(task, ())
        mean = sum(samples) / len(samples) if samples else 0.0
        return max(mean, float(self.admission_s.get(task, self.durations.get(task, 0.0))))

    def resources(self, task, info, half=None):
        rt = self.runtime
        out = set(self.manipulated_items(info))
        out.add("actor-motion/" + str(info["actor"]))
        out.add("human-motion-side/" + str(info["actor"]))
        if info.get("rack") is not None:
            out.update(rt.rack_line.keys(int(info["rack"])))
            out.update(self.motion_corridors(str(info["actor"]), rt.rack_line.position(int(info["rack"])).coord))
            out.add("rack-corridor")
        if info.get("plate") is not None:
            out.update(self.slot_resources(int(info["plate"])))
        if info.get("material"):
            out.add("material/" + info["material"])
        if task == "DiscardSkewer":
            out.add("discard-tray")
        if task in ("TakeLoadedSkewer", "PlaceOnRack") and not self.ready_bases():
            out.add("unprepared-heating-chain")
        return sorted(out)

    def motion_corridors(self, aid, coord):
        """v3 rule restored (H+H: actor 1 reached rack 1 beside actor 0, bodies 20 mm deep): rack work on
        the partner's half of the rack (split at the Grill centre) needs both actors' motion corridors, so it runs
        only while the partner has no atomic in progress."""
        split = float(self.runtime.resolved["grill"]["center_xy_m"][self.runtime.rack_line.axis])
        side = self.actor(aid).get("side", "human")
        mine = (coord <= split) if side == "human" else (coord >= split)
        return set() if mine else {"human-motion-side/0", "human-motion-side/1"}

    def slot_resources(self, plate):
        rt = self.runtime
        out = {f"assembly/{plate}"}
        a = rt.assembly_slots[plate]["mount_xyz_m"]
        for other, slot in rt.assembly_slots.items():
            if other == plate:
                continue
            b = slot["mount_xyz_m"]
            if (float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2 < 0.16 ** 2:
                out.add("assembly-edge/" + "-".join(map(str, sorted((plate, other)))))
        return out

    def persistent_resources(self, executor):
        item = self.holding(executor.scene.actor_label)
        out = {item} if item else set()
        if item and self.runtime.rack_eligible(item) and not self.ready_bases():
            out.add("unprepared-heating-chain")
        return out

    def ready_bases(self):
        rt = self.runtime
        return [slot for slot, entry in rt.sandwiches.items() if entry["skewer"] is None
                and all(rt.sandwich_facts(slot)["checks"].get(k, False) for k in self.base_roles())]

    def base_roles(self):
        """Layers of a receiving base (the chocolate layer is optional by runtime.yaml process.chocolate)."""
        return ("bottom", "chocolate") if getattr(self.runtime, "chocolate_enabled", True) else ("bottom",)

    def pending_chains(self):
        return sum(it["phase"] in ("taking", "held_loaded", "on_rack", "removing", "held_removed")
                   and self.runtime.usable_material(k) for k, it in self.items.items())

    def active_valid(self):
        rt = self.runtime
        return sum(it["phase"] not in ("supply", "discarded") and rt.usable_material(k) and not self.stranded_rod(k)
                   for k, it in self.items.items())

    def stranded_rod(self, key):
        """A rod let go where its recovery lift was refused (smores.repair release in place, lift_refused_poses) and
        unmoved since (the same 1 cm test): RecoverReleasedSkewer leaves it until it moves, so nobody can take it on
        and it is not work in progress. An H-H pair-qwen run (seed 2, 91.5-222 s): R01's lift was refused by the
        worktop and it was let go in place; still counted here, it kept TakeLoadedSkewer refused ("enough valid
        skewers already in progress") for both persons with empty hands, a ready base and raw rods on both stands.
        Not counted, a fresh rod may be started. Once it moves it counts again. lift_refused_poses is empty in a
        normal episode, so the count is unchanged there."""
        refused = (getattr(self.runtime, "lift_refused_poses", None) or {}).get(key)
        if refused is None:
            return False
        rt, rod = self.runtime, self.items[key]["skewer"]
        if rod in rt.attached():
            return False
        return math.dist(rt.pos(rod)[:3], refused[:3]) < .01

    def bind_take(self, aid, base, attached, held):
        rt = self.runtime
        if attached:
            raise BindingUnavailable("hands hold an object")
        if self.active_valid() >= rt.N:
            raise BindingUnavailable("enough valid skewers already in progress")
        if not any(r.index in self.rack_place_reach(aid) and rt.rack_free(r.index, attached)
                   for r in rt.rack_line.positions):
            raise BindingUnavailable("no free rack position")
        side = self.actor(aid).get("side", "human")
        order = sorted(self.items.items(), key=lambda kv: (kv[1]["spare"], kv[1]["k"]))
        return [dict(base, item=key) for key, it in order if it["phase"] == "supply" and it["side"] == side]

    def rack_reach(self, aid):
        """Rack positions this actor can physically place on or retrieve from (runtime.yaml rack.reach_by_side)."""
        reach = self.runtime.rack_cfg.get("reach_by_side") or {}
        side = self.actor(aid).get("side", "human")
        return set(reach.get(side, [p.index for p in self.runtime.rack_line.positions]))

    def rack_place_reach(self, aid):
        """Rack positions this actor places a skewer on (runtime.yaml rack.place_by_side; default: its reach).

        Human actors only (the H+R Robot is an external policy). Retrieval keeps rack_reach. A side with no
        placement positions never starts a heating chain itself."""
        place = self.runtime.rack_cfg.get("place_by_side") or {}
        side = self.actor(aid).get("side", "human")
        if side in place and self.actor_kind(aid) == "human":
            return set(place[side])
        return self.rack_reach(aid)

    def bind_rack(self, aid, base, attached, held):
        rt = self.runtime
        if (held is None or self.items[held]["phase"] not in ("held_loaded", "held_removed")
                or not rt.rack_eligible(held)):
            raise BindingUnavailable("no held fresh or intact underdone skewer eligible for heating")
        if len(rt.rack_occupancy()) >= rt.K:
            raise BindingUnavailable("rack capacity K reached")
        order = sorted(rt.rack_line.positions, key=lambda p: p.index, reverse=self.actor(aid).get("side") == "robot")
        return [dict(base, item=held, rack=p.index) for p in order
                if p.index in self.rack_place_reach(aid) and rt.rack_free(p.index, attached)]

    def bind_remove(self, aid, base, attached, held):
        rt = self.runtime
        if attached:
            raise BindingUnavailable("hands hold an object")
        out = []
        rack = [(k, it) for k, it in self.items.items() if it["phase"] == "on_rack"]
        for key, it in sorted(rack, key=lambda kv: (-rt.item_dose(kv[0]), kv[0])):
            if it["rack"] in self.rack_reach(aid):
                out.append(dict(base, item=key, rack=it["rack"]))
        unusable = {row["item"] for row in out if rack_rod_unusable(rt, row["item"])}
        if unusable and len(unusable) < len(out):
            out = [row for row in out if row["item"] not in unusable]
        return out

    def bind_discard(self, aid, base, attached, held):
        if held is not None and self.runtime.failed_or_underdone(held):
            return [dict(base, item=held)]
        return []

    def bind_assembly(self, aid, base, attached, held):
        rt, task = self.runtime, base["task"]
        wanted = ROLE[task]
        if wanted == "top" and not getattr(rt, "top_cracker_enabled", True):
            raise BindingUnavailable("top cracker is not part of the selected recipe")
        held_material = None
        if task == "AssembleSkewer":
            if held is None or self.items[held]["phase"] != "held_removed" or not rt.roast_ok(held):
                raise BindingUnavailable("no held retrieved skewer with a successful heat exit")
            if held in (getattr(rt, "parked_payloads", None) or {}):
                raise BindingUnavailable("held rod is still on its parked support; recover it (lift it off) first")
        elif attached:
            kind = "chocolate" if task == "PlaceChocolate" else "cracker"
            held_material = next(iter(attached)) if len(attached) == 1 else None
            if held_material not in rt.materials or rt.materials[held_material]["kind"] != kind:
                raise BindingUnavailable("hands hold an incompatible object")
        out = []
        demand = self.preparation_state()
        diagnostic = self.binding_diagnostics.setdefault((str(aid), task), dict(excluded=[]))
        diagnostic["preparation"] = demand

        def exclude(slot, reason):
            diagnostic["excluded"].append(dict(slot=slot, reason=reason))

        for slot in sorted(rt.sandwiches):
            entry = rt.sandwiches[slot]
            owners = rt.claims.owners(f"assembly/{slot}")
            if owners - {f"actor:{aid}"}:
                exclude(slot, "assembly claimed by another actor")
                continue
            if entry[wanted] is not None:
                exclude(slot, "requested layer already present")
                continue
            if wanted == "bottom":
                if demand["bases_committed"] >= rt.N:
                    exclude(slot, "remaining base goal already covered by physical or in-flight bases")
                    continue
                per_base = 1 + bool(getattr(rt, "top_cracker_enabled", True))
                if demand["remaining_unclaimed_crackers"] + bool(held_material) < demand["tops_needed"] + per_base:
                    exclude(slot, "remaining crackers needed for uncovered tops")
                    continue
            if wanted == "chocolate" and (entry["bottom"] is None or "chocolate" not in self.base_roles()):
                exclude(slot, "bottom prerequisite absent or chocolate disabled")
                continue
            if wanted == "chocolate" and demand["chocolates_committed"] >= rt.N:
                exclude(slot, "remaining chocolate goal already covered by physical or in-flight layers")
                continue
            if wanted == "skewer" and entry[self.base_roles()[-1]] is None:
                exclude(slot, "receiving base prerequisite absent")
                continue
            if wanted == "top" and entry["skewer"] is None:
                exclude(slot, "assembled skewer prerequisite absent")
                continue
            info = dict(base, item=held if wanted == "skewer" else f"s{slot:02d}", plate=slot)
            if wanted != "skewer":
                kind = "chocolate" if wanted == "chocolate" else "cracker"
                name = held_material or rt.material_name(kind, side=self.actor(aid).get("side", "human"),
                    attached=attached, human_proxy=self.actor(aid).get("kind") == "human")
                if name is None:
                    exclude(slot, "no accessible unclaimed material of required kind")
                    continue
                info["material"] = name
                if held_material:
                    info["resume_held"] = True
            out.append(info)
        return out

    def preparation_state(self):
        """Count physical identities and live bindings once, including the other actor.

        This bounds useful quantities only; predicates, space/support, claims and
        deadline admission still decide whether any returned binding is safe.
        An externally held cracker has unknown role and conservatively covers a
        potential new base until its actual placement is observed.
        """
        rt = self.runtime
        goal = rt.goal()
        physical = list(goal["slots"].values())
        entries, unusable = [], []
        for facts in physical:
            entry, checks = facts["observed_binding"], facts["checks"]
            if not entry.get("bottom"):
                continue
            rod = entry.get("skewer")
            valid_layers = all(checks.get(check, False) for role, check in
                               (("bottom", "bottom"), ("chocolate", "chocolate"), ("skewer", "marsh"), ("top", "top"))
                               if entry.get(role))
            if valid_layers and (not rod or not rt.failed_or_underdone(rod)):
                entries.append(entry)
            else:
                unusable.append(entry["bottom"])
        bottoms = {e["bottom"] for e in entries if e.get("bottom")}
        chocolates = {e["chocolate"] for e in entries if e.get("chocolate")}
        covered = {e["bottom"] for e in entries if e.get("bottom") and e.get("top")}
        in_flight = []
        for actor in self.actors:
            cur = actor.get("current") or {}
            info = cur.get("binding", cur.get("info", {}))
            material = info.get("material")
            if not material:
                continue
            task = cur.get("task")
            in_flight.append(dict(actor=str(actor["id"]), task=task, material=material))
            if task == "PlaceBottomCracker":
                bottoms.add(material)
            elif task == "PlaceChocolate":
                chocolates.add(material)
            elif task == "PlaceTopCracker":
                entry = rt.sandwiches.get(info.get("plate"), {})
                if entry.get("bottom"):
                    covered.add(entry["bottom"])
        external = {n for n in getattr(rt, "external_held", ()) if n in rt.materials
                    and rt.materials[n]["kind"] == "cracker" and n not in rt.material_used}
        free = [n for n, v in rt.materials.items() if v["kind"] == "cracker"
                and n not in external and rt.material_accessible(n)]
        held = set(rt.attached()) | external
        remaining = [n for n, v in rt.materials.items() if v["kind"] == "cracker"
                     and n not in rt.material_used and n not in held and not rt.claims.owners("material/" + n)
                     and (rt.material_in_supply(n) or rt.material_recovery_state(n, held)[0] == "repick")]
        return dict(target=rt.N, bases_committed=len(bottoms | external),
                    chocolates_committed=len(chocolates),
                    tops_needed=len((bottoms | external) - covered) if getattr(rt, "top_cracker_enabled", True) else 0,
                    free_crackers=len(free), remaining_unclaimed_crackers=len(remaining), in_flight=in_flight,
                    completed=goal["completed"], usable_physical_bases=len({e["bottom"] for e in entries}),
                    unusable_physical_bases=sorted(set(unusable)),
                    external_held_possible_bases=sorted(external - bottoms),
                    prepared=sum(e["bottom"] is not None and e["skewer"] is None
                                 for e in rt.sandwiches.values()), pending_chains=self.pending_chains())

    def binding(self, aid, task, *, reserved=(), occupied=(), item=None, snapshot=None):
        """First natively admitted authored binding, or the explicit target.

        A rejected first target must not hide later targets of the same atomic.
        Retain recovery diagnostics alongside the common native admission trace.
        """
        aid = str(aid)
        diagnostic = self.binding_diagnostics[(aid, task)] = dict(
            actor=aid, task=task, t=float(self.data.time), requested_item=item,
            occupied=sorted(occupied), reserved=sorted(reserved),
            excluded=[], offered=0, selected=None, candidates=[])
        self.binding_trace.setdefault(aid, {})[task] = diagnostic

        def reject(row, reason):
            row["reason"] = reason
            diagnostic["excluded"].append(dict(item=row["binding"]["item"], reason=reason,
                                               conflicts=row.get("conflicts", [])))

        ok, why = self.capabilities.allowed(self.actor_kind(aid), task)
        if not ok:
            diagnostic["reason"] = why
            raise BindingUnavailable(why)
        if task not in self.binders:
            raise BindingUnavailable(f"unknown atomic {task}")
        attached = set(self.actor(aid)["human"].attached)
        held = self.holding(aid)
        base = dict(actor=aid, side=self.actor(aid).get("side", "human"), task=task)
        now = float(self.data.time)
        try:
            candidates = self.binders[task](aid, base, attached, held)
        except BindingUnavailable as exc:
            diagnostic["reason"] = str(exc)
            raise
        diagnostic["offered"] = len(candidates)
        order = getattr(self, "candidate_order", None)
        if order is not None and item is None:
            candidates = list(order(aid, task, list(candidates)))
        snapshot = snapshot or self.snapshot()
        diagnostic["snapshot_id"] = snapshot.snapshot_id
        for info in candidates:
            row = dict(binding=dict(info), admitted=False)
            diagnostic["candidates"].append(row)
            if item is not None and info["item"] != item:
                reject(row, "different explicit target")
                continue
            if self.blocked.get((aid, task, str(info.get("plate") or info["item"])), -1.0) > now:
                reject(row, "recoverable-failure backoff")
                continue
            row["resources"] = self.resources(task, info)
            row["conflicts"] = sorted(set(row["resources"]) & set(occupied))
            if info["item"] in reserved or row["conflicts"]:
                reject(row, "reserved target" if info["item"] in reserved else "occupied resources")
                continue
            if info["item"] in self.items:
                it = self.items[info["item"]]
                info.update(skewer=it["skewer"], marshmallow=it["marshmallow"])
            result = self.start_evaluation(task, info, snapshot, occupied=occupied)
            row.update(admitted=result.satisfied is True, reason=result.reason)
            if result.satisfied is not True:
                reject(row, result.reason)
                continue
            diagnostic["selected"] = dict(info)
            return info
        diagnostic["reason"] = "no natively admitted target for " + task
        reasons = sorted({row["reason"] for row in diagnostic["excluded"]})
        raise BindingUnavailable(diagnostic["reason"] + (": " + "; ".join(reasons) if reasons else ""))

    def binding_for_current(self, actor):
        current = actor["current"]
        return dict(current.get("binding", current.get("info", {})), actor=str(actor["id"]),
                    task=current["task"], item=current["item"])

    def extra_facts(self, facts, attached):
        """Task 2 hook: add more observed predicates."""

    def observe(self):
        rt = self.runtime
        observed, facts = rt.observe()
        facts = set(facts)
        attached = rt.attached()
        item_facts = {}
        for a in self.actors:
            if not a["human"].attached:
                facts.add(("hand_free", str(a["id"])))
        for key, it in self.items.items():
            s, m = it["skewer"], it["marshmallow"]
            f = item_facts[key] = rt.facts(key, attached)
            if f["mounted"]:
                facts.add(("mounted", m, s))
            holder = rt.resolved["sides"][it["side"]]["holder"]
            if not f["out_of_holder"] and it["phase"] == "supply" and abs(f["skewer_rel"][2]) < float(
                    holder["rail_height_m"]) + 0.02:
                facts.add(("in_holder", s))
            for a in self.actors:
                if it["side"] == a.get("side", "human"):
                    facts.add(("own_supply", str(a["id"]), s))
                if s in a["human"].attached:
                    facts.add(("held", str(a["id"]), s))
            if f["out_of_holder"]:
                facts.add(("out_of_holder", s))
            if s not in attached and m not in attached:
                facts.add(("released", s))
            if not rt.heat_started(key):
                facts.add(("not_heat_started", m))
            if rt.rack_eligible(key):
                facts.add(("rack_eligible", m))
            if f["on_rack_geometry"] and not f["skewer_held"] and it["rack"] is not None:
                facts.add(("on_rack", s, str(it["rack"])))
            if f["off_rack"]:
                facts.add(("off_rack", s))
            if not f["heated"] or f["fallen"]:
                facts.add(("removed_from_heat", s))
            if not f["heated"] and not f["fallen"]:
                facts.add(("outside_heat", m))
            if rt.roast_ok(key):
                facts.add(("roast_ok_at_exit", m))
            if rt.failed_or_underdone(key):
                facts.add(("failed_or_underdone", s))
            if f["in_discard"] and not f["skewer_held"]:
                facts.add(("discarded", s))
        for p in rt.rack_line.positions:
            if rt.rack_free(p.index, attached):
                facts.add(("rack_free", str(p.index)))
        slot_facts = {}
        for slot, entry in rt.sandwiches.items():
            f = slot_facts[slot] = rt.sandwich_facts(slot, attached)
            if all(v is None for v in entry.values()):
                facts.add(("assembly_empty", str(slot)))
            bottom, chocolate, rod, top = (entry[k] for k in ("bottom", "chocolate", "skewer", "top"))
            checks = f["checks"]
            if bottom and checks.get("bottom"):
                facts.add(("bottom_supported", bottom, str(slot)))
            if chocolate and checks.get("chocolate"):
                facts.add(("chocolate_on_bottom", chocolate, bottom))
            if rod and checks.get("marsh"):
                facts.add(("marsh_on_chocolate", self.items[rod]["marshmallow"], chocolate))
            if top and checks.get("top"):
                facts.add(("top_on_marsh", top, self.items[rod]["marshmallow"]))
        for name in rt.materials:
            if name not in attached:
                facts.add(("released", name))
            if rt.material_accessible(name, attached):
                facts.add(("exposed_material", name))
            for a in self.actors:
                if name in a["human"].attached:
                    facts.add(("held", str(a["id"]), name))
        for a in self.actors:
            cur = a["current"]
            if cur is None or cur["task"] not in ROLE:
                continue
            info = self.binding_for_current(a)
            ok, _ = rt.satisfied(cur["task"], cur["item"], attached, info)
            if not ok:
                continue
            slot, task = int(info["plate"]), cur["task"]
            entry = rt.sandwiches[slot]
            if task == "PlaceBottomCracker":
                facts.add(("bottom_supported", info["material"], str(slot)))
            elif task == "PlaceChocolate":
                facts.add(("chocolate_on_bottom", info["material"], entry["bottom"]))
            elif task == "AssembleSkewer":
                facts.add(("marsh_on_chocolate", self.items[cur["item"]]["marshmallow"], entry["chocolate"]))
            else:
                facts.add(("top_on_marsh", info["material"], self.items[entry["skewer"]]["marshmallow"]))
        self.extra_facts(facts, attached)
        observed.update(facts=frozenset(facts), item_facts=item_facts, slot_facts=slot_facts)
        return observed, facts

    def ground_mapping(self, aid, task, info):
        rt, slot = self.runtime, info.get("plate")
        entry = rt.sandwiches[int(slot)] if slot is not None else {}
        rod = info["item"] if info["item"] in self.items else entry.get("skewer")
        it = self.items.get(rod, {})
        mapping = dict(a=str(aid), s=it.get("skewer", "none"), m=it.get("marshmallow", "none"),
                       r=str(info.get("rack")), p=str(slot), c=entry.get("bottom") or "none",
                       h=entry.get("chocolate") or "none", t=entry.get("top") or "none")
        if task == "PlaceBottomCracker":
            mapping["c"] = info["material"]
        elif task == "PlaceChocolate":
            mapping["h"] = info["material"]
        elif task == "PlaceTopCracker":
            mapping["t"] = info["material"]
        return mapping

    def ground_task(self, aid, task, info, state):
        mapping = self.ground_mapping(aid, task, info)

        def ground(text):
            pred = parse_pred(text)
            return (pred[0], *(mapping.get(arg, arg) for arg in pred[1:]))

        spec = self.document[task]
        pre = [ground(p) for p in spec["pre"]]
        if info.get("resume_held"):
            pre = [p for p in pre if p[0] not in ("hand_free", "exposed_material")]
            pre.append(("held", str(aid), info["material"]))
        return AtomicTask(id=f"{aid}:{task}", skill=task, possible_agents=[str(aid)], pre=pre,
                          success=[ground(p) for p in spec["success"]], resources=self.resources(task, info),
                          duration=self.duration(aid, task), params=dict(info))

    def recipe_view(self, profile, state, items, plans, skill_priority=(), task_times=None):
        tasks = {}
        for aid, bindings in plans.items():
            for task, info in bindings.items():
                atomic = self.ground_task(aid, task, info, state)
                tasks[atomic.id] = atomic
        return Recipe(self.runtime.task_id, tasks=tasks, goal=[("goal_met",)]), set(state["facts"])

    def kind_of(self, task, info):
        return KIND.get(task, "take_loaded")

    def heated_items(self, now):
        rt, out = self.runtime, []
        for key, it in self.items.items():
            if it["phase"] not in ("on_rack", "removing") or rt.item_fallen(key):
                continue
            rate = rt.item_rate(key) if rt.item_rate(key) > 0 else (1.0 if it["phase"] == "on_rack" else 0.0)
            assigned, exit_s = None, None
            for a in self.actors:
                cur = a["current"]
                if cur is not None and cur["task"] == "RemoveFromRack" and cur["item"] == key:
                    assigned = str(a["id"])
                    exit_s = max(now, float(cur["start"]) + self.admission(assigned, "RemoveExit"))
            reach = tuple(sorted(str(a["id"]) for a in self.actors if it["rack"] in self.rack_reach(str(a["id"]))))
            out.append(zp.HeatedItem(key, rt.item_dose(key), rate, assigned, exit_s, retrievers=reach))
        return out

    def actor_plans(self, now, aid=None, commit_s=0.0):
        plans = []
        for a in self.actors:
            other = str(a["id"])
            cur = a["current"]
            free = now
            if cur is not None:
                free = max(now, float(cur["start"]) + self.admission(other, cur["task"]))
            held = self.holding(other)
            if held is not None:
                phase = self.items[held]["phase"]
                free += self.admission(other, "PlaceOnRack" if (phase in ("taking", "held_loaded")
                                       or self.runtime.recoverable_underdone(held)) else
                                       "AssembleSkewer" if self.runtime.roast_ok(held) else "DiscardSkewer")
            ok, _ = self.capabilities.allowed(self.actor_kind(other), "RemoveFromRack")
            plans.append(zp.ActorPlan(other, free, ok and not a.get("paused", False)))
        return plans

    def project(self, now, aid, commit_s, new_item=None):
        actors = self.actor_plans(now)
        remove_exit = {p.actor: self.admission(p.actor, "RemoveExit") for p in actors}
        after = {p.actor: self.admission(p.actor, "AssembleSkewer") for p in actors}
        entry = None
        if new_item is not None:
            entry = now + self.admission(aid, "TakeLoadedSkewer") if new_item == "take" else now
            new_item = zp.HeatedItem("new", 0.0, 1.0, retrievers=(str(aid),))
        return zp.admit(now, str(aid), commit_s, self.heated_items(now), actors, fall_s=self.runtime.fall_s,
                        remove_exit_s=remove_exit, after_remove_s=after,
                        margin_s=float(self.policy_cfg["retrieval_margin_s"]), new_item=new_item,
                        new_item_entry_s=entry)

    def base_steps(self, slot):
        """Authored receiving-base chain still needed at this observed slot (task 2 extends it)."""
        entry = self.runtime.sandwiches[slot]
        checks = self.runtime.sandwich_facts(slot)["checks"]
        if any(entry[role] is not None and not checks.get(role, False) for role in self.base_roles()):
            return None
        return [task for role, task in (("bottom", "PlaceBottomCracker"), ("chocolate", "PlaceChocolate"))
                if role in self.base_roles() and entry[role] is None]

    def receiving_projection(self, now, aid, commit_s, new_item=None, preparing=None):
        """Conservative witness: this actor prepares the missing bases, then retrieves.

        Only unclaimed slots are counted. No hypothetical peer work, role assignment or optimal schedule is
        assumed. Existing claims, rack reach and capacity remain enforced by normal bindings. Preparation is
        included in the same EDF admission as retrieval, so unrelated work cannot consume its reserved slack.
        """
        if self.policy_cfg.get("base_projection") == INTERLEAVED_BASE_PROJECTION:
            return self.interleaved_receiving_projection(now, aid, commit_s, new_item, preparing)
        if new_item is None and not self.heated_items(now):
            return self.project(now, aid, commit_s)
        need = self.pending_chains() + int(new_item is not None)
        ready = set(self.ready_bases())
        missing = max(0, need - len(ready))
        if not missing:
            return self.project(now, aid, commit_s, new_item)
        tails = self.receiving_tails(aid, preparing, ready)
        selected = tails[:missing]
        if len(selected) < missing:
            return zp.Projection(False, [], "no unclaimed receiving-base preparation witness")
        prep_s = sum(row[0] for row in selected)
        free_at = next((p.free_at for p in self.actor_plans(now) if p.actor == str(aid)), now)
        ready_at = max(now, free_at) + commit_s + prep_s
        due = [zp.deadline(now, h.dose, h.rate, self.runtime.fall_s) for h in self.heated_items(now)]
        if new_item is not None:
            due.append(now + (self.admission(aid, "TakeLoadedSkewer") if new_item == "take" else 0)
                       + self.runtime.fall_s)
        rows = [dict(receiving_slot=s, preparation_s=d, steps=steps, all_bases_ready_s=ready_at)
                for d, s, steps in selected]
        if due and ready_at + self.admission(aid, "RemoveExit") + float(self.policy_cfg["retrieval_margin_s"]) > min(due):
            return zp.Projection(False, rows, "receiving base misses retrieval deadline")
        result = self.project(now, aid, commit_s + prep_s, new_item)
        result.rows = rows + result.rows
        return result

    def receiving_tails(self, aid, preparing, ready):
        """This actor's own preparation of each unclaimed, not yet ready slot, in authored slot order."""
        tails = []
        for slot, entry in sorted(self.runtime.sandwiches.items()):
            if slot in ready or entry["skewer"] is not None:
                continue
            if self.runtime.claims.owners(f"assembly/{slot}") - {f"actor:{aid}"}:
                continue
            steps = self.base_steps(slot)
            if steps is None:
                continue
            if preparing and preparing.get("plate") == slot and preparing["task"] in steps:
                steps = list(steps)
                steps.remove(preparing["task"])
            if self.base_preparation_accessible(aid, slot, steps):
                tails.append((sum(self.admission(aid, t) for t in steps), slot, steps))
        return tails

    def peer_finishing_bases(self, now, aid, ready):
        """Slots whose only missing layer is another actor's running atomic: ready when that atomic ends.

        That running commitment is observed, not hypothetical peer work; no further peer task is assumed."""
        free = {p.actor: p.free_at for p in self.actor_plans(now)}
        out = []
        for a in self.actors:
            other, cur = str(a["id"]), a.get("current")
            if other == str(aid) or cur is None or cur["task"] not in ("PlaceBottomCracker", "PlaceChocolate"):
                continue
            slot = (cur.get("binding") or {}).get("plate")
            if slot is None or int(slot) in ready or self.runtime.sandwiches[int(slot)]["skewer"] is not None:
                continue
            if self.base_steps(int(slot)) == [cur["task"]]:
                out.append((max(now, free.get(other, now)), int(slot), other))
        return sorted(out)

    def interleaved_receiving_projection(self, now, aid, commit_s, new_item=None, preparing=None):
        """policy.base_projection = actor_interleaved_edf (load the heater early, prepare bases
        while marshmallows toast).

        A concrete serial witness instead of 'all bases before every retrieval': in earliest-deadline order each
        chain gets one receiving base (a ready one, a slot a peer's running atomic completes, else this actor
        prepares the next unclaimed slot on its own clock), then the earliest-free able actor retrieves it no
        earlier than that base and the configured retrieval dose, then assembles. Admitted only if every heated
        or pending chain keeps ``retrieval_margin_s`` between projected exit and fall deadline. No hypothetical peer
        work, role assignment or schedule search; claims, rack reach and capacity stay with the bindings.
        """
        rt, aid = self.runtime, str(aid)
        fall, margin = rt.fall_s, float(self.policy_cfg["retrieval_margin_s"])
        ready_dose = float(self.policy_cfg["retrieve_from_dose_s"])
        plans = self.actor_plans(now)
        own_free = next((p.free_at for p in plans if p.actor == aid), now)
        clock = {p.actor: p.free_at for p in plans}
        clock[aid] = max(now, own_free) + commit_s
        able_pool = {p.actor for p in plans if p.can_retrieve}
        remove_exit = {p.actor: self.admission(p.actor, "RemoveExit") for p in plans}
        after = {p.actor: self.admission(p.actor, "AssembleSkewer") for p in plans}
        ready_set = set(self.ready_bases())
        ready = len(ready_set)
        peer = self.peer_finishing_bases(now, aid, ready_set)
        tails = self.receiving_tails(aid, preparing, ready_set | {row[1] for row in peer})
        rows = []

        def base_for(label):
            nonlocal ready
            if ready > 0:
                ready -= 1
                return now
            if peer:
                at, slot, other = peer.pop(0)
                rows.append(dict(receiving_slot=slot, completed_by=other, base_ready_s=at, for_item=label))
                return at
            if not tails:
                return None
            seconds, slot, steps = tails.pop(0)
            clock[aid] += seconds
            rows.append(dict(receiving_slot=slot, preparation_s=seconds, steps=steps, base_ready_s=clock[aid],
                             for_item=label))
            return clock[aid]

        heated = {h.item: h for h in self.heated_items(now)}
        for key, it in sorted(self.items.items()):
            out_of_heat = it["phase"] == "held_removed" or (key in heated and heated[key].rate <= 0)
            if out_of_heat and rt.usable_material(key) and base_for(key) is None:
                return zp.Projection(False, rows, "no unclaimed receiving-base preparation witness")
        items, ready_at = [], {}
        for h in heated.values():
            if h.rate > 0:
                items.append(h)
                ready_at[h.item] = now + max(0.0, ready_dose - h.dose) / h.rate
        for key, it in sorted(self.items.items()):
            if it["phase"] in ("taking", "held_loaded") and rt.usable_material(key) and key not in heated:
                holder = next((str(a["id"]) for a in self.actors if self.holding(str(a["id"])) == key), None)
                items.append(zp.HeatedItem(key, 0.0, 1.0))
                ready_at[key] = max(now, clock.get(holder, now)) + ready_dose
        if new_item is not None:
            entry = now + (self.admission(aid, "TakeLoadedSkewer") if new_item == "take" else 0.0)
            items.append(zp.HeatedItem("new", -(entry - now), 1.0, retrievers=(aid,)))
            ready_at["new"] = entry + ready_dose
        if not items:
            return zp.Projection(True, rows, "")
        ok = True
        for h in sorted(items, key=lambda i: (zp.deadline(now, i.dose, i.rate, fall), i.item)):
            due = zp.deadline(now, h.dose, h.rate, fall)
            base_at = base_for(h.item)
            if base_at is None:
                rows.append(dict(item=h.item, deadline_s=due, retriever=None, projected_exit_s=None, slack_s=None))
                return zp.Projection(False, rows, "no unclaimed receiving-base preparation witness")
            if h.assigned is not None and h.assigned_exit_s is not None:
                who, exit_s = h.assigned, float(h.assigned_exit_s)
            else:
                able = [a for a in sorted(able_pool) if h.retrievers is None or a in h.retrievers]
                if not able:
                    rows.append(dict(item=h.item, deadline_s=due, retriever=None, projected_exit_s=None, slack_s=None))
                    ok = False
                    continue
                start = {a: max(clock[a], base_at, ready_at[h.item]) for a in able}
                who = min(able, key=lambda a: (start[a] + remove_exit[a], a))
                exit_s = start[who] + remove_exit[who]
                clock[who] = exit_s + after[who]
            slack = due - exit_s
            rows.append(dict(item=h.item, deadline_s=due, retriever=who, base_ready_s=base_at,
                             projected_exit_s=exit_s, slack_s=slack))
            if slack < margin:
                ok = False
        return zp.Projection(ok, rows, "" if ok else "retrieval margin violated")

    def base_preparation_accessible(self, aid, slot, steps):
        return all(self.capabilities.allowed(self.actor_kind(aid), t)[0] for t in steps)

    def rank_candidates(self, recipe, aid, executable, state):
        """Pure policy query, also used to check a free peer without scheduling it."""
        now, rt = state["t"], self.runtime
        priority = tuple(self.policy_cfg["priority"])
        ranked, held, deferred_retrievals, admissions, retrievals = [], [], [], [], []
        projection_now = zp.project(now, self.heated_items(now), self.actor_plans(now), fall_s=rt.fall_s,
                                    remove_exit_s={str(a["id"]): self.admission(str(a["id"]), "RemoveExit")
                                                   for a in self.actors},
                                    after_remove_s={str(a["id"]): self.admission(str(a["id"]), "AssembleSkewer")
                                                    for a in self.actors},
                                    margin_s=float(self.policy_cfg["retrieval_margin_s"]))
        for tid in executable:
            atomic = recipe.task(tid)
            task, info = atomic.skill, atomic.params
            kind = self.kind_of(task, info)
            if task == "RemoveFromRack":
                key = info["item"]
                dose = rt.item_dose(key)
                fallen = rt.item_fallen(key)
                if not fallen and dose < float(self.policy_cfg["retrieve_from_dose_s"]):
                    continue
                item = next((h for h in self.heated_items(now) if h.item == key), None)
                due_now = item is not None and zp.urgent(
                    now, item, now, self.admission(aid, "RemoveExit"), fall_s=rt.fall_s,
                    margin_s=float(self.policy_cfg["retrieval_margin_s"]),
                    slack_s=float(self.policy_cfg.get("retrieval_decision_slack_s", 2.0)))
                ready = bool(self.ready_bases())
                retrievals.append(dict(item=key, dose_s=dose, urgent=due_now, ready_base=ready,
                                       fallen=fallen, tid=tid))
                if not fallen and not ready and not due_now:
                    held.append(dict(task=task, item=key, reason="no ready base; deadline not yet urgent"))
                    continue
                row = (zp.rank(kind, priority), zp.deadline(now, dose, max(rt.item_rate(key), 1.0), rt.fall_s), key, tid)
                if fallen or due_now:
                    ranked.append(row)
                else:
                    deferred_retrievals.append(row)
                continue
            if kind == "finish_held_chain":
                ranked.append((zp.rank(kind, priority), 0.0, info["item"], tid))
                continue
            commit = self.admission(aid, task)
            new_item = None
            if task == "TakeLoadedSkewer":
                commit += self.admission(aid, "PlaceOnRack")
                new_item = "take"
            projection = self.receiving_projection(now, aid, commit, new_item,
                                                   dict(info, task=task))
            admissions.append(dict(task=task, item=info["item"], tid=tid, admitted=projection.ok,
                                   projection=projection.rows, reason=projection.reason))
            if not projection.ok:
                held.append(dict(task=task, reason=projection.reason, projection=projection.rows))
                continue
            rank = zp.rank(kind, priority)
            if task == "TakeLoadedSkewer" and (self.policy_cfg.get("heat_early", False)
                                               or not any(it["phase"] == "on_rack" for it in self.items.values())):
                rank = zp.rank("ready_top", priority)
            ranked.append((rank, 0.0, str(info.get("plate") or info["item"]), tid))
        if not ranked:
            ranked.extend(deferred_retrievals)
        else:
            held.extend(dict(task="RemoveFromRack", item=row[2], reason="nonurgent; other admitted work available")
                        for row in deferred_retrievals)
        cfg = self.policy_cfg.get("near_actor", {})
        slot_cfg = self.policy_cfg.get("near_slot", {})
        distance_tasks = set(cfg.get("tasks", ())) if cfg.get("enabled", False) else set()
        if slot_cfg.get("enabled", False):
            distance_tasks.update(slot_cfg.get("tasks", ()))
        def key(row):
            if len(self.actors) < 2 or not distance_tasks:
                return row
            atomic = recipe.task(row[-1])
            distance = self.target_distance(aid, atomic.params)[2] if atomic.skill in distance_tasks else 0.0
            return (*row[:2], distance, *row[2:])
        ordered = sorted(ranked, key=key)
        chosen = ordered[0][-1] if ordered else None
        trace = dict(chosen=chosen, ranked=[r[-1] for r in ordered],
                                              deadline_holds=held, projection=projection_now.rows,
                                              idle_retrievals=[row[-1] for row in sorted(deferred_retrievals)],
                                              admissions=admissions, retrieval_candidates=retrievals,
                                              retrieval_policy="urgent_or_no_other_admitted_work",
                                              role_policy="all shared atomics available to both actors")
        if len(self.actors) >= 2 and slot_cfg.get("enabled", False):
            trace["near_slot"] = dict(config=dict(slot_cfg), candidates=[
                dict(tid=row[-1], plate=recipe.task(row[-1]).params["plate"],
                     distance_m=self.target_distance(aid, recipe.task(row[-1]).params)[2])
                for row in ordered if recipe.task(row[-1]).skill in slot_cfg.get("tasks", ())])
        return ordered, trace

    def target_distance(self, aid, info):
        """Measured mobile-base XY to the plating mount, both in world metres."""
        actor = self.actor(aid)
        xy = [float(self.data.qpos[int(i)]) for i in actor["human"].base_adr[:2]]
        target = [float(v) for v in self.runtime.assembly_slots[int(info["plate"])]["mount_xyz_m"][:2]]
        return xy, target, math.dist(xy, target)

    def peer_top_candidate(self, peer, task, plate, state, occupied):
        """Pure native offer and upper-priority check; no select, effects or claims."""
        tasks = {}
        for name in self.tasks:
            try:
                info = self.binding(peer, name, occupied=occupied)
            except BindingUnavailable:
                continue
            atomic = self.ground_task(peer, name, info, state)
            if set(atomic.pre) <= set(state["facts"]):
                tasks[atomic.id] = atomic
        recipe = Recipe(self.runtime.task_id, tasks=tasks, goal=[])
        _, trace = self.rank_candidates(recipe, peer, list(tasks), state)
        tid = trace["chosen"]
        if tid is None:
            return None, "no admitted native offer"
        atomic = recipe.task(tid)
        if atomic.skill != task or atomic.params.get("plate") != plate:
            return None, "peer's existing policy selects another task or target"
        return atomic.params, "same native offer wins peer's existing priority"

    def near_actor_choice(self, recipe, aid, chosen, state, trace):
        cfg = self.policy_cfg.get("near_actor", {})
        if len(self.actors) < 2 or not cfg.get("enabled", False):
            return chosen
        now, rt = float(state["t"]), self.runtime
        audit = trace["near_actor"] = dict(decision_s=now, config=dict(cfg), before=chosen,
                                          yielded=False, peers=[])
        waits = getattr(self, "near_yield_started", {})
        self.near_yield_started = waits
        for pair in list(waits):
            if rt.sandwiches[pair[1]]["top"] is not None:
                del waits[pair]
        if chosen is None:
            return chosen
        atomic = recipe.task(chosen)
        if atomic.skill not in cfg["tasks"] or self.kind_of(atomic.skill, atomic.params) != "ready_top":
            audit["reason"] = "outside nonurgent shared-top scope"
            return chosen
        info, task = atomic.params, atomic.skill
        xy, target, distance = self.target_distance(aid, info)
        pair = (task, int(info["plate"]))
        bound = float(cfg["max_yield_s"])
        first = waits.get(pair)
        audit.update(actor_xy_m=xy, target_xy_m=target, distance_m=distance,
                     first_yield_s=first, max_yield_s=bound)
        if first is not None and now - first >= bound - 1e-9:
            audit["reason"] = "cumulative yield bound reached"
            return chosen
        occupied = {key for lease in rt.claims.leases.values() for key in lease.keys
                    if lease.owner != f"actor:{aid}"}
        scheduled = set()
        for other, previous in self.selection_trace.items():
            if previous.get("near_actor", {}).get("decision_s") == now and previous.get("chosen") is not None:
                scheduled.add(other)
        for actor in sorted(self.actors, key=lambda a: str(a["id"])):
            peer = str(actor["id"])
            if peer == str(aid):
                continue
            row = dict(actor=peer, busy=actor["current"] is not None, paused=actor.get("paused", False))
            audit["peers"].append(row)
            if row["busy"] or row["paused"] or peer in scheduled or actor["human"].attached:
                row["reason"] = "peer busy, paused, scheduled or holding an object; free-only"
                continue
            pxy, _, pdistance = self.target_distance(peer, info)
            row.update(actor_xy_m=pxy, distance_m=pdistance)
            if distance - pdistance < float(cfg["min_advantage_m"]):
                row["reason"] = "no strict configured distance advantage"
                continue
            peer_info, reason = self.peer_top_candidate(peer, task, info["plate"], state, occupied)
            row["reason"] = reason
            if peer_info is None:
                continue
            plans = [zp.ActorPlan(p.actor, max(p.free_at, now + bound +
                     (self.admission(peer, task) if p.actor == peer else 0.0))
                     if p.actor in (str(aid), peer) else p.free_at, p.can_retrieve, p.note)
                     for p in self.actor_plans(now)]
            projection = zp.project(now, self.heated_items(now), plans, fall_s=rt.fall_s,
                remove_exit_s={p.actor: self.admission(p.actor, "RemoveExit") for p in plans},
                after_remove_s={p.actor: self.admission(p.actor, "AssembleSkewer") for p in plans},
                margin_s=float(self.policy_cfg["retrieval_margin_s"]))
            own = self.receiving_projection(now, aid, bound)
            partner = self.receiving_projection(now, peer, bound + self.admission(peer, task),
                                                preparing=dict(peer_info, task=task))
            row.update(projection=projection.rows, own_receiving=own.rows, peer_receiving=partner.rows,
                       deadline_safe=projection.ok and own.ok and partner.ok)
            if not row["deadline_safe"]:
                row["reason"] = "joint yield and peer commitment fail deadline admission"
                continue
            waits.setdefault(pair, now)
            audit.update(yielded=True, to_actor=peer, first_yield_s=waits[pair],
                         reason="closer free peer can execute the same top without priority/deadline reversal")
            return None
        return chosen

    def select(self, recipe, aid, executable, state):
        _, trace = self.rank_candidates(recipe, aid, executable, state)
        chosen = self.near_actor_choice(recipe, aid, trace["chosen"], state, trace)
        trace["chosen"] = chosen
        self.selection_trace[str(aid)] = trace
        return chosen


def _runtime_factory(*, model, data, resolved, surface, spec, N, K, sides, extensions=()):
    from .runtime import GrillRuntime, load_package

    return GrillRuntime(model, data, resolved, surface, package=load_package(spec.task_dir), N=N, K=K, sides=sides,
                         support=spec.support_factory(resolved=resolved, spec=spec), extensions=extensions,
                         recovery=spec.recovery_factory(resolved=resolved, spec=spec) if spec.recovery_factory else None,
                         supply_need_per_side=spec.supply_need_per_side)


def _skills_factory(**kwargs):
    from .skills import GrillSkills

    kwargs.pop("spec", None)
    return GrillSkills(**kwargs)


def _support_factory(*, resolved, spec):
    return PlateFloorSupport("plating_tray_floor")


def thermal_window(thermal):
    """Success/visual numbers from the episode's recorded thermal parameters (B thermal.yaml), not hard-coded."""
    st = thermal.get("stages", thermal)

    def num(key, default):
        v = st.get(key, default)
        return float(v["value"] if isinstance(v, dict) else v)

    return dict(browning=num("browning_visible_start_s", 30), success=num("success_start_s", 40),
                deep=num("deep_brown_s", 60), droop=num("droop_start_s", 60), fall=num("fall_s", 70))


def presentation(episode):
    """Replay text from the task descriptor + recorded thermal parameters (hook: TaskSpec.presentation)."""
    w = thermal_window(episode.get("thermal") or {})
    people = 2 if episode.get("condition") == "HH" else 1
    return dict(
        title="Grill s'mores · " + ("Human + Human" if people == 2 else "Human solo"),
        goal=(f"smores_base, N={episode['N']}, K={episode['K']}: roast each preloaded marshmallow under the top "
              f"lamp, take it out with {w['success']:g} <= dose < {w['fall']:g} s at its first heat exit (no reheat), "
              f"then assemble cracker / chocolate / marshmallow on its rod / cracker at a shared central slot. "
              f"Stages: browning from {w['browning']:g} s, brown at {w['success']:g} s, deep brown {w['deep']:g} s "
              f"(still a success), wings droop from {w['droop']:g} s (visual), falls at {w['fall']:g} s."),
        evidence=("Rule proxy (StateEngine/HumanAgent), no model or stub calls. Success only from native goal "
                  "predicates; a fall fails that roast and a spare replaces it; dropped ingredients are re-picked "
                  "or replaced. Official AUC/S/B unavailable."))


SPEC = register_task(TaskSpec(
    task_id=TASK_ID, task_dir=TASK_DIR, scene_variant=None, runtime_factory=_runtime_factory,
    rules_factory=lambda *, runtime, actors, spec: GrillTaskRules(runtime, actors, spec),
    skills_factory=_skills_factory, support_factory=_support_factory,
    capabilities=dict(human=dict(allow=["*"]), robot=dict(allow=[], flags=dict(uses_skills=False))),
    notes="task 1: no chocolate heating, no turner/tray", presentation=presentation))


def note_failure(rules, aid, task, binding, now):
    """Runner hook: start the opt-in failed-binding backoff (no-op when policy.failure_backoff_s is 0)."""
    if getattr(rules, "backoff_s", 0.0) > 0:
        key = (str(aid), task, str(binding.get("plate") or binding.get("item")))
        rules.blocked[key] = float(now) + rules.backoff_s
        return dict(blocked=list(key), until_s=rules.blocked[key])
    return None
