"""Bounded, observable Human disassembly. No pose writes or thermal effects.

Recover one released rod, or remove one exposed layer, then let the policy
choose a normal placement, parking or discard. These are authored task skills,
not a scene reset or an autonomous cleanup policy.
"""

import numpy as np

from cooke.human.human_skills import SkillError, grip, holder, up

RECOVERY_TASKS = ("RecoverReleasedSkewer", "TakeOffSmoresLayer", "ParkHeldMaterial", "ParkHeldSkewer")
DISCARD_FAILURES_BEFORE_PUTDOWN = 2


def parked_support_status(rt, item, attached, binding):
    """Released stable mounted load on the declared support, no recipe credit."""
    from types import SimpleNamespace
    from cooke.evaluation.placement import placement_status
    from .discard_motion import Box, supported
    rod = rt.items[item]
    names = [rod["skewer"], rod["marshmallow"]]
    f = rt.facts(item, attached)
    stall = bool(binding.get("stall_putdown"))
    payload_names = names if (f["mounted"] or not stall) else names[:1]
    support = binding.get("park_support")
    counters = {g for g in range(rt.model.ngeom) if
                "preparation_counter" in (rt.model.geom(g).name or "")
                and "_top_" in (rt.model.geom(g).name or "")}
    if support:
        geoms = set(rt.support.support_geoms(rt, support))
    else:
        geoms = counters
    origin, rotation = rt.pos(names[0]), rt.data.xmat[rt.body(names[0])].reshape(3, 3)
    def box(g):
        r = rt.data.geom_xmat[g].reshape(3, 3)
        return Box(rt.model.geom(g).name, rt.data.geom_xpos[g]+r@rt.model.geom_aabb[g, :3],
                   r, rt.model.geom_aabb[g, 3:].copy())
    payload = []
    for n in payload_names:
        body = rt.body(n)
        for g in range(rt.model.ngeom):
            if int(rt.model.geom_bodyid[g]) != body or not (rt.model.geom_contype[g] or rt.model.geom_conaffinity[g]):
                continue
            b = box(g)
            payload.append(Box(b.name, rotation.T@(b.center-origin), rotation.T@b.rotation, b.half,
                               "rod" if n == names[0] else "food"))
    side = next((a["side"] for a in rt.actors if str(a["id"]) == str(binding.get("actor"))), None)
    zone = getattr(rt, "putdown", {}).get(side, rt.discard)
    overhang = 0. if support else float(zone.get("rod_end_past_table_y_m", 0.))
    footprint, reason = supported(payload, (origin, rotation), [box(g) for g in sorted(geoms | counters)], overhang)
    statuses = [placement_status(rt.model, rt.data, SimpleNamespace(body_id=rt.body(n)),
                    released=n not in attached, required_support_geoms=geoms, history=rt.history)
                for n in payload_names]
    stable = all(rt.history.stable(rt.data, rt.body(n)) for n in payload_names)
    history_ok = rt.sessions.state[item] == binding.get("park_heat_history")
    region = binding.get("pose_region")
    in_region = bool(region and np.all(np.abs(origin[:2]-np.asarray(region["center_xy_m"]))
                                       <= np.asarray(region["size_xyz_m"][:2])/2)) if support else bool(f["in_discard"])
    if stall:
        ok = (not set(names) & set(attached) and not f["heated"]
              and stable and footprint and in_region and any(s["satisfied"] for s in statuses))
    else:
        ok = (not set(names) & set(attached) and f["mounted"] and not f["fallen"] and not f["heated"]
              and stable and footprint and in_region and history_ok and parkable_rod(rt, item)
              and any(s["satisfied"] for s in statuses))
    return bool(ok), dict(satisfied=bool(ok), support_identity=binding.get("support_identity"),
                         released=not bool(set(names) & set(attached)), stable=stable,
                         footprint_valid=bool(footprint), footprint_reason=reason, native=statuses,
                         history_preserved=history_ok, members=names, goal_credit=False)


def parkable_rod(rt, key):
    """A rod ParkHeldSkewer may put down and keep: a roast-valid rod, or an intact raw rod never heated.

    Seen in an H+R run (78.5-120 s): the Human was left holding the Robot's raw loaded rod after
    a failed RecoverReleasedSkewer. ParkHeldSkewer took only roast-valid rods and DiscardSkewer only failed/underdone
    ones, and PlaceOnRack was refused by the receiving-base timing witness, so no task could free the hand. A failed,
    detached, discarded or underdone rod keeps DiscardSkewer / PlaceOnRack; derived from heat history and the rod's
    physical mount only. The raw rod's park is offered only once the person is stuck (own_stall_putdown).
    """
    if rt.roast_ok(key):
        return True
    return not rt.heat_started(key) and not rt.terminal_material(key)


def raw_rod_toast_admitted(rules, aid):
    """Would one more raw rod be admitted to the heater now (the receiving-base witness of PlaceOnRack)?"""
    projection = getattr(rules, "receiving_projection", None)
    if projection is None:
        return False
    try:
        commit = rules.admission(aid, "RecoverReleasedSkewer") + rules.admission(aid, "PlaceOnRack")
        return bool(projection(float(rules.runtime.data.time), aid, commit, "parked").ok)
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def held_rod_resting(rt, key, human):
    """Does this held rod (shaft or mounted food) still rest on something below it?

    True right after a recovery lift was refused with the grasp kept: the rod lies where it was picked. Only a
    support from below counts: a native contact at or below the rod's centre with a mostly vertical normal, against
    world-fixed geometry (worktop, fixtures) or a free released body (food, another rod). Articulated actor links
    (any Human or Robot arm, hand or body) and side contacts do not count. Native contacts only; no identities.
    (Ported from the S'mores branch, with its guard.)
    """
    data = getattr(rt, "data", None)
    if getattr(data, "ncon", None) is None or not hasattr(rt, "model"):
        return False
    it = rt.items[key]
    bodies = {rt.body(it["skewer"]), rt.body(it["marshmallow"])}
    hands = {int(g) for geoms in (getattr(human, "hand_geoms", None) or {}).values() for g in geoms}
    centre = float(rt.pos(it["skewer"])[2])
    model = rt.model
    for contact in data.contact[:data.ncon]:
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if float(contact.dist) > .001 or g1 in hands or g2 in hands:
            continue
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        if (b1 in bodies) == (b2 in bodies):
            continue
        other = b2 if b1 in bodies else b1
        joint = int(model.body_jntadr[other])
        free = joint >= 0 and int(model.jnt_type[joint]) == 0
        if not (int(model.body_weldid[other]) == 0 or free):
            continue
        if float(contact.pos[2]) <= centre + .002 and abs(float(contact.frame[2])) >= .7:
            return True
    return False


def lift_refused_in_hand(rt, aid, held):
    """This actor's last RecoverReleasedSkewer of the rod he still holds ended without its lift (grasp kept):
    RepairRuntime.abort records it. Ends once he holds anything else."""
    refused = getattr(rt, "lift_refused_held", None) or {}
    key = refused.get(str(aid))
    if key is None:
        return False
    if key != held:
        refused.pop(str(aid), None)
        return False
    return True


def mark_own_stall_putdown(rt, aid, attached):
    """The own-stall exit (run.Episode.park_held: the own-stall clock fired, or the hold ladder's park rung) asks for a
    put-down of exactly these held items: the put-downs kept for a stuck person (own_stall_putdown) are offered from
    now on, until the hand holds anything else. The scripted references never have an own-stall clock."""
    held = tuple(sorted(attached))
    if held:
        rt.__dict__.setdefault("own_stall_putdowns", {})[str(aid)] = held


def own_stall_putdown(rt, aid, attached):
    """True while the own-stall exit asked for a put-down of exactly the items held now (mark_own_stall_putdown).
    A hand that holds anything else (or nothing) ends it. Never true in a normal, non-stuck episode."""
    gates = getattr(rt, "own_stall_putdowns", None)
    if not gates or str(aid) not in gates:
        return False
    if gates[str(aid)] != tuple(sorted(attached)) or not attached:
        gates.pop(str(aid), None)
        return False
    return True


def finished_or_settling_rods(rt):
    """Rods a RecoverReleasedSkewer must leave alone right now: (finished, settling).

    finished: the rod of a slot the native goal currently judges complete (physical support chains, not slot
    bookkeeping). settling: a released rod whose marshmallow still rests on a nearby base layer with native
    support but is moving after a bump (placement status "settling"), so neither its slot discovery nor its
    goal check is meaningful yet; it becomes a target only once at rest and still defective. The goal predicate
    itself is unchanged."""
    held = rt.attached()
    goal = rt.goal(held)
    finished = {v["observed_binding"].get("skewer") for v in goal["slots"].values() if v["satisfied"]} - {None}
    kind = "chocolate" if getattr(rt, "chocolate_enabled", True) else "cracker"
    bases = [n for n, src in rt.materials.items() if src["kind"] == kind and n not in held]
    settling = set()
    for key, it in rt.items.items():
        marsh = it["marshmallow"]
        if key in finished or it["skewer"] in held or marsh in held:
            continue
        near = [n for n in bases if np.linalg.norm(rt.pos(n)[:2] - rt.pos(marsh)[:2]) < .07]
        for base in near:
            ev = rt.placed(marsh, base, held)
            if ev.get("status") == "settling" and (ev.get("support") or {}).get("supported"):
                settling.add(key)
                break
    return finished, settling


RESTORE_SETTLED_SPEED_M_S = .01


def restore_base(rt, key, slot=None):
    """The intact base a knocked roast-valid rod goes back onto, in place; None when there is none.

    Its own bookkept slot when that base (bottom, chocolate) is still natively placed; otherwise the nearest slot
    with an intact base and no rod within skills.restore_in_place_max_m of the marshmallow (the s'more it came
    off). No identities, coordinates or slot numbers are special-cased."""
    if not rt.roast_ok(key):
        return None
    cfg = (getattr(rt, "package", None) or {}).get("runtime", {}).get("skills") or {}
    if not cfg.get("restore_in_place_enabled", True):
        return None
    held = rt.attached()
    marsh_xy = rt.pos(rt.items[key]["marshmallow"])[:2]

    def intact(s):
        entry = rt.sandwiches[s]
        if entry.get("skewer") not in (None, key) or not entry.get("bottom"):
            return False
        if rt.claims.owners(f"assembly/{s}"):
            return False
        checks = rt.sandwich_facts(s, held)["checks"]
        return bool(checks.get("bottom") and checks.get("chocolate"))

    if slot is not None and intact(slot):
        return slot
    best, limit = None, float(cfg.get("restore_in_place_max_m", .12))
    for s, entry in sorted(rt.sandwiches.items()):
        if s == slot or entry.get("skewer") is not None or not intact(s):
            continue
        base = entry.get("chocolate") or entry["bottom"]
        gap = float(np.linalg.norm(rt.pos(base)[:2] - marsh_xy))
        if gap <= limit and (best is None or gap < best[0]):
            best = (gap, s)
    return None if best is None else best[1]


def restore_wait_reason(rt, key, slot):
    """Wait while a Robot hand is over the knocked rod's strip (up to the re-seat lift height) or at its base.

    A recorded H+R fixture (at 109.6 s): the Robot gripper still hovered over the far end of the 0.4 m rod
    and the lift would have met it. Robot contact/holding/claims stay partner_conflict's."""
    if not hasattr(rt, "robot_geometry_at"):
        return None
    rod = rt.items[key]["skewer"]
    axis = rt.data.xmat[rt.body(rod)].reshape(3, 3)[:, 0]
    half = float(rt.resolved["skewer"]["length_m"]) / 2
    centre = rt.pos(rod)
    ends = np.array([centre + axis * half, centre - axis * half])[:, :2]
    z = float(centre[2])
    lift = float(((getattr(rt, "package", None) or {}).get("runtime", {}).get("skills") or {}).get(
        "assembly_low_rod_lift_rel_z_m", .10))
    if rt.robot_geometry_at(ends, z - .02, rt.surface + lift + .02):
        return "Robot hand is over this rod: restore it once the Robot has moved away"
    if hasattr(rt, "recovery_wait_reason"):
        entry = rt.sandwiches[int(slot)]
        for role in ("bottom", "chocolate"):
            reason = entry.get(role) and rt.recovery_wait_reason(entry[role])
            if reason:
                return reason
    return None


def ingredient_parking_cells(rt, aid, name, side=None):
    """Authored own-side (or the given side's) ingredient cells, deduplicated at the lowest layer."""
    if side is None:
        side = next(a["side"] for a in rt.actors if str(a["id"]) == str(aid))
    cells = {}
    for source in rt.materials.values():
        if source.get("source_side") != side or source["kind"] != rt.materials[name]["kind"]:
            continue
        key = (source["source_container"], source.get("source_cell", 0))
        if key not in cells or source.get("stack_layer", 0) < cells[key].get("stack_layer", 0):
            cells[key] = source
    size = np.asarray(rt.materials[name]["size_xyz_m"])
    out = []
    for (support, cell), source in sorted(cells.items()):
        target = rt.world(source["center_xyz_m"])
        target[2] += (size[2]-float(source["size_xyz_m"][2]))/2
        out.append((support, cell, target))
    return out


def materials_resting_on(rt, names):
    """Released materials lying on these bodies, from native contacts only.

    A material qualifies when it is in actual contact (<=1mm) with one of the
    bodies, the contact normal lifts the material (z >= .5, oriented from the
    body toward the material) and the material geom is centred above the body
    geom. Held materials are excluded.
    """
    model, data = rt.model, rt.data
    bodies = {rt.body(n) for n in names}
    owners = {rt.body(m): m for m in rt.materials if m not in rt.attached()}
    out = set()
    for contact in data.contact[:data.ncon]:
        first, second = int(contact.geom1), int(contact.geom2)
        a, b = int(model.geom_bodyid[first]), int(model.geom_bodyid[second])
        if (a in bodies) == (b in bodies) or float(contact.dist) > .001:
            continue
        mine, other, body = (first, second, b) if a in bodies else (second, first, a)
        material = owners.get(body)
        if material is None:
            continue
        lift = np.asarray(contact.frame[:3], float)*(1. if a in bodies else -1.)
        if lift[2] >= .5 and float(data.geom_xpos[other][2]) > float(data.geom_xpos[mine][2]):
            out.add(material)
    return sorted(out)


def robot_nearness_refuses(rt):
    """Whether the Robot's body being near (not holding) refuses or withholds a Human job. The S'mores
    branch's own rule: yes. The release's rule for a model person (every task): no. In H-R a job or
    target is refused only for what the Robot HOLDS (its grasp, or a jaw touching the piece); its body being close
    goes through the shared motion guard (SharedSpaceGuard: pause, decide at 1 s, give up at 15 s). The H-R runner
    turns it off (runtime.robot_nearness_refusals = False, scripts/run/smores/run.py build_shared_rules);
    the default keeps the S'mores branch's checks for every other caller and fixture."""
    return bool(getattr(rt, "robot_nearness_refusals", True))


def robot_jaw_touches(rt, names):
    """A Robot jaw (finger body, kitchen_robots.finger_owner) touches one of ``names`` now: held, as on every task
    (human_skills.SkillScene.finger_touch)."""
    from cooke.robot.kitchen_robots import finger_owner

    bodies = {rt.body(n) for n in names}
    for contact in rt.data.contact[:rt.data.ncon]:
        pair = [int(rt.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
        for index in (0, 1):
            if pair[index] in bodies and finger_owner((rt.model.body(pair[1 - index]).name or "").lower()) is not None:
                return True
    return False


def partner_conflict(rt, aid, names, resources=()):
    """Check native Robot contacts as well as tracked grasps and peer claims."""
    names = set(names)
    for actor in rt.actors:
        if str(actor["id"]) != str(aid) and names & set(actor["human"].attached):
            return "target held by another Human"
    if names & set(getattr(rt, "external_held", ())):
        return "target held by Robot"
    if not robot_nearness_refuses(rt):
        if robot_jaw_touches(rt, names):
            return "target held by Robot"
    else:
        bodies = {rt.body(n) for n in names}
        for contact in rt.data.contact[:rt.data.ncon]:
            if contact.dist > .004:
                continue
            pair = [int(rt.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            for index in (0, 1):
                if pair[index] not in bodies:
                    continue
                other = pair[1-index]
                while other:
                    if (rt.model.body(other).name or "").startswith("yam_"):
                        return "Robot is contacting the target"
                    other = int(rt.model.body_parentid[other])
    keys = set(resources) | names | {"material/" + n for n in names}
    for key in keys:
        owners = rt.claims.owners(key) - {f"actor:{aid}"}
        owners = {owner for owner in owners if not owner.startswith("item:")}
        if owners:
            return "target or destination reserved by another actor"
    return None


HELD_ROD_WAIT_DEFAULTS = dict(
    enabled=True,
    max_s=12.0,
    urgent_ready_lookahead_s=12.0,
)
_PASSING_BLOCKERS = ("Robot hand", "partner-held ", "assembly claimed by another actor")


def held_rod_wait_config(rt):
    cfg = dict(HELD_ROD_WAIT_DEFAULTS)
    cfg.update(((getattr(rt, "package", None) or {}).get("runtime") or {}).get("human_held_rod_wait") or {})
    return cfg


def rod_receiving_bases(rules, aid):
    """{slot: blockers} for every base that would receive a roasted rod, with AssembleSkewer's own slot rules.

    A base qualifies when it has no rod yet and every base layer (bottom, chocolate when enabled) is present
    and physically in place. Its blockers are another actor's assembly claim and, for a Human, the partner
    working at it (``layer_partner_blockers``: partner food, partner-held food or the Robot hand at it).
    An empty list means AssembleSkewer would be offered on that base now.
    """
    rt = rules.runtime
    actor = rules.actor(aid)
    side = actor.get("side", "human")
    roles = rules.base_roles() if hasattr(rules, "base_roles") else ("bottom", "chocolate")
    out = {}
    for slot, entry in sorted(rt.sandwiches.items()):
        if entry.get("skewer") or not all(entry.get(r) for r in roles):
            continue
        checks = rt.sandwich_facts(slot)["checks"]
        if not all(checks.get(r, False) for r in roles):
            continue
        blockers = []
        if rt.claims.owners(f"assembly/{slot}") - {f"actor:{aid}"}:
            blockers.append("assembly claimed by another actor")
        if actor.get("kind", "human") == "human" and hasattr(rt, "layer_partner_blockers"):
            blockers += list(rt.layer_partner_blockers(int(slot), side))
        out[int(slot)] = blockers
    return out


def urgent_rack_retrieval(rules, aid, lookahead_s):
    """Rods on the heater in this actor's reach that are ready, or will be within ``lookahead_s``."""
    rt = rules.runtime
    reach = rules.rack_reach(aid) if hasattr(rules, "rack_reach") else None
    out = []
    for key, it in sorted(rt.items.items()):
        if it.get("phase") != "on_rack" or (reach is not None and it.get("rack") not in reach):
            continue
        if float(rt.item_dose(key)) + float(lookahead_s) >= float(rt.success_s):
            out.append(key)
    return out


def held_rod_wait_reason(rules, aid, held):
    """Why ParkHeldSkewer is withheld for now for this held roasted rod, or None (parking offered).

    Withheld only while (a) the rod is free in hand after a heat exit (not still on a parked support), (b) no
    base would take it now, (c) at least one otherwise-ready base is blocked only by the partner working
    there, (d) no reachable rod on the heater needs the hand soon, and (e) this hold of this rod is younger
    than ``max_s``. The hold clock starts the first time the rod is withheld and is reset only when the hand
    releases the rod, so a partner coming and going cannot extend it beyond ``max_s``.
    """
    rt = rules.runtime
    now = float(rt.data.time)
    waits = rules.__dict__.setdefault("_held_rod_waits", {})
    record = waits.get(str(aid))
    if held is None or (record is not None and (record["item"] != held or record["since"] > now + 1e-9)):
        waits.pop(str(aid), None)
        record = None
    if held is None:
        return None
    cfg = held_rod_wait_config(rt)
    if not cfg.get("enabled", True) or rules.actor(aid).get("kind", "human") != "human":
        return None
    if rt.items[held]["phase"] != "held_removed" or held in (getattr(rt, "parked_payloads", None) or {}):
        return None
    bases = rod_receiving_bases(rules, aid)
    if not bases or any(not blockers for blockers in bases.values()):
        return None
    passing = {slot: blockers for slot, blockers in bases.items()
               if all(b.startswith(_PASSING_BLOCKERS) for b in blockers)}
    if not passing:
        return None
    if urgent_rack_retrieval(rules, aid, cfg["urgent_ready_lookahead_s"]):
        return None
    if record is None:
        record = waits[str(aid)] = dict(item=held, since=now)
    waited = now - record["since"]
    if waited >= float(cfg["max_s"]):
        return None
    slot, blockers = next(iter(sorted(passing.items())))
    return (f"base s{slot:02d} is ready but the partner is working at it ({', '.join(blockers)}): keep the "
            f"roasted rod in hand and wait for it to move away (held {waited:.1f} of at most {float(cfg['max_s']):g} s)")


PARKED_MOVED_M = .01


def remember_parked_material(rt, name):
    """A piece the person parked at a stable spot (for example a robot chocolate on his own ingredient mat, which is
    not its supply tray) is not offered to him again as a misplaced obstruction from that very pose: otherwise an idle
    person lifts and parks it over and over (up to 9 times in a run, in H-R and VLA runs)."""
    rt.__dict__.setdefault("parked_material_poses", {})[name] = rt.pos(name).tolist()


def parked_here(rt, name, info):
    """True while ``name`` still lies where he parked it and the offer is the physical-obstruction take-off; once it
    moves (the robot or a fall), it is forgotten and judged afresh."""
    parked = (getattr(rt, "parked_material_poses", None) or {}).get(name)
    if parked is None or info.get("recovery_role") != "physical_obstruction":
        return False
    if float(np.linalg.norm(rt.pos(name) - np.asarray(parked, float))) < PARKED_MOVED_M:
        return True
    rt.parked_material_poses.pop(name, None)
    return False


class RepairRuntime:
    def support_geoms(self, name):
        """Also resolve an unprefixed fixture geom, e.g. a counter top used as a parking floor.

        Task names keep their prefixed geom/body meaning; the fallback applies
        only where that lookup has no target at all.
        """
        mj, model = self.mj, self.model
        if (mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, self.prefix+name) < 0
                and mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, self.prefix+name) < 0):
            geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)
            if geom >= 0:
                return {int(geom)}
        return super().support_geoms(name)

    def begin_ignore_owners(self, task, item, binding):
        owners = super().begin_ignore_owners(task, item, binding)
        if task in RECOVERY_TASKS:
            owners += tuple(f"item:{k}" for k in self.items if str(k) != str(item))
        return owners

    def begin(self, task, item, now, binding):
        if task == "ParkHeldSkewer":
            from copy import deepcopy
            binding["park_heat_history"] = deepcopy(self.sessions.state[item])
            if binding.get("release_in_place"):
                binding["release_mounted"] = bool(self.facts(item, self.attached())["mounted"])
        return super().begin(task, item, now, binding)

    def abort(self, task, item, now, binding, reason):
        super().abort(task, item, now, binding, reason)
        rod = (getattr(self, "items", None) or {}).get(item, {}).get("skewer")
        if task == "RecoverReleasedSkewer" and rod is not None and not binding.get("restore_in_place"):
            actor = next((a for a in getattr(self, "actors", ()) if str(a["id"]) == str(binding.get("actor"))), None)
            if actor is not None and rod in actor["human"].attached:
                self.__dict__.setdefault("lift_refused_held", {})[str(binding["actor"])] = item
        material = (binding or {}).get("material")
        if task == "ParkHeldMaterial" and material:
            from .held_material import count_park_failure, record_failure
            record_failure(self, binding, now)
            count_park_failure(self, material)
        elif material and task in ("TakeOffSmoresLayer", "PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker") \
                and material in self.attached():
            self.__dict__.setdefault("failed_putdowns", {}).setdefault(material, {})["held_task:" + task] = float(now)
        if task == "DiscardSkewer" and rod is not None:
            actor = next((a for a in getattr(self, "actors", ()) if str(a["id"]) == str(binding.get("actor"))), None)
            if actor is not None and rod in actor["human"].attached:
                failures = self.__dict__.setdefault("discard_failures", {})
                key = (str(binding["actor"]), item)
                failures[key] = failures.get(key, 0) + 1
                if failures[key] >= DISCARD_FAILURES_BEFORE_PUTDOWN:
                    mark_own_stall_putdown(self, binding["actor"], actor["human"].attached)
        if task == "ParkHeldSkewer" and binding.get("release_in_place") and rod is not None:
            if rod not in self.attached():
                self.__dict__.setdefault("lift_refused_poses", {})[item] = self.pos(rod).tolist()
            return
        if task == "ParkHeldSkewer" and parkable_rod(self, item):
            f = self.facts(item, self.attached())
            if f["in_discard"] and not f["skewer_held"]:
                self.items[item]["phase"] = "parked"

    def satisfied(self, task, item, attached, binding=None):
        if task not in RECOVERY_TASKS:
            return super().satisfied(task, item, attached, binding)
        binding = binding or {}
        name = binding.get("material") or self.items[item]["skewer"]
        aid = str(binding["actor"])
        human = next(a["human"] for a in self.actors if str(a["id"]) == aid)
        held = name in human.attached
        speed = float(np.linalg.norm(self.data.cvel[self.body(name), 3:]))
        if task == "RecoverReleasedSkewer" and binding.get("restore_in_place"):
            ok, evidence = super().satisfied("AssembleSkewer", item, attached, binding)
            return bool(ok), dict(evidence, held=held, position=self.pos(name).tolist(), speed_m_s=speed,
                                  effect=binding["intended_effect"], restore_in_place=True,
                                  thermal_state_writes=False, native_heat_time_continues=True)
        if task in ("RecoverReleasedSkewer", "TakeOffSmoresLayer"):
            initial = np.asarray(binding["initial_position"], float)
            ok = held and self.pos(name)[2] >= initial[2] + .035
            if binding.get("hot_recovery"):
                ok = held and self.facts(item, attached)["off_rack"] and not self.facts(item, attached)["heated"]
        elif task == "ParkHeldSkewer" and binding.get("release_in_place"):
            f = self.facts(item, attached)
            names = [self.items[item]["skewer"], self.items[item]["marshmallow"]]
            stable = all(self.history.stable(self.data, self.body(n)) for n in names)
            history_ok = (self.sessions.state[item] == binding.get("park_heat_history")
                          or float(self.item_rate(item)) > 0)
            mount_ok = bool(f["mounted"]) == bool(binding.get("release_mounted", True))
            moved = float(np.linalg.norm(self.pos(name) - np.asarray(binding["initial_position"], float)))
            ok = not set(names) & set(attached) and mount_ok and stable and history_ok and moved <= .02
            support_evidence = dict(release_in_place=True, released=not set(names) & set(attached), stable=stable,
                                    history_preserved=history_ok, mount_unchanged=mount_ok, moved_m=moved,
                                    goal_credit=False)
        elif task == "ParkHeldSkewer":
            ok, support_evidence = parked_support_status(self, item, attached, binding)
        elif binding.get("release_in_place") or binding.get("set_down_below") or binding.get("escape_set_down"):
            from .held_material import putdown_satisfied
            ok, putdown = putdown_satisfied(self, name, binding, attached)
            return bool(ok), dict(satisfied=bool(ok), held=held, position=self.pos(name).tolist(), speed_m_s=speed,
                                  effect=binding["intended_effect"], putdown=putdown,
                                  thermal_state_writes=False, native_heat_time_continues=True)
        else:
            status = self.placed(name, binding["park_support"], attached)
            ok = status["satisfied"] and np.linalg.norm(self.pos(name)[:2]-binding["park_target"][:2]) < .025
        return bool(ok), dict(satisfied=bool(ok), held=held, position=self.pos(name).tolist(),
                              speed_m_s=speed, effect=binding["intended_effect"],
                              **({"parking": support_evidence} if task == "ParkHeldSkewer" else {}),
                              thermal_state_writes=False, native_heat_time_continues=True)

    def complete(self, task, item, now, evidence, binding=None):
        if task not in RECOVERY_TASKS:
            return super().complete(task, item, now, evidence, binding)
        binding = binding or {}
        if task == "RecoverReleasedSkewer":
            it = self.items[item]
            it.update(phase="held_removed" if self.heat_started(item) else "held_loaded", plate=None)
            self._drop("item:" + item, "rack", now, "physically recovered released rod")
            it["rack"] = None
            self._drop("item:"+item, "parked_support", now, "same parked rod natively recovered")
            self._drop("item:"+item, "compound_support", now, "same interrupted-support rod natively recovered")
            getattr(self, "parked_payloads", {}).pop(item, None)
            for entry in self.sandwiches.values():
                if entry["skewer"] == item:
                    entry["skewer"] = None
            if binding.get("restore_in_place"):
                slot = int(binding["plate"])
                self.sandwiches[slot]["skewer"] = item
                it.update(phase="assembled", plate=slot, outcome="assembled")
        elif task in ("TakeOffSmoresLayer", "ParkHeldMaterial"):
            name = binding["material"]
            for entry in self.sandwiches.values():
                for role in ("bottom", "chocolate", "top"):
                    if entry[role] == name:
                        entry[role] = None
            self.material_used.discard(name)
            if task == "ParkHeldMaterial":
                from .held_material import forget, reset_park_failures
                forget(self, name)
                reset_park_failures(self, name)
                if binding.get("release_in_place") or binding.get("set_down_below") or binding.get("escape_set_down"):
                    self.__dict__.setdefault("lift_refused_poses", {})[name] = self.pos(name).tolist()
                else:
                    remember_parked_material(self, name)
        elif binding.get("release_in_place"):
            self.items[item].update(phase="displaced", plate=None)
            refused = self.__dict__.setdefault("lift_refused_poses", {})
            refused[item] = self.pos(self.items[item]["skewer"]).tolist()
            (getattr(self, "lift_refused_held", None) or {}).pop(str(binding["actor"]), None)
        elif binding.get("stall_putdown") and not self.usable_material(item):
            self.items[item].update(phase="discarded", plate=None, outcome="discarded:" + self.item_outcome(item))
            self.terminal_material(item)
        else:
            self.items[item].update(phase="parked", plate=None)
            from copy import deepcopy
            parked = getattr(self, "parked_payloads", {})
            parked[item] = dict(item=item, skewer=self.items[item]["skewer"],
                support_identity=binding.get("support_identity"), park_support=binding.get("park_support"),
                park_cell=binding.get("park_cell"), parking_mode=binding.get("parking_mode"),
                payload_members=list(binding.get("payload_members", ())),
                history=deepcopy(binding["park_heat_history"]), binding={k: deepcopy(binding[k]) for k in (
                    "park_support", "park_cell", "support_identity", "pose_region", "park_heat_history",
                    "actor", "intended_effect") if k in binding},
                parked_at=now, auto_reacquire=False)
            self.parked_payloads = parked
            support = binding.get("support_identity")
            keys = ["parking/"+str(support)+"/"+str(binding.get("park_cell", 0))]
            self._reserve("item:"+item, keys, "occupancy", now, "parked_support",
                          ignore_owners=("actor:"+str(binding["actor"]),))
        self._drop("actor:" + str(binding["actor"]), "atomic", now, "recovery atomic complete")
        self.events.append(dict(kind="recovery_done", task=task, item=item, t=now, evidence=evidence,
                                binding=dict(binding), goal_credit=False))


class RepairRules:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.binders.update({task: self.bind_repair for task in RECOVERY_TASKS})

    def resources(self, task, info, half=None):
        keys = super().resources(task, info, half)
        if info.get("park_support"):
            keys += ["parking/"+info["park_support"]+"/"+str(info.get("park_cell", 0)), info["park_support"]]
        return sorted(set(keys))

    def bind_repair(self, aid, base, attached, held):
        rt, task = self.runtime, base["task"]
        diagnostic = self.binding_diagnostics.setdefault((str(aid), task), dict(excluded=[]))
        out = []

        def offer(info, names, issue, effect):
            resources = self.resources(task, info)
            related = list(names)
            if info.get("park_support") and info.get("parking_tier") != "worktop":
                related.append(info["park_support"])
            if info.get("plate") is not None:
                entry = rt.sandwiches[int(info["plate"])]
                related += [entry[r] for r in ("bottom", "chocolate", "top") if entry[r]]
                if entry["skewer"]:
                    rod = rt.items[entry["skewer"]]
                    related += [rod["skewer"], rod["marshmallow"]]
            if task == "TakeOffSmoresLayer":
                first = next(iter(names))
                refused = (getattr(rt, "lift_refused_poses", None) or {}).get(first)
                if refused is not None:
                    if float(np.linalg.norm(rt.pos(first) - np.asarray(refused, float))) < .01:
                        diagnostic["excluded"].append(dict(item=info["item"], reason=(
                            "its lift from where it lies was refused and it was let go there; leave it until it moves")))
                        return
                    rt.lift_refused_poses.pop(first, None)
                if parked_here(rt, first, info):
                    diagnostic["excluded"].append(dict(item=info["item"], reason=(
                        "you parked it here yourself; leave it until it moves")))
                    return
            reason = partner_conflict(rt, aid, related, resources)
            if reason == "Robot is contacting the target" and task == "ParkHeldMaterial" and info.get("release_in_place"):
                reason = None
            if not reason and task == "TakeOffSmoresLayer" and hasattr(rt, "recovery_wait_reason"):
                reason = next(filter(None, (rt.recovery_wait_reason(n) for n in names)), None)
            if reason:
                diagnostic["excluded"].append(dict(item=info["item"], reason=reason))
                return
            out.append(dict(info, observed_issue=issue, intended_effect=effect,
                            prerequisites="reachable exposed target; partner released and unreserved; native support",
                            recovery_context=list(dict.fromkeys(related)),
                            initial_position=rt.pos(next(iter(names))).tolist()))

        if task == "ParkHeldMaterial":
            if len(attached) != 1 or next(iter(attached)) not in rt.materials:
                return out
            name = next(iter(attached))
            from . import held_material as hm
            hcfg = hm.putdown_config(rt)
            now = float(getattr(getattr(rt, "data", None), "time", 0.) or 0.)
            failed = hm.recent_failures(rt, name, now, hcfg) if hcfg["enabled"] else set()
            fails = hm.park_failures(rt, name) if hcfg["enabled"] else 0
            stuck = bool(hcfg["enabled"] and (failed or fails or own_stall_putdown(rt, aid, attached)))
            human = next((a.get("human") for a in getattr(rt, "actors", ()) if str(a["id"]) == str(aid)), None)

            def enough():
                return any(hm.destination_key(row) not in failed for row in out)

            def done():
                return hm.order_by_failures(out, failed)

            def local_putdowns():
                """Let go where it rests, set it straight down on the free support below, or (none untried) the
                escape set-down: nothing is carried sideways (smores.held_material)."""
                why = []
                rest = hm.held_material_rest(rt, name, human, hcfg, why=why)
                if rest is not None:
                    offer(dict(base, item=name, material=name, release_in_place=True, putdown_support_geom=int(rest),
                               putdown_support=rt.model.geom(int(rest)).name or None,
                               putdown_anchor=rt.pos(name).tolist()), [name],
                          "held ingredient still rests where it was picked",
                          "let go of this ingredient where it rests and free the hand; it stays where it was")
                else:
                    diagnostic["excluded"].append(dict(item=name, reason="no in-place release: " + "; ".join(why)))
                    why_below = []
                    below = hm.held_material_below(rt, name, human, hcfg, why=why_below)
                    if below is not None:
                        offer(dict(base, item=name, material=name, set_down_below=True,
                                   putdown_support_geom=below["geom"], putdown_support=below["geom_name"],
                                   putdown_target=below["target"], putdown_anchor=below["target"],
                                   putdown_descent_m=below["descent_m"]), [name],
                              "held ingredient is above a free support; its put-down was refused",
                              "lower this ingredient straight down onto the free support below and let go")
                    elif why_below:
                        diagnostic["excluded"].append(dict(item=name, reason="no straight set-down: "+"; ".join(why_below)))
                if not enough():
                    offer(dict(base, item=name, material=name, escape_set_down=True), [name],
                          "held ingredient cannot be carried off from where it is",
                          "ease it a few cm up and away, set it straight down on the free surface below and let go")

            if stuck and fails >= int(hcfg["max_park_failures"]):
                diagnostic["excluded"].append(dict(item=name, reason=(
                    f"{fails} consecutive put-down failures: only local put-downs are offered")))
                local_putdowns()
                return done()
            from .obstruction_adapter import SmoresObstructionAdapter
            actor = next(a for a in rt.actors if str(a["id"]) == str(aid))
            executor = actor.get("executor")
            if executor is None:
                diagnostic["excluded"].append(dict(item=name, reason="material parking geometry executor unavailable"))
                if stuck:
                    local_putdowns()
                return done()
            cfg = rt.package["runtime"].get("human_obstruction_recovery", {})
            adapter = SmoresObstructionAdapter(executor.adapter.skills, task, dict(base, material=name), cfg)
            supports = sorted({support for support, _, _ in ingredient_parking_cells(rt, aid, name)})
            for parking in adapter.parking_bindings(name, supports):
                offer(dict(base, **{key: value for key, value in parking.items() if key not in base}),
                      [name], "held ingredient needs a temporary support", "release this ingredient in an empty own-side dish cell")
            if out and (not stuck or enough()):
                return done()
            reasons = ["no measured free own-side ingredient-dish footprint"]
            owner = rt.materials[name].get("source_side")
            if owner and owner != actor["side"]:
                supports = sorted({support for support, _, _ in ingredient_parking_cells(rt, aid, name, side=owner)})
                rotation = adapter.skills.level_of(adapter.skills.rotation(name))
                spot = ("empty spot on the owner's ingredient mat" if (getattr(rt, "resolved", None) or {}).get(
                    "ingredient_mats") else "empty cell in the owner's ingredient dish")
                for parking in adapter.parking_bindings(name, supports):
                    if not adapter.outside_partner_bands(name, parking["park_target"], rotation):
                        continue
                    offer(dict(base, **{key: value for key, value in parking.items() if key not in base},
                               parking_tier="owner_dish", park_description=spot),
                          [name], "held ingredient needs a temporary support",
                          "release this ingredient in an empty cell of its owner's dish")
                if out and (not stuck or enough()):
                    return done()
                reasons.append("no free owner-side dish cell outside the partner work band")
            for parking in adapter.worktop_parking_bindings(name):
                offer(dict(base, **{key: value for key, value in parking.items() if key not in base}),
                      [name], "held ingredient needs a temporary support",
                      "release this ingredient on a free worktop area in the own work band")
            if stuck and not enough():
                local_putdowns()
            if not out:
                reasons.append("no free worktop area in the own work band")
                diagnostic["excluded"].append(dict(item=name, reason="; ".join(reasons)))
            return done()
        if task == "ParkHeldSkewer" and held is not None and set(attached) <= {
                rt.items[held]["skewer"], rt.items[held]["marshmallow"]} and (
                lift_refused_in_hand(rt, aid, held) or own_stall_putdown(rt, aid, attached)) and held_rod_resting(
                rt, held, self.actor(aid).get("human")):
            offer(dict(base, item=held, release_in_place=True),
                  [rt.items[held]["skewer"], rt.items[held]["marshmallow"]],
                  "held rod still lies where it was grasped; its lift was refused",
                  "let go of the rod where it lies and free the hand; it stays exactly as it was")
            return out
        if task == "ParkHeldSkewer":
            waiting = held_rod_wait_reason(self, aid, held if held and rt.roast_ok(held) else None)
            if waiting:
                diagnostic["excluded"].append(dict(item=held, reason=waiting))
                return out
            if held and rt.roast_ok(held):
                offer(dict(base, item=held), [rt.items[held]["skewer"], rt.items[held]["marshmallow"]],
                      "held cooked rod needs hands-free replanning", "park rod physically; retain its roast history")
            elif held and parkable_rod(rt, held) and own_stall_putdown(rt, aid, attached):
                offer(dict(base, item=held, raw_rod=True), [rt.items[held]["skewer"], rt.items[held]["marshmallow"]],
                      "held raw rod needs hands-free replanning",
                      "put the raw rod down in the put-down region; it stays unheated and can be toasted later")
            elif held and own_stall_putdown(rt, aid, attached):
                offer(dict(base, item=held, stall_putdown=True),
                      [rt.items[held]["skewer"], rt.items[held]["marshmallow"]],
                      "held rod has no other way out of the hand",
                      "put the rod down in the put-down region and free the hand")
            return out
        held_parked = (task == "RecoverReleasedSkewer" and held is not None
                       and held in getattr(rt, "parked_payloads", {})
                       and set(attached) <= {rt.items[held]["skewer"], rt.items[held]["marshmallow"]})
        if attached and not held_parked:
            return out
        if task == "RecoverReleasedSkewer":
            finished, settling = finished_or_settling_rods(rt)
            for key, it in sorted(rt.items.items()):
                if held_parked and key != held:
                    continue
                if key in finished or key in settling:
                    diagnostic["excluded"].append(dict(item=key, reason=(
                        "part of a completed s'more" if key in finished else
                        "rod still settling on its base; judge it once at rest")))
                    continue
                f = rt.facts(key, rt.attached())
                name = it["skewer"]
                slot = next((s for s, entry in rt.sandwiches.items() if entry["skewer"] == key), None)
                checks = rt.sandwich_facts(slot)["checks"] if slot else {}
                crooked = slot and (not rt.roast_ok(key) or not all(
                    checks.get(k, False) for k in ("marsh", "axis_horizontal", "mounted_geometry", "slot_xy")))
                displaced = (it["phase"] != "discarded" and not f["on_rack_geometry"] and slot is None
                             and (it["phase"] != "supply" or f["out_of_holder"]))
                if not (crooked or displaced):
                    continue
                conflict = partner_conflict(rt, aid, [name, it["marshmallow"]])
                if conflict:
                    diagnostic["excluded"].append(dict(item=key, reason=conflict))
                    continue
                if f["skewer_held"] and not held_parked:
                    continue
                refused_at = (getattr(rt, "lift_refused_poses", None) or {}).get(key)
                if refused_at is not None and not held_parked:
                    if float(np.linalg.norm(rt.pos(name) - np.asarray(refused_at, float))) < .01:
                        diagnostic["excluded"].append(dict(item=key, reason=(
                            "its lift from where it lies was refused and it was let go there; leave it until it moves")))
                        continue
                    rt.lift_refused_poses.pop(key, None)
                parked = getattr(rt, "parked_payloads", {}).get(key)
                if parked:
                    ready = any(not blockers for blockers in rod_receiving_bases(self, aid).values())
                    if not rt.roast_ok(key) and not rt.heat_started(key):
                        ready = raw_rod_toast_admitted(self, aid)
                    if held_parked:
                        stable, evidence = True, "held by this Human since its interrupted recovery"
                    else:
                        stable, evidence = parked_support_status(rt, key, rt.attached(), parked["binding"])
                    if not ready or not stable or rt.sessions.state[key] != parked["history"]:
                        diagnostic["excluded"].append(dict(item=key,
                            reason="parked rod waits for actual flat base and unchanged stable support",
                            base_ready=ready, parking=evidence))
                        continue
                if rt.pos(name)[2] < rt.surface-.04 or not f["mounted"]:
                    diagnostic["excluded"].append(dict(item=key, reason="below worktop or detached food unsupported"))
                    continue
                marsh = it["marshmallow"]
                if any(np.linalg.norm(rt.pos(n)[:2]-rt.pos(marsh)[:2]) < .07
                       and rt.placed(n, marsh, rt.attached())["satisfied"] for n in rt.materials):
                    diagnostic["excluded"].append(dict(item=key, reason="remove the exposed top layer first"))
                    continue
                resting = materials_resting_on(rt, [name, marsh])
                if resting:
                    diagnostic["excluded"].append(dict(item=key, resting_materials=resting,
                        reason="take off the food lying on this rod first: "+", ".join(resting)))
                    continue
                info = dict(base, item=key)
                if f["heated"]:
                    rack = int(f["rack_target"])
                    if rack not in self.rack_reach(aid):
                        diagnostic["excluded"].append(dict(item=key, reason="hot rod outside authored rack reach"))
                        continue
                    info.update(rack=rack, hot_recovery=True)
                if slot:
                    info["plate"] = slot
                restore = None if f["heated"] else restore_base(rt, key, slot)
                if restore is not None:
                    if max(float(rt.speed(name)), float(rt.speed(marsh))) >= RESTORE_SETTLED_SPEED_M_S:
                        diagnostic["excluded"].append(dict(item=key, reason="rod still moving; restore it once settled"))
                        continue
                    waiting = restore_wait_reason(rt, key, restore)
                    if waiting:
                        diagnostic["excluded"].append(dict(item=key, reason=waiting))
                        continue
                    info.update(plate=restore, restore_in_place=True)
                    offer(info, [name, marsh], "s'more rod knocked, rolled or tilted off its intact base",
                          "put this rod back on its own base in place; the s'more is whole again")
                    continue
                offer(info, [name, marsh], "released rod displaced or tilted; native support incomplete",
                      ("retrieve this rod into hand; then assemble if roast valid or continue heating if intact and underdone"
                       if rt.sessions.allow_underdone_reheat else
                       "retrieve this rod into hand; then assemble if roast valid, otherwise physically discard"))
        else:
            for slot, entry in sorted(rt.sandwiches.items()):
                facts = rt.sandwich_facts(slot)
                if facts["satisfied"]:
                    continue
                role = next((r for r in ("top", "chocolate", "bottom") if entry.get(r)), None)
                if role is None or (role != "top" and entry.get("skewer")):
                    continue
                name = entry[role]
                if rt.covered(name):
                    diagnostic["excluded"].append(dict(item=name, reason="layer covered by another ingredient"))
                    continue
                if role != "top" and facts["checks"].get(role):
                    continue
                if rt.pos(name)[2] < rt.surface-.04:
                    continue
                offer(dict(base, item=name, material=name, plate=slot, recovery_role=role), [name],
                      "incomplete or crooked assembly needs exposed layer removed",
                      "lift this single layer; retain it for reuse or temporary parking")
            for key, rod in sorted(rt.items.items()):
                valid = any(e.get("skewer") == key and rt.sandwich_facts(s)["satisfied"]
                            for s, e in rt.sandwiches.items())
                if valid:
                    continue
                for name, source in sorted(rt.materials.items()):
                    if source["kind"] != "cracker" or any(i["item"] == name for i in out):
                        continue
                    if rt.covered(name):
                        continue
                    if np.linalg.norm(rt.pos(name)[:2]-rt.pos(rod["marshmallow"])[:2]) > .07:
                        continue
                    if rt.placed(name, rod["marshmallow"], rt.attached())["satisfied"]:
                        offer(dict(base, item=name, material=name, recovery_role="top"),
                              [name, rod["skewer"], rod["marshmallow"]],
                              "released upper layer remains on a rod with an invalid support chain",
                              "lift this single layer; retain it for reuse or temporary parking")
            cfg = getattr(rt, "package", {}).get("runtime", {}).get("human_obstruction_recovery", {})
            from .recovery_motion import defective_materials
            for name, defect in defective_materials(rt, rt.attached()).items():
                if name in attached or rt.covered(name) or any(row["item"] == name for row in out):
                    continue
                if rt.pos(name)[2] < rt.surface-.04:
                    continue
                offer(dict(base, item=name, material=name, recovery_role="native_pose_defect", cause_evidence=defect),
                      [name], "native exposed layer is not a valid flat receiving layer",
                      "lift this material; level it in an ordinary Place or stable Park")
            if cfg.get("enabled"):
                from .obstruction_adapter import misplaced_exposed_materials
                for name in misplaced_exposed_materials(rt, aid, cfg):
                    if any(row["item"] == name for row in out):
                        continue
                    offer(dict(base, item=name, material=name, recovery_role="physical_obstruction"), [name],
                          "released exposed misplaced material discovered from physical geometry",
                          "lift this one material for reuse or stable temporary parking")
        return out

    def ground_mapping(self, aid, task, info):
        return dict(super().ground_mapping(aid, task, info), x=info["item"])

    def extra_facts(self, facts, attached):
        super().extra_facts(facts, attached)
        for actor in self.actors:
            aid = str(actor["id"])
            own = set(actor["human"].attached)
            current = actor.get("current")
            if current is None:
                for task in RECOVERY_TASKS:
                    for info in self.bind_repair(aid, dict(actor=aid, side=actor["side"], task=task), own, self.holding(aid)):
                        facts.add(("recovery_ready", aid, info["item"]))
            if current and current["task"] in RECOVERY_TASKS:
                info = self.binding_for_current(actor)
                if self.runtime.satisfied(current["task"], info["item"], attached, info)[0]:
                    facts.add(("recovery_effect", aid, info["item"]))


class RepairSkills:
    def material_phase_witness(self, name, phase):
        """Record actual preparation poses; this grants no native effect."""
        def record(h):
            rt = self.runtime
            grasp = h.attached.get(name)
            rt.events.append(dict(kind="human_material_phase_pose", t=float(self.data.time), item=name,
                phase=phase, position=self.position(name).tolist(), rotation=self.rotation(name).tolist(),
                held=grasp is not None, hand=None if grasp is None else grasp[0],
                relative_position=None if grasp is None else np.asarray(grasp[1]).tolist(),
                relative_rotation=None if grasp is None else np.asarray(grasp[2]).tolist(),
                actor_base_world=self.data.xpos[self.model.body("base").id].tolist(),
                scope="actual Human preparation pose; no goal or support credit"))
        return self.call(record)

    def material_lift(self, name):
        """Read the captured body pose at command time, never a wrist template."""
        target = self.object_to(name, lambda h: self.position(name)+np.array([0., 0., .08]),
                                object_rotation=lambda: self.rotation(name).copy())
        def lift(h):
            return {side: dict(axes, retain_stance=True) for side, axes in target(h).items()}
        return lift

    def material_parking_step(self, name, target, rotation, binding):
        """Use the existing payload-corner IK contract above a measured floor.

        Weighted IK may put the food below its requested descent endpoint.
        The2mm floor margin covers solve_clear's existing1mm tolerance; the
        ordinary swept-geometry admission and native support dwell still run.
        """
        step = self.object_to(name, target, object_rotation=rotation)
        if binding.get("parking_geometry") != "measured_level_receiving_floor":
            return step
        rt = self.runtime
        geoms = rt.support.support_geoms(rt, binding["park_support"])
        if "park_floor_geom" in binding:
            geoms = geoms & {binding["park_floor_geom"]}
        if not geoms:
            raise SkillError("material parking requires its actual receiving floor")
        tops = []
        for geom in geoms:
            r = rt.data.geom_xmat[geom].reshape(3, 3)
            center = rt.data.geom_xpos[geom]+r@rt.model.geom_aabb[geom, :3]
            tops.append(float(center[2]+np.abs(r[2])@rt.model.geom_aabb[geom, 3:]))
        return self.clear_of(step, name, max(tops)+.002)

    def _plan(self, task, item, binding):
        if task not in RECOVERY_TASKS:
            return super()._plan(task, item, binding)
        rt = self.runtime
        name = binding.get("material") or rt.items[item]["skewer"]
        hand = self.human.attached[name][0] if name in self.human.attached else (
            self.band.food_hand if name in rt.materials else self.band.rod_hand)

        def guard(h):
            names = binding.get("recovery_context") or ([name] if name in rt.materials else [name, rt.items[item]["marshmallow"]])
            reason = partner_conflict(rt, binding["actor"], names, binding.get("resources", ()))
            if reason == "Robot is contacting the target" and binding.get("release_in_place") and name in rt.materials:
                reason = None
            if reason:
                raise SkillError(reason)

        if task in ("RecoverReleasedSkewer", "TakeOffSmoresLayer"):
            if name not in rt.materials:
                ends = {end: self.site(name+"_"+end) for end in ("grasp", "grasp_tip")}
                base_xy = self.data.xpos[self.model.body("base").id, :2]
                self.grip_site[name] = min(ends, key=lambda end: np.linalg.norm(ends[end][:2]-base_xy))
                binding["recovery_grip_site"] = self.grip_site[name]
                self.human.grab_points[name] = lambda: (
                    self.site(name+"_"+self.grip_site[name])+self.rotation(name)[:, 0]*self.paddle_shift)
            else:
                self.human.grab_points[name] = lambda: self.position(name)+[0., 0., .004]
            from .grasp_compliance import prepare_recovery_pick
            contact_shift = dict(delta=np.zeros(3))
            grab = self.human.grab_points[name]
            self.human.grab_points[name] = lambda: grab()+contact_shift["delta"]
            def prepare_pick(h):
                guard(h)
                prepare_recovery_pick(self, name, hand, contact_shift)
            picking = self.safe_pick(name, hand, before_capture=prepare_pick)
            if name not in rt.materials:
                def orient(h):
                    guard(h)
                    wrist = self.carry_top_wrist(h, name, hand,
                                                lambda: self.human.grab_points[name]())
                    h.wrist_rotation[hand] = h.frame.rotation(wrist)
                    h._emit("recovery_pick_wrist", item=name, hand=hand,
                            grip_site=self.grip_site[name], wrist=wrist.tolist(),
                            source="ordinary rack-ready top pinch; open hand only")
                    prepare_recovery_pick(self, name, hand, contact_shift)

                picking = self.closed_pinch_supply_pick(
                    self.safe_pick(name, hand, before_capture=orient), name, hand)
            phases = self.flat_remove_plan(item, binding) if binding.get("hot_recovery") else [
                      *self.walk_to_work(lambda h: h.frame.point(self.human.grab_points[name]()), hand=hand, grasp=True),
                      self.call(guard), *picking,
                      self.steps("lift single recovery target clear of its support", [
                          self.material_lift(name)], item=name,
                          source_material_lift=name in rt.materials, initial_support_lift=name in rt.materials),
                      self.dwell("recovery target held clear", self.satisfied(task, item, binding), .1, 1.)]
            if binding.get("restore_in_place") and not binding.get("hot_recovery"):
                phases = phases[:-2]
            elif not binding.get("hot_recovery") and name in self.human.attached:
                phases = [p for p in phases if p.get("kind") in ("steps", "hold")
                          and p.get("name") in ("lift single recovery target clear of its support",
                                                "recovery target held clear")]
        elif task == "ParkHeldSkewer" and binding.get("release_in_place"):
            skewer = rt.items[item]["skewer"]
            hand = self.human.attached[skewer][0]
            phases = [self.call(lambda h: setattr(h, "retract", False)),
                      self.steps("let go of the rod where it lies", [grip(holder(skewer), 1.0)], item=skewer),
                      self.steps("withdraw empty hand from the rod", [up(lambda h: hand, .10)]),
                      self.call(lambda h: setattr(h, "retract", True)),
                      self.dwell("rod left at rest where it lay", self.satisfied(task, item, binding), .5, 3.)]
        elif task == "ParkHeldMaterial" and (binding.get("release_in_place") or binding.get("set_down_below")
                                              or binding.get("escape_set_down")):
            from cooke.human.human_skills import to_point
            from .held_material import away_from_robot, putdown_config
            pcfg = putdown_config(rt)
            withdraw = float(pcfg["withdraw_m"])
            hand = self.human.attached[name][0]
            phases, ease = [], {}

            def ease_point(h, rise, away=1.):
                if "dir" not in ease:
                    geoms = (getattr(self.human, "hand_geoms", None) or {}).get(hand, ())
                    _, gap = away_from_robot(rt, geoms, float(pcfg["robot_side_clearance_m"]))
                    start = h.frame.world_point(h.body.pinch(hand)).copy()
                    own = np.r_[self.data.xpos[self.model.body("base").id][:2] - start[:2], 0.]
                    norm = float(np.linalg.norm(own))
                    direction = own / norm if gap is not None and norm > 1e-6 else np.zeros(3)
                    ease.update(dir=direction, gap=gap, start=start)
                    rt.events.append(dict(kind="human_putdown_ease", t=float(rt.data.time), item=name,
                                          robot_gap_m=gap, direction=direction.tolist()))
                return ease["start"] + ease["dir"] * float(pcfg["ease_away_m"]) * away + np.array([0., 0., rise])
            if binding.get("set_down_below"):
                target = np.asarray(binding["putdown_target"], float)
                rotation = getattr(self, "level_keep_face", self.level_of)(self.rotation(name))

                def free_below(h):
                    if hasattr(rt, "robot_geometry_at") and rt.robot_geometry_at(
                            rt.food_polygon(name), float(target[2]) - .01, float(self.position(name)[2]) + .01):
                        raise SkillError("Robot geometry entered the descent below the held ingredient")
                phases += [self.call(free_below),
                           self.steps("lower held ingredient straight down onto the free support below",
                                      [self.object_to(name, lambda h: target, object_rotation=rotation)], item=name)]
            elif binding.get("escape_set_down"):
                from .held_material import begin_escape_pass, escape_direction, escape_landing
                rotation = getattr(self, "level_keep_face", self.level_of)(self.rotation(name))
                plan = {}

                def escape_point(h):
                    if "escape" not in plan:
                        horizontal, gap = escape_direction(rt, name, pcfg)
                        rise = float(pcfg["escape_rise_m"])
                        side = max(0., float(pcfg["escape_m"]) ** 2 - rise ** 2) ** .5
                        plan["escape"] = (np.asarray(self.position(name), float) + horizontal * side
                                          + np.array([0., 0., rise]))
                        rt.events.append(dict(kind="human_putdown_escape", t=float(rt.data.time), item=name,
                                              protected_gap_m=gap, target=plan["escape"].tolist(), goal_credit=False,
                                              scope="hidden Human-only correction of a held ingredient"))
                    return plan["escape"]

                def land(h):
                    target, mode = escape_landing(rt, name, self.human, pcfg)
                    if target is None:
                        raise SkillError("no admissible support below the held ingredient after its escape: " + mode)
                    plan["land"] = np.asarray(target, float)
                    binding["putdown_anchor"] = plan["land"].tolist()
                    rt.events.append(dict(kind="human_putdown_escape_landing", t=float(rt.data.time), item=name,
                                          mode=mode, target=plan["land"].tolist(), goal_credit=False))
                phases += [self.call(lambda h: begin_escape_pass(rt, self.human, name, pcfg)),
                           self.steps("ease held ingredient up and away",
                                      [self.object_to(name, escape_point, object_rotation=rotation)], item=name),
                           self.call(land),
                           self.steps("lower held ingredient onto the free support below",
                                      [self.object_to(name, lambda h: plan["land"], object_rotation=rotation)],
                                      item=name)]
            phases += [self.call(lambda h: setattr(h, "retract", False)),
                       self.steps("let go of the ingredient where it rests",
                                  [to_point(lambda h: ease_point(h, 0., away=0.), lambda h: hand, gripper=1.0)],
                                  item=name),
                       self.steps("withdraw empty hand from the ingredient",
                                  [to_point(lambda h: ease_point(h, .015, away=.5), lambda h: hand)]),
                       self.steps("withdraw empty hand clear of the Robot",
                                  [to_point(lambda h: ease_point(h, withdraw), lambda h: hand)]),
                       self.call(lambda h: setattr(h, "retract", True)),
                       self.dwell("ingredient left at rest on its support", self.satisfied(task, item, binding), .5, 3.)]
        elif task == "ParkHeldSkewer":
            phases = [p for p in self.flat_putdown_plan(item, binding)
                      if p.get("name") != "bring held rod to a neutral front pose"]
        else:
            target = np.asarray(binding["park_target"], float)
            rotation = getattr(self, "level_keep_face", self.level_of)(self.rotation(name))
            state = {}
            public = binding.get("public_material_parking", False)
            measured = binding.get("parking_geometry") == "measured_level_receiving_floor" and "park_floor_geom" in binding
            if public or measured:
                from .obstruction_adapter import SmoresObstructionAdapter
                cfg = rt.package["runtime"].get("human_obstruction_recovery", {})
                parking_adapter = SmoresObstructionAdapter(self, task, binding, cfg)

                def release_reason():
                    return parking_adapter.parking_release_reason(name, binding)

                def begin_parking(h):
                    h.release_checks[name] = release_reason

            def destination(index):
                def point(h):
                    if "start" not in state:
                        from .recovery_procedure import departure, own_side_direction
                        state["start"] = self.position(name).copy()
                        base = self.data.xpos[self.model.body("base").id]
                        prefix, above = departure(state["start"], target,
                            own_side_direction(state["start"], base), carry_clear_m=self.material_carry_clear_m)
                        state["raised"], state["above"] = prefix[-1][0], above
                    if index == 0:
                        return state["raised"]
                    if index == 1:
                        return state["above"]
                    return target+[0., 0., .001]
                return point

            from .finalization import HumanFinalization
            def release_pose():
                goal = target+[0., 0., .001]
                if (public or measured) and binding.get("park_floor_geom") is not None:
                    floor = parking_adapter.receiving_floor(int(binding["park_floor_geom"]))
                    if floor is not None:
                        low = min(box.bounds[0][2] for box in parking_adapter.transformed(name, np.zeros(3), rotation))
                        goal = np.r_[target[:2], floor[2]-low+.001]
                return goal, rotation

            finalization = HumanFinalization(self, name, target=release_pose, payload=(name,))
            if public or measured:
                cfg = rt.package["runtime"].get("skills") or {}
                finalization.translation_m = float(cfg.get("material_parking_final_alignment_max_translation_m", .02))
                finalization.rotation_deg = float(cfg.get("material_parking_final_alignment_max_rotation_deg", 5.))
                finalization.speed_m_s = float(cfg.get("material_parking_final_alignment_speed_m_s", .03))
            phases = [self.material_phase_witness(name, "before_object_lift"),
                      self.steps("raise held ingredient for parking", [self.material_lift(name)], item=name,
                                source_material_lift=True, initial_support_lift=True),
                      self.material_phase_witness(name, "after_object_lift_before_stance"),
                      self.steps("raise ingredient into own carry space", [
                          self.material_parking_step(name, destination(0), rotation, binding)], item=name),
                      dict(kind="stance", point=lambda h: target, side=lambda h: hand, max_step=.55),
                      self.material_phase_witness(name, "after_stance_before_carry"),
                      self.steps("carry held ingredient to empty ingredient dish", [
                          self.material_parking_step(name, destination(j), rotation, binding)
                          for j in (1, 2)], item=name),
                      self.call(lambda h: setattr(h, "retract", False)),
                      *finalization.phases(
                          self.steps("release parked ingredient", [grip(holder(name), 1.)], item=name),
                          self.steps("withdraw empty hand from parked ingredient", [up(lambda h: hand, .08)])),
                      self.call(lambda h: setattr(h, "retract", True)),
                      self.dwell("parked ingredient natively supported", self.satisfied(task, item, binding), .5, 3.)]
            if public or measured:
                from .recovery_segments import checked_steps
                phases = [self.call(begin_parking), *checked_steps(parking_adapter, phases,
                    original_task=task, original_item=item),
                    self.call(lambda h: h.release_checks.pop(name, None))]
        phases = [p for phase in phases for p in (self.call(guard), phase)]
        if task == "TakeOffSmoresLayer" and name in rt.materials:
            from .obstruction_adapter import SmoresObstructionAdapter
            from .recovery_segments import checked_steps
            cfg = rt.package["runtime"].get("human_obstruction_recovery", {})
            observed = dict(binding, material=name, plate=binding.get("plate", min(rt.sandwiches)))
            adapter = SmoresObstructionAdapter(self, "PlaceChocolate", observed, cfg)
            phases = checked_steps(adapter, phases, original_task=binding.get("original_task", task),
                                   original_item=item)
        elif task in ("RecoverReleasedSkewer", "TakeOffSmoresLayer"):
            from .obstruction_adapter import SmoresObstructionAdapter
            from .recovery_segments import checked_steps
            cfg = rt.package["runtime"].get("human_obstruction_recovery", {})
            adapter = SmoresObstructionAdapter(self, task, binding, cfg)
            phases = checked_steps(adapter, phases, original_task=task, original_item=item)
        if task == "RecoverReleasedSkewer" and binding.get("restore_in_place"):
            def note(h):
                h.__dict__.pop("_smores_payload_adapter", None)
                h._emit("human_restore_in_place", item=item, plate=int(binding["plate"]),
                        scope="re-seat a knocked rod on its intact base; no goal credit")
            phases = [*phases, self.call(note), *self.flat_assemble_plan(item, binding)]
        return phases
