"""Human rod adapter for serial park/clear/reacquire, with explicit board support.

Temporary support grants no discard/recipe credit. Automatic recovery remains
opt-in until its complete physical sequence has a native witness.
"""
from copy import deepcopy
from time import monotonic
from types import SimpleNamespace

import numpy as np

from cooke.runtime import wall_clock
from cooke.evaluation.placement import placement_status
from cooke.human.skill_contract import RecoveryPolicy, RecoveryProgress
from cooke.human.human_obstruction_recovery import HumanObstructionRecovery
from cooke.human.human_skills import SkillError
from .discard_motion import DiscardMotion, Scene, supported, overlaps
from .obstruction_adapter import SmoresObstructionAdapter
from .repair import RepairSkills, partner_conflict


def posture_regrasp_candidate(rejected, own_bodies):
    """One posture retry may help self-body/hand reach, not clear other actors."""
    for row in rejected:
        blocker = row.get("blocker", {})
        if blocker.get("type") == "actor" and blocker.get("body_id") in own_bodies:
            return True
        if row.get("failure_type") in ("stance", "native_motion_or_release_constraint") and any(
                phrase in row.get("reason", "") for phrase in ("unreachable", "hand target bound")):
            return True
    return False


class RodPutdownAdapter(SmoresObstructionAdapter):
    def __init__(self, motion, config):
        binding = dict(motion.binding, plate=min(motion.s.runtime.sandwiches))
        super().__init__(motion.s, motion.task, binding, config)
        self.motion = motion
        self.observed = {}
        for row in motion.budget.rejected:
            block = row.get("blocker", {})
            name = block.get("item")
            if block.get("type") in ("material", "skewer", "food") and name:
                self.observed[name] = self.runtime.pos(name).copy()

    def intended(self):
        return set(), set()

    def support_failure(self):
        return None

    def original_goal_boxes(self):
        m = self.motion
        rotation = m.authored_rotation()
        bottom = min(box.at(np.zeros(3), rotation).points()[:, 2].min() for box in m.scene.payload)
        center = np.r_[m.zone()["center_xy_m"], self.runtime.surface-bottom+m.drop_clearance_m]
        return self.transformed(self.item, center, rotation)

    def blockers(self, stage="pickup"):
        return [name for name, position in self.observed.items()
                if np.linalg.norm(self.runtime.pos(name)-position) < .03]

    def temporary_support(self):
        """The first actually vacant authored holder pose (see temporary_supports)."""
        support = next(self.temporary_supports(), None)
        if support is None:
            raise SkillError("physical obstruction: no_free_authored_holder_support")
        return support

    def temporary_supports(self):
        """Every actually vacant authored holder pose, supported at board height, in slot order.

        Board contact is intended only at its measured top, never along the
        approach. Actual release/load/stability remain separate witnesses.
        The rods were taken from these holders, so a held rod normally has a
        vacant one (in an H+R run the put-down region was full).
        """
        m, s, rt = self.motion, self.skills, self.runtime
        hand = self.human.holding(self.item)
        slots = s.resolved["sides"][s.band.side]["holder"]["slots"]
        board = next(row for row in s.resolved["skewer_boards"]
                     if row["name"].startswith(s.band.side+"_"))
        support_geoms = set(rt.support.support_geoms(rt, board["name"]))
        scene = Scene(s, m.item, hand, support_geoms)
        history = deepcopy(rt.sessions.state[m.item])
        terminal = {key: deepcopy(rt.items[m.item].get(key)) for key in ("phase", "outcome", "failure")}
        observations = self.binding["rod_support_candidates"] = []
        members = set(scene.carried)
        seating_requested = bool(self.config.get("human_holder_seating_enabled", False))
        approximation = dict(opt_in=seating_requested, activated=False, translation_m=0., rotation_deg=0.,
                             implementation="ordinary measured grasp/FK approach; no seating pose assignment")
        self.binding["holder_approximation"] = approximation
        for slot in slots[:self.config["max_support_candidates"]]:
            center = rt.world(np.asarray(slot["skewer_center_xyz_m"], float))
            axis = np.asarray(slot["axis_xyz"], float)
            z = np.array([0., 0., 1.])
            y = np.cross(z, axis); y /= max(np.linalg.norm(y), 1e-9)
            rotation = np.column_stack((axis, y, np.cross(axis, y)))
            pose = (center, rotation)
            ok, reason = supported(scene.payload, pose, scene.worktops, 0.)
            reason = reason if not ok else scene.obstacle(pose, allow_support_contact=True) or scene.landing(pose)
            reason = reason or partner_conflict(rt, self.actor, [self.item, board["name"]])
            reason = reason or ("held food approach crosses heat" if m.heat_crossing(m.snapshot(), pose) else None)
            reason = reason or (None if not rt.claims.conflicts(
                "actor:"+str(self.actor), ["parking/"+board["name"]+"/"+slot["name"]],
                ignore_owners=("item:"+m.item,)) else "holder reserved by another actor or parked rod")
            if not reason:
                for local in scene.payload:
                    payload = local.at(*pose)
                    for geom in scene.external:
                        if geom not in support_geoms and overlaps(payload, scene.box(geom, s.data)):
                            reason = "authored holder full payload occupied"
                            break
                    if reason:
                        break
            observations.append(dict(slot=slot["name"], center=center.tolist(),
                reason=str(reason) if reason else None, blocker=deepcopy(scene.last_blocker) if reason else None))
            if not reason:
                yield self._holder_support(slot, center, rotation, board, support_geoms, hand, members,
                                           history, terminal, approximation)

    def _holder_support(self, slot, center, rotation, board, support_geoms, hand, members, history, terminal,
                        approximation):
        m, s, rt = self.motion, self.skills, self.runtime

        def witness(h):
            if members & set(rt.attached()) or partner_conflict(rt, self.actor, members):
                return False
            if rt.sessions.state[m.item] != history or any(rt.items[m.item].get(k) != v for k, v in terminal.items()):
                return False
            live = Scene(s, m.item, hand, support_geoms)
            pose = (s.position(self.item), s.rotation(self.item))
            if not supported(live.payload, pose, live.worktops, 0.)[0] or live.obstacle(pose, allow_support_contact=True):
                return False
            if np.linalg.norm(pose[0][:2]-center[:2]) > .025:
                return False
            statuses = [placement_status(rt.model, rt.data, SimpleNamespace(body_id=rt.body(name)),
                released=True, required_support_geoms=support_geoms, history=rt.history) for name in sorted(members)]
            stable = all(rt.history.stable(rt.data, rt.body(name)) for name in members)
            ok = stable and any(status["satisfied"] for status in statuses)
            if ok:
                self.binding["rod_temporary_support_witness"] = dict(support=board["name"], slot=slot["name"],
                    members=sorted(members), native=statuses, heat_history_preserved=True,
                    terminal_state_preserved=True, original_task=m.task, goal_credit=False, approximation=approximation)
            return bool(ok)

        return dict(zone=dict(center_xy_m=center[:2].tolist(), size_xyz_m=[.03, .03, 0.],
                              lanes_xy_m=[center[:2].tolist()], rod_axis_xy=rotation[:2, 0].tolist(),
                              rod_end_past_table_y_m=0.), satisfied=witness,
                    release_center_z_m=float(center[2]+m.drop_clearance_m),
                    support_geoms=sorted(support_geoms), support=board["name"], cell=slot["name"])

    def parking_phases(self, name):
        if name != self.item:
            return super().parking_phases(name)
        temporary = self.temporary_support()
        self.current_temporary = temporary
        self.reserve(name, temporary["support"], temporary["cell"])
        binding = dict(self.motion.binding, original_task=self.motion.task,
                       segment_kind="supported_release", segment_index=1)
        return DiscardMotion(self.skills, self.motion.item, binding, temporary=temporary).phases()


class RodRecovery:
    def __init__(self, adapter):
        self.adapter, self.motion = adapter, adapter.motion
        self.task, self.item, self.info = self.motion.task, adapter.item, self.motion.binding
        self.progress = RecoveryProgress(RecoveryPolicy("motion", max_attempts=1,
            active_time_s=adapter.config["world_time_s"], max_clearances=adapter.config["max_clearances"]))
        self.obstruction = HumanObstructionRecovery(adapter, self, adapter.config)
        self.moving_blocker = None
        self.started_world = float(adapter.runtime.data.time)
        self.started_wall = monotonic()
        self.history = {self.motion.item: deepcopy(adapter.runtime.sessions.state[self.motion.item])}
        self.preview_wall_cap = float(adapter.config.get("compound_preview_wall_s", 120.))
        self.preview_count_cap = int(adapter.config.get("compound_previews", 64))
        if not 0 < self.preview_wall_cap <= 300. or not 0 < self.preview_count_cap <= 128:
            raise ValueError("compound recovery planning limits must be finite and bounded")
        self.cancelled = None

    def available(self, item):
        return partner_conflict(self.adapter.runtime, self.adapter.actor, [item])

    def can_retry_effect(self, evaluation):
        return False

    def log(self, branch, **details):
        row = dict(branch=branch, t=float(self.adapter.runtime.data.time), **details)
        self.info.setdefault("rod_clearance_events", []).append(row)
        self.adapter.human._emit("rod_obstruction_recovery", **row)

    def retry(self, human, reason, now):
        return bool(self.obstruction.retry(human, reason, now))

    def guard(self):
        rt = self.adapter.runtime
        rows = self.info.get("preview_profiles", [])+self.adapter.binding.get("segment_previews", [])
        wall = sum(float(row.get("wall_s", 0.)) for row in rows)
        self.info["compound_budget"] = dict(previews=len(rows), preview_wall_s=wall,
            elapsed_wall_s=monotonic()-self.started_wall,
            elapsed_world_s=float(rt.data.time)-self.started_world,
            max_preview_wall_s=self.preview_wall_cap, max_previews=self.preview_count_cap,
            max_world_s=float(self.adapter.config["world_time_s"]))
        reason = self.cancelled or self.available(self.item)
        if any(rt.sessions.state[key] != value for key, value in self.history.items()):
            reason = "compound_original_heat_history_changed"
        if float(rt.data.time)-self.started_world >= float(self.adapter.config["world_time_s"]):
            reason = "compound_world_budget"
        if wall_clock.expired("smores_preview", wall, self.preview_wall_cap) or len(rows) >= self.preview_count_cap:
            reason = "compound_preview_budget"
        if reason:
            self.cancel(str(reason))
            raise SkillError(str(reason))

    def cancel(self, reason):
        if self.cancelled or getattr(self, "completed", False):
            return
        self.cancelled = reason
        from cooke.human.human_recovery_pair_lease import release_human_recovery_pair_lease
        release_human_recovery_pair_lease(self.adapter.human, reason)
        self.adapter.human.queue.clear()
        self.adapter.human.frames = []
        self.adapter.human.events = []
        for hand in self.adapter.human.body.held:
            self.adapter.human.body.held[hand] = next((name for name, grasp in self.adapter.human.attached.items()
                                                     if grasp[0] == hand), None)
        temporary = getattr(self.adapter, "current_temporary", None)
        rt = self.adapter.runtime
        if temporary and self.item not in self.adapter.human.attached and temporary["satisfied"](self.adapter.human):
            rt._reserve("item:"+self.motion.item,
                ["parking/"+temporary["support"]+"/"+str(temporary["cell"])], "occupancy",
                float(rt.data.time), "compound_support", ignore_owners=("actor:"+self.adapter.actor,))
            self.log("interrupted_native_support_retained", support=temporary["support"],
                     cell=temporary["cell"], scope="current_segment", goal_credit=False)
        self.log("compound_cancelled", reason=reason, goal_credit=False)

    guard_before_physics = guard

    def make_phases(self):
        s, m, rt = self.adapter.skills, self.motion, self.adapter.runtime
        self.guard()
        binding = dict(m.binding, task="RecoverReleasedSkewer", initial_position=rt.pos(self.item).tolist(),
            recovery_context=sorted(m.scene.carried), intended_effect="reacquire original temporarily parked rod")
        reacquire = [] if self.item in s.human.attached else s.continuation(
            RepairSkills._plan(s, "RecoverReleasedSkewer", m.item, binding))
        def acquired(h):
            self.guard()
            if self.item not in h.attached:
                raise SkillError("compound same original rod native recapture missing")
            rt._drop("item:"+m.item, "compound_support", float(rt.data.time), "actual same-rod recapture")
            self.log("same_original_reacquired", actual_grasp=deepcopy(h.attached[self.item]),
                     scope="current_segment", final_effect_pending=True, goal_credit=False)
        m.budget = type(m.budget)()
        m.used.clear()
        return [*reacquire, s.call(acquired), *m.phases()]

    make_held_phases = make_phases


def start_rod_clearance(motion, human):
    config = motion.s.runtime.package["runtime"].get("human_obstruction_recovery", {})
    if not config.get("enabled") or not config.get("rod_clearance_enabled", False):
        return None
    adapter = RodPutdownAdapter(motion, config)
    clearable = any(adapter.unavailable(name) is None for name in adapter.observed)
    posture = not clearable and posture_regrasp_candidate(motion.budget.rejected, motion.scene.own_bodies)
    if not adapter.observed and not posture:
        motion.binding["rod_clearance_unavailable"] = "no supported movable-material blocker in observed failed routes"
        return None
    try:
        adapter.temporary_support()
    except SkillError as exc:
        motion.binding["rod_clearance_unavailable"] = str(exc)
        motion.binding["rod_support_candidates"] = adapter.binding.get("rod_support_candidates", [])
        return None
    recovery = RodRecovery(adapter)
    motion.recovery = recovery
    motion.cleanup(human)
    human.skill_recovery = recovery
    if posture:
        if not recovery.progress.begin("supported_regrasp", "measured self-body/native posture refusal", retry=True):
            return None
        recovery.log("supported_regrasp_started", original_task=motion.task, original_item=motion.item,
                     initial_budget=deepcopy(vars(motion.budget)), clears_other_objects=False)
        recovery.obstruction.started = float(adapter.runtime.data.time)

        def reacquire(h):
            recovery.guard()
            recovery.log("supported_park_complete", support=adapter.binding.get("rod_temporary_support_witness"))
            h.queue[:0] = recovery.make_phases()

        human.queue = [*adapter.parking_phases(adapter.item), motion.s.call(reacquire)]
        return recovery
    recovery.obstruction.inspect(human)
    return recovery
