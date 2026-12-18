"""Shared hook contract for the Grill s'mores task family.

Frozen extension points used by ``smores_base`` (task 1) and ``smores_flat`` (the benchmark task).

Everything here is pure Python (stdlib only) so it is testable without MuJoCo. MuJoCo-facing code lives in
``tasks/smores/runtime.py`` / ``tasks/smores/skills.py`` and receives these objects by composition.

Hooks:

* :class:`TaskSpec` + :func:`register_task` / :func:`get_task` — task registry. A task module registers itself on
  import; :data:`TASK_MODULES` maps task_id -> module so runners dispatch without importing every task.
* :class:`SceneInterface` — logical scene keys (rack positions, supplies, assembly slots, ...) resolved to real
  body/site/weld names from the task ``runtime.yaml`` ``scene_interface`` templates; missing names fail before a run.
* :class:`SupportProvider` — what the bottom cracker of assembly slot p rests on (task 1: the plate floor;
  task 2: the turner blade), the live slot targets and extra per-slot goal checks.
* :class:`ThermalExtension` + :class:`ThermalComposite` — optional extra heated items (task 2 chocolate) next to the
  unchanged B marshmallow runtime; separate versioned snapshot sections.
* :class:`CapabilityHook` — which actor kinds may run which atomics (e.g. ``robot_turner_capability``).
* :class:`ClaimManager` — all-or-nothing multi-key reservation with per-key capacity; transient (atomic) vs
  occupancy (physical) leases.
* :class:`RackLine` — continuous rack: authored target positions along the apex line, footprint intervals,
  neighbour conflict edges only where swept footprints overlap, the centre hold interval excluded for skewers.
* :class:`HeatSessionTracker` — physical heat intervals, exit latches and task reheat admission,
  ``roast_ok_at_exit``.
"""

from __future__ import annotations

import copy
import importlib
import string
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

HOOK_CONTRACT_VERSION = "grill_task_hooks/1"


class InterfaceError(ValueError):
    """A required scene name or count is missing; raised before any physics step."""


class ClaimConflict(RuntimeError):
    """A reservation could not be granted; nothing was reserved."""

    def __init__(self, message, conflicts=()):
        super().__init__(message)
        self.conflicts = tuple(conflicts)


@dataclass(frozen=True)
class TaskSpec:
    """One registered task. Factories are called by the runner with keyword arguments only.

    ``runtime_factory(model=, data=, resolved=, surface=, spec=, N=, K=, sides=)`` -> runtime
    ``rules_factory(runtime=, actors=, spec=)`` -> ObservedTaskRules subclass
    ``skills_factory(model=, data=, resolved=, surface=, human=, runtime=, band=, mirror_models=, spec=)``
    ``support_factory(resolved=, spec=)`` -> SupportProvider
    ``thermal_extensions``: factories ``(model=, data=, resolved=, runtime=, spec=)`` -> ThermalExtension
    ``verifier(run_dir, episode, args)`` -> list of failure strings (empty = pass); task-specific checks only.
    """

    task_id: str
    task_dir: str
    scene_variant: str | None
    runtime_factory: Callable
    rules_factory: Callable
    skills_factory: Callable
    support_factory: Callable
    policy_factory: Callable | None = None
    thermal_extensions: tuple = ()
    capabilities: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    verifier: Callable | None = None
    base_task_id: str | None = None
    notes: str = ""
    recoverable_atomics: tuple = ("PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker")
    recovery_factory: Callable | None = None
    supply_need_per_side: Callable | None = None
    presentation: Callable | None = None
    replay_plugins: tuple = ()


TASK_REGISTRY: dict[str, TaskSpec] = {}

TASK_MODULES = {
    "smores_base": "cooke.tasks.smores.rules",
    "smores_flat": "cooke.tasks.smores.task",
}


def register_task(spec: TaskSpec, *, replace: bool = False) -> TaskSpec:
    if not isinstance(spec, TaskSpec):
        raise TypeError("register_task expects a TaskSpec")
    if spec.task_id in TASK_REGISTRY and not replace and TASK_REGISTRY[spec.task_id] is not spec:
        raise ValueError(f"task {spec.task_id!r} already registered")
    if spec.base_task_id is not None and spec.base_task_id == spec.task_id:
        raise ValueError("a task cannot be its own base")
    TASK_REGISTRY[spec.task_id] = spec
    return spec


def get_task(task_id: str) -> TaskSpec:
    if task_id not in TASK_REGISTRY:
        module = TASK_MODULES.get(task_id)
        if module is None:
            raise KeyError(f"unknown Grill task {task_id!r}; known: {sorted(TASK_MODULES)}")
        try:
            importlib.import_module(module)
        except ImportError as exc:
            raise KeyError(f"task {task_id!r} module {module} not importable: {exc}") from exc
        if task_id not in TASK_REGISTRY:
            raise KeyError(f"module {module} did not register {task_id!r}")
    return TASK_REGISTRY[task_id]


INTERFACE_TEMPLATES = {
    "skewer": ("side", "k"),
    "marshmallow": ("side", "k"),
    "preload_weld": ("side", "k"),
    "skewer_grasp_site": ("side", "k"),
    "marsh_mount_site": ("side", "k"),
    "rack_site": ("index", "key"),
    "assembly_site": ("index",),
    "assembly_support": (),
    "discard_support": (),
    "board": ("side",),
    "holder": ("side",),
    "heat_zone_site": (),
}
REQUIRED_RESOLVED = ("prefix", "rack", "sides", "skewers", "marshmallows", "plating_slots", "sources", "counts",
                     "skewer", "marshmallow", "discard")


def _fields(template: str) -> set:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


@dataclass
class SceneInterface:
    """Real names for logical keys. ``templates`` from runtime.yaml; ``resolved`` is the resolved scene layout."""

    templates: Mapping[str, str]
    resolved: Mapping[str, Any]
    prefix: str = ""

    def __post_init__(self):
        missing = [key for key in REQUIRED_RESOLVED if key not in self.resolved]
        if missing:
            raise InterfaceError(f"resolved layout lacks {missing}")
        self.prefix = self.prefix or str(self.resolved["prefix"])
        for key, template in self.templates.items():
            if key not in INTERFACE_TEMPLATES:
                raise InterfaceError(f"unknown scene_interface key {key!r}")
            extra = _fields(str(template)) - {f.split(":")[0] for f in INTERFACE_TEMPLATES[key]}
            if extra:
                raise InterfaceError(f"scene_interface.{key}: unknown fields {sorted(extra)}")
        for key in ("skewer", "marshmallow", "preload_weld"):
            if key not in self.templates:
                raise InterfaceError(f"scene_interface.{key} is required")

    def name(self, key: str, prefixed: bool = False, **fields) -> str:
        if key not in self.templates:
            raise InterfaceError(f"scene_interface.{key} not configured")
        out = str(self.templates[key]).format(**fields)
        return self.prefix + out if prefixed else out

    def loaded_items(self) -> list[dict]:
        """Every preloaded skewer of the resolved layout with its logical identity."""
        rows = []
        marsh = {m["name"]: m for m in self.resolved["marshmallows"]}
        for sk in self.resolved["skewers"]:
            side = sk["side"]
            k = int(str(sk["name"]).rsplit("_", 1)[1])
            m_name = self.name("marshmallow", side=side, k=k)
            if sk["name"] != self.name("skewer", side=side, k=k) or m_name not in marsh:
                raise InterfaceError(f"skewer {sk['name']} does not match scene_interface templates")
            rows.append(dict(side=side, k=k, skewer=sk["name"], marshmallow=m_name,
                             weld=self.name("preload_weld", side=side, k=k), spare=bool(sk.get("spare", False))))
        return rows

    def check_counts(self, N: int, K: int, sides: Iterable[str], spares_per_side: int,
                     need_per_side: int | None = None, crackers_per_smore: int = 2) -> dict:
        """``need_per_side`` overrides the per-side loaded-rod requirement (default N + spares; task 1 meaning).

        ``crackers_per_smore``: 2 for the full recipe, 1 without the top-cracker layer."""
        res = self.resolved
        counts = dict(res["counts"])
        rack = list(res["rack"]["slots"])
        report = dict(rack_positions=len(rack), assembly_slots=len(res["plating_slots"]))
        if len(rack) < K:
            raise InterfaceError(f"K={K} but the scene has {len(rack)} rack positions")
        if len(res["plating_slots"]) < N:
            raise InterfaceError(f"N={N} but the scene has {len(res['plating_slots'])} assembly slots")
        items = self.loaded_items()
        for side in sides:
            mine = [it for it in items if it["side"] == side]
            report[f"loaded_{side}"] = len(mine)
            need = N + spares_per_side if need_per_side is None else int(need_per_side)
            report[f"loaded_need_{side}"] = need
            if len(mine) < need:
                raise InterfaceError(f"{side}: {len(mine)} loaded skewers < required {need} per side")
            srcs = [s for s in res["sources"] if s["source_side"] == side]
            crackers = sum(s["kind"] == "cracker" for s in srcs)
            chocolates = sum(s["kind"] == "chocolate" for s in srcs)
            report[f"crackers_{side}"], report[f"chocolates_{side}"] = crackers, chocolates
            if crackers < crackers_per_smore * N or chocolates < N:
                raise InterfaceError(f"{side} supply holds {crackers} crackers / {chocolates} chocolates for N={N}")
        report["counts"] = counts
        return report

    def check_model(self, has_body: Callable[[str], bool], has_equality: Callable[[str], bool],
                    has_site: Callable[[str], bool] | None = None, sides: Iterable[str] = ("human", "robot")) -> dict:
        """Existence check against a compiled model (callables keep this module MuJoCo-free)."""
        missing = []
        items = [it for it in self.loaded_items() if it["side"] in tuple(sides)]
        for it in items:
            for kind in ("skewer", "marshmallow"):
                if not has_body(self.prefix + it[kind]):
                    missing.append(("body", it[kind]))
            if not has_equality(self.prefix + it["weld"]):
                missing.append(("equality", it["weld"]))
            if has_site is not None and "skewer_grasp_site" in self.templates:
                site = self.name("skewer_grasp_site", side=it["side"], k=it["k"])
                if not has_site(self.prefix + site):
                    missing.append(("site", site))
        for src in self.resolved["sources"]:
            if not has_body(self.prefix + src["name"]):
                missing.append(("body", src["name"]))
        if missing:
            raise InterfaceError(f"scene lacks {len(missing)} required names, first {missing[:5]}")
        return dict(checked_items=len(items), checked_sources=len(self.resolved["sources"]))


class SupportProvider:
    """What each assembly layer rests on. Subclass for task 2 (turner blade).

    The runtime calls these; rules/skills never hard-code ``plating_tray_floor``.
    """

    name = "abstract"

    def bottom_support(self, slot: int) -> str:
        """Logical support name for the bottom cracker of ``slot`` (resolved by the runtime to geoms)."""
        raise NotImplementedError

    def support_geoms(self, runtime, support: str) -> set:
        """Geom ids that count as support for ``support``; default: the runtime's own lookup."""
        return runtime.support_geoms(support)

    def slot_targets(self, runtime, slot: int) -> dict:
        """World targets for the layers of ``slot``: keys bottom, chocolate, mount, top, skewer_center, grasp."""
        raise NotImplementedError

    def slot_anchor_xy(self, runtime, slot: int):
        """Live xy used to recognise which slot an observed stack belongs to."""
        return self.slot_targets(runtime, slot)["mount"][:2]

    def extra_slot_checks(self, runtime, slot: int, entry: Mapping, attached) -> dict:
        """Additional native goal checks for ``slot`` (task 2: turner returned, blade inside tray, ...)."""
        return {}

    def describe(self) -> dict:
        return dict(provider=self.name)


class PlateFloorSupport(SupportProvider):
    """Task 1: the shared assembly plate floor; slot targets are the authored assembly coordinates."""

    name = "plate_floor"

    def __init__(self, floor_name: str = "plating_tray_floor"):
        self.floor_name = floor_name

    def bottom_support(self, slot: int) -> str:
        return self.floor_name

    def slot_targets(self, runtime, slot: int) -> dict:
        s = runtime.assembly_slots[int(slot)]
        return dict(bottom=runtime.world(s["bottom_cracker_xyz_m"]), chocolate=runtime.world(s["chocolate_xyz_m"]),
                    mount=runtime.world(s["mount_xyz_m"]), top=runtime.world(s["top_cracker_xyz_m"]),
                    skewer_center=runtime.world(s["skewer_center_xyz_m"]), grasp=runtime.world(s["grasp_xyz_m"]))

    def describe(self) -> dict:
        return dict(provider=self.name, floor=self.floor_name)


@dataclass
class ThermalContext:
    """Inputs an extension may use each control tick, after the native step and the marsh update."""

    t: float
    dt: float
    observed_supports: Mapping[str, Any]
    measured_holds: Mapping[str, Any]
    claims: Mapping[str, Any]
    frozen: bool = False


class ThermalExtension:
    """Optional extra heated items next to the marshmallow runtime (task 2 chocolate).

    Called once per control tick after ``GrillHeatRuntime.update``; never rewrites marsh dose/events.
    """

    name = "abstract"
    version = 0

    def update(self, ctx: ThermalContext) -> list:
        raise NotImplementedError

    def items(self) -> tuple:
        return ()

    def dose(self, item) -> float:
        raise NotImplementedError

    def judge(self, item) -> dict:
        raise NotImplementedError

    def record(self) -> dict:
        return {}

    def snapshot(self) -> dict:
        raise NotImplementedError

    def restore(self, snap: Mapping) -> None:
        raise NotImplementedError


class ThermalComposite:
    """B marsh runtime + registered extensions behind one facade (opt-in composition, B file unchanged).

    ``marsh`` is a ``smores.heat.GrillHeatRuntime`` (or any object with update/record/snapshot/restore).
    """

    SNAPSHOT_SCHEMA = "grill_thermal_composite/1"

    def __init__(self, marsh, extensions: Iterable[ThermalExtension] = ()):
        self.marsh = marsh
        self.extensions: dict[str, ThermalExtension] = {}
        for ext in extensions:
            self.add(ext)

    def add(self, ext: ThermalExtension) -> None:
        if not isinstance(ext, ThermalExtension):
            raise TypeError("extensions must subclass ThermalExtension")
        if ext.name in self.extensions or ext.name == "marsh":
            raise ValueError(f"thermal extension {ext.name!r} already registered")
        self.extensions[ext.name] = ext

    def update(self, dt: float, ctx_factory: Callable[[float], ThermalContext] | None = None) -> list:
        events = [dict(ev, component="marsh") for ev in self.marsh.update(dt)]
        if self.extensions:
            ctx = ctx_factory(dt) if ctx_factory else ThermalContext(t=0.0, dt=dt, observed_supports={},
                                                                      measured_holds={}, claims={})
            for name, ext in self.extensions.items():
                events += [dict(ev, component=name) for ev in ext.update(ctx)]
        return events

    def record(self) -> dict:
        row = dict(self.marsh.record())
        if self.extensions:
            row["extensions"] = {name: ext.record() for name, ext in self.extensions.items()}
        return row

    def snapshot(self) -> dict:
        return dict(schema=self.SNAPSHOT_SCHEMA, marsh=self.marsh.snapshot(),
                    extensions={name: dict(version=ext.version, state=ext.snapshot())
                                for name, ext in self.extensions.items()})

    def restore(self, snap: Mapping) -> None:
        if snap.get("schema") != self.SNAPSHOT_SCHEMA:
            raise ValueError(f"thermal snapshot schema {snap.get('schema')!r} != {self.SNAPSHOT_SCHEMA}")
        if set(snap.get("extensions", {})) != set(self.extensions):
            raise ValueError("thermal snapshot extensions differ from this runtime (fail closed)")
        for name, ext in self.extensions.items():
            part = snap["extensions"][name]
            if part["version"] != ext.version:
                raise ValueError(f"{name} snapshot version {part['version']} != {ext.version}")
        self.marsh.restore(snap["marsh"])
        for name, ext in self.extensions.items():
            ext.restore(snap["extensions"][name]["state"])


class CapabilityHook:
    """Actor-kind capability profile. ``profile`` maps actor kind -> {"allow": [...], "deny": {atomic: reason}}.

    Missing kind -> no atomics allowed. ``"*"`` in allow lists every atomic not denied. Capability limits are
    reported, never hidden: :meth:`allowed` returns the reason string.
    """

    def __init__(self, profile: Mapping[str, Mapping[str, Any]], atomics: Iterable[str]):
        self.atomics = tuple(atomics)
        self.profile = {kind: dict(allow=tuple(v.get("allow", ())), deny=dict(v.get("deny", {})),
                                   flags=dict(v.get("flags", {})))
                        for kind, v in profile.items()}

    def allowed(self, kind: str, atomic: str) -> tuple[bool, str]:
        if atomic not in self.atomics:
            return False, f"unknown atomic {atomic}"
        p = self.profile.get(kind)
        if p is None:
            return False, f"actor kind {kind!r} has no capability profile"
        if atomic in p["deny"]:
            return False, str(p["deny"][atomic])
        if "*" in p["allow"] or atomic in p["allow"]:
            return True, ""
        return False, f"{atomic} not in the {kind} capability profile"

    def flags(self, kind: str) -> dict:
        return dict(self.profile.get(kind, {}).get("flags", {}))

    def extend(self, kind: str, *, allow=(), deny=None, flags=None) -> "CapabilityHook":
        """New hook with extra atomics/limits (task 2 composes task 1's profile)."""
        prof = copy.deepcopy({k: dict(allow=list(v["allow"]), deny=v["deny"], flags=v["flags"])
                              for k, v in self.profile.items()})
        entry = prof.setdefault(kind, dict(allow=[], deny={}, flags={}))
        entry["allow"] = list(entry["allow"]) + list(allow)
        entry["deny"].update(deny or {})
        entry["flags"].update(flags or {})
        return CapabilityHook(prof, self.atomics)

    def with_atomics(self, atomics: Iterable[str]) -> "CapabilityHook":
        hook = CapabilityHook({}, tuple(dict.fromkeys([*self.atomics, *atomics])))
        hook.profile = copy.deepcopy(self.profile)
        return hook

    def describe(self) -> dict:
        return {k: dict(allow=list(v["allow"]), deny=dict(v["deny"]), flags=dict(v["flags"]))
                for k, v in self.profile.items()}


TRANSIENT, OCCUPANCY = "transient", "occupancy"


@dataclass
class Lease:
    lease_id: str
    owner: str
    keys: tuple
    kind: str
    t: float
    note: str = ""


class ClaimManager:
    """All-or-nothing reservation of string keys.

    * capacity per key (default 1; e.g. ``centre_hold`` capacity from the task config);
    * a lease is ``transient`` (atomic execution right, released at atomic end) or ``occupancy`` (physical
      occupancy such as a racked skewer, released only when the body has actually left);
    * an owner may hold the same key in several of its own leases (a transient claim on its own occupied rack
      position for RemoveFromRack) without consuming extra capacity;
    * ``shared_with_owner`` keys ignore other owners' occupancy only when explicitly listed by the caller.
    Deterministic: conflicts are reported sorted; lease ids are sequential.
    """

    SNAPSHOT_SCHEMA = "grill_claims/1"

    def __init__(self, capacity: Mapping[str, int] | None = None):
        self.capacity = dict(capacity or {})
        self.leases: dict[str, Lease] = {}
        self.history: list[dict] = []
        self._seq = 0

    def cap(self, key: str) -> int:
        for prefix, value in self.capacity.items():
            if key == prefix or (prefix.endswith("*") and key.startswith(prefix[:-1])):
                return int(value)
        return 1

    def holders(self, key: str) -> list[tuple[str, str]]:
        return sorted((lease.owner, lease.lease_id) for lease in self.leases.values() if key in lease.keys)

    def owners(self, key: str) -> set:
        return {owner for owner, _ in self.holders(key)}

    def conflicts(self, owner: str, keys: Iterable[str], *, ignore_lease: Iterable[str] = (),
                  ignore_owners: Iterable[str] = ()) -> list[dict]:
        ignore = set(ignore_lease)
        cooperating = set(ignore_owners)
        out = []
        for key in sorted(set(keys)):
            others = {lease.owner for lease in self.leases.values()
                      if key in lease.keys and lease.owner != owner and lease.lease_id not in ignore
                      and lease.owner not in cooperating}
            mine = any(key in lease.keys and lease.owner == owner and lease.lease_id not in ignore
                       for lease in self.leases.values())
            used = len(others) + (1 if mine else 0)
            if others and used + (0 if mine else 1) > self.cap(key):
                out.append(dict(key=key, holders=sorted(others), capacity=self.cap(key)))
        return out

    def reserve(self, owner: str, keys: Iterable[str], *, kind: str = TRANSIENT, t: float = 0.0,
                note: str = "", ignore_owners: Iterable[str] = ()) -> Lease:
        keys = tuple(sorted(set(keys)))
        if kind not in (TRANSIENT, OCCUPANCY):
            raise ValueError(f"lease kind {kind!r}")
        found = self.conflicts(owner, keys, ignore_owners=ignore_owners)
        if found:
            self.history.append(dict(event="denied", owner=owner, keys=list(keys), kind=kind, t=t, conflicts=found))
            raise ClaimConflict(f"{owner}: {found[0]['key']} held by {found[0]['holders']}", found)
        self._seq += 1
        lease = Lease(f"L{self._seq:05d}", str(owner), keys, kind, float(t), note)
        self.leases[lease.lease_id] = lease
        self.history.append(dict(event="granted", lease=lease.lease_id, owner=owner, keys=list(keys), kind=kind,
                                 t=t, note=note))
        return lease

    def release(self, lease_id: str, t: float = 0.0, reason: str = "") -> None:
        lease = self.leases.pop(lease_id, None)
        if lease is None:
            raise KeyError(f"unknown lease {lease_id}")
        self.history.append(dict(event="released", lease=lease_id, owner=lease.owner, keys=list(lease.keys), t=t,
                                 reason=reason))

    def release_keys(self, owner: str, keys: Iterable[str], kind: str, t: float = 0.0, reason: str = "") -> list:
        keys = set(keys)
        done = [lid for lid, lease in sorted(self.leases.items())
                if lease.owner == owner and lease.kind == kind and keys & set(lease.keys)]
        for lid in done:
            self.release(lid, t, reason)
        return done

    def occupied_keys(self, *, exclude_owner: str | None = None) -> set:
        return {key for lease in self.leases.values() if lease.owner != exclude_owner for key in lease.keys}

    def snapshot(self) -> dict:
        return dict(schema=self.SNAPSHOT_SCHEMA, seq=self._seq, capacity=dict(self.capacity),
                    leases=[dict(lease.__dict__, keys=list(lease.keys)) for lease in self.leases.values()],
                    history=copy.deepcopy(self.history))

    def restore(self, snap: Mapping) -> None:
        if snap.get("schema") != self.SNAPSHOT_SCHEMA:
            raise ValueError("claims snapshot schema mismatch")
        self._seq = int(snap["seq"])
        self.capacity = dict(snap["capacity"])
        self.leases = {row["lease_id"]: Lease(**dict(row, keys=tuple(row["keys"]))) for row in snap["leases"]}
        self.history = copy.deepcopy(list(snap["history"]))


@dataclass(frozen=True)
class RackPosition:
    index: int
    coord: float
    half_width: float


class RackLine:
    """Continuous rack: two parallel apex lines; skewers rest across both at any coordinate along them.

    The authored ``positions`` are targets, not physical grooves. Occupancy of a target is decided from where rods
    actually rest (``observed`` coordinates), so a rod resting between targets blocks every target it overlaps.
    Neighbour edges exist only when two footprints (plus ``clearance``) overlap. The ``centre`` interval is never
    a skewer target; task 2 claims it as ``centre_hold``.
    """

    def __init__(self, positions: Iterable[RackPosition], *, axis: int = 0, clearance: float = 0.01,
                 centre: tuple[float, float] | None = None, extent: tuple[float, float] | None = None):
        self.positions = tuple(sorted(positions, key=lambda p: p.index))
        if len({p.index for p in self.positions}) != len(self.positions):
            raise ValueError("duplicate rack position index")
        self.axis, self.clearance = int(axis), float(clearance)
        self.centre = None if centre is None else (float(centre[0]), float(centre[1]))
        self.extent = extent
        for p in self.positions:
            if self.centre and self._overlap((p.coord - p.half_width, p.coord + p.half_width), self.centre, 0.0):
                raise ValueError(f"rack position {p.index} overlaps the centre hold interval")
            if extent and not (extent[0] <= p.coord - p.half_width and p.coord + p.half_width <= extent[1]):
                raise ValueError(f"rack position {p.index} outside the rack extent {extent}")

    @classmethod
    def from_resolved(cls, resolved: Mapping, *, food_across_m: float, sag_clearance_m: float, clearance_m: float,
                      centre_half_m: float | None = None) -> "RackLine":
        rack = resolved["rack"]
        axis = 0 if abs(float(resolved.get("across_xy", [1.0, 0.0])[0])) >= 0.5 else 1
        half = food_across_m / 2 + sag_clearance_m
        positions = [RackPosition(int(s["index"]), float(s["axis_xyz_m"][axis]), half) for s in rack["slots"]]
        centre = None
        if rack.get("centre_free_x_m") is not None:
            c = float(rack["centre_free_x_m"])
            w = half if centre_half_m is None else centre_half_m
            centre = (c - w, c + w)
        return cls(positions, axis=axis, clearance=clearance_m, centre=centre)

    @staticmethod
    def _overlap(a, b, clearance):
        return a[0] - clearance < b[1] and b[0] - clearance < a[1]

    def interval(self, index: int) -> tuple[float, float]:
        p = self.position(index)
        return (p.coord - p.half_width, p.coord + p.half_width)

    def position(self, index: int) -> RackPosition:
        for p in self.positions:
            if p.index == int(index):
                return p
        raise KeyError(f"rack position {index}")

    def edges(self) -> list[tuple[int, int]]:
        """Neighbour pairs whose footprints overlap within the clearance (occupancy conflict graph)."""
        out = []
        for i, a in enumerate(self.positions):
            for b in self.positions[i + 1:]:
                if self._overlap(self.interval(a.index), self.interval(b.index), self.clearance):
                    out.append((a.index, b.index))
        return out

    def keys(self, index: int) -> list[str]:
        out = [f"rack/{int(index)}"]
        for a, b in self.edges():
            if int(index) in (a, b):
                out.append(f"rack-edge/{a}-{b}")
        return out

    def blocked_by(self, observed: Mapping[str, float], half_width: float | None = None) -> dict[int, list[str]]:
        """Targets overlapped by rods actually resting at ``observed`` {object: coordinate}."""
        out = {p.index: [] for p in self.positions}
        for name, coord in sorted(observed.items()):
            for p in self.positions:
                w = p.half_width if half_width is None else half_width
                if self._overlap((coord - w, coord + w), self.interval(p.index), self.clearance):
                    out[p.index].append(name)
        return out

    def nearest(self, coord: float) -> tuple[int, float]:
        best = min(self.positions, key=lambda p: (abs(p.coord - coord), p.index))
        return best.index, abs(best.coord - coord)

    def in_centre(self, coord: float, half_width: float) -> bool:
        return bool(self.centre) and self._overlap((coord - half_width, coord + half_width), self.centre, 0.0)

    def manifest(self) -> dict:
        return dict(axis=self.axis, clearance_m=self.clearance, centre=self.centre,
                    positions=[dict(index=p.index, coord_m=p.coord, half_width_m=p.half_width,
                                    interval_m=list(self.interval(p.index))) for p in self.positions],
                    conflict_edges=[list(e) for e in self.edges()])


EPS = 1e-9


class HeatSessionTracker:
    """Measured intervals with optional intact-underdone reheat admission.

    Input per control tick: ``heated`` {item: bool} as measured by the thermal runtime (B ``last_heated``) and the
    item's current dose. Exit dose is the dose at the first tick the item is measured outside the zone; the
    quantisation error is at most one control tick of exposure (recorded as ``tick_s``).
    """

    SNAPSHOT_SCHEMA = "grill_heat_sessions/2"

    def __init__(self, items: Iterable[str], success_s: float, fall_s: float, *, allow_underdone_reheat=False):
        self.items = tuple(items)
        self.success_s, self.fall_s = float(success_s), float(fall_s)
        self.allow_underdone_reheat = bool(allow_underdone_reheat)
        self.state = {i: dict(entry_t=None, exit_t=None, exit_dose=None, reentries=[], heated=False,
                              intervals=[], latest_exit_t=None, latest_exit_dose=None, violations=[], terminal=None)
                      for i in self.items}
        self.events: list[dict] = []

    def mark_unusable(self, item, reason, t):
        """Latch observed terminal evidence; never remove history or change physical state."""
        if self.state[item]["terminal"] is None:
            self.state[item]["terminal"] = dict(reason=str(reason), t=float(t))
            self.events.append(dict(kind="heat_material_unusable", item=item, reason=str(reason), t=float(t)))

    def recoverable_underdone(self, item) -> bool:
        s = self.state[item]
        d = s["latest_exit_dose"]
        return bool(self.allow_underdone_reheat and d is not None and d < self.success_s - EPS
                    and not s["heated"] and not self.violated(item) and s["terminal"] is None)

    def update(self, t: float, heated: Mapping[str, bool], doses: Mapping[str, float], tick_s: float,
               *, unusable: Mapping[str, str] | None = None) -> list:
        new = []
        for item in self.items:
            if unusable and item in unusable:
                self.mark_unusable(item, unusable[item], t)
            s, now = self.state[item], bool(heated.get(item, False))
            if now and not s["heated"]:
                first = s["entry_t"] is None
                admitted = s["terminal"] is None and (first or self.recoverable_underdone(item))
                interval = dict(entry_t=float(t), entry_dose=float(doses[item]), admitted=admitted,
                                exit_t=None, exit_dose=None)
                s["intervals"].append(interval)
                if first:
                    s["entry_t"] = float(t)
                    kind = "heat_session_started"
                else:
                    s["reentries"].append(float(t))
                    kind = "heat_reentry_admitted" if admitted else "reheat_violation"
                if not admitted:
                    s["violations"].append(float(t))
                new.append(dict(kind=kind, item=item, t=float(t), dose=float(doses[item]),
                                admitted=admitted, tick_s=tick_s))
            elif not now and s["heated"]:
                s["latest_exit_t"], s["latest_exit_dose"] = float(t), float(doses[item])
                s["intervals"][-1].update(exit_t=float(t), exit_dose=float(doses[item]))
                if s["exit_t"] is None:
                    s["exit_t"], s["exit_dose"] = float(t), float(doses[item])
                new.append(dict(kind="heat_exit", item=item, t=float(t), dose=float(doses[item]), tick_s=tick_s))
            s["heated"] = now
        self.events.extend(new)
        return new

    def started(self, item) -> bool:
        return self.state[item]["entry_t"] is not None

    def exited(self, item) -> bool:
        return self.state[item]["exit_t"] is not None

    def exit_dose(self, item):
        return self.state[item]["latest_exit_dose"]

    def violated(self, item) -> bool:
        return bool(self.state[item]["violations"])

    def roast_ok_at_exit(self, item, fallen: bool) -> bool:
        s = self.state[item]
        d = s["latest_exit_dose"]
        return (d is not None and self.success_s - EPS <= d < self.fall_s - EPS and not fallen
                and not s["heated"] and s["terminal"] is None and not self.violated(item))

    def outcome(self, item, fallen: bool) -> str:
        s = self.state[item]
        if fallen:
            return "failed_roast"
        if s["terminal"] is not None:
            return s["terminal"]["reason"]
        if self.violated(item):
            return "invalid_heat_history"
        if s["heated"] or s["latest_exit_dose"] is None:
            return "in_heat" if s["entry_t"] is not None else "unheated"
        return "roast_ok" if self.roast_ok_at_exit(item, fallen) else "underdone"

    def snapshot(self) -> dict:
        return dict(schema=self.SNAPSHOT_SCHEMA, allow_underdone_reheat=self.allow_underdone_reheat,
                    state=copy.deepcopy(self.state), events=copy.deepcopy(self.events))

    def restore(self, snap: Mapping) -> None:
        if (snap.get("schema") != self.SNAPSHOT_SCHEMA or set(snap["state"]) != set(self.items)
                or snap.get("allow_underdone_reheat") != self.allow_underdone_reheat):
            raise ValueError("heat session snapshot mismatch")
        self.state, self.events = copy.deepcopy(dict(snap["state"])), copy.deepcopy(list(snap["events"]))


REPICK, REPLACE, WASTE = "repick", "replace", "waste"


@dataclass(frozen=True)
class MaterialMeasure:
    """Native measurements of one released ingredient (gathered by the runtime)."""

    name: str
    in_supply: bool
    upright_cos: float
    settled: bool
    reachable_surface: bool
    in_discard: bool = False
    hot: bool = False


class MaterialRecovery:
    """Classify a released ingredient that is not in its supply tray nor counted in an assembly.

    Override ``is_hot`` / ``classify`` for task 2 (hot base -> waste). ``upright_min_cos`` 0.94 ~ 20 deg tilt
    (authored_initial). Intact: rigid bodies cannot break in this simulation, so intactness is not tested.
    """

    name = "cold_repick_or_replace"

    def __init__(self, upright_min_cos: float = 0.94):
        self.upright_min_cos = float(upright_min_cos)

    def is_hot(self, runtime, name) -> bool:
        return False

    def classify(self, m: MaterialMeasure) -> tuple[str, str]:
        if m.in_supply:
            return "in_supply", ""
        if m.hot:
            return WASTE, "heated piece: nobody touches it"
        if m.in_discard:
            return WASTE, "in discard"
        if not m.settled:
            return "moving", "not settled yet"
        if m.upright_cos < self.upright_min_cos:
            return WASTE, f"flipped or tilted (cos {m.upright_cos:.3f})"
        if not m.reachable_surface:
            return WASTE, "not on a reachable pick surface"
        return REPICK, "cold, upright and settled within reach"

    def describe(self) -> dict:
        return dict(policy=self.name, upright_min_cos=self.upright_min_cos)


class DropLedger:
    """Drops, their recovery (re-pick of the same piece or a new piece) and waste, with recovery times."""

    SNAPSHOT_SCHEMA = "grill_drops/1"

    def __init__(self):
        self.rows: list[dict] = []

    def open_drops(self, slot=None, role=None) -> list[dict]:
        return [r for r in self.rows if r["recovered_t"] is None
                and (slot is None or r["slot"] == slot) and (role is None or r["role"] == role)]

    def record(self, name: str, slot, role: str, t: float, state: str, reason: str, cause: str) -> dict:
        for r in self.rows:
            if r["name"] == name and r["recovered_t"] is None:
                r.update(state=state, reason=reason)
                return r
        row = dict(name=name, slot=slot, role=role, t_drop=float(t), state=state, reason=reason, cause=cause,
                   recovered_t=None, recovery=None, recovered_with=None, recovery_s=None)
        self.rows.append(row)
        return row

    def classify_again(self, name: str, state: str, reason: str) -> None:
        for r in self.rows:
            if r["name"] == name and r["recovered_t"] is None:
                r.update(state=state, reason=reason)

    def resolve(self, slot, role: str, t: float, material: str) -> list[dict]:
        """A placement of ``role`` on ``slot`` completed: close that slot/role's open drops."""
        done = []
        for r in self.open_drops(slot, role):
            r.update(recovered_t=float(t), recovered_with=material, recovery_s=float(t) - r["t_drop"],
                     recovery=REPICK if material == r["name"] else REPLACE)
            done.append(r)
        return done

    def summary(self) -> dict:
        times = [r["recovery_s"] for r in self.rows if r["recovery_s"] is not None]
        return dict(drops=len(self.rows), recovered=len(times),
                    repicks=sum(r["recovery"] == REPICK for r in self.rows),
                    replacements=sum(r["recovery"] == REPLACE for r in self.rows),
                    waste=sorted({r["name"] for r in self.rows if r["state"] == WASTE}),
                    open=len(self.open_drops()), recovery_s=times, total_recovery_s=sum(times),
                    rows=copy.deepcopy(self.rows))

    def snapshot(self) -> dict:
        return dict(schema=self.SNAPSHOT_SCHEMA, rows=copy.deepcopy(self.rows))

    def restore(self, snap: Mapping) -> None:
        if snap.get("schema") != self.SNAPSHOT_SCHEMA:
            raise ValueError("drop ledger snapshot schema mismatch")
        self.rows = copy.deepcopy(list(snap["rows"]))


def scene_path(path, default) -> Path:
    """The scene config to read; a missing historical default names itself (pass the scene's YAML explicitly)."""
    path = Path(path)
    if not path.is_file():
        hint = ""
        if path == default:
            hint = " (the historical default variant is not shipped: pass the scene's YAML explicitly)"
        raise FileNotFoundError(f"S'mores scene config {path} is missing{hint}")
    return path
