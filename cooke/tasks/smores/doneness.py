"""Marshmallow doneness (roasting) runtime and visuals for the first roasting task (not shipped).

Thermal semantics are those of the G2 task package and are READ at runtime from its single source of truth,
that task's ``runtime.yaml`` (+ ``task.yaml`` for S; ``SMORES_DONENESS_RUNTIME_YAML`` names it); nothing thermal is
hard-coded here. The formulas mirror that task's offline roast model (``make_thermal``, ``Thermal.stage``,
``quality_score``, ``episode_quality``) one to one. The S'mores benchmark uses only ``custom_text_to_data`` and the
visual geoms from this module (its heat model is ``smores.heat``).

Model
-----
* Heater always on at a constant level (``heater_power_rel``). Per item the exposure rate is
  ``power * overlap * exp(-(h - reference_height) / decay_length)`` where ``overlap`` is the fraction of the item's
  footprint inside the heat region (grate footprint) and ``h`` is the G2 groove height of the nearest groove plus the
  item's measured vertical offset from that groove's nominal rod axis. An item resting in a groove therefore gets
  exactly the G2 groove rate; lifting it decays the rate, moving it off the grate stops it. Heat bounds: heat
  exists only in the heater volume (inside the grate footprint, above the grill pan floor; above the grate top when the
  heater has no pan), and ``h`` is clamped at the lowest height an item can rest there (its centre lying on the grate,
  which a marshmallow cannot pass), so a dropped or knocked-off item roasts at that bounded rate instead of
  exp(+large) (hr-v4n-argon-team-001, 121.87 s: a loose marshmallow went raw -> melting in one tick). Such burns still count toward S.
* ``dose`` integrates that rate and never decreases. Stages from dose: raw -> browning -> golden -> burnt -> melting
  (thresholds: browning = reach * fraction, golden = reach, burnt = reach + hold, melting = burnt + melting_after).
* Overdone = an item that crossed ``burnt`` (melting comes later in the order, so it counts once). The (S+1)-th
  overdone item sets the task Fail flag at the moment it crosses ``burnt`` (task.yaml ``failure_conditions``).
* Quality (task.yaml ``quality_score``): golden = 100, earlier exit = 100 * dose / golden, overdone = not plated.

Visuals (written only when they change)
---------------------------------------
* Colour is a continuous function of dose: raw white, lerp to golden brown over browning, a slow deepening while
  golden (still golden), then darkening to burnt black between ``burnt`` and ``melting`` (eased so it reads quickly).
* Melting: ``melt_fraction`` grows from 0 to 1 over ``melt_full_after_s`` of dose past ``melting``; the marshmallow's
  visual skin shrinks and droops (world -Z), and pre-authored non-colliding residue beads on the grill pan floor under
  the groove the item hangs over become visible and grow with the melted amount (a fixed bead budget per groove; the
  amount beyond it is tallied as overflow, never drawn).
* The skin is a massless, non-colliding twin of the marshmallow's collision geom (which is made invisible). Physics
  of robot-relevant bodies is untouched; the only physical side effect is the documented melt detach: at
  ``detach_at_melt_fraction`` the human-side mount weld of that marshmallow is deactivated (see ``smores_observer.detach_melted``). Robot-side physics comes later from the skewer physics model.

Visual-only parameters (colours, shrink, bead budget, melt span) are not in runtime.yaml yet; they have authored
defaults in :class:`VisualParams` and are overridden by an optional ``thermal.visuals`` block in runtime.yaml.

Integration (one line in ``smores.roast_scene.build_scene`` after ``add_marsh_props(root, resolved, surface)``)::

    add_doneness_visual_geoms(root, resolved, surface)

and at runtime ``DonenessRuntime(model, data, resolved, surface).update(dt)`` once per control tick.
The pure-Python core (params, stages, colour, residue budget, quality, :class:`DonenessModel`) needs no MuJoCo.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
import hashlib
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

STAGES = ("raw", "browning", "golden", "burnt", "melting")
OVERDONE = ("burnt", "melting")
STAGE_EPS = 1e-7
RUNTIME_ENV = "SMORES_DONENESS_RUNTIME_YAML"
SKIN_SUFFIX = "_doneness_skin"
RESIDUE_TAG = "doneness_residue_"
EXPECTED = dict(model="constant_rate_irreversible_dose", overlap="exponential_height_decay")


def _val(entry):
    """Value of a provenance-wrapped entry ({value: x, provenance: ...}) or a bare value (as roast_model.val)."""
    return entry["value"] if isinstance(entry, dict) and "value" in entry else entry


def find_runtime_yaml(path=None) -> Path:
    configured = path or os.environ.get(RUNTIME_ENV)
    if not configured:
        raise FileNotFoundError(f"Supply the recorded doneness runtime YAML or set {RUNTIME_ENV}")
    runtime = Path(configured).resolve()
    if not runtime.is_file():
        raise FileNotFoundError(runtime)
    return runtime


@dataclass(frozen=True)
class VisualParams:
    """Visual-only knobs (provenance: authored, not calibrated). ``thermal.visuals`` in runtime.yaml overrides them."""

    raw_rgb: tuple = (0.98, 0.965, 0.91)
    golden_rgb: tuple = (0.80, 0.53, 0.22)
    golden_late_rgb: tuple = (0.70, 0.43, 0.16)
    burnt_rgb: tuple = (0.07, 0.035, 0.018)
    burnt_ease_power: float = 0.5
    melt_full_after_s: float = 15.0
    melt_min_radius_scale: float = 0.8
    melt_min_half_height_scale: float = 0.35
    melt_droop_fraction_of_height: float = 0.5
    swell_with_roast: bool = True
    residue_beads_per_groove: int = 6
    residue_items_to_fill: float = 1.0
    residue_rgb: tuple = (0.14, 0.07, 0.03)
    residue_half_size_m: tuple = (0.011, 0.008, 0.0025)
    residue_min_scale: float = 0.35
    residue_spacing_m: float = 0.011
    detach_at_melt_fraction: float = 0.3
    colour_quantum: float = 1.0 / 255.0
    size_quantum_m: float = 2e-5

    @classmethod
    def from_mapping(cls, mapping=None, **overrides):
        known = {f.name: f for f in fields(cls)}
        values = {}
        for key, raw in {**(mapping or {}), **overrides}.items():
            if key not in known:
                raise ValueError(f"unknown visual parameter {key!r}")
            value = _val(raw)
            values[key] = tuple(float(v) for v in value) if isinstance(value, (list, tuple)) else value
        return cls(**values)


@dataclass(frozen=True)
class DonenessParams:
    browning: float
    golden: float
    burnt: float
    melting: float
    heater_power_rel: float
    decay_length_m: float
    reference_height_m: float
    groove_heights_m: tuple
    burnt_tolerance: int
    golden_reach_s: float
    golden_hold_s: float
    visual: VisualParams = field(default_factory=VisualParams)
    source: dict = field(default_factory=dict)

    def stage(self, dose: float) -> str:
        d = dose + STAGE_EPS
        if d >= self.melting:
            return "melting"
        if d >= self.burnt:
            return "burnt"
        if d >= self.golden:
            return "golden"
        if d >= self.browning:
            return "browning"
        return "raw"

    def thresholds(self) -> dict:
        return {"browning": self.browning, "golden": self.golden, "burnt": self.burnt, "melting": self.melting}

    def groove_height(self, groove: int) -> float:
        heights = self.groove_heights_m
        return float(heights[min(max(groove, 0), len(heights) - 1)])

    def as_dict(self) -> dict:
        return dict(dose_thresholds=self.thresholds(), heater_power_rel=self.heater_power_rel,
                    decay_length_m=self.decay_length_m, reference_height_m=self.reference_height_m,
                    groove_heights_m=list(self.groove_heights_m), burnt_tolerance_S=self.burnt_tolerance,
                    golden_reach_s=self.golden_reach_s, golden_hold_s=self.golden_hold_s,
                    visual={f.name: getattr(self.visual, f.name) for f in fields(self.visual)}, source=self.source)

    @classmethod
    def from_runtime(cls, rt: dict, task: dict, golden_reach_s=None, golden_hold_s=None, visual=None, source=None):
        """Same derivation as ``roast_model.make_thermal`` (+ S from task.yaml)."""
        th = rt["thermal"]
        st, ov = th["stages"], th["overlap"]
        problems = []
        if th.get("model") != EXPECTED["model"]:
            problems.append(f"thermal.model {th.get('model')!r}")
        if ov.get("kind") != EXPECTED["overlap"]:
            problems.append(f"overlap.kind {ov.get('kind')!r}")
        if tuple(st.get("order", ())) != STAGES:
            problems.append(f"stages.order {st.get('order')!r}")
        if th.get("heater_always_on") is not True:
            problems.append("heater_always_on is not true")
        if problems:
            raise ValueError("runtime.yaml thermal semantics changed; update marsh_doneness: " + "; ".join(problems))
        reach = float(_val(st["golden_reach_s"]) if golden_reach_s is None else golden_reach_s)
        hold = float(_val(st["golden_hold_s"]) if golden_hold_s is None else golden_hold_s)
        burnt = reach + hold
        if isinstance(visual, VisualParams):
            vis = visual
        else:
            vis = VisualParams.from_mapping(th.get("visuals") or {}, **(visual or {}))
        params = cls(
            browning=reach * float(_val(st["browning_start_fraction_of_golden"])),
            golden=reach,
            burnt=burnt,
            melting=burnt + float(_val(st["melting_after_burnt_s"])),
            heater_power_rel=float(_val(th["heater_power_rel"])),
            decay_length_m=float(_val(ov["decay_length_m"])),
            reference_height_m=float(_val(ov["reference_height_m"])),
            groove_heights_m=tuple(float(h) for h in _val(ov["groove_heights_m"])),
            burnt_tolerance=int(_val(task["parameters"]["S"])),
            golden_reach_s=reach,
            golden_hold_s=hold,
            visual=vis,
            source=dict(source or {}),
        )
        if not 0 < params.browning < params.golden < params.burnt < params.melting:
            raise ValueError(f"stage thresholds not increasing: {params.thresholds()}")
        return params


def load_doneness_params(runtime_yaml=None, golden_reach_s=None, golden_hold_s=None, visual=None) -> DonenessParams:
    """Read runtime.yaml (and the task.yaml it names) and derive the doneness parameters."""
    path = find_runtime_yaml(runtime_yaml)
    text = path.read_text(encoding="utf-8")
    rt = yaml.safe_load(text)
    task_path = path.parent / rt.get("task_file", "task.yaml")
    task_text = task_path.read_text(encoding="utf-8")
    source = dict(runtime_yaml=str(path), runtime_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  task_yaml=str(task_path), task_sha256=hashlib.sha256(task_text.encode()).hexdigest(),
                  thermal_provenance=rt["thermal"].get("provenance"))
    return DonenessParams.from_runtime(rt, yaml.safe_load(task_text), golden_reach_s, golden_hold_s, visual, source)


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else float(x)


def _lerp(a, b, t):
    return tuple(float(x) + (float(y) - float(x)) * t for x, y in zip(a, b))


def exposure_rate(params: DonenessParams, height_m: float, overlap: float = 1.0) -> float:
    """Constant heater power x overlap x exponential height decay (roast_model.make_thermal rates)."""
    overlap = _clamp01(overlap)
    if overlap <= 0.0:
        return 0.0
    return params.heater_power_rel * overlap * math.exp(-(height_m - params.reference_height_m) / params.decay_length_m)


def colour_for(dose: float, p: DonenessParams) -> tuple:
    v = p.visual
    if dose <= p.browning:
        return tuple(float(c) for c in v.raw_rgb)
    if dose < p.golden:
        return _lerp(v.raw_rgb, v.golden_rgb, (dose - p.browning) / (p.golden - p.browning))
    if dose < p.burnt:
        return _lerp(v.golden_rgb, v.golden_late_rgb, (dose - p.golden) / (p.burnt - p.golden))
    t = _clamp01((dose - p.burnt) / (p.melting - p.burnt)) ** v.burnt_ease_power
    return _lerp(v.golden_late_rgb, v.burnt_rgb, t)


def roast_fraction(dose: float, p: DonenessParams) -> float:
    return _clamp01((dose - p.browning) / (p.golden - p.browning))


def melt_fraction(dose: float, p: DonenessParams) -> float:
    span = p.visual.melt_full_after_s
    if span <= 0:
        return 1.0 if dose + STAGE_EPS >= p.melting else 0.0
    return _clamp01((dose - p.melting) / span)


def shape_for(dose: float, p: DonenessParams, swell: float = 1.0) -> tuple:
    """(radius scale, half-height scale, droop as a fraction of the item height) of the visual skin."""
    v = p.visual
    s = 1.0 + (swell - 1.0) * roast_fraction(dose, p) if v.swell_with_roast else 1.0
    m = melt_fraction(dose, p)
    return (s * (1.0 - m * (1.0 - v.melt_min_radius_scale)),
            s * (1.0 - m * (1.0 - v.melt_min_half_height_scale)),
            m * v.melt_droop_fraction_of_height)


def residue_scales(melted_amount: float, beads: int, p: DonenessParams) -> list:
    """Scale per bead of one groove's budget (0 = hidden). Bead i appears once the fill passes i / beads."""
    v = p.visual
    fill = _clamp01(melted_amount / v.residue_items_to_fill) * beads if v.residue_items_to_fill > 0 else 0.0
    out = []
    for i in range(beads):
        x = _clamp01(fill - i)
        out.append(0.0 if x <= 1e-12 else v.residue_min_scale + (1.0 - v.residue_min_scale) * x)
    return out


def residue_overflow(melted_amount: float, p: DonenessParams) -> float:
    return max(0.0, melted_amount - p.visual.residue_items_to_fill)


def quality_score(dose: float, p: DonenessParams, stage=None):
    """Score (= roast_model.quality_score): golden 100, earlier exit 100 * dose / golden, overdone None (not plated)."""
    stage = stage or p.stage(dose)
    if stage in OVERDONE:
        return None
    if stage == "golden":
        return 100.0
    return 100.0 * max(0.0, dose) / p.golden


def episode_quality(scores, N: int) -> float:
    """Mean over N target slots; missing or overdone slots score 0 (= roast_model.episode_quality)."""
    return sum(s for s in scores if s is not None) / N if N else 0.0


def _overlap_1d(centre: float, half_extent: float, half_region: float) -> float:
    if half_extent <= 0:
        return 1.0 if abs(centre) <= half_region else 0.0
    lo, hi = max(centre - half_extent, -half_region), min(centre + half_extent, half_region)
    return _clamp01((hi - lo) / (2.0 * half_extent))


@dataclass(frozen=True)
class HeatGeometry:
    """World-frame heat region (grate footprint), rack grooves and grill pan floor from the resolved scene."""

    center_xy: tuple
    u: tuple
    w: tuple
    half_long: float
    half_wide: float
    slot_offsets_u: tuple
    slot_axis_z: tuple
    slot_mount_xy: tuple
    pan_floor_z: float
    item_half_extent: float
    floor_z: float = -math.inf
    rest_z: float = -math.inf

    @classmethod
    def from_resolved(cls, resolved: dict, surface: float):
        H, d = resolved["heater"], resolved["dims"]
        cx, cy = (float(v) for v in H["center_xy_m"])
        u = tuple(float(v) for v in H["long_axis_xy"])
        w = (-u[1], u[0])
        grate = d["grate_lwh_m"]
        slots = resolved["rack"]["slots"]
        offsets, axis_z, mount = [], [], []
        for slot in slots:
            ax = slot["axis_xyz_m"]
            offsets.append((ax[0] - cx) * u[0] + (ax[1] - cy) * u[1])
            axis_z.append(surface + float(ax[2]))
            mount.append((float(slot["mount_xyz_m"][0]), float(slot["mount_xyz_m"][1])))
        floor = surface + float(d["heater_body_lwh_m"][2]) + float(d.get("pan_wall_m", 0.0))
        has_pan = "pan_top_m" in H or float(d.get("pan_wall_m", 0.0)) > 0.0
        bottom = floor if has_pan or "grate_top_m" not in H else surface + float(H["grate_top_m"])
        m = resolved["marshmallow"]
        rest = min(float(m["radius_m"]), float(m.get("height_m", 2 * float(m["radius_m"]))) / 2)
        return cls(center_xy=(cx, cy), u=u, w=w, half_long=float(grate[0]) / 2, half_wide=float(grate[1]) / 2,
                   slot_offsets_u=tuple(offsets), slot_axis_z=tuple(axis_z), slot_mount_xy=tuple(mount),
                   pan_floor_z=floor, item_half_extent=float(resolved["marshmallow"]["radius_m"]),
                   floor_z=bottom, rest_z=(surface + float(H["grate_top_m"]) if "grate_top_m" in H else bottom) + rest)

    def locate(self, xyz) -> tuple:
        """(overlap in [0, 1], nearest groove index or None when off the heat region)."""
        dx, dy = float(xyz[0]) - self.center_xy[0], float(xyz[1]) - self.center_xy[1]
        su, sw = dx * self.u[0] + dy * self.u[1], dx * self.w[0] + dy * self.w[1]
        e = self.item_half_extent
        overlap = _overlap_1d(su, e, self.half_long) * _overlap_1d(sw, e, self.half_wide)
        if overlap <= 0.0 or not self.slot_offsets_u:
            return 0.0, None
        groove = min(range(len(self.slot_offsets_u)), key=lambda g: (abs(su - self.slot_offsets_u[g]), g))
        return overlap, groove

    def rate(self, params: DonenessParams, xyz) -> tuple:
        overlap, groove = self.locate(xyz)
        if groove is None:
            return 0.0, None
        z = float(xyz[2])
        if z < self.floor_z:
            return 0.0, None
        z = max(z, self.rest_z)
        height = params.groove_height(groove) + (z - self.slot_axis_z[groove])
        return exposure_rate(params, height, overlap), groove

    def residue_positions(self, visual: VisualParams) -> list:
        """World xyz of every bead, per groove, in the order they appear (deterministic pattern, no RNG)."""
        beads, s = int(visual.residue_beads_per_groove), float(visual.residue_spacing_m)
        rows = max(1, math.ceil(beads / 3))
        z = self.pan_floor_z + float(visual.residue_half_size_m[2])
        out = []
        for mx, my in self.slot_mount_xy:
            groove = []
            for i in range(beads):
                along, across = ((1, 0, 2)[i % 3] - 1) * s, (i // 3 - (rows - 1) / 2) * 0.7 * s
                x = mx + along * self.w[0] + across * self.u[0]
                groove.append((x, my + along * self.w[1] + across * self.u[1], z))
            out.append(groove)
        return out


class DonenessModel:
    """Per-item dose, stage, overdone count / Fail flag and per-groove melted amount. No MuJoCo."""

    def __init__(self, params: DonenessParams, items, grooves: int = 0):
        self.p = params
        self.items = tuple(sorted(items))
        self.grooves = int(grooves)
        self.reset()

    def reset(self):
        self.t = 0.0
        self.dose = {i: 0.0 for i in self.items}
        self.stage = {i: "raw" for i in self.items}
        self.overdone = []
        self.fail = None
        self.groove_melt = [0.0] * self.grooves
        self.off_heater_melt = 0.0
        self.events = []

    @property
    def burnt_count(self) -> int:
        return len(self.overdone)

    @property
    def failed(self) -> bool:
        return self.fail is not None

    def melt(self, item) -> float:
        return melt_fraction(self.dose[item], self.p)

    def quality(self, item):
        return quality_score(self.dose[item], self.p, self.stage[item])

    def advance(self, dt: float, rates: dict, grooves=None) -> list:
        """Integrate ``rates`` (dose per second, clipped at 0) over ``dt``; return the new events in time order."""
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        grooves = grooves or {}
        thresholds = self.p.thresholds()
        t0, crossings = self.t, []
        for item in self.items:
            rate = float(rates.get(item, 0.0))
            if not math.isfinite(rate):
                raise ValueError(f"non-finite rate for {item}: {rate}")
            rate = max(0.0, rate)
            d0 = self.dose[item]
            d1 = d0 + rate * dt
            k0, k1 = STAGES.index(self.stage[item]), STAGES.index(self.p.stage(d1))
            for k in range(k0 + 1, k1 + 1):
                thr = thresholds[STAGES[k]]
                tc = t0 + (min(dt, max(0.0, thr - d0) / rate) if rate > 0 else 0.0)
                crossings.append(dict(kind="stage", t=tc, item=item, stage=STAGES[k], previous=STAGES[k - 1], dose=thr))
            m0 = melt_fraction(d0, self.p)
            self.dose[item], self.stage[item] = d1, STAGES[max(k0, k1)]
            dm = melt_fraction(d1, self.p) - m0
            if dm > 0:
                g = grooves.get(item)
                if g is not None and 0 <= g < self.grooves:
                    self.groove_melt[g] += dm
                else:
                    self.off_heater_melt += dm
        crossings.sort(key=lambda e: (e["t"], e["item"], STAGES.index(e["stage"])))
        new = []
        for ev in crossings:
            new.append(ev)
            if ev["stage"] == "burnt":
                self.overdone.append(ev["item"])
                new.append(dict(kind="overdone", t=ev["t"], item=ev["item"], count=len(self.overdone)))
                if len(self.overdone) > self.p.burnt_tolerance and self.fail is None:
                    self.fail = dict(reason="burnt_tolerance_exceeded", t=ev["t"], item=ev["item"],
                                     count=len(self.overdone), S=self.p.burnt_tolerance)
                    new.append(dict(kind="fail", **self.fail))
        self.t = t0 + dt
        self.events.extend(new)
        return new

    def snapshot(self) -> dict:
        return copy.deepcopy(dict(t=self.t, dose=self.dose, stage=self.stage, overdone=self.overdone, fail=self.fail,
                                  groove_melt=self.groove_melt, off_heater_melt=self.off_heater_melt,
                                  events=self.events))

    def restore(self, snap: dict) -> None:
        snap = copy.deepcopy(snap)
        if set(snap["dose"]) != set(self.items):
            raise ValueError("snapshot items differ from this model")
        self.t, self.dose, self.stage = snap["t"], snap["dose"], snap["stage"]
        self.overdone, self.fail, self.events = snap["overdone"], snap["fail"], snap["events"]
        self.groove_melt, self.off_heater_melt = snap["groove_melt"], snap["off_heater_melt"]

    def summary(self) -> dict:
        return dict(
            t=self.t, burnt_count=self.burnt_count, S=self.p.burnt_tolerance, fail=self.fail,
            groove_melt=list(self.groove_melt), off_heater_melt=self.off_heater_melt,
            items={i: dict(dose=self.dose[i], stage=self.stage[i], melt=self.melt(i), quality=self.quality(i))
                   for i in self.items})


def _fmt(values):
    return " ".join(repr(float(v)) for v in values)


def custom_text_to_data(root: ET.Element) -> int:
    """Keep every ``<custom><text>`` payload in its ``data`` attribute (MuJoCo rejects an empty one).

    ElementTree reads a CDATA payload (``<text name=..><![CDATA[..]]></text>``) as element text and would write it
    back as text, which MuJoCo refuses ("text field cannot be empty"). Moves non-empty text into ``data`` (the
    serialiser escapes it) and clears the text. Returns the number of elements changed.
    """
    changed = 0
    for custom in root.iter("custom"):
        for text in custom.iter("text"):
            payload = (text.text or "").strip()
            if payload and not text.get("data"):
                text.set("data", payload)
                changed += 1
            if payload or text.text is not None:
                text.text = None
    return changed


def add_doneness_visual_geoms(root: ET.Element, resolved: dict, surface: float, visual=None) -> dict:
    """Add the doneness visuals to an MJCF tree that already holds ``add_marsh_props`` output. Idempotent.

    Per marshmallow: a massless, non-colliding visual skin ``<prefix><name>_doneness_skin`` copied from its collision
    geom (whose rgba alpha becomes 0; collision unchanged). Per rack groove: ``residue_beads_per_groove`` hidden
    (alpha 0), non-colliding flat ellipsoids ``<prefix>doneness_residue_<slot>_<bead>`` on the grill pan floor below
    the food position. Returns a manifest of the names added.
    """
    visual = visual if isinstance(visual, VisualParams) else VisualParams.from_mapping(visual or {})
    world = root.find("worldbody")
    if world is None:
        raise ValueError("MJCF has no worldbody")
    prefix = resolved["prefix"]
    raw = _fmt([*visual.raw_rgb, 1.0])
    manifest = dict(skins=[], residue={}, skipped=[])
    bodies = {b.get("name"): b for b in world.iter("body")}
    for item in resolved["marshmallows"]:
        name = prefix + item["name"]
        body = bodies.get(name)
        geom = None if body is None else body.find(f"geom[@name='{name}_geom']")
        if geom is None:
            manifest["skipped"].append(item["name"])
            continue
        skin = name + SKIN_SUFFIX
        if body.find(f"geom[@name='{skin}']") is None:
            attrs = dict(name=skin, type=geom.get("type", "cylinder"), size=geom.get("size"),
                         pos=geom.get("pos", "0 0 0"), rgba=raw, contype="0", conaffinity="0", group="1", mass="0")
            if geom.get("quat") is not None:
                attrs["quat"] = geom.get("quat")
            ET.SubElement(body, "geom", **attrs)
            rgba = (geom.get("rgba") or "1 1 1 1").split()
            geom.set("rgba", " ".join(rgba[:3] + ["0"]))
        manifest["skins"].append(skin)
    geometry = HeatGeometry.from_resolved(resolved, surface)
    existing = {g.get("name") for g in world.findall("geom")}
    hidden = _fmt([*visual.residue_rgb, 0.0])
    for slot, beads in zip(resolved["rack"]["slots"], geometry.residue_positions(visual)):
        names = []
        for b, xyz in enumerate(beads):
            name = f"{prefix}{RESIDUE_TAG}{int(slot['index']):02d}_{b:02d}"
            if name not in existing:
                ET.SubElement(world, "geom", name=name, type="ellipsoid", size=_fmt(visual.residue_half_size_m),
                              pos=_fmt(xyz), rgba=hidden, contype="0", conaffinity="0", group="1")
            names.append(name)
        manifest["residue"][slot["name"]] = names
    return manifest


class DonenessRuntime:
    """Binds :class:`DonenessModel` to a compiled scene: reads food positions, writes colour/size only on change.

    ``items`` defaults to every marshmallow of the resolved scene. Works without the hook too (then the collision
    geom is only recoloured, without shrink or residue). ``update(dt)`` returns the new events (stage, overdone,
    fail, detach). The caller restores ``mjData`` (qpos, eq_active) itself; ``restore`` restores the doneness state
    and re-applies every visual.
    """

    def __init__(self, model, data, resolved: dict, surface: float, params=None, items=None, detach=True):
        import mujoco
        import numpy as np

        self._mj, self._np = mujoco, np
        self.model, self.data = model, data
        self.p = params or load_doneness_params()
        self.geometry = HeatGeometry.from_resolved(resolved, surface)
        self.detach_enabled = bool(detach)
        prefix = resolved["prefix"]
        names = list(items) if items is not None else [m["name"] for m in resolved["marshmallows"]]
        swell = float(resolved.get("marshmallow", {}).get("roast_swell", 1.0))
        self.swell = swell
        self.height_m = float(resolved.get("marshmallow", {}).get("height_m", 0.0))

        def ident(kind, name):
            return mujoco.mj_name2id(model, kind, name)

        self.body, self.skin, self.shaped = {}, {}, {}
        self.base_size, self.base_pos = {}, {}
        for item in names:
            body = ident(mujoco.mjtObj.mjOBJ_BODY, prefix + item)
            if body < 0:
                raise ValueError(f"unknown marshmallow body {prefix + item}")
            skin = ident(mujoco.mjtObj.mjOBJ_GEOM, prefix + item + SKIN_SUFFIX)
            self.shaped[item] = skin >= 0
            if skin < 0:
                skin = ident(mujoco.mjtObj.mjOBJ_GEOM, prefix + item + "_geom")
            self.body[item], self.skin[item] = body, skin
            if skin >= 0:
                self.base_size[item] = model.geom_size[skin].copy()
                self.base_pos[item] = model.geom_pos[skin].copy()
                if self.shaped[item] and hasattr(model, "geom_sameframe"):
                    model.geom_sameframe[skin] = 0
        self.residue = []
        for slot in resolved["rack"]["slots"]:
            beads, b = [], 0
            while (g := ident(mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{RESIDUE_TAG}{int(slot['index']):02d}_{b:02d}")) >= 0:
                beads.append(g)
                b += 1
            self.residue.append(beads)
        self.residue_base = {g: model.geom_size[g].copy() for beads in self.residue for g in beads}
        self.welds = {item: [] for item in names}
        for weld in resolved.get("welds", []):
            if weld.get("body2") in self.welds:
                eq = ident(mujoco.mjtObj.mjOBJ_EQUALITY, prefix + weld["name"])
                if eq >= 0:
                    self.welds[weld["body2"]].append(eq)
        self.state = DonenessModel(self.p, names, grooves=len(self.residue))
        self.detached = {}
        self.extra_events = []
        self._written = {}
        self.write_count = 0
        self.last_rates, self.last_grooves = {}, {}
        self.apply_visuals(force=True)

    def rates(self):
        rates, grooves = {}, {}
        for item, body in self.body.items():
            rates[item], grooves[item] = self.geometry.rate(self.p, self.data.xpos[body])
        return rates, grooves

    def update(self, dt: float) -> list:
        rates, grooves = self.rates()
        self.last_rates, self.last_grooves = rates, grooves
        events = self.state.advance(dt, rates, grooves)
        events += self._detach_melted()
        self.apply_visuals()
        return events

    def _detach_melted(self) -> list:
        out = []
        if not self.detach_enabled:
            return out
        for item in self.state.items:
            if item in self.detached or self.state.melt(item) < self.p.visual.detach_at_melt_fraction - 1e-12:
                continue
            released = []
            for eq in self.welds.get(item, []):
                if self.data.eq_active[eq]:
                    self.data.eq_active[eq] = 0
                    released.append(int(eq))
            self.detached[item] = self.state.t
            ev = dict(kind="detach", t=self.state.t, item=item, welds_released=released)
            self.extra_events.append(ev)
            out.append(ev)
        return out

    def _write(self, key, target, index, value, quantum, force):
        value = self._np.asarray(value, dtype=float)
        last = self._written.get(key)
        if not force and last is not None and float(self._np.max(self._np.abs(last - value))) < quantum:
            return False
        target[index] = value
        self._written[key] = value.copy()
        self.write_count += 1
        return True

    def apply_visuals(self, force: bool = False) -> int:
        np, m, v = self._np, self.model, self.p.visual
        before = self.write_count
        for item in self.state.items:
            g = self.skin[item]
            if g < 0:
                continue
            dose = self.state.dose[item]
            self._write(("rgba", g), m.geom_rgba, g, [*colour_for(dose, self.p), 1.0], v.colour_quantum, force)
            if not self.shaped[item]:
                continue
            rs, hs, droop = shape_for(dose, self.p, self.swell)
            base = self.base_size[item]
            size = base.copy()
            size[0], size[1] = base[0] * rs, base[1] * hs
            self._write(("size", g), m.geom_size, g, size, v.size_quantum_m, force)
            local = self.base_pos[item].copy()
            if droop > 0:
                rot = self.data.xmat[self.body[item]].reshape(3, 3)
                local = local + rot.T @ np.array([0.0, 0.0, -droop * self.height_m])
            self._write(("pos", g), m.geom_pos, g, local, v.size_quantum_m, force)
        for groove, beads in enumerate(self.residue):
            if not beads:
                continue
            for g, scale in zip(beads, residue_scales(self.state.groove_melt[groove], len(beads), self.p)):
                alpha = 1.0 if scale > 0 else 0.0
                self._write(("rgba", g), m.geom_rgba, g, [*v.residue_rgb, alpha], v.colour_quantum, force)
                if scale > 0:
                    self._write(("size", g), m.geom_size, g, self.residue_base[g] * scale, v.size_quantum_m, force)
        return self.write_count - before

    def residue_visible(self) -> list:
        return [sum(1 for s in residue_scales(self.state.groove_melt[k], len(b), self.p) if s > 0)
                for k, b in enumerate(self.residue)]

    def snapshot(self) -> dict:
        return dict(model=self.state.snapshot(), detached=dict(self.detached),
                    extra_events=copy.deepcopy(self.extra_events))

    def restore(self, snap: dict) -> None:
        self.state.restore(snap["model"])
        self.detached = dict(snap["detached"])
        self.extra_events = copy.deepcopy(snap["extra_events"])
        self._written.clear()
        self.apply_visuals(force=True)

    def summary(self) -> dict:
        out = self.state.summary()
        out.update(detached=dict(self.detached), write_count=self.write_count,
                   residue_visible=self.residue_visible(), residue_budget=[len(b) for b in self.residue],
                   residue_overflow=[residue_overflow(a, self.p) for a in self.state.groove_melt])
        return out
