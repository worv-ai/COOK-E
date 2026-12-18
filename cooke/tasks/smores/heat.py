"""Grill top-lamp roasting model and visuals for ``smores_base``.

Every number lives in ``configs/tasks/smores/engine/thermal.yaml``; nothing is hard-coded here.
The old ``smores.doneness`` module (v3 tasks) is not used and not changed.

Model
-----
* Heat: one top lamp. The heated volume is a box: the grill plate's inner footprint (32.5 x 17.5 cm) from the plate
  floor up to the lamp. An item whose centre is inside gets rate ``rate_inside`` (1), outside ``rate_outside`` (0).
  No height decay, no partial overlap.
* ``dose`` integrates the rate and never decreases (negative rates are clipped).
* Stages from dose: raw -> browning (browning_visible_start_s) -> deep_brown (deep_brown_s) -> melt_fall (fall_s).
  There is no black/burnt stage.
* Milestones (events, each fired once per item, time interpolated inside the tick so it does not depend on the tick):
  browning_visible, success (success_start_s), droop_start (visual only), deep_brown, fall.
  A roast is ok when ``dose >= success_start_s`` and the item has not fallen; a fall fails that roast atomic. There is
  no doneness quality score.
* Fall (runtime only): every weld equality on the marshmallow (the preload ``passive_native_weld``) is deactivated and
  the marshmallow drops onto the plate. ``settle_s`` later it is parked: an inactive world weld authored by the hook is
  set to its current pose and activated, its own geoms stop colliding (contype/conaffinity 0) and its velocity is
  zeroed. Its visual skin is hidden and a non-colliding residue on the plate is shown, so the rack position stays usable.

Visuals (massless, non-colliding, written only when they change; collision, mass and inertia are untouched)
------------------------------------------------------------------------------------------------------------
* Skin: the marshmallow's own geoms are made invisible; a visual twin is split across the rod into a centre piece
  and ``wing_segments`` pieces per side. Skin colour stays raw (sides and bottom stay uncooked).
* Browning: thin top overlays per piece (light overall tint) + ``discs`` concentric cylinders on the top face centre,
  inner discs darker, radii growing with dose: a circular stain spreading from the centre that fades outward.
* Droop: from droop_start to fall the wing pieces rotate down about hinge lines parallel to the rod (an arch).
  During the first ``crossfade_fraction`` of the droop the discs shrink into the centre piece while each wing's top
  overlay takes the average brown of the pattern it carried, so no floating disc is left over a drooping wing.
* Smoke: a fixed pool of puffs per item, a pure function of (amount, time, item phase). Amount: 0 before success,
  ``onset_fraction`` at success rising to 1 at deep_brown, held until the fall, 0 after it; only while heated.
* Residue: two flat ellipsoids on the plate below the item, shown from ``fall + settle_s`` and spreading for
  ``spread_s``.

Re-render contract: :func:`visual_state_from_dose` is pure. Given the per-item dose, the time (smoke phase) and the
item's pose (recorded qpos), :class:`GrillVisuals.apply` rebuilds every visual field exactly as the runtime wrote it
(heated is recomputed from the zone and the pose). Integration (scene builder, task runtime) is described in the doc;
this module does not edit any scene builder.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
import hashlib
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zlib

import yaml

ROOT = Path(__file__).resolve().parents[3]
THERMAL_REL = Path("configs/tasks/smores/engine/thermal.yaml")
THERMAL_ENV = "SMORES_THERMAL_YAML"
MODEL_KIND = "uniform_top_lamp_volume_dose"
STAGES = ("raw", "browning", "deep_brown", "melt_fall")
MILESTONES = ("browning_visible", "success", "droop_start", "deep_brown", "fall")
EPS = 1e-9
TAG = "_zh_"
FOOD_MATERIAL = "grill_heat_food"
SMOKE_MATERIAL = "grill_heat_smoke"


def _val(entry):
    """Value of a provenance-wrapped entry ({value: x, provenance: ...}) or a bare value."""
    return entry["value"] if isinstance(entry, dict) and "value" in entry else entry


def _floats(value):
    return tuple(float(v) for v in value)


@dataclass(frozen=True)
class StageTimes:
    browning_visible_start_s: float
    success_start_s: float
    deep_brown_s: float
    droop_start_s: float
    fall_s: float

    def validate(self) -> "StageTimes":
        b, s, d, r, f = (self.browning_visible_start_s, self.success_start_s, self.deep_brown_s, self.droop_start_s,
                         self.fall_s)
        if not (0.0 < b <= s < d < f):
            raise ValueError(f"need 0 < browning_visible <= success < deep_brown < fall, got {b}, {s}, {d}, {f}")
        if not (0.0 < r < f):
            raise ValueError(f"need 0 < droop_start < fall, got {r}, {f}")
        return self

    def threshold(self, milestone: str) -> float:
        return dict(browning_visible=self.browning_visible_start_s, success=self.success_start_s,
                    droop_start=self.droop_start_s, deep_brown=self.deep_brown_s, fall=self.fall_s)[milestone]

    def milestones(self) -> tuple:
        """((name, dose threshold), ...) in firing order (threshold, then MILESTONES order)."""
        return tuple(sorted(((m, self.threshold(m)) for m in MILESTONES), key=lambda e: (e[1], MILESTONES.index(e[0]))))

    def stage(self, dose: float) -> str:
        d = float(dose) + EPS
        if d >= self.fall_s:
            return "melt_fall"
        if d >= self.deep_brown_s:
            return "deep_brown"
        if d >= self.browning_visible_start_s:
            return "browning"
        return "raw"


@dataclass(frozen=True)
class HeatParams:
    rate_inside: float = 1.0
    rate_outside: float = 0.0
    zone_site: str = "grill_heat_zone"
    zone_anchor: str = "grill_plate_floor"
    footprint_m: tuple = (0.325, 0.175)
    height_m: float = 0.15


@dataclass(frozen=True)
class ItemGeometry:
    size_m: tuple = (0.055, 0.045, 0.010)
    rod_axis_body: str = "x"
    up_body: str = "z"
    center_offset_body_m: tuple = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BrowningVisual:
    raw_rgb: tuple = (0.98, 0.965, 0.91)
    golden_rgb: tuple = (0.83, 0.56, 0.24)
    deep_rgb: tuple = (0.50, 0.27, 0.09)
    golden_stop: float = 0.55
    discs: int = 4
    front_gamma: float = 0.6
    center_intensity_at_success: float = 0.62
    edge_fade: float = 0.35
    base_fade: float = 0.30
    layer_m: float = 0.00015
    front_full_stage: str = "deep_brown"
    base_start_stage: str = "success"
    base_full_stage: str = "deep_brown"


@dataclass(frozen=True)
class DroopVisual:
    center_width_m: float = 0.015
    wing_segments: int = 2
    hinge_max_deg: tuple = (30.0, 40.0)
    ease_power: float = 1.25
    crossfade_fraction: float = 0.06
    average_samples: tuple = (8, 4)
    average_soft_edge_m: float = 0.004


@dataclass(frozen=True)
class SmokeVisual:
    onset_fraction: float = 0.25
    heated_only: bool = True
    puffs: int = 8
    lifetime_s: float = 2.4
    rise_m: float = 0.11
    radius_m: tuple = (0.007, 0.020)
    alpha_max: float = 0.30
    rgb_birth: tuple = (0.94, 0.94, 0.93)
    rgb_death: tuple = (0.82, 0.82, 0.82)
    spread_m: float = 0.010
    base_offset_m: float = 0.003
    fade_in: float = 0.15
    start_stage: str = "success"
    ramp_s: float = 10.0


@dataclass(frozen=True)
class ResidueVisual:
    puddle_half_m: tuple = (0.031, 0.027, 0.0018)
    puddle_rgb: tuple = (0.93, 0.86, 0.70)
    crust_half_m: tuple = (0.019, 0.015, 0.0012)
    crust_rgb: tuple = (0.56, 0.32, 0.12)
    spread_s: float = 2.0
    min_scale: float = 0.75


@dataclass(frozen=True)
class MaterialVisual:
    food_specular: float = 0.12
    food_shininess: float = 0.2
    smoke_emission: float = 0.35


@dataclass(frozen=True)
class Quanta:
    colour: float = 1.0 / 255.0
    length_m: float = 2e-5
    quat: float = 1e-4


@dataclass(frozen=True)
class GrillParams:
    stages: StageTimes
    heat: HeatParams = field(default_factory=HeatParams)
    item: ItemGeometry = field(default_factory=ItemGeometry)
    brown: BrowningVisual = field(default_factory=BrowningVisual)
    droop: DroopVisual = field(default_factory=DroopVisual)
    smoke: SmokeVisual = field(default_factory=SmokeVisual)
    residue: ResidueVisual = field(default_factory=ResidueVisual)
    material: MaterialVisual = field(default_factory=MaterialVisual)
    quanta: Quanta = field(default_factory=Quanta)
    settle_s: float = 0.35
    geom_group: int = 1
    source: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        def plain(obj):
            return {f.name: getattr(obj, f.name) for f in fields(obj)}
        return dict(stages=plain(self.stages), heat=plain(self.heat), item=plain(self.item), brown=plain(self.brown),
                    droop=plain(self.droop), smoke=plain(self.smoke), residue=plain(self.residue),
                    material=plain(self.material), quanta=plain(self.quanta), settle_s=self.settle_s, geom_group=self.geom_group, source=self.source)


def _section(cls, mapping, where):
    known = {f.name: f for f in fields(cls)}
    values = {}
    for key, raw in (mapping or {}).items():
        if key not in known:
            raise ValueError(f"unknown parameter {where}.{key}")
        value = _val(raw)
        if isinstance(value, (list, tuple)):
            value = _floats(value)
        elif isinstance(value, bool) or isinstance(value, str):
            pass
        elif isinstance(known[key].default, int) and not isinstance(known[key].default, bool):
            value = int(value)
        else:
            value = float(value)
        values[key] = value
    return cls(**values)


def thermal_yaml_candidates() -> list:
    out = []
    if os.environ.get(THERMAL_ENV):
        out.append(Path(os.environ[THERMAL_ENV]))
    out.append(ROOT / THERMAL_REL)
    return out


def find_thermal_yaml(path=None) -> Path:
    candidates = [Path(path)] if path is not None else thermal_yaml_candidates()
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"smores_base thermal.yaml not found; tried {[str(c) for c in candidates]} "
                            f"(set {THERMAL_ENV})")


def params_from_mapping(raw: dict, source=None, stage_overrides=None) -> GrillParams:
    """Build and validate :class:`GrillParams` from a parsed thermal.yaml mapping."""
    problems = []
    if raw.get("model") != MODEL_KIND:
        problems.append(f"model {raw.get('model')!r}")
    st = raw.get("stages", {})
    if tuple(st.get("order", ())) != STAGES:
        problems.append(f"stages.order {st.get('order')!r}")
    heat = raw.get("heat", {})
    if heat.get("height_decay", "none") != "none":
        problems.append(f"heat.height_decay {heat.get('height_decay')!r}")
    if heat.get("dose_monotonic", True) is not True:
        problems.append("heat.dose_monotonic is not true")
    if problems:
        raise ValueError("thermal.yaml semantics changed; update grill_heat: " + "; ".join(problems))
    times = {k: float(_val(st[k])) for k in ("browning_visible_start_s", "success_start_s", "deep_brown_s",
                                              "droop_start_s", "fall_s")}
    times.update({k: float(v) for k, v in (stage_overrides or {}).items()})
    stages = StageTimes(**times).validate()
    zone = heat.get("zone", {})
    heat_params = HeatParams(rate_inside=float(_val(heat.get("rate_inside", 1.0))),
                             rate_outside=float(_val(heat.get("rate_outside", 0.0))),
                             zone_site=str(zone.get("scene_site", "grill_heat_zone")),
                             zone_anchor=str(zone.get("anchor", "grill_plate_floor")),
                             footprint_m=_floats(_val(zone.get("footprint_m", (0.325, 0.175)))),
                             height_m=float(_val(zone.get("height_m", 0.15))))
    if heat_params.rate_inside < 0 or heat_params.rate_outside < 0:
        raise ValueError("heat rates must be >= 0")
    it = raw.get("item", {})
    item = ItemGeometry(size_m=_floats(_val(it.get("size_m", (0.055, 0.045, 0.010)))),
                        rod_axis_body=str(it.get("rod_axis_body", "x")), up_body=str(it.get("up_body", "z")),
                        center_offset_body_m=_floats(_val(it.get("center_offset_body_m", (0.0, 0.0, 0.0)))))
    vis = raw.get("visual", {})
    params = GrillParams(
        stages=stages, heat=heat_params, item=item,
        brown=_section(BrowningVisual, vis.get("browning"), "visual.browning"),
        droop=_section(DroopVisual, vis.get("droop"), "visual.droop"),
        smoke=_section(SmokeVisual, vis.get("smoke"), "visual.smoke"),
        residue=_section(ResidueVisual, vis.get("residue"), "visual.residue"),
        material=_section(MaterialVisual, vis.get("material"), "visual.material"),
        quanta=_section(Quanta, vis.get("quanta"), "visual.quanta"),
        settle_s=float(_val(raw.get("fall", {}).get("settle_s", 0.35))),
        geom_group=int(vis.get("geom_group", 1)),
        source=dict(source or {}),
    )
    _validate_visual(params)
    return params


def _validate_visual(p: GrillParams):
    L, W, H = p.item.size_m
    if not (L > 0 and W > 0 and H > 0):
        raise ValueError(f"item.size_m must be positive, got {p.item.size_m}")
    if p.item.rod_axis_body not in ("x", "y", "-x", "-y") or p.item.up_body != "z":
        raise ValueError(f"item frame rod={p.item.rod_axis_body!r} up={p.item.up_body!r} not supported (rod x|y|-x|-y, up z)")
    if not 0 < p.droop.center_width_m < W:
        raise ValueError("droop.center_width_m must be inside the item width")
    if p.droop.wing_segments < 1 or len(p.droop.hinge_max_deg) != p.droop.wing_segments:
        raise ValueError("droop.hinge_max_deg needs one angle per wing segment")
    if p.brown.discs < 1 or p.smoke.puffs < 1:
        raise ValueError("browning.discs and smoke.puffs must be >= 1")
    if not 0 < p.brown.golden_stop < 1:
        raise ValueError("browning.golden_stop must be in (0, 1)")
    tint = ("browning_visible", "success", "deep_brown")
    b = p.brown
    if b.front_full_stage not in tint[1:] or b.base_start_stage not in tint[:2] or b.base_full_stage not in tint[1:]:
        raise ValueError(f"browning stages: front_full_stage {b.front_full_stage!r} (success | deep_brown), "
                         f"base_start_stage {b.base_start_stage!r} (browning_visible | success), "
                         f"base_full_stage {b.base_full_stage!r} (success | deep_brown)")
    if not p.stages.threshold(b.base_start_stage) < p.stages.threshold(b.base_full_stage):
        raise ValueError("browning.base_start_stage must come before base_full_stage")
    if not p.stages.browning_visible_start_s < p.stages.threshold(b.front_full_stage):
        raise ValueError("browning.front_full_stage must come after browning_visible_start_s")
    if p.settle_s < 0 or p.smoke.lifetime_s <= 0:
        raise ValueError("fall.settle_s >= 0 and smoke.lifetime_s > 0 required")


def load_grill_params(path=None, stage_overrides=None) -> GrillParams:
    """Read thermal.yaml (``$SMORES_THERMAL_YAML`` or this repo's task folder) into :class:`GrillParams`.

    ``stage_overrides`` (e.g. ``{"droop_start_s": 60}``) replaces stage times for sweeps; they are recorded in source.
    """
    path = find_thermal_yaml(path)
    text = path.read_text(encoding="utf-8")
    source = dict(thermal_yaml=str(path), thermal_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  stage_overrides=dict(stage_overrides or {}))
    return params_from_mapping(yaml.safe_load(text), source, stage_overrides)


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else float(x)


def _lerp(a, b, t):
    return tuple(float(x) + (float(y) - float(x)) * t for x, y in zip(a, b))


def _smoothstep(x: float) -> float:
    x = _clamp01(x)
    return x * x * (3.0 - 2.0 * x)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qaxis(axis: str, angle: float):
    h = 0.5 * angle
    c, s = math.cos(h), math.sin(h)
    return dict(x=(c, s, 0.0, 0.0), y=(c, 0.0, s, 0.0), z=(c, 0.0, 0.0, s))[axis]


def canonical_frame(item: ItemGeometry):
    """(3x3 rows, quat) rotating the canonical item frame (x rod, y across, z up) into the item body frame."""
    yaw = {"x": 0.0, "y": 0.5 * math.pi, "-x": math.pi, "-y": -0.5 * math.pi}[item.rod_axis_body]
    c, s = math.cos(yaw), math.sin(yaw)
    rows = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    return rows, qaxis("z", yaw)


SMOKE_PHASE_PREFIX = ("prop_", "pork_ribs_")


def item_phase(name: str) -> float:
    """Deterministic smoke phase per item from its name (independent of item ordering).

    The phase is taken from the name under the scene's first object prefix (``SMOKE_PHASE_PREFIX``: today's ``prop_``
    read as the original ``pork_ribs_``), so the smoke puffs of a run, and of a re-render of a published run, stay
    exactly as they were before the prefix was renamed."""
    name = str(name)
    prefix, original = SMOKE_PHASE_PREFIX
    if name.startswith(prefix):
        name = original + name[len(prefix):]
    return (zlib.crc32(name.encode()) & 0xFFFFFFFF) / 4294967296.0


def browning_progress(dose: float, p: GrillParams) -> float:
    """Browning front progress b in [0, 1]: (dose - visible) / (front_full_stage - visible)."""
    s = p.stages
    end = s.threshold(p.brown.front_full_stage)
    return _clamp01((dose - s.browning_visible_start_s) / (end - s.browning_visible_start_s))


def center_intensity(dose: float, p: GrillParams) -> float:
    """Browning intensity at the top-face centre: 0 raw, ~golden at success, 1 deep brown (never darker)."""
    s, v = p.stages, p.brown
    if dose < s.success_start_s:
        span = s.success_start_s - s.browning_visible_start_s
        x = 1.0 if span <= 0 else _clamp01((dose - s.browning_visible_start_s) / span)
        return v.center_intensity_at_success * x
    x = _clamp01((dose - s.success_start_s) / (s.deep_brown_s - s.success_start_s))
    return v.center_intensity_at_success + (1.0 - v.center_intensity_at_success) * x


def base_intensity(dose: float, p: GrillParams) -> float:
    """Whole-top-face tint: centre intensity x base_fade, ramped in from base_start_stage to base_full_stage."""
    s, v = p.stages, p.brown
    start, full = s.threshold(v.base_start_stage), s.threshold(v.base_full_stage)
    return center_intensity(dose, p) * v.base_fade * _clamp01((dose - start) / (full - start))


def front_radius(dose: float, p: GrillParams) -> float:
    b = browning_progress(dose, p)
    return 0.5 * p.item.size_m[1] * (b ** p.brown.front_gamma if b > 0 else 0.0)


def colour_ramp(intensity: float, v: BrowningVisual) -> tuple:
    i = _clamp01(intensity)
    if i <= v.golden_stop:
        return _lerp(v.raw_rgb, v.golden_rgb, i / v.golden_stop)
    return _lerp(v.golden_rgb, v.deep_rgb, (i - v.golden_stop) / (1.0 - v.golden_stop))


def disc_layout(dose: float, p: GrillParams) -> tuple:
    """((radius, intensity), ...) of the flat browning discs, outermost (lightest) first."""
    n, v = p.brown.discs, p.brown
    front, ic = front_radius(dose, p), center_intensity(dose, p)
    base = base_intensity(dose, p)
    out = []
    for k in range(n):
        s = (n - k - 0.5) / n
        prof = (1.0 - v.edge_fade) * (1.0 - _smoothstep(s)) + v.edge_fade * (1.0 - s)
        out.append((front * (n - k) / n, base + (ic - base) * prof))
    return tuple(out)


def pattern_intensity(x: float, y: float, dose: float, p: GrillParams, discs=None, base=None,
                      soft: float = 0.0) -> float:
    """Flat browning intensity at (x along the rod, y across) of the top face (canonical frame, origin at centre).

    ``soft`` > 0 blurs each disc edge over that width (m) so that an average over sample points changes
    continuously while the discs grow (used for the wing overlays during the droop crossfade)."""
    discs = disc_layout(dose, p) if discs is None else discs
    out = base_intensity(dose, p) if base is None else base
    r = math.hypot(x, y)
    for radius, intensity in discs:
        cover = (1.0 if r <= radius else 0.0) if soft <= 0 else _clamp01((radius - r) / soft + 0.5)
        if intensity > out:
            out = out + (intensity - out) * cover
    return out


def droop_progress(dose: float, p: GrillParams) -> float:
    s = p.stages
    return _clamp01((dose - s.droop_start_s) / (s.fall_s - s.droop_start_s))


def hinge_angles(dose: float, p: GrillParams) -> tuple:
    """Relative hinge angles (rad), inner hinge first; 0 before droop_start, the maxima at fall."""
    e = droop_progress(dose, p)
    e = e ** p.droop.ease_power if e > 0 else 0.0
    return tuple(math.radians(a) * e for a in p.droop.hinge_max_deg)


def crossfade(dose: float, p: GrillParams) -> float:
    f = p.droop.crossfade_fraction
    x = droop_progress(dose, p)
    return (1.0 if x > 0 else 0.0) if f <= 0 else _smoothstep(x / f)


def smoke_amount(dose: float, p: GrillParams, heated: bool = True) -> float:
    """0 before the start stage; onset there rising to 1 (at deep_brown, or ramp_s after a deep_brown start); held
    until the fall; 0 after it. Visual only: the judgement thresholds are not read from here."""
    s, v = p.stages, p.smoke
    if v.start_stage == "deep_brown":
        start, full = s.deep_brown_s, s.deep_brown_s + max(v.ramp_s, EPS)
    elif v.start_stage == "success":
        start, full = s.success_start_s, s.deep_brown_s
    else:
        raise ValueError(f"smoke.start_stage {v.start_stage!r} (success | deep_brown)")
    if (v.heated_only and not heated) or dose + EPS < start or dose + EPS >= s.fall_s:
        return 0.0
    x = _clamp01((dose - start) / (full - start))
    return v.onset_fraction + (1.0 - v.onset_fraction) * x


def residue_scale(dose: float, p: GrillParams) -> float:
    """0 while the skin is shown (before fall + settle_s), then min_scale -> 1 over spread_s of further dose."""
    start = p.stages.fall_s + p.settle_s
    if dose + EPS < start:
        return 0.0
    v = p.residue
    x = 1.0 if v.spread_s <= 0 else _clamp01((dose - start) / v.spread_s)
    return v.min_scale + (1.0 - v.min_scale) * x


@dataclass(frozen=True)
class GeomSpec:
    pos: tuple
    quat: tuple
    size: tuple
    rgba: tuple


@dataclass(frozen=True)
class VisualState:
    dose: float
    stage: str
    fallen: bool
    skin_visible: bool
    residue_visible: bool
    smoke_amount: float
    intensity: float
    front_radius_m: float
    droop: float
    hinge_deg: tuple
    crossfade: float
    skin: tuple
    tops: tuple
    discs: tuple
    smoke: tuple
    residue: tuple


def segment_names(p: GrillParams) -> tuple:
    n = p.droop.wing_segments
    return ("c",) + tuple(f"p{k + 1}" for k in range(n)) + tuple(f"n{k + 1}" for k in range(n))


def _segments(dose: float, p: GrillParams):
    """Skin and top-overlay poses per piece (canonical frame) + each piece's flat rectangle for averaging."""
    L, W, H = p.item.size_m
    wc, n, t = p.droop.center_width_m, p.droop.wing_segments, p.brown.layer_m
    ww = (W - wc) / (2 * n)
    angles = hinge_angles(dose, p)
    out = {"c": (((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (L / 2, wc / 2, H / 2)),
                 ((0.0, 0.0, H / 2 + t / 2), (1.0, 0.0, 0.0, 0.0), (L / 2, wc / 2, t / 2)),
                 (-wc / 2, wc / 2))}
    for side, sgn in (("p", 1.0), ("n", -1.0)):
        hy, hz, phi = sgn * wc / 2, H / 2, 0.0
        for k in range(n):
            phi += angles[k]
            theta = -sgn * phi
            c, s = math.cos(theta), math.sin(theta)

            def rot(y, z):
                return y * c - z * s, y * s + z * c

            quat = qaxis("x", theta)
            oy, oz = rot(sgn * ww / 2, -H / 2)
            ty, tz = rot(sgn * ww / 2, t / 2)
            y0, y1 = wc / 2 + k * ww, wc / 2 + (k + 1) * ww
            flat = (y0, y1) if sgn > 0 else (-y1, -y0)
            out[f"{side}{k + 1}"] = (((0.0, hy + oy, hz + oz), quat, (L / 2, ww / 2, H / 2)),
                                     ((0.0, hy + ty, hz + tz), quat, (L / 2, ww / 2, t / 2)), flat)
            ny, nz = rot(sgn * ww, 0.0)
            hy, hz = hy + ny, hz + nz
    return out


def _segment_average(y_range, dose, p, discs, base):
    L = p.item.size_m[0]
    nx, ny = (max(1, int(v)) for v in p.droop.average_samples)
    y0, y1 = y_range
    total = 0.0
    for i in range(nx):
        x = -L / 2 + (i + 0.5) * L / nx
        for j in range(ny):
            y = y0 + (j + 0.5) * (y1 - y0) / ny
            total += pattern_intensity(x, y, dose, p, discs, base, p.droop.average_soft_edge_m)
    return total / (nx * ny)


def smoke_puffs(amount: float, t: float, phase: float, p: GrillParams) -> tuple:
    """Stateless puff pool: puff i has life u = frac(t / lifetime + frac(i * golden) + phase); the first
    ``amount * puffs`` puffs are lit (fractional for the last), so the column thickens as the amount grows."""
    v = p.smoke
    n = int(v.puffs)
    golden = 0.6180339887498949
    out = []
    for i in range(n):
        u = (t / v.lifetime_s + (i * golden) % 1.0 + phase) % 1.0
        weight = _clamp01(amount * n - i)
        fade = _smoothstep(u / v.fade_in) if v.fade_in > 0 else 1.0
        envelope = fade * (1.0 - u) ** 1.6
        radius = v.radius_m[0] + (v.radius_m[1] - v.radius_m[0]) * u ** 0.7
        alpha = v.alpha_max * weight * envelope * (v.radius_m[0] / radius) ** 0.5
        h = (i * 0.7548776662466927 + phase) % 1.0
        ang = 2.0 * math.pi * (h + 0.37 * u)
        rad = v.spread_m * (0.15 + 0.85 * u)
        offset = (rad * math.cos(ang), rad * math.sin(ang), v.base_offset_m + v.rise_m * u ** 0.85)
        rgb = _lerp(v.rgb_birth, v.rgb_death, u)
        out.append(GeomSpec(offset, (1.0, 0.0, 0.0, 0.0), (radius, 0.0, 0.0), (*rgb, alpha)))
    return tuple(out)


def visual_state_from_dose(dose: float, p: GrillParams, t: float = 0.0, heated: bool = True,
                           phase: float = 0.0) -> VisualState:
    """Every visual of one item from its dose (+ time and heated flag for the smoke). Pure and deterministic."""
    dose = max(0.0, float(dose))
    L, W, H = p.item.size_m
    v, t_layer = p.brown, p.brown.layer_m
    stage = p.stages.stage(dose)
    fallen = dose + EPS >= p.stages.fall_s
    rscale = residue_scale(dose, p)
    skin_visible = rscale <= 0.0
    residue_visible = rscale > 0.0
    discs = disc_layout(dose, p)
    base = base_intensity(dose, p)
    q = crossfade(dose, p)
    segs = _segments(dose, p)
    raw = (*v.raw_rgb, 1.0 if skin_visible else 0.0)
    skin, tops = [], []
    for name in segment_names(p):
        (spos, squat, ssize), (tpos, tquat, tsize), flat = segs[name]
        skin.append((name, GeomSpec(spos, squat, ssize, raw)))
        intensity = base if q <= 0.0 else base + (_segment_average(flat, dose, p, discs, base) - base) * q
        alpha = 1.0 if (skin_visible and intensity > 1e-3) else 0.0
        tops.append((name, GeomSpec(tpos, tquat, tsize, (*colour_ramp(intensity, v), alpha))))
    r_allow = p.droop.center_width_m / 2 + (W / 2 - p.droop.center_width_m / 2) * (1.0 - q)
    disc_specs = []
    front = discs[0][0] if discs else 0.0
    scale = 1.0 if front <= r_allow or front <= 0 else r_allow / front
    for k, (radius, intensity) in enumerate(discs):
        r = radius * scale
        half_h = (k + 2) * t_layer / 2
        alpha = 1.0 if (skin_visible and r > 1e-4 and intensity > 1e-3) else 0.0
        disc_specs.append(GeomSpec((0.0, 0.0, H / 2 + half_h), (1.0, 0.0, 0.0, 0.0), (max(r, 1e-4), half_h, 0.0),
                                   (*colour_ramp(intensity, v), alpha)))
    amount = smoke_amount(dose, p, heated)
    smoke = smoke_puffs(amount, t, phase, p)
    rv = p.residue
    s = rscale if residue_visible else 1.0
    a = 1.0 if residue_visible else 0.0
    pz, cz = rv.puddle_half_m[2], rv.crust_half_m[2]
    residue = (GeomSpec((0.0, 0.0, -H / 2 + pz), (1.0, 0.0, 0.0, 0.0),
                        (rv.puddle_half_m[0] * s, rv.puddle_half_m[1] * s, pz), (*rv.puddle_rgb, a)),
               GeomSpec((0.0, 0.0, -H / 2 + 1.6 * pz), (1.0, 0.0, 0.0, 0.0),
                        (rv.crust_half_m[0] * s, rv.crust_half_m[1] * s, cz), (*rv.crust_rgb, a)))
    return VisualState(dose=dose, stage=stage, fallen=fallen, skin_visible=skin_visible,
                       residue_visible=residue_visible, smoke_amount=amount, intensity=center_intensity(dose, p),
                       front_radius_m=front_radius(dose, p), droop=droop_progress(dose, p),
                       hinge_deg=tuple(math.degrees(x) for x in hinge_angles(dose, p)), crossfade=q,
                       skin=tuple(skin), tops=tuple(tops), discs=tuple(disc_specs), smoke=smoke, residue=residue)


@dataclass(frozen=True)
class HeatZone:
    """Heated box volume in world coordinates: centre, rotation (rows of a 3x3 matrix whose columns are the zone
    axes) and half extents along those axes. Closed on all faces."""

    center: tuple
    rot: tuple
    half: tuple
    source: str = "config"

    @classmethod
    def from_box(cls, center, rot, half, source="config"):
        r = [float(v) for v in (rot if len(rot) == 9 else [x for row in rot for x in row])]
        return cls(center=_floats(center), rot=(tuple(r[0:3]), tuple(r[3:6]), tuple(r[6:9])), half=_floats(half),
                   source=source)

    @classmethod
    def from_anchor(cls, anchor_xyz, rot, footprint_m, height_m, source="anchor"):
        """Box on a plate-floor anchor: footprint along the anchor's x/y, from the anchor up ``height_m``."""
        r = [float(v) for v in (rot if len(rot) == 9 else [x for row in rot for x in row])]
        up = (r[2], r[5], r[8])
        c = tuple(float(a) + u * height_m / 2 for a, u in zip(anchor_xyz, up))
        return cls.from_box(c, r, (footprint_m[0] / 2, footprint_m[1] / 2, height_m / 2), source)

    @classmethod
    def from_model(cls, model, data, params: GrillParams, prefix: str = ""):
        """Site ``<prefix><zone_site>`` (box, size = half extents) or, failing that, the ``<prefix><zone_anchor>``
        site/body/geom with the thermal.yaml footprint and height. Needs current kinematics (mj_forward)."""
        import mujoco

        h = params.heat
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, prefix + h.zone_site)
        if sid >= 0:
            return cls.from_box(data.site_xpos[sid], data.site_xmat[sid], model.site_size[sid],
                                source=f"site:{prefix + h.zone_site}")
        name = prefix + h.zone_anchor
        for kind, pos, mat in ((mujoco.mjtObj.mjOBJ_SITE, data.site_xpos, data.site_xmat),
                               (mujoco.mjtObj.mjOBJ_BODY, data.xpos, data.xmat),
                               (mujoco.mjtObj.mjOBJ_GEOM, data.geom_xpos, data.geom_xmat)):
            i = mujoco.mj_name2id(model, kind, name)
            if i >= 0:
                return cls.from_anchor(pos[i], mat[i], h.footprint_m, h.height_m, source=f"anchor:{name}")
        raise ValueError(f"no heat zone in the scene: neither site {prefix + h.zone_site!r} nor anchor {name!r}; "
                         "pass HeatZone.from_box(...) explicitly")

    def local(self, xyz) -> tuple:
        d = [float(a) - float(c) for a, c in zip(xyz, self.center)]
        r = self.rot
        return tuple(r[0][i] * d[0] + r[1][i] * d[1] + r[2][i] * d[2] for i in range(3))

    def contains(self, xyz) -> bool:
        return all(abs(a) <= h + 1e-9 for a, h in zip(self.local(xyz), self.half))

    def rate(self, xyz, heat: HeatParams) -> float:
        return heat.rate_inside if self.contains(xyz) else heat.rate_outside

    @property
    def floor_z(self) -> float:
        return self.center[2] - self.half[2]

    def as_dict(self) -> dict:
        return dict(center=list(self.center), rot=[list(r) for r in self.rot], half=list(self.half), source=self.source)


class GrillHeatModel:
    """Per-item dose, stage and milestone times. No MuJoCo."""

    def __init__(self, stages: StageTimes, items):
        self.stages = stages
        self.items = tuple(items)
        if len(set(self.items)) != len(self.items):
            raise ValueError("duplicate items")
        self.reset()

    def reset(self):
        self.t = 0.0
        self.dose = {i: 0.0 for i in self.items}
        self.fired = {i: {} for i in self.items}
        self.events = []

    def stage(self, item) -> str:
        return self.stages.stage(self.dose[item])

    def fallen(self, item) -> bool:
        return "fall" in self.fired[item]

    def judge(self, item) -> dict:
        d, f = self.dose[item], self.fired[item]
        ok = d + EPS >= self.stages.success_start_s
        return dict(dose=d, stage=self.stage(item), success_reached=ok, fallen="fall" in f,
                    roast_ok=ok and "fall" not in f, success_t=f.get("success"), fall_t=f.get("fall"))

    def advance(self, dt: float, rates: dict) -> list:
        """Integrate ``rates`` (dose per second, clipped at 0) over ``dt``; return the new milestone events."""
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        t0, new = self.t, []
        order = self.stages.milestones()
        for item in self.items:
            rate = float(rates.get(item, 0.0))
            if not math.isfinite(rate):
                raise ValueError(f"non-finite rate for {item}: {rate}")
            rate = max(0.0, rate)
            d0 = self.dose[item]
            d1 = d0 + rate * dt
            for name, thr in order:
                if name in self.fired[item] or d1 + EPS < thr:
                    continue
                tc = t0 + (min(dt, max(0.0, thr - d0) / rate) if rate > 0 else 0.0)
                self.fired[item][name] = tc
                new.append(dict(kind=name, t=tc, item=item, dose=thr, stage=self.stages.stage(thr)))
            self.dose[item] = d1
        rank = {m: k for k, (m, _) in enumerate(order)}
        new.sort(key=lambda e: (e["t"], self.items.index(e["item"]), rank[e["kind"]]))
        self.t = t0 + dt
        self.events.extend(new)
        return new

    def seed_dose(self, item, dose: float) -> list:
        """Fixture/test helper: set a dose directly; milestones it passes fire now (marked seeded)."""
        if dose < self.dose[item]:
            raise ValueError("dose never decreases")
        self.dose[item] = float(dose)
        new = []
        for name, thr in self.stages.milestones():
            if name not in self.fired[item] and dose + EPS >= thr:
                self.fired[item][name] = self.t
                new.append(dict(kind=name, t=self.t, item=item, dose=thr, stage=self.stages.stage(thr), seeded=True))
        self.events.extend(new)
        return new

    def snapshot(self) -> dict:
        return copy.deepcopy(dict(t=self.t, dose=self.dose, fired=self.fired, events=self.events))

    def restore(self, snap: dict) -> None:
        snap = copy.deepcopy(snap)
        if set(snap["dose"]) != set(self.items):
            raise ValueError("snapshot items differ from this model")
        self.t, self.dose, self.fired, self.events = snap["t"], snap["dose"], snap["fired"], snap["events"]

    def summary(self) -> dict:
        return dict(t=self.t, items={i: dict(self.judge(i), fired=dict(self.fired[i])) for i in self.items})


def geom_names(item: str, p: GrillParams) -> dict:
    """Names of every geom the hook adds under the marshmallow body ``item`` (MJCF name, prefix included)."""
    segs = segment_names(p)
    return dict(skin=[f"{item}{TAG}skin_{s}" for s in segs], tops=[f"{item}{TAG}top_{s}" for s in segs],
                discs=[f"{item}{TAG}disc_{k}" for k in range(p.brown.discs)],
                smoke=[f"{item}{TAG}smoke_{k:02d}" for k in range(p.smoke.puffs)],
                residue=[f"{item}{TAG}residue_puddle", f"{item}{TAG}residue_crust"])


def park_weld_name(item: str) -> str:
    return f"{item}{TAG}park"


def _fmt(values):
    return " ".join(f"{float(v):.9g}" for v in values)


def _mat_vec(rows, v):
    return tuple(sum(rows[i][j] * v[j] for j in range(3)) for i in range(3))


def add_grill_visual_geoms(root: ET.Element, items, params: GrillParams | None = None, *,
                            park_weld: bool = True) -> dict:
    """Add the grill visuals (and an inactive park weld) under each marshmallow body of an MJCF tree. Idempotent.

    ``items`` are marshmallow body names as written in the MJCF (prefix included). For each: the body's own geoms
    are made invisible (rgba alpha 0; collision, mass and inertia unchanged), and massless, non-colliding geoms
    are added (skin pieces, top overlays, browning discs, smoke puffs, residue), plus ``<weld name=<item>_zh_park
    body1=<item> active=false/>`` (world weld used to park a fallen marshmallow). Returns a manifest.
    """
    p = params or load_grill_params()
    world = root.find("worldbody")
    if world is None:
        raise ValueError("MJCF has no worldbody")
    rows, qc = canonical_frame(p.item)
    off = p.item.center_offset_body_m
    L, W, H = p.item.size_m
    flat = visual_state_from_dose(0.0, p)
    bodies = {b.get("name"): b for b in world.iter("body")}
    manifest = dict(items={}, skipped=[], park_welds=[], geom_group=p.geom_group,
                    materials=[FOOD_MATERIAL, SMOKE_MATERIAL])
    common = dict(contype="0", conaffinity="0", mass="0", group=str(p.geom_group))
    equality = root.find("equality")
    existing_welds = set() if equality is None else {w.get("name") for w in equality.iter("weld")}
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(list(root).index(world), asset)
    materials = {m.get("name") for m in asset.findall("material")}
    mv = p.material
    if FOOD_MATERIAL not in materials:
        ET.SubElement(asset, "material", name=FOOD_MATERIAL, specular=_fmt([mv.food_specular]),
                      shininess=_fmt([mv.food_shininess]), reflectance="0")
    if SMOKE_MATERIAL not in materials:
        ET.SubElement(asset, "material", name=SMOKE_MATERIAL, specular="0", shininess="0", reflectance="0",
                      emission=_fmt([mv.smoke_emission]))

    def local(pos):
        v = _mat_vec(rows, pos)
        return tuple(a + b for a, b in zip(v, off))

    for item in items:
        body = bodies.get(item)
        if body is None:
            manifest["skipped"].append(item)
            continue
        names = geom_names(item, p)
        present = {g.get("name") for g in body.findall("geom")}
        hidden, sizes = [], []
        for geom in body.findall("geom"):
            name = geom.get("name") or ""
            if TAG in name:
                continue
            rgba = (geom.get("rgba") or "0.5 0.5 0.5 1").split()
            geom.set("rgba", " ".join((rgba + ["1"] * 4)[:3] + ["0"]))
            hidden.append(name)
            if geom.get("type") == "box" and geom.get("size"):
                sizes.append([2 * float(x) for x in geom.get("size").split()])
        if names["skin"][0] not in present:
            def add(name, kind, spec, material=FOOD_MATERIAL):
                ET.SubElement(body, "geom", name=name, type=kind, size=_fmt(spec.size), pos=_fmt(local(spec.pos)),
                              quat=_fmt(qmul(qc, spec.quat)), rgba=_fmt(spec.rgba), material=material, **common)

            for name, (_, spec) in zip(names["skin"], flat.skin):
                add(name, "box", spec)
            for name, (_, spec) in zip(names["tops"], flat.tops):
                add(name, "box", spec)
            for name, spec in zip(names["discs"], flat.discs):
                add(name, "cylinder", GeomSpec(spec.pos, spec.quat, (W / 2, spec.size[1], 0.0), spec.rgba))
            top = (0.0, 0.0, H / 2)
            r1 = p.smoke.radius_m[1]
            for name in names["smoke"]:
                add(name, "sphere", GeomSpec(top, (1.0, 0.0, 0.0, 0.0), (r1, 0.0, 0.0), (*p.smoke.rgb_birth, 0.0)),
                    SMOKE_MATERIAL)
            for name, spec in zip(names["residue"], flat.residue):
                add(name, "ellipsoid", spec)
        if park_weld and park_weld_name(item) not in existing_welds:
            if equality is None:
                equality = ET.SubElement(root, "equality")
            ET.SubElement(equality, "weld", name=park_weld_name(item), body1=item, active="false", solref="0.004 1")
            existing_welds.add(park_weld_name(item))
        if park_weld:
            manifest["park_welds"].append(park_weld_name(item))
        mismatch = [s for s in sizes if any(abs(a - b) > 1e-6 for a, b in zip(sorted(s), sorted(p.item.size_m)))]
        manifest["items"][item] = dict(added=[n for lst in names.values() for n in lst], hidden=hidden,
                                       size_mismatch=mismatch)
    return manifest


_DECOR_KEYS = (TAG + "smoke_", TAG + "top_", TAG + "disc_")
_DECOR_CACHE: dict = {}


def heat_decor_geoms(model) -> frozenset:
    """Geom ids of the heat smoke puffs and the thin browning overlays (tops, discs) of ``model`` (cached by model).

    Visual only: MuJoCo ignores alpha in the shadow-cast pass and skips only mjCAT_DECOR geoms
    (render_gl3.c), so faint smoke puffs cast dark shadows and the 0.1 mm overlay layers self-shadow (acne rings)."""
    key = (id(model), int(model.ngeom))
    ids = _DECOR_CACHE.get(key)
    if ids is None:
        import mujoco

        ids = frozenset(g for g in range(model.ngeom)
                        if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "") for k in _DECOR_KEYS))
        _DECOR_CACHE[key] = ids
    return ids


def decor_heat_overlays(model, scene) -> int:
    """Call right after ``mjv_updateScene`` / ``Renderer.update_scene`` and before rendering: mark the smoke puffs and
    browning overlays of ``scene`` as mjCAT_DECOR so they are drawn but cast no shadow (they still receive shadows).
    Every render path of the Grill tasks uses this one helper (videos, diagonal view, robot and human cameras).
    Returns the number of scene geoms changed."""
    import mujoco

    ids = heat_decor_geoms(model)
    if not ids:
        return 0
    geom, decor, n = int(mujoco.mjtObj.mjOBJ_GEOM), int(mujoco.mjtCatBit.mjCAT_DECOR), 0
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype == geom and g.objid in ids:
            g.category = decor
            n += 1
    return n


class GrillVisuals:
    """Writes :func:`visual_state_from_dose` into a compiled model. Used by the runtime and by re-render tools.

    ``apply(doses, t, heated=None)`` needs current kinematics (xpos/xquat of the items); heated defaults to the zone
    test of each item centre. After it, run ``mj_kinematics`` (or the next ``mj_step``) before rendering.
    """

    def __init__(self, model, data, items, params: GrillParams, zone: HeatZone | None = None):
        import mujoco
        import numpy as np

        self._mj, self._np = mujoco, np
        self.model, self.data, self.p, self.zone = model, data, params, zone
        self.items = tuple(items)
        self.body, self.ids, missing = {}, {}, []
        for item in self.items:
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, item)
            if b < 0:
                raise ValueError(f"unknown marshmallow body {item!r}")
            self.body[item] = b
            ids = {}
            for role, names in geom_names(item, params).items():
                ids[role] = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names]
                missing += [n for n, g in zip(names, ids[role]) if g < 0]
            self.ids[item] = ids
        if missing:
            raise ValueError(f"grill visual geoms missing (run add_grill_visual_geoms on the MJCF): {missing[:6]}...")
        self.all_ids = np.array(sorted(g for item in self.items for lst in self.ids[item].values() for g in lst), int)
        if hasattr(model, "geom_sameframe"):
            model.geom_sameframe[self.all_ids] = 0
        rows, qc = canonical_frame(params.item)
        self.C = np.array(rows, float)
        self.qC = qc
        self.offset = np.array(params.item.center_offset_body_m, float)
        self.top_local = self.C @ np.array([0.0, 0.0, params.item.size_m[2] / 2]) + self.offset
        self.phase = {item: item_phase(item) for item in self.items}
        self._written = {}
        self._dose_seen = {}
        self.write_count = 0
        self.last_state = {}

    def center_world(self, item):
        b = self.body[item]
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ self.offset

    def heated(self) -> dict:
        if self.zone is None:
            raise ValueError("heated flags need a HeatZone")
        return {item: self.zone.contains(self.center_world(item)) for item in self.items}

    def _write(self, key, target, index, value, quantum, force):
        np = self._np
        value = np.asarray(value, dtype=float)
        last = self._written.get(key)
        if not force and last is not None and float(np.max(np.abs(last - value))) < quantum:
            return False
        target[index] = value
        self._written[key] = value.copy()
        self.write_count += 1
        return True

    def _put(self, g, pos, quat, size, rgba, force, pose=True):
        m, qn = self.model, self.p.quanta
        self._write(("rgba", g), m.geom_rgba, g, rgba, qn.colour, force)
        if not pose:
            return
        self._write(("pos", g), m.geom_pos, g, pos, qn.length_m, force)
        if quat is not None:
            self._write(("quat", g), m.geom_quat, g, quat, qn.quat, force)
        self._write(("size", g), m.geom_size, g, size, qn.length_m, force)

    def state(self, item, dose, t, heated=True) -> VisualState:
        return visual_state_from_dose(dose, self.p, t=t, heated=heated, phase=self.phase[item])

    def apply(self, doses: dict, t: float, heated: dict | None = None, force: bool = False) -> int:
        np = self._np
        before = self.write_count
        heated = self.heated() if heated is None else heated
        for item in self.items:
            dose = float(doses[item])
            vs = self.state(item, dose, t, bool(heated.get(item, False)))
            self.last_state[item] = vs
            ids = self.ids[item]
            if force or self._dose_seen.get(item) != dose:
                self._dose_seen[item] = dose
                for g, (_, spec) in zip(ids["skin"], vs.skin):
                    self._put(g, self.C @ np.array(spec.pos) + self.offset, qmul(self.qC, spec.quat), spec.size,
                              spec.rgba, force)
                for g, (_, spec) in zip(ids["tops"], vs.tops):
                    self._put(g, self.C @ np.array(spec.pos) + self.offset, qmul(self.qC, spec.quat), spec.size,
                              spec.rgba, force)
                for g, spec in zip(ids["discs"], vs.discs):
                    self._put(g, self.C @ np.array(spec.pos) + self.offset, None, spec.size, spec.rgba, force)
            b = self.body[item]
            R = self.data.xmat[b].reshape(3, 3)
            for g, spec in zip(ids["smoke"], vs.smoke):
                lit = spec.rgba[3] > 0.0
                was = self._written.get(("rgba", g))
                if lit or force or was is None or was[3] > 0.0:
                    self._put(g, self.top_local + R.T @ np.array(spec.pos), None, spec.size, spec.rgba, force,
                              pose=lit or force)
            if vs.residue_visible or force:
                rod = R @ self.C[:, 0]
                q_yaw = qaxis("z", math.atan2(rod[1], rod[0]))
                q_local = qmul(qconj(tuple(self.data.xquat[b])), q_yaw)
                for g, spec in zip(ids["residue"], vs.residue):
                    self._put(g, self.offset + R.T @ np.array(spec.pos), q_local, spec.size, spec.rgba, force)
            else:
                for g, spec in zip(ids["residue"], vs.residue):
                    self._put(g, None, None, None, spec.rgba, force, pose=False)
        return self.write_count - before

    def geom_name(self, g) -> str:
        return self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_GEOM, int(g))

    def snapshot(self) -> dict:
        """Keyed by geom **name**: a textured render model (render_models.textured_humans) appends
        avatar geoms to bodies, so the same geom has a different id there. ``ids`` is kept for the source model."""
        m, ids = self.model, self.all_ids
        return dict(ids=ids.tolist(), names=[self.geom_name(g) for g in ids],
                    geom_pos=m.geom_pos[ids].tolist(), geom_quat=m.geom_quat[ids].tolist(),
                    geom_size=m.geom_size[ids].tolist(), geom_rgba=m.geom_rgba[ids].tolist(),
                    written=[[k[0], int(k[1]), v.tolist(), self.geom_name(k[1])] for k, v in self._written.items()])

    def restore(self, snap: dict) -> None:
        np, m = self._np, self.model
        if "names" in snap:
            ids = np.array([self._mj.mj_name2id(m, self._mj.mjtObj.mjOBJ_GEOM, n) for n in snap["names"]], int)
            if np.any(ids < 0) or set(ids.tolist()) != set(self.all_ids.tolist()):
                raise ValueError("visual snapshot geom names differ from this model")
            by_name = {n: int(g) for n, g in zip(snap["names"], ids)}
            written = {(row[0], by_name[row[3]]): np.array(row[2], float) for row in snap["written"]}
        else:
            ids = np.array(snap["ids"], int)
            if not np.array_equal(ids, self.all_ids):
                raise ValueError("visual snapshot geoms differ from this model")
            written = {(row[0], int(row[1])): np.array(row[2], float) for row in snap["written"]}
        for name in ("geom_pos", "geom_quat", "geom_size", "geom_rgba"):
            getattr(m, name)[ids] = np.array(snap[name], float)
        self._written = written
        self._dose_seen.clear()

    def copy_to(self, dst_model) -> int:
        """Copy every grill visual field of this model to ``dst_model`` **by geom name** (physics -> textured
        render model). Never index another model with this model's ids. Returns the number of geoms copied."""
        mj, np = self._mj, self._np
        dst = np.array([mj.mj_name2id(dst_model, mj.mjtObj.mjOBJ_GEOM, self.geom_name(g)) for g in self.all_ids], int)
        if np.any(dst < 0):
            missing = [self.geom_name(g) for g, d in zip(self.all_ids, dst) if d < 0]
            raise ValueError(f"render model lacks grill visual geoms: {missing[:4]}")
        for name in ("geom_pos", "geom_quat", "geom_size", "geom_rgba"):
            getattr(dst_model, name)[dst] = getattr(self.model, name)[self.all_ids]
        if hasattr(dst_model, "geom_sameframe"):
            dst_model.geom_sameframe[dst] = 0
        return int(len(dst))

    def apply_materials(self) -> dict:
        """Render-time material look from the current params (visual only; e.g. a recorded model compiled with an
        older smoke emission). Returns the values written."""
        mj, m, mv = self._mj, self.model, self.p.material
        out = {}
        s = mj.mj_name2id(m, mj.mjtObj.mjOBJ_MATERIAL, SMOKE_MATERIAL)
        if s >= 0:
            m.mat_emission[s] = mv.smoke_emission
            m.mat_specular[s] = 0.0
            out[SMOKE_MATERIAL] = dict(emission=float(mv.smoke_emission))
        f = mj.mj_name2id(m, mj.mjtObj.mjOBJ_MATERIAL, FOOD_MATERIAL)
        if f >= 0:
            m.mat_specular[f], m.mat_shininess[f] = mv.food_specular, mv.food_shininess
            out[FOOD_MATERIAL] = dict(specular=float(mv.food_specular), shininess=float(mv.food_shininess))
        return out


class GrillHeatRuntime:
    """Binds :class:`GrillHeatModel` and :class:`GrillVisuals` to a compiled scene and owns the fall physics.

    ``update(dt)`` (once per control tick, after physics and ``mj_forward``): rates from the zone test of each item
    centre -> dose/milestones -> fall side effects (release welds; park after ``settle_s``) -> visuals.
    Returns the new events: milestones (``browning_visible``, ``success``, ``droop_start``, ``deep_brown``, ``fall``)
    and ``weld_released`` / ``parked``. ``snapshot()``/``restore()`` cover the whole heat state, the model fields it
    changed (park weld eq_data, collision flags, visual fields) and the eq_active flags it owns; the caller restores
    the rest of mjData (qpos, qvel, act, ctrl, mocap, qacc_warmstart, time).
    """

    def __init__(self, model, data, items, params: GrillParams | None = None, zone: HeatZone | None = None,
                 prefix: str = "", load_welds: dict | None = None, apply_initial: bool = True):
        import mujoco
        import numpy as np

        self._mj, self._np = mujoco, np
        self.model, self.data = model, data
        self.p = params or load_grill_params()
        self.items = tuple(items)
        self.zone = zone or HeatZone.from_model(model, data, self.p, prefix)
        self.visuals = GrillVisuals(model, data, self.items, self.p, self.zone)
        self.state = GrillHeatModel(self.p.stages, self.items)
        if model.eq_data.shape[1] < 11:
            raise ValueError("MuJoCo eq_data layout without weld anchor/relpose/torquescale is not supported")
        self.park = {}
        for item in self.items:
            e = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, park_weld_name(item))
            if e < 0:
                raise ValueError(f"park weld {park_weld_name(item)!r} missing (add_grill_visual_geoms park_weld=True)")
            self.park[item] = e
        park_ids = set(self.park.values())
        if load_welds is None:
            self.welds = {item: self._item_welds(self.visuals.body[item], park_ids) for item in self.items}
        else:
            self.welds = {item: [self._eq_id(n) for n in ([load_welds[item]] if isinstance(load_welds[item], str)
                                                          else load_welds[item])] for item in self.items}
        self.collision = {}
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        ours = np.zeros(model.ngeom, bool)
        ours[self.visuals.all_ids] = True
        for item in self.items:
            geoms = np.flatnonzero((model.geom_bodyid == self.visuals.body[item]) & collidable & ~ours)
            self.collision[item] = [(int(g), int(model.geom_contype[g]), int(model.geom_conaffinity[g]))
                                    for g in geoms]
        self.free_dof = {}
        for item in self.items:
            b = self.visuals.body[item]
            dofs = [int(model.jnt_dofadr[j]) for j in range(model.body_jntadr[b], model.body_jntadr[b]
                                                                     + model.body_jntnum[b])
                    if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
            self.free_dof[item] = dofs[0] if dofs else None
        self.released, self.parked, self.extra_events = {}, {}, []
        self.last_rates, self.last_heated = {i: 0.0 for i in self.items}, {i: False for i in self.items}
        if apply_initial:
            self.visuals.apply(self.state.dose, self.state.t, self.last_heated, force=True)

    def _eq_id(self, name):
        e = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_EQUALITY, name)
        if e < 0:
            raise ValueError(f"unknown equality {name!r}")
        return e

    def _item_welds(self, body, exclude):
        mj, m = self._mj, self.model
        objtype = getattr(m, "eq_objtype", None)
        out = []
        for e in range(m.neq):
            if int(m.eq_type[e]) != int(mj.mjtEq.mjEQ_WELD) or e in exclude:
                continue
            o1, o2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            if objtype is not None and int(objtype[e]) == int(mj.mjtObj.mjOBJ_SITE):
                o1, o2 = int(m.site_bodyid[o1]), int(m.site_bodyid[o2])
            if body in (o1, o2):
                out.append(e)
        return out

    def _eq_active(self):
        return self.data.eq_active if hasattr(self.data, "eq_active") else self.model.eq_active

    def eq_name(self, e) -> str:
        return self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_EQUALITY, int(e)) or str(e)

    def rates(self) -> dict:
        h = self.p.heat
        return {item: self.zone.rate(self.visuals.center_world(item), h) for item in self.items}

    def update(self, dt: float) -> list:
        rates = self.rates()
        self.last_rates = rates
        self.last_heated = {i: r > 0.0 for i, r in rates.items()}
        events = self.state.advance(dt, rates)
        events += self._fall_physics(events)
        self.visuals.apply(self.state.dose, self.state.t, self.last_heated)
        return events

    def seed_dose(self, item, dose: float) -> list:
        """Fixture helper: preset a dose (milestones fire now; a passed fall releases the welds now)."""
        events = self.state.seed_dose(item, dose)
        events += self._fall_physics(events)
        self.visuals.apply(self.state.dose, self.state.t, self.last_heated)
        return events

    def _fall_physics(self, events) -> list:
        out = []
        active = self._eq_active()
        for ev in events:
            if ev["kind"] != "fall" or ev["item"] in self.released:
                continue
            item, released = ev["item"], []
            for e in self.welds[item]:
                if active[e]:
                    active[e] = 0
                    released.append(self.eq_name(e))
            self.released[item] = dict(t=self.state.t, fall_t=ev["t"], welds=released)
            out.append(dict(kind="weld_released", t=self.state.t, item=item, welds=released))
        for item, rel in self.released.items():
            if item not in self.parked and self.state.t + EPS >= rel["fall_t"] + self.p.settle_s:
                out.append(self._park(item))
        self.extra_events.extend(out)
        return out

    def _park(self, item) -> dict:
        np, m, d = self._np, self.model, self.data
        b, e = self.visuals.body[item], self.park[item]
        pos, quat = d.xpos[b].copy(), d.xquat[b].copy()
        data = m.eq_data[e].copy()
        data[0:3] = pos
        data[3:6] = 0.0
        data[6:10] = qconj(tuple(quat))
        data[10] = data[10] if data[10] > 0 else 1.0
        m.eq_data[e] = data
        self._eq_active()[e] = 1
        if self.free_dof[item] is not None:
            k = self.free_dof[item]
            d.qvel[k:k + 6] = 0.0
        for g, _, _ in self.collision[item]:
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
        self.parked[item] = dict(t=self.state.t, eq_data=data.tolist(), pos=pos.tolist())
        return dict(kind="parked", t=self.state.t, item=item, pos=pos.tolist())

    def stage(self, item) -> str:
        return self.state.stage(item)

    def dose(self, item) -> float:
        return float(self.state.dose[item])

    def judge(self, item) -> dict:
        return self.state.judge(item)

    def record(self) -> dict:
        """Per-tick log row (D logs it with every recorded state frame; re-render needs only t and dose)."""
        return dict(t=self.state.t, dose={i: self.state.dose[i] for i in self.items},
                    stage={i: self.state.stage(i) for i in self.items},
                    heated={i: bool(self.last_heated[i]) for i in self.items},
                    fallen=sorted(i for i in self.items if self.state.fallen(i)), parked=sorted(self.parked))

    def snapshot(self) -> dict:
        active = self._eq_active()
        return copy.deepcopy(dict(
            model=self.state.snapshot(), released=self.released, parked=self.parked,
            extra_events=self.extra_events, last_rates=self.last_rates, last_heated=self.last_heated,
            visuals=self.visuals.snapshot(),
            welds_active={self.eq_name(e): int(active[e]) for item in self.items for e in self.welds[item]},
            park_active={item: int(active[self.park[item]]) for item in self.items}))

    def restore(self, snap: dict) -> None:
        snap = copy.deepcopy(snap)
        m, active = self.model, self._eq_active()
        self.state.restore(snap["model"])
        self.released, self.parked = snap["released"], snap["parked"]
        self.extra_events = snap["extra_events"]
        self.last_rates, self.last_heated = snap["last_rates"], snap["last_heated"]
        for item in self.items:
            for e in self.welds[item]:
                name = self.eq_name(e)
                if name in snap["welds_active"]:
                    active[e] = snap["welds_active"][name]
            e = self.park[item]
            if item in self.parked:
                m.eq_data[e] = self._np.array(self.parked[item]["eq_data"], float)
            active[e] = snap["park_active"][item]
            off = item in self.parked
            for g, contype, conaffinity in self.collision[item]:
                m.geom_contype[g] = 0 if off else contype
                m.geom_conaffinity[g] = 0 if off else conaffinity
        if snap.get("visuals"):
            self.visuals.restore(snap["visuals"])
        else:
            self.visuals._written.clear()
            self.visuals._dose_seen.clear()
            self.visuals.apply(self.state.dose, self.state.t, self.last_heated, force=True)

    def summary(self) -> dict:
        out = self.state.summary()
        out.update(released=copy.deepcopy(self.released), parked={k: dict(t=v["t"], pos=v["pos"])
                                                                   for k, v in self.parked.items()},
                   write_count=self.visuals.write_count, zone=self.zone.as_dict())
        return out


def decor_renderer(renderer) -> int:
    """:func:`decor_heat_overlays` for a ``mujoco.Renderer`` right after its ``update_scene``."""
    model = getattr(renderer, "model", None) or getattr(renderer, "_model")
    scene = getattr(renderer, "scene", None) or getattr(renderer, "_scene")
    return decor_heat_overlays(model, scene)
