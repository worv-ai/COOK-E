"""A scenario's ``cameras:`` section: the camera views the Viser page shows, the cameras an episode records, and where
the fixed ones stand. It overrides the matching command-line flags (``--first-person``, ``--wrist-views``,
``--human-oblique-camera-*``, ...); what it leaves out keeps the flag's value.

.. code-block:: yaml

    cameras:
      first_person: {show: true, record: true}   # GR1's head view (Viser) / the recorded gr1_head
      gr1_wrists: {show: true, offset: [0.06, 0.07, 0.12], fov: 85}  # GR1's wrist views (always recorded)
      panda_wrist: {show: true}                  # the Panda's wrist view (Viser only)
      robot: {show: all}                         # a dual-arm rig's views: all, wrists, head or none (always recorded)
      third_person: {record: true}               # the recorded fixed third_person camera
      top_down: {record: true, pos: [-0.3, 0.05, 2.4], yaw: 0, fov: 70}
      human_right: {show: true, record: true, pos: [0.95, 0.15, 1.65], target: [-0.3, -0.25, 1.05], fov: 50}
      human_left: {show: true, record: true, pos: [-1.55, 0.15, 1.65], target: [-0.3, -0.25, 1.05], fov: 50}
      over_the_shoulder:                         # any other name: an extra fixed look-at camera
        label: over the shoulder                 # its name in Viser (tab, editor); default: the key
        pos: [0.4, -1.2, 1.6]
        target: [0.4, -0.3, 0.95]
        fov: 55
        show: true                               # its own Viser tab
        record: true                             # recorded under its key (here over_the_shoulder)
      camera_0: {label: overhead, pos: [-0.3, 0.05, 2.4], yaw: 0, fov: 70}  # yaw, no target: straight down

An extra camera with ``yaw`` instead of ``target`` looks straight down like ``top_down`` (image up = kitchen +y turned
``yaw`` degrees). ``label`` names a camera in Viser only (``title`` is its older spelling); recordings use the key.
Every fixed camera gets a right-panel tab when shown (``show``, default true), and so do the built-in ``top_down`` and
``third_person`` while they are recorded (:meth:`CameraSetup.viewer_extra`).

Fixed cameras (``top_down``, ``human_right``, ``human_left`` and the extra ones) stand in the kitchen frame, metres with
the floor at z = 0 (the ``--human-oblique-camera-*`` flags' frame), so they stay with the kitchen when the island or
the layout changes. The layout editor (``--layout-edit``, layout_editor.py) moves and aims them live, adds cameras
from the browser's view and removes them, and saves this section.
"""

from dataclasses import dataclass, field, replace
import math
import re

from cooke.runtime.episode_cameras import (
    FixedCameras,
    Gr1WristCameras,
    HumanObliqueCamera,
    ThirdPersonCamera,
    TopDownCamera,
)

ROBOT_VIEWS = ("all", "wrists", "head", "none")
HUMAN = ("human_right", "human_left")
BUILTIN_KEYS = {
    "first_person": {"show", "record"},
    "gr1_wrists": {"show", "offset", "fov"},
    "panda_wrist": {"show"},
    "robot": {"show"},
    "third_person": {"record"},
    "top_down": {"record", "pos", "yaw", "fov"},
}
FIXED_KEYS = {"pos", "target", "yaw", "fov", "show", "record", "label", "title"}
DOWN_LEAN = 0.001
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
RESERVED = {
    "gr1_head",
    "gr1_left_wrist",
    "gr1_right_wrist",
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
    "cam_head",
    "cam_left_wrist",
    "cam_right_wrist",
    "cam_corner_left",
}


def default_title(name: str) -> str:
    return name.replace("_", " ").capitalize()


def down_camera(pos, yaw: float, fov: float) -> HumanObliqueCamera:
    """A look-at camera at ``pos`` looking straight down (to within 0.03 degrees), its image up = kitchen +y turned
    ``yaw`` degrees about the vertical: what ``top_down`` shows, as an extra camera."""
    a = math.radians(float(yaw))
    x, y, z = (float(v) for v in pos)
    return HumanObliqueCamera((x, y, z), (x - DOWN_LEAN * math.sin(a), y + DOWN_LEAN * math.cos(a), 0.0), float(fov))


def is_down(view) -> bool:
    """Whether a fixed view is still the straight-down camera its ``yaw`` made (not re-aimed since)."""
    if view.down_yaw is None:
        return False
    return view.camera == down_camera(view.camera.offset, view.down_yaw, view.camera.fov)


@dataclass
class FixedView:
    """One fixed look-at camera: its placement (kitchen frame), whether Viser shows it and whether episodes record it."""

    camera: HumanObliqueCamera
    show: bool = True
    record: bool = True
    title: str = ""
    down_yaw: float | None = None


@dataclass
class CameraSetup:
    """Every camera choice of a launch: the flags' values, then the scenario's ``cameras:`` section over them."""

    first_person: bool = True
    record_head: bool = True
    wrist_views: bool = True
    gr1_wrist: Gr1WristCameras = field(default_factory=Gr1WristCameras)
    panda_wrist_view: bool = True
    robot_views: str = "all"
    record_third_person: bool = True
    top_down: TopDownCamera | None = field(default_factory=TopDownCamera)
    fixed: dict = field(default_factory=dict)

    def viewer_human(self, name: str):
        view = self.fixed.get(name)
        return view.camera if view is not None and view.show else None

    def viewer_extra(self) -> tuple:
        """((name, title, camera), ...) of the right-panel tabs besides the human ones: the shown extra fixed cameras,
        then the recorded built-in ``top_down`` and ``third_person`` (which have no switch to show them otherwise)."""
        tabs = [
            (name, view.title or default_title(name), view.camera)
            for name, view in self.fixed.items()
            if name not in HUMAN and view.show
        ]
        if self.top_down is not None:
            tabs.append(("top_down", "Top down", self.top_down))
        if self.record_third_person:
            tabs.append(("third_person", "Third person", ThirdPersonCamera()))
        return tuple(tabs)

    def record_human(self, name: str):
        view = self.fixed.get(name)
        return view.camera if view is not None and view.record else False

    def record_extra(self):
        cameras = tuple((n, v.camera) for n, v in self.fixed.items() if n not in HUMAN and v.record)
        return FixedCameras(cameras) if cameras else None


def default_setup() -> CameraSetup:
    """The camera flags' defaults: every view shown, both human cameras shown and recorded."""
    return CameraSetup(
        fixed={
            "human_right": FixedView(HumanObliqueCamera()),
            "human_left": FixedView(HumanObliqueCamera.left()),
        }
    )


def _triple(value, where: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{where}: three numbers (metres)")
    out = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{where}: must be finite")
    return out


def _flag(spec: dict, key: str, where: str) -> bool:
    if not isinstance(spec[key], bool):
        raise ValueError(f"{where}.{key}: true or false")
    return spec[key]


def validate(section, where: str = "cameras") -> dict:
    """Check a ``cameras:`` section; returns it normalised (numbers as floats, tuples as lists)."""
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(f"{where}: a mapping of camera name -> settings")
    out = {}
    for name, spec in section.items():
        at = f"{where}.{name}"
        spec = dict(spec or {})
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"{at}: camera names are lower-case letters, digits and underscores")
        keys = BUILTIN_KEYS.get(name, FIXED_KEYS)
        if set(spec) - keys:
            raise ValueError(f"{at}: unknown keys {sorted(set(spec) - keys)} (takes {', '.join(sorted(keys))})")
        if name in RESERVED:
            raise ValueError(f"{at}: {name} is a recorded robot camera's name; pick another")
        for key in ("show", "record"):
            if key in spec and not (name == "robot" and key == "show"):
                spec[key] = _flag(spec, key, at)
        if name == "robot" and "show" in spec and spec["show"] not in ROBOT_VIEWS:
            raise ValueError(f"{at}.show: one of {', '.join(ROBOT_VIEWS)}")
        for key in ("pos", "target", "offset"):
            if key in spec:
                spec[key] = list(_triple(spec[key], f"{at}.{key}"))
        for key in ("fov", "yaw"):
            if key in spec:
                spec[key] = float(spec[key])
                if not math.isfinite(spec[key]):
                    raise ValueError(f"{at}.{key}: must be finite")
        for key in ("label", "title"):
            if key in spec and not isinstance(spec[key], str):
                raise ValueError(f"{at}.{key}: text")
        if name not in BUILTIN_KEYS and {"target", "yaw"} <= set(spec):
            raise ValueError(f"{at}: target or yaw, not both (yaw: a camera looking straight down)")
        if name not in BUILTIN_KEYS and name not in HUMAN and not ("pos" in spec and {"target", "yaw"} & set(spec)):
            raise ValueError(
                f"{at}: an extra fixed camera needs pos and a target (or a yaw to look straight down; kitchen frame)"
            )
        out[name] = spec
    camera_setup(out, CameraSetup())
    return out


def camera_setup(section: dict | None, defaults: CameraSetup) -> CameraSetup:
    """``defaults`` (the flags' choices) with the ``cameras:`` section applied over them."""
    setup = replace(defaults, fixed=dict(defaults.fixed))
    for name, spec in (section or {}).items():
        if name == "first_person":
            setup.first_person = spec.get("show", setup.first_person)
            setup.record_head = spec.get("record", setup.record_head)
        elif name == "gr1_wrists":
            setup.wrist_views = spec.get("show", setup.wrist_views)
            setup.gr1_wrist = Gr1WristCameras(
                tuple(spec.get("offset", setup.gr1_wrist.offset)), spec.get("fov", setup.gr1_wrist.fov)
            )
        elif name == "panda_wrist":
            setup.panda_wrist_view = spec.get("show", setup.panda_wrist_view)
        elif name == "robot":
            setup.robot_views = spec.get("show", setup.robot_views)
        elif name == "third_person":
            setup.record_third_person = spec.get("record", setup.record_third_person)
        elif name == "top_down":
            base = setup.top_down or TopDownCamera()
            if spec.get("record", setup.top_down is not None):
                setup.top_down = TopDownCamera(
                    tuple(spec.get("pos", base.offset)), spec.get("yaw", base.yaw), spec.get("fov", base.fov)
                )
            else:
                setup.top_down = None
        else:
            base = setup.fixed.get(name)
            if base is None:
                base = FixedView(HumanObliqueCamera.left() if name == "human_left" else HumanObliqueCamera())
            pos, fov = tuple(spec.get("pos", base.camera.offset)), spec.get("fov", base.camera.fov)
            down = spec["yaw"] if "yaw" in spec else None if "target" in spec else base.down_yaw
            if down is not None:
                camera = down_camera(pos, down, fov)
            else:
                camera = HumanObliqueCamera(pos, tuple(spec.get("target", base.camera.target)), fov)
            title = spec.get("label", spec.get("title", base.title))
            setup.fixed[name] = FixedView(
                camera, spec.get("show", base.show), spec.get("record", base.record), title, down
            )
    return setup


def to_section(setup: CameraSetup) -> dict:
    """The complete ``cameras:`` section of a setup (what the layout editor saves)."""
    section = {
        "first_person": {"show": setup.first_person, "record": setup.record_head},
        "gr1_wrists": {
            "show": setup.wrist_views,
            "offset": [round(float(v), 4) for v in setup.gr1_wrist.offset],
            "fov": round(float(setup.gr1_wrist.fov), 2),
        },
        "panda_wrist": {"show": setup.panda_wrist_view},
        "robot": {"show": setup.robot_views},
        "third_person": {"record": setup.record_third_person},
    }
    top = setup.top_down
    section["top_down"] = (
        {"record": True, "pos": [round(float(v), 4) for v in top.offset], "yaw": float(top.yaw), "fov": float(top.fov)}
        if top is not None
        else {"record": False}
    )
    for name, view in setup.fixed.items():
        entry = {"label": view.title} if view.title and view.title != default_title(name) else {}
        entry["pos"] = [round(float(v), 4) for v in view.camera.offset]
        if is_down(view):
            entry["yaw"] = round(float(view.down_yaw), 2)
        else:
            entry["target"] = [round(float(v), 4) for v in view.camera.target]
        entry.update(fov=round(float(view.camera.fov), 2), show=view.show, record=view.record)
        section[name] = entry
    return section
