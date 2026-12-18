"""RoboDojo's ARX X5 and I2RT YAM arms in MuJoCo, built from the URDFs Isaac's robot USDs were made from.

The owner will move between this kitchen, RoboDojo's Isaac runs and the real arms (sim2real / real2sim), so each arm
here is the robot RoboDojo runs, value for value:

- sources: ``Assets/Robots/x5/X5A.urdf`` and ``Assets/Robots/yam/yam_robodojo.urdf`` (built by
  ``scripts/tools/yam_build_assets.py``) with their meshes and ``robot_config.yml`` (TCP = gripper_bias along the
  flange x, gripper range, wrist camera mount); Isaac Lab's articulation configs (RoboDojo
  ``env/robot_manager/robot_config/x5.py``; ``scripts/tools/yam_robodojo_robot.py`` gives the YAM the same drives):
  ``DRIVES``, ``INIT``, gravity off, self-collision; the camera template (``env_cfg/camera/template.py`` d435, through
  ``kitchen_robots.pinhole``);
- kinematics, inertials (principal axes in double precision), limits and effort are written at full float precision
  (``mj_saveLastXML`` rounds to 6 digits); ``gravcomp`` on every body stands for Isaac's ``disable_gravity`` (and the
  real arms' gravity feed-forward);
- arm joints are position servos driven by a ``kitchen_robots.ArmDrive`` preset: "real" (vendor SDK joint PD, rotor
  armature, torque limits) or "isaac" (``DRIVES``: RoboDojo's 4400 / 40 / +-100 N m / armature 0.01);
- colliders are the shapes Isaac cooks: each link mesh's convex hull (precomputed with qhull, MuJoCo would compute the
  same hull at every compile), X5 link3 as a convex decomposition (ARX.usd authors ``convexDecomposition``; CoACD
  here), the X5 camera housings' visual meshes (ARX.usd collides them) and the YAM finger boxes. Collision geoms are in
  group 3 (hidden), visual geoms in group 1, and the colliders carry the per-geom part of the PhysX-matching contact
  recipe (``robodojo/mujoco_backend.py``: PhysX friction, condim 4, priority 1, stiff solref / solimp); the global
  impratio / noslip of that recipe are left to the scene;
- the fingers take a ``kitchen_robots.FingerDrive``: coupled (the real grippers: one motor, one actuator on joint7 and
  ``<equality>`` joint8 = joint7, rotor armature) or independent (Isaac: joint7 and joint8 each position-driven).

``arm_mjcf(robot, finger, arm)`` returns one canonical, unprefixed arm MJCF from a content-addressed cache: bodies named
after the URDF links (the root link is the base body, at the origin), joints and actuators ``joint1..8`` (coupled
fingers: no actuator ``joint8``), site ``tcp`` on the flange, camera ``wrist_cam``; no ``<default>``, ``<option>``,
lights or keyframe. ``add_arm`` inserts a prefixed copy into a scene MJCF tree with the scene names of plan §2.1
(``arx5_left_joint1``, ``yam_right_tcp``, ``cam_left_wrist``). ``arm_report`` lists every spec value with its source,
for episode metadata. ``tests/test_robodojo_arms.py`` checks all of it against the source files and the Isaac-side
reference (``tests/data/robodojo_robot_reference.json``, written by ``scripts/tools/usd_robot_reference.py``).

Not the same as Isaac (``CANNOT_MATCH``): MuJoCo's soft contacts, solver and soft joint limits; no 5 rad/s joint
velocity clamp; the 2 ms kitchen step; PhysX's 64-vertex hull cooking and its own convex decomposition; the renderer.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import functools
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import TYPE_CHECKING
import warnings
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from cooke.robot.kitchen_robots import ArmDrive, FingerDrive

REPO = Path(__file__).resolve().parents[2]
ROBOTS = ("arx5", "yam")
LABELS = {"arx5": "ARX X5", "yam": "I2RT YAM"}
BUILDER_VERSION = 1

_FILES = {"arx5": ("x5", "X5A.urdf", "ARX.usd"), "yam": ("yam", "yam_robodojo.urdf", "yam.usd")}
_FIX = {
    "arx5": "~/miniconda3/envs/RoboDojo/bin/python scripts/tools/fetch_robodojo_assets.py stack_bowls "
    "(always fetches Robots/x5/*)",
    "yam": "~/miniconda3/envs/RoboDojo/bin/python scripts/tools/yam_build_assets.py --no-spheres "
    "(needs third_party/i2rt)",
}
EXPECTED_SHA256 = {
    "x5/X5A.urdf": "7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423",
    "x5/robot_config.yml": "9de4f63b84c0f730623c09af7a2d530d84973981397280b6e4b626b50ba6f1c9",
    "x5/ARX.usd": "5723a835bf5627a935a8dabb3a44447725bd1465243ce791e221b3e990121d63",
    "yam/yam_robodojo.urdf": "c7d3a66d699ed8255d5b9a71a3ab4ece99d81c82e10b6499fb237b32bb7493d6",
    "yam/robot_config.yml": "f915c763127f141132a69b11993be5090b8ebe4a2400f09881f747b26724b019",
    "yam/yam.usd": "2568d1470c36f0b9b29a032b280def97c03fb8da3c11b72a3abbdb44c98dbc58",
}

ISAAC_X5_CONFIG = REPO / "third_party/RoboDojo/env/robot_manager/robot_config/x5.py"
ISAAC_YAM_CONFIG = REPO / "scripts/tools/yam_robodojo_robot.py"
ISAAC_CONFIG = {"arx5": ISAAC_X5_CONFIG, "yam": ISAAC_YAM_CONFIG}
DRIVES = {
    robot: {
        "arm": {"joints": (1, 2, 3, 4, 5, 6), "kp": 4400.0, "kv": 40.0, "effort": 100.0, "velocity": 5.0,
                "armature": 0.01},
        "gripper": {"joints": (7, 8), "kp": 2300.0, "kv": 100.0, "effort": 100.0, "velocity": None, "armature": 0.0},
    }
    for robot in ROBOTS
}  # fmt: skip
REAL_ARM_NOTES = {
    "arx5": {
        "loop_hz": 500,
        "kp_cartesian_ctrl": [200.0, 200.0, 200.0, 120.0, 80.0, 60.0],
        "kd_cartesian_ctrl": [5.0, 5.0, 5.0, 1.0, 1.0, 1.0],
        "gravity": "SDK gravity feed-forward (gravcomp here)",
        "source": "arx5-sdk c160db7 include/app/config.h:353-354 (cartesian controller), 500 Hz loop",
    },
    "yam": {
        "loop_hz": 250,
        "gravity_comp_factors": [1.0, 1.1, 1.1, 1.2, 1.0, 1.0],
        "gravity": "I2RT gravity feed-forward scaled per joint (not modelled: gravcomp 1 here)",
        "source": "i2rt 120c3c8 robots/config/yam_v1.yml (CAN 250 Hz, gravity_comp_factor)",
    },
}
INIT = {
    "arx5": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.044, 0.044),
    "yam": (0.0, 0.15, 0.15, 0.0, 0.0, 0.0, -0.04695, -0.04695),
}
ISAAC_SELF_COLLISION = {"arx5": True, "yam": False}
YAM_SELF_COLLISION_IGNORE = {
    "base": ["link1", "link2"],
    "link1": ["base", "link2", "link3"],
    "link2": ["base", "link1", "link3", "link4"],
    "link3": ["link1", "link2", "link4", "link5"],
    "link4": ["link2", "link3", "link5", "gripper"],
    "link5": ["link3", "link4", "gripper"],
    "gripper": ["link4", "link5"],
}
PHYSX_CONTACT = {
    "friction": (0.55, 0.01, 0.0),
    "condim": 4,
    "priority": 1,
    "solref": (0.004, 1.0),
    "solimp": (0.95, 0.99, 0.001, 0.5, 2.0),
}
DECOMPOSE = {"arx5": ("link3",), "yam": ()}
VISUAL_COLLIDERS = {"arx5": ("camera_base", "camera"), "yam": ()}
COACD = {"threshold": 0.05, "max_convex_hull": 32, "seed": 0}
PHYSX_DERIVED_INERTIALS = {
    "arx5": {
        "camera_base": {
            "mass": 0.0501895435154438,
            "com": (0.001938956556841731, 8.69017094373703e-06, 0.032338857650756836),
            "inertia": ((1e-4, 0.0, 0.0), (0.0, 1e-4, 0.0), (0.0, 0.0, 1e-4)),
        },
        "camera": {
            "mass": 0.04484676942229271,
            "com": (-0.012682110071182251, -0.0002134105161530897, 0.00030150177190080285),
            "inertia": ((1e-4, 0.0, 0.0), (0.0, 1e-4, 0.0), (0.0, 0.0, 1e-4)),
        },
    },
    "yam": {},
}
VISUAL_LOD_FACES = 60000
COLLISION_RGBA = "0.85 0.35 0.2 0.5"
GLB_RGBA_FALLBACK = "0.5 0.5 0.5 1"
LOOKS = ("real", "vendor")
_BLACK, _WHITE = "0.07 0.07 0.08 1", "0.92 0.92 0.92 1"
REAL_FINISH = {
    "yam": {
        "base": _BLACK, "link1": _BLACK, "link2": _WHITE, "link3": _WHITE, "link4": _BLACK, "link5": _BLACK,
        "gripper": _BLACK, "tip_left": _BLACK, "tip_right": _BLACK,
    },
}  # fmt: skip
CANNOT_MATCH = (
    "contacts: MuJoCo soft contacts and friction cone vs PhysX (per-geom recipe only; scene impratio/noslip unchanged)",
    "solver: MuJoCo Newton vs PhysX TGS with 8 position / 0 velocity iterations, max_depenetration_velocity 5",
    "joint limits: MuJoCo soft limits vs PhysX hard limits",
    "no 5 rad/s joint velocity clamp (Isaac velocity_limit_sim); the XR teleop limits joint speed",
    "step: kitchen 2 ms implicitfast vs Isaac 4 ms with 25 Hz actions",
    "colliders: exact qhull hulls vs PhysX's 64-vertex cooked hulls; CoACD vs PhysX convex decomposition (X5 link3)",
    "renderer: MuJoCo OpenGL pinhole vs Isaac RTX",
)


def assets_root() -> Path:
    """RoboDojo's Assets folder: $ROBODOJO_ASSETS or third_party/RoboDojo/Assets."""
    return Path(os.environ.get("ROBODOJO_ASSETS") or REPO / "third_party" / "RoboDojo" / "Assets").expanduser()


def cache_root() -> Path:
    """$ROBODOJO_ARMS_CACHE, else ${XDG_CACHE_HOME:-~/.cache}/cooke/robodojo_arms."""
    if os.environ.get("ROBODOJO_ARMS_CACHE"):
        return Path(os.environ["ROBODOJO_ARMS_CACHE"]).expanduser()
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "cooke" / "robodojo_arms"


def _check_robot(robot: str) -> None:
    if robot not in ROBOTS:
        raise ValueError(f"Unknown RoboDojo arm {robot!r}; expected one of {ROBOTS}")


def arm_sources(robot: str) -> dict[str, Path]:
    """The arm's source files (urdf, robot_config, usd, mesh:...); a FileNotFoundError names the command making them."""
    _check_robot(robot)
    folder, urdf_name, usd_name = _FILES[robot]
    base = (assets_root() / "Robots" / folder).resolve()
    files = {"urdf": base / urdf_name, "robot_config": base / "robot_config.yml", "usd": base / usd_name}
    for key in ("urdf", "robot_config"):
        if not files[key].is_file():
            raise FileNotFoundError(f"{LABELS[robot]} source {files[key]} is missing. Make it with: {_FIX[robot]}")
    for mesh in sorted(set(_urdf_meshes(files["urdf"]))):
        if not mesh.is_file():
            raise FileNotFoundError(f"{LABELS[robot]} mesh {mesh} is missing. Make it with: {_FIX[robot]}")
        files[f"mesh:{mesh.relative_to(base)}"] = mesh
    for key, path in files.items():
        rel = f"{folder}/{path.name}"
        if key in ("urdf", "robot_config", "usd") and rel in EXPECTED_SHA256 and path.is_file():
            if file_sha256(path) != EXPECTED_SHA256[rel]:
                warnings.warn(f"{path} differs from the file RoboDojo's runs used (sha256 {EXPECTED_SHA256[rel][:12]})")
    return files


@functools.lru_cache(maxsize=None)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    st = Path(path).stat()
    return _sha256(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)


def _urdf_meshes(urdf: Path) -> list[Path]:
    root = ET.parse(urdf).getroot()
    return [(urdf.parent / m.get("filename")).resolve() for m in root.iter("mesh")]


def robot_config(robot: str) -> dict:
    """The arm's RoboDojo robot_config.yml."""
    import yaml

    return yaml.safe_load(arm_sources(robot)["robot_config"].read_text())


def _where(path: Path, pattern: str) -> str:
    """'repo/relative/path:line' of the first line matching ``pattern`` (sources in arm_report)."""
    rel = os.path.relpath(path, REPO)
    try:
        for n, line in enumerate(Path(path).read_text().splitlines(), 1):
            if re.search(pattern, line):
                return f"{rel}:{n}"
    except OSError:
        pass
    return rel


def _floats(text: str | None, n: int = 3) -> list[float]:
    return [float(v) for v in (text or " ".join(["0"] * n)).split()]


def _rpy_matrix(rpy) -> np.ndarray:
    return Rotation.from_euler("xyz", rpy).as_matrix()


def _wxyz(R: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return -q if q[0] < 0 else q


def _fmt(values) -> str:
    return " ".join(repr(float(v)) for v in np.ravel(values))


def parse_urdf(path: Path) -> tuple[dict, list[dict], str]:
    """(links, joints, root link) of a URDF; meshes as absolute paths, inertia as the full tensor in the link frame."""
    root = ET.parse(path).getroot()
    materials = {
        m.get("name"): _floats(m.find("color").get("rgba"), 4)
        for m in root.findall("material")
        if m.find("color") is not None
    }
    links = {}
    for link in root.findall("link"):
        entry = {"name": link.get("name"), "inertial": None, "visual": [], "collision": []}
        inertial = link.find("inertial")
        if inertial is not None:
            o = inertial.find("origin")
            i = inertial.find("inertia")
            I = np.array(
                [
                    [float(i.get("ixx")), float(i.get("ixy")), float(i.get("ixz"))],
                    [float(i.get("ixy")), float(i.get("iyy")), float(i.get("iyz"))],
                    [float(i.get("ixz")), float(i.get("iyz")), float(i.get("izz"))],
                ]
            )
            R = _rpy_matrix(_floats(o.get("rpy") if o is not None else None))
            entry["inertial"] = {
                "mass": float(inertial.find("mass").get("value")),
                "com": _floats(o.get("xyz") if o is not None else None),
                "inertia": R @ I @ R.T,
            }
        for tag in ("visual", "collision"):
            for k, el in enumerate(link.findall(tag)):
                o = el.find("origin")
                geo = el.find("geometry")
                g = {
                    "name": el.get("name") or f"{link.get('name')}_{tag}_{k}",
                    "xyz": _floats(o.get("xyz") if o is not None else None),
                    "rpy": _floats(o.get("rpy") if o is not None else None),
                    "rgba": None,
                }
                mesh, box = geo.find("mesh"), geo.find("box")
                if mesh is not None:
                    g.update(kind="mesh", file=(path.parent / mesh.get("filename")).resolve())
                    g["scale"] = _floats(mesh.get("scale") or "1 1 1")
                elif box is not None:
                    g.update(kind="box", size=_floats(box.get("size")))
                else:
                    raise ValueError(f"{path}: unsupported geometry in {link.get('name')} {tag}")
                mat = el.find("material")
                if mat is not None:
                    color = mat.find("color")
                    g["rgba"] = _floats(color.get("rgba"), 4) if color is not None else materials.get(mat.get("name"))
                entry[tag].append(g)
        links[entry["name"]] = entry
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        axis = j.find("axis")
        limit = j.find("limit")
        joints.append(
            {
                "name": j.get("name"),
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "xyz": _floats(o.get("xyz") if o is not None else None),
                "rpy": _floats(o.get("rpy") if o is not None else None),
                "axis": _floats(axis.get("xyz")) if axis is not None else [1.0, 0.0, 0.0],
                "lower": float(limit.get("lower", 0)) if limit is not None else None,
                "upper": float(limit.get("upper", 0)) if limit is not None else None,
                "effort": float(limit.get("effort")) if limit is not None and limit.get("effort") else None,
                "velocity": float(limit.get("velocity")) if limit is not None and limit.get("velocity") else None,
            }
        )
    children = {j["child"] for j in joints}
    roots = [name for name in links if name not in children]
    if len(roots) != 1:
        raise ValueError(f"{path}: expected one root link, found {roots}")
    return links, joints, roots[0]


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray, note: str) -> None:
    with open(path, "w") as f:
        f.write(f"# {note}\n")
        f.write("".join(f"v {a!r} {b!r} {c!r}\n" for a, b, c in np.asarray(vertices, float).tolist()))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in np.asarray(faces, int).tolist()))


@functools.lru_cache(maxsize=None)
def _load_mesh(path: str):
    import trimesh

    return trimesh.load(path, force="mesh", process=False)


def _glb_rgba(path: Path) -> str:
    """Base colour of a GLB's first material (the URDF gives the camera housings none)."""
    import trimesh

    scene = trimesh.load(path)
    for geom in getattr(scene, "geometry", {}).values():
        factor = getattr(getattr(geom.visual, "material", None), "baseColorFactor", None)
        if factor is not None:
            return _fmt(np.asarray(factor, float) / 255.0)
    return GLB_RGBA_FALLBACK


def _hull(vertices: np.ndarray):
    import trimesh

    return trimesh.Trimesh(vertices, process=False).convex_hull


def _coacd_parts(mesh) -> tuple[list, str]:
    try:
        import coacd
    except ImportError:
        warnings.warn("coacd is not installed: X5 link3 collides as one convex hull (Isaac: convex decomposition)")
        return [_hull(mesh.vertices)], "convex hull (coacd missing)"
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)), **COACD)
    return [_hull(np.asarray(v)) for v, _ in parts], f"CoACD {COACD} -> {len(parts)} convex parts"


def _versions() -> dict[str, str]:
    out = {"mujoco": mujoco.__version__}
    for pkg in ("trimesh", "coacd", "numpy", "scipy"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "missing"
    return out


def cache_key(robot: str) -> str:
    """sha256 over everything the build reads (plan §3.7), first 16 hex digits. It includes the folder the sources are
    read from: arm.xml names their meshes by absolute path, so a copy of the code in another folder gets its own build
    and never reuses one whose meshes were in a folder that has since moved or been deleted."""
    files = arm_sources(robot)
    parts = [f"v{BUILDER_VERSION}", robot, str(files["urdf"].parent)]
    parts += [f"{k}={file_sha256(p)}" for k, p in sorted(files.items()) if k != "usd"]
    parts.append(file_sha256(Path(__file__)))
    parts.append(
        repr(
            (
                DRIVES[robot],
                INIT[robot],
                ISAAC_SELF_COLLISION[robot],
                YAM_SELF_COLLISION_IGNORE,
                PHYSX_CONTACT,
                DECOMPOSE[robot],
                VISUAL_COLLIDERS[robot],
                COACD,
                PHYSX_DERIVED_INERTIALS[robot],
                VISUAL_LOD_FACES,
                _wrist_pinhole(robot),
            )
        )
    )
    parts.append(repr(sorted(_versions().items())))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _wrist_pinhole(robot: str) -> dict:
    from cooke.robot.kitchen_robots import pinhole

    cam = robot_config(robot)["camera"][0]
    return {k: float(v) for k, v in pinhole(cam["type"]).items() if k != "K"}


def _built(robot: str, key: str) -> Path:
    folder = cache_root() / robot / key
    if (folder / "arm.xml").is_file() and (folder / "build_info.json").is_file():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=folder.parent))
    try:
        _build(robot, key, tmp, folder)
        try:
            os.replace(tmp, folder)
        except OSError:
            if not (folder / "arm.xml").is_file():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return folder


def build_dir(robot: str) -> Path:
    """The arm's cache folder (arm.xml, meshes/, build_info.json), built on first use."""
    return _built(robot, cache_key(robot))


def _build(robot: str, key: str, out: Path, final: Path) -> None:
    """Write arm.xml (Isaac's gripper drive on the fingers), meshes/ and build_info.json into ``out``; mesh paths in
    arm.xml point into ``final`` (the published folder)."""
    files = arm_sources(robot)
    cfg = robot_config(robot)
    links, joints, base = parse_urdf(files["urdf"])
    (out / "meshes").mkdir()
    notes = {"colliders": {}, "visual_lod": {}}

    def mesh_asset(name: str, path: Path, scale=None) -> str:
        el = ET.SubElement(asset, "mesh", name=name, file=str(path))
        if scale is not None and list(scale) != [1.0, 1.0, 1.0]:
            el.set("scale", _fmt(scale))
        return name

    def cached_obj(name: str, vertices, faces, note: str) -> Path:
        _write_obj(out / "meshes" / f"{name}.obj", vertices, faces, note)
        return final / "meshes" / f"{name}.obj"

    mjcf = ET.Element("mujoco", model=robot)
    ET.SubElement(mjcf, "compiler", angle="radian", autolimits="true")
    asset = ET.SubElement(mjcf, "asset")
    worldbody = ET.SubElement(mjcf, "worldbody")
    bodies = {base: ET.SubElement(worldbody, "body", name=base, gravcomp="1")}
    children = {}
    for j in joints:
        children.setdefault(j["parent"], []).append(j)
    order = [base]
    for name in order:
        for j in children.get(name, []):
            R = _rpy_matrix(j["rpy"])
            body = ET.SubElement(
                bodies[name], "body", name=j["child"], pos=_fmt(j["xyz"]), quat=_fmt(_wxyz(R)), gravcomp="1"
            )
            bodies[j["child"]] = body
            order.append(j["child"])
            if j["type"] == "fixed":
                continue
            if j["type"] not in ("revolute", "prismatic"):
                raise ValueError(f"{files['urdf']}: joint {j['name']} type {j['type']} not supported")
            k = int(j["name"].removeprefix("joint"))
            group = "arm" if k in DRIVES[robot]["arm"]["joints"] else "gripper"
            ET.SubElement(
                body,
                "joint",
                name=j["name"],
                type="hinge" if j["type"] == "revolute" else "slide",
                axis=_fmt(j["axis"]),
                limited="true",
                range=_fmt([j["lower"], j["upper"]]),
                armature=repr(DRIVES[robot][group]["armature"]),
                damping="0",
                frictionloss="0",
                stiffness="0",
                actuatorfrclimited="true",
                actuatorfrcrange=_fmt([-j["effort"], j["effort"]]),
            )
    derived = PHYSX_DERIVED_INERTIALS[robot]
    for name in order:
        link, body = links[name], bodies[name]
        inertial = link["inertial"]
        if inertial is None and name in derived:
            inertial = {
                "mass": derived[name]["mass"],
                "com": derived[name]["com"],
                "inertia": np.asarray(derived[name]["inertia"]),
            }
        if inertial is not None:
            diag, axes = np.linalg.eigh(np.asarray(inertial["inertia"], float))
            if np.linalg.det(axes) < 0:
                axes[:, 0] = -axes[:, 0]
            el = ET.Element(
                "inertial",
                pos=_fmt(inertial["com"]),
                quat=_fmt(_wxyz(axes)),
                mass=repr(float(inertial["mass"])),
                diaginertia=_fmt(diag),
            )
            body.insert(0, el)
        for g in link["visual"]:
            gpos, gquat = _fmt(g["xyz"]), _fmt(_wxyz(_rpy_matrix(g["rpy"])))
            path, rgba = g["file"], _fmt(g["rgba"]) if g["rgba"] is not None else None
            glb = path.suffix.lower() == ".glb"
            if glb:
                rgba = rgba or _glb_rgba(path)
            mesh = _load_mesh(str(path))
            if glb or len(mesh.faces) > VISUAL_LOD_FACES:
                vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
                note = f"{path.name}" + (" (GLB as stored, no axis change)" if glb else "")
                if len(faces) > VISUAL_LOD_FACES:
                    from cooke.kitchen.objaverse_objects import _cluster_decimate

                    n = len(faces)
                    vertices, faces = _cluster_decimate(vertices, faces, VISUAL_LOD_FACES)
                    notes["visual_lod"][g["name"]] = f"{path.name}: {n} -> {len(faces)} faces (vertex clustering)"
                    note += f", render LOD {n} -> {len(faces)} faces"
                path = cached_obj(g["name"], vertices, faces, note)
            ET.SubElement(
                body,
                "geom",
                name=g["name"],
                type="mesh",
                mesh=mesh_asset(g["name"], path, g.get("scale")),
                pos=gpos,
                quat=gquat,
                group="1",
                contype="0",
                conaffinity="0",
                density="0",
                rgba=rgba or GLB_RGBA_FALLBACK,
            )
        colliders = list(link["collision"])
        if name in VISUAL_COLLIDERS[robot]:
            colliders += [dict(g, name=g["name"].replace("_visual_", "_collision_")) for g in link["visual"]]
        for g in colliders:
            common = dict(
                pos=_fmt(g["xyz"]),
                quat=_fmt(_wxyz(_rpy_matrix(g["rpy"]))),
                group="3",
                contype="1",
                conaffinity="1",
                condim=str(PHYSX_CONTACT["condim"]),
                priority=str(PHYSX_CONTACT["priority"]),
                friction=_fmt(PHYSX_CONTACT["friction"]),
                solref=_fmt(PHYSX_CONTACT["solref"]),
                solimp=_fmt(PHYSX_CONTACT["solimp"]),
                margin="0",
                gap="0",
                density="0",
                rgba=COLLISION_RGBA,
            )
            if g["kind"] == "box":
                ET.SubElement(body, "geom", name=g["name"], type="box", size=_fmt(np.asarray(g["size"]) / 2), **common)
                notes["colliders"][g["name"]] = "box"
                continue
            mesh = _load_mesh(str(g["file"]))
            vertices = np.asarray(mesh.vertices) * np.asarray(g.get("scale", [1, 1, 1]))
            if name in DECOMPOSE[robot]:
                hulls, note = _coacd_parts(type(mesh)(vertices, np.asarray(mesh.faces), process=False))
            else:
                hulls, note = [_hull(vertices)], "convex hull (qhull)"
            notes["colliders"][g["name"]] = note
            for k, h in enumerate(hulls):
                gname = g["name"] if len(hulls) == 1 else f"{g['name']}_p{k}"
                path = cached_obj(gname, h.vertices, h.faces, f"{note} of {g['file'].name}")
                ET.SubElement(body, "geom", name=gname, type="mesh", mesh=mesh_asset(gname, path), **common)
    flange = bodies[cfg["ee_link"]]
    ET.SubElement(
        flange,
        "site",
        name="tcp",
        pos=_fmt([float(cfg["gripper_bias"]), 0.0, 0.0]),
        quat="1.0 0.0 0.0 0.0",
        size="0.005",
        group="4",
        rgba="1 0.1 0.1 1",
    )
    cam = cfg["camera"][0]
    pin = _wrist_pinhole(robot)
    ET.SubElement(
        bodies[cam["link"]],
        "camera",
        name="wrist_cam",
        pos=_fmt([float(v) for v in cam["pos"]]),
        quat=_fmt(_wxyz(Rotation.from_euler("XYZ", [float(v) for v in cam["ori"]], degrees=True).as_matrix())),
        fovy=repr(float(pin["fovy_deg"])),
        resolution=f"{int(pin['width'])} {int(pin['height'])}",
        mode="fixed",
    )
    contact = ET.SubElement(mjcf, "contact")
    pairs = {tuple(sorted((j["parent"], j["child"]))) for j in joints}
    if robot == "yam":
        pairs |= {tuple(sorted((a, b))) for a, bs in YAM_SELF_COLLISION_IGNORE.items() for b in bs}
    for a, b in sorted(pairs):
        ET.SubElement(contact, "exclude", name=f"{a}__{b}", body1=a, body2=b)
    actuator = ET.SubElement(mjcf, "actuator")
    for j in joints:
        if j["type"] == "fixed":
            continue
        k = int(j["name"].removeprefix("joint"))
        group = "arm" if k in DRIVES[robot]["arm"]["joints"] else "gripper"
        drive = DRIVES[robot][group]
        ctrl = [j["lower"], j["upper"]] if group == "arm" else [float(v) for v in cfg["gripper_scale"]]
        ET.SubElement(
            actuator,
            "position",
            name=j["name"],
            joint=j["name"],
            kp=repr(drive["kp"]),
            kv=repr(drive["kv"]),
            forcelimited="true",
            forcerange=_fmt([-drive["effort"], drive["effort"]]),
            ctrllimited="true",
            ctrlrange=_fmt(ctrl),
        )
    ET.indent(mjcf, "  ")
    xml = ET.tostring(mjcf, encoding="unicode")
    (out / "arm.xml").write_text(xml + "\n")
    model = mujoco.MjModel.from_xml_string(xml.replace(str(final), str(out)))
    info = {
        "robot": robot,
        "key": key,
        "builder_version": BUILDER_VERSION,
        "sources": {os.path.relpath(p, REPO): file_sha256(p) for k, p in files.items() if p.is_file()},
        "versions": _versions(),
        "notes": notes,
        "report": _report(robot, model, cfg, links, joints, base, notes, key),
    }
    (out / "build_info.json").write_text(json.dumps(info, indent=1) + "\n")
    _load_mesh.cache_clear()


def arm_mjcf(robot: str, finger: FingerDrive | None = None, arm: ArmDrive | None = None) -> Path:
    """Path of the canonical single-arm MJCF of ``robot`` ("arx5" | "yam") with ``arm`` on joint1..6 and ``finger`` on
    joint7 / joint8.

    ``arm`` (a ``kitchen_robots.ArmDrive``) defaults to ``arm_drive(robot)``, the "real" preset: per joint kp, kv,
    +-force on the position actuators and armature, frictionloss on the joints; gravity stays compensated (gravcomp)
    for every preset. ``finger`` (a ``kitchen_robots.FingerDrive``) defaults to ``finger_drive(robot)``, also "real".
    Both finger joints get ``finger.armature``. ``finger.coupled``: one position actuator ``joint7`` with 2 kp, 2 kv,
    +-2 force (one motor drives both fingers) and ``<equality joint>`` joint8 = joint7 (the URDF axes mirror each other,
    so equal joint values close both pads together); otherwise actuators ``joint7`` and ``joint8`` with kp, kv, +-force
    each. ``max_speed`` of either drive is the drivers' target ramp, not part of the model.

    The base build (Isaac's drives) is cached by content (``cache_key``); each (arm, finger) drive pair is a small
    variant file next to it, named by a hash of the values that reach the model (``arm_<hash>.xml``).
    """
    folder = build_dir(robot)
    finger = finger if finger is not None else _default_finger(robot)
    arm = arm if arm is not None else _default_arm(robot)
    fv, av = finger_values(finger), arm_values(arm)
    tag = hashlib.sha256(repr((sorted(fv.items()), sorted(av.items()))).encode()).hexdigest()[:12]
    variant = folder / f"arm_{tag}.xml"
    if variant.is_file():
        return variant
    root = ET.parse(folder / "arm.xml").getroot()
    actuator = root.find("actuator")
    for k in range(6):
        name = f"joint{k + 1}"
        joint = root.find(f".//joint[@name='{name}']")
        joint.set("armature", repr(av["armature"][k]))
        joint.set("frictionloss", repr(av["frictionloss"][k]))
        act = actuator.find(f"position[@name='{name}']")
        act.set("kp", repr(av["kp"][k]))
        act.set("kv", repr(av["kv"][k]))
        act.set("forcerange", _fmt([-av["force"][k], av["force"][k]]))
    for name in FINGER_JOINTS:
        root.find(f".//joint[@name='{name}']").set("armature", repr(fv["armature"]))
    k = 2.0 if fv["coupled"] else 1.0
    for name in FINGER_JOINTS:
        act = actuator.find(f"position[@name='{name}']")
        if fv["coupled"] and name != FINGER_JOINTS[0]:
            actuator.remove(act)
            continue
        act.set("kp", repr(k * fv["kp"]))
        act.set("kv", repr(k * fv["kv"]))
        act.set("forcerange", _fmt([-k * fv["force"], k * fv["force"]]))
        act.set("ctrlrange", _fmt(fv["ctrlrange"]))
    if fv["coupled"]:
        equality = root.find("equality")
        if equality is None:
            equality = ET.Element("equality")
            root.insert(list(root).index(actuator), equality)
        ET.SubElement(
            equality, "joint", name="finger_coupling", joint1=FINGER_JOINTS[1], joint2=FINGER_JOINTS[0],
            polycoef="0 1 0 0 0",
        )  # fmt: skip
        effort = float(root.find(f".//joint[@name='{FINGER_JOINTS[0]}']").get("actuatorfrcrange").split()[1])
        if 2 * fv["force"] > effort:
            warnings.warn(f"{robot}: coupled finger force 2 x {fv['force']} N exceeds the URDF effort {effort} N")
    ET.indent(root, "  ")
    tmp = variant.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(ET.tostring(root, encoding="unicode") + "\n")
    os.replace(tmp, variant)
    return variant


def arm_values(arm: ArmDrive) -> dict:
    """The model-relevant fields of an ArmDrive, per joint 1..6 (``max_speed`` is the drivers' target ramp)."""

    def six(v):
        v = np.broadcast_to(np.asarray(v, float), (6,))
        return tuple(float(x) for x in v)

    return {k: six(getattr(arm, k)) for k in ("kp", "kv", "force", "armature", "frictionloss")}


FINGER_JOINTS = ("joint7", "joint8")


def finger_values(finger: FingerDrive) -> dict:
    """The model-relevant fields of a FingerDrive (per finger joint; ``max_speed`` is the drivers' target ramp)."""
    return {
        "kp": float(finger.kp),
        "kv": float(finger.kv),
        "force": float(finger.force),
        "ctrlrange": tuple(float(v) for v in finger.ctrlrange),
        "armature": float(getattr(finger, "armature", 0.0)),
        "coupled": bool(getattr(finger, "coupled", False)),
    }


def _default_arm(robot: str) -> ArmDrive:
    from cooke.robot.kitchen_robots import arm_drive

    return arm_drive(robot)


def _default_finger(robot: str) -> FingerDrive:
    from cooke.robot.kitchen_robots import finger_drive

    return finger_drive(robot)


def home_qpos(robot: str) -> dict[str, float]:
    """Isaac's start pose (INIT) by canonical joint name joint1..joint8."""
    _check_robot(robot)
    return {f"joint{k + 1}": float(v) for k, v in enumerate(INIT[robot])}


def arm_prefix(robot: str, side: str) -> str:
    """Scene-name prefix of one arm (plan §2.1): "arx5_left_", "yam_right_"."""
    _check_robot(robot)
    if side not in ("left", "right"):
        raise ValueError(f"arm side must be left or right, not {side!r}")
    return f"{robot}_{side}_"


def wrist_camera_name(side: str) -> str:
    """RoboDojo's wrist camera name for an arm side (robot_manager.py: cam_wrist -> cam_left_wrist)."""
    return f"cam_{side}_wrist"


PREFIXED_ATTRS = (
    "name",
    "joint",
    "joint1",
    "joint2",
    "body1",
    "body2",
    "site",
    "target",
    "class",
    "childclass",
    "material",
)


def add_arm(
    scene: ET.Element,
    parent: ET.Element,
    robot: str,
    side: str,
    pos=(0.0, 0.0, 0.0),
    quat=(1.0, 0.0, 0.0, 0.0),
    finger: FingerDrive | None = None,
    arm: ArmDrive | None = None,
    look: str = "real",
) -> dict[str, float]:
    """Insert one prefixed copy of ``arm_mjcf(robot, finger, arm)`` under ``parent`` (a body or the worldbody of the
    MJCF tree ``scene``) with its base body at ``pos`` / ``quat`` (wxyz) in the parent frame; return its start pose by
    scene joint name. ``look`` (:data:`LOOKS`) sets the visual finish: the real arm's colours or the URDF's.

    Every name, and every reference to one, gets ``arm_prefix(robot, side)``; the wrist camera becomes
    ``cam_{side}_wrist``. Meshes are shared by both arms of a robot (``{robot}_<mesh>``, added once). The asset,
    contact, equality (coupled fingers) and actuator entries are appended to the scene's sections (created when
    absent). The scene must use ``<compiler angle="radian">``.
    """
    prefix = arm_prefix(robot, side)
    compiler = scene.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        raise ValueError("RoboDojo arms need a scene with <compiler angle='radian'>")
    if look not in LOOKS:
        raise ValueError(f"Unknown look {look!r}; choose one of {', '.join(LOOKS)}")
    src = ET.parse(arm_mjcf(robot, finger, arm)).getroot()
    finish = REAL_FINISH.get(robot, {}) if look == "real" else {}
    for body in src.iter("body"):
        if body.get("name") in finish:
            for geom in body.findall("geom"):
                if geom.get("group") == "1":
                    geom.set("rgba", finish[body.get("name")])
    mesh_prefix = f"{robot}_"
    for node in src.iter():
        if node.tag == "mesh":
            node.set("name", mesh_prefix + node.get("name"))
            continue
        if node.get("mesh"):
            node.set("mesh", mesh_prefix + node.get("mesh"))
        for attr in PREFIXED_ATTRS:
            if node.get(attr):
                node.set(attr, prefix + node.get(attr))
    src.find(f".//camera[@name='{prefix}wrist_cam']").set("name", wrist_camera_name(side))
    base = src.find("worldbody/body")
    base.set("pos", _fmt(pos))
    base.set("quat", _fmt(quat))
    parent.append(base)
    for name in ("asset", "contact", "equality", "actuator"):
        entries = [] if src.find(name) is None else list(src.find(name))
        if name == "asset":
            have = {m.get("name") for m in scene.findall("asset/mesh")}
            entries = [m for m in entries if m.get("name") not in have]
        if entries:
            section = scene.find(name)
            if section is None:
                section = ET.SubElement(scene, name)
            section.extend(entries)
    return {prefix + name: value for name, value in home_qpos(robot).items()}


def _plain(drive) -> dict:
    d = asdict(drive) if is_dataclass(drive) else dict(vars(drive))
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


def arm_report(robot: str, finger: FingerDrive | None = None, arm: ArmDrive | None = None) -> dict:
    """Every spec value of ``arm_mjcf(robot, finger, arm)`` with its source (repo path:line), JSON-serialisable; both
    arm presets (``arm_presets``) and every finger preset (``finger_presets``) are listed for comparison."""
    from cooke.robot.kitchen_robots import ARM_PRESETS, FINGER_PRESETS, arm_drive, finger_drive

    info = json.loads((build_dir(robot) / "build_info.json").read_text())
    report = info["report"]
    finger = finger if finger is not None else _default_finger(robot)
    arm = arm if arm is not None else _default_arm(robot)
    fv, av = finger_values(finger), arm_values(arm)
    k = 2.0 if fv["coupled"] else 1.0
    report["arm_drive"] = _plain(arm)
    report["finger_drive"] = _plain(finger)
    report["arm_presets"] = {p: _plain(arm_drive(robot, p)) for p in ARM_PRESETS}
    report["finger_presets"] = {p: _plain(finger_drive(robot, p)) for p in FINGER_PRESETS}
    report["finger_layout"] = (
        "coupled: one actuator joint7 (2 kp, 2 kv, +-2 force), <equality joint> joint8 = joint7"
        if fv["coupled"]
        else "independent: actuators joint7 and joint8 (kp, kv, +-force each)"
    )
    for joint in report["joints"]:
        n = int(joint["name"].removeprefix("joint"))
        if n <= 6:
            joint["armature"] = av["armature"][n - 1]
            joint["frictionloss"] = av["frictionloss"][n - 1]
            joint["actuator"] = {
                "kp": av["kp"][n - 1],
                "kv": av["kv"][n - 1],
                "forcerange": [-av["force"][n - 1], av["force"][n - 1]],
                "ctrlrange": joint["range"],
                "source": report["arm_drive"]["source"],
            }
            continue
        joint["armature"] = fv["armature"]
        joint["actuator"] = (
            None
            if fv["coupled"] and joint["name"] != FINGER_JOINTS[0]
            else {
                "kp": k * fv["kp"],
                "kv": k * fv["kv"],
                "forcerange": [-k * fv["force"], k * fv["force"]],
                "ctrlrange": list(fv["ctrlrange"]),
                "source": report["finger_drive"]["source"],
            }
        )
    report["mjcf"] = str(arm_mjcf(robot, finger, arm))
    return report


def _report(robot, model, cfg, links, joints, base, notes, key) -> dict:
    files = arm_sources(robot)
    urdf, rcfg, isaac = files["urdf"], files["robot_config"], ISAAC_CONFIG[robot]
    template = REPO / "third_party/RoboDojo/env_cfg/camera/template.py"
    mounts = REPO / "third_party/RoboDojo/env_cfg/robot" / ("dual_x5.yml" if robot == "arx5" else "dual_yam.yml")
    backend = REPO / "cooke/motion/mujoco_backend.py"
    out = {
        "robot": robot,
        "label": LABELS[robot],
        "cache_key": key,
        "sources": {
            "urdf": os.path.relpath(urdf, REPO),
            "robot_config": os.path.relpath(rcfg, REPO),
            "usd": os.path.relpath(files["usd"], REPO),
            "isaac_articulation": os.path.relpath(isaac, REPO),
            "isaac_mounts": os.path.relpath(mounts, REPO),
            "camera_template": os.path.relpath(template, REPO),
        },
        "base_body": base,
        "flange_body": cfg["ee_link"],
        "joints": [],
        "links": [],
    }
    for j in joints:
        if j["type"] == "fixed":
            continue
        jid = model.joint(j["name"]).id
        k = int(j["name"].removeprefix("joint"))
        group = "arm" if k in DRIVES[robot]["arm"]["joints"] else "gripper"
        drive = DRIVES[robot][group]
        act = model.actuator(j["name"])
        out["joints"].append(
            {
                "name": j["name"],
                "type": j["type"],
                "parent": j["parent"],
                "child": j["child"],
                "axis": j["axis"],
                "range": model.jnt_range[jid].tolist(),
                "effort": j["effort"],
                "armature": float(model.dof_armature[model.jnt_dofadr[jid]]),
                "init": INIT[robot][k - 1],
                "isaac_drive": {kk: drive[kk] for kk in ("kp", "kv", "effort", "velocity", "armature")},
                "isaac_drive_source": _where(isaac, "stiffness=4400" if group == "arm" else "stiffness=2300"),
                "actuator": {
                    "kp": float(act.gainprm[0]),
                    "kv": float(-act.biasprm[2]),
                    "forcerange": act.forcerange.tolist(),
                    "ctrlrange": act.ctrlrange.tolist(),
                    "source": _where(isaac, "stiffness=4400" if group == "arm" else "stiffness=2300"),
                },
                "source": _where(urdf, f'name="{j["name"]}"'),
            }
        )
    for name, link in links.items():
        b = model.body(name)
        R = np.asarray(model.body_iquat[b.id])
        Rm = Rotation.from_quat([R[1], R[2], R[3], R[0]]).as_matrix()
        derived = name in PHYSX_DERIVED_INERTIALS[robot]
        out["links"].append(
            {
                "name": name,
                "mass": float(model.body_mass[b.id]),
                "com": model.body_ipos[b.id].tolist(),
                "inertia": (Rm @ np.diag(model.body_inertia[b.id]) @ Rm.T).tolist(),
                "source": (
                    _where(urdf, f'link name="{name}"')
                    if link["inertial"] is not None
                    else ("PhysX (ARX.usd: no authored mass)" if derived else "none (URDF has no <inertial>)")
                ),
                "colliders": {g: notes["colliders"][g] for g in notes["colliders"] if g.startswith(name + "_")},
            }
        )
    cam = cfg["camera"][0]
    pin = _wrist_pinhole(robot)
    cid = model.camera("wrist_cam").id
    out["tcp"] = {
        "site": "tcp",
        "body": cfg["ee_link"],
        "offset": [float(cfg["gripper_bias"]), 0.0, 0.0],
        "source": _where(rcfg, "gripper_bias"),
    }
    out["gripper"] = {
        "scale": [float(v) for v in cfg["gripper_scale"]],
        "sign": float(cfg["gripper_move"]["sign"]),
        "mimic": cfg["gripper_move"]["mimic"],
        "source": _where(rcfg, "gripper_scale"),
    }
    out["wrist_camera"] = {
        "name": "wrist_cam",
        "scene_name": "cam_{side}_wrist",
        "body": cam["link"],
        "pos": model.cam_pos[cid].tolist(),
        "quat": model.cam_quat[cid].tolist(),
        "fovy": float(model.cam_fovy[cid]),
        "resolution": [int(pin["width"]), int(pin["height"])],
        "K": {k: float(pin[k]) for k in ("fx", "fy", "cx", "cy")},
        "template": cam["type"],
        "source": f"{_where(rcfg, 'camera:')} (pos {cam['pos']}, ori {cam['ori']} intrinsic XYZ deg); "
        + _where(template, f"^{cam['type'].upper()} ="),
    }
    out["gravity"] = {"gravcomp": 1.0, "isaac": "disable_gravity=True", "source": _where(isaac, "disable_gravity")}
    signatures = [int(s) for s in model.exclude_signature]
    self_pairs = [[model.body(s >> 16).name, model.body(s & 0xFFFF).name] for s in signatures]
    out["self_collision"] = {
        "isaac": ISAAC_SELF_COLLISION[robot],
        "mujoco": "on; excluded: URDF parent/child pairs" + (" and cuRobo's ignore pairs" if robot == "yam" else ""),
        "excluded_pairs": self_pairs,
        "source": _where(isaac, "enabled_self_collisions"),
    }
    out["contacts"] = {
        **{k: list(v) if isinstance(v, tuple) else v for k, v in PHYSX_CONTACT.items()},
        "source": _where(backend, "^PHYSX_FRICTION ="),
    }
    out["init"] = {f"joint{k + 1}": v for k, v in enumerate(INIT[robot])}
    out["init_source"] = _where(isaac, "START_Q =" if robot == "yam" else "joint_pos=")
    out["real_arm_notes"] = REAL_ARM_NOTES[robot]
    out["isaac_solver"] = {"position_iterations": 8, "velocity_iterations": 0, "max_depenetration_velocity": 5.0}
    out["visual_lod"] = notes["visual_lod"]
    out["cannot_match"] = list(CANNOT_MATCH)
    out["masses_total"] = float(sum(model.body_mass))
    return out
