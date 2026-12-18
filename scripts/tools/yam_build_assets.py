"""Build RoboDojo's robot asset folder for the I2RT YAM arm (Assets/Robots/yam/) from I2RT's official model.

Source: third_party/i2rt (MIT, commit in third_party/VENDORED.json), i2rt/robot_models/arm/yam/v1/yam.urdf: the
standard YAM arm with its linear_4310 gripper (the default I2RT end effector). Written (nothing upstream is changed):

  Assets/Robots/yam/assets/*.stl     the official meshes, copied
  Assets/Robots/yam/yam_robodojo.urdf
        = the official URDF plus what Isaac and cuRobo need and the official file leaves out:
          * <collision> for base, link1..link5 and the gripper housing: the visual mesh (convex hull in Isaac)
          * finger collision: two boxes per finger fitted to the finger mesh (distal pad + finger body). The convex hull
            of I2RT's finger mesh would fill the jaw (its carriage reaches across the centre line), leaving a 6.4 cm
            opening 1.3 cm behind the tips, too small for the 6.8 cm can
          * a fixed link ``yam_ee`` on the gripper mount whose x axis is the approach axis and y the finger travel
            (RoboDojo's and the ARX X5's link6 convention), and a fixed ``camera`` link at the D405 wrist-camera pose
            of I2RT's own yam_station_linear_4310_d405 model (ROS optical frame)
          * effort/velocity: the official file has placeholders (1, 1); the ARX X5 asset's values (100, 1000) are used
            so cuRobo times paths the same way. Joint position limits are I2RT's, unchanged
  Assets/Robots/yam/robot_config.yml  RoboDojo robot config (like x5's)
  Assets/Robots/yam/curobo.yml        cuRobo config with collision spheres fitted to the meshes (cuRobo's MorphIt fit)
  Assets/Robots/yam/README.md         provenance

  ~/miniconda3/envs/RoboDojo/bin/python scripts/tools/yam_build_assets.py [--no-spheres]
"""

import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

REPO = Path(__file__).resolve().parents[2]
I2RT = REPO / "third_party" / "i2rt"
SRC = I2RT / "i2rt" / "robot_models" / "arm" / "yam" / "v1"
STATION = I2RT / "i2rt" / "robot_models" / "station" / "yam_station_linear_4310_d405"
OUT = REPO / "third_party" / "RoboDojo" / "Assets" / "Robots" / "yam"
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
FINGER_OPEN = -0.04695
TCP_FROM_MOUNT = 0.14465 - 0.013
START_Q = [0.0, 0.15, 0.15, 0.0, 0.0, 0.0]
PAD_LEN = 0.0245
FINGER_BODY_START = 0.19


def rpy_matrix(rpy):
    return Rotation.from_euler("xyz", rpy).as_matrix()


def tf(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(rpy)
    T[:3, 3] = xyz
    return T


def floats(s, n=3):
    return [float(v) for v in (s or " ".join(["0"] * n)).split()]


class Urdf:
    """Minimal URDF forward kinematics (enough for this serial arm)."""

    def __init__(self, root):
        self.root = root
        self.joints = {j.get("name"): j for j in root.findall("joint")}
        self.links = {l.get("name"): l for l in root.findall("link")}
        self.parent_joint = {j.find("child").get("link"): j for j in root.findall("joint")}

    def link_pose(self, link, q):
        chain = []
        while link in self.parent_joint:
            j = self.parent_joint[link]
            chain.append(j)
            link = j.find("parent").get("link")
        T = np.eye(4)
        for j in reversed(chain):
            o = j.find("origin")
            T = T @ tf(floats(o.get("xyz")), floats(o.get("rpy")))
            name, kind = j.get("name"), j.get("type")
            axis = np.array(floats(j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0"))
            v = q.get(name, 0.0)
            M = np.eye(4)
            if kind == "revolute":
                M[:3, :3] = Rotation.from_rotvec(axis * v).as_matrix()
            elif kind == "prismatic":
                M[:3, 3] = axis * v
            T = T @ M
        return T

    def visual_vertices(self, link, q):
        """World (base-frame) vertices of a link's visual meshes."""
        T = self.link_pose(link, q)
        out = []
        for vis in self.links[link].findall("visual"):
            o = vis.find("origin")
            Tv = T @ tf(floats(o.get("xyz")), floats(o.get("rpy")))
            mesh = trimesh.load(SRC / vis.find("geometry/mesh").get("filename"), force="mesh")
            out.append(mesh.vertices @ Tv[:3, :3].T + Tv[:3, 3])
        return np.vstack(out), T


def finger_boxes(urdf, finger, q):
    """Two boxes (pad, finger body) fitted to the finger mesh at the open pose, in the finger link frame."""
    V, T = urdf.visual_vertices(finger, q)
    x_tip = V[:, 0].max()
    boxes = []
    for name, lo, hi in (("pad", x_tip - PAD_LEN, x_tip + 1e-6), ("body", FINGER_BODY_START, x_tip - PAD_LEN)):
        sel = V[(V[:, 0] >= lo) & (V[:, 0] <= hi)]
        bmin, bmax = sel.min(0), sel.max(0)
        centre_w = (bmin + bmax) / 2
        size_w = bmax - bmin
        Rinv = T[:3, :3].T
        centre_l = Rinv @ (centre_w - T[:3, 3])
        size_l = np.abs(Rinv @ size_w)
        boxes.append(dict(name=name, centre=centre_l, size=size_l, world_min=bmin, world_max=bmax))
    return boxes, x_tip


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def build_urdf():
    tree = ET.parse(SRC / "yam.urdf")
    root = tree.getroot()
    urdf = Urdf(root)
    q_open = {"joint7": FINGER_OPEN, "joint8": FINGER_OPEN}
    report = {}
    for link in ["base", "link1", "link2", "link3", "link4", "link5", "gripper"]:
        el = urdf.links[link]
        vis = el.find("visual")
        col = ET.SubElement(el, "collision")
        col.append(ET.fromstring(ET.tostring(vis.find("origin"))))
        geo = ET.SubElement(col, "geometry")
        ET.SubElement(geo, "mesh", filename=vis.find("geometry/mesh").get("filename"), scale="1 1 1")
    for finger in ("tip_left", "tip_right"):
        boxes, x_tip = finger_boxes(urdf, finger, q_open)
        report[finger] = dict(
            fingertip_x_at_home=round(float(x_tip), 5),
            boxes=[
                dict(
                    name=b["name"],
                    centre_link=np.round(b["centre"], 5).tolist(),
                    size=np.round(b["size"], 5).tolist(),
                    world_min_open=np.round(b["world_min"], 4).tolist(),
                    world_max_open=np.round(b["world_max"], 4).tolist(),
                )
                for b in boxes
            ],
        )
        for b in boxes:
            col = ET.SubElement(urdf.links[finger], "collision", name=f"{finger}_{b['name']}")
            ET.SubElement(col, "origin", xyz=fmt(b["centre"]), rpy="0 0 0")
            geo = ET.SubElement(col, "geometry")
            ET.SubElement(geo, "box", size=fmt(b["size"]))
    for j in root.findall("joint"):
        lim = j.find("limit")
        if lim is not None:
            lim.set("effort", "100")
            lim.set("velocity", "1000")
    R_ee = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    rpy_ee = Rotation.from_matrix(R_ee).as_euler("xyz")
    ET.SubElement(root, "link", name="yam_ee")
    j = ET.SubElement(root, "joint", name="ee_fixed_joint", type="fixed")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy=fmt(rpy_ee))
    ET.SubElement(j, "parent", link="gripper")
    ET.SubElement(j, "child", link="yam_ee")
    st = ET.parse(STATION / "yam_station_linear_4310_d405.urdf").getroot()
    cam_j = [x for x in st.findall("joint") if x.get("name") == "left_camera_joint"][0]
    ET.SubElement(root, "link", name="camera")
    j = ET.SubElement(root, "joint", name="camera_fixed_joint", type="fixed")
    o = cam_j.find("origin")
    ET.SubElement(j, "origin", xyz=o.get("xyz"), rpy=o.get("rpy"))
    ET.SubElement(j, "parent", link="gripper")
    ET.SubElement(j, "child", link="camera")
    for el in (urdf.links.get("yam_ee"), root.find("link[@name='yam_ee']"), root.find("link[@name='camera']")):
        if el is not None and el.find("inertial") is None:
            inertial = ET.SubElement(el, "inertial")
            ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(inertial, "mass", value="0.001")
            ET.SubElement(inertial, "inertia", ixx="1e-7", ixy="0", ixz="0", iyy="1e-7", iyz="0", izz="1e-7")
    ET.indent(tree, "  ")
    header = (
        "<!-- RoboDojo asset built by scripts/tools/yam_build_assets.py from I2RT's official "
        "third_party/i2rt/i2rt/robot_models/arm/yam/v1/yam.urdf (MIT). Added: collisions (link meshes; "
        "finger pad boxes), yam_ee and camera links; effort/velocity placeholders replaced. "
        "Joint position limits unchanged. -->\n"
    )
    (OUT / "yam_robodojo.urdf").write_text(header + ET.tostring(root, encoding="unicode") + "\n")
    urdf2 = Urdf(ET.parse(OUT / "yam_robodojo.urdf").getroot())
    q0 = dict(zip(ARM_JOINTS, START_Q))
    T_ee = urdf2.link_pose("yam_ee", q0)
    report["start_q"] = START_Q
    report["start_tcp_in_base"] = np.round(T_ee[:3, 3] + TCP_FROM_MOUNT * T_ee[:3, 0], 4).tolist()
    report["home_tcp_in_base"] = np.round(
        urdf2.link_pose("yam_ee", {})[:3, 3] + TCP_FROM_MOUNT * urdf2.link_pose("yam_ee", {})[:3, 0], 4
    ).tolist()
    report["tcp_from_mount"] = TCP_FROM_MOUNT
    report["limits"] = {
        j.get("name"): [float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))]
        for j in ET.parse(SRC / "yam.urdf").getroot().findall("joint")
        if j.find("limit") is not None
    }
    return urdf2, report


def robot_config():
    cfg = dict(
        urdf_path="./yam_robodojo.urdf",
        ee_joints="joint6",
        ee_link="yam_ee",
        ee_type="gripper",
        base_link="base",
        arm_joints_name=ARM_JOINTS,
        gripper_joints_name=["joint7", "joint8"],
        save_gripper_joints_name=ARM_JOINTS + ["joint7", "joint8"],
        gripper_move=dict(base="joint7", sign=-1.0, mimic=["joint8", 1.0, 0.0]),
        gripper_bias=round(TCP_FROM_MOUNT, 5),
        gripper_scale=[FINGER_OPEN, 0.01],
        delta_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        global_trans_matrix=[[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        dual_arm=False,
        grasp_camera_reference_axis=[1, 0, 0],
        camera=[dict(link="camera", name="cam_wrist", type="d435", mesh="pinhole", pos=[0, 0, 0], ori=[180, 0, 0])],
    )
    text = "# Built by scripts/tools/yam_build_assets.py (I2RT YAM, linear_4310 gripper); layout like x5's\n"
    (OUT / "robot_config.yml").write_text(text + yaml.safe_dump(cfg, sort_keys=False))


def fit_link_spheres(urdf, link, n=None):
    from curobo.sphere_fit import fit_spheres_to_mesh, SphereFitType

    el = urdf.links[link]
    meshes = []
    for col in el.findall("collision"):
        o = col.find("origin")
        T = tf(floats(o.get("xyz")), floats(o.get("rpy")))
        g = col.find("geometry")
        if g.find("mesh") is not None:
            m = trimesh.load(OUT / g.find("mesh").get("filename"), force="mesh")
        else:
            m = trimesh.creation.box(extents=floats(g.find("box").get("size")))
        m.apply_transform(T)
        meshes.append(m)
    mesh = trimesh.util.concatenate(meshes)
    clip = ((0.0, 0.0, 1.0), 0.0) if link == "base" else None
    res = fit_spheres_to_mesh(mesh, num_spheres=n, fit_type=SphereFitType.MORPHIT, clip_plane=clip,
                              compute_metrics=True)  # fmt: skip
    c = res.centers.cpu().numpy() if hasattr(res.centers, "cpu") else np.asarray(res.centers)
    r = res.radii.cpu().numpy() if hasattr(res.radii, "cpu") else np.asarray(res.radii)
    keep = r > 1e-4
    return [dict(center=[float(v) for v in cc], radius=float(rr)) for cc, rr in zip(c[keep], r[keep])], res.metrics


def curobo_config(urdf):
    x5 = yaml.safe_load((OUT.parent / "x5" / "curobo.yml").read_text())
    k = x5["robot_cfg"]["kinematics"]
    links = ["base", "link1", "link2", "link3", "link4", "link5", "gripper"]
    spheres, metrics = {}, {}
    for link in links:
        spheres[link], m = fit_link_spheres(urdf, link)
        metrics[link] = None if m is None else {kk: float(getattr(m, kk)) for kk in ("coverage", "protrusion")}
        print(link, len(spheres[link]), "spheres", metrics[link], flush=True)
    k.update(
        asset_root_path=str(OUT),
        urdf_path=str(OUT / "yam_robodojo.urdf"),
        base_link="base",
        collision_link_names=links,
        mesh_link_names=links,
        collision_spheres=spheres,
        tool_frames=["yam_ee"],
        self_collision_buffer={l: -0.01 for l in links},
        self_collision_ignore={
            "base": ["link1", "link2"],
            "link1": ["base", "link2", "link3"],
            "link2": ["base", "link1", "link3", "link4"],
            "link3": ["link1", "link2", "link4", "link5"],
            "link4": ["link2", "link3", "link5", "gripper"],
            "link5": ["link3", "link4", "gripper"],
            "gripper": ["link4", "link5"],
        },
    )
    cs = k["cspace"]
    names = ARM_JOINTS + ["joint7", "joint8"]
    cs["joint_names"] = names
    cs["default_joint_position"] = START_Q + [FINGER_OPEN / 2, FINGER_OPEN / 2]
    for key in ("acceleration_scale", "cspace_distance_weight", "jerk_scale", "max_acceleration", "max_jerk",
                "null_space_maximum_distance", "null_space_weight", "velocity_scale"):  # fmt: skip
        cs[key] = [cs[key][0]] * len(names)
    x5["planner"] = dict(frame_bias=[0.0, 0.0, 0.0])
    (OUT / "curobo.yml").write_text(yaml.safe_dump(x5, sort_keys=False))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-spheres", action="store_true", help="skip the cuRobo sphere fit (GPU)")
    args = ap.parse_args()
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    for f in sorted((SRC / "assets").glob("*.stl")):
        shutil.copy2(f, OUT / "assets" / f.name)
    urdf, report = build_urdf()
    robot_config()
    if not args.no_spheres:
        report["sphere_fit"] = curobo_config(urdf)
    (OUT / "build_report.json").write_text(json.dumps(report, indent=1))
    (OUT / "README.md").write_text(
        "# I2RT YAM for RoboDojo (built, not upstream)\n\n"
        "Built by `scripts/tools/yam_build_assets.py` (repo root) from I2RT's official model "
        "`third_party/i2rt/i2rt/robot_models/arm/yam/v1/yam.urdf` (MIT, I2RT Robotics; commit in "
        "`third_party/VENDORED.json`): the standard YAM arm with the linear_4310 gripper. `yam.usd` is made from "
        "`yam_robodojo.urdf` with the Isaac Lab URDF importer during asset preparation. This release supplies the resulting USD.\n\n"
        "Changes against the official URDF are listed in the URDF header and in the builder's docstring: added "
        "collisions (link meshes, finger pad boxes), the `yam_ee` link (x = approach, y = finger travel), the D405 "
        "`camera` link (pose from I2RT's yam_station_linear_4310_d405), effort/velocity placeholders replaced. Joint "
        "position limits are I2RT's. `build_report.json`: finger boxes, TCP, start pose, sphere-fit quality.\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "sphere_fit"}, indent=1))


if __name__ == "__main__":
    main()
