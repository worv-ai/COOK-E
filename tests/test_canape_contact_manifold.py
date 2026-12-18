"""Two actual geom poses isolated from the seed-3 source-dish impulse."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from scripts.run.canape.contact_manifold import replace_dish_cylinders


FIXTURE = """<mujoco><option timestep="0.001"/><worldbody>
<body name="prop_plate_1" pos="0.8162120098888257 0.22742647244849443 0.013029450381533608"
 quat="0.9945057903500364 0.008354611858792453 0.10423393793291123 -0.004870277603703593">
 <geom name="floor" type="cylinder" size="0.06973 0.0015"/>
</body>
<body pos="0.7909741546089964 0.25957414621472946 0.017794025584449244"
 quat="0.7110974443566976 -0.008202372680270773 0.020387281502359973 0.7027499587084515">
 <freejoint/>
 <geom name="pad" type="box" size="0.0136948 0.00319991 0.00882515" mass="0.2"/>
</body></worldbody></mujoco>"""


def test_scene_workaround_keeps_real_contact_and_preserves_geometry_dynamics():
    before = mujoco.MjModel.from_xml_string(FIXTURE)
    root = ET.fromstring(FIXTURE)
    changes = replace_dish_cylinders(root, before)
    after = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for field in ("geom_contype",
                  "geom_conaffinity", "geom_friction", "geom_solref", "geom_solimp",
                  "body_mass", "body_inertia", "qpos0"):
        np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
    assert len(changes) == 1 and changes[0]["max_radial_difference_m"] < .00005
    assert after.opt.disableflags == before.opt.disableflags
    assert not (after.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD))
    d = mujoco.MjData(after)
    mujoco.mj_forward(after, d)
    true_gap = mujoco.mj_geomDistance(after, d, 0, 1, .2, None)
    assert d.ncon >= 1 and true_gap < 0
    distances = [float(c.dist) for c in d.contact[:d.ncon]]
    assert min(distances) >= true_gap - .0003, (true_gap, distances)
    force = np.zeros(6)
    mujoco.mj_contactForce(after, d, 0, force)
    assert force[0] > 0


def test_positive_gap_has_no_phantom_contact_and_unrelated_flags_remain():
    root = ET.fromstring(FIXTURE)
    flag = ET.SubElement(root.find("option"), "flag", warmstart="disable")
    before = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    replace_dish_cylinders(root, before)
    assert flag.attrib == {"warmstart": "disable"}
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    d.qpos[2] += .1
    mujoco.mj_forward(m, d)
    assert d.ncon == 0


def test_food_and_robot_cylinders_are_preserved():
    root = ET.fromstring(FIXTURE)
    for name, x in (("prop_cucumber_r_1", 2), ("yam_link", 3)):
        body = ET.SubElement(root.find("worldbody"), "body", name=name, pos=f"{x} 0 0")
        ET.SubElement(body, "geom", name=name, type="cylinder", size=".02 .004")
    before = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert len(replace_dish_cylinders(root, before)) == 1
    after = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for name in ("prop_cucumber_r_1", "yam_link"):
        gid = after.geom(name).id
        assert after.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CYLINDER
        np.testing.assert_array_equal(after.geom_size[gid], before.geom_size[gid])
