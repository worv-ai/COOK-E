import mujoco
import numpy as np

from cooke.tasks.canape.plate import (
    centre_over_plate, fixture_geoms, fixture_supported_bases,
)


def test_clean_rim_and_competing_fixture_are_independent():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body name="plate" mocap="true"><geom name="rim" type="cylinder" size=".10 .01"/></body>
      <body name="prop_cracker_source_r_1" pos=".13 0 0"><freejoint/>
        <geom type="box" size=".03 .04 .01" mass=".2"/></body>
      <body name="base" pos=".09 0 .01998"><freejoint/>
        <geom type="box" size=".025 .012 .01" mass=".02"/></body>
      <geom name="worktop" pos="0 0 -.03" type="box" size=".5 .5 .02"/>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    base = model.body("base").id
    geoms = [model.geom("rim").id]
    fixture = fixture_geoms(model, {"plate": {"geoms": geoms}}, {})
    assert fixture[model.geom("worktop").id] and not fixture[geoms[0]]
    mujoco.mj_forward(model, data)
    assert centre_over_plate(model, data, data.xpos[base], geoms)
    assert not centre_over_plate(model, data, [.09, .09, .02], geoms)
    assert fixture_supported_bases(model, data, {base}, fixture) == {base}

    data.qpos[0] += .3
    mujoco.mj_forward(model, data)
    assert centre_over_plate(model, data, data.xpos[base], geoms)
    assert fixture_supported_bases(model, data, {base}, fixture) == set()
    data.mocap_pos[0, 0] += .3
    mujoco.mj_forward(model, data)
    assert not centre_over_plate(model, data, data.xpos[base], geoms)


def test_horizontal_contact_is_not_a_support(monkeypatch):
    from types import SimpleNamespace

    frame = np.eye(3).ravel()
    contacts = np.zeros(2, dtype=[("geom1", "i4"), ("geom2", "i4"), ("frame", "f8", 9)]).view(np.recarray)
    contacts.geom1, contacts.geom2, contacts.frame = 1, 0, frame
    data = SimpleNamespace(contact=contacts, ncon=2)
    model = SimpleNamespace(body_rootid=np.arange(2), geom_bodyid=np.arange(2),
                            body_subtreemass=[0., .02], opt=SimpleNamespace(gravity=[0, 0, -10.]))
    force = np.array([-2., 0., -.001, 0., 0., 0.])
    monkeypatch.setattr(mujoco, "mj_contactForce", lambda m, d, j, out: np.copyto(out, force))
    fixture = np.array([True, False])
    assert not fixture_supported_bases(model, data, {1}, fixture)
    force[2] = -.006
    assert fixture_supported_bases(model, data, {1}, fixture) == {1}
