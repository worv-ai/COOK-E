"""The robot-only menu-plate guard (two_human/pair_scene.robot_plate_guard) has the real plate's shape.

A synthetic plate shaped like Canape's v43 menu plate (world numbers measured in the robot-alone scene):
body z 0.0011, a 1.4 mm mesh bed (top -0.0036, radius 0.080), a solid food floor down to -0.0199 and 32
sloped rim sheets from r 0.080 up to 0.0072. A mesh geom's size is its bounding box with the thin axis first
([0.0007, 0.08, 0.08]); the guard once read it as a cylinder's (radius, half-height) and stood a 6.7 cm robot-only
wall ring and a 0.7 mm pin above the plate. That legacy guard is still the default (the release
reproduces the paper's Canape numbers); the mesh-based guard is kind="mesh" (PAIR_ROBOT_PLATE_GUARD_KIND /
task.robot_plate_guard).
"""

import pytest

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from two_human import pair_scene  # noqa: E402

PLATE = "prop_plate_1"
N = 32


def _ring(r, z):
    a = np.linspace(0, 2 * np.pi, N, endpoint=False)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(N, z)]


def _verts(v):
    return " ".join(f"{x:.6f}" for x in np.asarray(v).ravel())


def _scene():
    bed = np.r_[_ring(0.08, -0.0047), _ring(0.08, -0.0061)]
    floor = np.r_[_ring(0.08, -0.0050), _ring(0.08, -0.0210)]
    rims = []
    for k in range(N):
        pts = []
        for a in (2 * np.pi * k / N, 2 * np.pi * (k + 1) / N):
            c, s = np.cos(a), np.sin(a)
            pts += [
                [0.080 * c, 0.080 * s, -0.0055],
                [0.080 * c, 0.080 * s, -0.0041],
                [0.1018 * c, 0.1018 * s, 0.0055],
                [0.1018 * c, 0.1018 * s, 0.0061],
            ]
        rims.append(pts)
    assets = [f'<mesh name="bed" vertex="{_verts(bed)}"/>', f'<mesh name="floor" vertex="{_verts(floor)}"/>']
    assets += [f'<mesh name="rim{k:02d}" vertex="{_verts(p)}"/>' for k, p in enumerate(rims)]
    rim_geoms = "".join(f'<geom name="{PLATE}_v43_rim_{k:02d}" type="mesh" mesh="rim{k:02d}"/>' for k in range(N))
    return f"""<mujoco><asset>{''.join(assets)}</asset><worldbody>
      <body name="robot_rig" pos="0 0 0.4"><geom name="tip" type="box" size=".005 .005 .02"/></body>
      <body name="{PLATE}" pos="0.3 0.05 0.0011" euler="0 0 30"><freejoint/>
        <geom name="{PLATE}_v43_bed" type="mesh" mesh="bed"/>
        <geom name="{PLATE}_food_floor" type="mesh" mesh="floor"/>{rim_geoms}
      </body></worldbody></mujoco>"""


def _world_verts(m, d, g):
    R, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        return m.mesh_vert[a : a + n] @ R.T + c
    assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER and abs(R[2, 2]) > 0.999
    r, h = m.geom_size[g][:2]
    return np.array([c + [dx, dy, dz] for dx in (-r, r) for dy in (-r, r) for dz in (-h, h)])


def _z_range(m, d, geoms):
    z = np.concatenate([_world_verts(m, d, g)[:, 2] for g in geoms])
    return z.min(), z.max()


def _build(kind="mesh"):
    xml = _scene()
    original = mujoco.MjModel.from_xml_string(xml)
    bed_size = original.geom(PLATE + "_v43_bed").size
    assert bed_size[0] < 0.001 and abs(bed_size[1] - 0.08) < 1e-4, bed_size
    root = ET.fromstring(xml)
    rig = root.find("worldbody/body[@name='robot_rig']")
    if kind is None:
        pair_scene.robot_plate_guard(root, rig, original)
    else:
        pair_scene.robot_plate_guard(root, rig, original, kind=kind)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    guard_body = m.body(PLATE + "_robot_guard").id
    guard = [g for g in range(m.ngeom) if m.geom_bodyid[g] == guard_body]
    real = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(PLATE).id]
    return m, d, guard, real


def test_plate_guard_stays_within_the_real_plate_heights():
    m, d, guard, real = _build()
    lo, hi = _z_range(m, d, real)
    glo, ghi = _z_range(m, d, guard)
    assert lo - 1e-3 <= glo and ghi <= hi + 1e-3, (glo, ghi, lo, hi)
    rims = [g for g in real if "_rim_" in m.geom(g).name]
    rim_guards = [g for g in guard if "_rim_" in m.geom(g).name]
    assert len(rim_guards) == len(rims) == N
    assert ghi <= _z_range(m, d, rims)[1] + 1e-6
    assert abs(_z_range(m, d, rim_guards)[1] - _z_range(m, d, rims)[1]) < 1e-6


def test_bed_guard_is_the_real_bed_disc():
    m, d, guard, real = _build()
    bed = m.geom(PLATE + "_v43_bed").id
    disc = m.geom(PLATE + "_bed_robot_guard").id
    centre = d.xpos[m.body(PLATE).id]
    v = _world_verts(m, d, bed)
    assert m.geom_type[disc] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert abs(m.geom_size[disc][0] - np.hypot(*(v[:, :2] - centre[:2]).T).max()) < 1e-6
    assert abs(d.geom_xpos[disc][2] + m.geom_size[disc][1] - v[:, 2].max()) < 1e-6
    assert abs(m.geom_size[disc][1] - 0.006) < 1e-9
    assert np.allclose(d.geom_xpos[disc][:2], centre[:2], atol=1e-6)


def test_guard_collides_with_the_robot_only():
    m, d, guard, real = _build()
    bit = pair_scene.ROBOT_GUARD_BIT
    for g in guard:
        assert m.geom_contype[g] == bit == m.geom_conaffinity[g]
    tip = m.geom("tip").id
    assert m.geom_contype[tip] & bit and m.geom_conaffinity[tip] & bit
    for g in real:
        assert not (m.geom_contype[g] & bit or m.geom_conaffinity[g] & bit)
    excluded = {
        (m.body(m.exclude_signature[k] >> 16).name, m.body(m.exclude_signature[k] & 0xFFFF).name)
        for k in range(m.nexclude)
    }
    assert {tuple(sorted(p)) for p in excluded} == {tuple(sorted(("robot_rig", PLATE)))}


def test_switch_off_default_is_the_legacy_guard():
    """Switch off (the default): the guard before the mesh option, byte for byte the paper runs' geometry: the bed guard
    cylinder takes the mesh bed's bounding-box size (radius 0.7 mm) and stands at bed.pos z + size[1] - thickness,
    and the rim pieces reach down (here: up) to that bottom, ~6.7 cm over the real bed."""
    m, d, guard, real = _build(kind=None)
    m2, d2, _, _ = _build(kind="legacy")
    original = mujoco.MjModel.from_xml_string(_scene())
    bed = original.geom(PLATE + "_v43_bed")
    disc = m.geom(PLATE + "_bed_robot_guard").id
    assert abs(m.geom_size[disc][0] - float(bed.size[0])) < 1e-9
    bottom = float(bed.pos[2] + bed.size[1]) - 2 * 0.006
    assert np.allclose(m.geom_pos[disc], [0.0, 0.0, bottom + 0.006], atol=1e-9)
    rim_guards = [g for g in guard if "_rim_" in m.geom(g).name]
    _, rim_top = _z_range(m, d, [g for g in real if "_rim_" in m.geom(g).name])
    assert _z_range(m, d, rim_guards)[1] > rim_top + 0.05
    assert np.allclose(m.geom_size, m2.geom_size) and np.allclose(m.geom_pos, m2.geom_pos)


def test_switch_on_is_the_mesh_based_guard():
    """Switch on (kind="mesh"): the bed guard is the real bed disc (radius 0.080, same top) and nothing rises above
    the real rim."""
    m, d, guard, real = _build(kind="mesh")
    disc = m.geom(PLATE + "_bed_robot_guard").id
    assert abs(m.geom_size[disc][0] - 0.08) < 1e-6
    v = _world_verts(m, d, m.geom(PLATE + "_v43_bed").id)
    assert abs(d.geom_xpos[disc][2] + m.geom_size[disc][1] - v[:, 2].max()) < 1e-6
    _, rim_top = _z_range(m, d, [g for g in real if "_rim_" in m.geom(g).name])
    assert _z_range(m, d, guard)[1] <= rim_top + 1e-6


def test_unknown_guard_kind_is_refused():
    xml = _scene()
    root = ET.fromstring(xml)
    with pytest.raises(ValueError):
        pair_scene.robot_plate_guard(root, root.find("worldbody/body[@name='robot_rig']"),
                                     mujoco.MjModel.from_xml_string(xml), kind="solid")
