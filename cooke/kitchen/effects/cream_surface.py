"""체적 격자의 연속 표면. 접촉은 셀의 box, 표시는 부피를 보존하는 보간 mesh다."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

LEGACY_AXIS = np.r_[-.018, np.arange(-4, 5) * .004, .018]
AXIS = np.linspace(-.020, .020, 41)
COUNT = len(AXIS)
POINTS = np.array([(x, y) for y in AXIS for x in AXIS])
CELL_POINTS = np.array([(x, y) for y in np.arange(-4, 5) * .004
                        for x in np.arange(-4, 5) * .004])


def faces(count=COUNT):
    top = []
    for y in range(count - 1):
        for x in range(count - 1):
            a = y * count + x
            top += [(a, a + 1, a + count), (a + 1, a + count + 1, a + count)]
    return np.asarray(top, int)


TOP_FACES = faces()


def topology(vertex_count):
    """Recorded MJBs retain their authored lattice and index metadata."""
    if vertex_count == 2 * len(POINTS):
        return POINTS, TOP_FACES
    if vertex_count == 2 * len(LEGACY_AXIS)**2:
        return np.array([(x, y) for y in LEGACY_AXIS for x in LEGACY_AXIS]), faces(11)
    raise ValueError("Unknown cream surface mesh topology")


def triangle_areas(points, triangles):
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return np.abs((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])
                  - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])) / 2


def radial_reconstruction(points, triangles, volumes_ml, disc_radius=None):
    """Nonnegative compact cell kernels, each normalized to its native volume.

    Kernel centres are actual cell centres, never a fitted visual dollop centre.
    Clipping at the food boundary can move the visible centroid inward; contact
    support and the cell ledger remain authoritative.
    """
    area = triangle_areas(points, triangles)
    nodal_area = np.zeros(len(points))
    for corner in range(3):
        np.add.at(nodal_area, triangles[:, corner], area / 3)
    active = np.asarray(volumes_ml) > 0
    if not np.any(active):
        return np.zeros(len(points))
    radius = .006
    distance2 = np.sum((points[:, None] - CELL_POINTS[active][None])**2, axis=2)
    kernels = np.maximum(1 - distance2 / radius**2, 0)**3
    if disc_radius is not None:
        taper = np.clip((disc_radius - np.linalg.norm(points, axis=1)) / .003, 0, 1)
        taper = taper**3 * (10 - 15 * taper + 6 * taper**2)
        kernels *= taper[:, None]
        kernels[np.linalg.norm(points, axis=1) >= disc_radius - 1e-9] = 0
    integral = nodal_area @ kernels
    if np.any(integral <= 0):
        raise ValueError("Cream cell has no visible reconstruction support")
    return kernels @ (np.asarray(volumes_ml)[active] * 1e-6 / integral)


def add_surface(scene, body, half_z):
    name = body.get("name") + "_cream_skin"
    top = np.column_stack((POINTS, np.full(len(POINTS), half_z + .020)))
    bottom = np.column_stack((POINTS, np.full(len(POINTS), half_z)))
    vertex = np.vstack((top, bottom))
    fs = [*TOP_FACES, *(TOP_FACES[:, ::-1] + len(POINTS))]
    perimeter = ([i for i in range(COUNT)]
                 + [i * COUNT + COUNT - 1 for i in range(1, COUNT)]
                 + [(COUNT - 1) * COUNT + i for i in range(COUNT - 2, -1, -1)]
                 + [i * COUNT for i in range(COUNT - 2, 0, -1)])
    n = len(POINTS)
    for a, b in zip(perimeter, perimeter[1:] + perimeter[:1]):
        fs += [(a, a + n, b), (b, a + n, b + n)]
    assets = scene.find("asset")
    if assets is None:
        assets = ET.SubElement(scene, "asset")
    ET.SubElement(assets, "mesh", name=name, vertex=" ".join(map(str, vertex.ravel())),
                  face=" ".join(map(str, np.asarray(fs).ravel())))
    ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, density="0",
                  contype="0", conaffinity="0", rgba=".97 .95 .88 0", group="1")
    custom = scene.find("custom")
    if custom is None:
        custom = ET.SubElement(scene, "custom")
    for offset in range(0, 2 * len(POINTS), 500):
        suffix = "" if offset == 0 else f"_{offset // 500}"
        ET.SubElement(custom, "numeric", name=name + "_indices" + suffix,
                      size=str(min(500, 2 * len(POINTS) - offset)), data="-1")


def index_chunks(model, name):
    key = name + "_indices"
    first = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, key)
    if first < 0:
        raise ValueError("Cream mesh index metadata missing")
    chunks = [model.numeric(first).data]
    for i in range(1, 100):
        numeric = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, f"{key}_{i}")
        if numeric < 0:
            break
        chunks.append(model.numeric(numeric).data)
    return chunks


def recorded_indices(model, name):
    return np.concatenate(index_chunks(model, name)).astype(int)


class CreamSurface:
    def __init__(self, model, name, half_z):
        self.model, self.half_z = model, half_z
        self.geom = model.geom(name + "_cream_skin").id
        self.mesh = int(model.geom_dataid[self.geom])
        v, nv = int(model.mesh_vertadr[self.mesh]), int(model.mesh_vertnum[self.mesh])
        self.points, self.top_faces = topology(nv)
        self.vertices = slice(v, v + nv)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[self.geom])
        self.rotation = rotation.reshape(3, 3)
        local = model.mesh_vert[self.vertices] @ self.rotation.T + model.geom_pos[self.geom]
        chunks = index_chunks(model, name + "_cream_skin")
        indices = np.concatenate(chunks)
        if indices[0] < 0:
            top = local[:, 2] > half_z + .010
            grid = np.argmin(np.linalg.norm(local[:, None, :2] - self.points[None, :, :], axis=2), axis=1)
            indices[:] = grid + np.where(top, 0, len(self.points))
            offset = 0
            for chunk in chunks:
                chunk[:] = indices[offset:offset + len(chunk)]
                offset += len(chunk)
        self.order = np.asarray(indices, int)
        f, nf = int(model.mesh_faceadr[self.mesh]), int(model.mesh_facenum[self.mesh])
        self.fs = model.mesh_face[f:f+nf].copy()
        self.fn = model.mesh_facenormal[f:f+nf].copy()
        na, nn = int(model.mesh_normaladr[self.mesh]), int(model.mesh_normalnum[self.mesh])
        self.normals = slice(na, na + nn)

    def apply(self, height, volume_ml, side):
        m, g = self.model, self.geom
        points, triangles = self.points, self.top_faces
        cells = np.asarray(height).reshape(9, 9)
        axis = np.unique(points[:, 0])
        cell_axis = np.arange(-4, 5) * .004
        rows = np.array([np.interp(axis, cell_axis, row, left=0, right=0) for row in cells])
        z = np.array([np.interp(axis, cell_axis, row, left=0, right=0) for row in rows.T]).T.ravel()
        area = triangle_areas(points, triangles)
        integral = np.sum(area * z[triangles].mean(axis=1))
        if integral > 0:
            z *= volume_ml * 1e-6 / integral
        top = np.column_stack((points, side * (self.half_z - .0002 + z)))
        bottom = np.column_stack((points, np.full(len(points), side * (self.half_z - .0002))))
        local = np.vstack((top, bottom))[self.order]
        vertices = (local - m.geom_pos[g]) @ self.rotation
        m.mesh_vert[self.vertices] = vertices
        cross = np.cross(vertices[self.fs[:, 1]] - vertices[self.fs[:, 0]],
                         vertices[self.fs[:, 2]] - vertices[self.fs[:, 0]])
        if side < 0:
            cross *= -1
        normals = np.zeros_like(m.mesh_normal[self.normals])
        for corner in range(3):
            np.add.at(normals, self.fn[:, corner], cross)
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
        m.mesh_normal[self.normals] = normals
        m.geom_rgba[g] = (.97, .95, .88, float(volume_ml > 1e-9))


def smooth_surface_for_render(model, mesh, original_faces, order):
    """실제 접촉 셀 부피를 compact radial kernel로 표시 복사본에 재구성한다."""
    name = model.mesh(mesh).name
    geom = model.geom(name).id
    if model.geom_rgba[geom, 3] == 0:
        return
    target = model.numeric(name.removesuffix("_cream_skin") + "_cream_target").data
    half_z = float(target[2])
    start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    points, triangles = topology(count)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    rotation = rotation.reshape(3, 3)
    local = model.mesh_vert[start:start + count] @ rotation.T + model.geom_pos[geom]
    order = np.asarray(order, int)
    if sorted(order.tolist()) != list(range(2 * len(points))):
        raise ValueError("Visible cream surface has no valid recorded vertex ordering")
    top = order < len(points)
    side = 1 if np.mean(local[top, 2]) >= 0 else -1
    baseline = half_z - .0002
    visual_points = points.copy()
    radius = None
    if target[3]:
        radius = float(min(target[:2])) - .0002
        visual_points *= np.minimum(1, radius / np.maximum(
            np.linalg.norm(visual_points, axis=1), 1e-12))[:, None]
    local[:, :2] = visual_points[order % len(points)]
    body = name.removesuffix("_cream_skin")
    ids = [model.geom(f"{body}_cream_cell{k}").id for k in range(81)]
    sizes = model.geom_size[ids]
    cell_height = np.clip(np.abs(model.geom_pos[ids, 2]) + sizes[:, 2] - half_z,
                          0, 2 * sizes[:, 2])
    volumes_ml = 4 * sizes[:, 0] * sizes[:, 1] * cell_height * 1e6
    smooth = radial_reconstruction(visual_points, triangles, volumes_ml, radius)
    local[top, 2] = side * (baseline + smooth[order[top]])
    model.mesh_vert[start:start + count] = (local - model.geom_pos[geom]) @ rotation
    mask_empty_surface_faces(model, mesh, original_faces)
    f, nf = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    fs, fn = model.mesh_face[f:f + nf], model.mesh_facenormal[f:f + nf]
    vertices = model.mesh_vert[start:start + count]
    cross = side * np.cross(vertices[fs[:, 1]] - vertices[fs[:, 0]],
                            vertices[fs[:, 2]] - vertices[fs[:, 0]])
    na, nn = int(model.mesh_normaladr[mesh]), int(model.mesh_normalnum[mesh])
    normals = np.zeros((nn, 3))
    for corner in range(3):
        np.add.at(normals, fn[:, corner], cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    model.mesh_normal[na:na + nn] = normals


def mask_empty_surface_faces(model, mesh, original_faces):
    """표시 모델에서만 높이가 없는 면을 접어 빈 사각형 발판을 없앤다.

    물리 기하·부피 장부는 변경하지 않는다. 다음 프레임은 원래 면에서 다시 계산하므로
    압출이 진행되면 새 영역이 나타나고, 비어 있는 영역은 삼각형 면적이0이다.
    """
    name = model.mesh(mesh).name
    geom = model.geom(name).id
    half_z = float(model.numeric(name.removesuffix("_cream_skin") + "_cream_target").data[2])
    start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    local = model.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T + model.geom_pos[geom]
    height = np.abs(local[:, 2]) - (half_z - .0002)
    active = np.max(height[original_faces], axis=1) > 1e-7
    faces = original_faces.copy()
    faces[~active] = faces[~active, :1]
    address = int(model.mesh_faceadr[mesh])
    model.mesh_face[address:address + len(faces)] = faces


