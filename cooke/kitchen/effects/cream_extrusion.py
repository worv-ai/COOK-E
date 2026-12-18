"""압력·유량·유한 잔량을 가진 크림 압출과 바탕에 부착된 체적 적층.

축약 모델: 명령 압력은 1차 응답, 유량은 power law, 출구 parcel은 중력으로
이동한다. 착지한 체적은 비중첩 box 셀에 보존한다. 셀은 native 접촉에
참여한다. CFD, 자유 표면 재유동, 손/주머니 변형 및 질량 재분배는 모델링하지 않는다.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

RADIUS = 0.002
PITCH = 2 * RADIUS
GRID = tuple((x * PITCH, y * PITCH) for y in range(-4, 5) for x in range(-4, 5))
MAX_HEIGHT = 0.020
CAPACITY_ML = 12.0
PRESSURE_PA = 60_000.0
EFFECTIVE_AREA_M2 = 500e-6
MAX_SQUEEZE_FORCE_N = PRESSURE_PA * EFFECTIVE_AREA_M2
FLOW_ML_S = 0.60
FLOW_EXPONENT = 1 / 0.6
PARCELS = 24
EMIT_INTERVAL = 0.01
RGBA = (0.97, 0.95, 0.88, 1)


MAX_CELL_ML = PITCH**2 * MAX_HEIGHT * 1e6


def add_cream(scene, body, half=None, *, tool=False, disc=False):
    """고정된 보수적 BVH 경계 안에서만 성장하는 geoms를 미리 만든다."""
    name = body.get("name")
    custom = scene.find("custom")
    if custom is None:
        custom = ET.SubElement(scene, "custom")
    if tool:
        ET.SubElement(custom, "numeric", name=name + "_cream_tool", data=str(CAPACITY_ML))
        for k in range(PARCELS):
            ET.SubElement(body, "geom", name=f"{name}_cream_stream{k}", type="capsule",
                          size=".002 .02", rgba="1 1 1 0", density="0", group="1",
                          contype="0", conaffinity="0")
        return
    ET.SubElement(custom, "numeric", name=name + "_cream_target",
                  data=" ".join(map(str, [*half, int(disc)])))
    for k, (x, y) in enumerate(GRID):
        ET.SubElement(body, "geom", name=f"{name}_cream_cell{k}", type="box",
                      pos=f"{x} {y} 0", size=f"{RADIUS} {RADIUS} {half[2] + MAX_HEIGHT}",
                      rgba="1 1 1 0", density="0", group="0", contype="1", conaffinity="1")
    from .cream_surface import add_surface

    add_surface(scene, body, half[2])


def geometry_volume_ml(model, geoms):
    """보이는 실제 충돌 기하의 부피를 측정한다. 별도 완료 flag를 읽지 않는다."""
    ids = np.asarray(geoms, int)
    sizes = model.geom_size[ids]
    shown = np.ones(len(ids), dtype=bool)
    body = model.body(int(model.geom_bodyid[ids[0]])).name
    hz = float(model.numeric(body + "_cream_target").data[2])
    height = np.clip(np.abs(model.geom_pos[ids[shown], 2]) + sizes[shown, 2] - hz,
                     0, 2 * sizes[shown, 2])
    return float(np.sum(4 * sizes[shown, 0] * sizes[shown, 1] * height) * 1e6)


class CreamExtrusion:
    """SpreadEffect의 기록/재생 계약 안에서 작동하는 카나페 전용 압출 모델."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.targets, self.tools = [], []
        for i in range(model.nnumeric):
            name = model.numeric(i).name or ""
            values = model.numeric(i).data
            if name.endswith("_cream_target"):
                body = name.removesuffix("_cream_target")
                half = np.array(values[:3])
                valid = np.array([abs(x) + RADIUS <= half[0] and abs(y) + RADIUS <= half[1]
                                  and (not values[3] or math.hypot(x, y) + math.sqrt(2)*RADIUS <= min(half[:2]))
                                  for x, y in GRID])
                ids = [model.geom(f"{body}_cream_cell{k}").id for k in range(len(GRID))]
                self.targets.append(dict(name=body, body=model.body(body).id, half=half,
                                         disc=bool(values[3]), geoms=ids, valid=valid))
            elif name.endswith("_cream_tool"):
                body = name.removesuffix("_cream_tool")
                self.tools.append(dict(name=body, body=model.body(body).id,
                                       site=model.site(body + "_spread_tip").id,
                                       capacity=float(values[0]),
                                       geoms=[model.geom(f"{body}_cream_stream{k}").id
                                              for k in range(PARCELS)]))
        from .cream_surface import CreamSurface

        for b in self.targets:
            b["skin"] = CreamSurface(model, b["name"], b["half"][2])
        self.collision_ids = np.array([g for b in self.targets for g in b["geoms"]], dtype=int)
        self.collision_enabled = np.zeros(len(self.collision_ids), dtype=np.int32)
        for index, b in enumerate(self.targets):
            b["mask_slice"] = slice(index * len(GRID), (index + 1) * len(GRID))
        self.numeric_keys = tuple(
            [f"{t['name']}_cream_{key}" for t in self.tools for key in
             ("command", "pressure", "remaining", "emitted", "waste", "pending", "clock")]
            + [f"{t['name']}_cream_parcel{k}_{j}" for t in self.tools
               for k in range(PARCELS) for j in range(8)]
            + [key for b in self.targets for key in
               [f"{b['name']}_cream_side", *[f"{b['name']}_cream_volume{k}" for k in range(len(GRID))]]]
        )
        moving = [g for t in self.tools for g in t["geoms"]] + [g for b in self.targets for g in b["geoms"]]
        model.geom_sameframe[moving] = 0
        self.reset()

    def reset(self):
        for t in self.tools:
            t.update(command=0.0, pressure=0.0, remaining=t["capacity"], emitted=0.0,
                     waste=0.0, pending=0.0, clock=0.0, heartbeat=-math.inf,
                     parcels=np.zeros((PARCELS, 8)))
        for b in self.targets:
            b.update(side=1.0, volume=np.zeros(len(GRID)), dirty=True)
        self.apply()

    def set_squeeze(self, name, command):
        """Legacy normalized pressure adapter; preserves existing trajectories/replay."""
        if not math.isfinite(command) or not 0 <= command <= 1:
            raise ValueError("squeeze command must be finite and within [0, 1]")
        self.set_squeeze_force(name, float(command) * MAX_SQUEEZE_FORCE_N)

    def set_squeeze_force(self, name, force_n):
        """Command force in N, not measured hand contact force.

        Engineering calibration: 30 N / 500 mm² = 60 kPa. The existing
        pressure lag, flow law, heartbeat and material ledger remain unchanged.
        """
        if not math.isfinite(force_n) or not 0 <= force_n <= MAX_SQUEEZE_FORCE_N:
            raise ValueError("squeeze force must be finite and within [0, 30] N")
        for t in self.tools:
            if t["name"] == name:
                t["command"] = float(force_n) / EFFECTIVE_AREA_M2 / PRESSURE_PA
                t["heartbeat"] = float(self.data.time)
                return
        raise KeyError(name)

    @staticmethod
    def force_state(tool):
        """Derived telemetry keeps the historic numeric recording schema intact."""
        return dict(commanded_force_n=tool["command"] * MAX_SQUEEZE_FORCE_N,
                    effective_area_m2=EFFECTIVE_AREA_M2,
                    pressure_pa=tool["pressure"] * PRESSURE_PA,
                    flow_ml_s=FLOW_ML_S * tool["pressure"]**FLOW_EXPONENT,
                    force_source="commanded_model_not_measured_contact")

    def surface(self, b, xy):
        """바탕 로컬 윗면의 실제 접촉 셀 높이."""
        z = float(b["half"][2])
        for k in np.flatnonzero(b["volume"] > 0):
            if np.all(np.abs(np.asarray(GRID[k]) - xy) <= RADIUS):
                z = max(z, b["half"][2] + b["volume"][k] * 1e-6 / PITCH**2)
        return z

    def deposit(self, b, xy, volume):
        """국소 kernel에 부피를 배분하고 포화된 셀의 남은 양은 버린다."""
        distance = np.linalg.norm(np.asarray(GRID) - xy, axis=1)
        ids = np.flatnonzero(b["valid"] & (distance <= 0.006) & (b["volume"] < MAX_CELL_ML))
        if not len(ids):
            return volume
        weights = np.exp(-0.5 * (distance[ids] / 0.003)**2)
        heights = b["volume"][ids] * 1e-6 / PITCH**2
        weights *= np.exp(-heights / 0.004)
        amounts = np.minimum(volume * weights / weights.sum(), MAX_CELL_ML - b["volume"][ids])
        b["volume"][ids] += amounts
        b["dirty"] = True
        return max(0.0, volume - float(amounts.sum()))

    def update(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            return
        for _ in range(math.ceil(dt / 0.005)):
            self._step(dt / math.ceil(dt / 0.005))
        self.apply()

    def _step(self, dt):
        data = self.data
        for t in self.tools:
            if data.time - t["heartbeat"] > 0.15:
                t["command"] = 0.0
            if t["command"] == 0 and t["pressure"] < 1e-6:
                t["pressure"] = 0.0
                if not np.any(t["parcels"][:, 6] > 0) and t["pending"] <= 1e-10:
                    continue
            t["pressure"] += (t["command"] - t["pressure"]) * (-math.expm1(-dt / 0.10))
            volume = min(t["remaining"], FLOW_ML_S * t["pressure"]**FLOW_EXPONENT * dt)
            t["remaining"] -= volume
            t["emitted"] += volume
            t["pending"] += volume
            t["clock"] += dt
            if t["clock"] >= EMIT_INTERVAL and t["pending"] > 1e-10:
                free = np.flatnonzero(t["parcels"][:, 6] <= 0)
                if len(free):
                    t["parcels"][free[0]] = [*data.site_xpos[t["site"]],
                                               *(data.xmat[t["body"]].reshape(3, 3)[:, 0] * 0.06),
                                               t["pending"], 0.0]
                else:
                    t["waste"] += t["pending"]
                t["pending"], t["clock"] = 0.0, t["clock"] % EMIT_INTERVAL
            for p in t["parcels"]:
                if p[6] <= 0:
                    continue
                old = p[:3].copy()
                p[:3] += p[3:6] * dt + np.asarray(self.model.opt.gravity) * (0.5 * dt**2)
                p[3:6] += np.asarray(self.model.opt.gravity) * dt
                p[7] += dt
                for b in self.targets:
                    rotation = data.xmat[b["body"]].reshape(3, 3)
                    side = 1.0 if rotation[2, 2] >= 0 else -1.0
                    if abs(rotation[2, 2]) < 0.8 or (b["volume"].sum() > 0 and side != b["side"]):
                        continue
                    local = rotation.T @ (p[:3] - data.xpos[b["body"]])
                    before = rotation.T @ (old - data.xpos[b["body"]])
                    xy = local[:2]
                    if np.any(np.abs(xy) + RADIUS > b["half"][:2]):
                        continue
                    if b["disc"] and np.linalg.norm(xy) + RADIUS > min(b["half"][:2]):
                        continue
                    surface = self.surface(b, xy)
                    if side * before[2] >= surface and side * local[2] <= surface:
                        b["side"] = side
                        t["waste"] += self.deposit(b, xy, p[6])
                        p[:] = 0
                        break
                if p[6] > 0 and p[7] > 0.5:
                    t["waste"] += p[6]
                    p[:] = 0

    def apply(self):
        m, data = self.model, self.data
        for b in self.targets:
            if not b["dirty"]:
                continue
            ids, volume = np.asarray(b["geoms"]), b["volume"] * 1e-6
            height = volume / PITCH**2
            m.geom_size[ids] = np.column_stack((np.full(len(ids), RADIUS), np.full(len(ids), RADIUS),
                                                b["half"][2] + height / 2))
            m.geom_pos[ids] = np.column_stack((np.asarray(GRID), b["side"] * height / 2))
            m.geom_rgba[ids, 3] = 0.0
            shown = b["volume"] > 1e-9
            m.geom_contype[ids] = m.geom_conaffinity[ids] = shown
            self.collision_enabled[b["mask_slice"]] = shown
            b["skin"].apply(height, float(b["volume"].sum()), b["side"])
            b["dirty"] = False
        for t in self.tools:
            rot = data.xmat[t["body"]].reshape(3, 3)
            for p, g in zip(t["parcels"], t["geoms"]):
                m.geom_rgba[g] = RGBA if p[6] > 1e-10 else (1, 1, 1, 0)
                if p[6] <= 1e-10:
                    continue
                velocity = p[3:6]
                length = min(0.008, np.linalg.norm(velocity) * EMIT_INTERVAL)
                r = min(0.002, (p[6] * 1e-6 / max(math.pi * length, 1e-9))**0.5)
                m.geom_size[g] = (max(r, 1e-7), length / 2, 0)
                m.geom_pos[g] = rot.T @ (p[:3] - data.xpos[t["body"]])
                axis = rot.T @ velocity
                axis /= max(np.linalg.norm(axis), 1e-12)
                quat = np.zeros(4)
                mujoco.mju_quatZ2Vec(quat, axis)
                m.geom_quat[g] = quat

    def collision_masks(self):
        """SharedContactPolicy reads these physical geometry masks before actor exclusions."""
        return self.collision_enabled, self.collision_enabled

    def recording_fields(self):
        """Only the changing cream meshes/masks, not all kitchen/character mesh vertices."""
        m = self.model
        result = dict(geom_contype=self.collision_ids, geom_conaffinity=self.collision_ids)
        for field, address, count in (("mesh_vert", "mesh_vertadr", "mesh_vertnum"),
                                       ("mesh_normal", "mesh_normaladr", "mesh_normalnum")):
            ids = []
            for b in self.targets:
                mesh = b["skin"].mesh
                start, length = int(getattr(m, address)[mesh]), int(getattr(m, count)[mesh])
                ids.extend(range(3 * start, 3 * (start + length)))
            result[field] = np.unique(ids).astype(int)
        return result

    def state(self):
        return dict(volume_ml={b["name"]: float(b["volume"].sum()) for b in self.targets},
                    tools={t["name"]: {**{k: t[k] for k in ("command", "pressure", "remaining", "emitted", "waste")},
                                        **self.force_state(t)}
                           for t in self.tools})

    def numeric(self):
        return ([t[k] for t in self.tools for k in
                 ("command", "pressure", "remaining", "emitted", "waste", "pending", "clock")]
                + [float(v) for t in self.tools for v in t["parcels"].ravel()]
                + [v for b in self.targets for v in [b["side"], *b["volume"]]])

    def restore(self, values, prefix):
        nums = [float(values.get(prefix + key, 0.0)) for key in self.numeric_keys]
        iterator = iter(nums)
        for t in self.tools:
            for key in ("command", "pressure", "remaining", "emitted", "waste", "pending", "clock"):
                t[key] = next(iterator)
        for t in self.tools:
            t["parcels"][:] = np.fromiter((next(iterator) for _ in range(PARCELS * 8)), float).reshape(PARCELS, 8)
        for b in self.targets:
            b["side"] = next(iterator)
            b["volume"][:] = [next(iterator) for _ in GRID]
            b["dirty"] = True
        self.apply()
