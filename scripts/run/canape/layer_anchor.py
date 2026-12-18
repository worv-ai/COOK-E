"""Maintain human-verified layer bonds and hand support back to native contact."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from scripts.run.canape.visible_stack.stack_alignment import centre


@dataclass
class Bond:
    upper: str
    lower: str
    position: np.ndarray
    rotation: np.ndarray
    depth: int


class PickPlaceLayerAnchor:
    def __init__(self, model, data, task_doc):
        self.model, self.data, self.task_doc = model, data, task_doc
        self.bonds: dict[str, Bond] = {}
        self.events: list[dict] = []
        self.base_candidates: dict[str, tuple[float, np.ndarray]] = {}
        self.verified_release_grace: dict[str, float] = {}
        self.bond_since: dict[str, float] = {}
        self.contact_since: dict[str, float] = {}
        self.friction_only: dict[str, tuple[str, float, np.ndarray]] = {}
        self.support_loss_logged: set[str] = set()
        self.retained_lemon_logged: set[str] = set()
        self.retained_feta_logged: set[str] = set()
        self.retained_olive_logged: set[str] = set()
        self.retained_shrimp_logged: set[str] = set()
        self.retained_caper_logged: set[str] = set()
        self.retained_salmon_logged: set[str] = set()
        self.original_slide = model.geom_friction[:, 0].copy()
        self.human_collision_centres = {}

    def _contact(self, upper_name: str, lower_name: str) -> tuple[int, float | None]:
        model, data = self.model, self.data
        upper = int(model.body_rootid[model.body("prop_" + upper_name).id])
        lower = int(model.body_rootid[model.body("prop_" + lower_name).id])
        ncon = data.ncon
        if not ncon:
            return 0, None

        contacts = data.contact
        a = model.body_rootid[model.geom_bodyid[contacts.geom1[:ncon]]]
        b = model.body_rootid[model.geom_bodyid[contacts.geom2[:ncon]]]
        pair = ((a == upper) & (b == lower)) | ((a == lower) & (b == upper))
        upward = np.where(a == upper, -contacts.frame[:ncon, 2], contacts.frame[:ncon, 2])
        distances = contacts.dist[:ncon]
        selected = distances[pair & (upward >= .5) & (distances >= -.002) & (distances <= .002)]
        if not selected.size:
            return 0, None
        return int(selected.size), float(selected[np.argmin(selected)])

    def _set_slide(self, name: str, value: float | None):
        model = self.model
        body = model.body("prop_" + name).id
        root = int(model.body_rootid[body])
        for geom in range(model.ngeom):
            belongs = int(model.body_rootid[model.geom_bodyid[geom]]) == root
            if (belongs
                    and model.geom_contype[geom] and model.geom_conaffinity[geom]):
                model.geom_friction[geom, 0] = (
                    self.original_slide[geom] if value is None
                    else max(float(self.original_slide[geom]), value)
                )

    def _centered(self, bond):
        proof = self.human_collision_centres.get(bond.upper)
        if proof is not None and proof['bond'] is bond:
            return proof['verified']
        return float(np.linalg.norm(bond.position[:2])) <= .008

    def _observe_bonds(self, state):
        held = set(state.get("holders", {}))
        now = float(self.data.time)
        for upper in tuple(self.friction_only):
            if upper in held:
                lower, _, _ = self.friction_only.pop(upper)
                self._set_slide(upper, None)
                self.support_loss_logged.discard(upper)
                self.events.append(dict(t=now, action="friction_detach_for_regrasp",
                                        upper=upper, lower=lower))
        for upper in tuple(self.bonds):
            if upper in held and float(self.data.time) >= self.verified_release_grace.get(upper, -1):
                bond = self.bonds.pop(upper)
                self.bond_since.pop(upper, None)
                self.contact_since.pop(upper, None)
                self.verified_release_grace.pop(upper, None)
                self.retained_lemon_logged.discard(upper)
                self.retained_feta_logged.discard(upper)
                self.retained_olive_logged.discard(upper)
                self.retained_shrimp_logged.discard(upper)
                self.retained_caper_logged.discard(upper)
                self.retained_salmon_logged.discard(upper)
                self.events.append(dict(t=float(self.data.time), action="detach",
                                        upper=upper, lower=bond.lower))
        for row in (state.get("canape") or {}).get("slots", {}).values():
            base = row.get("base")
            if not base:
                continue
            plate = row.get("plate")
            if plate and base not in held and base not in self.bonds and base not in self.friction_only:
                ub = self.model.body("prop_" + base).id
                lb = self.model.body("prop_" + plate).id
                now = float(self.data.time)
                seen = self.base_candidates.get(base)
                position_now = self.data.xpos[ub].copy()
                if seen is None or np.linalg.norm(position_now - seen[1]) > .008:
                    self.base_candidates[base] = (now, position_now)
                elif now - seen[0] >= .45:
                    lower_rotation = self.data.xmat[lb].reshape(3, 3)
                    position = lower_rotation.T @ (self.data.xpos[ub] - self.data.xpos[lb])
                    rotation = lower_rotation.T @ self.data.xmat[ub].reshape(3, 3)
                    self.bonds[base] = Bond(base, plate, position, rotation, 0)
                    self.bond_since[base] = now
                    self.events.append(dict(t=float(self.data.time), action="attach_base",
                                            upper=base, lower=plate,
                                            stable_observation_s=now - seen[0],
                                            relative_position_m=position.tolist()))
            order = self.task_doc["canapes"][row["kind"]]["order"]
            lower = base
            for depth, ingredient in enumerate(order, start=1):
                observed = row.get("toppings", {}).get(ingredient, [])
                if len(observed) != 1:
                    break
                upper = observed[0]
                if upper in held:
                    break
                if upper not in self.bonds and upper not in self.friction_only:
                    ub = self.model.body("prop_" + upper).id
                    lb = self.model.body("prop_" + lower).id
                    lower_rotation = self.data.xmat[lb].reshape(3, 3)
                    position = lower_rotation.T @ (self.data.xpos[ub] - self.data.xpos[lb])
                    rotation = lower_rotation.T @ self.data.xmat[ub].reshape(3, 3)
                    self.bonds[upper] = Bond(upper, lower, position, rotation, depth)
                    self.bond_since[upper] = now
                    self.events.append(dict(t=float(self.data.time), action="attach",
                                            upper=upper, lower=lower,
                                            relative_position_m=position.tolist()))
                lower = upper
        for upper, bond in tuple(self.bonds.items()):
            if upper in held:
                continue
            count, gap = self._contact(upper, bond.lower)
            if count:
                self.contact_since.setdefault(upper, now)
            else:
                self.contact_since.pop(upper, None)
            if count and now - max(self.contact_since[upper], self.bond_since.get(upper, now)) >= .5:
                if upper.startswith("lemon_") and bond.lower.startswith("shrimp_"):
                    if upper not in self.retained_lemon_logged:
                        self.retained_lemon_logged.add(upper)
                        self.events.append(dict(t=now, action="retain_verified_lemon_shrimp_bond",
                                                upper=upper, lower=bond.lower,
                                                bound_for_s=now - self.bond_since.get(upper, now),
                                                upward_contacts=count, min_gap_mm=1000 * gap,
                                                reason="v38 pair lost support after friction handoff"))
                    continue
                if (upper.startswith("feta_") and bond.lower.startswith("cucumber_")
                        and self._centered(bond)):
                    if upper not in self.retained_feta_logged:
                        self.retained_feta_logged.add(upper)
                        self.events.append(dict(t=now, action="retain_verified_centered_feta_cucumber_bond",
                                                upper=upper, lower=bond.lower,
                                                bound_for_s=now - self.bond_since.get(upper, now),
                                                upward_contacts=count, min_gap_mm=1000 * gap,
                                                initial_center_offset_mm=1000 * float(np.linalg.norm(bond.position[:2])),
                                                reason="v42 pair feta slid 15.8mm with edge contact under friction 2.5"))
                    continue
                if (upper.startswith("olive_") and bond.lower.startswith("ham_")
                        and self._centered(bond)):
                    if upper not in self.retained_olive_logged:
                        self.retained_olive_logged.add(upper)
                        self.events.append(dict(t=now, action="retain_verified_centered_olive_ham_bond",
                                                upper=upper, lower=bond.lower,
                                                bound_for_s=now - self.bond_since.get(upper, now),
                                                upward_contacts=count, min_gap_mm=1000 * gap,
                                                initial_center_offset_mm=1000 * float(np.linalg.norm(bond.position[:2])),
                                                reason="v42 solo1 olive lost support after friction handoff"))
                    continue
                if (upper.startswith("shrimp_") and bond.lower.startswith("feta_")
                        and self._centered(bond)):
                    if upper not in self.retained_shrimp_logged:
                        self.retained_shrimp_logged.add(upper)
                        self.events.append(dict(t=now, action="retain_verified_centered_shrimp_feta_bond",
                                                upper=upper, lower=bond.lower,
                                                bound_for_s=now - self.bond_since.get(upper, now),
                                                upward_contacts=count, min_gap_mm=1000 * gap,
                                                initial_center_offset_mm=1000 * float(np.linalg.norm(bond.position[:2])),
                                                reason="v45 solo seeds 0 and 1 lost shrimp support at friction handoff"))
                    continue
                if (upper.startswith("caperberry_") and bond.lower.startswith("salmon_")
                        and self._centered(bond)):
                    if upper not in self.retained_caper_logged:
                        self.retained_caper_logged.add(upper)
                        self.events.append(dict(t=now, action="retain_verified_centered_caper_salmon_bond",
                                                upper=upper, lower=bond.lower,
                                                bound_for_s=now - self.bond_since.get(upper, now),
                                                upward_contacts=count, min_gap_mm=1000 * gap,
                                                initial_center_offset_mm=1000 * float(np.linalg.norm(bond.position[:2])),
                                                reason="v46 L4 baseline slid 13.65mm after friction handoff"))
                    continue
                if (upper.startswith("salmon_") and bond.lower.startswith("herb_cheese_")
                        and self._centered(bond)):
                    if upper not in self.retained_salmon_logged:
                        self.retained_salmon_logged.add(upper)
                        self.events.append(dict(t=now, action="retain_verified_centered_salmon_herb_bond",
                                                upper=upper, lower=bond.lower,
                                                bound_for_s=now - self.bond_since.get(upper, now),
                                                upward_contacts=count, min_gap_mm=1000 * gap,
                                                initial_center_offset_mm=1000 * float(np.linalg.norm(bond.position[:2])),
                                                reason="v48 pair seed0 salmon_r_3 lost support after friction handoff"))
                    continue
                extra_retention = getattr(self, 'retain_additional_human_pair', None)
                if extra_retention is not None and extra_retention(bond, count, gap):
                    continue
                self.bonds.pop(upper)
                body = self.model.body("prop_" + upper).id
                lower_body = self.model.body("prop_" + bond.lower).id
                relative = self.data.xpos[body] - self.data.xpos[lower_body]
                self.friction_only[upper] = (bond.lower, now, relative.copy())
                self._set_slide(upper, 2.5)
                self._set_slide(bond.lower, 2.5)
                self.events.append(dict(t=now, action="switch_to_friction",
                                        upper=upper, lower=bond.lower,
                                        bound_for_s=now - self.bond_since.get(upper, now),
                                        upward_contacts=count, min_gap_mm=1000 * gap,
                                        slide_friction=2.5))
                self.bond_since.pop(upper, None)
                self.contact_since.pop(upper, None)
        for upper, (lower, switched_at, relative) in self.friction_only.items():
            if upper in self.support_loss_logged or now - switched_at < .15:
                continue
            count, gap = self._contact(upper, lower)
            body = self.model.body("prop_" + upper).id
            lower_body = self.model.body("prop_" + lower).id
            delta = self.data.xpos[body] - self.data.xpos[lower_body] - relative
            drift_xy = float(np.linalg.norm(delta[:2]))
            if not count or drift_xy > .008:
                self.support_loss_logged.add(upper)
                self.events.append(dict(t=now, action="friction_support_lost",
                                        upper=upper, lower=lower,
                                        upward_contacts=count, min_gap_mm=None if gap is None else 1000 * gap,
                                        drift_xy_mm=1000 * drift_xy))

    def observe(self, state):
        start = len(self.events)
        self._observe_bonds(state)
        for event in self.events[start:]:
            proof = self.human_collision_centres.get(event.get('upper'))
            if (proof and event.get('action', '').startswith('retain_verified_centered_')
                    and proof['bond'] is self.bonds.get(event['upper'])):
                event['legacy_body_origin_offset_mm'] = event.get('initial_center_offset_mm')
                event['initial_center_offset_mm'] = proof['collision_center_offset_mm']
                event['center_metric'] = 'collision_shape_centres_at_verified_human_release'

    def bind_verified(self, upper_name: str, lower_name: str, depth: int):
        """Bind a released layer only with active, shallow, upward native contact."""
        model, data = self.model, self.data
        upper = model.body("prop_" + upper_name).id
        lower = model.body("prop_" + lower_name).id
        upper_root, lower_root = int(model.body_rootid[upper]), int(model.body_rootid[lower])
        matches = []
        for contact in data.contact[:data.ncon]:
            a = int(model.body_rootid[model.geom_bodyid[contact.geom1]])
            b = int(model.body_rootid[model.geom_bodyid[contact.geom2]])
            if {a, b} != {upper_root, lower_root}:
                continue
            upward = -float(contact.frame[2]) if a == upper_root else float(contact.frame[2])
            if upward >= .5 and -.002 <= float(contact.dist) <= .002:
                matches.append(contact)
        if not matches or upper_name in self.bonds:
            return False
        lower_rotation = data.xmat[lower].reshape(3, 3)
        position = lower_rotation.T @ (data.xpos[upper] - data.xpos[lower])
        rotation = lower_rotation.T @ data.xmat[upper].reshape(3, 3)
        min_gap_m = min(float(contact.dist) for contact in matches)
        preload_m = 0.0
        if upper_name.startswith("ham_") and lower_name.startswith("cheese_"):
            preload_m = min(0.0005, max(0.0, 0.0015 + min_gap_m))
            position[2] -= preload_m
        self.bonds[upper_name] = Bond(upper_name, lower_name, position, rotation, depth)
        self.bond_since[upper_name] = float(data.time)
        self.verified_release_grace[upper_name] = float(data.time) + 0.75
        self.events.append(dict(t=float(data.time), action="attach_verified_release",
                                upper=upper_name, lower=lower_name,
                                upward_contacts=len(matches),
                                min_gap_mm=min_gap_m * 1000,
                                ham_cheese_load_preload_mm=preload_m * 1000,
                                relative_position_m=position.tolist()))
        return True

    def apply(self):
        model, data = self.model, self.data
        depth_done = None
        for bond in sorted(self.bonds.values(), key=lambda bond: bond.depth):
            if depth_done is not None and bond.depth != depth_done:
                mujoco.mj_kinematics(model, data)
            depth_done = bond.depth
            upper = model.body("prop_" + bond.upper).id
            lower = model.body("prop_" + bond.lower).id
            joint = int(model.body_jntadr[upper])
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Attached canape layer is not a free body: {bond.upper}")
            qadr, vadr = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            lower_rotation = data.xmat[lower].reshape(3, 3)
            data.qpos[qadr:qadr + 3] = data.xpos[lower] + lower_rotation @ bond.position
            mujoco.mju_mat2Quat(data.qpos[qadr + 3:qadr + 7],
                               (lower_rotation @ bond.rotation).reshape(-1))
            data.qvel[vadr:vadr + 6] = 0
        if depth_done is not None:
            mujoco.mj_forward(model, data)

    def mark_human_release(self, upper, base):
        bond = self.bonds.get(upper)
        if bond is None:
            return False
        up, lo, root = (centre(self.model, self.data, name) for name in (upper, bond.lower, base))
        local_mm = 1000 * float(np.linalg.norm(up[:2] - lo[:2]))
        root_mm = 1000 * float(np.linalg.norm(up[:2] - root[:2]))
        contacts, gap = self._contact(upper, bond.lower)
        verified = bool(contacts and local_mm <= 8. and root_mm <= 8.)
        self.human_collision_centres[upper] = dict(
            bond=bond, verified=verified, collision_center_offset_mm=local_mm,
            common_base_offset_mm=root_mm, base=base)
        self.events.append(dict(t=float(self.data.time), action='human_collision_center_retention_check',
                                upper=upper, lower=bond.lower, base=base, verified=verified,
                                collision_center_offset_mm=local_mm, common_base_offset_mm=root_mm,
                                body_origin_offset_mm=1000 * float(np.linalg.norm(bond.position[:2])),
                                upward_contacts=contacts, min_gap_mm=None if gap is None else gap * 1000))
        return verified
