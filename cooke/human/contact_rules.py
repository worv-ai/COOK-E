"""One human contact contract for skills, PnP search and replay.

Human arms pass through scene geometry except current grasp/interaction targets.
Object support, carried-object/world, human/human and human/robot physics remain
native. Contact permissions describe physical intent, never path-rejection modes.
"""

import copy
import math
from functools import lru_cache
from weakref import WeakSet
import mujoco
import numpy as np
from cooke.human.interaction_contacts import interaction_geoms


def describe():
    return dict(
        version=2,
        human_environment="active_targets_only",
        environment_rejection=False,
        object_support=True,
        carried_world_contacts=True,
        partner_contacts=True,
        partner_space_checks=True,
        grasp_and_recipe_checks=True,
    )


def _geometry_roles(model):
    actors = np.zeros(model.nbody, dtype=bool)
    arms = np.zeros(model.nbody, dtype=bool)
    arm_roots = {"r_upper_arm_pitch", "l_upper_arm_pitch", "r_hand_pitch", "l_hand_pitch"}
    for b in range(1, model.nbody):
        name = model.body(b).name or ""
        parent = int(model.body_parentid[b])
        actors[b] = actors[parent] or name in ("base", "other__base") or name.startswith(("panda_", "yam_"))
        arms[b] = arms[parent] or name.removeprefix("other__") in arm_roots
        actors[b] |= arms[b]
    return arms[model.geom_bodyid], actors[model.geom_bodyid]


@lru_cache(maxsize=1)
def partner_bodies(model):
    bodies = set()
    for body in range(1, model.nbody):
        name = model.body(body).name or ""
        if name.startswith(("other__", "panda_", "yam_")) or int(model.body_parentid[body]) in bodies:
            bodies.add(body)
    return frozenset(bodies)


def check_pair(model, first, second):
    """Path rejection concerns partners; native object/support physics remains."""
    partners = partner_bodies(model)
    return first in partners or second in partners


def copy_model(model):
    """Copy physics while retaining the source world's contact contract."""
    result = copy.copy(model)
    policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
    if isinstance(policy, ContactPolicy) and model in policy.views:
        policy.add_view(result)
    return result


class ContactPolicy:
    """Host-owned pair exclusions; actor cleanup never restores a world snapshot.

    The callback preserves the baseline geom masks and any existing callback.
    Explicit MJCF pairs bypass contactfilter in MuJoCo, so an exception involving
    one is rejected rather than silently changing its contact semantics.
    """

    def __init__(self, model, views=(), *, baseline=None, existing_filter=None, backend="native"):
        self.model = model
        self._contype = model.geom_contype
        self._conaffinity = model.geom_conaffinity
        self.views = WeakSet((model, *views))
        self.baseline = baseline or (model.geom_contype.copy(), model.geom_conaffinity.copy())
        self.exclusions = {}
        self.permissions = {}
        self._excluded = set()
        self._permitted = set()
        self._refresh_keys = {}
        self.arms, self.actors = _geometry_roles(model)
        self.humans = []
        self.owners = {}
        self.record_change = None
        self.explicit = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
        for a, b in self.explicit:
            if self._environment_pair(a, b):
                raise ValueError("Explicit MJCF human/environment pairs bypass the contact policy; remove the pair")
        self.previous = mujoco.get_mjcb_contactfilter()
        if self.previous is not None and self.previous is not existing_filter:
            raise RuntimeError("An existing contact filter has no shared-world composition contract")
        if backend not in ("native", "python"):
            raise ValueError("contact backend must be native or python")
        self.native = None
        self.callback = self._filter
        if backend == "native" and self.previous is None:
            from cooke.runtime.native_contacts import NativeContacts

            self.native = NativeContacts(self.arms, self.actors)
            for view in self.views:
                self.native.add(view)
            self.callback = self.native.callback
            self.callback.__self__ = self
        mujoco.set_mjcb_contactfilter(self.callback)

    def add_view(self, model):
        self.views.add(model)
        if self.native is not None:
            self.native.add(model)

    def integration_steps(self, data, period, maximum):
        """Resolve native contact dynamics without changing the control period.

        The solver's two-steps-per-time-constant safety floor does not resolve
        the thin, light objects in a loaded stack. Eight steps per positive
        contact time constant preserve the measured release continuation.
        This controls integration accuracy, independently of task predicates.
        """
        limit = float(maximum)
        if data.ncon:
            constants = np.asarray(data.contact.solref)[:, 0]
            positive = constants[constants > 0]
            if len(positive):
                limit = min(limit, float(positive.min()) / 8)
        return max(1, math.ceil(float(period) / limit - 1e-9))

    def _environment_pair(self, a, b):
        return bool((self.arms[a] and not self.actors[b]) or (self.arms[b] and not self.actors[a]))

    def near_interaction(self, data, control_dt):
        """A manipulation target is close enough to require contact precision.

        Hand/target exclusions suppress grasp overlap, not the payload's native
        support contacts. Keep their proximity here through carry and release;
        otherwise a dropped slice returns to coarse integration before landing.
        Bounding spheres deliberately overestimate contact proximity. The extra
        travel margin uses current relative linear/angular speed, plus 2 cm for
        acceleration while the next control command takes effect.
        """
        pairs = self._permitted
        if not pairs:
            return False
        first, second = np.asarray(tuple(pairs), dtype=int).T
        model = self.model
        enabled = (model.geom_contype[first] & model.geom_conaffinity[second]) | (
            model.geom_contype[second] & model.geom_conaffinity[first]
        )
        if not np.any(enabled):
            return False
        radii = model.geom_rbound
        bodies = model.geom_bodyid
        speed = np.linalg.norm(data.cvel[:, 3:], axis=1)
        spin = np.linalg.norm(data.cvel[:, :3], axis=1)
        travel = control_dt * (
            speed[bodies[first]]
            + speed[bodies[second]]
            + spin[bodies[first]] * radii[first]
            + spin[bodies[second]] * radii[second]
        )
        distance = np.linalg.norm(data.geom_xpos[first] - data.geom_xpos[second], axis=1)
        return bool(np.any((enabled != 0) & (distance <= radii[first] + radii[second] + travel + 0.02)))

    def _filter(self, model, data, g1, g2):
        primary = model is self.model
        registered = primary or model in self.views
        if self.previous is not None and self.previous(model, data, g1, g2):
            return 1
        contype = self._contype if primary else model.geom_contype
        affinity = self._conaffinity if primary else model.geom_conaffinity
        if not (contype[g1] & affinity[g2] or contype[g2] & affinity[g1]):
            return 1
        if not registered:
            return 0
        pair = (g1, g2) if g1 <= g2 else (g2, g1)
        if pair in self._excluded:
            return 1
        return int(self._environment_pair(g1, g2) and pair not in self._permitted)

    def allow(self, owner, pairs):
        """Only these human hand/target pairs regain native physical contact."""
        pairs = {tuple(sorted(map(int, pair))) for pair in pairs}
        previous = self.permissions.get(owner, set())
        if pairs:
            self.permissions[owner] = pairs
        else:
            self.permissions.pop(owner, None)
        self._permitted = set().union(*self.permissions.values())
        if self.native is not None:
            self.native.update(previous ^ pairs, self)
        if self.record_change is not None and previous != pairs:
            self.record_change(
                owner=owner, allowed_added=sorted(pairs - previous), allowed_removed=sorted(previous - pairs)
            )

    def bind(self, owner, human):
        """Bind an executor to its world; reject accidental cross-world reuse."""
        if human.model not in self.views:
            raise ValueError("Human executor model is not registered in this contact policy")
        if any(actor == owner for actor, _ in self.humans):
            raise ValueError(f"Contact owner already registered: {owner}")
        self.humans.append((owner, human))
        self.refresh()

    def grasp(self, owner, model, item, hands=("l", "r")):
        pairs = set()
        if item:
            targets = interaction_geoms(model, {"bodies": ["prop_" + item]})
            for side in hands:
                hand = interaction_geoms(model, {"bodies": [f"{side}_hand_pitch"]})
                pairs.update((h, g) for h in hand for g in targets)
        self.allow(owner, pairs)

    def set_pairs(self, owner, pairs):
        pairs = {tuple(sorted(map(int, pair))) for pair in pairs}
        if pairs & self.explicit:
            raise RuntimeError("Shared contact override intersects an explicit MJCF contact pair")
        previous = self.exclusions.get(owner, set())
        if pairs:
            self.exclusions[owner] = pairs
        else:
            self.exclusions.pop(owner, None)
        self._excluded = set().union(*self.exclusions.values())
        if self.native is not None:
            self.native.update(previous ^ pairs, self)
        if self.record_change is not None and previous != pairs:
            self.record_change(owner=owner, added=sorted(pairs - previous), removed=sorted(previous - pairs))

    def release(self, owner):
        previous = self.exclusions.pop(owner, None)
        self._excluded = set().union(*self.exclusions.values())
        if self.native is not None and previous:
            self.native.update(previous, self)
        if self.record_change is not None and previous:
            self.record_change(owner=owner, added=[], removed=sorted(previous))

    def record_to(self, recorder, data):
        """Record the baseline and exact pair changes without changing contact decisions.

        Indices refer to the physics model named here, which may differ from the
        avatar render model. An existing dynamic filter is recorded separately;
        explicit exclusions alone are not the full effective contact policy.
        """
        recorder.event(
            "contact_policy",
            data.time,
            geom_names=[self.model.geom(g).name for g in range(self.model.ngeom)],
            body_names=[self.model.body(int(b)).name for b in self.model.geom_bodyid],
            contype=self.baseline[0],
            conaffinity=self.baseline[1],
            explicit_pairs=sorted(self.explicit),
            prior_filter=getattr(self.previous, "__qualname__", None),
            backend="native" if self.native is not None else "python",
            rules=describe(),
            arm_geoms=np.flatnonzero(self.arms),
            actor_geoms=np.flatnonzero(self.actors),
            permissions=[dict(owner=owner, allowed_pairs=sorted(pairs)) for owner, pairs in self.permissions.items()],
            owners=[dict(owner=owner, excluded_pairs=sorted(pairs)) for owner, pairs in self.exclusions.items()],
        )
        self.record_change = lambda **changes: recorder.event("contact_change", data.time, **changes)

    def claim(self, owner, item):
        current = self.owners.get(item)
        if current is not None and current != owner:
            raise RuntimeError(f"Object {item} is held by {current}")
        for actor, human in self.humans:
            if actor != owner and item in human.attached:
                raise RuntimeError(f"Object {item} is held by {actor}")
        self.owners[item] = owner

    def release_item(self, owner, item):
        if self.owners.get(item) == owner:
            del self.owners[item]

    def refresh(self):
        """Read task intent and attachment state; no executor edits geom masks."""
        for owner, human in self.humans:
            targets = getattr(human, "motion_contacts", None) or {}
            key = (
                frozenset(human.contacts_off),
                frozenset(getattr(human, "allowed", None) or ()),
                tuple((k, tuple(targets.get(k, ()))) for k in ("geoms", "bodies", "joints", "hands")),
            )
            if self._refresh_keys.get(owner) == key:
                continue
            excluded, permitted = set(), set()
            for side, item in human.contacts_off:
                excluded.update((int(h), int(g)) for h in human.hand_geoms[side] for g in human.item_geoms[item])
            for item in getattr(human, "allowed", None) or ():
                for geoms in human.hand_geoms.values():
                    permitted.update((int(h), int(g)) for h in geoms for g in human.item_geoms.get(item, ()))
            targets = getattr(human, "motion_contacts", None) or {}
            geoms = interaction_geoms(human.model, targets)
            for side in targets.get("hands", ("l", "r")):
                permitted.update((int(h), int(g)) for h in human.hand_geoms[side] for g in geoms)
            self.set_pairs((owner, "recipe"), excluded)
            self.allow((owner, "task"), permitted)
            self._refresh_keys[owner] = key

    def close(self):
        if mujoco.get_mjcb_contactfilter() is self.callback:
            mujoco.set_mjcb_contactfilter(self.previous)
        if self.native is not None:
            self.native.close()


class PairContactPolicy:
    """Mask only the active hand/target pair, preserving their world contacts."""

    def __init__(self, model, hand: str, object_name: str):
        from cooke.human.gr1_pick_place.welds import _collision_geoms

        self.model = model
        hand_root = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "r_hand_pitch" if hand == "r" else "l_hand_pitch"
        )
        target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "prop_" + object_name)
        if hand_root < 0 or target < 0:
            raise ValueError("missing_assisted_pair_body")
        self.hand_geoms = _collision_geoms(model, hand_root)
        self.target_geoms = _collision_geoms(model, target)
        if not len(self.hand_geoms) or not len(self.target_geoms):
            raise ValueError("missing_assisted_pair_collision")
        if set(self.hand_geoms) & set(self.target_geoms):
            raise ValueError("overlapping_assisted_pair")
        self.geoms = np.r_[self.hand_geoms, self.target_geoms]
        self.saved = [(int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in self.geoms]
        self.active = False

    def activate(self):
        if self.active:
            return
        unsupported = [int(g) for g, mask in zip(self.geoms, self.saved) if mask != (1, 1)]
        if unsupported:
            raise ValueError(f"unsupported_pair_masks:{unsupported}")
        self.model.geom_contype[self.hand_geoms] = 2
        self.model.geom_conaffinity[self.hand_geoms] = 1
        self.model.geom_contype[self.target_geoms] = 4
        self.model.geom_conaffinity[self.target_geoms] = 5
        self.active = True

    def release_for_weld(self):
        """Return the pair to 1/1 immediately before WeldManager.attach."""
        self.restore()

    def restore(self):
        if not self.active:
            return
        for geom, (contype, affinity) in zip(self.geoms, self.saved):
            self.model.geom_contype[geom] = contype
            self.model.geom_conaffinity[geom] = affinity
        self.active = False
