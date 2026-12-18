"""Human motion never displaces finished or in-progress s'mores on the shared board.

Requirement: while the Human walks, turns, carries or recovers, finished s'mores and in-progress
bases must not be knocked or dragged by the Human or by what it holds. Skills first keep route/height clearance
(e.g. the low-held-rod lift in FlatSkills.low_rod_lift); this guard is the subtle last resort. Human arms are
already excluded from the environment by ContactPolicy (only hand/target pairs are permitted), so the remaining
carrier of damage is a HUMAN-HELD free body (rod + mounted marshmallow, a cracker or a chocolate). The guard owns
one ContactPolicy exclusion set per Human actor containing exactly the pairs

    (geom of a Human-held body) x (geom of an unheld product piece near it)

where product pieces are the layers and rods the native goal currently discovers in board stacks plus the slot
bookkeeping, minus the stack the running assembly task is placing onto (its receiving layer must stay physical).
Robot geoms, Robot-held pieces and Robot-vs-product contacts are never touched. Pairs that still overlap when the
held body is released stay excluded until they separate, at most ``linger_s``. Measured overlap of guarded pairs
is reported (``human_product_guard`` events); nothing changes a goal predicate, a pose or a support check.
"""

import numpy as np

ASSEMBLY_TASKS = ("PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker", "AssembleSkewer")


class ProductGuard:
    def __init__(self, runtime, human, policy, actor, binding=lambda: None, config=None):
        cfg = dict(enabled=True, margin_m=.05, linger_s=2., refresh_s=.05)
        cfg.update(config or {})
        self.runtime, self.human, self.policy, self.binding = runtime, human, policy, binding
        self.config = cfg
        self.owner = "smores_product_guard/" + str(actor["id"])
        self.pairs, self.linger = set(), {}
        self.next_refresh, self.active = -1., None

    def geoms(self, name):
        cache = self.__dict__.setdefault("_geoms", {})
        if name not in cache:
            m, body = self.runtime.model, self.runtime.body(name)
            cache[name] = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == body
                           and (m.geom_contype[g] or m.geom_conaffinity[g])]
        return cache[name]

    def held_names(self):
        rt = self.runtime
        names = set(self.human.attached)
        for it in rt.items.values():
            if it["skewer"] in names:
                names.add(it["marshmallow"])
        return names

    def product_names(self, exempt_plate):
        rt = self.runtime
        held = rt.attached() | set(getattr(rt, "external_held", ()))
        entries = []
        try:
            entries += [v["observed_binding"] for v in rt.goal(rt.attached())["slots"].values()]
        except Exception:
            pass
        entries += [dict(entry, _slot=slot) for slot, entry in rt.sandwiches.items()]
        exempt = set()
        if exempt_plate is not None and int(exempt_plate) in rt.sandwiches:
            target = rt.sandwiches[int(exempt_plate)]
            exempt = {target[r] for r in ("bottom", "chocolate", "top") if target.get(r)}
        names = set()
        for entry in entries:
            if not entry.get("bottom"):
                continue
            layers = [entry.get(r) for r in ("bottom", "chocolate", "top") if entry.get(r)]
            if entry.get("skewer"):
                rod = rt.items[entry["skewer"]]
                layers += [rod["skewer"], rod["marshmallow"]]
            if exempt and exempt & set(layers):
                continue
            names.update(layers)
        return names - held

    def tick(self, now):
        if not self.config.get("enabled", True):
            return
        import mujoco
        rt, m, d = self.runtime, self.runtime.model, self.runtime.data
        now = float(now)
        if now < self.next_refresh:
            self.measure(now)
            return
        self.next_refresh = now + float(self.config["refresh_s"])
        held = self.held_names()
        wanted = set()
        if held:
            binding = self.binding() or {}
            exempt = binding.get("plate") if (binding.get("task") in ASSEMBLY_TASKS
                                              or binding.get("restore_in_place")) else None
            mine = [g for n in held for g in self.geoms(n)]
            margin = float(self.config["margin_m"])
            for name in self.product_names(exempt):
                for g in self.geoms(name):
                    for h in mine:
                        gap = float(np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[h]))
                        if gap <= m.geom_rbound[g] + m.geom_rbound[h] + margin:
                            wanted.add(tuple(sorted((int(g), int(h)))))
            wanted -= self.policy.explicit
        keep = set()
        for pair in self.pairs - wanted:
            since = self.linger.setdefault(pair, now)
            overlapping = mujoco.mj_geomDistance(m, d, pair[0], pair[1], .01, None) < 0.
            if overlapping and now - since <= float(self.config["linger_s"]):
                keep.add(pair)
            else:
                self.linger.pop(pair, None)
        for pair in wanted:
            self.linger.pop(pair, None)
        wanted |= keep
        if wanted != self.pairs:
            self.policy.set_pairs(self.owner, wanted)
            self.pairs = wanted
            self.transition(now, held)
        self.measure(now)

    def covers(self, first, second, touching_m=.005):
        """Geometry checks may ignore this pair: a Human-held geom and an unheld product piece it ALREADY touches.

        Lets a held body leave a product it rests against (e.g. a knocked rod lying against a base cracker,
        in a recorded fixture) instead of the route certification refusing the departure; the guard excludes the pair
        physically. New approaches toward other products stay certified as before."""
        if not self.config.get("enabled", True):
            return False
        import mujoco
        rt = self.runtime
        names = {self.name_of(int(first)), self.name_of(int(second))}
        held = self.held_names()
        mine, other = names & held, names - held
        if len(mine) != 1 or len(other) != 1:
            return False
        exempt = None
        key = (float(rt.data.time), exempt, tuple(sorted(held)), tuple(sorted(getattr(rt, "external_held", ()))))
        cached = self.__dict__.get("_covers_products")
        if cached is None or cached[0] != key:
            cached = (key, self.product_names(exempt))
            self._covers_products = cached
        if next(iter(other)) not in cached[1]:
            return False
        return float(mujoco.mj_geomDistance(rt.model, rt.data, int(first), int(second), .02, None)) < touching_m

    def name_of(self, geom):
        rt = self.runtime
        return (rt.model.body(int(rt.model.geom_bodyid[geom])).name or "").removeprefix(rt.prefix)

    def measure(self, now):
        if not self.pairs or self.active is None:
            return
        import mujoco
        rt = self.runtime
        for a, b in self.pairs:
            depth = float(mujoco.mj_geomDistance(rt.model, rt.data, a, b, .01, None))
            if depth < self.active["max_overlap_m"]:
                self.active.update(max_overlap_m=depth, max_overlap_pair=[self.name_of(a), self.name_of(b)],
                                   max_overlap_t=float(now))

    def transition(self, now, held):
        rt = self.runtime
        if self.pairs and self.active is None:
            self.active = dict(kind="human_product_guard", actor=self.owner, t=float(now), held=sorted(held),
                               products=sorted({self.name_of(g) for p in self.pairs for g in p} - held),
                               max_overlap_m=0., max_overlap_pair=None, max_overlap_t=None,
                               scope="Human-held body x unheld product piece contact exclusion; no goal credit")
        elif self.pairs and self.active is not None:
            self.active["products"] = sorted(set(self.active["products"])
                                             | ({self.name_of(g) for p in self.pairs for g in p} - held))
        elif not self.pairs and self.active is not None:
            row = dict(self.active, t_end=float(now))
            self.active = None
            rt.events.append(row)
            emit = getattr(self.human, "_emit", None)
            if emit is not None:
                emit("human_product_guard", **{k: v for k, v in row.items() if k != "kind"})

    def close(self):
        if self.pairs:
            self.policy.release(self.owner)
            self.pairs = set()
        self.transition(float(self.runtime.data.time), set())
