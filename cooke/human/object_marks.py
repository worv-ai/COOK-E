"""On-demand instance marks on the human's existing camera views."""

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

BADGES = {
    "self_held": ("H", "#126b48"),
    "partner_held": ("P", "#b33738"),
    "reserved": ("R", "#8150a0"),
    "assembled": ("A", "#b16a00"),
}


class ObjectMarks:
    def __init__(self, scene, render_model):
        self.names = tuple(sorted(scene.items))
        self.geoms = {}
        roots = {}
        for number, name in enumerate(self.names, 1):
            body = scene.body(name)
            if body < 0:
                continue
            body_name = scene.model.body(body).name
            root = mujoco.mj_name2id(render_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if root >= 0:
                roots[root] = number
        for geom, body in enumerate(render_model.geom_bodyid):
            while body and int(body) not in roots:
                body = render_model.body_parentid[body]
            if int(body) in roots:
                self.geoms.setdefault(roots[int(body)], []).append(geom)
        self.rows = {}
        self.visible = set()
        self.font = ImageFont.truetype("DejaVuSans.ttf", 12)

    def begin(self, scene, task=None):
        from cooke.human.human_schedule import reservations

        self.display = set(self.names)
        if task is not None:
            from cooke.tasks.state_rules import skill_contract

            rule = skill_contract(task).catalogue or {}
            source = rule.get("source")
            variant = task.partition("_")[2]
            if source == "items":
                self.display = {variant}
            elif source == "breads":
                self.display = {
                    n for n, it in scene.items.items() if it["kind"] == "bread" and it.get("colour") == variant
                }
            elif source == "ingredient":
                self.display = {n for n, it in scene.items.items() if it["ingredient"] == variant}
            elif kind := rule.get("mark_kind", rule.get("present_kind")):
                self.display = {n for n, it in scene.items.items() if it["kind"] == kind}
        state = scene.engine.state
        occupied, _, _ = reservations(getattr(scene, "schedule_peers", ()))
        occupied.update(getattr(scene, "reserved_items", ()))
        assembled = set(state.get("sandwich", {}).get("stack", ()))
        supports = {scene.board, scene.plate}
        supports.update(c["name"] for group in getattr(scene.engine, "containers", {}).values() for c in group)
        for support in supports:
            try:
                assembly = scene.engine.assembly(support)
            except ValueError:
                continue
            assembled.update(assembly.get("stack", ()))
            assembled.update(n for n in (assembly.get("bottom"), assembly.get("top")) if n)
        for row in (state.get("canape") or {}).get("slots", {}).values():
            assembled.update(n for n in (row.get("base"), *row.get("members", ())) if n)
        self.visible = set()
        self.rows = {}
        for number, name in enumerate(self.names, 1):
            status = []
            held = state.get("holders", {}).get(name)
            if held:
                status.append("self_held" if held[0] == getattr(scene, "actor_label", "person") else "partner_held")
            if name in occupied:
                status.append("reserved")
            if name in assembled:
                status.append("assembled")
            self.rows[number] = dict(target_mark=number, status=status, held_by=held, views=[])

    def annotate(self, renderer, rgb, view):
        renderer.enable_segmentation_rendering()
        try:
            seg = renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        width, height = image.size
        used = []
        for number, geoms in self.geoms.items():
            if self.names[number - 1] not in self.display:
                continue
            mask = np.isin(seg[:, :, 0], geoms) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            if int(mask.sum()) < 8:
                continue
            y, x = np.unravel_index(np.argmax(distance_transform_edt(mask)), mask.shape)
            row = self.rows[number]
            badge = "".join(BADGES[s][0] for s in row["status"])
            label = f"{number}{badge}"
            colour = BADGES[row["status"][0]][1] if row["status"] else "#2455a5"
            half = max(10, int(draw.textlength(label, font=self.font) / 2) + 3)
            positions = [
                (int(x) + dx, int(y) + dy)
                for radius in (15, 25, 40, 55, 70, 100)
                for dx, dy in (
                    (radius, -radius),
                    (-radius, -radius),
                    (radius, radius),
                    (-radius, radius),
                    (0, -radius),
                    (0, radius),
                    (-radius, 0),
                    (radius, 0),
                )
            ]
            position = next(
                (
                    (a, b)
                    for a, b in positions
                    if half < a < width - half
                    and 10 < b < height - 10
                    and all(abs(a - u) > half + w + 2 or abs(b - v) > 22 for u, v, w in used)
                ),
                None,
            )
            if position is None:
                continue
            lx, ly = position
            used.append((lx, ly, half))
            draw.line((int(x), int(y), lx, ly), fill="white", width=3)
            draw.line((int(x), int(y), lx, ly), fill=colour, width=1)
            draw.ellipse((int(x) - 2, int(y) - 2, int(x) + 2, int(y) + 2), fill=colour)
            draw.rounded_rectangle((lx - half, ly - 9, lx + half, ly + 9), radius=3, fill="white", outline=colour)
            draw.text((lx, ly), label, font=self.font, fill=colour, anchor="mm")
            self.visible.add(number)
            row["views"].append(view)
        return np.asarray(image)

    def target(self, number):
        if type(number) is not int or number not in self.visible:
            raise ValueError("target_mark must be visible in the current numbered observation")
        return self.names[number - 1]
