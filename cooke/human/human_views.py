"""The human model's camera input: hybrid_run.human_views as a helper for tasks with their own world object."""

import math
from pathlib import Path

import numpy as np

GRID_CELL = (320, 240)


class HumanViews:
    """hybrid_run.human_views on the fruit world: the 640 x 480 2x2 grid, JPEGs under human/frames/."""

    def __init__(self, world, folder: Path):
        import mujoco

        self.w, self.folder = world, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        view = getattr(world, "view", None)
        self.model = view.model if view is not None else world.model
        self.renderer = mujoco.Renderer(self.model, GRID_CELL[1], GRID_CELL[0])
        self.opt = getattr(world, "scene_opt", None) or mujoco.MjvOption()
        self.last: str | None = None
        self.k = 0
        self.top_azimuth = 180.0

    def _data(self):
        view = getattr(self.w, "view", None)
        return view.sync(self.w.data) if view is not None else self.w.data

    def _cam(self, d, lookat, distance, azimuth, elevation):
        import mujoco

        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        self.renderer.update_scene(d, cam, self.opt)
        return self.renderer.render().copy()

    def _named(self, d, name):
        self.renderer.update_scene(d, camera=self.model.camera(name).id, scene_option=self.opt)
        return self.renderer.render().copy()

    def grid(self) -> np.ndarray:
        from cooke.human.scripted_human import human_eye_pose

        d = self._data()
        eye = human_eye_pose(self.w.model, self.w.data).get("cam_human")
        if eye is not None:
            e, fwd, _, _ = eye
            head = self._cam(d, e + fwd * 0.5, 0.5, math.degrees(math.atan2(fwd[1], fwd[0])),
                             math.degrees(math.asin(float(np.clip(fwd[2], -1, 1)))))  # fmt: skip
        else:
            head = np.zeros((GRID_CELL[1], GRID_CELL[0], 3), np.uint8)
        left = self._named(d, "eye_in_left_hand")
        right = self._named(d, "eye_in_right_hand")
        top = self._cam(d, np.array([0.62, 0.0, 0.0]), 1.55, self.top_azimuth, -89.0)
        return np.concatenate([np.concatenate([head, left], 1), np.concatenate([right, top], 1)], 0)

    def __call__(self) -> list[str]:
        """[previous grid, current grid] paths, as hybrid_run.decide; a black task view is refused (no model call)."""
        from PIL import Image

        grid = self.grid()
        path = self.folder / f"{self.k:03d}.jpg"
        self.k += 1
        Image.fromarray(grid).save(path, quality=88)
        if any(float(np.mean(np.max(v, axis=2) > 8)) < 0.05 for v in (grid[:240, :320], grid[240:, 320:])):
            raise RuntimeError(f"invalid camera readback at {path}: task view is almost entirely black")
        images = ([self.last] if self.last else []) + [str(path)]
        self.last = str(path)
        return images
