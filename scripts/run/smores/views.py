"""Task camera poses on the shared textured AvatarView; native heat visuals stay live."""

import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from cooke.human.avatar_video import AvatarView
from cooke.human.scripted_human import human_eye_pose
from cooke.tasks.smores.heat import decor_renderer
from cooke.robot.model_robot import RobotCameras
from copy import deepcopy


class SmoresRobotCameras(RobotCameras):
    """Capture thermal model fields with each Robot observation, by geom name."""

    fields = ("geom_rgba", "geom_size", "geom_pos", "geom_quat", "geom_sameframe")

    def __init__(self, *args, physical_model, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = deepcopy(self.model)
        self.physics = physical_model
        self.src = np.array([g for g in range(physical_model.ngeom)
                             if "_zh_" in (physical_model.geom(g).name or "")], int)
        self.dst = np.array([self.model.geom(physical_model.geom(g).name).id for g in self.src], int)

    def snapshot(self):
        row = super().snapshot()
        row["smores_visual"] = {field: getattr(self.physics, field)[self.src].copy() for field in self.fields}
        return row

    def render(self, row):
        for field, value in row["smores_visual"].items():
            getattr(self.model, field)[self.dst] = value
        return super().render(row)


class HumanViews:
    """The person's decision image. ``view`` / ``camera_prefix`` / ``top_azimuth``: for a seat of the two-person scene
    (pair_qwen.py): the pair's one avatar view, his wrist cameras under his body's names in it ("other__" for the
    second person; ``model`` is his own name view, which gives his eye pose), and a top view from his side."""

    def __init__(self, model, data, scene, folder, views="grid", *, view=None, camera_prefix="", top_azimuth=180):
        self.physics, self.data, self.folder, self.views = model, data, Path(folder), views
        self.camera_prefix, self.top_azimuth = camera_prefix, top_azimuth
        self.folder.mkdir(parents=True, exist_ok=True)
        self.view = view if view is not None else AvatarView.for_scene(model, scene)
        self.renderer = mujoco.Renderer(self.view.model, 240 if views == "grid" else 480,
                                        320 if views == "grid" else 640)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.option.sitegroup[:] = 0
        self.previous = None

    def capture(self, index):
        data = self.view.sync(self.data)
        model = self.view.model

        def free(lookat, distance, azimuth, elevation):
            camera = mujoco.MjvCamera()
            camera.lookat[:], camera.distance = lookat, distance
            camera.azimuth, camera.elevation = azimuth, elevation
            self.renderer.update_scene(data, camera=camera, scene_option=self.option)
            decor_renderer(self.renderer)
            return self.renderer.render().copy()

        eye, forward, _, _ = human_eye_pose(self.physics, self.data)["cam_human"]
        head = free(eye+forward*.5, .5, math.degrees(math.atan2(forward[1], forward[0])),
                    math.degrees(math.asin(float(np.clip(forward[2], -1, 1)))))
        image = head
        if self.views == "grid":
            wrists = []
            for name in ("eye_in_left_hand", "eye_in_right_hand"):
                self.renderer.update_scene(data, camera=model.camera(self.camera_prefix + name).id,
                                           scene_option=self.option)
                decor_renderer(self.renderer)
                wrists.append(self.renderer.render().copy())
            top = free([.62, 0, .85], 1.6, self.top_azimuth, -89)
            image = np.concatenate((np.concatenate((head, wrists[0]), 1), np.concatenate((wrists[1], top), 1)), 0)
        path = self.folder / f"{index:03d}.jpg"
        Image.fromarray(image).save(path)
        images = ([str(self.previous)] if self.previous else [])+[str(path)]
        self.previous = path
        return images

    def close(self):
        self.renderer.close()
