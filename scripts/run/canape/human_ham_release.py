"""Allow a small lateral correction at the end of a human ham placement."""

import numpy as np

from cooke.tasks.canape import bowl_motion as bowl_skill_motion


def install():
    original_bowl_place = bowl_skill_motion.bowl_place

    def bowl_place(scene, item, drop, **kwargs):
        if not item.startswith(("ham_h_", "ham_r_")):
            return original_bowl_place(scene, item, drop, **kwargs)
        release_mode = {"active": False}

        def bounded_drop():
            goal = drop().copy()
            if release_mode["active"]:
                delta = scene.centre(item)[:2] - goal[:2]
                miss = float(np.linalg.norm(delta))
                if .045 < miss <= .05:
                    goal[:2] += delta * (1 - .0449 / miss)
            return goal

        phases = original_bowl_place(scene, item, bounded_drop, **kwargs)
        release = next(p for p in phases if p.get("name") == "open then straight up")
        original_release = release["steps"][0]

        def checked_release(h):
            release_mode["active"] = True
            return original_release(h)

        release["steps"][0] = checked_release
        return phases

    bowl_skill_motion.bowl_place = bowl_place
