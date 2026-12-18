"""The fruit person's own-stall exit (evaluation/own_stall.py), H+R with the model person only (fruit_skewer.episode.run
turns it on; the one-/two-human references and every other runner never import this module).

In H+R runs, holding a skewer, the person's own next job could not be done (Argon r2: every orange pick "pinch: raise
toward it: right hand pose unreachable"; opus r5: "no clear serving lane within a natural reach"), every other job
was refused because he held it ("you already hold skewer_3"), and the failure masks kept the failed job away: up to
310 s of no work until the limit. The exit, after OwnStallClock's STALL_S:

- the held skewer is complete for someone: its ServeSkewer is offered again at once, with the serving side step
  (SERVE_STEP_FALLBACK: a fresh stance to the freest lane) — a retry from a fresh stance;
- otherwise :data:`TASK` lays the held skewer down flat on a free part of his board and withdraws the hand, so that
  his hands are free and PickSkewer (another empty skewer) can start. The pieces already on it stay on it.
"""

from __future__ import annotations

import numpy as np

TASK = "PutDownSkewer"
TASK_RELEASE = "ReleaseSkewer"


def _segment_gap(p, a, b) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def failed_board_spots(skills, task, binding, item, now):
    """Recent failed placements of this same payload. A successful placement ends the sequence."""
    spots = []
    for result in reversed(getattr(skills, "results", ())):
        if now - result.get("t_end", now) > 60:
            break
        info = result.get("info", {})
        if result.get("task") == task and info.get(binding) == item:
            if result.get("ok"):
                break
            if info.get("spot") is not None:
                spots.append(info["spot"][:2])
    return spots


def board_lay_spot(scene, skewer: str, avoided=()):
    """The world point (xy, z = board top) for ``scene.centre(skewer)`` that keeps the stick, laid with its current
    heading, farthest from the loose pieces and bowls near the board and inside the board's top; None: no such spot."""
    from cooke.tasks.fruit_skewer import skills as fs

    lo, hi = scene.box(fs.BOARD)
    centre = scene.centre(skewer)
    stick_c, axis, tip_end, back = scene.stick(skewer)
    flat = np.r_[axis[:2], 0.0]
    flat = flat / max(float(np.linalg.norm(flat)), 1e-9)
    offset = (stick_c - centre)[:2]
    others = [scene.centre(p)[:2] for p in scene.pieces if p in scene.items and scene.body(p) >= 0
              and p not in scene.on(skewer)]  # fmt: skip
    others += [scene.centre(f"bowl_{k}")[:2] for k in fs.KINDS if scene.body(f"bowl_{k}") >= 0]
    best, best_gap = None, -1.0
    for x in np.linspace(lo[0] + 0.04, hi[0] - 0.04, 7):
        for y in np.linspace(lo[1] + 0.03, hi[1] - 0.03, 7):
            xy = np.array([x, y])
            if any(np.linalg.norm(xy - old) < 0.045 for old in avoided):
                continue
            a = xy + offset + flat[:2] * back
            b = xy + offset + flat[:2] * tip_end
            gap = min((_segment_gap(o, a, b) for o in others), default=1.0)
            if avoided and (np.any(np.minimum(a, b) < lo[:2]) or np.any(np.maximum(a, b) > hi[:2]) or gap < 0.035):
                continue
            gap -= 0.05 * float(np.linalg.norm(xy - centre[:2]))
            if gap > best_gap:
                best, best_gap = xy, gap
    if best is None:
        return None
    return np.array([best[0], best[1], scene.top(fs.BOARD)])


def plan(skills, now: float) -> tuple[list[dict], dict]:
    """Phases: lift the loaded stick clear of the bowls, carry it above a free part of his board, lower it, let go,
    withdraw the hand and step back home."""
    from cooke.tasks.fruit_skewer import skills as fs
    from cooke.human import human_skills as sk
    from cooke.kitchen.props import geom_points

    h, scene = skills.human, skills.scene
    held = fs.held_skewer(scene, h)
    if held is None:
        raise sk.SkillError("you hold no skewer")
    skewer, side = held
    on = list(scene.on(skewer))
    avoided = failed_board_spots(skills, TASK, "skewer", skewer, now)
    spot_xyz = board_lay_spot(scene, skewer, avoided)
    if spot_xyz is None:
        raise sk.SkillError("no free part of your board to lay the skewer on")

    def lift_clear(hh):
        low = float(min(geom_points(scene.model, scene.data, scene.geoms(n))[:, 2].min() for n in [skewer, *on]))
        tops = [scene.top(n) for n in [*(f"bowl_{k}" for k in fs.KINDS), fs.BOARD] if scene.body(n) >= 0]
        rise = max(tops) + fs.SERVE_CLEAR_M - low
        if rise <= 0.005:
            return None
        return hh.frame.world_point(hh.body.pinch(side)) + np.array([0.0, 0.0, rise])

    name = "own stall: lay the skewer on your board"
    phases = [
        dict(kind="steps", name=f"{name}: lift it clear", steps=[fs.goto(lift_clear, lambda hh: side)]),
        fs.settle(side, tol=0.006, timeout=1.0),
        *fs.lower_and_release(scene, skewer, side, lambda hh: spot_xyz, 0.004, lambda hh: [skewer, *on], name),
        *fs.withdraw_steps(scene, side),
        fs.wait(1.0, "let it settle"),
        *fs.step_back_home(scene, side),
    ]
    info = dict(item=None, skewer=skewer, sides=[side], pieces=on, spot=spot_xyz.tolist(), moving=[skewer, *on])
    return phases, info


def check(skills) -> tuple[bool, str]:
    """Ok once the skewer has left his hand (the exit's aim: his hands are free for another job)."""
    from cooke.tasks.fruit_skewer import skills as fs

    cur, scene = skills.current, skills.scene
    skewer = cur["info"]["skewer"]
    if skewer in skills.human.attached:
        return False, f"could not lay {skewer} down; it is still in your hand"
    where = "on your board" if scene.inside_xy(skewer, fs.BOARD) else "on the table"
    return True, f"laid {skewer} down {where} (own stall); your hands are free"


def plan_release(skills, now: float) -> tuple[list[dict], dict]:
    """The hold ladder's last step (evaluation/own_stall.HoldLadder): the exit above could not free his hand, so he
    opens it where it is, with no reach to plan; the skewer (and its pieces) drops on what is below. Then the empty
    hand withdraws and he waits for it to settle."""
    from cooke.tasks.fruit_skewer import skills as fs
    from cooke.human import human_skills as sk

    h, scene = skills.human, skills.scene
    held = fs.held_skewer(scene, h)
    if held is None:
        raise sk.SkillError("you hold no skewer")
    skewer, side = held
    on = list(scene.on(skewer))
    for name in (skewer, *on):
        getattr(h, "release_checks", {}).pop(name, None)
    phases = [
        dict(kind="steps", name="own stall: let go where the hand is", steps=[sk.grip(lambda hh: side, 1.0)]),
        *fs.withdraw_steps(scene, side),
        fs.wait(1.0, "let it settle"),
    ]
    info = dict(item=None, skewer=skewer, sides=[side], pieces=on, forced_release=True, moving=[skewer, *on])
    return phases, info
