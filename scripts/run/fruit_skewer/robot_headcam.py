"""Robot head camera video of a recorded fruit run (cam_head, 640 x 480, as the robot receives it), continuous sim time.

The head-cam video of the fruit v5c dashboard runs: it renders from the run's recorded states
(replay_grid.StateFrames), no physics and no model calls, at --speed x real time, with one overlay line
"robot head camera   sim MM:SS.s   4x   <tag>". No dialogue pauses (unlike the rollout video).

    python scripts/run/fruit_skewer/robot_headcam.py RUN/seed-N OUT.mp4 [--speed 4] [--fps 24] [--tag "latency-free · comm on"]

Normally called by scripts/run/hrc_videos.sh, which sets the tag from the run's settings.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["REPLAY_ROBOT_CAMS"] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import replay_grid as rg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="episode folder (RUN/seed-N) with states/manifest.json")
    ap.add_argument("out", type=Path)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--end", type=float, default=None, help="stop at this sim second")
    ap.add_argument("--tag", default="", help="the run setting shown in the overlay, e.g. latency-aware · comm on")
    a = ap.parse_args()

    font = rg.font(18)
    video = dict(preset="slow", crf=30, height=480)
    count = 0
    with rg.StateFrames(a.folder, presentation=True, camera_size=640, skinned=False) as scene:
        with rg.video_writer(a.out, 640, 480, a.fps, video=video) as stream:
            while True:
                t = count * a.speed / a.fps
                if t > scene.duration + 1e-9 or (a.end is not None and t >= a.end):
                    break
                scene.advance(t)
                data = scene.view.sync(scene.data)
                scene.robot_renderer.update_scene(data, camera="cam_head", scene_option=scene.option)
                img = Image.fromarray(scene.robot_renderer.render())
                d = ImageDraw.Draw(img)
                label = f"robot head camera   sim {int(t // 60):02d}:{t % 60:04.1f}   {a.speed:g}x" + (f"   {a.tag}" if a.tag else "")
                lines = [label] if d.textlength(label, font=font) <= 616 else [label.removesuffix(f"   {a.tag}"), a.tag]
                for i, line in enumerate(lines):
                    d.rectangle((8, 8 + 28 * i, 16 + d.textlength(line, font=font), 34 + 28 * i), fill=(0, 0, 0))
                    d.text((12, 10 + 28 * i), line, fill=(255, 255, 255), font=font)
                stream.write(np.asarray(img).tobytes())
                count += 1
    print(f"{a.out}: {count} frames, sim {scene.duration:.1f} s")


if __name__ == "__main__":
    main()
