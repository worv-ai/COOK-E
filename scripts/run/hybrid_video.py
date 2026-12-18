from __future__ import annotations

from pathlib import Path
import subprocess
import numpy as np


FPS = 10


class Video:
    def __init__(self, path: Path, size):
        self.path, self.size = path, size
        self.pipe = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)],
            stdin=subprocess.PIPE,
        )  # fmt: skip

    def write(self, frame):
        self.pipe.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.pipe.stdin.close()
        self.pipe.wait()


def _jpeg(rgb, path: Path):
    from PIL import Image

    Image.fromarray(rgb).save(path, quality=88)
