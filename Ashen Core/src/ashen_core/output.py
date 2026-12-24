# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added encode_mp4() FFmpeg H.264 MP4 sequence encoder.
from pathlib import Path
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image


def save_png(path, rgb):
    dest = Path(path)
    if dest.suffix.lower() != ".png":
        raise ValueError("output must have a .png suffix")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("save_png requires H×W×3 uint8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".tmp") as tmp:
        name = tmp.name
    try:
        Image.fromarray(rgb).save(name, format="PNG")
        os.replace(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)


def render_sequence(renderer, frame_scene, directory, count, fps=24, start=0):
    if not isinstance(count, int) or count < 1 or not isinstance(start, int) or start < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("count and fps must be positive and start a nonnegative integer")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"frame_{i:06d}.png" for i in range(start, start + count)]
    if any(p.exists() for p in paths):
        raise FileExistsError("sequence overlaps existing frames; choose another directory or range")
    for i, path in enumerate(paths, start):
        scene, camera = frame_scene(i / fps)
        save_png(path, renderer.render(scene, camera))
    return paths


def encode_mp4(directory, output_path, fps=24, start=0, count=None, *, crf=17, preset="medium", ffmpeg_bin=None, overwrite=False):
    """Encode a rendered frame_%06d.png sequence into a web-ready H.264 MP4 via ffmpeg."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not isinstance(start, int) or start < 0:
        raise ValueError("start must be a non-negative integer")
    if count is not None and (not isinstance(count, int) or count < 1):
        raise ValueError("count must be a positive integer")
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"frame directory does not exist: {folder}")
    dest = Path(output_path)
    if dest.suffix.lower() != ".mp4":
        raise ValueError("output_path must have a .mp4 suffix")
    if dest.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {dest}")
    encoder = ffmpeg_bin or os.environ.get("ASHEN_FFMPEG") or shutil.which("ffmpeg")
    if not encoder:
        raise RuntimeError("ffmpeg not found on PATH; install ffmpeg or set ASHEN_FFMPEG")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(encoder),
        "-y" if overwrite else "-n",
        "-framerate", str(fps),
        "-start_number", str(start),
        "-i", str(folder / "frame_%06d.png"),
    ]
    if count is not None:
        cmd.extend(["-frames:v", str(count)])
    cmd.extend([
        "-an",
        "-c:v", "libx264",
        "-preset", str(preset),
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(dest),
    ])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stdout.strip()}")
    return dest
