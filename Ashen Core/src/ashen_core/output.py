# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added BT.709/FFmpeg-8 encode_mp4() H.264 encoder and linear-light temporal motion-blur subframes.
from pathlib import Path
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

BT709_VF = (
    "scale=in_range=pc:out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
    "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,"
    "format=yuv420p"
)


def _srgb_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    c = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    return np.where(c <= 0.04045, c * (1.0 / 12.92), ((c + 0.055) * (1.0 / 1.055)) ** 2.4)


def _linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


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


def render_sequence(renderer, frame_scene, directory, count, fps=24, start=0, *, subframes=1, shutter=0.5):
    if not isinstance(count, int) or count < 1 or not isinstance(start, int) or start < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("count and fps must be positive and start a nonnegative integer")
    if isinstance(subframes, bool) or not isinstance(subframes, int) or not 1 <= subframes <= 128:
        raise ValueError("subframes must be an integer in [1, 128]")
    if not math.isfinite(shutter) or not 0.0 < shutter <= 1.0:
        raise ValueError("shutter must be finite and in (0, 1]")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"frame_{i:06d}.png" for i in range(start, start + count)]
    if any(p.exists() for p in paths):
        raise FileExistsError("sequence overlaps existing frames; choose another directory or range")
    for i, path in enumerate(paths, start):
        t0 = i / fps
        if subframes == 1:
            scene, camera = frame_scene(t0)
            save_png(path, renderer.render(scene, camera))
        else:
            accum = None
            span = shutter / fps
            for s in range(subframes):
                ts = t0 + span * ((s + 0.5) / subframes)
                scene, camera = frame_scene(ts)
                sample_lin = _srgb_to_linear(renderer.render(scene, camera))
                accum = sample_lin if accum is None else (accum + sample_lin)
            save_png(path, _linear_to_srgb_u8(accum * (1.0 / subframes)))
    return paths


def encode_mp4(directory, output_path, fps=24, start=0, count=None, *, crf=17, preset="medium", ffmpeg_bin=None, overwrite=False):
    """Encode a rendered frame_%06d.png sequence into a BT.709-tagged H.264 MP4 via ffmpeg."""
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
        "-vf", BT709_VF,
        "-c:v", "libx264",
        "-profile:v", "high",
        "-preset", str(preset),
        "-crf", str(crf),
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        "-movflags", "+faststart",
        str(dest),
    ])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stdout.strip()}")
    return dest
