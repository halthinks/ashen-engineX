# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added BT.709/FFmpeg-8 encode_mp4() H.264 encoder, linear-light temporal motion-blur subframes, and strict parameter validation.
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

_VALID_X264_PRESETS = frozenset({
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
})


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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
        raise ValueError("save_png requires a .png path")
    data = np.asarray(rgb)
    if data.dtype != np.uint8 or data.ndim != 3 or data.shape[2] != 3 or 0 in data.shape:
        raise ValueError("save_png expects a nonempty H×W×3 uint8 array")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=dest.stem + ".", suffix=".png", dir=dest.parent)
    os.close(fd)
    try:
        Image.fromarray(data, "RGB").save(name, format="PNG")
        os.replace(name, dest)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def render_sequence(renderer, frame_scene, directory, count, fps=24, start=0, *, subframes=1, shutter=0.5):
    if not _is_strict_int(count) or count < 1 or not _is_strict_int(start) or start < 0 or not _is_strict_real(fps) or fps <= 0:
        raise ValueError("count and fps must be positive and start a nonnegative integer")
    if not _is_strict_int(subframes) or not 1 <= subframes <= 128:
        raise ValueError("subframes must be an integer in [1, 128]")
    if not _is_strict_real(shutter) or not 0.0 < shutter <= 1.0:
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
    if not _is_strict_real(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not _is_strict_int(start) or start < 0:
        raise ValueError("start must be a non-negative integer")
    if count is not None and (not _is_strict_int(count) or count < 1):
        raise ValueError("count must be a positive integer")
    if not _is_strict_int(crf) or not (0 <= crf <= 51):
        raise ValueError("crf must be an integer between 0 and 51")
    if preset not in _VALID_X264_PRESETS:
        raise ValueError(f"preset must be one of {sorted(_VALID_X264_PRESETS)}")
    folder_abs = Path(directory).resolve()
    if not folder_abs.is_dir():
        raise FileNotFoundError(f"frame directory does not exist: {folder_abs}")
    first_frame = folder_abs / f"frame_{start:06d}.png"
    if not first_frame.is_file():
        raise FileNotFoundError(f"starting frame does not exist: {first_frame}")
    with Image.open(first_frame) as im:
        w, h = im.size
        if w <= 0 or h <= 0 or (w % 2) != 0 or (h % 2) != 0:
            raise ValueError(f"frame dimensions must be positive and even for yuv420p (got {w}x{h})")
    dest = Path(output_path)
    dest_abs = dest.resolve()
    if dest_abs.suffix.lower() != ".mp4":
        raise ValueError("output_path must have a .mp4 suffix")
    if dest_abs.exists() and not overwrite:
        raise FileExistsError(f"output MP4 already exists: {dest}")

    raw_exe = ffmpeg_bin or os.environ.get("ASHEN_FFMPEG") or "ffmpeg"
    p_exe = Path(raw_exe)
    if p_exe.parent != Path(".") or p_exe.is_absolute():
        exe = str(p_exe) if (p_exe.is_file() and os.access(p_exe, os.X_OK)) else None
    else:
        exe = shutil.which(str(raw_exe))
    if not exe:
        raise RuntimeError(
            "ffmpeg executable not found; install ffmpeg (e.g. `apt-get install -y ffmpeg`) or set ASHEN_FFMPEG"
        )

    dest_abs.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(folder_abs / "frame_%06d.png")
    cmd = [
        exe,
        "-hide_banner",
        "-loglevel", "error",
        "-y" if overwrite else "-n",
        "-framerate", f"{fps:g}",
        "-start_number", str(start),
        "-i", pattern,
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
        str(dest_abs),
    ])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return dest
