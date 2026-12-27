# Modified in 2026 by halthinks (ashen-engineX 0.2.9) from Ashen Core 0.1.0rc6:
# added BT.709/FFmpeg-8 encode_mp4() & zero-PNG render_video() H.264/HEVC/ProRes-422 encoders, temporal motion blur, and strict validation.
from pathlib import Path
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

BT709_BASE_VF = (
    "scale=in_range=pc:out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
    "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"
)
BT709_VF = f"{BT709_BASE_VF},format=yuv420p"
BT709_PRORES_VF = f"{BT709_BASE_VF},format=yuv422p10le"

_VALID_X264_PRESETS = frozenset({
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
})
_VALID_NVENC_PRESETS = frozenset({"p1", "p2", "p3", "p4", "p5", "p6", "p7"})
_X264_TO_NVENC_PRESET = {
    "ultrafast": "p1",
    "superfast": "p1",
    "veryfast": "p2",
    "faster": "p2",
    "fast": "p3",
    "medium": "p4",
    "slow": "p5",
    "slower": "p6",
    "veryslow": "p7",
    "placebo": "p7",
}
_CODEC_ALIASES = {
    "h264": "h264",
    "libx264": "h264",
    "h264_nvenc": "h264_nvenc",
    "h264_videotoolbox": "h264_videotoolbox",
    "hevc": "hevc",
    "h265": "hevc",
    "libx265": "hevc",
    "hevc_nvenc": "hevc_nvenc",
    "hevc_videotoolbox": "hevc_videotoolbox",
    "prores": "prores",
    "prores_ks": "prores",
    "prores422": "prores",
    "prores_videotoolbox": "prores_videotoolbox",
}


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


def _render_frame_with_motion_blur(renderer, frame_scene, t0: float, fps: float, subframes: int, shutter: float) -> np.ndarray:
    if subframes == 1:
        scene, camera = frame_scene(t0)
        return renderer.render(scene, camera)
    accum = None
    span = shutter / fps
    for s in range(subframes):
        ts = t0 + span * ((s + 0.5) / subframes)
        scene, camera = frame_scene(ts)
        sample_lin = _srgb_to_linear(renderer.render(scene, camera))
        accum = sample_lin if accum is None else (accum + sample_lin)
    return _linear_to_srgb_u8(accum * (1.0 / subframes))


def _resolve_codec_and_preset(codec, crf, preset):
    if not isinstance(codec, str) or codec.strip().lower() not in _CODEC_ALIASES:
        raise ValueError(f"codec must be one of {sorted(_CODEC_ALIASES)}")
    canonical_codec = _CODEC_ALIASES[codec.strip().lower()]
    if not _is_strict_int(crf) or not (0 <= crf <= 51):
        raise ValueError("crf must be an integer between 0 and 51")
    if canonical_codec in ("h264", "hevc"):
        if preset not in _VALID_X264_PRESETS:
            raise ValueError(f"preset for {canonical_codec} must be one of {sorted(_VALID_X264_PRESETS)}")
        resolved_preset = str(preset)
    elif canonical_codec in ("h264_nvenc", "hevc_nvenc"):
        if preset in _VALID_NVENC_PRESETS:
            resolved_preset = str(preset)
        elif preset in _X264_TO_NVENC_PRESET:
            resolved_preset = _X264_TO_NVENC_PRESET[preset]
        else:
            raise ValueError(
                f"preset for {canonical_codec} must be one of {sorted(_VALID_NVENC_PRESETS | _VALID_X264_PRESETS)}"
            )
    else:
        if preset not in (_VALID_X264_PRESETS | _VALID_NVENC_PRESETS):
            raise ValueError(f"preset must be one of {sorted(_VALID_X264_PRESETS)}")
        resolved_preset = str(preset)
    return canonical_codec, resolved_preset


def _validate_dimensions_for_codec(w: int, h: int, canonical_codec: str) -> None:
    if canonical_codec in ("prores", "prores_videotoolbox"):
        if not _is_strict_int(w) or not _is_strict_int(h) or w <= 0 or h <= 0 or (w % 2) != 0:
            raise ValueError(f"frame width must be positive and even for ProRes 422 yuv422p10le (got {w}x{h})")
    else:
        if not _is_strict_int(w) or not _is_strict_int(h) or w <= 0 or h <= 0 or (w % 2) != 0 or (h % 2) != 0:
            raise ValueError(f"frame dimensions must be positive and even for yuv420p (got {w}x{h})")


def _resolve_ffmpeg(ffmpeg_bin) -> str:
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
    return exe


def _codec_output_args(canonical_codec: str, resolved_preset: str, crf: int, dest_abs: Path) -> list[str]:
    color_tags = [
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ]
    if canonical_codec == "prores":
        return [
            "-an",
            "-vf", BT709_PRORES_VF,
            "-c:v", "prores_ks",
            "-profile:v", "2",
            "-vendor", "apl0",
            *color_tags,
            "-f", "mov",
            str(dest_abs),
        ]
    if canonical_codec == "prores_videotoolbox":
        return [
            "-an",
            "-vf", BT709_PRORES_VF,
            "-c:v", "prores_videotoolbox",
            "-profile:v", "2",
            "-allow_sw", "1",
            "-vendor", "apl0",
            *color_tags,
            "-f", "mov",
            str(dest_abs),
        ]
    if canonical_codec == "hevc_videotoolbox":
        vt_q = max(1, min(100, int(round(100.0 - crf * 1.6))))
        return [
            "-an",
            "-vf", BT709_VF,
            "-c:v", "hevc_videotoolbox",
            "-allow_sw", "1",
            "-q:v", str(vt_q),
            "-tag:v", "hvc1",
            *color_tags,
            "-movflags", "+faststart",
            str(dest_abs),
        ]
    if canonical_codec == "h264_videotoolbox":
        vt_q = max(1, min(100, int(round(100.0 - crf * 1.6))))
        return [
            "-an",
            "-vf", BT709_VF,
            "-c:v", "h264_videotoolbox",
            "-profile:v", "high",
            "-allow_sw", "1",
            "-q:v", str(vt_q),
            *color_tags,
            "-movflags", "+faststart",
            str(dest_abs),
        ]
    if canonical_codec == "hevc":
        return [
            "-an",
            "-vf", BT709_VF,
            "-c:v", "libx265",
            "-preset", resolved_preset,
            "-crf", str(crf),
            "-x265-params", "log-level=error:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited",
            "-tag:v", "hvc1",
            *color_tags,
            "-movflags", "+faststart",
            str(dest_abs),
        ]
    if canonical_codec == "hevc_nvenc":
        return [
            "-an",
            "-vf", BT709_VF,
            "-c:v", "hevc_nvenc",
            "-preset", resolved_preset,
            "-rc", "vbr",
            "-cq", str(crf),
            "-tag:v", "hvc1",
            *color_tags,
            "-movflags", "+faststart",
            str(dest_abs),
        ]
    if canonical_codec == "h264_nvenc":
        return [
            "-an",
            "-vf", BT709_VF,
            "-c:v", "h264_nvenc",
            "-profile:v", "high",
            "-preset", resolved_preset,
            "-rc", "vbr",
            "-cq", str(crf),
            *color_tags,
            "-movflags", "+faststart",
            str(dest_abs),
        ]
    return [
        "-an",
        "-vf", BT709_VF,
        "-c:v", "libx264",
        "-profile:v", "high",
        "-preset", resolved_preset,
        "-crf", str(crf),
        *color_tags,
        "-movflags", "+faststart",
        str(dest_abs),
    ]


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
        frame_rgb = _render_frame_with_motion_blur(renderer, frame_scene, i / fps, fps, subframes, shutter)
        save_png(path, frame_rgb)
    return paths


def render_video(
    renderer,
    frame_scene,
    output_path,
    count,
    fps=24,
    start=0,
    *,
    subframes=1,
    shutter=0.5,
    codec="h264",
    crf=17,
    preset="medium",
    ffmpeg_bin=None,
    overwrite=False,
):
    """Stream rendered RGB frames directly into a BT.709 H.264/HEVC (.mp4) or 10-bit ProRes 422 (.mov) file without intermediate PNGs."""
    if not _is_strict_int(count) or count < 1 or not _is_strict_int(start) or start < 0 or not _is_strict_real(fps) or fps <= 0:
        raise ValueError("count and fps must be positive and start a nonnegative integer")
    if not _is_strict_int(subframes) or not 1 <= subframes <= 128:
        raise ValueError("subframes must be an integer in [1, 128]")
    if not _is_strict_real(shutter) or not 0.0 < shutter <= 1.0:
        raise ValueError("shutter must be finite and in (0, 1]")
    canonical_codec, resolved_preset = _resolve_codec_and_preset(codec, crf, preset)
    if getattr(renderer, "_closed", False):
        raise RuntimeError("Renderer is closed")
    w = getattr(renderer, "width", None)
    h = getattr(renderer, "height", None)
    _validate_dimensions_for_codec(w, h, canonical_codec)

    dest = Path(output_path)
    dest_abs = dest.resolve()
    expected_suffix = ".mov" if canonical_codec in ("prores", "prores_videotoolbox") else ".mp4"
    if dest_abs.suffix.lower() != expected_suffix:
        raise ValueError(f"output_path must have a {expected_suffix} suffix for codec={canonical_codec!r}")
    existed_before = dest_abs.exists()
    if existed_before and not overwrite:
        raise FileExistsError(f"output video already exists: {dest}")

    if (
        getattr(renderer, "backend", None) == "metal"
        and subframes == 1
        and ffmpeg_bin is None
        and canonical_codec in ("h264_videotoolbox", "hevc_videotoolbox", "prores_videotoolbox")
        and hasattr(getattr(renderer, "ctx", None), "open_video_writer")
        and hasattr(renderer, "_render_to_resolved")
        and os.environ.get("ASHEN_METAL_VIDEO_PIPE", "").strip().lower() != "ffmpeg"
    ):
        dest_abs.parent.mkdir(parents=True, exist_ok=True)
        writer = renderer.ctx.open_video_writer(dest_abs, canonical_codec, w, h, float(fps), int(crf))
        try:
            for idx, frame_num in enumerate(range(start, start + count)):
                scene, camera = frame_scene(frame_num / fps)
                renderer._render_to_resolved(scene, camera)
                writer.append_fbo(renderer.resolved, idx)
            writer.close(abort=False)
        except BaseException:
            writer.close(abort=True)
            if not existed_before:
                dest_abs.unlink(missing_ok=True)
            raise
        return dest

    exe = _resolve_ffmpeg(ffmpeg_bin)
    dest_abs.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        "-hide_banner",
        "-loglevel", "error",
        "-y" if overwrite else "-n",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-framerate", f"{fps:g}",
        "-i", "pipe:0",
        *_codec_output_args(canonical_codec, resolved_preset, crf, dest_abs),
    ]

    succeeded = False
    with tempfile.TemporaryFile(mode="w+b") as err_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_file)
        assert proc.stdin is not None
        pipe_failed = False
        try:
            for i in range(start, start + count):
                frame_rgb = _render_frame_with_motion_blur(renderer, frame_scene, i / fps, fps, subframes, shutter)
                raw = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
                if raw.shape != (h, w, 3):
                    raise ValueError(f"renderer returned unexpected frame shape {raw.shape}; expected ({h}, {w}, 3)")
                try:
                    proc.stdin.write(raw.tobytes())
                except BrokenPipeError:
                    pipe_failed = True
                    break
        except BaseException:
            proc.kill()
            raise
        finally:
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            rc = proc.wait()
            if not succeeded and (pipe_failed or rc != 0) and not existed_before:
                dest_abs.unlink(missing_ok=True)
        if pipe_failed or rc != 0:
            err_file.seek(0)
            detail = err_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {detail}")
        succeeded = True
    return dest


def encode_mp4(
    directory,
    output_path,
    fps=24,
    start=0,
    count=None,
    *,
    codec="h264",
    crf=17,
    preset="medium",
    ffmpeg_bin=None,
    overwrite=False,
):
    """Encode a rendered frame_%06d.png sequence into a BT.709-tagged H.264/HEVC (.mp4) or 10-bit ProRes 422 (.mov) video via ffmpeg."""
    if not _is_strict_real(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not _is_strict_int(start) or start < 0:
        raise ValueError("start must be a non-negative integer")
    if count is not None and (not _is_strict_int(count) or count < 1):
        raise ValueError("count must be a positive integer")
    canonical_codec, resolved_preset = _resolve_codec_and_preset(codec, crf, preset)

    folder_abs = Path(directory).resolve()
    if not folder_abs.is_dir():
        raise FileNotFoundError(f"frame directory does not exist: {folder_abs}")
    first_frame = folder_abs / f"frame_{start:06d}.png"
    if not first_frame.is_file():
        raise FileNotFoundError(f"starting frame does not exist: {first_frame}")
    with Image.open(first_frame) as im:
        w, h = im.size
        _validate_dimensions_for_codec(w, h, canonical_codec)

    dest = Path(output_path)
    dest_abs = dest.resolve()
    expected_suffix = ".mov" if canonical_codec in ("prores", "prores_videotoolbox") else ".mp4"
    if dest_abs.suffix.lower() != expected_suffix:
        raise ValueError(f"output_path must have a {expected_suffix} suffix for codec={canonical_codec!r}")
    if dest_abs.exists() and not overwrite:
        raise FileExistsError(f"output video already exists: {dest}")

    exe = _resolve_ffmpeg(ffmpeg_bin)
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
    cmd.extend(_codec_output_args(canonical_codec, resolved_preset, crf, dest_abs))

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return dest
