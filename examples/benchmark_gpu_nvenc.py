#!/usr/bin/env python3
"""Reproducible Headless Linux OpenGL 3.3 EGL + Zero-PNG NVENC / ProRes 422 Benchmark Suite.

Benchmarks both:
  1) `ashen_core.Renderer` + `render_video()` zero-PNG streaming on a textured glTF 2.0 PBR studio scene
     (with GGX PBR, shadow mapping, planar reflection, `occlusionTexture`, `MASK`, and `BLEND` glass), and
  2) `examples/nvenc_8k_stream.py` GPU-instanced HDR corridor streaming
across 1080p (1920x1080), 4K UHD (3840x2160), and 8K UHD (7680x4320), verifying BT.709 / hvc1 / ProRes stream tags.

Usage:
  ASHEN_GL_BACKEND=egl python3 examples/benchmark_gpu_nvenc.py --frames 48 --json benchmark_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

from ashen_core import Camera, Renderer, render_video  # noqa: E402
from glb_prores_studio import build_scene_from_glb, write_demo_textured_glb  # noqa: E402

RESOLUTIONS = {
    "1080p": (1920, 1080),
    "4k": (3840, 2160),
    "8k": (7680, 4320),
}


def _probe_stream(ffmpeg_exe: str, path: Path) -> str:
    return subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    ).stdout


def _available_encoders(ffmpeg_exe: str) -> set[str]:
    out = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    ).stdout
    found = set()
    for enc in ("hevc_nvenc", "h264_nvenc", "libx265", "libx264", "prores_ks"):
        if enc in out:
            found.add(enc)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark headless Linux EGL + zero-PNG 1080p/4K/8K NVENC & ProRes 422 streaming")
    ap.add_argument("--resolutions", nargs="+", default=["1080p", "4k", "8k"], choices=tuple(RESOLUTIONS))
    ap.add_argument("--frames", type=int, default=48, help="Frames per 1080p/4K run (8K uses max(24, frames // 2) unless --frames-8k is set)")
    ap.add_argument("--frames-8k", type=int, default=None, help="Explicit frame count for 8K UHD runs")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--samples", type=int, default=1, choices=(1, 2, 4))
    ap.add_argument("--shadow-size", type=int, default=2048)
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    if args.frames < 1 or args.fps < 1:
        ap.error("--frames and --fps must be positive integers")

    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg not found on PATH")
    encoders = _available_encoders(ffmpeg_exe)
    has_hevc_nvenc = "hevc_nvenc" in encoders
    has_h264_nvenc = "h264_nvenc" in encoders
    has_prores = "prores_ks" in encoders

    results = []
    with tempfile.TemporaryDirectory(prefix="ashen_gpu_bench_") as tmp_str:
        tmp = Path(tmp_str)
        glb_path = write_demo_textured_glb(tmp / "bench_chronometer.glb")
        scene, _ = build_scene_from_glb(glb_path)

        with Renderer(144, 96, shadow_size=256, samples=1) as probe_r:
            dev_info = dict(probe_r.device)
            backend_used = probe_r.backend

        print(f"==> GPU Device: {dev_info['GL_RENDERER']} ({dev_info['GL_VERSION']}) via {backend_used}")
        print(f"==> Detected FFmpeg encoders: {sorted(encoders)}")

        for res_key in args.resolutions:
            w, h = RESOLUTIONS[res_key]
            n_frames = (args.frames_8k or max(24, args.frames // 2)) if res_key == "8k" else args.frames
            duration = n_frames / args.fps

            # Choose codecs valid for resolution (H.264 spec caps macroblocks at 4096x4096; 8K uses HEVC / ProRes)
            suite_codecs = []
            if has_hevc_nvenc:
                suite_codecs.append("hevc_nvenc")
            elif "libx265" in encoders:
                suite_codecs.append("hevc")
            if res_key != "8k":
                if has_h264_nvenc:
                    suite_codecs.append("h264_nvenc")
                else:
                    suite_codecs.append("h264")
            if has_prores and res_key in ("1080p", "4k"):
                suite_codecs.append("prores")

            with Renderer(w, h, shadow_size=args.shadow_size, samples=args.samples) as renderer:
                def frame_fn(t: float):
                    u = t / max(duration, 1e-3)
                    scene.surface_time = t
                    cam = Camera.orbit((0.0, 0.0, 0.62), radius=4.1, azimuth=-135.0 + 90.0 * u, elevation=21.0, fov=35.0, roll=6.0 * u)
                    return scene, cam

                # Warmup 2 frames (shader JIT, FBO allocation, texture mipmaps)
                for wf in range(2):
                    s_w, c_w = frame_fn(wf / args.fps)
                    renderer.render(s_w, c_w)

                for codec in suite_codecs:
                    ext = ".mov" if codec == "prores" else ".mp4"
                    out_file = tmp / f"pbr_glb_{res_key}_{codec}{ext}"
                    t0 = time.perf_counter()
                    render_video(
                        renderer,
                        frame_fn,
                        out_file,
                        n_frames,
                        fps=args.fps,
                        subframes=1,
                        codec=codec,
                        crf=18,
                        preset="p4" if "nvenc" in codec else "fast",
                        overwrite=True,
                    )
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    fps_meas = n_frames / elapsed
                    mp_s = (w * h * fps_meas) / 1e6
                    size_bytes = out_file.stat().st_size
                    mbps = (size_bytes * 8.0) / (duration * 1e6)
                    probe_txt = _probe_stream(ffmpeg_exe, out_file).lower()
                    bt709_ok = "bt709" in probe_txt
                    tag_ok = ("yuv422p10le" in probe_txt) if codec == "prores" else (("hvc1" in probe_txt) if "hevc" in codec else True)
                    row = {
                        "workload": "ashen_core_textured_glb_pbr",
                        "resolution": f"{w}x{h}",
                        "label": res_key,
                        "codec": codec,
                        "frames": n_frames,
                        "elapsed_s": round(elapsed, 3),
                        "fps": round(fps_meas, 2),
                        "megapixels_per_s": round(mp_s, 2),
                        "size_mib": round(size_bytes / (1024 * 1024), 3),
                        "bitrate_mbps": round(mbps, 2),
                        "bt709_verified": bt709_ok,
                        "profile_verified": tag_ok,
                    }
                    results.append(row)
                    print(
                        f"  [PBR GLB {res_key.upper():>5} | {codec:<10}] {fps_meas:6.2f} fps | {mp_s:6.2f} MP/s | "
                        f"{row['size_mib']:6.2f} MiB ({mbps:5.2f} Mbps) | bt709={bt709_ok} tag={tag_ok}"
                    )
                    out_file.unlink(missing_ok=True)

            # Also benchmark examples/nvenc_8k_stream.py instanced HDR corridor at 4K & 8K
            if res_key in ("4k", "8k"):
                stream_codec = "hevc_nvenc" if has_hevc_nvenc else ("libx265" if "libx265" in encoders else "libx264")
                if res_key == "8k" and stream_codec == "libx264":
                    continue
                out_corridor = tmp / f"corridor_{res_key}_{stream_codec}.mp4"
                t0 = time.perf_counter()
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "examples/nvenc_8k_stream.py"),
                        "--width", str(w),
                        "--height", str(h),
                        "--fps", str(args.fps),
                        "--duration", f"{duration:.6f}",
                        "--codec", stream_codec,
                        "--bitrate", "90M" if res_key == "8k" else "35M",
                        "--out", str(out_corridor),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=True,
                )
                elapsed = max(time.perf_counter() - t0, 1e-6)
                fps_meas = n_frames / elapsed
                mp_s = (w * h * fps_meas) / 1e6
                size_bytes = out_corridor.stat().st_size
                mbps = (size_bytes * 8.0) / (duration * 1e6)
                probe_txt = _probe_stream(ffmpeg_exe, out_corridor).lower()
                row = {
                    "workload": "nvenc_8k_stream_instanced_hdr",
                    "resolution": f"{w}x{h}",
                    "label": res_key,
                    "codec": stream_codec,
                    "frames": n_frames,
                    "elapsed_s": round(elapsed, 3),
                    "fps": round(fps_meas, 2),
                    "megapixels_per_s": round(mp_s, 2),
                    "size_mib": round(size_bytes / (1024 * 1024), 3),
                    "bitrate_mbps": round(mbps, 2),
                    "bt709_verified": "bt709" in probe_txt,
                    "profile_verified": ("hvc1" in probe_txt) if "hevc" in stream_codec or "265" in stream_codec else True,
                }
                results.append(row)
                print(
                    f"  [HDR 8K  {res_key.upper():>5} | {stream_codec:<10}] {fps_meas:6.2f} fps | {mp_s:6.2f} MP/s | "
                    f"{row['size_mib']:6.2f} MiB ({mbps:5.2f} Mbps) | bt709={row['bt709_verified']} tag={row['profile_verified']}"
                )
                out_corridor.unlink(missing_ok=True)

    payload = {"device": dev_info, "backend": backend_used, "results": results}
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"==> Saved JSON benchmark report -> {args.json}")


if __name__ == "__main__":
    main()
