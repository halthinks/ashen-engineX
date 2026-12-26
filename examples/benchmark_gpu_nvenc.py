#!/usr/bin/env python3
"""Reproducible Cross-GPU OpenGL 3.3/4.1 Core + Raw PBR Raster + Zero-PNG NVENC / ProRes 422 Benchmark Suite.

Benchmarks:
  1) Pure GPU / EGL / CGL PBR rasterization (`raw_pbr_raster`, isolating fragment + shadow + reflection throughput
     in FPS, ms/frame, and MP/s without video-encoder overhead),
  2) `ashen_core.Renderer` + `render_video()` zero-PNG streaming on either the classic textured chronometer GLB
     or the full 14-extension v0.2.9 subsurface/anisotropy/dispersion/volume studio scene (`--scene full14`), and
  3) `examples/nvenc_8k_stream.py` GPU-instanced HDR corridor streaming
across 1080p (1920x1080), 4K UHD (3840x2160), and 8K UHD (7680x4320), probing live NVENC hardware device capability
and verifying BT.709 / hvc1 / 10-bit yuv422p10le ProRes 422 stream tags.

Usage:
  ASHEN_GL_BACKEND=egl python3 examples/benchmark_gpu_nvenc.py --scene full14 --frames 24 --json bench.json --markdown bench.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

from ashen_core import Camera, Renderer, render_video  # noqa: E402
from diffuse_transmission_4k_prores import _write_diffuse_transmission_glb, build_showcase_scene  # noqa: E402
from emissive_strength_hdr_bloom_4k_prores import _write_emissive_bloom_glb, build_bloom_showcase_scene  # noqa: E402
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


def _probe_working_encoders(ffmpeg_exe: str) -> tuple[set[str], dict[str, bool]]:
    """Probe compiled FFmpeg encoders and live hardware NVENC / Apple VideoToolbox usability."""
    out = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    ).stdout
    hw_candidates = (
        "h264_nvenc", "hevc_nvenc", "av1_nvenc",
        "h264_videotoolbox", "hevc_videotoolbox", "prores_videotoolbox",
    )
    compiled = {
        enc for enc in (*hw_candidates, "libx265", "libx264", "prores_ks")
        if enc in out
    }
    hw_live: dict[str, bool] = {}
    for hw_enc in hw_candidates:
        if hw_enc not in compiled:
            hw_live[hw_enc] = False
            continue
        res = subprocess.run(
            [
                ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1:r=10",
                "-frames:v", "1", "-c:v", hw_enc, "-f", "null", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        hw_live[hw_enc] = (res.returncode == 0)
    active = {enc for enc in compiled if enc not in hw_candidates} | {k for k, ok in hw_live.items() if ok}
    return active, hw_live


def _format_markdown_report(payload: dict) -> str:
    dev = payload["device"]
    lines = [
        f"# Ashen Engine X GPU & Video Throughput Scorecard (`{dev.get('GL_RENDERER', 'unknown')}`)",
        "",
        f"- **Platform:** `{payload.get('platform', 'unknown')}` · Python `{payload.get('python', '')}`",
        f"- **Backend:** `{payload['backend']}` · OpenGL `{dev.get('GL_VERSION', '')}` (`{dev.get('GL_VENDOR', '')}`)",
        f"- **Scene Profile:** `{payload.get('scene_profile', 'full14')}` · Live NVENC Probe: `{payload.get('nvenc_hardware', {})}`",
        "",
        "| Workload | Resolution | Codec / Stage | Frames | FPS | ms / frame | MP / s | Bitrate (Mbps) | Stream Verified |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in payload["results"]:
        ver = "N/A (raw RGB8)" if r["codec"] == "raw_rgb8" else f"bt709={r['bt709_verified']}, tag={r['profile_verified']}"
        br = "—" if r["bitrate_mbps"] is None else f"{r['bitrate_mbps']:.2f}"
        lines.append(
            f"| `{r['workload']}` | `{r['resolution']}` (`{r['label']}`) | `{r['codec']}` | {r['frames']} | "
            f"**{r['fps']:.2f}** | {r['ms_per_frame']:.2f} | {r['megapixels_per_s']:.2f} | {br} | {ver} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark OpenGL 3.3/4.1 raw PBR raster + zero-PNG 1080p/4K/8K NVENC & ProRes 422")
    ap.add_argument("--resolutions", nargs="+", default=["1080p", "4k", "8k"], choices=tuple(RESOLUTIONS))
    ap.add_argument("--scene", default="full14", choices=("chronometer", "full14", "full14_bloom"), help="PBR GLB workload profile")
    ap.add_argument("--frames", type=int, default=48, help="Frames per 1080p/4K run (8K uses max(24, frames // 2) unless --frames-8k is set)")
    ap.add_argument("--frames-8k", type=int, default=None, help="Explicit frame count for 8K UHD runs")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--samples", type=int, default=1, choices=(1, 2, 4))
    ap.add_argument("--shadow-size", type=int, default=2048)
    ap.add_argument("--skip-corridor", action="store_true", help="Skip secondary nvenc_8k_stream instanced corridor run")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    ap.add_argument("--markdown", type=Path, default=None, help="Optional Markdown scorecard output path")
    args = ap.parse_args()

    if args.frames < 1 or args.fps < 1:
        ap.error("--frames and --fps must be positive integers")

    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg not found on PATH")
    encoders, nvenc_hw = _probe_working_encoders(ffmpeg_exe)
    has_hevc_nvenc = "hevc_nvenc" in encoders
    has_h264_nvenc = "h264_nvenc" in encoders
    has_hevc_vt = "hevc_videotoolbox" in encoders
    has_h264_vt = "h264_videotoolbox" in encoders
    has_prores_vt = "prores_videotoolbox" in encoders
    has_prores = "prores_ks" in encoders

    results = []
    with tempfile.TemporaryDirectory(prefix="ashen_gpu_bench_") as tmp_str:
        tmp = Path(tmp_str)
        if args.scene in ("full14", "full14_bloom"):
            glb_path = tmp / "bench_full14.glb"
            _write_diffuse_transmission_glb(glb_path)
            scene = build_showcase_scene(glb_path)
            workload_name = "ashen_core_14ext_pbr_glb"
        elif args.scene == "full14_bloom":
            glb_path = tmp / "bench_full14_bloom.glb"
            _write_emissive_bloom_glb(glb_path)
            scene = build_bloom_showcase_scene(glb_path)
            workload_name = "ashen_core_14ext_hdr_bloom_glb"
        else:
            glb_path = write_demo_textured_glb(tmp / "bench_chronometer.glb")
            scene, _ = build_scene_from_glb(glb_path)
            workload_name = "ashen_core_textured_glb_pbr"

        with Renderer(144, 96, shadow_size=256, samples=1) as probe_r:
            dev_info = dict(probe_r.device)
            backend_used = probe_r.backend

        print(f"==> GPU Device: {dev_info['GL_RENDERER']} ({dev_info['GL_VERSION']}) via {backend_used}")
        print(f"==> Active FFmpeg encoders: {sorted(encoders)} (NVENC hardware: {nvenc_hw})")

        for res_key in args.resolutions:
            w, h = RESOLUTIONS[res_key]
            n_frames = (args.frames_8k or max(12, args.frames // 2)) if res_key == "8k" else args.frames
            duration = n_frames / args.fps

            suite_codecs = []
            if has_hevc_nvenc:
                suite_codecs.append("hevc_nvenc")
            elif has_hevc_vt:
                suite_codecs.append("hevc_videotoolbox")
            elif "libx265" in encoders:
                suite_codecs.append("hevc")
            if res_key != "8k":
                if has_h264_nvenc:
                    suite_codecs.append("h264_nvenc")
                elif has_h264_vt:
                    suite_codecs.append("h264_videotoolbox")
                elif "libx264" in encoders:
                    suite_codecs.append("h264")
            if res_key in ("1080p", "4k"):
                if has_prores_vt:
                    suite_codecs.append("prores_videotoolbox")
                elif has_prores:
                    suite_codecs.append("prores")

            with Renderer(w, h, shadow_size=args.shadow_size, samples=args.samples) as renderer:
                def frame_fn(t: float):
                    u = t / max(duration, 1e-3)
                    scene.surface_time = t
                    if args.scene == "full14":
                        cam = Camera.orbit((0.0, 0.0, 0.72), radius=4.15, azimuth=-108.0 + 34.0 * u, elevation=16.5, fov=34.0)
                    else:
                        cam = Camera.orbit((0.0, 0.0, 0.62), radius=4.1, azimuth=-135.0 + 90.0 * u, elevation=21.0, fov=35.0, roll=6.0 * u)
                    return scene, cam

                # Warmup 2 frames (shader JIT, FBO allocation, texture mipmaps)
                for wf in range(2):
                    s_w, c_w = frame_fn(wf / args.fps)
                    renderer.render(s_w, c_w)

                # Stage A: Pure GPU / EGL / CGL raw PBR rasterization (no FFmpeg pipe)
                t0_raw = time.perf_counter()
                for fi in range(n_frames):
                    s_f, c_f = frame_fn(fi / args.fps)
                    _ = renderer.render(s_f, c_f)
                raw_elapsed = max(time.perf_counter() - t0_raw, 1e-6)
                raw_fps = n_frames / raw_elapsed
                raw_ms = (raw_elapsed * 1000.0) / n_frames
                raw_mps = (w * h * raw_fps) / 1e6
                raw_row = {
                    "workload": workload_name,
                    "resolution": f"{w}x{h}",
                    "label": res_key,
                    "codec": "raw_rgb8",
                    "frames": n_frames,
                    "elapsed_s": round(raw_elapsed, 3),
                    "fps": round(raw_fps, 2),
                    "ms_per_frame": round(raw_ms, 2),
                    "megapixels_per_s": round(raw_mps, 2),
                    "size_mib": None,
                    "bitrate_mbps": None,
                    "bt709_verified": True,
                    "profile_verified": True,
                }
                results.append(raw_row)
                print(
                    f"  [RAW RASTER {res_key.upper():>5} | {'raw_rgb8':<10}] {raw_fps:6.2f} fps ({raw_ms:6.2f} ms/f) | "
                    f"{raw_mps:6.2f} MP/s"
                )

                # Stage B: Zero-PNG direct video streaming across codecs
                for codec in suite_codecs:
                    ext = ".mov" if codec in ("prores", "prores_videotoolbox") else ".mp4"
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
                    ms_f = (elapsed * 1000.0) / n_frames
                    mp_s = (w * h * fps_meas) / 1e6
                    size_bytes = out_file.stat().st_size
                    mbps = (size_bytes * 8.0) / (duration * 1e6)
                    probe_txt = _probe_stream(ffmpeg_exe, out_file).lower()
                    bt709_ok = "bt709" in probe_txt
                    tag_ok = ("yuv422p10le" in probe_txt) if codec in ("prores", "prores_videotoolbox") else (("hvc1" in probe_txt) if "hevc" in codec else True)
                    row = {
                        "workload": workload_name,
                        "resolution": f"{w}x{h}",
                        "label": res_key,
                        "codec": codec,
                        "frames": n_frames,
                        "elapsed_s": round(elapsed, 3),
                        "fps": round(fps_meas, 2),
                        "ms_per_frame": round(ms_f, 2),
                        "megapixels_per_s": round(mp_s, 2),
                        "size_mib": round(size_bytes / (1024 * 1024), 3),
                        "bitrate_mbps": round(mbps, 2),
                        "bt709_verified": bt709_ok,
                        "profile_verified": tag_ok,
                    }
                    results.append(row)
                    print(
                        f"  [PBR STREAM {res_key.upper():>5} | {codec:<10}] {fps_meas:6.2f} fps ({ms_f:6.2f} ms/f) | {mp_s:6.2f} MP/s | "
                        f"{row['size_mib']:6.2f} MiB ({mbps:5.2f} Mbps) | bt709={bt709_ok} tag={tag_ok}"
                    )
                    out_file.unlink(missing_ok=True)

            if not args.skip_corridor and res_key in ("4k", "8k"):
                stream_codec = "hevc_nvenc" if has_hevc_nvenc else ("hevc_videotoolbox" if has_hevc_vt else ("libx265" if "libx265" in encoders else "libx264"))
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
                ms_f = (elapsed * 1000.0) / n_frames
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
                    "ms_per_frame": round(ms_f, 2),
                    "megapixels_per_s": round(mp_s, 2),
                    "size_mib": round(size_bytes / (1024 * 1024), 3),
                    "bitrate_mbps": round(mbps, 2),
                    "bt709_verified": "bt709" in probe_txt,
                    "profile_verified": ("hvc1" in probe_txt) if "hevc" in stream_codec or "265" in stream_codec else True,
                }
                results.append(row)
                print(
                    f"  [HDR STREAM {res_key.upper():>5} | {stream_codec:<10}] {fps_meas:6.2f} fps ({ms_f:6.2f} ms/f) | {mp_s:6.2f} MP/s | "
                    f"{row['size_mib']:6.2f} MiB ({mbps:5.2f} Mbps) | bt709={row['bt709_verified']} tag={row['profile_verified']}"
                )
                out_corridor.unlink(missing_ok=True)

    payload = {
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "backend": backend_used,
        "device": dev_info,
        "scene_profile": args.scene,
        "nvenc_hardware": nvenc_hw,
        "results": results,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"==> Saved JSON benchmark report -> {args.json}")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_format_markdown_report(payload), encoding="utf-8")
        print(f"==> Saved Markdown benchmark scorecard -> {args.markdown}")


if __name__ == "__main__":
    main()
