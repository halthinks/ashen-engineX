# Ashen Engine on Linux (Headless GPUs, Cloud VMs & Colab)

Ashen Core runs natively on headless Linux servers, **Google Colab GPUs** (T4, L4, A100, H100), and headless cloud/workstation Linux machines without X11 or a display server.

## Quick start (Ubuntu / Debian / Google Colab / Cloud GPU VMs)

```bash
git clone https://github.com/halthinks/ashen-engineX.git
cd ashen-engineX
bash scripts/setup_linux.sh
```

> **Colab NVIDIA EGL note:** `scripts/setup_linux.sh` automatically detects `libEGL_nvidia.so.0` (e.g. under `/usr/lib64-nvidia/`) and registers `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` so `libglvnd` uses hardware NVIDIA EGL rather than falling back to CPU `llvmpipe`.

Or install manually:

```bash
# Headless EGL + OpenGL 3.3 runtime + ffmpeg (Debian/Ubuntu)
sudo apt-get update && sudo apt-get install -y libegl1 libgl1 libgles2 libgl1-mesa-dri ffmpeg

# Install Ashen Core (Python >= 3.10)
pip install -e "./Ashen Core"

# Verify GPU / EGL OpenGL 3.3 context & shadow readback
ashen doctor
```

## Headless OpenGL backend selection

On Linux, `ashen_core.Renderer` automatically selects the best standalone OpenGL 3.3 backend:

1. **EGL (`egl`)** — tried first. Works headlessly on NVIDIA GPUs (Google Colab T4/L4/A100/H100, RTX PRO 6000 Blackwell, CUDA servers) and Mesa EGL (`llvmpipe`) on CPU-only Linux VMs without `DISPLAY`.
2. **X11/GLX (`default`)** — tried if `DISPLAY` is set and EGL is unavailable.
3. **OSMesa (`osmesa`)** — pure software fallback if installed.

Override via CLI flags or environment variables:

```bash
# Select backend explicitly
ASHEN_GL_BACKEND=egl ashen doctor

# Select a specific NVIDIA GPU on multi-GPU hosts
ASHEN_GL_BACKEND=egl ASHEN_GL_DEVICE_INDEX=0 ashen doctor
ashen doctor --backend egl --device-index 0
```

## Rendering promo videos & MP4 export

Render a PNG sequence and encode directly to a web-ready H.264 MP4 (`yuv420p`, `+faststart`):

```bash
ashen sequence meridian \
  --width 1920 --height 1080 \
  --frames 120 --fps 24 \
  --output ./frames \
  --mp4 ./promo.mp4
```

Or encode any existing `frame_XXXXXX.png` folder from Python or CLI:

```bash
ashen encode --input ./frames --output ./promo.mp4 --fps 24 --crf 17
ashen encode --input ./frames --output ./promo_hevc.mp4 --codec hevc --fps 24 --crf 17
ashen encode --input ./frames --output ./master.mov --codec prores --fps 24
```

```python
from ashen_core import Renderer, render_sequence, encode_mp4
from ashen_core.examples import meridian

with Renderer(1920, 1080) as r:
    print("Rendering on:", r.device["GL_RENDERER"], "via", r.backend)
    render_sequence(r, meridian, "./frames", count=120, fps=24)

encode_mp4("./frames", "./promo.mp4", fps=24, crf=17)
```

## Streaming true 8K UHD (`7680×4320`) directly to `hevc_nvenc`

For multi-minute 8K renders, piping raw RGB frames directly into `ffmpeg` with `hevc_nvenc` avoids writing hundreds of gigabytes of intermediate PNGs to disk:

```bash
ffmpeg -y \
  -f rawvideo -vcodec rawvideo -pix_fmt rgb24 -s 7680x4320 -r 24 -i - \
  -c:v hevc_nvenc -preset p4 -rc vbr -cq 19 -b:v 90M -maxrate 135M -bufsize 180M \
  -pix_fmt yuv420p -tag:v hvc1 -movflags +faststart \
  output_8k.mp4
```

## Verified GPU benchmarks & 8K UHD report card

All runs below were executed end-to-end on headless Linux via OpenGL 3.3 EGL:

| Environment | GPU / Driver | Workload | Resolution & Length | Result / Throughput |
|---|---|---|---|---|
| **Linux Workstation (Blackwell)** | NVIDIA RTX PRO 6000 Blackwell (`97,887 MiB` VRAM, driver `595.112.07`) | Instanced 3D hardware odyssey (`20,212` instanced primitives: `17,487` cubes + `2,725` cylinders) + HEVC NVENC + stereo AAC mux | `7680×4320` @ `24 fps` (`4,320` frames = `180.00s`) | **`9.08 fps`** (`301.25 MP/s`), `476.0s` render + `10.0s` mux = **`486.0s`**, `2,513.20 MiB` (`117.12 Mbps`) |
| **Google Colab L4** | NVIDIA L4 (`GL_VERSION 3.3.0 NVIDIA 580.82.07`, `GL_MAX_SAMPLES 64`) | 4 × 30s 8K hardware & multiphysics demos (HEVC) | `7680×4320` @ `24 fps` (`720` frames = `30.0s` each) | All 4 MP4s (`185.4–235.1 MB`, `51.8–65.7 Mbps`) + 4 × 8K hero PNGs SHA-256 verified |
| **Google Colab L4** | NVIDIA L4 (fresh `main` clone) | `ashen doctor` + `24/24` unit & integrity tests (pre-PBR baseline) + 5s `1080p` procedural flyover (`4×` MSAA, `2048` shadow map) | `1920×1080` @ `24 fps` (`120` frames = `5.0s`) | Tests `24/24` in `1.71s`; render `31.50s` + H.264 encode `3.90s` (`35.4s` total, `4.47 MB`) |
| **Headless Debian Linux** | Mesa EGL `llvmpipe` (CPU-only) | `ashen doctor` + full test suite | `shadow_changed_pixels: 1416` | **`46/46` passing** (`37/37` `tests/`, `3/3` `test_ordered.py`, `6/6` `test_first_shot.py`) |

## Running tests

```bash
python3 -m unittest discover -s "Ashen Core/tests" -v
python3 "Ashen Core/test_ordered.py"
python3 "Ashen Core/test_first_shot.py"
```

## Color Accuracy (BT.709 & FFmpeg 8) and Camera Motion Controls

- **BT.709 Frame & Container Tagging**: Both `encode_mp4()` (`ashen encode`, `ashen sequence --mp4`) and `examples/nvenc_8k_stream.py` explicitly convert full-range sRGB frames to broadcast Rec.709 (`scale=in_range=pc:out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int`) and stamp frame-level metadata via `setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709` alongside MP4/MOV stream tags across H.264, `hvc1` HEVC, and 10-bit ProRes 422, preventing legacy BT.601 hue shifts and preserving color tags under FFmpeg 8.
- **X11 Display Override (`ASHEN_GL_BACKEND=x11`)**: Maps cleanly to `glcontext`'s Linux X11/GLX path when an X server (`DISPLAY`) is active.
- **Camera Roll & Temporal Motion Blur**: `Camera.look_at(..., roll=...)` and `Camera.orbit(..., roll=...)` bank the camera in degrees around the sight line, and `render_sequence(..., subframes=1..128, shutter=0.5)` (`ashen sequence --subframes 24 --shutter 0.5`) accumulates subframes in linear light.
- **`ashen doctor` NVIDIA EGL Hint**: Automatically alerts when `nvidia-smi` or `/dev/nvidia0` is present on Linux while OpenGL fell back to software `llvmpipe` due to a missing `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` vendor file.
