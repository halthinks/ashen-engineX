# Ashen Engine on Linux (Colab GPUs & InstaBox)

Ashen Core runs natively on headless Linux servers, **Google Colab GPUs** (T4, L4, A100, H100), and **InstaBox** machines without X11 or a display server.

## Quick start (Colab / InstaBox / Ubuntu / Debian)

```bash
git clone https://github.com/halthinks/ashen-engineX.git
cd ashen-engineX
bash scripts/setup_linux.sh
```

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

1. **EGL (`egl`)** — tried first. Works headlessly on NVIDIA GPUs (Google Colab T4/L4/A100/H100, CUDA servers) and Mesa EGL (`llvmpipe`) on CPU-only InstaBox VMs without `DISPLAY`.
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
```

```python
from ashen_core import Renderer, render_sequence, encode_mp4
from ashen_core.examples import meridian

with Renderer(1920, 1080) as r:
    print("Rendering on:", r.device["GL_RENDERER"], "via", r.backend)
    render_sequence(r, meridian, "./frames", count=120, fps=24)

encode_mp4("./frames", "./promo.mp4", fps=24, crf=17)
```

## Running tests

```bash
python3 -m unittest discover -s "Ashen Core/tests" -v
python3 "Ashen Core/test_ordered.py"
python3 "Ashen Core/test_first_shot.py"
```
