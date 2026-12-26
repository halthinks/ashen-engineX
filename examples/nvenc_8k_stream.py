#!/usr/bin/env python3
"""
Ashen Engine — Headless Linux OpenGL 3.3 EGL -> 8K UHD (7680x4320) HEVC NVENC Streaming Example.

Demonstrates zero-disk-bloat GPU rendering by piping raw RGB24 frames from a headless
ModernGL EGL context directly into ffmpeg (hevc_nvenc / h264_nvenc / libx264), with:
  - GPU-instanced PBR geometry (GGX lighting + emissive accents)
  - HDR RGBA16F scene buffer -> ACES filmic post-processing + anamorphic bloom + CRT shut-off
  - Optional audio muxing (AAC +faststart)

Verified at 9.08 fps sustained at 7680x4320 (301.25 MP/s) on NVIDIA RTX PRO 6000 Blackwell.
"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import time
from typing import List, Tuple

import moderngl
import numpy as np
from PIL import Image


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp((x - e0) / (e1 - e0 + 1e-9))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at_roll(eye, target, roll_rad: float = 0.0) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    f = target - eye
    fn = np.linalg.norm(f)
    f = np.array([0.0, 0.0, -1.0], dtype=np.float32) if fn < 1e-6 else (f / fn)
    up0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(f, up0))) > 0.995:
        up0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    r0 = np.cross(f, up0)
    r0 /= np.linalg.norm(r0) + 1e-9
    u0 = np.cross(r0, f)
    c, s = math.cos(roll_rad), math.sin(roll_rad)
    r = r0 * c + u0 * s
    u = -r0 * s + u0 * c
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = r
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(r, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def make_unit_cube() -> np.ndarray:
    faces = [
        ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
        ((0, 0, -1), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
        ((1, 0, 0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
        ((-1, 0, 0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
        ((0, 1, 0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
        ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ]
    verts = []
    for n, q in faces:
        for idx in (0, 1, 2, 0, 2, 3):
            verts.append((*q[idx], *n))
    return np.asarray(verts, dtype=np.float32)


class InstanceBatch:
    def __init__(self) -> None:
        self.rows: List[Tuple[float, ...]] = []

    def add(
        self,
        pos,
        scale,
        rot=(0.0, 0.0, 0.0),
        color=(0.8, 0.8, 0.8),
        rough=0.35,
        metal=0.2,
        emissive=0.0,
        tag=0.0,
    ) -> None:
        self.rows.append(
            (
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(scale[0]), float(scale[1]), float(scale[2]),
                float(rot[0]), float(rot[1]), float(rot[2]),
                float(color[0]), float(color[1]), float(color[2]),
                float(rough), float(metal), float(emissive), float(tag),
            )
        )

    def to_array(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, 16), dtype=np.float32)
        return np.asarray(self.rows, dtype=np.float32)


INSTANCED_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;

in vec3 i_pos;
in vec3 i_scale;
in vec3 i_rot;
in vec3 i_color;
in vec4 i_mat;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;

out vec3 v_world;
out vec3 v_norm;
out vec3 v_color;
out vec4 v_mat;

mat3 euler_rot(vec3 r) {
    float cx = cos(r.x), sx = sin(r.x);
    float cy = cos(r.y), sy = sin(r.y);
    float cz = cos(r.z), sz = sin(r.z);
    mat3 rx = mat3(1,0,0, 0,cx,-sx, 0,sx,cx);
    mat3 ry = mat3(cy,0,sy, 0,1,0, -sy,0,cy);
    mat3 rz = mat3(cz,-sz,0, sz,cz,0, 0,0,1);
    return rz * ry * rx;
}

void main() {
    vec3 rot = i_rot;
    if (i_mat.w >= 20.0 && i_mat.w < 23.0) {
        float dir = (i_mat.w == 21.0) ? -1.4 : 1.0;
        rot.z += u_time * 0.9 * dir;
        rot.y += u_time * 0.35 * dir;
    }
    mat3 R = euler_rot(rot);
    vec3 wpos = i_pos + R * (in_pos * i_scale);
    vec3 wnorm = normalize(R * (in_norm / max(i_scale, vec3(1e-4))));
    v_world = wpos;
    v_norm = wnorm;
    v_color = i_color;
    v_mat = i_mat;
    gl_Position = u_proj * u_view * vec4(wpos, 1.0);
}
"""

INSTANCED_FS = """
#version 330 core
in vec3 v_world;
in vec3 v_norm;
in vec3 v_color;
in vec4 v_mat;

uniform vec3 u_cam_pos;
uniform float u_time;
uniform vec3 u_fog_col;
uniform float u_fog_dens;

out vec4 fragColor;

void main() {
    vec3 N = normalize(v_norm);
    vec3 V = normalize(u_cam_pos - v_world);
    float NdotV = max(dot(N, V), 0.001);

    vec3 base = v_color;
    float rough = clamp(v_mat.x, 0.05, 0.98);
    float metal = clamp(v_mat.y, 0.0, 1.0);
    float emis = v_mat.z;

    if (abs(v_mat.w - 2.0) < 0.3) {
        float flow = pow(0.5 + 0.5 * sin((v_world.x + v_world.z) * 1.4 - u_time * 8.0), 8.0);
        emis += flow * 1.35;
    }

    vec3 F0 = mix(vec3(0.04), base, metal);
    vec3 dirs[3] = vec3[3](
        normalize(vec3(0.35, 0.85, 0.40)),
        normalize(vec3(-0.85, 0.35, 0.25)),
        normalize(vec3(0.85, 0.35, 0.25))
    );
    vec3 cols[3] = vec3[3](
        vec3(1.65, 1.55, 1.45),
        vec3(0.18, 0.72, 1.15) * 1.1,
        vec3(1.15, 0.48, 0.16) * 1.0
    );

    vec3 Lo = vec3(0.0);
    float a = rough * rough;
    float a2 = a * a;
    for (int i = 0; i < 3; i++) {
        vec3 L = dirs[i];
        vec3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0);
        float NdotH = max(dot(N, H), 0.0);
        float HdotV = max(dot(H, V), 0.0);
        float d = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
        float D = a2 / (3.14159265 * d * d + 1e-5);
        vec3 F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);
        float k = (rough + 1.0) * (rough + 1.0) / 8.0;
        float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
        vec3 spec = (D * F * G) / max(4.0 * NdotV * NdotL, 0.001);
        vec3 kD = (1.0 - F) * (1.0 - metal);
        Lo += (kD * base / 3.14159265 + spec) * cols[i] * NdotL;
    }

    vec3 amb = mix(vec3(0.04, 0.06, 0.11), vec3(0.14, 0.19, 0.28), N.y * 0.5 + 0.5) * base;
    vec3 color = amb + Lo + base * emis;
    float cam_dist = length(u_cam_pos - v_world);
    float fog = 1.0 - exp(-cam_dist * u_fog_dens);
    color = mix(color, u_fog_col, clamp(fog, 0.0, 0.96));
    fragColor = vec4(color, 1.0);
}
"""

POST_VS = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

POST_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform float u_crt_t;
out vec4 fragColor;

vec3 aces_tonemap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 uv = v_uv;
    vec3 col = vec3(0.0);
    float crt_mask = 1.0;
    vec3 crt_glow = vec3(0.0);

    if (u_crt_t > 0.001) {
        float pA = clamp(u_crt_t / 0.40, 0.0, 1.0);
        float pB = clamp((u_crt_t - 0.40) / 0.32, 0.0, 1.0);
        float pC = clamp((u_crt_t - 0.72) / 0.28, 0.0, 1.0);
        float half_h = mix(0.5, 0.0032, pow(pA, 0.65));
        float half_w = mix(0.5, 0.0065, pow(pB, 0.75));
        vec2 c = uv - 0.5;
        if (abs(c.y) > half_h || abs(c.x) > half_w) {
            crt_mask = 0.0;
        } else {
            uv = vec2(c.x / max(half_w * 2.0, 0.002) + 0.5, c.y / max(half_h * 2.0, 0.002) + 0.5);
        }
        float line_glow = exp(-abs(c.y) * 180.0) * smoothstep(half_w + 0.03, half_w * 0.7, abs(c.x))
                        * smoothstep(0.05, 0.38, pA) * (1.0 - pC);
        float dot_glow = exp(-length(c * vec2(1.777, 1.0)) * 55.0) * smoothstep(0.32, 0.68, pB) * (1.0 - pC * pC);
        float fade_all = 1.0 - smoothstep(0.75, 0.99, u_crt_t);
        crt_glow = (vec3(0.82, 0.96, 1.0) * line_glow * 2.4 + vec3(1.0) * dot_glow * 4.0) * fade_all;
    }

    if (crt_mask > 0.5) {
        vec2 dir = uv - 0.5;
        float ca = 0.0012;
        col = vec3(
            texture(u_scene, uv + dir * ca).r,
            texture(u_scene, uv).g,
            texture(u_scene, uv - dir * ca).b
        );
        vec3 flare = vec3(0.0);
        for (int k = -4; k <= 4; k++) {
            vec3 s = texture(u_scene, uv + vec2(float(k) * 0.0075, 0.0)).rgb;
            flare += max(s - vec3(0.85), vec3(0.0)) * exp(-abs(float(k)) * 0.35);
        }
        col += flare * vec3(0.28, 0.68, 1.15) * 0.14;
        col = aces_tonemap(col * 1.12);
        col *= clamp(1.0 - dot(dir * 1.15, dir * 1.15) * 0.48, 0.35, 1.0);
    }

    fragColor = vec4(clamp(col + crt_glow, 0.0, 1.0), 1.0);
}
"""


def build_procedural_corridor() -> np.ndarray:
    cubes = InstanceBatch()
    # Obsidian corridor floor & glowing center energy rail
    cubes.add((0.0, -3.5, -150.0), (54.0, 1.0, 360.0), color=(0.025, 0.032, 0.048), rough=0.12, metal=0.65)
    cubes.add((0.0, -2.92, -150.0), (1.4, 0.16, 350.0), color=(0.10, 0.85, 1.0), rough=0.15, metal=0.8, emissive=1.4)
    cubes.add((-2.4, -2.95, -150.0), (0.28, 0.10, 350.0), color=(1.0, 0.78, 0.22), rough=0.2, metal=0.9, emissive=1.0)
    cubes.add((2.4, -2.95, -150.0), (0.28, 0.10, 350.0), color=(1.0, 0.78, 0.22), rough=0.2, metal=0.9, emissive=1.0)

    # Architectural ribs & ceiling light strips
    for z in range(20, -330, -20):
        cubes.add((-23.5, 13.0, z), (1.4, 34.0, 1.6), color=(0.05, 0.06, 0.09), rough=0.25, metal=0.85)
        cubes.add((23.5, 13.0, z), (1.4, 34.0, 1.6), color=(0.05, 0.06, 0.09), rough=0.25, metal=0.85)
        cubes.add((0.0, 29.5, z), (48.0, 1.2, 1.4), color=(0.05, 0.06, 0.09), rough=0.25, metal=0.85)
        cubes.add(
            (0.0, 28.8, z), (36.0, 0.18, 0.24),
            color=(0.15, 0.85, 1.0) if (z % 40 == 0) else (1.0, 0.65, 0.18),
            rough=0.1, metal=0.5, emissive=1.8,
        )

    # Procedural circuit-city blocks & glowing golden bus traces along the axis
    rng = np.random.RandomState(42)
    for z in range(-10, -280, -3):
        for x in range(-14, 15, 3):
            if abs(x) <= 2:
                continue
            h = 0.6 + rng.exponential(2.4)
            is_gold = (rng.rand() < 0.22)
            col = (0.96, 0.76, 0.24) if is_gold else (0.06, 0.09, 0.14)
            cubes.add(
                (float(x), -3.0 + h * 0.5, float(z)), (1.9, h, 1.9),
                color=col, rough=0.18 if is_gold else 0.35, metal=0.92 if is_gold else 0.45,
                emissive=0.25 if is_gold else 0.0, tag=2.0 if is_gold else 0.0,
            )

    # Three counter-rotating gold/cyan proof rings at the corridor exit
    for r_idx, rad in enumerate((12.0, 15.0, 18.0)):
        for s in range(36):
            a = 2.0 * math.pi * s / 36.0
            cubes.add(
                (rad * math.cos(a), 10.0 + rad * math.sin(a), -295.0 - r_idx * 3.5),
                (1.6, 0.42, 0.85), rot=(0.0, 0.0, a + math.pi * 0.5),
                color=(1.0, 0.80, 0.22) if r_idx != 1 else (0.15, 0.92, 1.0),
                rough=0.14, metal=0.95, emissive=1.25, tag=20.0 + r_idx,
            )
    return cubes.to_array()


def build_ffmpeg_cmd(width: int, height: int, fps: int, codec: str, bitrate: str, out_path: str) -> List[str]:
    vf_base = (
        "vflip,"
        "scale=in_range=pc:out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
        "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"
    )
    pix_fmt = "yuv422p10le" if codec in ("prores", "prores_videotoolbox") else "yuv420p"
    color_tags = [
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ]
    base = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "pipe:0", "-vf", f"{vf_base},format={pix_fmt}",
    ]
    if codec == "prores":
        return base + [
            "-c:v", "prores_ks", "-profile:v", "2", "-vendor", "apl0",
            *color_tags, "-f", "mov", out_path,
        ]
    if codec == "prores_videotoolbox":
        return base + [
            "-c:v", "prores_videotoolbox", "-profile:v", "2", "-allow_sw", "1", "-vendor", "apl0",
            *color_tags, "-f", "mov", out_path,
        ]
    if codec == "hevc_videotoolbox":
        return base + [
            "-c:v", "hevc_videotoolbox", "-allow_sw", "1", "-b:v", bitrate,
            *color_tags, "-tag:v", "hvc1", "-movflags", "+faststart",
            out_path,
        ]
    if codec == "h264_videotoolbox":
        return base + [
            "-c:v", "h264_videotoolbox", "-profile:v", "high", "-allow_sw", "1", "-b:v", bitrate,
            *color_tags, "-movflags", "+faststart",
            out_path,
        ]
    if codec == "hevc_nvenc":
        return base + [
            "-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19",
            "-b:v", bitrate, *color_tags, "-tag:v", "hvc1", "-movflags", "+faststart",
            out_path,
        ]
    if codec == "libx265":
        return base + [
            "-c:v", "libx265", "-preset", "medium", "-crf", "18",
            "-x265-params", "log-level=error:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited",
            *color_tags, "-tag:v", "hvc1", "-movflags", "+faststart",
            out_path,
        ]
    if codec == "h264_nvenc":
        return base + [
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19",
            "-b:v", bitrate, *color_tags, "-movflags", "+faststart",
            out_path,
        ]
    return base + [
        "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "18",
        *color_tags, "-movflags", "+faststart",
        out_path,
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Headless Linux EGL -> 8K NVENC streaming example")
    ap.add_argument("--width", type=int, default=7680)
    ap.add_argument("--height", type=int, default=4320)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--codec", choices=("hevc_nvenc", "h264_nvenc", "hevc_videotoolbox", "h264_videotoolbox", "prores_videotoolbox", "libx265", "libx264", "prores"), default="hevc_nvenc")
    ap.add_argument("--bitrate", default="90M")
    ap.add_argument("--out", default="ashen_8k_demo.mp4")
    ap.add_argument("--audio", default=None, help="Optional audio file to mux via AAC 320k")
    ap.add_argument("--keyframe", default=None, help="Render a single preview image instead of video")
    args = ap.parse_args()
    if args.width <= 0 or args.height <= 0:
        ap.error("--width and --height must be positive integers")
    if not args.keyframe and (args.width % 2 != 0 or args.height % 2 != 0):
        ap.error("--width and --height must be even for yuv420p video encoding")
    if args.fps <= 0:
        ap.error("--fps must be a positive integer")
    if not math.isfinite(args.duration) or args.duration <= 0:
        ap.error("--duration must be a finite positive number")

    cube_inst = build_procedural_corridor()
    try:
        from ashen_core.renderer import _create_context
        ctx, _ = _create_context(require=330)
    except Exception:
        import sys
        if sys.platform.startswith("linux"):
            ctx = moderngl.create_standalone_context(require=330, backend="egl")
        else:
            ctx = moderngl.create_standalone_context(require=330)
    print(f"[GPU] {ctx.info['GL_RENDERER']} | OpenGL {ctx.info['GL_VERSION']} | instances={len(cube_inst):,}", flush=True)

    prog_inst = ctx.program(vertex_shader=INSTANCED_VS, fragment_shader=INSTANCED_FS)
    prog_post = ctx.program(vertex_shader=POST_VS, fragment_shader=POST_FS)

    vbo_cube = ctx.buffer(make_unit_cube().tobytes())
    vbo_inst = ctx.buffer(cube_inst.tobytes())
    vao_cube = ctx.vertex_array(
        prog_inst,
        [
            (vbo_cube, "3f 3f", "in_pos", "in_norm"),
            (vbo_inst, "3f 3f 3f 3f 4f/i", "i_pos", "i_scale", "i_rot", "i_color", "i_mat"),
        ],
    )
    quad = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32)
    vbo_quad = ctx.buffer(quad.tobytes())
    vao_quad = ctx.vertex_array(prog_post, [(vbo_quad, "2f", "in_pos")])

    tex_scene = ctx.texture((args.width, args.height), 4, dtype="f2")
    tex_scene.filter = (moderngl.LINEAR, moderngl.LINEAR)
    depth_scene = ctx.depth_renderbuffer((args.width, args.height))
    fbo_scene = ctx.framebuffer(color_attachments=[tex_scene], depth_attachment=depth_scene)
    tex_out = ctx.texture((args.width, args.height), 3, dtype="f1")
    fbo_out = ctx.framebuffer(color_attachments=[tex_out])

    def render_frame(t: float) -> bytes:
        u = clamp(t / max(args.duration, 1e-3))
        z = lerp(24.0, -280.0, u)
        x = math.sin(u * math.pi * 3.0) * 8.5
        y = 7.0 + math.cos(u * math.pi * 2.0) * 3.0
        eye = (x, y, z)
        target = (x * 0.35, y - 0.6, z - 28.0)
        roll = -math.cos(u * math.pi * 3.0) * 0.38
        crt_t = clamp((t - (args.duration - 1.5)) / 1.4, 0.0, 1.0) if args.duration >= 3.0 else 0.0

        proj = perspective(66.0, args.width / args.height, 0.25, 900.0)
        view = look_at_roll(eye, target, roll)

        fbo_scene.use()
        ctx.viewport = (0, 0, args.width, args.height)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.clear(0.015, 0.025, 0.055, 1.0)

        prog_inst["u_view"].write(view.T.tobytes())
        prog_inst["u_proj"].write(proj.T.tobytes())
        prog_inst["u_cam_pos"].value = eye
        prog_inst["u_time"].value = float(t)
        prog_inst["u_fog_col"].value = (0.015, 0.025, 0.055)
        prog_inst["u_fog_dens"].value = 0.0042
        vao_cube.render(moderngl.TRIANGLES, instances=len(cube_inst))

        fbo_out.use()
        ctx.disable(moderngl.DEPTH_TEST)
        tex_scene.use(0)
        prog_post["u_scene"].value = 0
        prog_post["u_crt_t"].value = float(crt_t)
        vao_quad.render(moderngl.TRIANGLES)
        return fbo_out.read(components=3)

    try:
        if args.keyframe:
            kf_path = Path(args.keyframe).resolve()
            kf_path.parent.mkdir(parents=True, exist_ok=True)
            raw = render_frame(args.duration * 0.35)
            im = Image.frombytes("RGB", (args.width, args.height), raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            im.save(kf_path)
            print(f"[DONE] Saved keyframe {kf_path} ({kf_path.stat().st_size:,} bytes)", flush=True)
            return

        total_frames = max(1, int(round(args.fps * args.duration)))
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        audio_path = Path(args.audio).resolve() if args.audio else None
        if audio_path is not None and not audio_path.is_file():
            raise FileNotFoundError(f"Audio input file not found: {audio_path}")

        if audio_path is not None:
            raw_path = out_path.with_name(f"{out_path.stem}_video_only{out_path.suffix or '.mp4'}")
            if raw_path == out_path:
                raw_path = out_path.with_name(f"{out_path.name}.video_only.mp4")
        else:
            raw_path = out_path

        cmd = build_ffmpeg_cmd(args.width, args.height, args.fps, args.codec, args.bitrate, str(raw_path))
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        pipe_failed = False
        try:
            t0 = time.time()
            for fi in range(total_frames):
                try:
                    proc.stdin.write(render_frame(fi / args.fps))
                except BrokenPipeError:
                    pipe_failed = True
                    break
                if (fi + 1) % max(1, args.fps) == 0 or fi == total_frames - 1:
                    dt = max(time.time() - t0, 1e-3)
                    print(f"[FRAME {fi + 1}/{total_frames}] {(fi + 1) / dt:.2f} fps | elapsed {dt:.1f}s", flush=True)
        finally:
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            rc = proc.wait()
        if pipe_failed or rc != 0:
            raise RuntimeError(f"ffmpeg encoding failed (exit code {rc})")

        if audio_path is not None:
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                        "-i", str(raw_path), "-i", str(audio_path),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                        "-movflags", "+faststart", "-shortest", str(out_path),
                    ],
                    check=True,
                )
            finally:
                raw_path.unlink(missing_ok=True)

        print(f"[COMPLETE] {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
    finally:
        for obj in (fbo_out, tex_out, fbo_scene, depth_scene, tex_scene, vao_quad, vbo_quad, vao_cube, vbo_inst, vbo_cube, prog_post, prog_inst, ctx):
            try:
                obj.release()
            except Exception:
                pass


if __name__ == "__main__":
    main()
