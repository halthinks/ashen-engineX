#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.9) from Ashen Core 0.1.0rc6: guarded ray normalization, HDR equirectangular skybox sampling, and linear RGBA16F HDR output mode for multi-mip bloom.
in vec2 screen_pos;
uniform mat4 inverse_camera;
uniform vec3 eye, horizon, zenith, light_dir;
uniform sampler2D env_map;
uniform int use_env_sky;
uniform float env_intensity;
uniform float env_rot_rad;
uniform float exposure;
uniform bool pbr_enabled;
uniform bool hdr_linear_output;
out vec4 out_color;

const float PI = 3.14159265359;

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 inverse_aces_filmic(vec3 y_raw) {
    vec3 y = clamp(y_raw, vec3(0.0), vec3(0.985));
    vec3 a = vec3(2.51) - 2.43 * y;
    vec3 b = vec3(0.03) - 0.59 * y;
    vec3 c = -0.14 * y;
    return max((-b + sqrt(max(b * b - 4.0 * a * c, vec3(0.0)))) / max(2.0 * a, vec3(1e-4)), vec3(0.0));
}

vec3 display_to_hdr_pre_tonemap(vec3 disp_rgb) {
    vec3 lin = pow(clamp(disp_rgb, vec3(0.0), vec3(0.985)), vec3(2.2));
    return pbr_enabled ? inverse_aces_filmic(lin) : -log(max(vec3(1.0) - lin, vec3(1e-4)));
}

void main() {
    vec4 far_point = inverse_camera*vec4(screen_pos,1,1);
    float safe_w = abs(far_point.w) > 1e-6 ? far_point.w : 1.0;
    vec3 dir = far_point.xyz/safe_w-eye;
    float len2 = dot(dir, dir);
    vec3 ray = len2 > 1e-12 ? dir * inversesqrt(len2) : vec3(0.0, 0.0, 1.0);
    if (use_env_sky != 0) {
        float phi = atan(ray.y, ray.x) - env_rot_rad;
        float u = fract(phi / (2.0 * PI) + 0.5);
        float v = acos(clamp(ray.z, -1.0, 1.0)) / PI;
        vec3 hdr = max(textureLod(env_map, vec2(u, v), 0.0).rgb * env_intensity, vec3(0.0));
        if (hdr_linear_output) {
            out_color = vec4(clamp(hdr * exposure, vec3(0.0), vec3(65000.0)), 1.0);
            return;
        }
        vec3 sky_hdr = pbr_enabled
            ? pow(aces_filmic(hdr * exposure), vec3(1.0 / 2.2))
            : pow(1.0 - exp(-hdr * exposure), vec3(1.0 / 2.2));
        out_color = vec4(sky_hdr, 1.0);
        return;
    }
    vec3 sky = mix(horizon,zenith,pow(max(0.0,ray.z),.58));
    float sun = max(dot(ray,light_dir),0.0);
    sky += vec3(.25,.17,.08)*pow(sun,24.0)+vec3(.6,.51,.32)*smoothstep(.9994,.99983,sun);
    if (hdr_linear_output) {
        out_color = vec4(display_to_hdr_pre_tonemap(sky), 1.0);
        return;
    }
    out_color = vec4(sky,1.0);
}
