#version 330
// Added in 2026 by halthinks (ashen-engineX 0.2.9): linear RGBA16F HDR scene + multi-mip bloom composite and ACES filmic tone mapping.
in vec2 screen_pos;
uniform sampler2D hdr_scene_map;
uniform sampler2D bloom_map;
uniform float bloom_strength;
uniform bool pbr_enabled;
out vec4 out_color;

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec2 uv = screen_pos * 0.5 + 0.5;
    vec3 scene_hdr = max(texture(hdr_scene_map, uv).rgb, vec3(0.0));
    vec3 bloom_hdr = max(texture(bloom_map, uv).rgb, vec3(0.0));
    vec3 combined = scene_hdr + bloom_hdr * max(bloom_strength, 0.0);
    vec3 mapped = pbr_enabled ? aces_filmic(combined) : (vec3(1.0) - exp(-combined));
    vec3 srgb = pow(clamp(mapped, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
    out_color = vec4(srgb, 1.0);
}
