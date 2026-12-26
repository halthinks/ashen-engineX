#version 330
// Added in 2026 by halthinks (ashen-engineX 0.2.9): 13-tap Jimenez dual-filter HDR bloom downsample with normalized Karis firefly suppression and quadratic soft-threshold knee.
in vec2 screen_pos;
uniform sampler2D src_map;
uniform vec2 src_texel;
uniform int first_pass;
uniform float bloom_threshold;
uniform float bloom_knee;
out vec4 out_color;

vec3 sanitize_hdr(vec3 c) {
    vec3 safe = vec3(
        isnan(c.r) || isinf(c.r) ? 0.0 : c.r,
        isnan(c.g) || isinf(c.g) ? 0.0 : c.g,
        isnan(c.b) || isinf(c.b) ? 0.0 : c.b
    );
    return clamp(safe, vec3(0.0), vec3(65000.0));
}

vec3 soft_threshold(vec3 c) {
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - bloom_threshold + bloom_knee, 0.0, 2.0 * bloom_knee);
    float knee_term = (bloom_knee > 1e-5) ? (soft * soft) / (4.0 * bloom_knee) : 0.0;
    float contrib = max(br - bloom_threshold, knee_term);
    return c * (contrib / max(br, 1e-5));
}

float karis_weight(vec3 c) {
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + luma);
}

void main() {
    vec2 uv = screen_pos * 0.5 + 0.5;
    vec2 d = src_texel;

    vec3 a = sanitize_hdr(texture(src_map, uv + vec2(-2.0,  2.0) * d).rgb);
    vec3 b = sanitize_hdr(texture(src_map, uv + vec2( 0.0,  2.0) * d).rgb);
    vec3 c = sanitize_hdr(texture(src_map, uv + vec2( 2.0,  2.0) * d).rgb);
    vec3 d0 = sanitize_hdr(texture(src_map, uv + vec2(-1.0,  1.0) * d).rgb);
    vec3 e0 = sanitize_hdr(texture(src_map, uv + vec2( 1.0,  1.0) * d).rgb);
    vec3 f = sanitize_hdr(texture(src_map, uv + vec2(-2.0,  0.0) * d).rgb);
    vec3 g = sanitize_hdr(texture(src_map, uv).rgb);
    vec3 h = sanitize_hdr(texture(src_map, uv + vec2( 2.0,  0.0) * d).rgb);
    vec3 i0 = sanitize_hdr(texture(src_map, uv + vec2(-1.0, -1.0) * d).rgb);
    vec3 j0 = sanitize_hdr(texture(src_map, uv + vec2( 1.0, -1.0) * d).rgb);
    vec3 k = sanitize_hdr(texture(src_map, uv + vec2(-2.0, -2.0) * d).rgb);
    vec3 l = sanitize_hdr(texture(src_map, uv + vec2( 0.0, -2.0) * d).rgb);
    vec3 m = sanitize_hdr(texture(src_map, uv + vec2( 2.0, -2.0) * d).rgb);

    vec3 res;
    if (first_pass != 0) {
        vec3 q0 = soft_threshold((d0 + e0 + i0 + j0) * 0.25);
        vec3 q1 = soft_threshold((a + b + g + f) * 0.25);
        vec3 q2 = soft_threshold((b + c + h + g) * 0.25);
        vec3 q3 = soft_threshold((f + g + l + k) * 0.25);
        vec3 q4 = soft_threshold((g + h + m + l) * 0.25);
        float w0 = karis_weight(q0) * 0.5;
        float w1 = karis_weight(q1) * 0.125;
        float w2 = karis_weight(q2) * 0.125;
        float w3 = karis_weight(q3) * 0.125;
        float w4 = karis_weight(q4) * 0.125;
        float w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-6);
        res = (q0 * w0 + q1 * w1 + q2 * w2 + q3 * w3 + q4 * w4) / w_sum;
    } else {
        res = g * 0.125;
        res += (a + c + k + m) * 0.03125;
        res += (b + f + h + l) * 0.0625;
        res += (d0 + e0 + i0 + j0) * 0.125;
    }
    out_color = vec4(clamp(res, vec3(0.0), vec3(65000.0)), 1.0);
}
