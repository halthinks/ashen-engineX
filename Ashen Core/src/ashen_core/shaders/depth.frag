#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6: guarded non-finite derivative slopes and added glTF MASK alpha-cutout shadow support.
in vec2 depth_uv;
uniform sampler2D base_color_map;
uniform int mask_mode;
uniform int has_base_tex;
uniform float base_alpha;
uniform float alpha_cutoff;
out vec2 caster_slope;

void main() {
    // Window XY is in shadow texels and window Z has the stored depth scale.
    // Compute derivatives in uniform control flow before any alpha-mask discard.
    vec2 slope = vec2(dFdx(gl_FragCoord.z), dFdy(gl_FragCoord.z));
    if (mask_mode != 0) {
        float tex_a = has_base_tex != 0 ? texture(base_color_map, depth_uv).a : 1.0;
        if (clamp(base_alpha * tex_a, 0.0, 1.0) < alpha_cutoff) {
            discard;
        }
    }
    if (any(isnan(slope)) || any(isinf(slope))) {
        caster_slope = vec2(0.0);
    } else {
        caster_slope = clamp(slope, vec2(-1.0), vec2(1.0));
    }
}
