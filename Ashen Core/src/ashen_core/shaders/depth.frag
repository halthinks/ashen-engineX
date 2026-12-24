#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6: guarded non-finite derivative slopes before clamp.
out vec2 caster_slope;

void main() {
    // Window XY is in shadow texels and window Z has the stored depth scale.
    vec2 slope = vec2(dFdx(gl_FragCoord.z), dFdy(gl_FragCoord.z));
    if (any(isnan(slope)) || any(isinf(slope))) {
        caster_slope = vec2(0.0);
    } else {
        caster_slope = clamp(slope, vec2(-1.0), vec2(1.0));
    }
}
