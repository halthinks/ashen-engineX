#version 330
// Added in 2026 by halthinks (ashen-engineX 0.2.9): 9-tap isotropic 3x3 tent-filter HDR bloom progressive upsample.
in vec2 screen_pos;
uniform sampler2D src_map;
uniform vec2 tent_step;
out vec4 out_color;

void main() {
    vec2 uv = screen_pos * 0.5 + 0.5;
    vec2 d = tent_step;
    vec3 s = texture(src_map, uv + vec2(-d.x,  d.y)).rgb;
    s += texture(src_map, uv + vec2( 0.0,  d.y)).rgb * 2.0;
    s += texture(src_map, uv + vec2( d.x,  d.y)).rgb;
    s += texture(src_map, uv + vec2(-d.x,  0.0)).rgb * 2.0;
    s += texture(src_map, uv).rgb * 4.0;
    s += texture(src_map, uv + vec2( d.x,  0.0)).rgb * 2.0;
    s += texture(src_map, uv + vec2(-d.x, -d.y)).rgb;
    s += texture(src_map, uv + vec2( 0.0, -d.y)).rgb * 2.0;
    s += texture(src_map, uv + vec2( d.x, -d.y)).rgb;
    out_color = vec4(clamp(s * (1.0 / 16.0), vec3(0.0), vec3(65000.0)), 1.0);
}
