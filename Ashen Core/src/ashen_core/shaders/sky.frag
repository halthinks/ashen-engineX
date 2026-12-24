#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6: guarded homogeneous w division and zero-length ray normalization.
in vec2 screen_pos;
uniform mat4 inverse_camera;
uniform vec3 eye, horizon, zenith, light_dir;
out vec4 out_color;
void main() {
    vec4 far_point = inverse_camera*vec4(screen_pos,1,1);
    float safe_w = abs(far_point.w) > 1e-6 ? far_point.w : 1.0;
    vec3 dir = far_point.xyz/safe_w-eye;
    float len2 = dot(dir, dir);
    vec3 ray = len2 > 1e-12 ? dir * inversesqrt(len2) : vec3(0.0, 0.0, 1.0);
    vec3 sky = mix(horizon,zenith,pow(max(0.0,ray.z),.58));
    float sun = max(dot(ray,light_dir),0.0);
    sky += vec3(.25,.17,.08)*pow(sun,24.0)+vec3(.6,.51,.32)*smoothstep(.9994,.99983,sun);
    out_color = vec4(sky,1.0);
}
