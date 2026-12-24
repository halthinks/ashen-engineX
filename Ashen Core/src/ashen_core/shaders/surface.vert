#version 330
in vec3 point;
in vec3 normal;
in vec3 pigment;
in vec3 finish;
in float mirror;
in float coat;
in vec3 glow;
out float reflectivity;
out float clearcoat;
out vec3 emissive_rgb;
uniform mat4 camera_matrix;
uniform mat4 sun_matrix;
out vec3 world_pos;
out vec3 world_normal;
out vec3 albedo;
out vec3 material;
// Keep the receiver position on the covered triangle at multisample edges.
centroid out vec4 light_clip;
void main() {
    world_pos = point;
    world_normal = normal;
    albedo = pigment;
    material = finish;
    reflectivity = mirror;
    clearcoat = coat;
    emissive_rgb = glow;
    light_clip = sun_matrix * vec4(point, 1.0);
    gl_Position = camera_matrix * vec4(point, 1.0);
}
