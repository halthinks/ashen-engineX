#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.7) from Ashen Core 0.1.0rc6: added TEXCOORD_0/TEXCOORD_1 UVs, glTF 2.0 VEC4 tangent attribute, clearcoat + clearcoat_roughness, and linear emissive_rgb attributes for Cook-Torrance GGX PBR.
in vec3 point;
in vec3 normal;
in vec2 uv;
in vec2 uv1;
in vec4 tangent;
in vec3 pigment;
in vec3 finish;
in float mirror;
in vec2 coat;
in vec3 glow;
out vec2 tex_uv;
out vec2 tex_uv1;
out vec4 world_tangent;
out float reflectivity;
out float clearcoat;
out float clearcoat_roughness;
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
    tex_uv = uv;
    tex_uv1 = uv1;
    world_tangent = tangent;
    albedo = pigment;
    material = finish;
    reflectivity = mirror;
    clearcoat = coat.x;
    clearcoat_roughness = coat.y;
    emissive_rgb = glow;
    light_clip = sun_matrix * vec4(point, 1.0);
    gl_Position = camera_matrix * vec4(point, 1.0);
}
