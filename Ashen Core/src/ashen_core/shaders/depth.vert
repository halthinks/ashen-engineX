#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6: pass UV coordinates for glTF MASK shadow casting.
in vec3 point;
in vec2 uv;
uniform mat4 sun_matrix;
out vec2 depth_uv;
void main() {
    depth_uv = uv;
    gl_Position = sun_matrix * vec4(point, 1.0);
}
