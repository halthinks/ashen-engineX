#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct AshenUBO
{
    float4x4 camera_matrix;
    float4x4 sun_matrix;
    int _ubo_mirror_pass;
    int _ubo_mirror_enabled;
    float plane_z;
    float surface_time;
    float2 viewport_px;
    int4 tex_flags;
    int3 coat_tex_flags;
    int2 sheen_tex_flags;
    int2 spec_tex_flags;
    int2 trans_vol_tex_flags;
    int2 irid_tex_flags;
    int2 dt_tex_flags;
    int has_occlusion_map;
    int has_anisotropy_map;
    int has_scene_grab;
    int is_unlit;
    float grab_max_mip;
    float ior_value;
    float dielectric_f0;
    float transmission_factor;
    float thickness_factor;
    char _m23_pad[4];
    packed_float3 volume_attenuation;
    float iridescence_factor;
    float iridescence_ior;
    float2 iridescence_thickness_range;
    float anisotropy_strength;
    float2 anisotropy_rotation_cs;
    float dispersion_factor;
    float diffuse_transmission_factor;
    float3 diffuse_transmission_color_factor;
    packed_float3 sheen_color_factor;
    float sheen_roughness_factor;
    float specular_factor;
    char _m35_pad[12];
    packed_float3 specular_color_factor;
    int has_env_map;
    int env_background_on;
    float env_intensity;
    float env_rot_rad;
    float env_max_mip;
    float4 uv_mat[19];
    float4 uv_off[19];
    int4 uv_set[19];
    float normal_scale;
    float clearcoat_normal_scale;
    float occlusion_strength;
    int alpha_mode;
    float base_alpha;
    float alpha_cutoff;
    float3 light_dir;
    float3 light_color;
    float3 eye;
    packed_float3 horizon;
    float power;
    float ambient;
    float fog_density;
    int _ubo_shadows_on;
    int _ubo_pbr_enabled;
    int _ubo_hdr_linear_output;
    float exposure;
    char _m61_pad[8];
    packed_float3 fill_color;
    float fill_power;
    int punctual_light_count;
    float4 punctual_pos_type[32];
    float4 punctual_dir_range[32];
    float4 punctual_color_scale[32];
    float4 punctual_spot_offset[32];
};

struct surface_vs_out
{
    float2 tex_uv [[user(locn0)]];
    float2 tex_uv1 [[user(locn1)]];
    float4 world_tangent [[user(locn2)]];
    float reflectivity [[user(locn3)]];
    float clearcoat [[user(locn4)]];
    float clearcoat_roughness [[user(locn5)]];
    float3 emissive_rgb [[user(locn6)]];
    float3 world_pos [[user(locn7)]];
    float3 world_normal [[user(locn8)]];
    float3 albedo [[user(locn9)]];
    float3 material [[user(locn10)]];
    float4 light_clip [[user(locn11)]];
    float4 gl_Position [[position]];
};

struct surface_vs_in
{
    float3 point [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 uv [[attribute(2)]];
    float2 uv1 [[attribute(3)]];
    float4 tangent [[attribute(4)]];
    float3 pigment [[attribute(5)]];
    float3 finish [[attribute(6)]];
    float mirror [[attribute(7)]];
    float2 coat [[attribute(8)]];
    float3 glow [[attribute(9)]];
};

vertex surface_vs_out surface_vs(surface_vs_in in [[stage_in]], constant AshenUBO& _72 [[buffer(0)]])
{
    surface_vs_out out = {};
    out.world_pos = in.point;
    out.world_normal = in.normal;
    out.tex_uv = in.uv;
    out.tex_uv1 = in.uv1;
    out.world_tangent = in.tangent;
    out.albedo = in.pigment;
    out.material = in.finish;
    out.reflectivity = in.mirror;
    out.clearcoat = in.coat.x;
    out.clearcoat_roughness = in.coat.y;
    out.emissive_rgb = in.glow;
    out.light_clip = _72.sun_matrix * float4(in.point, 1.0);
    out.gl_Position = _72.camera_matrix * float4(in.point, 1.0);
    out.gl_Position.z = (out.gl_Position.z + out.gl_Position.w) * 0.5;       // Adjust clip-space for Metal
    out.gl_Position.y = -(out.gl_Position.y);    // Invert Y-axis for Metal
    return out;
}

