#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct AshenUBO
{
    float4x4 inverse_camera;
    float3 eye;
    float3 horizon;
    float3 zenith;
    float3 light_dir;
    int use_env_sky;
    float env_intensity;
    float env_rot_rad;
    float exposure;
    int _ubo_pbr_enabled;
    int _ubo_hdr_linear_output;
};

struct sky_vs_out
{
    float2 screen_pos [[user(locn0)]];
    float4 gl_Position [[position]];
};

vertex sky_vs_out sky_vs(uint gl_VertexIndex [[vertex_id]])
{
    sky_vs_out out = {};
    float2 p = (float2(float((int(gl_VertexIndex) << 1) & 2), float(int(gl_VertexIndex) & 2)) * 2.0) - float2(1.0);
    out.screen_pos = p;
    out.gl_Position = float4(p, 0.0, 1.0);
    out.gl_Position.z = (out.gl_Position.z + out.gl_Position.w) * 0.5;       // Adjust clip-space for Metal
    out.gl_Position.y = -(out.gl_Position.y);    // Invert Y-axis for Metal
    return out;
}

