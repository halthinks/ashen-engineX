#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct AshenUBO
{
    float4x4 sun_matrix;
    int mask_mode;
    int has_base_tex;
    float base_alpha;
    float alpha_cutoff;
    float4 base_uv_mat;
    float2 base_uv_off;
};

struct depth_vs_out
{
    float2 depth_uv [[user(locn0)]];
    float4 gl_Position [[position]];
};

struct depth_vs_in
{
    float3 point [[attribute(0)]];
    float2 uv [[attribute(1)]];
};

vertex depth_vs_out depth_vs(depth_vs_in in [[stage_in]], constant AshenUBO& _25 [[buffer(0)]])
{
    depth_vs_out out = {};
    out.depth_uv = in.uv;
    out.gl_Position = _25.sun_matrix * float4(in.point, 1.0);
    out.gl_Position.z = (out.gl_Position.z + out.gl_Position.w) * 0.5;       // Adjust clip-space for Metal
    out.gl_Position.y = -(out.gl_Position.y);    // Invert Y-axis for Metal
    return out;
}

