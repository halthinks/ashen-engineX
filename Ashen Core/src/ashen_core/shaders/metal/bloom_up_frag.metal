#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct AshenUBO
{
    float2 tent_step;
};

struct bloom_up_fs_out
{
    float4 out_color [[color(0)]];
};

struct bloom_up_fs_in
{
    float2 screen_pos [[user(locn0)]];
};

fragment bloom_up_fs_out bloom_up_fs(bloom_up_fs_in in [[stage_in]], constant AshenUBO& _20 [[buffer(0)]], texture2d<float> src_map [[texture(0)]], sampler src_mapSmplr [[sampler(0)]])
{
    bloom_up_fs_out out = {};
    float2 uv = (in.screen_pos * 0.5) + float2(0.5);
    float2 d = _20.tent_step;
    float3 s = src_map.sample(src_mapSmplr, (uv + float2(-d.x, d.y))).xyz;
    s += (src_map.sample(src_mapSmplr, (uv + float2(0.0, d.y))).xyz * 2.0);
    s += src_map.sample(src_mapSmplr, (uv + float2(d.x, d.y))).xyz;
    s += (src_map.sample(src_mapSmplr, (uv + float2(-d.x, 0.0))).xyz * 2.0);
    s += (src_map.sample(src_mapSmplr, uv).xyz * 4.0);
    s += (src_map.sample(src_mapSmplr, (uv + float2(d.x, 0.0))).xyz * 2.0);
    s += src_map.sample(src_mapSmplr, (uv + float2(-d.x, -d.y))).xyz;
    s += (src_map.sample(src_mapSmplr, (uv + float2(0.0, -d.y))).xyz * 2.0);
    s += src_map.sample(src_mapSmplr, (uv + float2(d.x, -d.y))).xyz;
    out.out_color = float4(fast::clamp(s * 0.0625, float3(0.0), float3(65000.0)), 1.0);
    return out;
}

