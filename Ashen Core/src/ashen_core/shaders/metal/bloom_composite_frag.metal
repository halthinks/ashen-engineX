#pragma clang diagnostic ignored "-Wmissing-prototypes"

#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct AshenUBO
{
    float bloom_strength;
    int _ubo_pbr_enabled;
};

struct bloom_composite_fs_out
{
    float4 out_color [[color(0)]];
};

struct bloom_composite_fs_in
{
    float2 screen_pos [[user(locn0)]];
};

static inline __attribute__((always_inline))
float3 aces_filmic(thread const float3& x)
{
    return fast::clamp((x * ((x * 2.5099999904632568359375) + float3(0.02999999932944774627685546875))) / ((x * ((x * 2.4300000667572021484375) + float3(0.589999973773956298828125))) + float3(0.14000000059604644775390625)), float3(0.0), float3(1.0));
}

fragment bloom_composite_fs_out bloom_composite_fs(bloom_composite_fs_in in [[stage_in]], constant AshenUBO& _75 [[buffer(0)]], texture2d<float> hdr_scene_map [[texture(0)]], texture2d<float> bloom_map [[texture(1)]], sampler hdr_scene_mapSmplr [[sampler(0)]], sampler bloom_mapSmplr [[sampler(1)]])
{
    bloom_composite_fs_out out = {};
    float2 uv = (in.screen_pos * 0.5) + float2(0.5);
    float3 scene_hdr = fast::max(hdr_scene_map.sample(hdr_scene_mapSmplr, uv).xyz, float3(0.0));
    float3 bloom_hdr = fast::max(bloom_map.sample(bloom_mapSmplr, uv).xyz, float3(0.0));
    float3 combined = scene_hdr + (bloom_hdr * fast::max(_75.bloom_strength, 0.0));
    float3 _90;
    if (_75._ubo_pbr_enabled != 0)
    {
        float3 param = combined;
        _90 = aces_filmic(param);
    }
    else
    {
        _90 = float3(1.0) - exp(-combined);
    }
    float3 mapped = _90;
    float3 srgb = powr(fast::clamp(mapped, float3(0.0), float3(1.0)), float3(0.4545454680919647216796875));
    out.out_color = float4(srgb, 1.0);
    return out;
}

