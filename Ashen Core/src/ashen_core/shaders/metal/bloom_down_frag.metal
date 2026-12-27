#pragma clang diagnostic ignored "-Wmissing-prototypes"

#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct AshenUBO
{
    float2 src_texel;
    int first_pass;
    float bloom_threshold;
    float bloom_knee;
};

struct bloom_down_fs_out
{
    float4 out_color [[color(0)]];
};

struct bloom_down_fs_in
{
    float2 screen_pos [[user(locn0)]];
};

static inline __attribute__((always_inline))
float3 sanitize_hdr(thread const float3& c)
{
    bool _27 = isnan(c.x);
    bool _34;
    if (!_27)
    {
        _34 = isinf(c.x);
    }
    else
    {
        _34 = _27;
    }
    float _35;
    if (_34)
    {
        _35 = 0.0;
    }
    else
    {
        _35 = c.x;
    }
    bool _46 = isnan(c.y);
    bool _53;
    if (!_46)
    {
        _53 = isinf(c.y);
    }
    else
    {
        _53 = _46;
    }
    float _54;
    if (_53)
    {
        _54 = 0.0;
    }
    else
    {
        _54 = c.y;
    }
    bool _64 = isnan(c.z);
    bool _71;
    if (!_64)
    {
        _71 = isinf(c.z);
    }
    else
    {
        _71 = _64;
    }
    float _72;
    if (_71)
    {
        _72 = 0.0;
    }
    else
    {
        _72 = c.z;
    }
    float3 safe = float3(_35, _54, _72);
    return fast::clamp(safe, float3(0.0), float3(65000.0));
}

static inline __attribute__((always_inline))
float3 soft_threshold(thread const float3& c, constant AshenUBO& _102)
{
    float br = fast::max(c.x, fast::max(c.y, c.z));
    float soft = fast::clamp((br - _102.bloom_threshold) + _102.bloom_knee, 0.0, 2.0 * _102.bloom_knee);
    float _122;
    if (_102.bloom_knee > 9.9999997473787516355514526367188e-06)
    {
        _122 = (soft * soft) / (4.0 * _102.bloom_knee);
    }
    else
    {
        _122 = 0.0;
    }
    float knee_term = _122;
    float contrib = fast::max(br - _102.bloom_threshold, knee_term);
    return c * (contrib / fast::max(br, 9.9999997473787516355514526367188e-06));
}

static inline __attribute__((always_inline))
float karis_weight(thread const float3& c)
{
    float luma = dot(c, float3(0.2125999927520751953125, 0.715200006961822509765625, 0.072200000286102294921875));
    return 1.0 / (1.0 + luma);
}

fragment bloom_down_fs_out bloom_down_fs(bloom_down_fs_in in [[stage_in]], constant AshenUBO& _102 [[buffer(0)]], texture2d<float> src_map [[texture(0)]], sampler src_mapSmplr [[sampler(0)]])
{
    bloom_down_fs_out out = {};
    float2 uv = (in.screen_pos * 0.5) + float2(0.5);
    float2 d = _102.src_texel;
    float3 param = src_map.sample(src_mapSmplr, (uv + (float2(-2.0, 2.0) * d))).xyz;
    float3 a = sanitize_hdr(param);
    float3 param_1 = src_map.sample(src_mapSmplr, (uv + (float2(0.0, 2.0) * d))).xyz;
    float3 b = sanitize_hdr(param_1);
    float3 param_2 = src_map.sample(src_mapSmplr, (uv + (float2(2.0) * d))).xyz;
    float3 c = sanitize_hdr(param_2);
    float3 param_3 = src_map.sample(src_mapSmplr, (uv + (float2(-1.0, 1.0) * d))).xyz;
    float3 d0 = sanitize_hdr(param_3);
    float3 param_4 = src_map.sample(src_mapSmplr, (uv + (float2(1.0) * d))).xyz;
    float3 e0 = sanitize_hdr(param_4);
    float3 param_5 = src_map.sample(src_mapSmplr, (uv + (float2(-2.0, 0.0) * d))).xyz;
    float3 f = sanitize_hdr(param_5);
    float3 param_6 = src_map.sample(src_mapSmplr, uv).xyz;
    float3 g = sanitize_hdr(param_6);
    float3 param_7 = src_map.sample(src_mapSmplr, (uv + (float2(2.0, 0.0) * d))).xyz;
    float3 h = sanitize_hdr(param_7);
    float3 param_8 = src_map.sample(src_mapSmplr, (uv + (float2(-1.0) * d))).xyz;
    float3 i0 = sanitize_hdr(param_8);
    float3 param_9 = src_map.sample(src_mapSmplr, (uv + (float2(1.0, -1.0) * d))).xyz;
    float3 j0 = sanitize_hdr(param_9);
    float3 param_10 = src_map.sample(src_mapSmplr, (uv + (float2(-2.0) * d))).xyz;
    float3 k = sanitize_hdr(param_10);
    float3 param_11 = src_map.sample(src_mapSmplr, (uv + (float2(0.0, -2.0) * d))).xyz;
    float3 l = sanitize_hdr(param_11);
    float3 param_12 = src_map.sample(src_mapSmplr, (uv + (float2(2.0, -2.0) * d))).xyz;
    float3 m = sanitize_hdr(param_12);
    float3 res;
    if (_102.first_pass != 0)
    {
        float3 param_13 = (((d0 + e0) + i0) + j0) * 0.25;
        float3 q0 = soft_threshold(param_13, _102);
        float3 param_14 = (((a + b) + g) + f) * 0.25;
        float3 q1 = soft_threshold(param_14, _102);
        float3 param_15 = (((b + c) + h) + g) * 0.25;
        float3 q2 = soft_threshold(param_15, _102);
        float3 param_16 = (((f + g) + l) + k) * 0.25;
        float3 q3 = soft_threshold(param_16, _102);
        float3 param_17 = (((g + h) + m) + l) * 0.25;
        float3 q4 = soft_threshold(param_17, _102);
        float3 param_18 = q0;
        float w0 = karis_weight(param_18) * 0.5;
        float3 param_19 = q1;
        float w1 = karis_weight(param_19) * 0.125;
        float3 param_20 = q2;
        float w2 = karis_weight(param_20) * 0.125;
        float3 param_21 = q3;
        float w3 = karis_weight(param_21) * 0.125;
        float3 param_22 = q4;
        float w4 = karis_weight(param_22) * 0.125;
        float w_sum = fast::max((((w0 + w1) + w2) + w3) + w4, 9.9999999747524270787835121154785e-07);
        res = (((((q0 * w0) + (q1 * w1)) + (q2 * w2)) + (q3 * w3)) + (q4 * w4)) / float3(w_sum);
    }
    else
    {
        res = g * 0.125;
        res += ((((a + c) + k) + m) * 0.03125);
        res += ((((b + f) + h) + l) * 0.0625);
        res += ((((d0 + e0) + i0) + j0) * 0.125);
    }
    out.out_color = float4(fast::clamp(res, float3(0.0), float3(65000.0)), 1.0);
    return out;
}

