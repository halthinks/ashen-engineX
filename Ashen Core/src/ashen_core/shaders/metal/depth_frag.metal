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

struct depth_fs_out
{
    float2 caster_slope [[color(0)]];
};

struct depth_fs_in
{
    float2 depth_uv [[user(locn0)]];
};

fragment depth_fs_out depth_fs(depth_fs_in in [[stage_in]], constant AshenUBO& _27 [[buffer(0)]], texture2d<float> base_color_map [[texture(0)]], sampler base_color_mapSmplr [[sampler(0)]], float4 gl_FragCoord [[position]])
{
    depth_fs_out out = {};
    float2 slope = float2(dfdx(gl_FragCoord.z), dfdy(gl_FragCoord.z));
    if (_27.mask_mode != 0)
    {
        float2 uv_t = float2(((_27.base_uv_mat.x * in.depth_uv.x) + (_27.base_uv_mat.y * in.depth_uv.y)) + _27.base_uv_off.x, ((_27.base_uv_mat.z * in.depth_uv.x) + (_27.base_uv_mat.w * in.depth_uv.y)) + _27.base_uv_off.y);
        float _81;
        if (_27.has_base_tex != 0)
        {
            _81 = base_color_map.sample(base_color_mapSmplr, uv_t).w;
        }
        else
        {
            _81 = 1.0;
        }
        float tex_a = _81;
        if (fast::clamp(_27.base_alpha * tex_a, 0.0, 1.0) < _27.alpha_cutoff)
        {
            discard_fragment();
        }
    }
    bool _112 = any(isnan(slope));
    bool _119;
    if (!_112)
    {
        _119 = any(isinf(slope));
    }
    else
    {
        _119 = _112;
    }
    if (_119)
    {
        out.caster_slope = float2(0.0);
    }
    else
    {
        out.caster_slope = fast::clamp(slope, float2(-1.0), float2(1.0));
    }
    return out;
}

