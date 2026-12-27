#pragma clang diagnostic ignored "-Wmissing-prototypes"

#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct AshenUBO
{
    float4x4 inverse_camera;
    float3 eye;
    float3 horizon;
    float3 zenith;
    packed_float3 light_dir;
    int use_env_sky;
    float env_intensity;
    float env_rot_rad;
    float exposure;
    int _ubo_pbr_enabled;
    int _ubo_hdr_linear_output;
};

struct sky_fs_out
{
    float4 out_color [[color(0)]];
};

struct sky_fs_in
{
    float2 screen_pos [[user(locn0)]];
};

static inline __attribute__((always_inline))
float3 aces_filmic(thread const float3& x)
{
    return fast::clamp((x * ((x * 2.5099999904632568359375) + float3(0.02999999932944774627685546875))) / ((x * ((x * 2.4300000667572021484375) + float3(0.589999973773956298828125))) + float3(0.14000000059604644775390625)), float3(0.0), float3(1.0));
}

static inline __attribute__((always_inline))
float3 inverse_aces_filmic(thread const float3& y_raw)
{
    float3 y = fast::clamp(y_raw, float3(0.0), float3(0.98500001430511474609375));
    float3 a = float3(2.5099999904632568359375) - (y * 2.4300000667572021484375);
    float3 b = float3(0.02999999932944774627685546875) - (y * 0.589999973773956298828125);
    float3 c = y * (-0.14000000059604644775390625);
    return fast::max(((-b) + sqrt(fast::max((b * b) - ((a * 4.0) * c), float3(0.0)))) / fast::max(a * 2.0, float3(9.9999997473787516355514526367188e-05)), float3(0.0));
}

static inline __attribute__((always_inline))
float3 display_to_hdr_pre_tonemap(thread const float3& disp_rgb, constant AshenUBO& _101)
{
    float3 lin = powr(fast::clamp(disp_rgb, float3(0.0), float3(0.98500001430511474609375)), float3(2.2000000476837158203125));
    float3 _109;
    if (_101._ubo_pbr_enabled != 0)
    {
        float3 param = lin;
        _109 = inverse_aces_filmic(param);
    }
    else
    {
        _109 = -log(fast::max(float3(1.0) - lin, float3(9.9999997473787516355514526367188e-05)));
    }
    return _109;
}

fragment sky_fs_out sky_fs(sky_fs_in in [[stage_in]], constant AshenUBO& _101 [[buffer(0)]], texture2d<float> env_map [[texture(0)]], sampler env_mapSmplr [[sampler(0)]])
{
    sky_fs_out out = {};
    float4 far_point = _101.inverse_camera * float4(in.screen_pos, 1.0, 1.0);
    float _147;
    if (abs(far_point.w) > 9.9999999747524270787835121154785e-07)
    {
        _147 = far_point.w;
    }
    else
    {
        _147 = 1.0;
    }
    float safe_w = _147;
    float3 dir = (far_point.xyz / float3(safe_w)) - _101.eye;
    float len2 = dot(dir, dir);
    float3 _173;
    if (len2 > 9.9999999600419720025001879548654e-13)
    {
        _173 = dir * rsqrt(len2);
    }
    else
    {
        _173 = float3(0.0, 0.0, 1.0);
    }
    float3 ray = _173;
    if (_101.use_env_sky != 0)
    {
        float phi = precise::atan2(ray.y, ray.x) - _101.env_rot_rad;
        float u = fract((phi / 6.283185482025146484375) + 0.5);
        float v = acos(fast::clamp(ray.z, -1.0, 1.0)) / 3.1415927410125732421875;
        float3 hdr = fast::max(env_map.sample(env_mapSmplr, float2(u, v), level(0.0)).xyz * _101.env_intensity, float3(0.0));
        if (_101._ubo_hdr_linear_output != 0)
        {
            out.out_color = float4(fast::clamp(hdr * _101.exposure, float3(0.0), float3(65000.0)), 1.0);
            return out;
        }
        float3 _259;
        if (_101._ubo_pbr_enabled != 0)
        {
            float3 param = hdr * _101.exposure;
            _259 = powr(aces_filmic(param), float3(0.4545454680919647216796875));
        }
        else
        {
            _259 = powr(float3(1.0) - exp((-hdr) * _101.exposure), float3(0.4545454680919647216796875));
        }
        float3 sky_hdr = _259;
        out.out_color = float4(sky_hdr, 1.0);
        return out;
    }
    float3 sky = mix(_101.horizon, _101.zenith, float3(powr(fast::max(0.0, ray.z), 0.579999983310699462890625)));
    float sun = fast::max(dot(ray, float3(_101.light_dir)), 0.0);
    sky += ((float3(0.25, 0.17000000178813934326171875, 0.07999999821186065673828125) * powr(sun, 24.0)) + (float3(0.60000002384185791015625, 0.5099999904632568359375, 0.319999992847442626953125) * smoothstep(0.99940001964569091796875, 0.9998300075531005859375, sun)));
    if (_101._ubo_hdr_linear_output != 0)
    {
        float3 param_1 = sky;
        out.out_color = float4(display_to_hdr_pre_tonemap(param_1, _101), 1.0);
        return out;
    }
    out.out_color = float4(sky, 1.0);
    return out;
}

