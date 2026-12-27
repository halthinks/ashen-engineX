#pragma clang diagnostic ignored "-Wmissing-prototypes"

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

struct surface_fs_out
{
    float4 out_color [[color(0)]];
};

struct surface_fs_in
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
    float4 light_clip [[user(locn11), centroid_perspective]];
};

static inline __attribute__((always_inline))
float visibility_point(thread const float4& clip_pos, thread const float2& depthPerTexel, constant AshenUBO& _249, texture2d<float> shadow_map, sampler shadow_mapSmplr, texture2d<float> caster_slope_map, sampler caster_slope_mapSmplr)
{
    float _1135;
    if (abs(clip_pos.w) > 9.9999999747524270787835121154785e-07)
    {
        _1135 = clip_pos.w;
    }
    else
    {
        _1135 = 1.0;
    }
    float safe_w = _1135;
    float3 uv = ((clip_pos.xyz / float3(safe_w)) * 0.5) + float3(0.5);
    bool _1155 = !(_249._ubo_shadows_on != 0);
    bool _1163;
    if (!_1155)
    {
        _1163 = abs(clip_pos.w) <= 9.9999999747524270787835121154785e-07;
    }
    else
    {
        _1163 = _1155;
    }
    bool _1170;
    if (!_1163)
    {
        _1170 = any(uv < float3(0.0));
    }
    else
    {
        _1170 = _1163;
    }
    bool _1177;
    if (!_1170)
    {
        _1177 = any(uv > float3(1.0));
    }
    else
    {
        _1177 = _1170;
    }
    if (_1177)
    {
        return 1.0;
    }
    int2 size = int2(shadow_map.get_width(), shadow_map.get_height());
    float2 texelPosition = uv.xy * float2(size);
    int2 center = int2(floor(texelPosition));
    float raster_ulp = 1.2500000146076217788504436612129e-08 * float(max(size.x, size.y));
    float tolerance = (1.9999999949504854157567024230957e-06 + raster_ulp) + fast::min(dot(abs(depthPerTexel), float2(0.0078125)), 7.999999797903001308441162109375e-05);
    float sum = 0.0;
    for (int j = -1; j <= 1; j++)
    {
        for (int i = -1; i <= 1; i++)
        {
            int2 texel = center + int2(i, j);
            bool _1245 = any(texel < int2(0));
            bool _1253;
            if (!_1245)
            {
                _1253 = any(texel >= size);
            }
            else
            {
                _1253 = _1245;
            }
            if (_1253)
            {
                sum += 1.0;
                continue;
            }
            float2 delta = (float2(texel) + float2(0.5)) - texelPosition;
            float2 casterSlope = caster_slope_map.read(uint2(texel), 0).xy;
            float offset = fast::min(dot(depthPerTexel, delta), dot(casterSlope, delta));
            float receiverDepth = fast::clamp(uv.z + offset, 0.0, 1.0);
            sum += step(receiverDepth - tolerance, shadow_map.read(uint2(texel), 0).x);
        }
    }
    return sum / 9.0;
}

static inline __attribute__((always_inline))
float visibility(constant AshenUBO& _249, texture2d<float> shadow_map, sampler shadow_mapSmplr, texture2d<float> caster_slope_map, sampler caster_slope_mapSmplr, thread float4& light_clip)
{
    float _1315;
    if (abs(light_clip.w) > 9.9999999747524270787835121154785e-07)
    {
        _1315 = light_clip.w;
    }
    else
    {
        _1315 = 1.0;
    }
    float safe_w = _1315;
    float3 uv = ((light_clip.xyz / float3(safe_w)) * 0.5) + float3(0.5);
    float3 plane = cross(dfdx(uv), dfdy(uv));
    int2 size = int2(shadow_map.get_width(), shadow_map.get_height());
    float2 depthPerTexel = float2(0.0);
    if (abs(plane.z) > (9.9999999747524270787835121154785e-07 * length(plane)))
    {
        depthPerTexel = ((-plane.xy) / float2(plane.z)) / float2(size);
    }
    float4 param = light_clip;
    float2 param_1 = depthPerTexel;
    return visibility_point(param, param_1, _249, shadow_map, shadow_mapSmplr, caster_slope_map, caster_slope_mapSmplr);
}

static inline __attribute__((always_inline))
float2 slot_uv(thread const int& slot, constant AshenUBO& _249, thread float2& tex_uv1, thread float2& tex_uv)
{
    float2 raw = select(tex_uv, tex_uv1, bool2(_249.uv_set[slot].x != 0));
    float4 m = _249.uv_mat[slot];
    float2 t = _249.uv_off[slot].xy;
    return float2(((m.x * raw.x) + (m.y * raw.y)) + t.x, ((m.z * raw.x) + (m.w * raw.y)) + t.y);
}

static inline __attribute__((always_inline))
float3 safe_normalize(thread const float3& x, thread const float3& fallback)
{
    float len2 = dot(x, x);
    float3 _220;
    if (len2 > 9.9999999600419720025001879548654e-13)
    {
        _220 = x * rsqrt(len2);
    }
    else
    {
        _220 = fallback;
    }
    return _220;
}

static inline __attribute__((always_inline))
float3 perturb_normal_cotangent(thread const float3& n, thread const float3& p, thread const float2& uv, thread const float3& map_ts, thread const float& scale)
{
    float3 dp1 = dfdx(p);
    float3 dp2 = dfdy(p);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    float3 dp2perp = cross(dp2, n);
    float3 dp1perp = cross(n, dp1);
    float3 t = (dp2perp * duv1.x) + (dp1perp * duv2.x);
    float3 b = (dp2perp * duv1.y) + (dp1perp * duv2.y);
    float max_len2 = fast::max(dot(t, t), dot(b, b));
    bool _535 = max_len2 <= 9.9999999600419720025001879548654e-13;
    bool _542;
    if (!_535)
    {
        _542 = any(isnan(t));
    }
    else
    {
        _542 = _535;
    }
    bool _549;
    if (!_542)
    {
        _549 = any(isnan(b));
    }
    else
    {
        _549 = _542;
    }
    if (_549)
    {
        return n;
    }
    float invmax = rsqrt(max_len2);
    float3x3 tbn = float3x3(float3(t * invmax), float3(b * invmax), float3(n));
    float3 ts = float3(map_ts.xy * scale, fast::max(map_ts.z, 0.001000000047497451305389404296875));
    float3 param = tbn * ts;
    float3 param_1 = n;
    return safe_normalize(param, param_1);
}

static inline __attribute__((always_inline))
float3 perturb_normal_mikkt(thread const float3& n, thread const float3& p, thread const float4& v_tan, thread const int& slot, thread const float2& uv, thread const float3& map_rgb, thread const float& scale, constant AshenUBO& _249)
{
    bool _604 = abs(v_tan.w) >= 0.5;
    bool _611;
    if (_604)
    {
        _611 = _249.uv_set[slot].x == 0;
    }
    else
    {
        _611 = _604;
    }
    if (_611)
    {
        float3 t_ortho = v_tan.xyz - (n * dot(n, v_tan.xyz));
        float t_len2 = dot(t_ortho, t_ortho);
        float4 m = _249.uv_mat[slot];
        float det_uv = (m.x * m.w) - (m.y * m.z);
        bool _645 = t_len2 > 9.9999999600419720025001879548654e-13;
        bool _652;
        if (_645)
        {
            _652 = abs(det_uv) > 9.9999999392252902907785028219223e-09;
        }
        else
        {
            _652 = _645;
        }
        bool _659;
        if (_652)
        {
            _659 = !any(isnan(t_ortho));
        }
        else
        {
            _659 = _652;
        }
        if (_659)
        {
            float3 t0 = t_ortho * rsqrt(t_len2);
            float3 b0 = cross(n, t0) * ((v_tan.w < 0.0) ? (-1.0) : 1.0);
            float inv_det = 1.0 / det_uv;
            float3 param = ((t0 * m.w) + (b0 * m.z)) * inv_det;
            float3 param_1 = t0;
            float3 t_rot = safe_normalize(param, param_1);
            float3 param_2 = ((t0 * m.y) + (b0 * m.x)) * inv_det;
            float3 param_3 = b0;
            float3 b_rot = safe_normalize(param_2, param_3);
            float3 ts_mikk = float3(((map_rgb.x * 2.0) - 1.0) * scale, ((map_rgb.y * 2.0) - 1.0) * scale, fast::max((map_rgb.z * 2.0) - 1.0, 0.001000000047497451305389404296875));
            float3 param_4 = ((t_rot * ts_mikk.x) + (b_rot * ts_mikk.y)) + (n * ts_mikk.z);
            float3 param_5 = n;
            return safe_normalize(param_4, param_5);
        }
    }
    float3 map_ts = float3((map_rgb.x * 2.0) - 1.0, -((map_rgb.y * 2.0) - 1.0), (map_rgb.z * 2.0) - 1.0);
    float3 param_6 = n;
    float3 param_7 = p;
    float2 param_8 = uv;
    float3 param_9 = map_ts;
    float param_10 = scale;
    return perturb_normal_cotangent(param_6, param_7, param_8, param_9, param_10);
}

static inline __attribute__((always_inline))
float3 srgb_to_linear(thread const float3& c)
{
    float3 clamped = fast::clamp(c, float3(0.0), float3(1.0));
    float3 lo = clamped / float3(12.9200000762939453125);
    float3 hi = powr((clamped + float3(0.054999999701976776123046875)) / float3(1.05499994754791259765625), float3(2.400000095367431640625));
    return mix(lo, hi, step(float3(0.040449999272823333740234375), clamped));
}

static inline __attribute__((always_inline))
float grain(thread const float3& p)
{
    float3 cell = floor(p);
    float3 f = fract(p);
    f = (f * f) * (float3(3.0) - (f * 2.0));
    float result = 0.0;
    for (int i = 0; i < 8; i++)
    {
        float3 o = float3(float(i & 1), float((i >> 1) & 1), float((i >> 2) & 1));
        float3 k = mix(float3(1.0) - f, f, o);
        float3 h = fract((cell + o) * float3(0.103100001811981201171875, 0.113689996302127838134765625, 0.13786999881267547607421875));
        h += float3(dot(h, h.yzx + float3(19.1900005340576171875)));
        result += (((k.x * k.y) * k.z) * fract((h.x + h.y) * h.z));
    }
    return result;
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
float2 env_dir_uv(thread const float3& dir, constant AshenUBO& _249)
{
    float phi = precise::atan2(dir.y, dir.x) - _249.env_rot_rad;
    return float2(fract((phi / 6.283185482025146484375) + 0.5), acos(fast::clamp(dir.z, -1.0, 1.0)) / 3.1415927410125732421875);
}

static inline __attribute__((always_inline))
float3 sample_env_lod(thread const float3& dir, thread const float& lod, constant AshenUBO& _249, texture2d<float> env_map, sampler env_mapSmplr)
{
    float3 param = dir;
    return fast::max(env_map.sample(env_mapSmplr, env_dir_uv(param, _249), level(lod)).xyz * _249.env_intensity, float3(0.0));
}

static inline __attribute__((always_inline))
float3 sample_env_irradiance(thread const float3& n, constant AshenUBO& _249, texture2d<float> env_map, sampler env_mapSmplr)
{
    float irr_lod = fast::max(_249.env_max_mip - 2.0, 0.0);
    float3 up_ref = select(float3(0.0, 0.0, 1.0), float3(1.0, 0.0, 0.0), bool3(abs(n.z) > 0.920000016689300537109375));
    float3 param = cross(up_ref, n);
    float3 param_1 = float3(1.0, 0.0, 0.0);
    float3 t1 = safe_normalize(param, param_1);
    float3 t2 = cross(n, t1);
    float3 param_2 = n;
    float param_3 = irr_lod;
    float3 sum = sample_env_lod(param_2, param_3, _249, env_map, env_mapSmplr) * 0.36000001430511474609375;
    float3 param_4 = n + t1;
    float3 param_5 = n;
    float3 param_6 = safe_normalize(param_4, param_5);
    float param_7 = irr_lod;
    sum += (sample_env_lod(param_6, param_7, _249, env_map, env_mapSmplr) * 0.1599999964237213134765625);
    float3 param_8 = n - t1;
    float3 param_9 = n;
    float3 param_10 = safe_normalize(param_8, param_9);
    float param_11 = irr_lod;
    sum += (sample_env_lod(param_10, param_11, _249, env_map, env_mapSmplr) * 0.1599999964237213134765625);
    float3 param_12 = n + t2;
    float3 param_13 = n;
    float3 param_14 = safe_normalize(param_12, param_13);
    float param_15 = irr_lod;
    sum += (sample_env_lod(param_14, param_15, _249, env_map, env_mapSmplr) * 0.1599999964237213134765625);
    float3 param_16 = n - t2;
    float3 param_17 = n;
    float3 param_18 = safe_normalize(param_16, param_17);
    float param_19 = irr_lod;
    sum += (sample_env_lod(param_18, param_19, _249, env_map, env_mapSmplr) * 0.1599999964237213134765625);
    return sum;
}

static inline __attribute__((always_inline))
bool sample_punctual_light(thread const int& idx, thread const float3& p, thread float3& l_dir, thread float3& l_radiance, constant AshenUBO& _249)
{
    float4 pos_type = _249.punctual_pos_type[idx];
    float4 dir_range = _249.punctual_dir_range[idx];
    float4 col_scale = _249.punctual_color_scale[idx];
    float3 base_rad = fast::max(col_scale.xyz, float3(0.0));
    if (dot(base_rad, base_rad) <= 0.0)
    {
        l_dir = float3(0.0, 0.0, 1.0);
        l_radiance = float3(0.0);
        return false;
    }
    int ltype = int(pos_type.w + 0.5);
    if (ltype == 0)
    {
        float3 param = -dir_range.xyz;
        float3 param_1 = float3(0.0, 0.0, 1.0);
        l_dir = safe_normalize(param, param_1);
        l_radiance = base_rad;
        return true;
    }
    float3 to_light = pos_type.xyz - p;
    float dist2 = dot(to_light, to_light);
    float dist = sqrt(dist2);
    float lrange = dir_range.w;
    if ((lrange > 0.0) && (dist >= lrange))
    {
        l_dir = float3(0.0, 0.0, 1.0);
        l_radiance = float3(0.0);
        return false;
    }
    float3 _2614;
    if (dist > 9.9999999747524270787835121154785e-07)
    {
        _2614 = to_light / float3(dist);
    }
    else
    {
        _2614 = float3(0.0, 0.0, 1.0);
    }
    l_dir = _2614;
    float atten = 1.0 / fast::max(dist2, 9.9999997473787516355514526367188e-05);
    if (lrange > 0.0)
    {
        float ratio = dist / lrange;
        float ratio2 = ratio * ratio;
        float win = fast::max(1.0 - (ratio2 * ratio2), 0.0);
        atten *= (win * win);
    }
    if (ltype == 2)
    {
        float3 param_2 = dir_range.xyz;
        float3 param_3 = float3(0.0, 0.0, -1.0);
        float3 emit_dir = safe_normalize(param_2, param_3);
        float cd = dot(emit_dir, -l_dir);
        float ang = fast::clamp((cd * col_scale.w) + _249.punctual_spot_offset[idx].x, 0.0, 1.0);
        atten *= (ang * ang);
    }
    if (atten <= 0.0)
    {
        l_radiance = float3(0.0);
        return false;
    }
    l_radiance = base_rad * atten;
    return true;
}

static inline __attribute__((always_inline))
void compute_anisotropy_basis(thread const float3& n, thread const float3& p, thread const float4& v_tan, thread const int& slot, thread const float2& uv, thread const float2& dir_xy, thread float3& out_t, thread float3& out_b, constant AshenUBO& _249)
{
    bool resolved = false;
    bool _782 = abs(v_tan.w) >= 0.5;
    bool _789;
    if (_782)
    {
        _789 = _249.uv_set[slot].x == 0;
    }
    else
    {
        _789 = _782;
    }
    float3 t_base;
    float3 b_base;
    if (_789)
    {
        float3 t_ortho = v_tan.xyz - (n * dot(n, v_tan.xyz));
        float t_len2 = dot(t_ortho, t_ortho);
        float4 m = _249.uv_mat[slot];
        float det_uv = (m.x * m.w) - (m.y * m.z);
        bool _823 = t_len2 > 9.9999999600419720025001879548654e-13;
        bool _829;
        if (_823)
        {
            _829 = abs(det_uv) > 9.9999999392252902907785028219223e-09;
        }
        else
        {
            _829 = _823;
        }
        bool _836;
        if (_829)
        {
            _836 = !any(isnan(t_ortho));
        }
        else
        {
            _836 = _829;
        }
        if (_836)
        {
            float3 t0 = t_ortho * rsqrt(t_len2);
            float3 b0 = cross(n, t0) * ((v_tan.w < 0.0) ? (-1.0) : 1.0);
            float inv_det = 1.0 / det_uv;
            float3 param = ((t0 * m.w) + (b0 * m.z)) * inv_det;
            float3 param_1 = t0;
            t_base = safe_normalize(param, param_1);
            float3 param_2 = ((t0 * m.y) + (b0 * m.x)) * inv_det;
            float3 param_3 = b0;
            b_base = safe_normalize(param_2, param_3);
            resolved = true;
        }
    }
    if (!resolved)
    {
        float3 dp1 = dfdx(p);
        float3 dp2 = dfdy(p);
        float2 duv1 = dfdx(uv);
        float2 duv2 = dfdy(uv);
        float3 dp2perp = cross(dp2, n);
        float3 dp1perp = cross(n, dp1);
        float3 t_cot = (dp2perp * duv1.x) + (dp1perp * duv2.x);
        float3 b_cot = -((dp2perp * duv1.y) + (dp1perp * duv2.y));
        bool _937 = dot(t_cot, t_cot) > 9.9999999600419720025001879548654e-13;
        bool _944;
        if (_937)
        {
            _944 = !any(isnan(t_cot));
        }
        else
        {
            _944 = _937;
        }
        if (_944)
        {
            t_base = fast::normalize(t_cot - (n * dot(n, t_cot)));
            bool _958 = dot(b_cot, b_cot) > 9.9999999600419720025001879548654e-13;
            bool _965;
            if (_958)
            {
                _965 = !any(isnan(b_cot));
            }
            else
            {
                _965 = _958;
            }
            float3 _966;
            if (_965)
            {
                float3 param_4 = b_cot - (n * dot(n, b_cot));
                float3 param_5 = cross(n, t_base);
                _966 = safe_normalize(param_4, param_5);
            }
            else
            {
                _966 = cross(n, t_base);
            }
            b_base = _966;
            resolved = true;
        }
    }
    if (!resolved)
    {
        float3 up_ref = select(float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), bool3(abs(n.z) < 0.999000012874603271484375));
        float3 param_6 = cross(up_ref, n);
        float3 param_7 = float3(1.0, 0.0, 0.0);
        t_base = safe_normalize(param_6, param_7);
        b_base = cross(n, t_base);
    }
    float3 rot_t = (t_base * dir_xy.x) + (b_base * dir_xy.y);
    rot_t -= (n * dot(n, rot_t));
    float3 param_8 = rot_t;
    float3 param_9 = t_base;
    out_t = safe_normalize(param_8, param_9);
    float3 param_10 = cross(n, out_t);
    float3 param_11 = b_base;
    out_b = safe_normalize(param_10, param_11);
}

static inline __attribute__((always_inline))
float3 fresnel_schlick_f90(thread const float& cos_theta, thread const float3& f0, thread const float& f90)
{
    return f0 + ((float3(f90) - f0) * powr(fast::clamp(1.0 - cos_theta, 0.0, 1.0), 5.0));
}

static inline __attribute__((always_inline))
float3 f0_to_ior_vec(thread const float3& f0_in)
{
    float3 s = sqrt(fast::clamp(f0_in, float3(0.0), float3(0.99989998340606689453125)));
    return (float3(1.0) + s) / fast::max(float3(1.0) - s, float3(9.9999997473787516355514526367188e-05));
}

static inline __attribute__((always_inline))
float3 ior_to_f0_vec(thread const float3& n_t, thread const float& n_i)
{
    float3 num = n_t - float3(n_i);
    float3 den = fast::max(n_t + float3(n_i), float3(9.9999997473787516355514526367188e-05));
    float3 r = num / den;
    return r * r;
}

static inline __attribute__((always_inline))
float3 eval_iridescence_sensitivity(thread const float& opd, thread const float3& shift)
{
    float phase = (6.283185482025146484375 * opd) * 9.999999717180685365747194737196e-10;
    float3 val = float3(5.4856000384490011256843899900559e-13, 4.4201000823883285217874572481378e-13, 5.2481001315551889518928874167614e-13);
    float3 pos = float3(1681000.0, 1795300.0, 2208400.0);
    float3 var = float3(4327799808.0, 9304599552.0, 6612100096.0);
    float3 xyz = ((val * sqrt(var * 6.283185482025146484375)) * cos((pos * phase) + shift)) * exp(var * ((-phase) * phase));
    xyz.x += ((1.6440829142538859741762280464172e-08 * cos((2239900.0 * phase) + shift.x)) * exp(((-4528200192.0) * phase) * phase));
    return xyz / float3(1.0685000262355970335192978382111e-07);
}

static inline __attribute__((always_inline))
float3 eval_iridescence(thread const float& outside_ior, thread const float& eta2, thread const float& cos_theta1, thread const float& thin_film_nm, thread const float3& base_f0)
{
    float eff_ior = mix(outside_ior, eta2, smoothstep(0.0, 0.02999999932944774627685546875, thin_film_nm));
    float ratio = outside_ior / fast::max(eff_ior, 1.0);
    float sin_theta2_sq = (ratio * ratio) * (1.0 - (cos_theta1 * cos_theta1));
    float cos_theta2_sq = 1.0 - sin_theta2_sq;
    if (cos_theta2_sq < 0.0)
    {
        return float3(1.0);
    }
    float cos_theta2 = sqrt(cos_theta2_sq);
    float r0_12 = (eff_ior - outside_ior) / fast::max(eff_ior + outside_ior, 9.9999997473787516355514526367188e-05);
    r0_12 *= r0_12;
    float r12 = fast::clamp(r0_12 + ((1.0 - r0_12) * powr(fast::clamp(1.0 - cos_theta1, 0.0, 1.0), 5.0)), 0.0, 1.0);
    float t121 = 1.0 - r12;
    float phi12 = (eff_ior < outside_ior) ? 3.1415927410125732421875 : 0.0;
    float phi21 = 3.1415927410125732421875 - phi12;
    float3 param = fast::clamp(base_f0, float3(0.0), float3(0.99989998340606689453125));
    float3 base_ior = f0_to_ior_vec(param);
    float3 param_1 = base_ior;
    float param_2 = eff_ior;
    float3 r0_23 = ior_to_f0_vec(param_1, param_2);
    float param_3 = cos_theta2;
    float3 param_4 = r0_23;
    float param_5 = 1.0;
    float3 r23 = fast::clamp(fresnel_schlick_f90(param_3, param_4, param_5), float3(0.0), float3(1.0));
    float3 phi23 = float3((base_ior.x < eff_ior) ? 3.1415927410125732421875 : 0.0, (base_ior.y < eff_ior) ? 3.1415927410125732421875 : 0.0, (base_ior.z < eff_ior) ? 3.1415927410125732421875 : 0.0);
    float opd = ((2.0 * eff_ior) * thin_film_nm) * cos_theta2;
    float3 phi = float3(phi21) + phi23;
    float3 r123 = fast::clamp(float3(r12) * r23, float3(9.9999997473787516355514526367188e-06), float3(0.99989998340606689453125));
    float3 r_root = sqrt(r123);
    float3 rs = (r23 * (t121 * t121)) / fast::max(float3(1.0) - r123, float3(9.9999997473787516355514526367188e-06));
    float3 c0 = float3(r12) + rs;
    float3 i_xyz = c0;
    float3 cm = rs - float3(t121);
    for (int m = 1; m <= 2; m++)
    {
        cm *= r_root;
        float param_6 = float(m) * opd;
        float3 param_7 = phi * float(m);
        float3 sm = eval_iridescence_sensitivity(param_6, param_7) * 2.0;
        i_xyz += (cm * sm);
    }
    return fast::max(float3x3(float3(3.240454196929931640625, -0.969265997409820556640625, 0.0556433983147144317626953125), float3(-1.537138462066650390625, 1.87601077556610107421875, -0.2040258944034576416015625), float3(-0.498531401157379150390625, 0.04155600070953369140625, 1.05722522735595703125)) * i_xyz, float3(0.0));
}

static inline __attribute__((always_inline))
float distribution_ggx_anisotropic(thread const float& ndh, thread const float& tdh, thread const float& bdh, thread const float& at, thread const float& ab)
{
    float a2 = at * ab;
    float3 f = float3(ab * tdh, at * bdh, a2 * ndh);
    float f2 = fast::max(dot(f, f), 1.0000000133514319600180897396058e-10);
    float w2 = a2 / f2;
    return ((a2 * w2) * w2) / 3.1415927410125732421875;
}

static inline __attribute__((always_inline))
float visibility_ggx_anisotropic(thread const float& ndl, thread const float& ndv, thread const float& bdv, thread const float& tdv, thread const float& tdl, thread const float& bdl, thread const float& at, thread const float& ab)
{
    float ggx_v = ndl * length(float3(at * tdv, ab * bdv, ndv));
    float ggx_l = ndv * length(float3(at * tdl, ab * bdl, ndl));
    return fast::min(0.5 / fast::max(ggx_v + ggx_l, 9.9999997473787516355514526367188e-05), 2500.0);
}

static inline __attribute__((always_inline))
float distribution_ggx(thread const float& ndh, thread const float& roughness)
{
    float a = roughness * roughness;
    float a2 = a * a;
    float d = ((ndh * ndh) * (a2 - 1.0)) + 1.0;
    return a2 / fast::max((3.1415927410125732421875 * d) * d, 9.9999997473787516355514526367188e-06);
}

static inline __attribute__((always_inline))
float geometry_schlick_ggx(thread const float& ndv, thread const float& roughness)
{
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndv / fast::max((ndv * (1.0 - k)) + k, 9.9999997473787516355514526367188e-06);
}

static inline __attribute__((always_inline))
float geometry_smith(thread const float& ndv, thread const float& ndl, thread const float& roughness)
{
    float param = ndv;
    float param_1 = roughness;
    float param_2 = ndl;
    float param_3 = roughness;
    return geometry_schlick_ggx(param, param_1) * geometry_schlick_ggx(param_2, param_3);
}

static inline __attribute__((always_inline))
float sheen_directional_albedo(thread const float& cos_theta, thread const float& sheen_roughness)
{
    float c = 1.0 - fast::clamp(cos_theta, 0.0, 1.0);
    float c3 = (c * c) * c;
    float r = fast::clamp(sheen_roughness, 0.070000000298023223876953125, 1.0);
    return fast::clamp((0.039999999105930328369140625 * r) + ((0.4199999868869781494140625 + (0.3499999940395355224609375 * (1.0 - r))) * c3), 0.0, 1.0);
}

static inline __attribute__((always_inline))
float distribution_charlie(thread const float& sheen_roughness, thread const float& ndh)
{
    float alpha = fast::max(sheen_roughness * sheen_roughness, 0.004900000058114528656005859375);
    float inv_alpha = 1.0 / alpha;
    float cos2h = ndh * ndh;
    float sin2h = fast::max(1.0 - cos2h, 0.0078125);
    return ((2.0 + inv_alpha) * powr(sin2h, inv_alpha * 0.5)) / 6.283185482025146484375;
}

static inline __attribute__((always_inline))
float visibility_sheen(thread const float& ndl, thread const float& ndv)
{
    return fast::clamp(1.0 / fast::max(4.0 * ((ndl + ndv) - (ndl * ndv)), 9.9999997473787516355514526367188e-05), 0.0, 4.0);
}

static inline __attribute__((always_inline))
float3 evaluate_pbr_light(thread const float3& n, thread const float3& n_coat, thread const float3& v, thread const float3& l, thread const float3& l_radiance_front, thread const float3& l_radiance_back, thread const float3& base, thread const float& roughness, thread const float& metallic, thread const float& trans, thread const float& dt_fac, thread const float3& dt_atten_col, thread const float3& f0, thread const float& f90, thread const float3& sheen_col, thread const float& sheen_rough, thread const bool& has_sheen, thread const float& irid_fac, thread const float& irid_n, thread const float& irid_nm, thread const float& aniso_val, thread const float3& aniso_t, thread const float3& aniso_b, thread const float& coat, thread const float& coat_rough)
{
    float3 out_rad = float3(0.0);
    float ndl = fast::max(dot(n, l), 0.0);
    float ndv = fast::max(dot(n, v), 9.9999997473787516355514526367188e-05);
    if (ndl > 0.0)
    {
        float3 param = v + l;
        float3 param_1 = n;
        float3 h = safe_normalize(param, param_1);
        float ndh = fast::max(dot(n, h), 0.0);
        float hdv = fast::max(dot(h, v), 0.0);
        float param_2 = hdv;
        float3 param_3 = f0;
        float param_4 = f90;
        float3 f = fresnel_schlick_f90(param_2, param_3, param_4);
        if (irid_fac > 9.9999997473787516355514526367188e-05)
        {
            float _2068;
            if (coat > 0.001000000047497451305389404296875)
            {
                _2068 = mix(1.0, 1.5, coat);
            }
            else
            {
                _2068 = 1.0;
            }
            float outside_n = _2068;
            float param_5 = outside_n;
            float param_6 = irid_n;
            float param_7 = ndv;
            float param_8 = irid_nm;
            float3 param_9 = f0;
            float3 f_irid = eval_iridescence(param_5, param_6, param_7, param_8, param_9);
            f = mix(f, f_irid, float3(irid_fac));
        }
        float f_max = fast::clamp(fast::max(f.x, fast::max(f.y, f.z)), 0.0, 1.0);
        float3 spec;
        if (aniso_val > 9.9999997473787516355514526367188e-05)
        {
            float alpha_r = roughness * roughness;
            float at = mix(alpha_r, 1.0, aniso_val * aniso_val);
            float ab = alpha_r;
            float tdv = dot(aniso_t, v);
            float bdv = dot(aniso_b, v);
            float tdl = dot(aniso_t, l);
            float bdl = dot(aniso_b, l);
            float tdh = dot(aniso_t, h);
            float bdh = dot(aniso_b, h);
            float param_10 = ndh;
            float param_11 = tdh;
            float param_12 = bdh;
            float param_13 = at;
            float param_14 = ab;
            float d_aniso = distribution_ggx_anisotropic(param_10, param_11, param_12, param_13, param_14);
            float param_15 = ndl;
            float param_16 = ndv;
            float param_17 = bdv;
            float param_18 = tdv;
            float param_19 = tdl;
            float param_20 = bdl;
            float param_21 = at;
            float param_22 = ab;
            float v_aniso = visibility_ggx_anisotropic(param_15, param_16, param_17, param_18, param_19, param_20, param_21, param_22);
            spec = f * (d_aniso * v_aniso);
        }
        else
        {
            float param_23 = ndh;
            float param_24 = roughness;
            float d = distribution_ggx(param_23, param_24);
            float param_25 = ndv;
            float param_26 = ndl;
            float param_27 = roughness;
            float g = geometry_smith(param_25, param_26, param_27);
            spec = (f * (d * g)) / float3(fast::max((4.0 * ndv) * ndl, 9.9999997473787516355514526367188e-05));
        }
        float3 kd = ((float3(1.0 - f_max) * (1.0 - metallic)) * (1.0 - trans)) * (1.0 - dt_fac);
        float3 base_lobe = ((kd * base) / float3(3.1415927410125732421875)) + spec;
        if (has_sheen)
        {
            float sheen_max = fast::max(sheen_col.x, fast::max(sheen_col.y, sheen_col.z));
            float param_28 = ndv;
            float param_29 = sheen_rough;
            float e_v = sheen_directional_albedo(param_28, param_29);
            float param_30 = ndl;
            float param_31 = sheen_rough;
            float e_l = sheen_directional_albedo(param_30, param_31);
            float sheen_scaling = fast::clamp(1.0 - (sheen_max * fast::max(e_v, e_l)), 0.0, 1.0);
            float param_32 = sheen_rough;
            float param_33 = ndh;
            float param_34 = ndl;
            float param_35 = ndv;
            float3 sheen_spec = (sheen_col * distribution_charlie(param_32, param_33)) * visibility_sheen(param_34, param_35);
            base_lobe = (base_lobe * sheen_scaling) + sheen_spec;
        }
        out_rad = (base_lobe * l_radiance_front) * ndl;
    }
    if (dt_fac > 9.9999997473787516355514526367188e-06)
    {
        float ndl_back = fast::max(dot(-n, l), 0.0);
        if (ndl_back > 0.0)
        {
            float param_36 = ndv;
            float3 param_37 = f0;
            float param_38 = f90;
            float3 f_bt = fresnel_schlick_f90(param_36, param_37, param_38);
            if (irid_fac > 9.9999997473787516355514526367188e-05)
            {
                float _2312;
                if (coat > 0.001000000047497451305389404296875)
                {
                    _2312 = mix(1.0, 1.5, coat);
                }
                else
                {
                    _2312 = 1.0;
                }
                float outside_n_bt = _2312;
                float param_39 = outside_n_bt;
                float param_40 = irid_n;
                float param_41 = ndv;
                float param_42 = irid_nm;
                float3 param_43 = f0;
                float3 f_irid_bt = eval_iridescence(param_39, param_40, param_41, param_42, param_43);
                f_bt = mix(f_bt, f_irid_bt, float3(irid_fac));
            }
            float f_bt_max = fast::clamp(fast::max(f_bt.x, fast::max(f_bt.y, f_bt.z)), 0.0, 1.0);
            float3 k_dt = ((float3(1.0 - f_bt_max) * (1.0 - metallic)) * (1.0 - trans)) * dt_fac;
            float3 btdf_lobe = (k_dt * dt_atten_col) / float3(3.1415927410125732421875);
            if (has_sheen)
            {
                float sheen_max_bt = fast::max(sheen_col.x, fast::max(sheen_col.y, sheen_col.z));
                float param_44 = ndv;
                float param_45 = sheen_rough;
                float e_v_bt = sheen_directional_albedo(param_44, param_45);
                btdf_lobe *= fast::clamp(1.0 - (sheen_max_bt * e_v_bt), 0.0, 1.0);
            }
            out_rad += ((btdf_lobe * l_radiance_back) * ndl_back);
        }
    }
    if (coat > 0.001000000047497451305389404296875)
    {
        float3 param_46 = v + l;
        float3 param_47 = n_coat;
        float3 hc = safe_normalize(param_46, param_47);
        float hdv_c = fast::max(dot(hc, v), 0.0);
        float param_48 = hdv_c;
        float3 param_49 = float3(0.039999999105930328369140625);
        float param_50 = 1.0;
        float3 fc = fresnel_schlick_f90(param_48, param_49, param_50) * coat;
        out_rad *= (float3(1.0) - fc);
        float ndl_c = fast::max(dot(n_coat, l), 0.0);
        if (ndl_c > 0.0)
        {
            float ndv_c = fast::max(dot(n_coat, v), 9.9999997473787516355514526367188e-05);
            float ndh_c = fast::max(dot(n_coat, hc), 0.0);
            float param_51 = ndh_c;
            float param_52 = coat_rough;
            float dc = distribution_ggx(param_51, param_52);
            float param_53 = ndv_c;
            float param_54 = ndl_c;
            float param_55 = coat_rough;
            float gc = geometry_smith(param_53, param_54, param_55);
            float3 coat_spec = (fc * (dc * gc)) / float3(fast::max((4.0 * ndv_c) * ndl_c, 9.9999997473787516355514526367188e-05));
            out_rad += ((coat_spec * l_radiance_front) * ndl_c);
        }
    }
    return out_rad;
}

static inline __attribute__((always_inline))
float3 fresnel_schlick_roughness_f90(thread const float& cos_theta, thread const float3& f0, thread const float& roughness, thread const float& f90)
{
    return f0 + ((fast::max(float3(f90 * (1.0 - roughness)), f0) - f0) * powr(fast::clamp(1.0 - cos_theta, 0.0, 1.0), 5.0));
}

static inline __attribute__((always_inline))
float3 sample_studio_ibl(thread const float3& r, thread const float& roughness, thread const float3& key_dir, thread const float3& key_col, thread const float3& fill_dir, thread const float3& fill_col, constant AshenUBO& _249)
{
    float up = fast::clamp(r.z, -1.0, 1.0);
    float3 floor_col = float3(_249.horizon) * 0.14000000059604644775390625;
    float3 mid_col = (float3(_249.horizon) * 0.4199999868869781494140625) + float3(0.02999999932944774627685546875, 0.04500000178813934326171875, 0.0500000007450580596923828125);
    float3 top_col = mix(float3(_249.horizon) * 0.550000011920928955078125, float3(0.319999992847442626953125, 0.4600000083446502685546875, 0.579999983310699462890625), float3(0.5));
    float3 _1927;
    if (up >= 0.0)
    {
        _1927 = mix(mid_col, top_col, float3(powr(up, 0.550000011920928955078125)));
    }
    else
    {
        _1927 = mix(mid_col, floor_col, float3(powr(-up, 0.449999988079071044921875)));
    }
    float3 env = _1927;
    float sharpness = mix(56.0, 3.0, roughness * roughness);
    float3 param = key_dir + float3(0.0, 0.0, 0.25);
    float3 param_1 = float3(0.0, 0.0, 1.0);
    float key_box = powr(fast::max(dot(r, safe_normalize(param, param_1)), 0.0), sharpness);
    float fill_box = powr(fast::max(dot(r, fill_dir), 0.0), sharpness * 0.64999997615814208984375);
    float zenith_strip = powr(fast::max(r.z, 0.0), mix(18.0, 2.0, roughness)) * smoothstep(0.1500000059604644775390625, 0.85000002384185791015625, abs(r.x));
    env += ((key_col * key_box) * mix(2.2000000476837158203125, 0.449999988079071044921875, roughness));
    env += ((fill_col * fill_box) * mix(1.39999997615814208984375, 0.300000011920928955078125, roughness));
    env += ((float3(0.85000002384185791015625, 0.920000016689300537109375, 1.0) * zenith_strip) * mix(0.64999997615814208984375, 0.119999997317790985107421875, roughness));
    return env;
}

static inline __attribute__((always_inline))
float3 aces_filmic(thread const float3& x)
{
    return fast::clamp((x * ((x * 2.5099999904632568359375) + float3(0.02999999932944774627685546875))) / ((x * ((x * 2.4300000667572021484375) + float3(0.589999973773956298828125))) + float3(0.14000000059604644775390625)), float3(0.0), float3(1.0));
}

fragment surface_fs_out surface_fs(surface_fs_in in [[stage_in]], constant AshenUBO& _249 [[buffer(0)]], texture2d<float> env_map [[texture(0)]], texture2d<float> shadow_map [[texture(1)]], texture2d<float> caster_slope_map [[texture(2)]], texture2d<float> base_color_map [[texture(3)]], texture2d<float> normal_map [[texture(4)]], texture2d<float> clearcoat_normal_map [[texture(5)]], texture2d<float> metallic_roughness_map [[texture(6)]], texture2d<float> clearcoat_map [[texture(7)]], texture2d<float> emissive_map [[texture(8)]], texture2d<float> transmission_map [[texture(9)]], texture2d<float> iridescence_map [[texture(10)]], texture2d<float> specular_map [[texture(11)]], texture2d<float> sheen_map [[texture(12)]], texture2d<float> anisotropy_map [[texture(13)]], texture2d<float> scene_grab_map [[texture(14)]], texture2d<float> mirror_map [[texture(15)]], sampler env_mapSmplr [[sampler(0)]], sampler shadow_mapSmplr [[sampler(1)]], sampler caster_slope_mapSmplr [[sampler(2)]], sampler base_color_mapSmplr [[sampler(3)]], sampler normal_mapSmplr [[sampler(4)]], sampler clearcoat_normal_mapSmplr [[sampler(5)]], sampler metallic_roughness_mapSmplr [[sampler(6)]], sampler clearcoat_mapSmplr [[sampler(7)]], sampler emissive_mapSmplr [[sampler(8)]], sampler transmission_mapSmplr [[sampler(9)]], sampler iridescence_mapSmplr [[sampler(10)]], sampler specular_mapSmplr [[sampler(11)]], sampler sheen_mapSmplr [[sampler(12)]], sampler anisotropy_mapSmplr [[sampler(13)]], sampler scene_grab_mapSmplr [[sampler(14)]], sampler mirror_mapSmplr [[sampler(15)]], float4 gl_FragCoord [[position]])
{
    surface_fs_out out = {};
    float lit = visibility(_249, shadow_map, shadow_mapSmplr, caster_slope_map, caster_slope_mapSmplr, in.light_clip);
    int param = 0;
    float2 uv_base = slot_uv(param, _249, in.tex_uv1, in.tex_uv);
    int param_1 = 1;
    float2 uv_mr = slot_uv(param_1, _249, in.tex_uv1, in.tex_uv);
    int param_2 = 2;
    float2 uv_norm = slot_uv(param_2, _249, in.tex_uv1, in.tex_uv);
    int param_3 = 3;
    float2 uv_em = slot_uv(param_3, _249, in.tex_uv1, in.tex_uv);
    int param_4 = 4;
    float2 uv_occ = slot_uv(param_4, _249, in.tex_uv1, in.tex_uv);
    int param_5 = 5;
    float2 uv_cc = slot_uv(param_5, _249, in.tex_uv1, in.tex_uv);
    int param_6 = 6;
    float2 uv_cc_rough = slot_uv(param_6, _249, in.tex_uv1, in.tex_uv);
    int param_7 = 7;
    float2 uv_cc_norm = slot_uv(param_7, _249, in.tex_uv1, in.tex_uv);
    int param_8 = 8;
    float2 uv_trans = slot_uv(param_8, _249, in.tex_uv1, in.tex_uv);
    int param_9 = 9;
    float2 uv_sheen_col = slot_uv(param_9, _249, in.tex_uv1, in.tex_uv);
    int param_10 = 10;
    float2 uv_sheen_rough = slot_uv(param_10, _249, in.tex_uv1, in.tex_uv);
    int param_11 = 11;
    float2 uv_spec_col = slot_uv(param_11, _249, in.tex_uv1, in.tex_uv);
    int param_12 = 12;
    float2 uv_spec = slot_uv(param_12, _249, in.tex_uv1, in.tex_uv);
    int param_13 = 13;
    float2 uv_thick = slot_uv(param_13, _249, in.tex_uv1, in.tex_uv);
    int param_14 = 14;
    float2 uv_irid = slot_uv(param_14, _249, in.tex_uv1, in.tex_uv);
    int param_15 = 15;
    float2 uv_irid_thick = slot_uv(param_15, _249, in.tex_uv1, in.tex_uv);
    int param_16 = 16;
    float2 uv_aniso = slot_uv(param_16, _249, in.tex_uv1, in.tex_uv);
    int param_17 = 17;
    float2 uv_dt = slot_uv(param_17, _249, in.tex_uv1, in.tex_uv);
    int param_18 = 18;
    float2 uv_dt_col = slot_uv(param_18, _249, in.tex_uv1, in.tex_uv);
    float4 _2770;
    if (_249.tex_flags.x != 0)
    {
        _2770 = base_color_map.sample(base_color_mapSmplr, uv_base);
    }
    else
    {
        _2770 = float4(1.0);
    }
    float4 base_sample = _2770;
    float frag_alpha = fast::clamp(_249.base_alpha * base_sample.w, 0.0, 1.0);
    float3 param_19 = in.world_normal;
    float3 param_20 = float3(0.0, 0.0, 1.0);
    float3 n_geom = safe_normalize(param_19, param_20);
    float3 n = n_geom;
    if (_249.tex_flags.z != 0)
    {
        float3 map_rgb = normal_map.sample(normal_mapSmplr, uv_norm).xyz;
        float3 param_21 = n_geom;
        float3 param_22 = in.world_pos;
        float4 param_23 = in.world_tangent;
        int param_24 = 2;
        float2 param_25 = uv_norm;
        float3 param_26 = map_rgb;
        float param_27 = _249.normal_scale;
        n = perturb_normal_mikkt(param_21, param_22, param_23, param_24, param_25, param_26, param_27, _249);
    }
    float3 n_coat = n_geom;
    if (_249.coat_tex_flags.z != 0)
    {
        float3 cc_rgb = clearcoat_normal_map.sample(clearcoat_normal_mapSmplr, uv_cc_norm).xyz;
        float3 param_28 = n_geom;
        float3 param_29 = in.world_pos;
        float4 param_30 = in.world_tangent;
        int param_31 = 7;
        float2 param_32 = uv_cc_norm;
        float3 param_33 = cc_rgb;
        float param_34 = _249.clearcoat_normal_scale;
        n_coat = perturb_normal_mikkt(param_28, param_29, param_30, param_31, param_32, param_33, param_34, _249);
    }
    bool _2857 = _249._ubo_mirror_pass != 0;
    bool _2874;
    if (_2857)
    {
        bool _2866 = in.world_pos.z < (_249.plane_z + 0.00200000009499490261077880859375);
        bool _2873;
        if (!_2866)
        {
            _2873 = in.reflectivity > 0.0;
        }
        else
        {
            _2873 = _2866;
        }
        _2874 = _2873;
    }
    else
    {
        _2874 = _2857;
    }
    if (_2874)
    {
        discard_fragment();
    }
    bool _2881 = _249.alpha_mode == 1;
    bool _2889;
    if (_2881)
    {
        _2889 = frag_alpha < _249.alpha_cutoff;
    }
    else
    {
        _2889 = _2881;
    }
    if (_2889)
    {
        discard_fragment();
    }
    float ao = 1.0;
    if (_249.has_occlusion_map != 0)
    {
        float raw_ao = metallic_roughness_map.sample(metallic_roughness_mapSmplr, uv_occ).x;
        ao = fast::clamp(1.0 + (_249.occlusion_strength * (raw_ao - 1.0)), 0.0, 1.0);
    }
    float _2919;
    if (_249.coat_tex_flags.x != 0)
    {
        _2919 = clearcoat_map.sample(clearcoat_mapSmplr, uv_cc).x;
    }
    else
    {
        _2919 = 1.0;
    }
    float coat_val = fast::clamp(in.clearcoat * _2919, 0.0, 1.0);
    float _2937;
    if (_249.coat_tex_flags.y != 0)
    {
        _2937 = clearcoat_map.sample(clearcoat_mapSmplr, uv_cc_rough).y;
    }
    else
    {
        _2937 = 1.0;
    }
    float coat_rough = fast::clamp(in.clearcoat_roughness * _2937, 0.04500000178813934326171875, 0.9900000095367431640625);
    float3 param_35 = _249.eye - in.world_pos;
    float3 param_36 = n;
    float3 v = safe_normalize(param_35, param_36);
    float3 _2963;
    if (_249.tex_flags.x != 0)
    {
        float3 param_37 = base_sample.xyz;
        _2963 = srgb_to_linear(param_37);
    }
    else
    {
        _2963 = float3(1.0);
    }
    float3 tex_base = _2963;
    float3 mat_props = in.material;
    if (_249.tex_flags.y != 0)
    {
        float4 mr_sample = metallic_roughness_map.sample(metallic_roughness_mapSmplr, uv_mr);
        mat_props.x = fast::clamp(mat_props.x * mr_sample.y, 0.0, 1.0);
        mat_props.y = fast::clamp(mat_props.y * mr_sample.z, 0.0, 1.0);
    }
    float3 _3004;
    if (_249.tex_flags.w != 0)
    {
        float3 param_38 = emissive_map.sample(emissive_mapSmplr, uv_em).xyz;
        _3004 = srgb_to_linear(param_38);
    }
    else
    {
        _3004 = float3(1.0);
    }
    float3 emissive_term = in.emissive_rgb * _3004;
    float3 param_39 = in.world_pos * 2.5;
    float3 param_40 = in.world_pos * 18.0;
    float variation = mat_props.z * ((0.550000011920928955078125 * (grain(param_39) - 0.5)) + (0.37999999523162841796875 * (grain(param_40) - 0.5)));
    float3 base = fast::max((in.albedo * tex_base) * (1.0 + variation), float3(0.0));
    float3 hdr_pre_tonemap = float3(0.0);
    float3 rgb;
    if (_249.is_unlit != 0)
    {
        float3 unlit_base = fast::clamp(in.albedo * tex_base, float3(0.0), float3(1.0));
        rgb = powr(unlit_base, float3(0.4545454680919647216796875));
        float3 _3065;
        if (_249._ubo_pbr_enabled != 0)
        {
            float3 param_41 = unlit_base;
            _3065 = inverse_aces_filmic(param_41);
        }
        else
        {
            _3065 = -log(fast::max(float3(1.0) - fast::min(unlit_base, float3(0.98500001430511474609375)), float3(9.9999997473787516355514526367188e-05)));
        }
        hdr_pre_tonemap = _3065;
    }
    else
    {
        if (!(_249._ubo_pbr_enabled != 0))
        {
            float nl = fast::max(dot(n, _249.light_dir), 0.0);
            float3 _3098;
            if (_249.has_env_map != 0)
            {
                float3 param_42 = n;
                _3098 = sample_env_irradiance(param_42, _249, env_map, env_mapSmplr);
            }
            else
            {
                _3098 = mix(float3(0.5, 0.430000007152557373046875, 0.38999998569488525390625), float3(0.810000002384185791015625, 0.939999997615814208984375, 1.12999999523162841796875), float3(0.5 + (0.5 * n.z)));
            }
            float3 sky = _3098;
            float3 param_43 = _249.light_dir + v;
            float3 param_44 = n;
            float3 half_angle = safe_normalize(param_43, param_44);
            float shine = powr(fast::max(dot(n, half_angle), 0.0), mix(170.0, 5.0, mat_props.x * mat_props.x));
            float3 spec = (mix(float3(0.054999999701976776123046875), base, float3(mat_props.y)) * (1.0 - (0.7200000286102294921875 * mat_props.x))) * shine;
            float rim = powr(fast::clamp(1.0 - fast::max(dot(n, v), 0.0), 0.0, 1.0), 3.0);
            float _3168;
            if (_249.has_env_map != 0)
            {
                _3168 = 1.0;
            }
            else
            {
                _3168 = _249.ambient;
            }
            float amb_weight = _3168;
            float3 radiance = ((sky * (amb_weight * ao)) * base) + ((_249.light_color * (lit * _249.power)) * ((base * nl) + ((spec * nl) * 2.7999999523162841796875)));
            float3 param_47;
            float3 param_48;
            for (int li = 0; li < 32; li++)
            {
                if (li >= _249.punctual_light_count)
                {
                    break;
                }
                int param_45 = li;
                float3 param_46 = in.world_pos;
                bool _3229 = sample_punctual_light(param_45, param_46, param_47, param_48, _249);
                float3 pl_dir = param_47;
                float3 pl_rad = param_48;
                if (_3229)
                {
                    float nl_p = fast::max(dot(n, pl_dir), 0.0);
                    if (nl_p > 0.0)
                    {
                        float3 param_49 = pl_dir + v;
                        float3 param_50 = n;
                        float3 half_p = safe_normalize(param_49, param_50);
                        float shine_p = powr(fast::max(dot(n, half_p), 0.0), mix(170.0, 5.0, mat_props.x * mat_props.x));
                        float3 spec_p = (mix(float3(0.054999999701976776123046875), base, float3(mat_props.y)) * (1.0 - (0.7200000286102294921875 * mat_props.x))) * shine_p;
                        radiance += (pl_rad * ((base * nl_p) + ((spec_p * nl_p) * 2.7999999523162841796875)));
                    }
                }
            }
            radiance += ((sky * ((mat_props.y * (0.07999999821186065673828125 + (0.2800000011920928955078125 * rim))) * ao)) * base);
            radiance += emissive_term;
            hdr_pre_tonemap = fast::max(radiance, float3(0.0));
            rgb = powr(float3(1.0) - exp(-hdr_pre_tonemap), float3(0.4545454680919647216796875));
        }
        else
        {
            if (mat_props.z > 0.00999999977648258209228515625)
            {
                float eps = 0.014999999664723873138427734375;
                float3 p_scaled = in.world_pos * 24.0;
                float3 param_51 = p_scaled;
                float g0 = grain(param_51);
                float3 param_52 = p_scaled + float3(eps, 0.0, 0.0);
                float3 param_53 = p_scaled + float3(0.0, eps, 0.0);
                float3 param_54 = p_scaled + float3(0.0, 0.0, eps);
                float3 grad = float3(grain(param_52) - g0, grain(param_53) - g0, grain(param_54) - g0) / float3(eps);
                float3 param_55 = n - ((grad * mat_props.z) * 0.0350000001490116119384765625);
                float3 param_56 = n;
                n = safe_normalize(param_55, param_56);
                if (_249.coat_tex_flags.z == 0)
                {
                    float3 param_57 = n_coat - ((grad * mat_props.z) * 0.0350000001490116119384765625);
                    float3 param_58 = n_coat;
                    n_coat = safe_normalize(param_57, param_58);
                }
            }
            float roughness = fast::clamp(mat_props.x, 0.04500000178813934326171875, 0.9900000095367431640625);
            float metallic = fast::clamp(mat_props.y, 0.0, 1.0);
            float _3406;
            if (_249.trans_vol_tex_flags.x != 0)
            {
                _3406 = transmission_map.sample(transmission_mapSmplr, uv_trans).x;
            }
            else
            {
                _3406 = 1.0;
            }
            float trans = fast::clamp(_249.transmission_factor * _3406, 0.0, 1.0);
            float _3425;
            if (_249.trans_vol_tex_flags.y != 0)
            {
                _3425 = transmission_map.sample(transmission_mapSmplr, uv_thick).y;
            }
            else
            {
                _3425 = 1.0;
            }
            float vol_thick = fast::max(_249.thickness_factor * _3425, 0.0);
            float _3443;
            if (_249.dt_tex_flags.x != 0)
            {
                _3443 = transmission_map.sample(transmission_mapSmplr, uv_dt).w;
            }
            else
            {
                _3443 = 1.0;
            }
            float dt_fac = fast::clamp(_249.diffuse_transmission_factor * _3443, 0.0, 1.0);
            float3 _3461;
            if (_249.dt_tex_flags.y != 0)
            {
                float3 param_59 = float3(clearcoat_map.sample(clearcoat_mapSmplr, uv_dt_col).z, iridescence_map.sample(iridescence_mapSmplr, uv_dt_col).z, transmission_map.sample(transmission_mapSmplr, uv_dt_col).z);
                _3461 = srgb_to_linear(param_59);
            }
            else
            {
                _3461 = float3(1.0);
            }
            float3 dt_col = fast::clamp(_249.diffuse_transmission_color_factor * _3461, float3(0.0), float3(1.0));
            float3 _3487;
            if (vol_thick > 0.0)
            {
                _3487 = exp((-fast::max(float3(_249.volume_attenuation), float3(0.0))) * vol_thick);
            }
            else
            {
                _3487 = float3(1.0);
            }
            float3 dt_vol_atten = _3487;
            float3 dt_atten_col = dt_col * dt_vol_atten;
            float _3511;
            if (_249.irid_tex_flags.x != 0)
            {
                _3511 = iridescence_map.sample(iridescence_mapSmplr, uv_irid).x;
            }
            else
            {
                _3511 = 1.0;
            }
            float irid_fac = fast::clamp(_249.iridescence_factor * _3511, 0.0, 1.0);
            float _3526;
            if (_249.irid_tex_flags.y != 0)
            {
                _3526 = mix(_249.iridescence_thickness_range.x, _249.iridescence_thickness_range.y, iridescence_map.sample(iridescence_mapSmplr, uv_irid_thick).y);
            }
            else
            {
                _3526 = _249.iridescence_thickness_range.y;
            }
            float irid_nm = _3526;
            float f0_d = fast::clamp(_249.dielectric_f0, 0.0, 1.0);
            float _3555;
            if (_249.spec_tex_flags.y != 0)
            {
                _3555 = specular_map.sample(specular_mapSmplr, uv_spec).w;
            }
            else
            {
                _3555 = 1.0;
            }
            float spec_weight = fast::clamp(_249.specular_factor * _3555, 0.0, 1.0);
            float3 _3574;
            if (_249.spec_tex_flags.x != 0)
            {
                float3 param_60 = specular_map.sample(specular_mapSmplr, uv_spec_col).xyz;
                _3574 = srgb_to_linear(param_60);
            }
            else
            {
                _3574 = float3(1.0);
            }
            float3 spec_tint = fast::max(float3(_249.specular_color_factor) * _3574, float3(0.0));
            float3 _3592;
            if (_249.ior_value == 0.0)
            {
                _3592 = float3(1.0);
            }
            else
            {
                _3592 = fast::min(float3(f0_d) * spec_tint, float3(1.0)) * spec_weight;
            }
            float3 f0_dielectric_rgb = _3592;
            float f90_dielectric = (_249.ior_value == 0.0) ? 1.0 : spec_weight;
            float3 f0 = mix(f0_dielectric_rgb, base, float3(metallic));
            float f90 = mix(f90_dielectric, 1.0, metallic);
            float3 _3626;
            if (_249.sheen_tex_flags.x != 0)
            {
                float3 param_61 = sheen_map.sample(sheen_mapSmplr, uv_sheen_col).xyz;
                _3626 = srgb_to_linear(param_61);
            }
            else
            {
                _3626 = float3(1.0);
            }
            float3 sheen_col = fast::clamp(float3(_249.sheen_color_factor) * _3626, float3(0.0), float3(1.0));
            float _3647;
            if (_249.sheen_tex_flags.y != 0)
            {
                _3647 = sheen_map.sample(sheen_mapSmplr, uv_sheen_rough).w;
            }
            else
            {
                _3647 = 1.0;
            }
            float sheen_rough = fast::clamp(_249.sheen_roughness_factor * _3647, 0.070000000298023223876953125, 1.0);
            bool has_sheen = fast::max(sheen_col.x, fast::max(sheen_col.y, sheen_col.z)) > 9.9999997473787516355514526367188e-06;
            float aniso_val = fast::clamp(_249.anisotropy_strength, 0.0, 1.0);
            float2 aniso_dir = _249.anisotropy_rotation_cs;
            if (_249.has_anisotropy_map != 0)
            {
                float3 aniso_sample = anisotropy_map.sample(anisotropy_mapSmplr, uv_aniso).xyz;
                float2 raw_adir = (aniso_sample.xy * 2.0) - float2(1.0);
                float raw_alen2 = dot(raw_adir, raw_adir);
                float2 _3701;
                if (raw_alen2 > 9.9999999392252902907785028219223e-09)
                {
                    _3701 = raw_adir * rsqrt(raw_alen2);
                }
                else
                {
                    _3701 = float2(1.0, 0.0);
                }
                float2 unit_adir = _3701;
                aniso_dir = float2x2(float2(_249.anisotropy_rotation_cs.x, _249.anisotropy_rotation_cs.y), float2(-_249.anisotropy_rotation_cs.y, _249.anisotropy_rotation_cs.x)) * unit_adir;
                aniso_val = fast::clamp(aniso_val * aniso_sample.z, 0.0, 1.0);
            }
            float3 aniso_t = float3(1.0, 0.0, 0.0);
            float3 aniso_b = float3(0.0, 1.0, 0.0);
            if (aniso_val > 9.9999997473787516355514526367188e-05)
            {
                float3 param_62 = n;
                float3 param_63 = in.world_pos;
                float4 param_64 = in.world_tangent;
                int param_65 = 16;
                float2 param_66 = uv_aniso;
                float2 param_67 = aniso_dir;
                float3 param_68;
                float3 param_69;
                compute_anisotropy_basis(param_62, param_63, param_64, param_65, param_66, param_67, param_68, param_69, _249);
                aniso_t = param_68;
                aniso_b = param_69;
            }
            float ndv = fast::max(dot(n, v), 9.9999997473787516355514526367188e-05);
            float ndv_coat = fast::max(dot(n_coat, v), 9.9999997473787516355514526367188e-05);
            float3 r = reflect(-v, n);
            float3 r_spec = r;
            if (aniso_val > 9.9999997473787516355514526367188e-05)
            {
                float3 bent_t = cross(aniso_b, v);
                float3 param_70 = cross(bent_t, aniso_b);
                float3 param_71 = n;
                float3 bent_n = safe_normalize(param_70, param_71);
                float a_k = 1.0 - (aniso_val * (1.0 - roughness));
                float a_k2 = a_k * a_k;
                float3 param_72 = mix(bent_n, n, float3(a_k2 * a_k2));
                float3 param_73 = n;
                bent_n = safe_normalize(param_72, param_73);
                float3 r_aniso = reflect(-v, bent_n);
                float3 param_74 = mix(r_aniso, bent_n, float3(roughness * roughness));
                float3 param_75 = r;
                r_spec = safe_normalize(param_74, param_75);
            }
            float3 r_coat = reflect(-v, n_coat);
            float3 fill_dir = fast::normalize(float3(-_249.light_dir.x, -_249.light_dir.y, fast::max(0.319999992847442626953125, _249.light_dir.z * 0.64999997615814208984375)));
            bool _3847 = (dt_fac > 9.9999997473787516355514526367188e-06) && (vol_thick > 0.0);
            bool _3856;
            if (_3847)
            {
                _3856 = dot(-n, _249.light_dir) > 0.0;
            }
            else
            {
                _3856 = _3847;
            }
            float _3857;
            if (_3856)
            {
                float4 param_76 = _249.sun_matrix * float4(in.world_pos + (_249.light_dir * (vol_thick * 1.0499999523162841796875)), 1.0);
                float2 param_77 = float2(0.0);
                _3857 = visibility_point(param_76, param_77, _249, shadow_map, shadow_mapSmplr, caster_slope_map, caster_slope_mapSmplr);
            }
            else
            {
                _3857 = lit;
            }
            float lit_back = _3857;
            float3 param_78 = n;
            float3 param_79 = n_coat;
            float3 param_80 = v;
            float3 param_81 = _249.light_dir;
            float3 param_82 = (_249.light_color * _249.power) * lit;
            float3 param_83 = (_249.light_color * _249.power) * lit_back;
            float3 param_84 = base;
            float param_85 = roughness;
            float param_86 = metallic;
            float param_87 = trans;
            float param_88 = dt_fac;
            float3 param_89 = dt_atten_col;
            float3 param_90 = f0;
            float param_91 = f90;
            float3 param_92 = sheen_col;
            float param_93 = sheen_rough;
            bool param_94 = has_sheen;
            float param_95 = irid_fac;
            float param_96 = _249.iridescence_ior;
            float param_97 = irid_nm;
            float param_98 = aniso_val;
            float3 param_99 = aniso_t;
            float3 param_100 = aniso_b;
            float param_101 = coat_val;
            float param_102 = coat_rough;
            float3 radiance_1 = evaluate_pbr_light(param_78, param_79, param_80, param_81, param_82, param_83, param_84, param_85, param_86, param_87, param_88, param_89, param_90, param_91, param_92, param_93, param_94, param_95, param_96, param_97, param_98, param_99, param_100, param_101, param_102);
            float3 fill_rad = float3(_249.fill_color) * _249.fill_power;
            float3 param_103 = n;
            float3 param_104 = n_coat;
            float3 param_105 = v;
            float3 param_106 = fill_dir;
            float3 param_107 = fill_rad;
            float3 param_108 = fill_rad;
            float3 param_109 = base;
            float param_110 = roughness;
            float param_111 = metallic;
            float param_112 = trans;
            float param_113 = dt_fac;
            float3 param_114 = dt_atten_col;
            float3 param_115 = f0;
            float param_116 = f90;
            float3 param_117 = sheen_col;
            float param_118 = sheen_rough;
            bool param_119 = has_sheen;
            float param_120 = irid_fac;
            float param_121 = _249.iridescence_ior;
            float param_122 = irid_nm;
            float param_123 = aniso_val;
            float3 param_124 = aniso_t;
            float3 param_125 = aniso_b;
            float param_126 = coat_val;
            float param_127 = coat_rough;
            radiance_1 += evaluate_pbr_light(param_103, param_104, param_105, param_106, param_107, param_108, param_109, param_110, param_111, param_112, param_113, param_114, param_115, param_116, param_117, param_118, param_119, param_120, param_121, param_122, param_123, param_124, param_125, param_126, param_127);
            float3 param_130;
            float3 param_131;
            for (int li_1 = 0; li_1 < 32; li_1++)
            {
                if (li_1 >= _249.punctual_light_count)
                {
                    break;
                }
                int param_128 = li_1;
                float3 param_129 = in.world_pos;
                bool _4034 = sample_punctual_light(param_128, param_129, param_130, param_131, _249);
                float3 pl_dir_1 = param_130;
                float3 pl_rad_1 = param_131;
                if (_4034)
                {
                    float3 param_132 = n;
                    float3 param_133 = n_coat;
                    float3 param_134 = v;
                    float3 param_135 = pl_dir_1;
                    float3 param_136 = pl_rad_1;
                    float3 param_137 = pl_rad_1;
                    float3 param_138 = base;
                    float param_139 = roughness;
                    float param_140 = metallic;
                    float param_141 = trans;
                    float param_142 = dt_fac;
                    float3 param_143 = dt_atten_col;
                    float3 param_144 = f0;
                    float param_145 = f90;
                    float3 param_146 = sheen_col;
                    float param_147 = sheen_rough;
                    bool param_148 = has_sheen;
                    float param_149 = irid_fac;
                    float param_150 = _249.iridescence_ior;
                    float param_151 = irid_nm;
                    float param_152 = aniso_val;
                    float3 param_153 = aniso_t;
                    float3 param_154 = aniso_b;
                    float param_155 = coat_val;
                    float param_156 = coat_rough;
                    radiance_1 += evaluate_pbr_light(param_132, param_133, param_134, param_135, param_136, param_137, param_138, param_139, param_140, param_141, param_142, param_143, param_144, param_145, param_146, param_147, param_148, param_149, param_150, param_151, param_152, param_153, param_154, param_155, param_156);
                }
            }
            float param_157 = ndv;
            float3 param_158 = f0;
            float param_159 = roughness;
            float param_160 = f90;
            float3 f_ibl = fresnel_schlick_roughness_f90(param_157, param_158, param_159, param_160);
            if (irid_fac > 9.9999997473787516355514526367188e-05)
            {
                float _4112;
                if (coat_val > 0.001000000047497451305389404296875)
                {
                    _4112 = mix(1.0, 1.5, coat_val);
                }
                else
                {
                    _4112 = 1.0;
                }
                float outside_n_ibl = _4112;
                float param_161 = outside_n_ibl;
                float param_162 = _249.iridescence_ior;
                float param_163 = ndv;
                float param_164 = irid_nm;
                float3 param_165 = f0;
                float3 f_irid_ibl = eval_iridescence(param_161, param_162, param_163, param_164, param_165);
                f_ibl = mix(f_ibl, f_irid_ibl, float3(irid_fac));
            }
            float f_ibl_max = fast::clamp(fast::max(f_ibl.x, fast::max(f_ibl.y, f_ibl.z)), 0.0, 1.0);
            float3 non_spec_ibl = float3(1.0 - f_ibl_max) * (1.0 - metallic);
            float3 kd_ibl = (non_spec_ibl * (1.0 - trans)) * (1.0 - dt_fac);
            float3 kdt_ibl = (non_spec_ibl * (1.0 - trans)) * dt_fac;
            float3 kt_ibl = non_spec_ibl * trans;
            float _4175;
            if (has_sheen)
            {
                float param_166 = ndv;
                float param_167 = sheen_rough;
                _4175 = sheen_directional_albedo(param_166, param_167);
            }
            else
            {
                _4175 = 0.0;
            }
            float sheen_ibl_weight = _4175;
            float sheen_max = fast::max(sheen_col.x, fast::max(sheen_col.y, sheen_col.z));
            float _4196;
            if (has_sheen)
            {
                _4196 = fast::clamp(1.0 - (sheen_max * sheen_ibl_weight), 0.0, 1.0);
            }
            else
            {
                _4196 = 1.0;
            }
            float sheen_ibl_scale = _4196;
            float3 coat_atten = float3(1.0);
            float3 ibl;
            if (_249.has_env_map != 0)
            {
                float3 param_168 = n;
                float3 irr_env = sample_env_irradiance(param_168, _249, env_map, env_mapSmplr);
                float3 _4219;
                if (dt_fac > 9.9999997473787516355514526367188e-06)
                {
                    float3 param_169 = -n;
                    _4219 = sample_env_irradiance(param_169, _249, env_map, env_mapSmplr);
                }
                else
                {
                    _4219 = float3(0.0);
                }
                float3 back_irr_env = _4219;
                float3 param_170 = r_spec;
                float param_171 = roughness * _249.env_max_mip;
                float3 spec_env = sample_env_lod(param_170, param_171, _249, env_map, env_mapSmplr);
                float3 diff_ibl = ((kd_ibl * base) * irr_env) + ((kdt_ibl * dt_atten_col) * back_irr_env);
                ibl = (diff_ibl + (f_ibl * spec_env)) * sheen_ibl_scale;
                if (has_sheen)
                {
                    float3 param_172 = r;
                    float param_173 = mix(0.3499999940395355224609375, 0.89999997615814208984375, sheen_rough) * _249.env_max_mip;
                    float3 sheen_env = sample_env_lod(param_172, param_173, _249, env_map, env_mapSmplr);
                    ibl += ((sheen_col * sheen_ibl_weight) * mix(irr_env, sheen_env, float3(0.550000011920928955078125)));
                }
                if (coat_val > 0.001000000047497451305389404296875)
                {
                    float param_174 = ndv_coat;
                    float3 param_175 = float3(0.039999999105930328369140625);
                    float param_176 = coat_rough;
                    float param_177 = 1.0;
                    float3 coat_f = fresnel_schlick_roughness_f90(param_174, param_175, param_176, param_177) * coat_val;
                    float3 param_178 = r_coat;
                    float param_179 = coat_rough * _249.env_max_mip;
                    float3 coat_env = sample_env_lod(param_178, param_179, _249, env_map, env_mapSmplr);
                    ibl = (ibl * (float3(1.0) - coat_f)) + (coat_f * coat_env);
                    coat_atten = float3(1.0) - coat_f;
                }
            }
            else
            {
                float3 irr_env_1 = mix(float3(_249.horizon) * 0.2199999988079071044921875, (float3(_249.horizon) * 0.64999997615814208984375) + (float3(_249.fill_color) * 0.2800000011920928955078125), float3(0.5 + (0.5 * n.z)));
                float3 back_irr_env_1 = mix(float3(_249.horizon) * 0.2199999988079071044921875, (float3(_249.horizon) * 0.64999997615814208984375) + (float3(_249.fill_color) * 0.2800000011920928955078125), float3(0.5 - (0.5 * n.z)));
                float3 param_180 = r_spec;
                float param_181 = roughness;
                float3 param_182 = _249.light_dir;
                float3 param_183 = _249.light_color;
                float3 param_184 = fill_dir;
                float3 param_185 = float3(_249.fill_color);
                float3 spec_env_1 = sample_studio_ibl(param_180, param_181, param_182, param_183, param_184, param_185, _249);
                float3 diff_ibl_1 = ((kd_ibl * base) * irr_env_1) + ((kdt_ibl * dt_atten_col) * back_irr_env_1);
                ibl = ((diff_ibl_1 + (f_ibl * spec_env_1)) * fast::max(_249.ambient, 0.119999997317790985107421875)) * sheen_ibl_scale;
                if (has_sheen)
                {
                    float3 param_186 = r;
                    float param_187 = sheen_rough;
                    float3 param_188 = _249.light_dir;
                    float3 param_189 = _249.light_color;
                    float3 param_190 = fill_dir;
                    float3 param_191 = float3(_249.fill_color);
                    float3 sheen_env_1 = sample_studio_ibl(param_186, param_187, param_188, param_189, param_190, param_191, _249);
                    ibl += (((sheen_col * sheen_ibl_weight) * mix(irr_env_1, sheen_env_1, float3(0.550000011920928955078125))) * fast::max(_249.ambient * 1.25, 0.2199999988079071044921875));
                }
                if (coat_val > 0.001000000047497451305389404296875)
                {
                    float param_192 = ndv_coat;
                    float3 param_193 = float3(0.039999999105930328369140625);
                    float param_194 = coat_rough;
                    float param_195 = 1.0;
                    float3 coat_f_1 = fresnel_schlick_roughness_f90(param_192, param_193, param_194, param_195) * coat_val;
                    float3 param_196 = r_coat;
                    float param_197 = coat_rough;
                    float3 param_198 = _249.light_dir;
                    float3 param_199 = _249.light_color;
                    float3 param_200 = fill_dir;
                    float3 param_201 = float3(_249.fill_color);
                    float3 coat_env_1 = sample_studio_ibl(param_196, param_197, param_198, param_199, param_200, param_201, _249);
                    ibl = (ibl * (float3(1.0) - coat_f_1)) + ((coat_f_1 * coat_env_1) * fast::max(_249.ambient * 1.35000002384185791015625, 0.25));
                    coat_atten = float3(1.0) - coat_f_1;
                }
            }
            float3 transmitted_rad = float3(0.0);
            if (((trans > 0.0005000000237487256526947021484375) && (metallic < 0.999000012874603271484375)) && (f0_d < 0.99989998340606689453125))
            {
                float3 _4492;
                if (dot(n, v) >= 0.0)
                {
                    _4492 = n;
                }
                else
                {
                    _4492 = -n;
                }
                float3 n_refr = _4492;
                float grab_lod = (roughness * sqrt(roughness)) * _249.grab_max_mip;
                float2 base_grab_uv = gl_FragCoord.xy / fast::max(_249.viewport_px, float2(1.0));
                float fallback_depth = fast::clamp(length(_249.eye - in.world_pos) * 0.3499999940395355224609375, 0.180000007152557373046875, 2.5);
                float3 atten_pos = fast::max(float3(_249.volume_attenuation), float3(0.0));
                bool _4532 = _249.dispersion_factor > 9.9999997473787516355514526367188e-06;
                bool _4538;
                if (_4532)
                {
                    _4538 = _249.ior_value > 1.0;
                }
                else
                {
                    _4538 = _4532;
                }
                if (_4538)
                {
                    float half_spread = ((_249.ior_value - 1.0) * 0.02500000037252902984619140625) * _249.dispersion_factor;
                    float3 iors = fast::max(float3(_249.ior_value - half_spread, _249.ior_value, _249.ior_value + half_spread), float3(1.0));
                    float3 bg_disp = float3(0.0);
                    float3 vol_trans_disp = float3(1.0);
                    float3 _4588;
                    float _4606;
                    float _4637;
                    float3 _4689;
                    for (int c = 0; c < 3; c++)
                    {
                        float eta_c = 1.0 / iors[c];
                        float3 refr_c = refract(-v, n_refr, eta_c);
                        if (dot(refr_c, refr_c) < 9.9999999747524270787835121154785e-07)
                        {
                            _4588 = r;
                        }
                        else
                        {
                            _4588 = fast::normalize(refr_c);
                        }
                        refr_c = _4588;
                        float cos_t_c = fast::max(dot(-n_refr, refr_c), 0.20000000298023223876953125);
                        if (vol_thick > 0.0)
                        {
                            _4606 = vol_thick / cos_t_c;
                        }
                        else
                        {
                            _4606 = 0.0;
                        }
                        float path_c = _4606;
                        if (path_c > 0.0)
                        {
                            vol_trans_disp[c] = exp((-atten_pos[c]) * path_c);
                        }
                        if (_249.has_scene_grab != 0)
                        {
                            float2 uv_c = base_grab_uv;
                            if (vol_thick > 0.0)
                            {
                                _4637 = fast::clamp(path_c, 0.0199999995529651641845703125, 4.0);
                            }
                            else
                            {
                                _4637 = fallback_depth;
                            }
                            float depth_c = _4637;
                            float4 clip_c = _249.camera_matrix * float4(in.world_pos + (refr_c * depth_c), 1.0);
                            if (clip_c.w > 9.9999997473787516355514526367188e-06)
                            {
                                uv_c = fast::clamp(((clip_c.xy / float2(clip_c.w)) * 0.5) + float2(0.5), float2(0.00200000009499490261077880859375), float2(0.99800002574920654296875));
                            }
                            float3 srgb_c = scene_grab_map.sample(scene_grab_mapSmplr, uv_c, level(grab_lod)).xyz;
                            if (_249._ubo_hdr_linear_output != 0)
                            {
                                _4689 = fast::max(srgb_c, float3(0.0));
                            }
                            else
                            {
                                float3 param_202 = srgb_c;
                                float3 param_203 = srgb_to_linear(param_202);
                                _4689 = inverse_aces_filmic(param_203);
                            }
                            float3 lin_c = _4689 / float3(fast::max(_249.exposure, 9.9999997473787516355514526367188e-05));
                            bg_disp[c] = lin_c[c];
                        }
                        else
                        {
                            if (_249.has_env_map != 0)
                            {
                                float3 param_204 = refr_c;
                                float param_205 = roughness * _249.env_max_mip;
                                bg_disp[c] = sample_env_lod(param_204, param_205, _249, env_map, env_mapSmplr)[c];
                            }
                            else
                            {
                                float3 param_206 = refr_c;
                                float param_207 = roughness;
                                float3 param_208 = _249.light_dir;
                                float3 param_209 = _249.light_color;
                                float3 param_210 = fill_dir;
                                float3 param_211 = float3(_249.fill_color);
                                bg_disp[c] = (sample_studio_ibl(param_206, param_207, param_208, param_209, param_210, param_211, _249) * fast::max(_249.ambient, 0.119999997317790985107421875))[c];
                            }
                        }
                    }
                    transmitted_rad = ((((kt_ibl * sheen_ibl_scale) * coat_atten) * base) * vol_trans_disp) * bg_disp;
                }
                else
                {
                    float _4773;
                    if (_249.ior_value > 1.0)
                    {
                        _4773 = 1.0 / _249.ior_value;
                    }
                    else
                    {
                        _4773 = 1.0;
                    }
                    float eta = _4773;
                    float3 refr_dir = refract(-v, n_refr, eta);
                    if (dot(refr_dir, refr_dir) < 9.9999999747524270787835121154785e-07)
                    {
                        refr_dir = r;
                    }
                    else
                    {
                        refr_dir = fast::normalize(refr_dir);
                    }
                    float cos_theta_t = fast::max(dot(-n_refr, refr_dir), 0.20000000298023223876953125);
                    float _4806;
                    if (vol_thick > 0.0)
                    {
                        _4806 = vol_thick / cos_theta_t;
                    }
                    else
                    {
                        _4806 = 0.0;
                    }
                    float vol_path = _4806;
                    float3 _4817;
                    if (vol_path > 0.0)
                    {
                        _4817 = exp((-atten_pos) * vol_path);
                    }
                    else
                    {
                        _4817 = float3(1.0);
                    }
                    float3 vol_transmittance = _4817;
                    float3 bg_linear;
                    if (_249.has_scene_grab != 0)
                    {
                        float2 grab_uv = base_grab_uv;
                        float _4837;
                        if (vol_thick > 0.0)
                        {
                            _4837 = fast::clamp(vol_path, 0.0199999995529651641845703125, 4.0);
                        }
                        else
                        {
                            _4837 = fallback_depth;
                        }
                        float refr_depth = _4837;
                        float4 refr_clip = _249.camera_matrix * float4(in.world_pos + (refr_dir * refr_depth), 1.0);
                        if (refr_clip.w > 9.9999997473787516355514526367188e-06)
                        {
                            float2 proj_uv = ((refr_clip.xy / float2(refr_clip.w)) * 0.5) + float2(0.5);
                            grab_uv = fast::clamp(proj_uv, float2(0.00200000009499490261077880859375), float2(0.99800002574920654296875));
                        }
                        float3 grab_srgb = scene_grab_map.sample(scene_grab_mapSmplr, grab_uv, level(grab_lod)).xyz;
                        float3 _4885;
                        if (_249._ubo_hdr_linear_output != 0)
                        {
                            _4885 = fast::max(grab_srgb, float3(0.0));
                        }
                        else
                        {
                            float3 param_212 = grab_srgb;
                            float3 param_213 = srgb_to_linear(param_212);
                            _4885 = inverse_aces_filmic(param_213);
                        }
                        bg_linear = _4885 / float3(fast::max(_249.exposure, 9.9999997473787516355514526367188e-05));
                    }
                    else
                    {
                        if (_249.has_env_map != 0)
                        {
                            float3 param_214 = refr_dir;
                            float param_215 = roughness * _249.env_max_mip;
                            bg_linear = sample_env_lod(param_214, param_215, _249, env_map, env_mapSmplr);
                        }
                        else
                        {
                            float3 param_216 = refr_dir;
                            float param_217 = roughness;
                            float3 param_218 = _249.light_dir;
                            float3 param_219 = _249.light_color;
                            float3 param_220 = fill_dir;
                            float3 param_221 = float3(_249.fill_color);
                            bg_linear = sample_studio_ibl(param_216, param_217, param_218, param_219, param_220, param_221, _249) * fast::max(_249.ambient, 0.119999997317790985107421875);
                        }
                    }
                    transmitted_rad = ((((kt_ibl * sheen_ibl_scale) * coat_atten) * base) * vol_transmittance) * bg_linear;
                }
            }
            radiance_1 += (((ibl * ao) + transmitted_rad) + emissive_term);
            hdr_pre_tonemap = fast::clamp(fast::max(radiance_1 * _249.exposure, float3(0.0)), float3(0.0), float3(65000.0));
            float3 param_222 = hdr_pre_tonemap;
            float3 mapped = aces_filmic(param_222);
            rgb = powr(mapped, float3(0.4545454680919647216796875));
        }
    }
    float fog_factor = exp((-_249.fog_density) * length(_249.eye - in.world_pos));
    float out_a = (_249.alpha_mode == 2) ? frag_alpha : 1.0;
    if (_249._ubo_hdr_linear_output != 0)
    {
        bool _4996 = _249.has_env_map != 0;
        bool _5003;
        if (_4996)
        {
            _5003 = _249.env_background_on != 0;
        }
        else
        {
            _5003 = _4996;
        }
        bool _5009;
        if (_5003)
        {
            _5009 = _249.fog_density > 0.0;
        }
        else
        {
            _5009 = _5003;
        }
        float3 fog_lin;
        if (_5009)
        {
            float3 param_223 = -v;
            float param_224 = fast::max(_249.env_max_mip * 0.3499999940395355224609375, 0.0);
            float3 fog_hdr = sample_env_lod(param_223, param_224, _249, env_map, env_mapSmplr);
            float3 _5026;
            if (_249._ubo_pbr_enabled != 0)
            {
                _5026 = fast::max(fog_hdr * _249.exposure, float3(0.0));
            }
            else
            {
                _5026 = fast::max(fog_hdr, float3(0.0));
            }
            fog_lin = _5026;
        }
        else
        {
            float3 h_lin = powr(fast::clamp(float3(_249.horizon), float3(0.0), float3(0.98500001430511474609375)), float3(2.2000000476837158203125));
            float3 _5048;
            if (_249._ubo_pbr_enabled != 0)
            {
                float3 param_225 = h_lin;
                _5048 = inverse_aces_filmic(param_225);
            }
            else
            {
                _5048 = -log(fast::max(float3(1.0) - h_lin, float3(9.9999997473787516355514526367188e-05)));
            }
            fog_lin = _5048;
        }
        float3 hdr_out = mix(fog_lin, hdr_pre_tonemap, float3(fog_factor));
        bool _5070 = !(_249._ubo_mirror_pass != 0);
        bool _5076;
        if (_5070)
        {
            _5076 = _249._ubo_mirror_enabled != 0;
        }
        else
        {
            _5076 = _5070;
        }
        bool _5081;
        if (_5076)
        {
            _5081 = in.reflectivity > 0.0;
        }
        else
        {
            _5081 = _5076;
        }
        if (_5081)
        {
            float2 pos = in.world_pos.xy;
            float d = length(_249.eye - in.world_pos);
            float w1 = sin(((pos.y * 4.30000019073486328125) + (pos.x * 0.689999997615814208984375)) + (_249.surface_time * 1.39999997615814208984375));
            float w2 = sin(((pos.y * 11.69999980926513671875) - (pos.x * 1.39999997615814208984375)) - (_249.surface_time * 1.85000002384185791015625));
            float2 uv = gl_FragCoord.xy / _249.viewport_px;
            float2 ripple = float2(0.00179999996908009052276611328125 * (w1 + (w2 * 0.439999997615814208984375)), 0.0052000000141561031341552734375 * (w1 + (w2 * 0.62000000476837158203125))) / float2(1.0 + (0.02500000037252902984619140625 * d));
            float3 reflected = mirror_map.sample(mirror_mapSmplr, fast::clamp(uv + ripple, float2(0.00200000009499490261077880859375), float2(0.99800002574920654296875))).xyz;
            float3 refl_lin = powr(fast::clamp(reflected, float3(0.0), float3(0.98500001430511474609375)), float3(2.2000000476837158203125));
            float3 _5167;
            if (_249._ubo_pbr_enabled != 0)
            {
                float3 param_226 = refl_lin;
                _5167 = inverse_aces_filmic(param_226);
            }
            else
            {
                _5167 = -log(fast::max(float3(1.0) - refl_lin, float3(9.9999997473787516355514526367188e-05)));
            }
            float3 refl_hdr = _5167;
            float grazing = powr(fast::clamp(1.0 - abs(dot(n, v)), 0.0, 1.0), 2.0);
            hdr_out = mix(hdr_out, refl_hdr, float3(in.reflectivity * (0.20000000298023223876953125 + (0.790000021457672119140625 * grazing))));
        }
        out.out_color = float4(fast::clamp(hdr_out, float3(0.0), float3(65000.0)), out_a);
        return out;
    }
    float3 fog_color = float3(_249.horizon);
    bool _5213 = _249.has_env_map != 0;
    bool _5219;
    if (_5213)
    {
        _5219 = _249.env_background_on != 0;
    }
    else
    {
        _5219 = _5213;
    }
    bool _5225;
    if (_5219)
    {
        _5225 = _249.fog_density > 0.0;
    }
    else
    {
        _5225 = _5219;
    }
    if (_5225)
    {
        float3 param_227 = -v;
        float param_228 = fast::max(_249.env_max_mip * 0.3499999940395355224609375, 0.0);
        float3 fog_hdr_1 = sample_env_lod(param_227, param_228, _249, env_map, env_mapSmplr);
        float3 _5241;
        if (_249._ubo_pbr_enabled != 0)
        {
            float3 param_229 = fog_hdr_1 * _249.exposure;
            _5241 = powr(aces_filmic(param_229), float3(0.4545454680919647216796875));
        }
        else
        {
            _5241 = powr(float3(1.0) - exp((-fog_hdr_1) * _249.exposure), float3(0.4545454680919647216796875));
        }
        fog_color = _5241;
    }
    rgb = mix(fog_color, rgb, float3(fog_factor));
    bool _5270 = !(_249._ubo_mirror_pass != 0);
    bool _5276;
    if (_5270)
    {
        _5276 = _249._ubo_mirror_enabled != 0;
    }
    else
    {
        _5276 = _5270;
    }
    bool _5281;
    if (_5276)
    {
        _5281 = in.reflectivity > 0.0;
    }
    else
    {
        _5281 = _5276;
    }
    if (_5281)
    {
        float2 pos_1 = in.world_pos.xy;
        float d_1 = length(_249.eye - in.world_pos);
        float w1_1 = sin(((pos_1.y * 4.30000019073486328125) + (pos_1.x * 0.689999997615814208984375)) + (_249.surface_time * 1.39999997615814208984375));
        float w2_1 = sin(((pos_1.y * 11.69999980926513671875) - (pos_1.x * 1.39999997615814208984375)) - (_249.surface_time * 1.85000002384185791015625));
        float2 uv_1 = gl_FragCoord.xy / _249.viewport_px;
        float2 ripple_1 = float2(0.00179999996908009052276611328125 * (w1_1 + (w2_1 * 0.439999997615814208984375)), 0.0052000000141561031341552734375 * (w1_1 + (w2_1 * 0.62000000476837158203125))) / float2(1.0 + (0.02500000037252902984619140625 * d_1));
        float3 reflected_1 = mirror_map.sample(mirror_mapSmplr, fast::clamp(uv_1 + ripple_1, float2(0.00200000009499490261077880859375), float2(0.99800002574920654296875))).xyz;
        float grazing_1 = powr(fast::clamp(1.0 - abs(dot(n, v)), 0.0, 1.0), 2.0);
        rgb = mix(rgb, reflected_1, float3(in.reflectivity * (0.20000000298023223876953125 + (0.790000021457672119140625 * grazing_1))));
    }
    out.out_color = float4(rgb, out_a);
    return out;
}

