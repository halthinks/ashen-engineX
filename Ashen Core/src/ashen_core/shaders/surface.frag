#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.9) from Ashen Core 0.1.0rc6: added KHR_materials_diffuse_transmission subsurface scattering in 16 samplers, added KHR_materials_anisotropy brushed metal GGX & KHR_materials_dispersion Abbe chromatic refraction, added KHR_materials_volume Beer-Lambert volumetric refraction, KHR_materials_iridescence Belcour & Barla thin-film Airy interference, KHR_materials_unlit, added Cook-Torrance GGX PBR, MikkTSpace VEC4 TANGENT normal mapping, KHR_materials_ior + KHR_materials_transmission dielectric glass refraction, KHR_materials_sheen Charlie microfiber cloth & KHR_materials_specular dielectric F0/F90 tinting, dual-normal clearcoat + KHR_materials_clearcoat/emissive_strength, KHR_lights_punctual directional/point/spot lights, TEXCOORD_0/1 AO/PBR/KHR_texture_transform textures, HDR equirectangular IBL, and ACES filmic tone mapping.
in vec3 world_pos;
in vec3 world_normal;
in vec2 tex_uv;
in vec2 tex_uv1;
in vec4 world_tangent;
in vec3 albedo;
in vec3 material;
in float reflectivity;
in float clearcoat;
in float clearcoat_roughness;
in vec3 emissive_rgb;
uniform sampler2D mirror_map;
uniform bool mirror_pass, mirror_enabled;
uniform float plane_z, surface_time;
uniform vec2 viewport_px;
centroid in vec4 light_clip;
uniform sampler2D caster_slope_map;
uniform sampler2D shadow_map;
uniform sampler2D base_color_map;
uniform sampler2D metallic_roughness_map;
uniform sampler2D normal_map;
uniform sampler2D emissive_map;
uniform sampler2D anisotropy_map;
uniform sampler2D env_map;
uniform mat4 camera_matrix;
uniform mat4 sun_matrix;
uniform sampler2D clearcoat_map;
uniform sampler2D iridescence_map;
uniform sampler2D clearcoat_normal_map;
uniform sampler2D transmission_map;
uniform sampler2D scene_grab_map;
uniform sampler2D sheen_map;
uniform sampler2D specular_map;
uniform ivec4 tex_flags;
uniform ivec3 coat_tex_flags;
uniform ivec2 sheen_tex_flags;
uniform ivec2 spec_tex_flags;
uniform ivec2 trans_vol_tex_flags;
uniform ivec2 irid_tex_flags;
uniform ivec2 dt_tex_flags;
uniform int has_occlusion_map;
uniform int has_anisotropy_map;
uniform int has_scene_grab;
uniform int is_unlit;
uniform float grab_max_mip;
uniform float ior_value;
uniform float dielectric_f0;
uniform float transmission_factor;
uniform float thickness_factor;
uniform vec3 volume_attenuation;
uniform float iridescence_factor;
uniform float iridescence_ior;
uniform vec2 iridescence_thickness_range;
uniform float anisotropy_strength;
uniform vec2 anisotropy_rotation_cs;
uniform float dispersion_factor;
uniform float diffuse_transmission_factor;
uniform vec3 diffuse_transmission_color_factor;
uniform vec3 sheen_color_factor;
uniform float sheen_roughness_factor;
uniform float specular_factor;
uniform vec3 specular_color_factor;
uniform int has_env_map;
uniform int env_background_on;
uniform float env_intensity;
uniform float env_rot_rad;
uniform float env_max_mip;
uniform vec4 uv_mat[19];
uniform vec2 uv_off[19];
uniform int uv_set[19];
uniform float normal_scale;
uniform float clearcoat_normal_scale;
uniform float occlusion_strength;
uniform int alpha_mode;
uniform float base_alpha;
uniform float alpha_cutoff;
uniform vec3 light_dir, light_color, eye, horizon;
uniform float power, ambient, fog_density;
uniform bool shadows_on;
uniform bool pbr_enabled;
uniform bool hdr_linear_output;
uniform float exposure;
uniform vec3 fill_color;
uniform float fill_power;
const int MAX_PUNCTUAL_LIGHTS = 32;
uniform int punctual_light_count;
uniform vec4 punctual_pos_type[MAX_PUNCTUAL_LIGHTS];
uniform vec4 punctual_dir_range[MAX_PUNCTUAL_LIGHTS];
uniform vec4 punctual_color_scale[MAX_PUNCTUAL_LIGHTS];
uniform vec4 punctual_spot_offset[MAX_PUNCTUAL_LIGHTS];
out vec4 out_color;

const float PI = 3.14159265359;

vec3 safe_normalize(vec3 x, vec3 fallback) {
    float len2 = dot(x, x);
    return len2 > 1e-12 ? x * inversesqrt(len2) : fallback;
}

vec2 slot_uv(int slot) {
    vec2 raw = (uv_set[slot] != 0) ? tex_uv1 : tex_uv;
    vec4 m = uv_mat[slot];
    vec2 t = uv_off[slot];
    return vec2(m.x * raw.x + m.y * raw.y + t.x, m.z * raw.x + m.w * raw.y + t.y);
}

vec2 env_dir_uv(vec3 dir) {
    float phi = atan(dir.y, dir.x) - env_rot_rad;
    return vec2(fract(phi / (2.0 * PI) + 0.5), acos(clamp(dir.z, -1.0, 1.0)) / PI);
}

vec3 sample_env_lod(vec3 dir, float lod) {
    return max(textureLod(env_map, env_dir_uv(dir), lod).rgb * env_intensity, vec3(0.0));
}

vec3 sample_env_irradiance(vec3 n) {
    float irr_lod = max(env_max_mip - 2.0, 0.0);
    vec3 up_ref = abs(n.z) > 0.92 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
    vec3 t1 = safe_normalize(cross(up_ref, n), vec3(1.0, 0.0, 0.0));
    vec3 t2 = cross(n, t1);
    vec3 sum = sample_env_lod(n, irr_lod) * 0.36;
    sum += sample_env_lod(safe_normalize(n + t1, n), irr_lod) * 0.16;
    sum += sample_env_lod(safe_normalize(n - t1, n), irr_lod) * 0.16;
    sum += sample_env_lod(safe_normalize(n + t2, n), irr_lod) * 0.16;
    sum += sample_env_lod(safe_normalize(n - t2, n), irr_lod) * 0.16;
    return sum;
}

vec3 srgb_to_linear(vec3 c) {
    vec3 clamped = clamp(c, vec3(0.0), vec3(1.0));
    vec3 lo = clamped / 12.92;
    vec3 hi = pow((clamped + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), clamped));
}

vec3 perturb_normal_cotangent(vec3 n, vec3 p, vec2 uv, vec3 map_ts, float scale) {
    vec3 dp1 = dFdx(p);
    vec3 dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, n);
    vec3 dp1perp = cross(n, dp1);
    vec3 t = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 b = dp2perp * duv1.y + dp1perp * duv2.y;
    float max_len2 = max(dot(t, t), dot(b, b));
    if (max_len2 <= 1e-12 || any(isnan(t)) || any(isnan(b))) {
        return n;
    }
    float invmax = inversesqrt(max_len2);
    mat3 tbn = mat3(t * invmax, b * invmax, n);
    vec3 ts = vec3(map_ts.xy * scale, max(map_ts.z, 1e-3));
    return safe_normalize(tbn * ts, n);
}

vec3 perturb_normal_mikkt(vec3 n, vec3 p, vec4 v_tan, int slot, vec2 uv, vec3 map_rgb, float scale) {
    if (abs(v_tan.w) >= 0.5 && uv_set[slot] == 0) {
        vec3 t_ortho = v_tan.xyz - n * dot(n, v_tan.xyz);
        float t_len2 = dot(t_ortho, t_ortho);
        vec4 m = uv_mat[slot];
        float det_uv = m.x * m.w - m.y * m.z;
        if (t_len2 > 1e-12 && abs(det_uv) > 1e-8 && !any(isnan(t_ortho))) {
            vec3 t0 = t_ortho * inversesqrt(t_len2);
            vec3 b0 = cross(n, t0) * (v_tan.w < 0.0 ? -1.0 : 1.0);
            float inv_det = 1.0 / det_uv;
            vec3 t_rot = safe_normalize((m.w * t0 + m.z * b0) * inv_det, t0);
            vec3 b_rot = safe_normalize((m.y * t0 + m.x * b0) * inv_det, b0);
            vec3 ts_mikk = vec3(
                (map_rgb.x * 2.0 - 1.0) * scale,
                (map_rgb.y * 2.0 - 1.0) * scale,
                max(map_rgb.z * 2.0 - 1.0, 1e-3)
            );
            return safe_normalize(t_rot * ts_mikk.x + b_rot * ts_mikk.y + n * ts_mikk.z, n);
        }
    }
    vec3 map_ts = vec3(map_rgb.x * 2.0 - 1.0, -(map_rgb.y * 2.0 - 1.0), map_rgb.z * 2.0 - 1.0);
    return perturb_normal_cotangent(n, p, uv, map_ts, scale);
}

void compute_anisotropy_basis(
    vec3 n, vec3 p, vec4 v_tan, int slot, vec2 uv, vec2 dir_xy,
    out vec3 out_t, out vec3 out_b
) {
    vec3 t_base;
    vec3 b_base;
    bool resolved = false;
    if (abs(v_tan.w) >= 0.5 && uv_set[slot] == 0) {
        vec3 t_ortho = v_tan.xyz - n * dot(n, v_tan.xyz);
        float t_len2 = dot(t_ortho, t_ortho);
        vec4 m = uv_mat[slot];
        float det_uv = m.x * m.w - m.y * m.z;
        if (t_len2 > 1e-12 && abs(det_uv) > 1e-8 && !any(isnan(t_ortho))) {
            vec3 t0 = t_ortho * inversesqrt(t_len2);
            vec3 b0 = cross(n, t0) * (v_tan.w < 0.0 ? -1.0 : 1.0);
            float inv_det = 1.0 / det_uv;
            t_base = safe_normalize((m.w * t0 + m.z * b0) * inv_det, t0);
            b_base = safe_normalize((m.y * t0 + m.x * b0) * inv_det, b0);
            resolved = true;
        }
    }
    if (!resolved) {
        vec3 dp1 = dFdx(p);
        vec3 dp2 = dFdy(p);
        vec2 duv1 = dFdx(uv);
        vec2 duv2 = dFdy(uv);
        vec3 dp2perp = cross(dp2, n);
        vec3 dp1perp = cross(n, dp1);
        vec3 t_cot = dp2perp * duv1.x + dp1perp * duv2.x;
        vec3 b_cot = -(dp2perp * duv1.y + dp1perp * duv2.y);
        if (dot(t_cot, t_cot) > 1e-12 && !any(isnan(t_cot))) {
            t_base = normalize(t_cot - n * dot(n, t_cot));
            b_base = (dot(b_cot, b_cot) > 1e-12 && !any(isnan(b_cot)))
                ? safe_normalize(b_cot - n * dot(n, b_cot), cross(n, t_base))
                : cross(n, t_base);
            resolved = true;
        }
    }
    if (!resolved) {
        vec3 up_ref = abs(n.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        t_base = safe_normalize(cross(up_ref, n), vec3(1.0, 0.0, 0.0));
        b_base = cross(n, t_base);
    }
    vec3 rot_t = t_base * dir_xy.x + b_base * dir_xy.y;
    rot_t = rot_t - n * dot(n, rot_t);
    out_t = safe_normalize(rot_t, t_base);
    out_b = safe_normalize(cross(n, out_t), b_base);
}

float grain(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f*f*(3.0-2.0*f);
    float result = 0.0;
    for (int i = 0; i < 8; ++i) {
        vec3 o = vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        vec3 k = mix(1.0-f, f, o);
        vec3 h = fract((cell+o)*vec3(.1031,.11369,.13787));
        h += dot(h,h.yzx+19.19);
        result += k.x*k.y*k.z*fract((h.x+h.y)*h.z);
    }
    return result;
}

float visibility_point(vec4 clip_pos, vec2 depthPerTexel) {
    float safe_w = abs(clip_pos.w) > 1e-6 ? clip_pos.w : 1.0;
    vec3 uv = clip_pos.xyz / safe_w * 0.5 + 0.5;
    if (!shadows_on || abs(clip_pos.w) <= 1e-6 || any(lessThan(uv, vec3(0))) || any(greaterThan(uv, vec3(1))))
        return 1.0;
    ivec2 size = textureSize(shadow_map, 0);
    vec2 texelPosition = uv.xy * vec2(size);
    ivec2 center = ivec2(floor(texelPosition));
    float raster_ulp = 1.25e-8 * float(max(size.x, size.y));
    float tolerance = 0.000002 + raster_ulp + min(dot(abs(depthPerTexel), vec2(1.0 / 128.0)), 0.00008);
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 texel = center + ivec2(i, j);
            if (any(lessThan(texel, ivec2(0))) || any(greaterThanEqual(texel, size))) {
                sum += 1.0;
                continue;
            }
            vec2 delta = vec2(texel) + 0.5 - texelPosition;
            vec2 casterSlope = texelFetch(caster_slope_map, texel, 0).rg;
            float offset = min(dot(depthPerTexel, delta), dot(casterSlope, delta));
            float receiverDepth = clamp(uv.z + offset, 0.0, 1.0);
            sum += step(receiverDepth - tolerance, texelFetch(shadow_map, texel, 0).r);
        }
    }
    return sum / 9.0;
}

float visibility() {
    float safe_w = abs(light_clip.w) > 1e-6 ? light_clip.w : 1.0;
    vec3 uv = light_clip.xyz / safe_w * 0.5 + 0.5;
    vec3 plane = cross(dFdx(uv), dFdy(uv));
    ivec2 size = textureSize(shadow_map, 0);
    vec2 depthPerTexel = vec2(0);
    if (abs(plane.z) > 1e-6 * length(plane))
        depthPerTexel = -plane.xy / plane.z / vec2(size);
    return visibility_point(light_clip, depthPerTexel);
}

float distribution_ggx(float ndh, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

float geometry_schlick_ggx(float ndv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndv / max(ndv * (1.0 - k) + k, 1e-5);
}

float geometry_smith(float ndv, float ndl, float roughness) {
    return geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
}

float distribution_ggx_anisotropic(float ndh, float tdh, float bdh, float at, float ab) {
    float a2 = at * ab;
    vec3 f = vec3(ab * tdh, at * bdh, a2 * ndh);
    float f2 = max(dot(f, f), 1e-10);
    float w2 = a2 / f2;
    return (a2 * w2 * w2) / PI;
}

float visibility_ggx_anisotropic(
    float ndl, float ndv, float bdv, float tdv, float tdl, float bdl, float at, float ab
) {
    float ggx_v = ndl * length(vec3(at * tdv, ab * bdv, ndv));
    float ggx_l = ndv * length(vec3(at * tdl, ab * bdl, ndl));
    return min(0.5 / max(ggx_v + ggx_l, 1e-4), 2500.0);
}

vec3 fresnel_schlick_f90(float cos_theta, vec3 f0, float f90) {
    return f0 + (vec3(f90) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness_f90(float cos_theta, vec3 f0, float roughness, float f90) {
    return f0 + (max(vec3(f90 * (1.0 - roughness)), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float distribution_charlie(float sheen_roughness, float ndh) {
    float alpha = max(sheen_roughness * sheen_roughness, 0.0049);
    float inv_alpha = 1.0 / alpha;
    float cos2h = ndh * ndh;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / (2.0 * PI);
}

float visibility_sheen(float ndl, float ndv) {
    return clamp(1.0 / max(4.0 * (ndl + ndv - ndl * ndv), 1e-4), 0.0, 4.0);
}

float sheen_directional_albedo(float cos_theta, float sheen_roughness) {
    float c = 1.0 - clamp(cos_theta, 0.0, 1.0);
    float c3 = c * c * c;
    float r = clamp(sheen_roughness, 0.07, 1.0);
    return clamp(0.04 * r + (0.42 + 0.35 * (1.0 - r)) * c3, 0.0, 1.0);
}

const mat3 XYZ_TO_REC709 = mat3(
     3.2404542, -0.9692660,  0.0556434,
    -1.5371385,  1.8760108, -0.2040259,
    -0.4985314,  0.0415560,  1.0572252
);

vec3 ior_to_f0_vec(vec3 n_t, float n_i) {
    vec3 num = n_t - vec3(n_i);
    vec3 den = max(n_t + vec3(n_i), vec3(1e-4));
    vec3 r = num / den;
    return r * r;
}

vec3 f0_to_ior_vec(vec3 f0_in) {
    vec3 s = sqrt(clamp(f0_in, vec3(0.0), vec3(0.9999)));
    return (vec3(1.0) + s) / max(vec3(1.0) - s, vec3(1e-4));
}

vec3 eval_iridescence_sensitivity(float opd, vec3 shift) {
    float phase = 2.0 * PI * opd * 1.0e-9;
    vec3 val = vec3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    vec3 pos = vec3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    vec3 var = vec3(4.3278e+09, 9.3046e+09, 6.6121e+09);
    vec3 xyz = val * sqrt(2.0 * PI * var) * cos(pos * phase + shift) * exp(-phase * phase * var);
    xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09)
           * cos(2.2399e+06 * phase + shift.x)
           * exp(-4.5282e+09 * phase * phase);
    return xyz / 1.0685e-7;
}

vec3 eval_iridescence(float outside_ior, float eta2, float cos_theta1, float thin_film_nm, vec3 base_f0) {
    float eff_ior = mix(outside_ior, eta2, smoothstep(0.0, 0.03, thin_film_nm));
    float ratio = outside_ior / max(eff_ior, 1.0);
    float sin_theta2_sq = ratio * ratio * (1.0 - cos_theta1 * cos_theta1);
    float cos_theta2_sq = 1.0 - sin_theta2_sq;
    if (cos_theta2_sq < 0.0) {
        return vec3(1.0);
    }
    float cos_theta2 = sqrt(cos_theta2_sq);

    float r0_12 = ((eff_ior - outside_ior) / max(eff_ior + outside_ior, 1e-4));
    r0_12 = r0_12 * r0_12;
    float r12 = clamp(r0_12 + (1.0 - r0_12) * pow(clamp(1.0 - cos_theta1, 0.0, 1.0), 5.0), 0.0, 1.0);
    float t121 = 1.0 - r12;
    float phi12 = (eff_ior < outside_ior) ? PI : 0.0;
    float phi21 = PI - phi12;

    vec3 base_ior = f0_to_ior_vec(clamp(base_f0, vec3(0.0), vec3(0.9999)));
    vec3 r0_23 = ior_to_f0_vec(base_ior, eff_ior);
    vec3 r23 = clamp(fresnel_schlick_f90(cos_theta2, r0_23, 1.0), vec3(0.0), vec3(1.0));
    vec3 phi23 = vec3(
        (base_ior.r < eff_ior) ? PI : 0.0,
        (base_ior.g < eff_ior) ? PI : 0.0,
        (base_ior.b < eff_ior) ? PI : 0.0
    );

    float opd = 2.0 * eff_ior * thin_film_nm * cos_theta2;
    vec3 phi = vec3(phi21) + phi23;

    vec3 r123 = clamp(vec3(r12) * r23, vec3(1e-5), vec3(0.9999));
    vec3 r_root = sqrt(r123);
    vec3 rs = (t121 * t121) * r23 / max(vec3(1.0) - r123, vec3(1e-5));

    vec3 c0 = vec3(r12) + rs;
    vec3 i_xyz = c0;
    vec3 cm = rs - vec3(t121);
    for (int m = 1; m <= 2; ++m) {
        cm *= r_root;
        vec3 sm = 2.0 * eval_iridescence_sensitivity(float(m) * opd, float(m) * phi);
        i_xyz += cm * sm;
    }
    return max(XYZ_TO_REC709 * i_xyz, vec3(0.0));
}

vec3 sample_studio_ibl(vec3 r, float roughness, vec3 key_dir, vec3 key_col, vec3 fill_dir, vec3 fill_col) {
    float up = clamp(r.z, -1.0, 1.0);
    vec3 floor_col = horizon * 0.14;
    vec3 mid_col = horizon * 0.42 + vec3(0.03, 0.045, 0.05);
    vec3 top_col = mix(horizon * 0.55, vec3(0.32, 0.46, 0.58), 0.5);
    vec3 env = up >= 0.0 ? mix(mid_col, top_col, pow(up, 0.55)) : mix(mid_col, floor_col, pow(-up, 0.45));

    float sharpness = mix(56.0, 3.0, roughness * roughness);
    float key_box = pow(max(dot(r, safe_normalize(key_dir + vec3(0.0, 0.0, 0.25), vec3(0.0, 0.0, 1.0))), 0.0), sharpness);
    float fill_box = pow(max(dot(r, fill_dir), 0.0), sharpness * 0.65);
    float zenith_strip = pow(max(r.z, 0.0), mix(18.0, 2.0, roughness)) * smoothstep(0.15, 0.85, abs(r.x));

    env += key_col * key_box * mix(2.2, 0.45, roughness);
    env += fill_col * fill_box * mix(1.4, 0.30, roughness);
    env += vec3(0.85, 0.92, 1.0) * zenith_strip * mix(0.65, 0.12, roughness);
    return env;
}

vec3 evaluate_pbr_light(
    vec3 n, vec3 n_coat, vec3 v, vec3 l, vec3 l_radiance_front, vec3 l_radiance_back,
    vec3 base, float roughness, float metallic, float trans,
    float dt_fac, vec3 dt_atten_col,
    vec3 f0, float f90,
    vec3 sheen_col, float sheen_rough, bool has_sheen,
    float irid_fac, float irid_n, float irid_nm,
    float aniso_val, vec3 aniso_t, vec3 aniso_b,
    float coat, float coat_rough
) {
    vec3 out_rad = vec3(0.0);
    float ndl = max(dot(n, l), 0.0);
    float ndv = max(dot(n, v), 1e-4);
    if (ndl > 0.0) {
        vec3 h = safe_normalize(v + l, n);
        float ndh = max(dot(n, h), 0.0);
        float hdv = max(dot(h, v), 0.0);

        vec3 f = fresnel_schlick_f90(hdv, f0, f90);
        if (irid_fac > 1e-4) {
            float outside_n = (coat > 0.001) ? mix(1.0, 1.5, coat) : 1.0;
            vec3 f_irid = eval_iridescence(outside_n, irid_n, ndv, irid_nm, f0);
            f = mix(f, f_irid, irid_fac);
        }
        float f_max = clamp(max(f.r, max(f.g, f.b)), 0.0, 1.0);

        vec3 spec;
        if (aniso_val > 1e-4) {
            float alpha_r = roughness * roughness;
            float at = mix(alpha_r, 1.0, aniso_val * aniso_val);
            float ab = alpha_r;
            float tdv = dot(aniso_t, v);
            float bdv = dot(aniso_b, v);
            float tdl = dot(aniso_t, l);
            float bdl = dot(aniso_b, l);
            float tdh = dot(aniso_t, h);
            float bdh = dot(aniso_b, h);
            float d_aniso = distribution_ggx_anisotropic(ndh, tdh, bdh, at, ab);
            float v_aniso = visibility_ggx_anisotropic(ndl, ndv, bdv, tdv, tdl, bdl, at, ab);
            spec = (d_aniso * v_aniso) * f;
        } else {
            float d = distribution_ggx(ndh, roughness);
            float g = geometry_smith(ndv, ndl, roughness);
            spec = (d * g * f) / max(4.0 * ndv * ndl, 1e-4);
        }
        vec3 kd = vec3(1.0 - f_max) * (1.0 - metallic) * (1.0 - trans) * (1.0 - dt_fac);
        vec3 base_lobe = kd * base / PI + spec;

        if (has_sheen) {
            float sheen_max = max(sheen_col.r, max(sheen_col.g, sheen_col.b));
            float e_v = sheen_directional_albedo(ndv, sheen_rough);
            float e_l = sheen_directional_albedo(ndl, sheen_rough);
            float sheen_scaling = clamp(1.0 - sheen_max * max(e_v, e_l), 0.0, 1.0);
            vec3 sheen_spec = sheen_col * distribution_charlie(sheen_rough, ndh) * visibility_sheen(ndl, ndv);
            base_lobe = base_lobe * sheen_scaling + sheen_spec;
        }
        out_rad = base_lobe * l_radiance_front * ndl;
    }

    if (dt_fac > 1e-5) {
        float ndl_back = max(dot(-n, l), 0.0);
        if (ndl_back > 0.0) {
            vec3 f_bt = fresnel_schlick_f90(ndv, f0, f90);
            if (irid_fac > 1e-4) {
                float outside_n_bt = (coat > 0.001) ? mix(1.0, 1.5, coat) : 1.0;
                vec3 f_irid_bt = eval_iridescence(outside_n_bt, irid_n, ndv, irid_nm, f0);
                f_bt = mix(f_bt, f_irid_bt, irid_fac);
            }
            float f_bt_max = clamp(max(f_bt.r, max(f_bt.g, f_bt.b)), 0.0, 1.0);
            vec3 k_dt = vec3(1.0 - f_bt_max) * (1.0 - metallic) * (1.0 - trans) * dt_fac;
            vec3 btdf_lobe = k_dt * dt_atten_col / PI;
            if (has_sheen) {
                float sheen_max_bt = max(sheen_col.r, max(sheen_col.g, sheen_col.b));
                float e_v_bt = sheen_directional_albedo(ndv, sheen_rough);
                btdf_lobe *= clamp(1.0 - sheen_max_bt * e_v_bt, 0.0, 1.0);
            }
            out_rad += btdf_lobe * l_radiance_back * ndl_back;
        }
    }

    if (coat > 0.001) {
        vec3 hc = safe_normalize(v + l, n_coat);
        float hdv_c = max(dot(hc, v), 0.0);
        vec3 fc = fresnel_schlick_f90(hdv_c, vec3(0.04), 1.0) * coat;
        out_rad *= (1.0 - fc);
        float ndl_c = max(dot(n_coat, l), 0.0);
        if (ndl_c > 0.0) {
            float ndv_c = max(dot(n_coat, v), 1e-4);
            float ndh_c = max(dot(n_coat, hc), 0.0);
            float dc = distribution_ggx(ndh_c, coat_rough);
            float gc = geometry_smith(ndv_c, ndl_c, coat_rough);
            vec3 coat_spec = (dc * gc * fc) / max(4.0 * ndv_c * ndl_c, 1e-4);
            out_rad += coat_spec * l_radiance_front * ndl_c;
        }
    }
    return out_rad;
}

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 inverse_aces_filmic(vec3 y_raw) {
    vec3 y = clamp(y_raw, vec3(0.0), vec3(0.985));
    vec3 a = vec3(2.51) - 2.43 * y;
    vec3 b = vec3(0.03) - 0.59 * y;
    vec3 c = -0.14 * y;
    return max((-b + sqrt(max(b * b - 4.0 * a * c, vec3(0.0)))) / max(2.0 * a, vec3(1e-4)), vec3(0.0));
}

bool sample_punctual_light(int idx, vec3 p, out vec3 l_dir, out vec3 l_radiance) {
    vec4 pos_type = punctual_pos_type[idx];
    vec4 dir_range = punctual_dir_range[idx];
    vec4 col_scale = punctual_color_scale[idx];
    vec3 base_rad = max(col_scale.xyz, vec3(0.0));
    if (dot(base_rad, base_rad) <= 0.0) {
        l_dir = vec3(0.0, 0.0, 1.0);
        l_radiance = vec3(0.0);
        return false;
    }
    int ltype = int(pos_type.w + 0.5);
    if (ltype == 0) {
        l_dir = safe_normalize(-dir_range.xyz, vec3(0.0, 0.0, 1.0));
        l_radiance = base_rad;
        return true;
    }
    vec3 to_light = pos_type.xyz - p;
    float dist2 = dot(to_light, to_light);
    float dist = sqrt(dist2);
    float lrange = dir_range.w;
    if (lrange > 0.0 && dist >= lrange) {
        l_dir = vec3(0.0, 0.0, 1.0);
        l_radiance = vec3(0.0);
        return false;
    }
    l_dir = dist > 1e-6 ? (to_light / dist) : vec3(0.0, 0.0, 1.0);
    float atten = 1.0 / max(dist2, 1e-4);
    if (lrange > 0.0) {
        float ratio = dist / lrange;
        float ratio2 = ratio * ratio;
        float win = max(1.0 - ratio2 * ratio2, 0.0);
        atten *= win * win;
    }
    if (ltype == 2) {
        vec3 emit_dir = safe_normalize(dir_range.xyz, vec3(0.0, 0.0, -1.0));
        float cd = dot(emit_dir, -l_dir);
        float ang = clamp(cd * col_scale.w + punctual_spot_offset[idx].x, 0.0, 1.0);
        atten *= ang * ang;
    }
    if (atten <= 0.0) {
        l_radiance = vec3(0.0);
        return false;
    }
    l_radiance = base_rad * atten;
    return true;
}

void main() {
    float lit = visibility();
    vec2 uv_base = slot_uv(0);
    vec2 uv_mr = slot_uv(1);
    vec2 uv_norm = slot_uv(2);
    vec2 uv_em = slot_uv(3);
    vec2 uv_occ = slot_uv(4);
    vec2 uv_cc = slot_uv(5);
    vec2 uv_cc_rough = slot_uv(6);
    vec2 uv_cc_norm = slot_uv(7);
    vec2 uv_trans = slot_uv(8);
    vec2 uv_sheen_col = slot_uv(9);
    vec2 uv_sheen_rough = slot_uv(10);
    vec2 uv_spec_col = slot_uv(11);
    vec2 uv_spec = slot_uv(12);
    vec2 uv_thick = slot_uv(13);
    vec2 uv_irid = slot_uv(14);
    vec2 uv_irid_thick = slot_uv(15);
    vec2 uv_aniso = slot_uv(16);
    vec2 uv_dt = slot_uv(17);
    vec2 uv_dt_col = slot_uv(18);

    vec4 base_sample = tex_flags.x != 0 ? texture(base_color_map, uv_base) : vec4(1.0);
    float frag_alpha = clamp(base_alpha * base_sample.a, 0.0, 1.0);
    vec3 n_geom = safe_normalize(world_normal, vec3(0.0, 0.0, 1.0));
    vec3 n = n_geom;
    if (tex_flags.z != 0) {
        vec3 map_rgb = texture(normal_map, uv_norm).rgb;
        n = perturb_normal_mikkt(n_geom, world_pos, world_tangent, 2, uv_norm, map_rgb, normal_scale);
    }
    vec3 n_coat = n_geom;
    if (coat_tex_flags.z != 0) {
        vec3 cc_rgb = texture(clearcoat_normal_map, uv_cc_norm).rgb;
        n_coat = perturb_normal_mikkt(n_geom, world_pos, world_tangent, 7, uv_cc_norm, cc_rgb, clearcoat_normal_scale);
    }
    if (mirror_pass && (world_pos.z < plane_z + .002 || reflectivity > 0.0)) discard;
    if (alpha_mode == 1 && frag_alpha < alpha_cutoff) discard;

    float ao = 1.0;
    if (has_occlusion_map != 0) {
        float raw_ao = texture(metallic_roughness_map, uv_occ).r;
        ao = clamp(1.0 + occlusion_strength * (raw_ao - 1.0), 0.0, 1.0);
    }
    float coat_val = clamp(clearcoat * (coat_tex_flags.x != 0 ? texture(clearcoat_map, uv_cc).r : 1.0), 0.0, 1.0);
    float coat_rough = clamp(
        clearcoat_roughness * (coat_tex_flags.y != 0 ? texture(clearcoat_map, uv_cc_rough).g : 1.0),
        0.045,
        0.99
    );

    vec3 v = safe_normalize(eye - world_pos, n);
    vec3 tex_base = tex_flags.x != 0 ? srgb_to_linear(base_sample.rgb) : vec3(1.0);
    vec3 mat_props = material;
    if (tex_flags.y != 0) {
        vec4 mr_sample = texture(metallic_roughness_map, uv_mr);
        mat_props.x = clamp(mat_props.x * mr_sample.g, 0.0, 1.0);
        mat_props.y = clamp(mat_props.y * mr_sample.b, 0.0, 1.0);
    }
    vec3 emissive_term = emissive_rgb * (tex_flags.w != 0 ? srgb_to_linear(texture(emissive_map, uv_em).rgb) : vec3(1.0));
    float variation = mat_props.z * (.55 * (grain(world_pos * 2.5) - .5) + .38 * (grain(world_pos * 18.0) - .5));
    vec3 base = max(albedo * tex_base * (1.0 + variation), vec3(0.0));

    vec3 rgb;
    vec3 hdr_pre_tonemap = vec3(0.0);
    if (is_unlit != 0) {
        vec3 unlit_base = clamp(albedo * tex_base, vec3(0.0), vec3(1.0));
        rgb = pow(unlit_base, vec3(1.0 / 2.2));
        hdr_pre_tonemap = pbr_enabled ? inverse_aces_filmic(unlit_base) : -log(max(vec3(1.0) - min(unlit_base, vec3(0.985)), vec3(1e-4)));
    } else if (!pbr_enabled) {
        float nl = max(dot(n, light_dir), 0.0);
        vec3 sky = has_env_map != 0
            ? sample_env_irradiance(n)
            : mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * n.z);
        vec3 half_angle = safe_normalize(light_dir + v, n);
        float shine = pow(max(dot(n, half_angle), 0.0), mix(170.0, 5.0, mat_props.x * mat_props.x));
        vec3 spec = mix(vec3(.055), base, mat_props.y) * (1.0 - .72 * mat_props.x) * shine;
        float rim = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 3.0);
        float amb_weight = has_env_map != 0 ? 1.0 : ambient;
        vec3 radiance = (amb_weight * ao) * sky * base + lit * power * light_color * (base * nl + spec * nl * 2.8);
        for (int li = 0; li < MAX_PUNCTUAL_LIGHTS; ++li) {
            if (li >= punctual_light_count) break;
            vec3 pl_dir;
            vec3 pl_rad;
            if (sample_punctual_light(li, world_pos, pl_dir, pl_rad)) {
                float nl_p = max(dot(n, pl_dir), 0.0);
                if (nl_p > 0.0) {
                    vec3 half_p = safe_normalize(pl_dir + v, n);
                    float shine_p = pow(max(dot(n, half_p), 0.0), mix(170.0, 5.0, mat_props.x * mat_props.x));
                    vec3 spec_p = mix(vec3(.055), base, mat_props.y) * (1.0 - .72 * mat_props.x) * shine_p;
                    radiance += pl_rad * (base * nl_p + spec_p * nl_p * 2.8);
                }
            }
        }
        radiance += mat_props.y * (.08 + .28 * rim) * ao * sky * base;
        radiance += emissive_term;
        hdr_pre_tonemap = max(radiance, vec3(0.0));
        rgb = pow(1.0 - exp(-hdr_pre_tonemap), vec3(1.0 / 2.2));
    } else {
        if (mat_props.z > 0.01) {
            float eps = 0.015;
            vec3 p_scaled = world_pos * 24.0;
            float g0 = grain(p_scaled);
            vec3 grad = vec3(
                grain(p_scaled + vec3(eps, 0.0, 0.0)) - g0,
                grain(p_scaled + vec3(0.0, eps, 0.0)) - g0,
                grain(p_scaled + vec3(0.0, 0.0, eps)) - g0
            ) / eps;
            n = safe_normalize(n - grad * mat_props.z * 0.035, n);
            if (coat_tex_flags.z == 0) {
                n_coat = safe_normalize(n_coat - grad * mat_props.z * 0.035, n_coat);
            }
        }

        float roughness = clamp(mat_props.x, 0.045, 0.99);
        float metallic = clamp(mat_props.y, 0.0, 1.0);
        float trans = clamp(
            transmission_factor * (trans_vol_tex_flags.x != 0 ? texture(transmission_map, uv_trans).r : 1.0),
            0.0,
            1.0
        );
        float vol_thick = max(
            thickness_factor * (trans_vol_tex_flags.y != 0 ? texture(transmission_map, uv_thick).g : 1.0),
            0.0
        );
        float dt_fac = clamp(
            diffuse_transmission_factor * (dt_tex_flags.x != 0 ? texture(transmission_map, uv_dt).a : 1.0),
            0.0,
            1.0
        );
        vec3 dt_col = clamp(
            diffuse_transmission_color_factor * (
                dt_tex_flags.y != 0
                    ? srgb_to_linear(vec3(
                        texture(clearcoat_map, uv_dt_col).b,
                        texture(iridescence_map, uv_dt_col).b,
                        texture(transmission_map, uv_dt_col).b
                    ))
                    : vec3(1.0)
            ),
            vec3(0.0),
            vec3(1.0)
        );
        vec3 dt_vol_atten = (vol_thick > 0.0)
            ? exp(-max(volume_attenuation, vec3(0.0)) * vol_thick)
            : vec3(1.0);
        vec3 dt_atten_col = dt_col * dt_vol_atten;
        float irid_fac = clamp(
            iridescence_factor * (irid_tex_flags.x != 0 ? texture(iridescence_map, uv_irid).r : 1.0),
            0.0,
            1.0
        );
        float irid_nm = (irid_tex_flags.y != 0)
            ? mix(iridescence_thickness_range.x, iridescence_thickness_range.y, texture(iridescence_map, uv_irid_thick).g)
            : iridescence_thickness_range.y;
        float f0_d = clamp(dielectric_f0, 0.0, 1.0);
        float spec_weight = clamp(
            specular_factor * (spec_tex_flags.y != 0 ? texture(specular_map, uv_spec).a : 1.0),
            0.0,
            1.0
        );
        vec3 spec_tint = max(
            specular_color_factor * (spec_tex_flags.x != 0 ? srgb_to_linear(texture(specular_map, uv_spec_col).rgb) : vec3(1.0)),
            vec3(0.0)
        );
        vec3 f0_dielectric_rgb = (ior_value == 0.0)
            ? vec3(1.0)
            : (min(vec3(f0_d) * spec_tint, vec3(1.0)) * spec_weight);
        float f90_dielectric = (ior_value == 0.0) ? 1.0 : spec_weight;
        vec3 f0 = mix(f0_dielectric_rgb, base, metallic);
        float f90 = mix(f90_dielectric, 1.0, metallic);

        vec3 sheen_col = clamp(
            sheen_color_factor * (sheen_tex_flags.x != 0 ? srgb_to_linear(texture(sheen_map, uv_sheen_col).rgb) : vec3(1.0)),
            vec3(0.0),
            vec3(1.0)
        );
        float sheen_rough = clamp(
            sheen_roughness_factor * (sheen_tex_flags.y != 0 ? texture(sheen_map, uv_sheen_rough).a : 1.0),
            0.07,
            1.0
        );
        bool has_sheen = max(sheen_col.r, max(sheen_col.g, sheen_col.b)) > 1e-5;

        float aniso_val = clamp(anisotropy_strength, 0.0, 1.0);
        vec2 aniso_dir = anisotropy_rotation_cs;
        if (has_anisotropy_map != 0) {
            vec3 aniso_sample = texture(anisotropy_map, uv_aniso).rgb;
            vec2 raw_adir = aniso_sample.rg * 2.0 - vec2(1.0);
            float raw_alen2 = dot(raw_adir, raw_adir);
            vec2 unit_adir = (raw_alen2 > 1e-8) ? (raw_adir * inversesqrt(raw_alen2)) : vec2(1.0, 0.0);
            aniso_dir = mat2(
                anisotropy_rotation_cs.x, anisotropy_rotation_cs.y,
                -anisotropy_rotation_cs.y, anisotropy_rotation_cs.x
            ) * unit_adir;
            aniso_val = clamp(aniso_val * aniso_sample.b, 0.0, 1.0);
        }
        vec3 aniso_t = vec3(1.0, 0.0, 0.0);
        vec3 aniso_b = vec3(0.0, 1.0, 0.0);
        if (aniso_val > 1e-4) {
            compute_anisotropy_basis(n, world_pos, world_tangent, 16, uv_aniso, aniso_dir, aniso_t, aniso_b);
        }

        float ndv = max(dot(n, v), 1e-4);
        float ndv_coat = max(dot(n_coat, v), 1e-4);
        vec3 r = reflect(-v, n);
        vec3 r_spec = r;
        if (aniso_val > 1e-4) {
            vec3 bent_t = cross(aniso_b, v);
            vec3 bent_n = safe_normalize(cross(bent_t, aniso_b), n);
            float a_k = 1.0 - aniso_val * (1.0 - roughness);
            float a_k2 = a_k * a_k;
            bent_n = safe_normalize(mix(bent_n, n, a_k2 * a_k2), n);
            vec3 r_aniso = reflect(-v, bent_n);
            r_spec = safe_normalize(mix(r_aniso, bent_n, roughness * roughness), r);
        }
        vec3 r_coat = reflect(-v, n_coat);

        vec3 fill_dir = normalize(vec3(-light_dir.x, -light_dir.y, max(0.32, light_dir.z * 0.65)));
        float lit_back = (dt_fac > 1e-5 && vol_thick > 0.0 && dot(-n, light_dir) > 0.0)
            ? visibility_point(sun_matrix * vec4(world_pos + light_dir * (vol_thick * 1.05), 1.0), vec2(0.0))
            : lit;

        vec3 radiance = evaluate_pbr_light(
            n, n_coat, v, light_dir, light_color * power * lit, light_color * power * lit_back,
            base, roughness, metallic, trans, dt_fac, dt_atten_col,
            f0, f90, sheen_col, sheen_rough, has_sheen,
            irid_fac, iridescence_ior, irid_nm, aniso_val, aniso_t, aniso_b, coat_val, coat_rough
        );
        vec3 fill_rad = fill_color * fill_power;
        radiance += evaluate_pbr_light(
            n, n_coat, v, fill_dir, fill_rad, fill_rad,
            base, roughness, metallic, trans, dt_fac, dt_atten_col,
            f0, f90, sheen_col, sheen_rough, has_sheen,
            irid_fac, iridescence_ior, irid_nm, aniso_val, aniso_t, aniso_b, coat_val, coat_rough
        );
        for (int li = 0; li < MAX_PUNCTUAL_LIGHTS; ++li) {
            if (li >= punctual_light_count) break;
            vec3 pl_dir;
            vec3 pl_rad;
            if (sample_punctual_light(li, world_pos, pl_dir, pl_rad)) {
                radiance += evaluate_pbr_light(
                    n, n_coat, v, pl_dir, pl_rad, pl_rad,
                    base, roughness, metallic, trans, dt_fac, dt_atten_col,
                    f0, f90, sheen_col, sheen_rough, has_sheen,
                    irid_fac, iridescence_ior, irid_nm, aniso_val, aniso_t, aniso_b, coat_val, coat_rough
                );
            }
        }

        vec3 f_ibl = fresnel_schlick_roughness_f90(ndv, f0, roughness, f90);
        if (irid_fac > 1e-4) {
            float outside_n_ibl = (coat_val > 0.001) ? mix(1.0, 1.5, coat_val) : 1.0;
            vec3 f_irid_ibl = eval_iridescence(outside_n_ibl, iridescence_ior, ndv, irid_nm, f0);
            f_ibl = mix(f_ibl, f_irid_ibl, irid_fac);
        }
        float f_ibl_max = clamp(max(f_ibl.r, max(f_ibl.g, f_ibl.b)), 0.0, 1.0);
        vec3 non_spec_ibl = vec3(1.0 - f_ibl_max) * (1.0 - metallic);
        vec3 kd_ibl = non_spec_ibl * (1.0 - trans) * (1.0 - dt_fac);
        vec3 kdt_ibl = non_spec_ibl * (1.0 - trans) * dt_fac;
        vec3 kt_ibl = non_spec_ibl * trans;
        float sheen_ibl_weight = has_sheen ? sheen_directional_albedo(ndv, sheen_rough) : 0.0;
        float sheen_max = max(sheen_col.r, max(sheen_col.g, sheen_col.b));
        float sheen_ibl_scale = has_sheen ? clamp(1.0 - sheen_max * sheen_ibl_weight, 0.0, 1.0) : 1.0;

        vec3 coat_atten = vec3(1.0);
        vec3 ibl;
        if (has_env_map != 0) {
            vec3 irr_env = sample_env_irradiance(n);
            vec3 back_irr_env = (dt_fac > 1e-5) ? sample_env_irradiance(-n) : vec3(0.0);
            vec3 spec_env = sample_env_lod(r_spec, roughness * env_max_mip);
            vec3 diff_ibl = kd_ibl * base * irr_env + kdt_ibl * dt_atten_col * back_irr_env;
            ibl = (diff_ibl + f_ibl * spec_env) * sheen_ibl_scale;
            if (has_sheen) {
                vec3 sheen_env = sample_env_lod(r, mix(0.35, 0.9, sheen_rough) * env_max_mip);
                ibl += sheen_col * sheen_ibl_weight * mix(irr_env, sheen_env, 0.55);
            }
            if (coat_val > 0.001) {
                vec3 coat_f = fresnel_schlick_roughness_f90(ndv_coat, vec3(0.04), coat_rough, 1.0) * coat_val;
                vec3 coat_env = sample_env_lod(r_coat, coat_rough * env_max_mip);
                ibl = ibl * (1.0 - coat_f) + coat_f * coat_env;
                coat_atten = vec3(1.0) - coat_f;
            }
        } else {
            vec3 irr_env = mix(horizon * 0.22, horizon * 0.65 + fill_color * 0.28, 0.5 + 0.5 * n.z);
            vec3 back_irr_env = mix(horizon * 0.22, horizon * 0.65 + fill_color * 0.28, 0.5 - 0.5 * n.z);
            vec3 spec_env = sample_studio_ibl(r_spec, roughness, light_dir, light_color, fill_dir, fill_color);
            vec3 diff_ibl = kd_ibl * base * irr_env + kdt_ibl * dt_atten_col * back_irr_env;
            ibl = (diff_ibl + f_ibl * spec_env) * max(ambient, 0.12) * sheen_ibl_scale;
            if (has_sheen) {
                vec3 sheen_env = sample_studio_ibl(r, sheen_rough, light_dir, light_color, fill_dir, fill_color);
                ibl += sheen_col * sheen_ibl_weight * mix(irr_env, sheen_env, 0.55) * max(ambient * 1.25, 0.22);
            }
            if (coat_val > 0.001) {
                vec3 coat_f = fresnel_schlick_roughness_f90(ndv_coat, vec3(0.04), coat_rough, 1.0) * coat_val;
                vec3 coat_env = sample_studio_ibl(r_coat, coat_rough, light_dir, light_color, fill_dir, fill_color);
                ibl = ibl * (1.0 - coat_f) + coat_f * coat_env * max(ambient * 1.35, 0.25);
                coat_atten = vec3(1.0) - coat_f;
            }
        }

        vec3 transmitted_rad = vec3(0.0);
        if (trans > 0.0005 && metallic < 0.999 && f0_d < 0.9999) {
            vec3 n_refr = dot(n, v) >= 0.0 ? n : -n;
            float grab_lod = roughness * sqrt(roughness) * grab_max_mip;
            vec2 base_grab_uv = gl_FragCoord.xy / max(viewport_px, vec2(1.0));
            float fallback_depth = clamp(length(eye - world_pos) * 0.35, 0.18, 2.5);
            vec3 atten_pos = max(volume_attenuation, vec3(0.0));
            if (dispersion_factor > 1e-5 && ior_value > 1.0) {
                float half_spread = (ior_value - 1.0) * 0.025 * dispersion_factor;
                vec3 iors = max(vec3(ior_value - half_spread, ior_value, ior_value + half_spread), vec3(1.0));
                vec3 bg_disp = vec3(0.0);
                vec3 vol_trans_disp = vec3(1.0);
                for (int c = 0; c < 3; ++c) {
                    float eta_c = 1.0 / iors[c];
                    vec3 refr_c = refract(-v, n_refr, eta_c);
                    refr_c = (dot(refr_c, refr_c) < 1e-6) ? r : normalize(refr_c);
                    float cos_t_c = max(dot(-n_refr, refr_c), 0.2);
                    float path_c = (vol_thick > 0.0) ? (vol_thick / cos_t_c) : 0.0;
                    if (path_c > 0.0) {
                        vol_trans_disp[c] = exp(-atten_pos[c] * path_c);
                    }
                    if (has_scene_grab != 0) {
                        vec2 uv_c = base_grab_uv;
                        float depth_c = (vol_thick > 0.0) ? clamp(path_c, 0.02, 4.0) : fallback_depth;
                        vec4 clip_c = camera_matrix * vec4(world_pos + refr_c * depth_c, 1.0);
                        if (clip_c.w > 1e-5) {
                            uv_c = clamp(clip_c.xy / clip_c.w * 0.5 + 0.5, vec2(0.002), vec2(0.998));
                        }
                        vec3 srgb_c = textureLod(scene_grab_map, uv_c, grab_lod).rgb;
                        vec3 lin_c = (hdr_linear_output ? max(srgb_c, vec3(0.0)) : inverse_aces_filmic(srgb_to_linear(srgb_c))) / max(exposure, 1e-4);
                        bg_disp[c] = lin_c[c];
                    } else if (has_env_map != 0) {
                        bg_disp[c] = sample_env_lod(refr_c, roughness * env_max_mip)[c];
                    } else {
                        bg_disp[c] = (sample_studio_ibl(refr_c, roughness, light_dir, light_color, fill_dir, fill_color) * max(ambient, 0.12))[c];
                    }
                }
                transmitted_rad = kt_ibl * sheen_ibl_scale * coat_atten * base * vol_trans_disp * bg_disp;
            } else {
                float eta = (ior_value > 1.0) ? (1.0 / ior_value) : 1.0;
                vec3 refr_dir = refract(-v, n_refr, eta);
                if (dot(refr_dir, refr_dir) < 1e-6) {
                    refr_dir = r;
                } else {
                    refr_dir = normalize(refr_dir);
                }
                float cos_theta_t = max(dot(-n_refr, refr_dir), 0.2);
                float vol_path = (vol_thick > 0.0) ? (vol_thick / cos_theta_t) : 0.0;
                vec3 vol_transmittance = (vol_path > 0.0)
                    ? exp(-atten_pos * vol_path)
                    : vec3(1.0);
                vec3 bg_linear;
                if (has_scene_grab != 0) {
                    vec2 grab_uv = base_grab_uv;
                    float refr_depth = (vol_thick > 0.0)
                        ? clamp(vol_path, 0.02, 4.0)
                        : fallback_depth;
                    vec4 refr_clip = camera_matrix * vec4(world_pos + refr_dir * refr_depth, 1.0);
                    if (refr_clip.w > 1e-5) {
                        vec2 proj_uv = refr_clip.xy / refr_clip.w * 0.5 + 0.5;
                        grab_uv = clamp(proj_uv, vec2(0.002), vec2(0.998));
                    }
                    vec3 grab_srgb = textureLod(scene_grab_map, grab_uv, grab_lod).rgb;
                    bg_linear = (hdr_linear_output ? max(grab_srgb, vec3(0.0)) : inverse_aces_filmic(srgb_to_linear(grab_srgb))) / max(exposure, 1e-4);
                } else if (has_env_map != 0) {
                    bg_linear = sample_env_lod(refr_dir, roughness * env_max_mip);
                } else {
                    bg_linear = sample_studio_ibl(refr_dir, roughness, light_dir, light_color, fill_dir, fill_color) * max(ambient, 0.12);
                }
                transmitted_rad = kt_ibl * sheen_ibl_scale * coat_atten * base * vol_transmittance * bg_linear;
            }
        }

        radiance += ibl * ao + transmitted_rad + emissive_term;
        hdr_pre_tonemap = clamp(max(radiance * exposure, vec3(0.0)), vec3(0.0), vec3(65000.0));
        vec3 mapped = aces_filmic(hdr_pre_tonemap);
        rgb = pow(mapped, vec3(1.0 / 2.2));
    }

    float fog_factor = exp(-fog_density * length(eye - world_pos));
    float out_a = (alpha_mode == 2) ? frag_alpha : 1.0;
    if (hdr_linear_output) {
        vec3 fog_lin;
        if (has_env_map != 0 && env_background_on != 0 && fog_density > 0.0) {
            vec3 fog_hdr = sample_env_lod(-v, max(env_max_mip * 0.35, 0.0));
            fog_lin = pbr_enabled ? max(fog_hdr * exposure, vec3(0.0)) : max(fog_hdr, vec3(0.0));
        } else {
            vec3 h_lin = pow(clamp(horizon, vec3(0.0), vec3(0.985)), vec3(2.2));
            fog_lin = pbr_enabled ? inverse_aces_filmic(h_lin) : -log(max(vec3(1.0) - h_lin, vec3(1e-4)));
        }
        vec3 hdr_out = mix(fog_lin, hdr_pre_tonemap, fog_factor);
        if (!mirror_pass && mirror_enabled && reflectivity > 0.0) {
            vec2 pos = world_pos.xy;
            float d = length(eye - world_pos);
            float w1 = sin(pos.y * 4.3 + pos.x * .69 + surface_time * 1.4);
            float w2 = sin(pos.y * 11.7 - pos.x * 1.4 - surface_time * 1.85);
            vec2 uv = gl_FragCoord.xy / viewport_px;
            vec2 ripple = vec2(.0018 * (w1 + w2 * .44), .0052 * (w1 + w2 * .62)) / (1.0 + .025 * d);
            vec3 reflected = texture(mirror_map, clamp(uv + ripple, vec2(.002), vec2(.998))).rgb;
            vec3 refl_lin = pow(clamp(reflected, vec3(0.0), vec3(0.985)), vec3(2.2));
            vec3 refl_hdr = pbr_enabled ? inverse_aces_filmic(refl_lin) : -log(max(vec3(1.0) - refl_lin, vec3(1e-4)));
            float grazing = pow(clamp(1.0 - abs(dot(n, v)), 0.0, 1.0), 2.0);
            hdr_out = mix(hdr_out, refl_hdr, reflectivity * (.20 + .79 * grazing));
        }
        out_color = vec4(clamp(hdr_out, vec3(0.0), vec3(65000.0)), out_a);
        return;
    }

    vec3 fog_color = horizon;
    if (has_env_map != 0 && env_background_on != 0 && fog_density > 0.0) {
        vec3 fog_hdr = sample_env_lod(-v, max(env_max_mip * 0.35, 0.0));
        fog_color = pbr_enabled
            ? pow(aces_filmic(fog_hdr * exposure), vec3(1.0 / 2.2))
            : pow(1.0 - exp(-fog_hdr * exposure), vec3(1.0 / 2.2));
    }
    rgb = mix(fog_color, rgb, fog_factor);
    if (!mirror_pass && mirror_enabled && reflectivity > 0.0) {
        vec2 pos = world_pos.xy;
        float d = length(eye - world_pos);
        float w1 = sin(pos.y * 4.3 + pos.x * .69 + surface_time * 1.4);
        float w2 = sin(pos.y * 11.7 - pos.x * 1.4 - surface_time * 1.85);
        vec2 uv = gl_FragCoord.xy / viewport_px;
        vec2 ripple = vec2(.0018 * (w1 + w2 * .44), .0052 * (w1 + w2 * .62)) / (1.0 + .025 * d);
        vec3 reflected = texture(mirror_map, clamp(uv + ripple, vec2(.002), vec2(.998))).rgb;
        float grazing = pow(clamp(1.0 - abs(dot(n, v)), 0.0, 1.0), 2.0);
        rgb = mix(rgb, reflected, reflectivity * (.20 + .79 * grazing));
    }
    out_color = vec4(rgb, out_a);
}
