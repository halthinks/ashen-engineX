#version 330
// Modified in 2026 by halthinks (ashen-engineX 0.2.3) from Ashen Core 0.1.0rc6: added Cook-Torrance GGX PBR, dual-normal clearcoat + KHR_materials_clearcoat/emissive_strength, KHR_lights_punctual directional/point/spot lights, TEXCOORD_0/1 AO/PBR/KHR_texture_transform textures, HDR equirectangular IBL, and ACES filmic tone mapping.
in vec3 world_pos;
in vec3 world_normal;
in vec2 tex_uv;
in vec2 tex_uv1;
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
uniform sampler2D occlusion_map;
uniform sampler2D env_map;
uniform sampler2D clearcoat_map;
uniform sampler2D clearcoat_roughness_map;
uniform sampler2D clearcoat_normal_map;
uniform ivec4 tex_flags;
uniform ivec3 coat_tex_flags;
uniform int has_occlusion_map;
uniform int has_env_map;
uniform int env_background_on;
uniform float env_intensity;
uniform float env_rot_rad;
uniform float env_max_mip;
uniform vec4 uv_mat[8];
uniform vec2 uv_off[8];
uniform int uv_set[8];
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

float visibility() {
    float safe_w = abs(light_clip.w) > 1e-6 ? light_clip.w : 1.0;
    vec3 uv = light_clip.xyz / safe_w * 0.5 + 0.5;
    vec3 plane = cross(dFdx(uv), dFdy(uv));
    if (!shadows_on || abs(light_clip.w) <= 1e-6 || any(lessThan(uv, vec3(0))) || any(greaterThan(uv, vec3(1))))
        return 1.0;
    ivec2 size = textureSize(shadow_map, 0);
    vec2 texelPosition = uv.xy * vec2(size);
    ivec2 center = ivec2(floor(texelPosition));
    vec2 depthPerTexel = vec2(0);
    if (abs(plane.z) > 1e-6 * length(plane))
        depthPerTexel = -plane.xy / plane.z / vec2(size);

    float tolerance = 0.000002 + min(dot(abs(depthPerTexel), vec2(1.0 / 128.0)), 0.00008);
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

vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness(float cos_theta, vec3 f0, float roughness) {
    return f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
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
    vec3 n, vec3 n_coat, vec3 v, vec3 l, vec3 l_radiance,
    vec3 base, float roughness, float metallic, float coat, float coat_rough
) {
    vec3 out_rad = vec3(0.0);
    float ndl = max(dot(n, l), 0.0);
    float ndv = max(dot(n, v), 1e-4);
    if (ndl > 0.0) {
        vec3 h = safe_normalize(v + l, n);
        float ndh = max(dot(n, h), 0.0);
        float hdv = max(dot(h, v), 0.0);

        vec3 f0 = mix(vec3(0.04), base, metallic);
        float d = distribution_ggx(ndh, roughness);
        float g = geometry_smith(ndv, ndl, roughness);
        vec3 f = fresnel_schlick(hdv, f0);

        vec3 spec = (d * g * f) / max(4.0 * ndv * ndl, 1e-4);
        vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
        out_rad = (kd * base / PI + spec) * l_radiance * ndl;
    }

    if (coat > 0.001) {
        vec3 hc = safe_normalize(v + l, n_coat);
        float hdv_c = max(dot(hc, v), 0.0);
        vec3 fc = fresnel_schlick(hdv_c, vec3(0.04)) * coat;
        out_rad *= (1.0 - fc);
        float ndl_c = max(dot(n_coat, l), 0.0);
        if (ndl_c > 0.0) {
            float ndv_c = max(dot(n_coat, v), 1e-4);
            float ndh_c = max(dot(n_coat, hc), 0.0);
            float dc = distribution_ggx(ndh_c, coat_rough);
            float gc = geometry_smith(ndv_c, ndl_c, coat_rough);
            vec3 coat_spec = (dc * gc * fc) / max(4.0 * ndv_c * ndl_c, 1e-4);
            out_rad += coat_spec * l_radiance * ndl_c;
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

    vec4 base_sample = tex_flags.x != 0 ? texture(base_color_map, uv_base) : vec4(1.0);
    float frag_alpha = clamp(base_alpha * base_sample.a, 0.0, 1.0);
    vec3 n_geom = safe_normalize(world_normal, vec3(0.0, 0.0, 1.0));
    vec3 n = n_geom;
    if (tex_flags.z != 0) {
        vec3 map_rgb = texture(normal_map, uv_norm).rgb;
        vec3 map_ts = vec3(map_rgb.x * 2.0 - 1.0, -(map_rgb.y * 2.0 - 1.0), map_rgb.z * 2.0 - 1.0);
        n = perturb_normal_cotangent(n_geom, world_pos, uv_norm, map_ts, normal_scale);
    }
    vec3 n_coat = n_geom;
    if (coat_tex_flags.z != 0) {
        vec3 cc_rgb = texture(clearcoat_normal_map, uv_cc_norm).rgb;
        vec3 cc_ts = vec3(cc_rgb.x * 2.0 - 1.0, -(cc_rgb.y * 2.0 - 1.0), cc_rgb.z * 2.0 - 1.0);
        n_coat = perturb_normal_cotangent(n_geom, world_pos, uv_cc_norm, cc_ts, clearcoat_normal_scale);
    }
    if (mirror_pass && (world_pos.z < plane_z + .002 || reflectivity > 0.0)) discard;
    if (alpha_mode == 1 && frag_alpha < alpha_cutoff) discard;

    float ao = 1.0;
    if (has_occlusion_map != 0) {
        float raw_ao = texture(occlusion_map, uv_occ).r;
        ao = clamp(1.0 + occlusion_strength * (raw_ao - 1.0), 0.0, 1.0);
    }
    float coat_val = clamp(clearcoat * (coat_tex_flags.x != 0 ? texture(clearcoat_map, uv_cc).r : 1.0), 0.0, 1.0);
    float coat_rough = clamp(
        clearcoat_roughness * (coat_tex_flags.y != 0 ? texture(clearcoat_roughness_map, uv_cc_rough).g : 1.0),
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
    if (!pbr_enabled) {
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
        rgb = pow(1.0 - exp(-max(radiance, vec3(0.0))), vec3(1.0 / 2.2));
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
        float ndv = max(dot(n, v), 1e-4);
        float ndv_coat = max(dot(n_coat, v), 1e-4);
        vec3 r = reflect(-v, n);
        vec3 r_coat = reflect(-v, n_coat);

        vec3 fill_dir = normalize(vec3(-light_dir.x, -light_dir.y, max(0.32, light_dir.z * 0.65)));

        vec3 radiance = evaluate_pbr_light(n, n_coat, v, light_dir, light_color * power * lit, base, roughness, metallic, coat_val, coat_rough);
        radiance += evaluate_pbr_light(n, n_coat, v, fill_dir, fill_color * fill_power, base, roughness, metallic, coat_val, coat_rough);
        for (int li = 0; li < MAX_PUNCTUAL_LIGHTS; ++li) {
            if (li >= punctual_light_count) break;
            vec3 pl_dir;
            vec3 pl_rad;
            if (sample_punctual_light(li, world_pos, pl_dir, pl_rad)) {
                radiance += evaluate_pbr_light(n, n_coat, v, pl_dir, pl_rad, base, roughness, metallic, coat_val, coat_rough);
            }
        }

        vec3 f0 = mix(vec3(0.04), base, metallic);
        vec3 f_ibl = fresnel_schlick_roughness(ndv, f0, roughness);
        vec3 kd_ibl = (vec3(1.0) - f_ibl) * (1.0 - metallic);
        vec3 ibl;
        if (has_env_map != 0) {
            vec3 irr_env = sample_env_irradiance(n);
            vec3 spec_env = sample_env_lod(r, roughness * env_max_mip);
            ibl = kd_ibl * base * irr_env + f_ibl * spec_env;
            if (coat_val > 0.001) {
                vec3 coat_f = fresnel_schlick_roughness(ndv_coat, vec3(0.04), coat_rough) * coat_val;
                vec3 coat_env = sample_env_lod(r_coat, coat_rough * env_max_mip);
                ibl = ibl * (1.0 - coat_f) + coat_f * coat_env;
            }
        } else {
            vec3 irr_env = mix(horizon * 0.22, horizon * 0.65 + fill_color * 0.28, 0.5 + 0.5 * n.z);
            vec3 spec_env = sample_studio_ibl(r, roughness, light_dir, light_color, fill_dir, fill_color);
            ibl = (kd_ibl * base * irr_env + f_ibl * spec_env) * max(ambient, 0.12);
            if (coat_val > 0.001) {
                vec3 coat_f = fresnel_schlick_roughness(ndv_coat, vec3(0.04), coat_rough) * coat_val;
                vec3 coat_env = sample_studio_ibl(r_coat, coat_rough, light_dir, light_color, fill_dir, fill_color);
                ibl = ibl * (1.0 - coat_f) + coat_f * coat_env * max(ambient * 1.35, 0.25);
            }
        }

        radiance += ibl * ao + emissive_term;
        vec3 mapped = aces_filmic(max(radiance * exposure, vec3(0.0)));
        rgb = pow(mapped, vec3(1.0 / 2.2));
    }

    vec3 fog_color = horizon;
    if (has_env_map != 0 && env_background_on != 0 && fog_density > 0.0) {
        vec3 fog_hdr = sample_env_lod(-v, max(env_max_mip * 0.35, 0.0));
        fog_color = pbr_enabled
            ? pow(aces_filmic(fog_hdr * exposure), vec3(1.0 / 2.2))
            : pow(1.0 - exp(-fog_hdr * exposure), vec3(1.0 / 2.2));
    }
    rgb = mix(fog_color, rgb, exp(-fog_density * length(eye - world_pos)));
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
    float out_a = (alpha_mode == 2) ? frag_alpha : 1.0;
    out_color = vec4(rgb, out_a);
}
