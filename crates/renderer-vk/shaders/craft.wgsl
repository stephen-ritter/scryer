// Spacecraft surface: base colour, normal map, metal-roughness and emission under one sun.
// Without metal-roughness it lights like `planet.wgsl` lights a craft; see `craft.rs`.

struct CraftParams {
    // Mesh to camera-relative inertial coordinates.
    model: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    // Unit direction toward the sun.
    sun: vec4<f32>,
    // ambient, sun gain, metal-roughness flag, normal-map flag.
    light: vec4<f32>,
    // roughness, metalness, roughness-map flag, metalness-map flag.
    surface: vec4<f32>,
    // Emitted colour, sRGB-encoded; .w = 1 multiplies it by the emissive map.
    emission: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: CraftParams;
@group(1) @binding(0)
var albedo_map: texture_2d<f32>;
@group(1) @binding(1)
var albedo_sampler: sampler;
@group(2) @binding(0)
var normal_map: texture_2d<f32>;
@group(2) @binding(1)
var normal_sampler: sampler;
@group(3) @binding(0)
var roughness_map: texture_2d<f32>;
@group(3) @binding(1)
var roughness_sampler: sampler;
@group(4) @binding(0)
var metal_map: texture_2d<f32>;
@group(4) @binding(1)
var metal_sampler: sampler;
@group(5) @binding(0)
var emissive_map: texture_2d<f32>;
@group(5) @binding(1)
var emissive_sampler: sampler;

const PI: f32 = 3.14159265;
// Normal-incidence reflectance of a dielectric (index 1.5), as glTF fixes it.
const DIELECTRIC_F0: f32 = 0.04;
// Roughness floor: the sun is a small disc, and a perfect mirror would show no highlight.
const MIN_ROUGHNESS: f32 = 0.05;

struct VertexIn {
    @location(0) position: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(input: VertexIn) -> VsOut {
    var out: VsOut;
    let world = params.model * input.position;
    out.world_pos = world.xyz;
    out.normal = normalize((params.model * vec4<f32>(input.normal.xyz, 0.0)).xyz);
    out.uv = input.uv.xy;
    out.clip_position = params.proj * params.view * vec4<f32>(world.xyz, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let albedo = textureSample(albedo_map, albedo_sampler, in.uv);
    // Sampled before any branch: implicit-derivative samples need uniform control flow.
    let ts_texel = textureSample(normal_map, normal_sampler, in.uv).xyz;
    let rough_texel = textureSample(roughness_map, roughness_sampler, in.uv).g;
    let metal_texel = textureSample(metal_map, metal_sampler, in.uv).b;
    let glow_texel = textureSample(emissive_map, emissive_sampler, in.uv).rgb;
    let q1 = dpdx(in.world_pos);
    let q2 = dpdy(in.world_pos);
    let r1 = dpdx(in.uv);
    let r2 = dpdy(in.uv);

    var n = normalize(in.normal);
    if (params.light.w > 0.5) {
        // The mesh has no tangents: solve dP = T du + B dv from screen-space derivatives.
        let g11 = dot(r1, r1);
        let g12 = dot(r1, r2);
        let g22 = dot(r2, r2);
        let inv = 1.0 / (g11 * g22 - g12 * g12);
        let t = (q1 * (g22 * r1.x - g12 * r2.x) + q2 * (g11 * r2.x - g12 * r1.x)) * inv;
        let b = (q1 * (g22 * r1.y - g12 * r2.y) + q2 * (g11 * r2.y - g12 * r1.y)) * inv;
        let ts = normalize(ts_texel * 2.0 - 1.0);
        // A normal map's green points up its image, and sampled v runs down it.
        n = normalize(ts.x * normalize(t) - ts.y * normalize(b) + ts.z * n);
    }
    let l = normalize(params.sun.xyz);
    let n_dot_l = max(dot(n, l), 0.0);
    let base = to_linear(clamp(albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0)));

    var lit = base * (params.light.x + params.light.y * n_dot_l);
    if (params.light.z > 0.5) {
        var roughness = params.surface.x;
        if (params.surface.z > 0.5) {
            roughness = roughness * rough_texel;
        }
        var metal = params.surface.y;
        if (params.surface.w > 0.5) {
            metal = metal * metal_texel;
        }
        let v = normalize(-in.world_pos);
        let brdf = metal_roughness(base, clamp(roughness, MIN_ROUGHNESS, 1.0),
            clamp(metal, 0.0, 1.0), n, l, v);
        // Sun irradiance pi * gain gives a white Lambertian surface `gain * n_dot_l`.
        lit = base * params.light.x + brdf * (PI * params.light.y * n_dot_l);
    }
    var glow = to_linear(params.emission.rgb);
    if (params.emission.w > 0.5) {
        glow = glow * to_linear(glow_texel);
    }
    return vec4<f32>(to_srgb(lit + glow), albedo.a);
}

// glTF's metal-roughness BRDF: Lambert plus GGX with Smith visibility and Schlick Fresnel.
fn metal_roughness(
    base: vec3<f32>, roughness: f32, metal: f32, n: vec3<f32>, l: vec3<f32>, v: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = normalize(l + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);
    let a2 = roughness * roughness * roughness * roughness;
    let d_denominator = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let distribution = a2 / (PI * d_denominator * d_denominator);
    let visibility = 0.5 / (n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2)
        + n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2));
    let specular = distribution * visibility;
    let schlick = pow(1.0 - v_dot_h, 5.0);
    let f_dielectric = DIELECTRIC_F0 + (1.0 - DIELECTRIC_F0) * schlick;
    let dielectric = base / PI * (1.0 - f_dielectric) + vec3<f32>(specular * f_dielectric);
    let conductor = specular * (base + (vec3<f32>(1.0) - base) * schlick);
    return mix(dielectric, conductor, metal);
}

// sRGB decode, per channel: stored value to linear light.
fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let simple = c / 12.92;
    let curve = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(curve, simple, c <= vec3<f32>(0.04045));
}

// Encode linear light for display, clamped like the framebuffer.
fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let simple = clamped * 12.92;
    let curve = pow(clamped, vec3<f32>(1.0 / 2.4)) * 1.055 - vec3<f32>(0.055);
    return select(curve, simple, clamped <= vec3<f32>(0.0031308));
}
