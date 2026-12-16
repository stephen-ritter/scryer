// Lit mesh: albedo with an optional tangent-space normal map, one sun, depth-tested.
// `params.material` selects planet or spacecraft shading; see `material.rs`.

struct ObjParams {
    // Mesh to camera-relative inertial coordinates.
    model: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    // Unit direction toward the sun; .w = 1 enables the normal map.
    sun: vec4<f32>,
    // ambient, intensity, linear-light flag, glow strength; see `Material::param_words`.
    material: vec4<f32>,
    // Glow width and daylight window, from `Material::haze_words`.
    haze: vec4<f32>,
    // Colour of the glow, in map units.
    haze_tint: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: ObjParams;
@group(1) @binding(0)
var albedo_map: texture_2d<f32>;
@group(1) @binding(1)
var albedo_sampler: sampler;
@group(2) @binding(0)
var normal_map: texture_2d<f32>;
@group(2) @binding(1)
var normal_sampler: sampler;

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
    var n = normalize(in.normal);
    if (params.sun.w > 0.5) {
        // The mesh has no tangents: solve dP = T du + B dv from screen-space derivatives.
        let q1 = dpdx(in.world_pos);
        let q2 = dpdy(in.world_pos);
        let r1 = dpdx(in.uv);
        let r2 = dpdy(in.uv);
        let g11 = dot(r1, r1);
        let g12 = dot(r1, r2);
        let g22 = dot(r2, r2);
        let inv = 1.0 / (g11 * g22 - g12 * g12);
        let t = (q1 * (g22 * r1.x - g12 * r2.x) + q2 * (g11 * r2.x - g12 * r1.x)) * inv;
        let b = (q1 * (g22 * r1.y - g12 * r2.y) + q2 * (g11 * r2.y - g12 * r1.y)) * inv;
        let ts = normalize(textureSample(normal_map, normal_sampler, in.uv).xyz * 2.0 - 1.0);
        n = normalize(ts.x * normalize(t) + ts.y * normalize(b) + ts.z * n);
    }
    let cos_sun = dot(n, normalize(params.sun.xyz));
    let lambert = max(cos_sun, 0.0);
    let shade = params.material.x + params.material.y * lambert;
    // Grazing glow; `view` points at the camera, which sits at the origin.
    let view = normalize(-in.world_pos);
    let path = exp(-clamp(dot(n, view), 0.0, 1.0) / params.haze.x);
    let day = clamp(
        (cos_sun - params.haze.y) / (params.haze.z - params.haze.y), 0.0, 1.0);
    let glow = params.material.w * path * day * day * (3.0 - 2.0 * day);
    if (params.material.z > 0.5) {
        // Spacecraft material: light in linear space, then re-encode.
        let lit = to_linear(clamp(albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0))) * shade;
        return vec4<f32>(to_srgb(lit) + params.haze_tint.rgb * glow, albedo.a);
    }
    return vec4<f32>(albedo.rgb * shade + params.haze_tint.rgb * glow, albedo.a);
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
