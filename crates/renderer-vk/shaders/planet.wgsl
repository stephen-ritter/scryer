// Lit celestial body: an indexed UV mesh with an equirectangular albedo
// and an optional tangent-space normal map, Lambert-lit by one sun
// direction, depth-tested against everything in the scene pass.
//
// Shade model (deliberately simple; atmosphere, specular, and phase
// arrive later): shade = AMBIENT + max(dot(n_world, sun), 0), color =
// albedo.rgb * shade. With the sun on the boresight and a flat normal,
// a facing surface reads albedo * 1.05, and pure ambient is 0.05 —
// values the CPU tests predict exactly.

const AMBIENT: f32 = 0.05;

struct ObjParams {
    // Unit mesh -> inertial: columns 0..2 carry the planet's axes
    // scaled by its radius, column 3 is the body origin.
    model: mat4x4<f32>,
    // Inertial -> Vulkan clip, as the camera math builds it.
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    // Unit inertial direction toward the sun; .w = 1 enables the
    // normal map, 0 ignores it (the binding still needs a texture).
    sun: vec4<f32>,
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
        // Tangent frame from screen-space derivatives: no tangent
        // attribute was needed in the mesh, and it matches any
        // parameterization. Solve dP = T du + B dv on the pixel plane.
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
    let lambert = max(dot(n, normalize(params.sun.xyz)), 0.0);
    let shade = AMBIENT + lambert;
    return vec4<f32>(albedo.rgb * shade, albedo.a);
}
