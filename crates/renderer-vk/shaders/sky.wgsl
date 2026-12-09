// Equirectangular sky on a fullscreen triangle: every pixel's view ray
// is reconstructed from the camera's tangent-plane angles and sampled
// from a 2:1 panorama.
//
// uv convention (matches Unity's equirect decode, which Vizard's
// skyboxes are authored for): for the unit ray `d` in the INERTIAL
// frame,
//     u = 0.5 + atan2(d.z, d.x) / (2 * pi)
//     v = acos(d.y) / pi
// so `u` increases eastward around +Y and `v` runs zenith (0) to nadir
// (1). The u seam is handled by a REPEAT sampler; v stays clamped.

struct Params {
    // Rotation from camera frame to inertial frame; the Basilisk opnav
    // camera axes are +z boresight, +x right, +y down. Pure rotation in
    // a mat4 (no translation): columns 0..2 are the camera axes in
    // inertial coordinates, column 3 is zero.
    view_to_world: mat4x4<f32>,
    // tan(fov/2) per axis; tan_half_fov.x derives from the image aspect.
    tan_half_fov: vec2<f32>,
    pad: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> params: Params;
@group(1) @binding(0)
var panorama: texture_2d<f32>;
@group(1) @binding(1)
var panorama_sampler: sampler;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ray: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VsOut {
    var corners = array<vec2<f32>, 3>(
        vec2(-1.0, -1.0),
        vec2(3.0, -1.0),
        vec2(-1.0, 3.0),
    );
    let p = corners[index];
    var out: VsOut;
    out.clip_position = vec4<f32>(p, 0.0, 1.0);
    // Tangent-plane direction in camera axes for a pixel at NDC p: the
    // clip positions carry w = 1, so interpolation across the triangle
    // is affine and every fragment receives exactly its own ray.
    out.ray = vec3<f32>(p.x * params.tan_half_fov.x, p.y * params.tan_half_fov.y, 1.0);
    return out;
}

const PI: f32 = 3.141592653589793;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let d = normalize((params.view_to_world * vec4<f32>(in.ray, 0.0)).xyz);
    let u = 0.5 + atan2(d.z, d.x) / (2.0 * PI);
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return textureSample(panorama, panorama_sampler, vec2<f32>(u, v));
}
