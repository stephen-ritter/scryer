// The pipeline-plumbing triangle: positions from vertex_index, no vertex
// buffers. The color arrives through a uniform buffer — WGSL has no push
// constants, so the same machinery the scene matrices will use proves
// itself here.

@group(0) @binding(0)
var<uniform> color: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2(0.0, -0.8),
        vec2(-0.8, 0.8),
        vec2(0.8, 0.8),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return color;
}
