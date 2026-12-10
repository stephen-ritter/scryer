// The pipeline-plumbing triangle: positions from vertex_index, no vertex
// buffers. WGSL has no push constants, so the color arrives as a uniform
// buffer, the same route the scene matrices take.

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
