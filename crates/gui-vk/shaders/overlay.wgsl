// The interface layer: egui's triangles, blended over the frame underneath.
//
// egui positions are logical points, origin top left, y down; clip space is
// y up, so the vertex shader negates y and leaves the viewport unflipped.

struct Screen {
    size: vec2<f32>,
};

@group(0) @binding(0) var atlas: texture_2d<f32>;
@group(0) @binding(1) var<uniform> screen: Screen;
@group(0) @binding(2) var sampler_: sampler;

struct VsIn {
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
    // Flat interpolation keeps an 8-bit unorm colour exactly as authored:
    // perspective-correct interpolation weights a vertex colour by its alpha.
    @location(2) @interpolate(flat) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(input: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = vec4<f32>(
        input.position.x / screen.size.x * 2.0 - 1.0,
        1.0 - input.position.y / screen.size.y * 2.0,
        0.0,
        1.0,
    );
    out.uv = input.uv;
    out.color = input.color;
    return out;
}

// egui blends with (ONE, ONE_MINUS_SRC_ALPHA), so texture and vertex colour
// are multiplied, then premultiplied by alpha.
fn premultiply(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(color.rgb * color.a, color.a);
}

@fragment
fn fs_main(input: VsOut) -> @location(0) vec4<f32> {
    return premultiply(textureSample(atlas, sampler_, input.uv) * input.color);
}
