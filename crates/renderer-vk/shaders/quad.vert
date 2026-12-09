#version 450

// Fullscreen triangle: vertices come from gl_VertexIndex, uv follows NDC
// with v = 0 on the top scanline (Vulkan framebuffers and uploaded RGBA
// rows both start top-left).

layout(location = 0) out vec2 uv;

void main()
{
    vec2 positions[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2(3.0, -1.0),
        vec2(-1.0, 3.0)
    );
    vec2 p = positions[gl_VertexIndex];
    uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
