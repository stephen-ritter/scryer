#version 450

// The pipeline-plumbing triangle: positions from gl_VertexIndex, no vertex
// buffers. Clip space has y pointing down in Vulkan, so vertex 0 is the
// top apex of a triangle that covers the framebuffer center.

void main()
{
    vec2 positions[3] = vec2[3](
        vec2(0.0, -0.8),
        vec2(-0.8, 0.8),
        vec2(0.8, 0.8)
    );
    gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
}
