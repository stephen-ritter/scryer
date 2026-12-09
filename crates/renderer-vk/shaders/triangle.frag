#version 450

layout(location = 0) out vec4 out_color;

layout(push_constant) uniform Push {
    vec4 color;
} push;

void main()
{
    out_color = push.color;
}
