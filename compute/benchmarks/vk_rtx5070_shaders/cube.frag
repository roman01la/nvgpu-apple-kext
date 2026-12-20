#version 450
layout(location=0) in vec3 shaded;
layout(location=0) out vec4 pixel;
void main() { pixel = vec4(shaded, 1); }
