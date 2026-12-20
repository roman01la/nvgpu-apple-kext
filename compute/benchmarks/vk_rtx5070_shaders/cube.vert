#version 450
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 color;
layout(location=0) out vec3 shaded;
layout(push_constant) uniform Matrices { mat4 mvp; mat4 model; };
void main() {
    gl_Position = mvp * vec4(position, 1);
    vec3 n = normalize(mat3(model) * normal);
    shaded = color * (0.35 + 0.65 * max(0.0, dot(n, normalize(vec3(1, 2, 3)))));
}
