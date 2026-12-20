#version 460
#extension GL_EXT_ray_tracing : require
layout(location=0) rayPayloadInEXT uint value;
void main() {
    value = gl_InstanceCustomIndexEXT == 0 && abs(gl_HitTEXT - 4.0) < 0.001
        ? 0xfeed0001u : 0xbad00001u;
}
