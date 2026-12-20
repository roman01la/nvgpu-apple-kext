// CPU-only geometric cross-check. This executable does not link libvulkan.
#include "scene.h"

int main(void) {
    float vertices[24 * 9];
    VkAccelerationStructureInstanceKHR instances[13];
    unsigned rays = 0, hits = 0;
    for (unsigned n = 1; n <= 13; n++) {
        for (unsigned phase = 0; phase < 5; phase++) {
            scene(vertices, instances, n, phase, 1, false);
            uint32_t results[13 * 72 * 4] = {0};
            for (unsigned r = 0; r < 72 * n; r++) {
                unsigned slot = (r % 72) / 24;
                float x = (r / 72) * 32 + 2 * (r % 6) + (slot == 2 ? 14 : 0) + .25f;
                float y = 2 * ((r % 24) / 6) + (slot > 0 ? 10 : 0) + .375f;
                uint32_t *hit = results + 4 * r;
                float nearest = 100;
                for (unsigned i = 0; i < n; i++) {
                    if (!instances[i].mask)
                        continue;
                    const VkTransformMatrixKHR *m = &instances[i].transform;
                    for (unsigned p = 0; p < 24; p++) {
                        const float *v = vertices + p * 9;
                        // Translation-only instances and XY triangles. Solve for barycentrics at the
                        // ray.
                        float dx = x - m->matrix[0][3] - v[0], dy = y - m->matrix[1][3] - v[1];
                        float ax = v[3] - v[0], ay = v[4] - v[1], bx = v[6] - v[0], by = v[7] - v[1];
                        float det = ax * by - ay * bx;
                        if (det == 0)
                            return 1;
                        float u = (dx * by - dy * bx) / det, w = (ax * dy - ay * dx) / det;
                        if (u < 0 || w < 0 || u + w > 1)
                            continue;
                        float t = m->matrix[2][3] + v[2] * (1 - u - w) + v[5] * u + v[8] * w;
                        if (t < .01f || t >= nearest)
                            continue;
                        nearest = t;
                        hit[0] = i;
                        hit[1] = instances[i].instanceCustomIndex;
                        hit[2] = p;
                        memcpy(&hit[3], &t, sizeof t);
                    }
                }
                rays++;
                hits += nearest < 100;
            }
            if (check_rays(results, n, phase, false))
                return 1;
        }
    }
    printf("CPU geometry check passed for %u rays (%u hits, %u misses)\n", rays, hits, rays - hits);
    return rays != 32760 || hits != 10608;
}
