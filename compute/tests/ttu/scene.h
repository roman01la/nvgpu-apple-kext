#pragma once
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

/* Use the final block and every 73rd block to exercise four hardware
 * levels, partial nodes, and multiple workgroups. */
static unsigned primitive(unsigned p, bool deep) {
    return deep ? (p == 23 ? 1752 : 73 * p) : p;
}

/* Each triangle is a unit right triangle. The three disjoint grids cover
 * the initial positions, BLAS-only geometry motion and final TLAS motion.
 * Multiplication by 7 permutes 24 entries and is its own inverse mod 24. */
static void scene(float *vertices, VkAccelerationStructureInstanceKHR *instances, unsigned n,
                  unsigned phase, VkDeviceAddress addr, bool deep) {
    unsigned moved = phase >= 2, raised = phase >= 1;
    if (deep && phase < 2) {
        for (unsigned j = 0; j < 1753; ++j) {
            float z = 200.f + (float)(j % 101);
            float v[9] = {-8, 1, z, -7, 1, z, -8, 2, z};
            memcpy(vertices + 9 * j, v, sizeof v);
        }
    }
    if (phase < 2)
        for (unsigned p = 0; p < 24; p++) {
            unsigned k = (7 * p) % 24;
            float x = 2 * (k % 6), y = 2 * (k / 6) + 10 * raised, z = 2 + p % 3 + raised;
            float v[9] = {x, y, z, x + 1, y, z, x, y + 1, z};
            memcpy(vertices + 9 * primitive(p, deep), v, sizeof v);
        }
    for (unsigned i = 0; i < n; i++)
        instances[i] = (VkAccelerationStructureInstanceKHR){
            .transform = {{{1, 0, 0, 32 * i + 14 * moved}, {0, 1, 0, 0}, {0, 0, 1, i + 2 * moved}}},
            .instanceCustomIndex = 100 + i + 1000 * moved,
            .flags = (i & 1) ? VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR : 0,
            .mask = phase == 3 && i == 0 ? 0 : 255,
            .accelerationStructureReference = addr};
}

static unsigned check_rays(const uint32_t *results, unsigned n, unsigned phase, bool deep) {
    unsigned moved = phase >= 2, raised = phase >= 1, errors = 0;
    for (unsigned r = 0; r < n * 72; r++) {
        unsigned i = r / 72, slot = r % 72 / 24, p = (r % 24 * 7) % 24;
        bool hit = slot == raised + moved && !(phase == 3 && i == 0);
        const uint32_t *a = results + 4 * r;
        float t;
        memcpy(&t, &a[3], 4);
        float want = 2 + p % 3 + raised + i + 2 * moved;

        if (hit ? (a[0] != i || a[1] != 100 + i + 1000 * moved || a[2] != primitive(p, deep) || !isfinite(t) ||
                   fabsf(t - want) > 0.0001f)
                : (a[0] | a[1] | a[2] | a[3]) != 0) {
            if (errors++ < 10)
                fprintf(stderr, "n=%u phase=%u r=%u hit=%u i=%u p=%u t=%g actual=%u,%u,%u,%g\n", n,
                        phase, r, hit, i, primitive(p, deep), want, a[0], a[1], a[2], t);
        }
    }

    return errors;
}
