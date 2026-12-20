# GB205 Vulkan ray-query update test

Run `sh build.sh` here with Clang, pkg-config, Vulkan headers and loader, glslc and spirv-val installed. This compiles `ttu` and `ttu.comp.spv`, validates the shader and runs only `host_test`. That CPU executable has no Vulkan loader dependency. It intersects the same uploaded vertices and translated instances against every ray and checks the analytic oracle. Expect 32,760 rays, 10,608 hits and 22,152 misses.

## GPU coverage

The Vulkan binary selects Mesa NVK on PCI ID 10de:2f04. It accepts an optional shader path, defaulting to `./ttu.comp.spv`. Both runs require the patched Mesa fork with a 56-byte NVK acceleration structure header. Use the Mesa loader environment and the existing single self-cleaning broker harness from the project guides. Inside that harness, run `NVK_GB205_TTU=0 ./ttu` and `NVK_GB205_TTU=1 ./ttu` as separate clients. Close clients first, terminate the broker with SIGTERM, wait, and verify clean GSP halt and broker exit. Never use SIGKILL.

For each instance count from 1 through 13, the shader probes all three grids throughout these phases.

| Phase | Geometry and instances | Expected TLAS root with TTU enabled |
| --- | --- | --- |
| 0 | Build a 24-triangle opaque BLAS and translated TLAS instances | Present through 12 instances |
| 1 | Move vertices and update both structures in place | Present through 12 instances |
| 2 | Change instance translations and custom IDs, update TLAS only | Present through 12 instances |
| 3 | Set instance zero's mask to zero, update TLAS only | Absent |
| 4 | Restore full visibility, update TLAS only | Present through 12 instances |

All rays use flags zero, mask 255 and no facing cull. Hits must match instance ID, custom ID, primitive ID and distance within 0.0001. Unequal barycentrics must match (0.25, 0.375) and odd instances flip the expected face orientation. Misses must write zero. Set `TEST_DEEP_BLAS=1` on either client to distribute the same 24 visible triangles across 1,753 primitives, including the last leaf. Other triangles stay outside the test volume. This exercises four levels, partial nodes and multiple workgroups. Every phase overwrites the output with a sentinel before dispatch.

The test copies the first 56 bytes of both structures after each build or update. Enabled runs require a usable BLAS root throughout. Disabled runs require both roots to be zero. A zero TLAS root allows hybrid traversal through a native BLAS where supported. The header check verifies publication of native trees. Confirming actual TTU instruction execution requires independent GPU instrumentation.

The program returns nonzero for any mismatch. A successful run ends with `32760 rays, 0 errors`.
