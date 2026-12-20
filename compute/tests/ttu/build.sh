#!/bin/sh
set -eu
cd "$(dirname "$0")"
glslc --target-env=vulkan1.2 -Werror ttu.comp -o ttu.comp.spv
spirv-val --target-env vulkan1.2 ttu.comp.spv
# pkg-config supplies separate header and linker flags for the system Vulkan loader.
ccflags=$(pkg-config --cflags --libs vulkan)
"${CC:-clang}" -O2 -std=c11 -Wall -Wextra -Werror ttu.c $ccflags -lm -o ttu
headers=$(pkg-config --cflags vulkan)
"${CC:-clang}" -O2 -std=c11 -Wall -Wextra -Werror host_test.c $headers -lm -o host_test
./host_test
