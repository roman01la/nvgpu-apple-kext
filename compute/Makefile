CC      := xcrun clang
SDK     := $(shell xcrun --show-sdk-path)
CFLAGS  := -arch arm64 -arch x86_64 -mmacosx-version-min=15.0 -isysroot $(SDK) \
           -Iinclude -I../include -I../userspace -Wall -Wextra -Wno-unused-parameter -O2 -std=c11
LDFLAGS := -L../build -lnvgpudirect -framework CoreFoundation -Wl,-rpath,@executable_path/../../build

BUILD   := build

.PHONY: all clean

all: $(BUILD)/libnvgpu_compute.dylib $(BUILD)/nvgpu-boot $(BUILD)/nvgpu-ce-test $(BUILD)/nvgpu-compute-test $(BUILD)/nvgpu-3d-test $(BUILD)/nvgpu-brokerd

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvgpu_gsp.o: src/nvgpu_gsp.c src/nvgpu_gsp_suspend.h include/nvgpu_gsp.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_rm.o: src/nvgpu_rm.c include/nvgpu_rm.h include/nvgpu_gsp.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_compute.o: src/nvgpu_compute.c src/nvgpu_profile.h src/nvgpu_internal.h include/nvgpu_compute.h include/nvgpu_rm.h include/nvgpu_gsp.h include/nvgpu_vk.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_vk.o: src/nvgpu_vk.c src/nvgpu_profile.h src/nvgpu_profile_queue.h src/nvgpu_internal.h src/nvgpu_broker_proto.h src/nvgpu_vk_remote.h include/nvgpu_vk.h include/nvgpu_compute.h include/nvgpu_rm.h include/nvgpu_gsp.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_vk_remote.o: src/nvgpu_vk_remote.c src/nvgpu_vk_remote.h src/nvgpu_broker_proto.h include/nvgpu_vk.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_display.o: src/nvgpu_display.c include/nvgpu_display.h src/nvgpu_internal.h include/nvgpu_rm.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/libnvgpu_compute.dylib: $(BUILD)/nvgpu_gsp.o $(BUILD)/nvgpu_rm.o $(BUILD)/nvgpu_compute.o $(BUILD)/nvgpu_vk.o $(BUILD)/nvgpu_vk_remote.o $(BUILD)/nvgpu_display.o | $(BUILD)
	$(CC) $(CFLAGS) -dynamiclib -install_name @rpath/libnvgpu_compute.dylib $^ $(LDFLAGS) -Wl,-rpath,@loader_path/../../build -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvgpu-brokerd: src/nvgpu_brokerd.c src/nvgpu_profile.h src/nvgpu_profile_writer.h src/nvgpu_broker_proto.h $(BUILD)/libnvgpu_compute.dylib | $(BUILD)
	$(CC) $(CFLAGS) src/nvgpu_brokerd.c -L$(BUILD) -lnvgpu_compute $(LDFLAGS) -Wl,-rpath,@executable_path -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvgpu-boot: src/nvgpu_boot_test.c $(BUILD)/nvgpu_gsp.o | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvgpu-ce-test: src/nvgpu_ce_test.c $(BUILD)/nvgpu_gsp.o $(BUILD)/nvgpu_rm.o | $(BUILD)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvgpu-compute-test: src/nvgpu_compute_test.c $(BUILD)/libnvgpu_compute.dylib | $(BUILD)
	$(CC) $(CFLAGS) src/nvgpu_compute_test.c -L$(BUILD) -lnvgpu_compute $(LDFLAGS) -Wl,-rpath,@executable_path -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvgpu-3d-test: src/nvgpu_3d_test.c $(BUILD)/libnvgpu_compute.dylib | $(BUILD)
	$(CC) $(CFLAGS) src/nvgpu_3d_test.c -L$(BUILD) -lnvgpu_compute $(LDFLAGS) -Wl,-rpath,@executable_path -o $@
	codesign --force --sign - --timestamp=none $@

clean:
	rm -rf $(BUILD)

# Native verification targets are opt-in so building the broker needs no Vulkan SDK.
VULKAN_INC ?= ../../mesa-nvk-macos/include
VULKAN_LIB ?= /opt/homebrew/lib
VKFLAGS = -I$(VULKAN_INC) -O2 -Wall -Wextra -Wno-unused-parameter
VKLIBS = -L$(VULKAN_LIB) -lvulkan -framework Cocoa -framework QuartzCore \
         -framework CoreGraphics -framework ImageIO -framework Metal -framework UniformTypeIdentifiers
VK_SHADERS = upload.comp fma.comp cube.vert cube.frag raytrace.comp probe.rgen probe.rmiss probe.rchit
VK_TESTS = verify upload_test rt_test gaps_test aaa_suite devices_test flow_test

.PHONY: verify-build verify-host
verify-build: all $(BUILD)/gart-test $(BUILD)/nvgpu-disp-test $(addprefix $(BUILD)/vk_rtx5070_,$(VK_TESTS)) \
              $(addprefix $(BUILD)/,$(addsuffix .spv,$(VK_SHADERS)))

$(BUILD)/gart-test: tests/gart_test.c $(BUILD)/libnvgpu_compute.dylib | $(BUILD)
	$(CC) $(CFLAGS) $< -L$(BUILD) -lnvgpu_compute $(LDFLAGS) -Wl,-rpath,@executable_path -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvgpu-disp-test: src/nvgpu_disp_test.c $(BUILD)/libnvgpu_compute.dylib | $(BUILD)
	$(CC) $(CFLAGS) $< -L$(BUILD) -lnvgpu_compute $(LDFLAGS) -Wl,-rpath,@executable_path -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/%.spv: benchmarks/vk_rtx5070_shaders/% | $(BUILD)
	glslangValidator -V --target-env vulkan1.2 $< -o $@.tmp
	spirv-val --target-env vulkan1.2 $@.tmp
	mv $@.tmp $@

$(BUILD)/vk_rtx5070_%: benchmarks/vk_rtx5070_%.m $(wildcard benchmarks/*.h) | $(BUILD)
	$(CC) $(VKFLAGS) $< $(VKLIBS) -o $@

$(BUILD)/vk_rtx5070_%: benchmarks/vk_rtx5070_%.c $(wildcard benchmarks/*.h) | $(BUILD)
	$(CC) $(VKFLAGS) $< $(VKLIBS) -o $@

$(BUILD)/nvgpu-disp-mock: src/nvgpu_disp_mock_test.c src/nvgpu_display.c include/nvgpu_display.h | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

verify-host: $(BUILD)/libnvgpu_compute.dylib $(BUILD)/nvgpu-disp-mock $(BUILD)/vk_rtx5070_selection_test
	$(BUILD)/nvgpu-disp-mock
	$(BUILD)/vk_rtx5070_selection_test
	sh tests/run_broker_tests.sh

.PHONY: profile-host
profile-host: $(BUILD)/libnvgpu_compute.dylib
	xcrun clang -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter -mmacosx-version-min=15.0 \
	    -Isrc -Iinclude -I../include -I../userspace -fsanitize=address,undefined -fno-sanitize-recover=all \
	    tests/profile_test.c -L$(BUILD) -lnvgpu_compute $(LDFLAGS) \
	    -Wl,-rpath,@loader_path -o $(BUILD)/profile-test
	@set -eu; d=$$(mktemp -d "$(BUILD)/profile.XXXXXX"); \
	    trap 'rm -f "$$d/capture.jsonl" "$$d/result.json"; rmdir "$$d"' EXIT; \
	    $(BUILD)/profile-test "$$d/capture.jsonl"; \
	    python3 scripts/profile_report.py "$$d/capture.jsonl" > "$$d/result.json"; \
	    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["counts"]["incomplete"]==64 and d["footer"]["ring_full"]==1 and d["telemetry"]["gpu_pct"]["n"]==1 and d["queue_elapsed_ns_by_client_channel_mask"]["4/5/4"]["median"]==3000000' "$$d/result.json"

# Optional native macuda clients. The default build has no CUDA dependency.
.PHONY: cuda-fetch cuda cuda-check cuda-hardware
cuda-fetch:
	$(MAKE) -C cuda fetch
cuda cuda-check: $(BUILD)/libnvgpu_compute.dylib
	$(MAKE) -C cuda $(if $(filter cuda-check,$@),check,all)
cuda-hardware: $(BUILD)/nvgpu-brokerd $(BUILD)/libnvgpu_compute.dylib
	$(MAKE) -C cuda hardware
