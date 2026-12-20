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

$(BUILD)/nvgpu_gsp.o: src/nvgpu_gsp.c include/nvgpu_gsp.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_rm.o: src/nvgpu_rm.c include/nvgpu_rm.h include/nvgpu_gsp.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_compute.o: src/nvgpu_compute.c src/nvgpu_internal.h include/nvgpu_compute.h include/nvgpu_rm.h include/nvgpu_gsp.h include/nvgpu_vk.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_vk.o: src/nvgpu_vk.c src/nvgpu_internal.h src/nvgpu_broker_proto.h src/nvgpu_vk_remote.h include/nvgpu_vk.h include/nvgpu_compute.h include/nvgpu_rm.h include/nvgpu_gsp.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_vk_remote.o: src/nvgpu_vk_remote.c src/nvgpu_vk_remote.h src/nvgpu_broker_proto.h include/nvgpu_vk.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/nvgpu_display.o: src/nvgpu_display.c include/nvgpu_display.h src/nvgpu_internal.h include/nvgpu_rm.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/libnvgpu_compute.dylib: $(BUILD)/nvgpu_gsp.o $(BUILD)/nvgpu_rm.o $(BUILD)/nvgpu_compute.o $(BUILD)/nvgpu_vk.o $(BUILD)/nvgpu_vk_remote.o $(BUILD)/nvgpu_display.o | $(BUILD)
	$(CC) $(CFLAGS) -dynamiclib -install_name @rpath/libnvgpu_compute.dylib $^ $(LDFLAGS) -Wl,-rpath,@loader_path/../../build -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvgpu-brokerd: src/nvgpu_brokerd.c src/nvgpu_broker_proto.h $(BUILD)/libnvgpu_compute.dylib | $(BUILD)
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
