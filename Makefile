SDK_PATH   := $(shell xcrun --sdk macosx --show-sdk-path)
CLANG      := $(shell xcrun --find clang)
CLANGXX    := $(shell xcrun --find clang++)
CODESIGN   := codesign

BUILD_DIR  := build
KEXT_NAME  := NVGPUDirect
KEXT_DIR   := $(BUILD_DIR)/$(KEXT_NAME).kext
KEXT_BIN   := $(KEXT_DIR)/Contents/MacOS/$(KEXT_NAME)

KEXT_SRCS  := kext/NVGPUDriver.cpp kext/NVGPUUserClient.cpp kext/NVGPUHDADriver.cpp kext/kmod_info.c
KEXT_OBJS  := $(BUILD_DIR)/NVGPUDriver.o $(BUILD_DIR)/NVGPUUserClient.o $(BUILD_DIR)/NVGPUHDADriver.o $(BUILD_DIR)/kmod_info.o

# Apple Silicon kernel extension flags (arm64e, targeting macOS 15.0+ / Darwin 24.x)
KEXT_COMMON_FLAGS := \
	-arch arm64e \
	-mmacosx-version-min=15.0 \
	-isysroot $(SDK_PATH) \
	-mkernel \
	-DKERNEL -DKERNEL_PRIVATE -DDRIVER_PRIVATE -DAPPLE -DNeXT \
	-isystem $(SDK_PATH)/System/Library/Frameworks/Kernel.framework/Headers \
	-isystem $(SDK_PATH)/System/Library/Frameworks/Kernel.framework/PrivateHeaders \
	-Iinclude \
	-fno-builtin -fno-common \
	-Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations -O2

KEXT_CFLAGS := $(KEXT_COMMON_FLAGS)
KEXT_CXXFLAGS := $(KEXT_COMMON_FLAGS) -fapple-kext -std=c++17 -fno-exceptions -fno-rtti

KEXT_LDFLAGS := \
	-arch arm64e \
	-mmacosx-version-min=15.0 \
	-isysroot $(SDK_PATH) \
	-Xlinker -kext \
	-nostdlib \
	-lkmodc++ -lkmod -lcc_kext

USER_CFLAGS := \
	-arch arm64 -arch x86_64 \
	-mmacosx-version-min=15.0 \
	-isysroot $(SDK_PATH) \
	-Iinclude -Iuserspace \
	-Wall -Wextra -O2

USER_LDFLAGS := \
	-framework IOKit -framework CoreFoundation

.PHONY: all kext userspace verify clean

all: kext userspace

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/NVGPUDriver.o: kext/NVGPUDriver.cpp kext/NVGPUDriver.hpp kext/NVGPUUserClient.hpp include/nvgpu_shared.h | $(BUILD_DIR)
	$(CLANGXX) $(KEXT_CXXFLAGS) -c kext/NVGPUDriver.cpp -o $@

$(BUILD_DIR)/NVGPUUserClient.o: kext/NVGPUUserClient.cpp kext/NVGPUUserClient.hpp kext/NVGPUDriver.hpp include/nvgpu_shared.h | $(BUILD_DIR)
	$(CLANGXX) $(KEXT_CXXFLAGS) -c kext/NVGPUUserClient.cpp -o $@

$(BUILD_DIR)/NVGPUHDADriver.o: kext/NVGPUHDADriver.cpp kext/NVGPUHDADriver.hpp include/nvgpu_shared.h | $(BUILD_DIR)
	$(CLANGXX) $(KEXT_CXXFLAGS) -c kext/NVGPUHDADriver.cpp -o $@

$(BUILD_DIR)/kmod_info.o: kext/kmod_info.c | $(BUILD_DIR)
	$(CLANG) $(KEXT_CFLAGS) -c kext/kmod_info.c -o $@

$(KEXT_BIN): $(KEXT_OBJS) kext/Info.plist
	mkdir -p $(KEXT_DIR)/Contents/MacOS
	cp kext/Info.plist $(KEXT_DIR)/Contents/Info.plist
	$(CLANGXX) $(KEXT_LDFLAGS) $(KEXT_OBJS) -o $(KEXT_BIN)
	$(CODESIGN) --force --sign - --timestamp=none $(KEXT_DIR)

kext: $(KEXT_BIN)

$(BUILD_DIR)/libnvgpudirect.dylib: userspace/nvgpu_client.c userspace/nvgpu_client.h include/nvgpu_shared.h | $(BUILD_DIR)
	$(CLANG) $(USER_CFLAGS) -dynamiclib -fPIC -install_name @rpath/libnvgpudirect.dylib userspace/nvgpu_client.c $(USER_LDFLAGS) -o $@
	$(CODESIGN) --force --sign - --timestamp=none $@

$(BUILD_DIR)/nvgpu-ctl: userspace/nvgpu_ctl.c userspace/nvgpu_client.c userspace/nvgpu_client.h include/nvgpu_shared.h | $(BUILD_DIR)
	$(CLANG) $(USER_CFLAGS) userspace/nvgpu_ctl.c userspace/nvgpu_client.c $(USER_LDFLAGS) -o $@
	$(CODESIGN) --force --sign - --timestamp=none $@

userspace: $(BUILD_DIR)/libnvgpudirect.dylib $(BUILD_DIR)/nvgpu-ctl

verify: all
	@sh scripts/verify_kext.sh $(KEXT_DIR) --build-only

clean:
	rm -rf $(BUILD_DIR)
