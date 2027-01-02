# Native Apple Silicon CUDA clients. Never build macuda's PCI, RM or firmware stack.
COMPUTE ?= $(abspath ..)
OUT ?= $(COMPUTE)/build/cuda
MACUDA ?= $(OUT)/macuda/cuda-shim
CUDA_INCLUDE ?= $(MACUDA)/cuda-13/include
LLVM ?= /opt/homebrew/opt/llvm
CC := xcrun clang
CXX := xcrun clang++
NV := $(MACUDA)/libtinynv
RT := $(MACUDA)/libtinycudart
BL := $(MACUDA)/libtinycublas
FLAGS := -arch arm64 -mmacosx-version-min=15.0 -O2 -g -fPIC -Wall -Wextra -Wno-unused-parameter -MMD -MP
ZSTD ?= /opt/homebrew/opt/zstd
CPPFLAGS := -I$(ZSTD)/include -I$(MACUDA)/include -I$(NV)/include -I$(NV)/src -I$(RT) -I$(COMPUTE)/include -I$(COMPUTE)/src -I$(COMPUTE)/../include -I$(COMPUTE)/../userspace -isystem $(CUDA_INCLUDE)
CFLAGS := $(FLAGS) -std=c11
LD := -arch arm64 -mmacosx-version-min=15.0 -L$(COMPUTE)/build -lnvgpu_compute -lcompression -L$(ZSTD)/lib -lzstd -Wl,-rpath,@loader_path/.. -Wl,-rpath,@loader_path/../../../build
RTOBJ := $(addprefix $(OUT)/,cudart.o runtime.o cudart_api.o graph.o hostpool.o demangle.o copy2d_cubin.o)
BOBJ := $(addprefix $(OUT)/,cublas.o tc_sm120.o gemm_cubin.o nvgpu_tc_sm120_cubin.o)
LTOBJ := $(OUT)/cublaslt.o
DRV := $(addprefix $(OUT)/,broker.o fatbinary.o cubin.o image.o qmd.o err.o)
DEMANGLE := $(LLVM)/lib/libLLVMDemangle.a
.PHONY: all check
all: $(OUT)/libcudart.dylib $(OUT)/libcuda_baremetal.dylib $(OUT)/libcublas.dylib $(OUT)/libcublasLt.dylib $(OUT)/libtinycudart.a $(OUT)/libtinycublas.a $(OUT)/libtinycublaslt.a $(OUT)/libtinynv.a
$(OUT):
	mkdir -p $@
vpath %.c . $(RT) $(NV)/src $(BL)
$(OUT)/%.o: %.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
$(OUT)/demangle.o: $(RT)/demangle.cpp | $(OUT)
	$(CXX) $(FLAGS) -std=c++17 -isystem $(LLVM)/include -c $< -o $@
$(OUT)/copy%_cubin.c: $(RT)/copy%.sm_120.cubin | $(OUT)
	xxd -i -n copy$*_cubin $< > $@
$(OUT)/gemm_cubin.c: $(BL)/gemm.sm_120.cubin | $(OUT)
	xxd -i -n gemm_cubin $< > $@
$(OUT)/nvgpu_tc_sm120_cubin.c: kernels/nvgpu_tc_sm120.cubin | $(OUT)
	xxd -i -n nvgpu_tc_sm120_cubin $< > $@
$(OUT)/%_cubin.o: $(OUT)/%_cubin.c
	$(CC) $(CFLAGS) -c $< -o $@
$(OUT)/libtinycudart.a: $(RTOBJ) Makefile
	libtool -static -o $@ $(RTOBJ)
$(OUT)/libtinycublas.a: $(BOBJ)
	libtool -static -o $@ $^
$(OUT)/libtinycublaslt.a: $(LTOBJ)
	libtool -static -o $@ $^
$(OUT)/libtinynv.a: $(DRV)
	libtool -static -o $@ $^
$(OUT)/libcudart.dylib: $(RTOBJ) $(DRV) $(DEMANGLE) $(COMPUTE)/build/libnvgpu_compute.dylib
	$(CXX) -dynamiclib -install_name @rpath/$(@F) $(RTOBJ) $(DRV) $(DEMANGLE) $(LD) -o $@
	codesign --force --sign - --timestamp=none $@
$(OUT)/libcuda_baremetal.dylib: $(OUT)/libcudart.dylib
	ln -sf libcudart.dylib $@
$(OUT)/libcublas.dylib: $(BOBJ) $(OUT)/libcudart.dylib
	$(CC) -arch arm64 -dynamiclib -install_name @rpath/$(@F) $(BOBJ) -L$(OUT) -lcudart -Wl,-rpath,@loader_path -o $@
	codesign --force --sign - --timestamp=none $@
$(OUT)/libcublasLt.dylib: $(LTOBJ) $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib
	$(CC) -arch arm64 -dynamiclib -install_name @rpath/$(@F) $(LTOBJ) -L$(OUT) -lcublas -lcudart -Wl,-rpath,@loader_path -o $@
	codesign --force --sign - --timestamp=none $@
-include $(wildcard $(OUT)/*.d)
$(OUT)/cudart.o $(OUT)/cudart_api.o $(OUT)/graph.o: $(OUT)/%.o: $(RT)/%.c %.patch | $(OUT)
	cp $< $(OUT)/$*.c
	patch -s -F 0 $(OUT)/$*.c < $*.patch
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $(OUT)/$*.c -o $@
$(OUT)/cublas.o: $(BL)/cublas.c cublas.patch | $(OUT)
	cp $< $(OUT)/cublas.c
	patch -s -F 0 $(OUT)/cublas.c < cublas.patch
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $(OUT)/cublas.c -o $@
$(OUT)/verify: $(OUT)/verify.o $(OUT)/copy1d_cubin.o $(OUT)/libcudart.dylib $(OUT)/libcublas.dylib $(OUT)/libcublasLt.dylib
	$(CC) -arch arm64 $(OUT)/verify.o $(OUT)/copy1d_cubin.o -L$(OUT) -lcublasLt -lcublas -lcudart -lcompression -L$(ZSTD)/lib -lzstd -Wl,-rpath,@executable_path -o $@
$(OUT)/hybrid-metal: hybrid_metal.m $(OUT)/libcudart.dylib $(OUT)/libcublas.dylib
	$(CC) -arch arm64 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Wno-unused-parameter -fobjc-arc -isystem $(CUDA_INCLUDE) hybrid_metal.m -L$(OUT) -lcublas -lcudart -framework Metal -framework Foundation -Wl,-rpath,@executable_path -o $@
	codesign --force --sign - --timestamp=none $@
check: all $(OUT)/verify $(OUT)/compiler $(OUT)/hybrid-metal
	NVGPU_NO_BROKER=1 DYLD_FALLBACK_LIBRARY_PATH=$(COMPUTE)/build:$(COMPUTE)/../build:/usr/lib $(OUT)/verify offline
$(OUT)/compiler.o: compiler.cu $(RT)/copy1d.cu $(RT)/copy1d.sm_120.cubin | $(OUT)
	$(LLVM)/bin/clang++ -std=c++17 -O2 -isysroot $(shell xcrun --show-sdk-path) -x cuda --cuda-host-only --offload-arch=sm_120 --cuda-path=$(abspath $(CUDA_INCLUDE)/..) -nocudalib -Wno-unknown-cuda-version -include $(MACUDA)/spike/tinycudart_compat.h -I$(CUDA_INCLUDE)/cccl -I$(RT) -Xclang -fcuda-include-gpubinary -Xclang $(RT)/copy1d.sm_120.cubin -c $< -o $@
$(OUT)/compiler: $(OUT)/compiler.o $(OUT)/libtinycudart.a $(OUT)/libtinynv.a
	$(CXX) $^ $(DEMANGLE) $(LD) -o $@

.PHONY: hardware
hardware: check
	COMPUTE="$(COMPUTE)" OUT="$(OUT)" ./run.sh
.PHONY: fetch
fetch:
	./fetch.sh "$(OUT)/macuda"
