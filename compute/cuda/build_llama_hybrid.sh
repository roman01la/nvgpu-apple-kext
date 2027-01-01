#!/usr/bin/env bash
# Build native macOS ARM64 llama.cpp with Hybrid CUDA0 (RTX 5070 via nvgpu-brokerd)
# + MTL0 (Apple Silicon Metal Unified Memory) support in a single zero-VM process.
#
# Usage:
#   ./build_llama_hybrid.sh <path-to-llama.cpp-checkout> [build-dir]
#
# Notes:
#   - Requires native CUDA 13 libraries built via: make -C compute cuda
#   - Requires prebuilt sm_120 libggml-cuda.a (from macuda's build-ggml-cuda.sh or
#     nv-vm CUDA 13 nvcc compile) when building full CUDA kernels; this script wires
#     CMake Metal + static/dynamic link against compute/build/cuda/{libcudart,libcublas,libcublasLt}.dylib.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPUTE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CUDA_OUT="${OUT:-$COMPUTE_DIR/build/cuda}"
MACUDA="${MACUDA:-$CUDA_OUT/macuda/cuda-shim}"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <llama.cpp-dir> [build-dir]" >&2
    exit 2
fi

LLAMA_DIR="$(cd "$1" && pwd)"
BUILD_DIR="${2:-$LLAMA_DIR/build-nvgpu-hybrid}"

for lib in libcudart.dylib libcublas.dylib libcublasLt.dylib; do
    if [[ ! -f "$CUDA_OUT/$lib" ]]; then
        echo "[nvgpu-llama] Missing $CUDA_OUT/$lib — run 'make -C compute cuda' first." >&2
        exit 1
    fi
done

echo "[nvgpu-llama] Configuring Metal + CPU static baseline in $BUILD_DIR ..."
cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_CUDA=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$BUILD_DIR" --target llama-cli llama-bench llama-server

if [[ -f "$MACUDA/build/libggml-cuda.a" && -x "$MACUDA/build/build-backend-reg.sh" ]]; then
    echo "[nvgpu-llama] Linking Hybrid CUDA0 (RTX 5070) + MTL0 (Metal) binaries ..."
    export EGPU_ROOT="$(cd "$MACUDA/.." && pwd)"
    export L="$BUILD_DIR"
    export GGML_BUILD="$MACUDA/build"
    sh "$MACUDA/build/build-backend-reg.sh" cuda-metal
    SDKROOT="$(xcrun --show-sdk-path)"
    for target in llama-cli llama-bench llama-server; do
        obj="$BUILD_DIR/tools/${target#llama-}/CMakeFiles/$target.dir/main.cpp.o"
        [[ -f "$obj" ]] || continue
        out_bin="$BUILD_DIR/bin/${target}-hybrid"
        xcrun clang++ -arch arm64 -isysroot "$SDKROOT" -O3 "$obj" \
            "$BUILD_DIR/src/libllama.a" \
            "$GGML_BUILD/ggml-backend-reg.cuda-metal.o" \
            "$GGML_BUILD/libggml-cuda.a" \
            -L"$CUDA_OUT" -lcublasLt -lcublas -lcudart \
            -Wl,-rpath,"$CUDA_OUT" -Wl,-rpath,"$COMPUTE_DIR/build" \
            "$BUILD_DIR/ggml/src/libggml.a" \
            "$BUILD_DIR/ggml/src/ggml-metal/libggml-metal.a" \
            "$BUILD_DIR/ggml/src/libggml-cpu.a" \
            "$BUILD_DIR/ggml/src/libggml-base.a" \
            -framework Accelerate -framework Metal -framework MetalKit -framework Foundation \
            -o "$out_bin"
        codesign --force --sign - --timestamp=none "$out_bin"
        echo "[nvgpu-llama] Built $out_bin"
    done
    echo ""
    echo "Run a >12 GB model split across RTX 5070 (CUDA0) + Apple Metal (MTL0):"
    echo "  $BUILD_DIR/bin/llama-cli-hybrid -m <model.gguf> -dev CUDA0,MTL0 -sm layer -ts 11,24 -ngl 999"
else
    echo "[nvgpu-llama] Metal baseline built in $BUILD_DIR/bin/."
    echo "[nvgpu-llama] To enable Hybrid CUDA0+MTL0, build sm_120 libggml-cuda.a via $MACUDA/build/build-ggml-cuda.sh and re-run."
fi
