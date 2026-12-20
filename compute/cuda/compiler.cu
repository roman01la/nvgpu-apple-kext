// Compile the host half of the exact kernel embedded by Clang in this executable.
#include "copy1d.cu"
#include <cstdio>
#include <cstring>
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        cudaError_t e = (x);                                                                       \
        if (e) {                                                                                   \
            std::fprintf(stderr, "%s failed, code %d\n", #x, (int)e);                              \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
int main() {
    const size_t n = 196627;
    unsigned char a[n], b[n], *x, *y;
    for (size_t i = 0; i < n; i++)
        a[i] = (i * 19 + i / 31) & 255;
    CHECK(cudaMalloc(&x, n));
    CHECK(cudaMalloc(&y, n));
    CHECK(cudaMemcpy(x, a, n, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(y, 0, n));
    tinycudart_copy1d<<<29, 128>>>(y, x, n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(b, y, n, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(y));
    CHECK(cudaFree(x));
    if (std::memcmp(a, b, n))
        return 2;
    std::puts("PASS Clang ARM64 CUDA host registration and triple-chevron launch");
    return 0;
}
