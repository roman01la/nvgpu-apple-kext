// Replace macuda's first-ELF scan. CUDA registration has no explicit size.
// Bound every inner offset by both its container and the readable VM region.
#include <compression.h>
#include <zstd.h>
#include <mach/mach.h>
#include <stdlib.h>
#include <string.h>
#include "cubin.h"
#define MAX_IMG (256u << 20)
static uint16_t u16(const void *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}
static uint32_t u32(const void *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static uint64_t u64(const void *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static size_t readable(const void *p) {
    mach_vm_address_t a = (uintptr_t)p;
    vm_address_t addr = a;
    vm_size_t sz = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t obj = MACH_PORT_NULL;
    kern_return_t r = vm_region_64(mach_task_self(), &addr, &sz, VM_REGION_BASIC_INFO_64,
                                   (vm_region_info_t)&info, &count, &obj);
    if (obj != MACH_PORT_NULL)
        mach_port_deallocate(mach_task_self(), obj);
    if (r || addr > a || a - addr >= sz || !(info.protection & VM_PROT_READ))
        return 0;
    size_t n = sz - (a - addr);
    return n > MAX_IMG ? MAX_IMG : n;
}
size_t checked_cubin(const void *ptr, size_t n) {
    const unsigned char *p = ptr;
    if (!p || n < 64 || n > MAX_IMG || memcmp(p, "\177ELF\2\1", 6) || u16(p + 18) != 190 ||
        p[p[7] == 0x33 ? 48 : 49] != 120 || u16(p + 58) != 64)
        return 0;
    uint64_t off = u64(p + 40), count = u16(p + 60);
    if (!count || off > n || count > (n - off) / 64 || u16(p + 62) >= count)
        return 0;
    size_t end = off + count * 64;
    uint64_t ph = u64(p + 32), psz = (uint64_t)u16(p + 54) * u16(p + 56);
    if (ph > n || psz > n - ph)
        return 0;
    if (psz && ph + psz > end)
        end = ph + psz;
    uint64_t image = 0;
    for (unsigned i = 0; i < count; i++) {
        const unsigned char *s = p + off + i * 64;
        uint64_t a = u64(s + 24), z = u64(s + 32), align = u64(s + 48);
        if (z > MAX_IMG || align > MAX_IMG || (align & (align - 1)))
            return 0;
        uint32_t type = u32(s + 4);
        if (type == 1 || type == 8) {
            uint64_t va = u64(s + 16);
            if (va > MAX_IMG - z)
                return 0;
            image += z + align + 256;
            if (image > MAX_IMG)
                return 0;
        }
        if (type == 8)
            continue;
        if (a > n || z > n - a)
            return 0;
        if (type == 4 || type == 9) {
            unsigned stride = type == 4 ? 24 : 16;
            if (z % stride)
                return 0;
            for (size_t j = 0; j < z; j += stride)
                if (u64(p + a + j) > MAX_IMG - 8)
                    return 0;
        }
        if (a + z > end)
            end = a + z;
    }
    return end;
}
static _Thread_local void *scratch;
int tinycudart_extract_cubin(const void *raw, const void **out, size_t *len) {
    const unsigned char *p = raw;
    size_t n = readable(p);
    if (!out || !len || n < 16)
        return -1;
    *out = NULL;
    *len = 0;
    if (u32(p) == 0x466243b1) {
        p = (void *)(uintptr_t)u64(p + 8);
        n = readable(p);
        if (n < 16)
            return -1;
    }
    if (u32(p) != 0xba55ed50) {
        size_t z = checked_cubin(p, n);
        if (!z)
            return -1;
        *out = p;
        *len = z;
        return 0;
    }
    size_t h = u16(p + 6), bytes = u64(p + 8);
    if (h < 16 || h > n || bytes > n - h)
        return -1;
    p += h;
    while (bytes >= 32) {
        size_t head = u32(p + 4), padded = u64(p + 8);
        if (head < 32 || head > bytes || padded > bytes - head)
            return -1;
        const unsigned char *data = p + head;
        if (u16(p) == 2 && u32(p + 28) == 120) {
            size_t z = padded;
            unsigned flags = head >= 44 ? u32(p + 40) : 0;
            if (flags & (0x2000 | 0x8000 | 0x80000)) {
                if (head < 60)
                    return -1;
                // Both packed (52) and naturally aligned (56) size fields occur
                // in clients. Do not read into the following payload.
                size_t compressed = u32(p + 16), decoded = u64(p + 52);
                if ((!decoded || decoded >= MAX_IMG) && head >= 64)
                    decoded = u64(p + 56);
                if (!compressed)
                    compressed = padded;
                if (compressed > padded || !decoded || decoded >= MAX_IMG)
                    return -1;
                void *tmp = realloc(scratch, decoded + 1);
                if (!tmp)
                    return -1;
                scratch = tmp;
                if (flags & (0x8000 | 0x80000)) {
                    if (ZSTD_decompress(tmp, decoded + 1, data, compressed) != decoded)
                        return -1;
                } else if (compression_decode_buffer(tmp, decoded + 1, data, compressed, NULL,
                                                     COMPRESSION_LZ4_RAW) != decoded)
                    return -1;
                data = tmp;
                z = decoded;
            }
            size_t size = checked_cubin(data, z);
            if (size) {
                *out = data;
                *len = size;
                return 0;
            }
        }
        p += head + padded;
        bytes -= head + padded;
    }
    return -1;
}
// Use the very same parser as the module loader for cross-platform name matching.
int tinycudart_cubin_kernels(const void *ptr, size_t n, char ***names) {
    tinynv_cubin_t elf = {0};
    if (!checked_cubin(ptr, n) || tinynv_cubin_parse(ptr, n, &elf))
        return -1;
    int count = elf.nkernels;
    *names = calloc(count, sizeof(char *));
    if (!*names) {
        tinynv_cubin_free(&elf);
        return -1;
    }
    for (int i = 0; i < count; i++) {
        (*names)[i] = elf.kernels[i].name;
        elf.kernels[i].name = NULL;
    }
    tinynv_cubin_free(&elf);
    return count;
}
