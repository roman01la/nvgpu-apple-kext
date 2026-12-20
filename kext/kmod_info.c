/*
 * kmod_info.c
 *
 * Explicit kmod_info_t declaration required by Apple Silicon's kcgen / Auxiliary
 * Kernel Collection linker when building a kext outside Xcode's kext target.
 */

#include <mach/mach_types.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);

__attribute__((visibility("default")))
KMOD_EXPLICIT_DECL(com.local.driver.NVGPUDirect, "1.2.1", _start, _stop)

__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
