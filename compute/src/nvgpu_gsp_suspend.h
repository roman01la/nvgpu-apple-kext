/* GB205 suspend completion. Use the same MAILBOX0 suspended interrupt as
 * _kgspIsProcessorSuspended in NVIDIA kernel_gsp_tu102.c. Require a fresh
 * acknowledgement plus two matching terminal samples, separated by a poll.
 * CPUCTL 0x2a0 was observed BEFORE the GSP resumed to process suspend. */
#ifndef NVGPU_GSP_SUSPEND_H
#define NVGPU_GSP_SUSPEND_H
#include <stdbool.h>
#include <stdint.h>

static inline bool nvgpu_gsp_suspend_sample(uint32_t before, uint32_t cpuctl,
                                            uint32_t mailbox, bool *previous)
{
    bool terminal = before == 0 && mailbox == 0x80000000U && cpuctl == 0x410U;
    bool confirmed = terminal && *previous;
    *previous = terminal;
    return confirmed;
}
#endif
