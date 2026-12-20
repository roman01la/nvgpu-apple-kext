# RTX 5070 CUDA performance investigation

The supplied Debian host enumerated Intel graphics and zero NVIDIA PCI devices. No matched desktop RTX 5070 DeepSeek-R1-Distill-Qwen-1.5B run was found in [RigBench](https://huggingface.co/datasets/rigbench-lab/rigbench-local-llm-speeds), [LocalLLMAdvisor](https://huggingface.co/datasets/LocalLLMAdvisor/local-llm-advisor-benchmarks) or the [llama.cpp CUDA discussion](https://github.com/ggml-org/llama.cpp/discussions/15013). Published speed estimates were excluded. The two independent comparisons below use the public models on the local Mac. Neither provides a Linux percentage for DeepSeek.

## Desktop RTX 5070 with Qwen3.5 4B Q4_K_M

The [published row](https://huggingface.co/datasets/LocalLLMAdvisor/local-llm-advisor-benchmarks/blob/5344bd2819acb1fccb43814895a54f14c4e61955/own_measurements.csv) and [leaderboard](https://localllmadvisor.com/leaderboard.html) identify a single GPU on Vast.ai with CUDA 12.8, driver 595.71.05, Threadripper PRO 3955WX and llama.cpp 3e4dfa8f3. The host is classified as Linux from [Vast.ai's Ubuntu host requirements](https://docs.vast.ai/host/verification-stages). The CSV does not specify the OS release. The Mac uses an M2 Max, native ARM64 client ad6c668, sm_120a CUDA 13 kernels, MMQ, no VMM and an external GPU. These comparisons include build, host and driver differences.

Reproduced the [named model](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf) and published parameters. CUDA, 99 GPU layers requested, Flash Attention on, depth 0, microbatch 512, 16 threads, three repetitions. All numbers are mean tokens/s. The public file hash was not provided. Local download hashes matched the publisher.

| Setup | Prompt 512 | Generate 128 |
|---|---:|---:|
| Public CUDA, 16 threads | 7,449.32 | 154.54 |
| Mac installed, 16 threads | 4,182.78 | 91.35 |
| Mac experimental split and prefetch, 16 threads | 5,164.12 | 97.33 |
| Mac installed, 16 threads, polling off | 4,476.51 | 111.72 |
| Mac installed, 6 threads | 4,453.16 | 117.59 |
| Mac split only, 6 threads | 5,514.34 | 116.90 |
| Mac prefetch only, 6 threads | 4,534.68 | 126.36 |
| Mac split and prefetch, 6 threads | 5,567.69 | 126.32 |

The installed Mac runtime reached 56.2% and 59.1% of the reference. The six-thread combined experiment reached 74.7% and 81.7%, with different thread settings. The 16-thread decode samples varied from 86.70 to 99.12 tokens/s. The improvement to 97.33 at 16 threads is within that variability. The separate six-thread tests were much steadier.

* Scheduling on the 12-core Mac mattered. Over 375 steady decode intervals per trace, mean GPU graph time was 7.694 ms at 16 threads and 7.692 ms at six. Time between queue entries fell from 3.845 to 0.324 ms per token. Seven input uploads together took about 0.023 ms on the GPU. The 993,280-byte logits readback took 0.277 ms. These are separate instrumented runs. Inter-entry gaps include CPU work, driver dispatch, synchronization and scheduling.
* The prompt contains 1,356 kernels. The original runtime declines graphs above 1,024, so the host reconstructs ordinary batches. The experimental path submits two resident chains of 1,024 and 332. This improved six-thread prompt throughput by 23.8%. Decode generally fits in 956 grids.
* The prefetch experiment asks the GPU to fetch the next descriptor early when both adjacent grids use at most 16 KiB of shared memory each. It leaves the ordering and cache barriers intact. The combined test matched the installed library byte for byte for a warmed 512-token prompt and 128 greedy decode steps. All 32,033,280 scores were finite. This is a regression check on one sequence.
* Even 7.69 ms just for the original GPU graph exceeds the public reference's 6.47 ms total generation time per token. Eliminating host gaps alone cannot close that difference. A matched NVIDIA trace would be needed to assign the residual to particular kernels, driver scheduling or toolchain changes.

## Llama 2 7B Q4_0 control

[Original RTX 5070 submission](https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14161275) and [scoreboard instructions](https://github.com/ggml-org/llama.cpp/discussions/15013). The contributor specifies WSL Ubuntu, CUDA, VMM on and forced MMQ off. The public commit and CPU settings are unspecified. Local test used the [scoreboard file](https://huggingface.co/TheBloke/Llama-2-7B-GGUF/blob/b4e04e128f421c93a5f1e34ac4d7ca9b0af47b80/llama-2-7b.Q4_0.gguf), default eight threads, five repetitions and 99 requested layers.

| Flash Attention | Setup | Prompt 512 | Generate 128 |
|---|---|---:|---:|
| On | CUDA on WSL | 5,783.44 | 128.21 |
| On | Mac installed | 5,463.62 | 125.02 |
| On | Mac prefetch | 5,324.55 | 130.59 |
| Off | CUDA on WSL | 5,184.75 | 127.54 |
| Off | Mac installed | 3,715.88 | 56.69 |
| Off | Mac prefetch | 3,879.23 | 63.16 |

With Flash Attention on, the prompt and decode graphs fit in 990 and 614 grids. The installed runtime reached 94.5% and 97.5% of the WSL results. With it off, the prompt exceeds the limit at 1,150 grids. Decode interleaves 32 copies among 646 launches and falls back to host replay. The next priority here is supporting resident segments separated by ordered copies. The 130.59 experimental result is within the public result's reported spread of 2.52 tokens/s.

## Original DeepSeek settings on the Mac

The original model, threads (6), prompt (256), generation (64) and repetitions (3) were preserved. See [the raw timing samples](samples.csv).

| Format | Installed prompt | Experimental prefetch prompt | Installed generation | Experimental prefetch generation |
|---|---:|---:|---:|---:|
| Q4_K_M | 14,630.18 | 14,862.93 | 264.95 | 290.24 |
| FP16 | 7,483.04 | 7,510.96 | 150.45 | 155.60 |

On 189 steady decode intervals per format, median graph time fell from 3.348 to 3.022 ms for Q4 and 6.191 to 5.971 ms for FP16. The installed graph occupied about 89% and 93% of median token time. Six uploads took about 0.019 ms combined and reading 607,744 bytes back took 0.166 ms. Sampled graphics clocks were roughly 2.82–2.84 GHz and memory clock 14,001 MHz. The independent SM clock field was unavailable.

On the final timestamped replay, matrix-vector kernels accounted for 2.46 ms of 3.36 ms in Q4 and 5.58 ms of 6.18 ms in FP16. Q4 also spent about 0.31 ms quantizing activations. FP16 prompt timing included 22.57 ms of tensor GEMMs and 3.96 ms of conversions in a 31.37 ms graph. Inter-completion times include launch and barrier costs. These timings describe the Mac only. Both prefetch runs matched the saved 256-token prefill and 64 greedy decode steps bit for bit.

## Transport regression and scope

The broker and compute library were rebuilt during the session. For comparability the later client tests selected the same socket path with NVGPU_NO_SUBMIT_RING=1. A separate profiling run on the new ring failed after 4,681 successful submissions. With 56-byte records the 256 KiB ring had eight bytes left. The producer tried to write a 24-byte pad header there and the consumer rejected that short tail. The isolated [patch](submit-ring-wrap.patch) handles short implicit padding on both sides. A private rebuilt pair completed 10,750 submissions with two wraps, zero dropped profile records and clean firmware halt. The failed run is excluded from timing results.

The optional patches preserve these experiments separately from the default runtime. Apply prefetch.patch and split.patch from the repository root with git apply in a disposable checkout. The split experiment changes the 1,024-grid boundary assumed by the standard fallback test. It supports two chains, each with its own timeline signal. The ring patch only applies to the separate shared-ring development tree. That transport is absent from the socket-based revision here. No binaries, model files or device logs are distributed.
