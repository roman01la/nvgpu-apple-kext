# Broker telemetry and queue timestamps

Build from the repository root with `make userspace` and `make -C compute build/nvgpu-brokerd profile-host`. The latter runs a host-only fixture under AddressSanitizer and UBSan with fake DMA and submission functions. It never opens the GPU. Keep the resulting compute library and broker together.

## Capturing

Use the existing self-cleaning Wine launcher on an otherwise idle GPU. Pass these environment variables to the **new** broker through the launcher. A launcher that reuses another broker cannot change its profiling mode. Do not interrupt an existing session.

```sh
umask 077
capture=$(mktemp -d "${TMPDIR:-/tmp}/nvgpu-profile.XXXXXX")
NVGPU_PROFILE_PATH="$capture/session.jsonl" NVGPU_PROFILE_QUEUES=1 \
    ../win-stack/sikarugir-rtx5070 "$game_exe"
python3 compute/scripts/profile_report.py "$capture/session.jsonl" \
    --timeline > "$capture/timeline.csv"
```

Set `game_exe` to the desired Windows executable. Verify the launcher confirmed a clean firmware halt and broker exit. Follow AGENTS.md shutdown rules for all other clients. The output path must be new. The broker opens it exclusively with mode 0600 before boot and writes JSON Lines after hardware shutdown. A crash or forced exit can leave an empty file. Never force-kill the broker. The capture includes numeric IDs and timings from every client on that broker. Keep it private.

* Unset `NVGPU_PROFILE_PATH` for normal operation. Set it alone to read clocks and utilization every 100 ms without changing GPU commands. The listener reads the existing RUSD page using timestamp guards. It issues no GSP control RPCs. Graphics, SM and memory use actual kHz. Target MHz is recorded separately. Missing readings use -1. The report counts each fresh token once and preserves legitimate zero utilization. A single token cannot establish continuous sampling. Check that both stamps advance under load.
* Also set `NVGPU_PROFILE_QUEUES=1` to bracket each nonempty broker execution batch with two WFI timestamp releases after explicit waits and before signals. This adds serialization and command traffic. Compare against telemetry-only runs. Queue elapsed time includes marker overhead, preemption, in-stream waits and stalls. Overlapping queue times cannot be summed to get frame time or GPU busy percentage. Empty sync submissions are excluded.
* The file ends with a v1 footer containing cleanliness and dropped counts. The capture holds up to 36,000 samples and 524,288 submits. Full per-channel rings skip profiling and count drops without waiting. A failed or unfinished submission has no usable duration. The report excludes those pairs and rejects truncated captures. Check command status before using streamed CSV.

## Aligning the records

`gpu_ns`, `start_ns` and `end_ns` use GPU PTIMER nanoseconds. Compare Vulkan GPU timestamps in that domain after applying the device timestamp period. `mono_ns` is the host CLOCK_MONOTONIC midpoint of a sample spanning `read_ns`, with `wall_ns` for host wall-clock correlation. `host_ns` is the CPU time of marker reservation only. The report uses only the GPU difference for queue elapsed time. CSV pairs a submission midpoint with the nearest sample within 150 ms. The signed delta is sample time minus midpoint. Distinct RUSD blocks can refresh at different times. Their tokens are opaque and a sample is an observation of the latest available data.

`client/channel/engines` identifies the broker client, client-local channel and engine bitmask from nvgpu_vk.h. The broker cannot identify a draw, ray pass or presentation boundary inside an execution batch. Use Vulkan timestamp queries at pass boundaries for that. VKD3D_QUEUE_PROFILE, if enabled in a separate run, adds higher-level queue context. Do not infer GPU execution time from host waits.
