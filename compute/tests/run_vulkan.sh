#!/bin/bash
# Native RTX verification. Run make -C compute verify-build first.
set -eu
K=$(cd "$(dirname "$0")/../.." && pwd)
M=${MESA_ROOT:-"$K/../mesa-nvk-macos"}
B="$K/compute/build"
export VK_DRIVER_FILES="${NVK_ICD:-$M/build-macos/src/nouveau/vulkan/nouveau_devenv_icd.aarch64.json}"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
export VK_LOADER_DRIVERS_SELECT='*nouveau*'
export DYLD_FALLBACK_LIBRARY_PATH="$B:$K/build:/usr/lib"
export MESA_SHADER_CACHE_DISABLE=true
unset NVGPU_NO_BROKER NVGPU_REMOTE_BAR1
if ! test -f "$VK_DRIVER_FILES" || ! test -x "$B/vk_rtx5070_devices_test"; then
    echo 'Build the macOS ICD and compute verify-build first.' >&2
    exit 2
fi
if pgrep -x nvgpu-brokerd >/dev/null || test -S /tmp/nvgpu_rtx5070.sock; then
    echo 'Existing broker detected. This verification requires exclusive ownership.' >&2
    exit 2
fi
out=$(mktemp -d "$B/verification.XXXXXX")
echo "Results in $out"
export NVGPU_BROKER_SOCK="/tmp/nvgpu_test_$$.sock"
log="$out/broker.log"
"$B/nvgpu-brokerd" >"$log" 2>&1 &
broker=$!
finish(){
    local result=$? shutdown=0
    trap - EXIT
    trap '' TERM INT HUP
    kill -TERM "$broker" 2>/dev/null || true
    wait "$broker" || shutdown=$?
    tail -6 "$log"
    if ((shutdown)) || ! grep -Fq '[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)' "$log" ||
        ! grep -Fq '[broker] Exited cleanly.' "$log"; then
        echo 'FAIL firmware halt or broker shutdown' >&2
        exit 4
    fi
    exit "$result"
}
trap finish EXIT
trap 'exit 1' TERM INT HUP
for _ in {1..160}; do
    if grep -q 'READY on' "$log"; then break; fi
    kill -0 "$broker" || exit 3
    sleep .25
done
grep -q 'READY on' "$log" || exit 3

run_case(){
    local name=$1
    shift
    echo "Running $name"
    if ! "$@" >"$out/$name.log" 2>&1; then
        cat "$out/$name.log" >&2
        exit 1
    fi
    cat "$out/$name.log"
}
if (($# == 0)); then set -- gart devices upload compute 3d rt flow; fi
for test_name in "$@"; do
    case "$test_name" in
        gart) run_case gart "$B/gart-test";;
        upload) run_case upload "$B/vk_rtx5070_upload_test" "$B/upload.comp.spv";;
        devices|flow) run_case "$test_name" "$B/vk_rtx5070_${test_name}_test";;
        compute|3d) run_case "$test_name" "$B/vk_rtx5070_verify" "$B" "$out/cube.png" "--$test_name-only";;
        rt) run_case rt "$B/vk_rtx5070_rt_test" "$B/raytrace.comp.spv" "$out/ray.png";;
        gaps) NVGPU_REMOTE_BAR1=1 NVGPU_NO_BAR1=0 run_case gaps "$B/vk_rtx5070_gaps_test" "$B";;
        multi) NVGPU_NO_BAR1=1 run_case multi "$B/vk_rtx5070_gaps_test" "$B" --multiprocess;;
        aaa) run_case aaa "$B/vk_rtx5070_aaa_suite" "$B";;
        *) echo "Unknown test $test_name" >&2; exit 2;;
    esac
done
