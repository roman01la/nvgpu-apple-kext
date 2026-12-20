#!/bin/bash
# Test with a private socket, keeping the GPU owner alive through client exit.
set -eu
N=${COMPUTE:-"$(cd "$(dirname "$0")/.." && pwd)"}
D=${OUT:-"$N/build/cuda"}
cd "$N"
test -x build/nvgpu-brokerd && test -x "$D/verify" && test -x "$D/compiler" || exit 2
if pgrep -x nvgpu-brokerd >/dev/null || test -S /tmp/nvgpu_rtx5070.sock; then
  echo 'A broker is already running. This test requires an idle GPU.' >&2
  exit 2
fi
export DYLD_FALLBACK_LIBRARY_PATH="$N/build:$N/../build:/usr/lib"
unset NVGPU_NO_BROKER NVGPU_REMOTE_BAR1
tmp=$(mktemp -d "$D/verification.XXXXXX")
echo "Results in $tmp"
export NVGPU_BROKER_SOCK="/tmp/nvgpu_cuda_$$.sock"
log="$tmp/broker.log"
client=
build/nvgpu-brokerd >"$log" 2>&1 &
broker=$!
cleanup(){
    local rc=$? shutdown=0
    trap - EXIT
    trap '' INT HUP TERM
    if [[ -n "$client" ]]; then wait "$client" || true; fi
    kill -TERM "$broker" 2>/dev/null || true
    wait "$broker" || shutdown=$?
    tail -6 "$log"
    if ((shutdown)) || ! grep -Fq '[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)' "$log" ||
        ! grep -Fq '[broker] Exited cleanly.' "$log"; then
        echo 'FAIL firmware halt or broker exit' >&2
        exit 4
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
for _ in {1..160}; do
    if grep -q 'READY on' "$log"; then break; fi
    kill -0 "$broker" || exit 3
    sleep .25
done
grep -q 'READY on' "$log" || exit 3
for name in verify compiler; do
    TINYCUDART_STATS=1 TINYNV_GRAPH_RESIDENT=1 TINYNV_CHAIN_DEPTH=32 "$D/$name" >"$tmp/$name.log" 2>&1 &
    client=$!
    rc=0
    wait "$client" || rc=$?
    client=
    cat "$tmp/$name.log"
    if ((rc)); then exit "$rc"; fi
    grep -q '^PASS ' "$tmp/$name.log"
done
# The copy-chain test uses two recordings, four initial launches and
# 131 queued replays. Require actual GPU residency even if fallback is correct.
awk '
  /^\[nvgpu-cuda\]/ {
    for (i = 2; i <= NF; i++) {
      split($i, field, "=")
      count[field[1]] = field[2] + 0
    }
    if (count["records"] == 2 && count["resident_submits"] == 135 &&
        count["resident_grids"] == 135 * 538 && count["batches"] > 0 &&
        count["grids"] > count["batches"]) verified = 1
  }
  END { exit !verified }
' "$tmp/verify.log" || { echo "FAIL missing GPU replay or batching evidence" >&2; exit 5; }
echo "PASS 72630 resident grids in 135 submissions and batched ordinary launches"
