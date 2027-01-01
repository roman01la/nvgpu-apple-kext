#!/bin/bash
# Test with a private socket, keeping the GPU owner alive through client exit.
set -eu
N=${COMPUTE:-"$(cd "$(dirname "$0")/.." && pwd)"}
D=${OUT:-"$N/build/cuda"}
cd "$N"
test -x build/nvgpu-brokerd && test -x "$D/verify" && test -x "$D/compiler" && test -x "$D/hybrid-metal" || exit 2
if pgrep -x nvgpu-brokerd >/dev/null || pgrep -x nv-vm >/dev/null || test -S /tmp/nvgpu_rtx5070.sock; then
  echo 'A GPU owner (nvgpu-brokerd or nv-vm) is already running. This test requires an idle GPU.' >&2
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
for name in verify compiler hybrid-metal; do
    TINYCUDART_STATS=1 TINYNV_GRAPH_RESIDENT=1 TINYNV_CHAIN_DEPTH=32 "$D/$name" >"$tmp/$name.log" 2>&1 &
    client=$!
    rc=0
    wait "$client" || rc=$?
    client=
    cat "$tmp/$name.log"
    if ((rc)); then exit "$rc"; fi
    grep -q '^PASS ' "$tmp/$name.log"
done
# Verify resident execution evidence across:
#   - 2 records for 538-grid graph (135 submits, 72,630 grids)
#   - 1 record for 2,050-grid 3-segment graph (6 submits, 4,100 grids)
#   - 2 records for copy/memset-segmented graph (4 submits, 12 grids)
#   - 1 record for Split-K cuBLAS graph (1 submit, 1 grid)
# Total: records == 6, resident_submits == 146, resident_grids == 76,743, plus BAR1 ring & dual CE.
awk '
  /^\[nvgpu-cuda\]/ {
    for (i = 2; i <= NF; i++) {
      split($i, field, "=")
      val[field[1]] = field[2]
      count[field[1]] = field[2] + 0
    }
    if (count["records"] == 6 && count["resident_submits"] == 146 &&
        count["resident_grids"] == 135 * 538 + 2 * 2050 + 2 * 6 + 1 &&
        count["batches"] > 0 && count["grids"] > count["batches"] &&
        val["ring"] == "bar1" && count["dual_ce"] == 1) verified = 1
  }
  END { exit !verified }
' "$tmp/verify.log" || { echo "FAIL missing GPU replay, BAR1 ring, dual-CE, or batching evidence" >&2; exit 5; }
echo "PASS 76,743 resident grids in 146 submissions (BAR1 ring + dual-CE + N-segment + copy-segmented graphs)"
