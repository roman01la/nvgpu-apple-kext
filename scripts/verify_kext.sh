#!/bin/sh
# Build validation is separate from macOS approval of an installed bundle.
set -eu
KEXT="${1:-build/NVGPUDirect.kext}"
binary="$KEXT/Contents/MacOS/NVGPUDirect"
plist="$KEXT/Contents/Info.plist"
plutil -lint "$plist"
EXPECTED_MATCH='0x2b8510de 0x2b8710de 0x2bb110de 0x2bb410de 0x2bb310de 0x2c0210de 0x2c0510de 0x2c3110de 0x2c3410de 0x2f0410de 0x2d0410de 0x2d0510de 0x2d3010de 0x2d8310de'
test "$(plutil -extract IOKitPersonalities.NVGPUDirect_RTX5070.IOPCIPrimaryMatch raw "$plist")" = "$EXPECTED_MATCH"
file "$binary" | grep 'kext bundle'
lipo "$binary" -verify_arch arm64e
symbols=$(nm "$binary")
for symbol in _kmod_info __start __stop; do
    printf '%s\n' "$symbols" | grep " $symbol\$"
done
codesign --verify --strict --verbose=1 "$KEXT"
codesign -dv --verbose=2 "$KEXT" 2>&1
kmutil libraries -p "$KEXT" -a arm64e
rc=0
diag=$(kmutil print-diagnostics -p "$KEXT" -a arm64e 2>&1) || rc=$?
printf '%s\n' "$diag"
printf '%s\n' "$diag" | grep -q 'Dependencies: OK'
if [ "$rc" -ne 0 ] || printf '%s\n' "$diag" | grep -Eq '^Error:|failed:|Filesystem error:'; then
    echo "Deployment verification FAILED for $KEXT. Local builds are user-owned and ad-hoc signed." >&2
    if [ "${2:-}" != "--build-only" ]; then exit 1; fi
fi
echo 'Build checks passed for arm64e, device match, symbols, signature integrity and dependencies.'
