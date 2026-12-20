#!/bin/sh
set -eu

KEXT="${1:-build/NVGPUDirect.kext}"

echo "=== 1. Mach-O Architecture, Type & _kmod_info ==="
file "$KEXT/Contents/MacOS/NVGPUDirect"
lipo -info "$KEXT/Contents/MacOS/NVGPUDirect" || true
nm "$KEXT/Contents/MacOS/NVGPUDirect" | grep -E "kmod_info|_start|_stop" || true

echo ""
echo "=== 2. Code Signature ==="
codesign -dv --verbose=2 "$KEXT" 2>&1 || true

echo ""
echo "=== 3. kmutil libraries (KPI symbol resolution against running kernelcache) ==="
kmutil libraries -p "$KEXT" -a arm64e 2>&1 || true

echo ""
echo "=== 4. kmutil print-diagnostics ==="
kmutil print-diagnostics -p "$KEXT" -a arm64e 2>&1 || true

echo ""
echo "=== 5. Check live IORegistry match ==="
ioreg -c NVGPUDriver -r -l | head -n 40 || true
