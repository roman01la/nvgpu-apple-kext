#!/bin/sh
set -eu

SRC="build/NVGPUDirect.kext"
DST="/Library/Extensions/NVGPUDirect.kext"

if [ ! -d "$SRC" ]; then
    echo "Error: $SRC not found. Run 'make' first." >&2
    exit 1
fi

if [ "$(id -u)" -ne 0 ]; then
    echo "Please run with sudo: sudo sh scripts/install_kext.sh" >&2
    exit 1
fi

echo "Checking SIP status..."
csrutil status || true

echo "Installing $SRC -> $DST ..."
rm -rf "$DST"
cp -R "$SRC" "$DST"
chown -R root:wheel "$DST"
chmod -R 755 "$DST"
chmod 644 "$DST/Contents/Info.plist"

echo "Validating extension with kmutil print-diagnostics..."
kmutil print-diagnostics -p "$DST" -a arm64e || true

echo "Loading / triggering Auxiliary Kernel Collection rebuild..."
kmutil load -z -p "$DST" || {
    echo ""
    echo "NOTE: On Apple Silicon, newly added kexts are compiled into the Auxiliary"
    echo "Kernel Collection (AuxKC) and require a reboot to activate."
    echo "Run 'sudo kmutil rebuild' (or approve in System Settings -> Privacy & Security"
    echo "if prompted) and reboot."
}
