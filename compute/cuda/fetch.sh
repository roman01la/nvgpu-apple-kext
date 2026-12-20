#!/bin/bash
# Fetch source only. No driver installer, firmware, toolchain or other repositories.
set -euo pipefail
rev=e797e313654ad1c7dd86d60667751ab3872c3a12
dst=$1
if [[ -e "$dst" ]]; then
    if [[ -f "$dst/.nvgpu-revision" && $(cat "$dst/.nvgpu-revision") == "$rev" ]]; then exit 0; fi
    echo "Refusing to replace $dst. Use an empty output directory or set MACUDA." >&2
    exit 2
fi
mkdir -p "$(dirname "$dst")"
tmp=$(mktemp -d "$dst.fetch.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
src="$tmp/source"
git init -q "$src"
git -C "$src" remote add origin https://github.com/Davinchy/macuda.git
git -C "$src" fetch --depth=1 --filter=blob:none origin "$rev"
test "$(git -C "$src" rev-parse FETCH_HEAD)" = "$rev"
git -C "$src" sparse-checkout set cuda-shim
git -C "$src" checkout -q --detach FETCH_HEAD
mkdir "$tmp/archive"
git -C "$src" archive FETCH_HEAD -- LICENSE NOTICE cuda-shim | tar -xf - -C "$tmp/archive"
echo "$rev" > "$tmp/archive/.nvgpu-revision"
mv "$tmp/archive" "$dst"
