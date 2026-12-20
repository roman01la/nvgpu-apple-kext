#!/bin/sh
# Host-only. Build the project userspace and compute libraries first.
set -eu
cd "$(dirname "$0")/.."
testdir=$(mktemp -d "${TMPDIR:-/tmp}/nvgpu-host.XXXXXX")
trap 'rm -f "$testdir/broker-test"; rmdir "$testdir"' EXIT
xcrun clang -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter \
    -mmacosx-version-min=15.0 -Isrc -Iinclude -I../include -I../userspace \
    -fsanitize=address,undefined -fno-sanitize-recover=all \
    tests/broker_test.c -Lbuild -lnvgpu_compute -L../build -lnvgpudirect -framework CoreFoundation \
    -Wl,-rpath,"$PWD/build" -Wl,-rpath,"$PWD/../build" -o "$testdir/broker-test"
"$testdir/broker-test"
