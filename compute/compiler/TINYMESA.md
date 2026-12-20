# Restoring the native NAK compiler

Use ARM64 Python on Apple Silicon. The macOS 14+ wheel's compiler links
against macOS system libraries and Homebrew's zstd at
`/opt/homebrew/opt/zstd/lib/libzstd.1.dylib`. The driver and GPU are not
needed to compile a shader.

Run these commands from the repository root.

```sh
python3 compute/compiler/fetch_tinymesa.py
python3 compute/compiler/fetch_tinymesa.py --check
PYTHONPATH=compute/compiler python3 -c 'from nvgpu_nak import NIRKernel; print(len(NIRKernel("host_probe").compile().sass), "bytes of SASS")'
```

The helper downloads a pinned wheel if the library is missing, checks
the archive digest and extracts only the compiler library. It never
installs a Python package or replaces an existing library. For offline
restoration, supply `--wheel /path/to/tinymesa-25.2.7.2-py3-none-macosx_14_0_arm64.whl`.
The `--check` mode verifies the file offline without executing it. If the
digest differs, preserve the existing file elsewhere before restoring.
If loading fails after verification, check the Python architecture and
`otool -L compute/compiler/libtinymesa.dylib` for missing dependencies.

## Provenance

The [PyPI tinymesa 25.2.7.2 release](https://pypi.org/project/tinymesa/25.2.7.2/)
matches the version in tinygrad's Mesa extra at revision
`737eab85027d0bdf6156d9a59ab80dbd75bcb3f7`. The original local binary
matches the wheel member `tinymesa/libtinymesa.dylib` byte for byte.

| Artifact | SHA-256 |
| --- | --- |
| macOS 14 ARM64 wheel | `c93e4c1779d9e5de54263169a3565aa350be1a27d4112a40a34c62d9574feee0` |
| 15,212,256-byte compiler | `1dd665470e071f40426e26a5e932e9c7b51439defd054fd537eef25d278654c9` |

This reproduces the binary dependency from a published artifact. An
independent source rebuild has not been verified. Changing the compiler
requires rechecking the ctypes layouts, NIR indices and pointer offsets
in `nvgpu_nak.py` before updating either pin.
