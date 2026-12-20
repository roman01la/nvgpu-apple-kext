"""Restore or verify the ARM64 Mesa binary used by nvgpu_nak.py, without pip."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile

from nvgpu_nak import _LIB_PATH, _TINYMESA_SHA256, _verify_tinymesa

URL = ("https://files.pythonhosted.org/packages/9d/c8/"
       "ad3c2ff59fbfb9f56fda7c951100a8db147b49dadb63064a82c90c10e2fc/"
       "tinymesa-25.2.7.2-py3-none-macosx_14_0_arm64.whl")
WHEEL_SHA256 = "c93e4c1779d9e5de54263169a3565aa350be1a27d4112a40a34c62d9574feee0"


def restore(wheel):
    if wheel:
        data = wheel.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as src:
            data = src.read(6866230 + 1)
    if hashlib.sha256(data).hexdigest() != WHEEL_SHA256:
        raise RuntimeError(f"Wheel digest mismatch, expected {WHEEL_SHA256}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        lib = archive.read("tinymesa/libtinymesa.dylib")
    _verify_tinymesa(lib)
    target = Path(_LIB_PATH)
    # Link only the complete, verified file. Never replace an existing library.
    with tempfile.NamedTemporaryFile(dir=target.parent) as out:
        out.write(lib)
        out.flush()
        os.link(out.name, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the local binary offline")
    mode.add_argument("--wheel", type=Path, help="restore from a local wheel offline")
    args = parser.parse_args()
    target = Path(_LIB_PATH)
    if not args.check and (args.wheel or not target.exists()):
        restore(args.wheel)
    _verify_tinymesa(target.read_bytes())
    print(f"Verified {target} (SHA-256 {_TINYMESA_SHA256})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, zipfile.BadZipFile) as error:
        raise SystemExit(f"{error}\nSee compute/compiler/TINYMESA.md.") from error
