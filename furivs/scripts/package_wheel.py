#!/usr/bin/env python3
"""Package the built Linux extension without rebuilding its device images."""

import argparse
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TAG = "cp39-abi3-linux_x86_64"


def workspace_version():
    manifest = (ROOT / "Cargo.toml").read_text()
    section = re.search(r"(?ms)^\[workspace\.package\]\s*\n(.*?)(?=^\[|\Z)", manifest)
    version = re.search(r'^version\s*=\s*"([^"]+)"', section[1], re.M) if section else None
    if not version:
        raise ValueError("Cargo.toml has no workspace.package.version")
    return version[1]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            checksum.update(chunk)
    return base64.urlsafe_b64encode(checksum.digest()).rstrip(b"=").decode()


def package(library, output_dir, version, strip):
    with library.open("rb") as source:
        header = source.read(20)
    if len(header) < 20 or header[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", header, 18)[0] != 62:
        raise ValueError(f"{library} must be a Linux x86-64 ELF library")
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"furivs-{version}-{TAG}.whl"
    info = f"furivs-{version}.dist-info"
    metadata = [
        "Metadata-Version: 2.1",
        "Name: furivs",
        f"Version: {version}",
        "Summary: IVF vector search on FuriosaAI RNGD",
        "License: MIT",
        "Requires-Python: >=3.9",
        "Requires-Dist: numpy",
        "Description-Content-Type: text/markdown",
    ]
    payloads = {
        f"{info}/METADATA": ("\n".join(metadata) + "\n\n" + (ROOT / "README.md").read_text()).encode(),
        f"{info}/LICENSE": (ROOT / "LICENSE").read_bytes(),
        f"{info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: furivs package_wheel.py\nRoot-Is-Purelib: false\nTag: {TAG}\n".encode(),
    }
    with tempfile.TemporaryDirectory(prefix=".furivs-wheel-", dir=output_dir) as stage:
        stage = Path(stage)
        extension = stage / "furivs.abi3.so"
        shutil.copy2(library, extension)
        if strip:
            subprocess.run(["strip", "--strip-debug", str(extension)], check=True)
        record = []
        with zipfile.ZipFile(stage / name, "w", zipfile.ZIP_DEFLATED) as wheel:
            wheel.write(extension, "furivs.abi3.so")
            record.append(("furivs.abi3.so", f"sha256={digest(extension)}", extension.stat().st_size))
            for destination, data in payloads.items():
                wheel.writestr(destination, data)
                checksum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                record.append((destination, f"sha256={checksum}", len(data)))
            record.append((f"{info}/RECORD", "", ""))
            rows = io.StringIO(newline="")
            csv.writer(rows, lineterminator="\n").writerows(record)
            wheel.writestr(f"{info}/RECORD", rows.getvalue())
        os.replace(stage / name, output_dir / name)
    return output_dir / name


def main():
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target/opt-0.10.0"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / target / "release/libfurivs.so")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--no-strip", action="store_true", help="Keep symbols from an already prepared extension")
    parser.add_argument("--print-name", action="store_true", help="Print the current wheel name without packaging")
    args = parser.parse_args()
    try:
        version = workspace_version()
        if args.print_name:
            print(f"furivs-{version}-{TAG}.whl")
        else:
            print(package(args.library, args.output_dir, version, not args.no_strip))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
