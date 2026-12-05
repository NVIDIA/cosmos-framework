#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify that the final image contains fixed Python package versions."""

from __future__ import annotations

from importlib import metadata

from packaging.version import Version


FIXED_MINIMUMS = {
    "aiohttp": Version("3.14.4"),
    "brotli": Version("1.2.1"),
    "certifi": Version("2026.10.18"),
    "dnspython": Version("2.9.0"),
    "filelock": Version("4.2.1"),
    "msgpack": Version("1.2.3"),
    "nltk": Version("3.10.4"),
    "pillow": Version("13.0.0"),
    "pyasn1": Version("0.6.5"),
    "pyjwt": Version("2.14.0"),
    "starlette": Version("1.3.1"),
    "urllib3": Version("2.8.0"),
}


def verify_versions() -> None:
    # Check every installed copy: the venv sees system site-packages, and
    # metadata.version() would report only the first, shadowing copy.
    found = set()
    stale = []
    for dist in metadata.distributions():
        package_name = dist.metadata["Name"].lower()
        minimum = FIXED_MINIMUMS.get(package_name)
        if minimum is None:
            continue
        found.add(package_name)
        installed = Version(dist.version)
        if installed < minimum:
            stale.append(
                f"{package_name} {installed} at {dist.locate_file('')} "
                f"is below fixed version {minimum}"
            )
    if stale:
        raise RuntimeError("\n".join(sorted(stale)))
    missing = FIXED_MINIMUMS.keys() - found
    if missing:
        raise RuntimeError(f"Missing CVE-pinned packages: {sorted(missing)}")


def main() -> None:
    verify_versions()
    print("Python CVE package versions verified")


if __name__ == "__main__":
    main()
