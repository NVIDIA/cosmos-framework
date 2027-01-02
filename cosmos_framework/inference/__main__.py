# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Select the optional Diffusers CLI before importing the native Cosmos3 runner."""

import sys


def main() -> None:
    argv = sys.argv[1:]
    if argv[:2] == ["--backend", "diffusers"] or argv[:1] == ["--backend=diffusers"]:
        from cosmos_framework.inference.diffusers import main as diffusers_main

        diffusers_main(argv)
    else:
        from cosmos_framework.inference.runner import main as native_main

        native_main()


if __name__ == "__main__":
    main()
