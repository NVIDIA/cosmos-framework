# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Train a Python-config experiment (``--config <config.py> --experiment-module ... experiment=<name>``).

The public name of :mod:`cosmos_framework.scripts.training.train`; the simulation recipes and skills
launch training through it.
"""

from cosmos_framework.scripts.training.train import main as main

if __name__ == "__main__":
    main()
