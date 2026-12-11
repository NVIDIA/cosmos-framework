# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Register the public simulation recipe when Hydra loads this production entry point."""

import runpy

runpy.run_module("cosmos_framework.configs.simulation.experiment.transfer.stage0_bidir")
