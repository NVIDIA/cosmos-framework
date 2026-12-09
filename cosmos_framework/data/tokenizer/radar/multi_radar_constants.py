# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Round 12mr census constants of the Hella Gen6 corner / side radars (``multi_radar.HELLA_GEN6``).

Census: 60 random MADS rows of the front ARS 620 sensor-time column (ARS 620 platforms only; seed 7), every valid
scan of the four corner and two side radars, 103,139 scans: per-scan Doppler ambiguity 53.12 .. 59.75 m/s (median
56.24), ``azimuth_ambiguity_high`` 1.396 rad and ``max_returns`` 1,000 on every scan. On the same rows the ARS 620s
(front, rear left, rear right) span 17.98 .. 25.99 m/s, the tokenizer's own ARS 620 census, with ``max_returns``
1,024 or 1,056. (``experiment-kpis/research/compute_ask/radar_scan_param_census_ars620rows_60clips.json``.)
"""

HELLA_GEN6_A_BAND = (53.12, 59.75)  # m/s, min .. max of the census
