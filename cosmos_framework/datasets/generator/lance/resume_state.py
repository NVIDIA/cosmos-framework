# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Lightweight resume contract shared by Lance workers and checkpoint callbacks."""

LANCE_VLM_RESUME_FORMAT = "lance_vlm_schedule_v2"
LANCE_VLM_RESUME_STATE_KEY = "_lance_vlm_resume_state"
LANCE_VLM_RESUME_WORKER_ENV_PREFIX = "LANCE_VLM_RESUME_STATE_WORKER_"
LANCE_VLM_VAL_RESUME_WORKER_ENV_PREFIX = "LANCE_VLM_VAL_RESUME_STATE_WORKER_"
LANCE_VLM_VAL_RESUME_BATCH_COUNT_ENV = "LANCE_VLM_VAL_RESUME_BATCH_COUNT"


def lance_resume_worker_env_prefix(split: str) -> str:
    return LANCE_VLM_RESUME_WORKER_ENV_PREFIX if split == "train" else LANCE_VLM_VAL_RESUME_WORKER_ENV_PREFIX
