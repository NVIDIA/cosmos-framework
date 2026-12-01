// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: OpenMDW-1.1

// PyNvVideoCodec links NVENC at import time even for decode-only use. The real
// driver library mounted by the NVIDIA container runtime takes precedence.
#include <stdint.h>

int NvEncodeAPICreateInstance(void *parameters) {
    (void)parameters;
    return -1;
}

int NvEncodeAPIGetMaxSupportedVersion(uint32_t *version) {
    if (version) {
        *version = 208;
    }
    return 0;
}
