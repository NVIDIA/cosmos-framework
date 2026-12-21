# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared model and profile values."""

MODEL_WORKSPACE = "cosmos3-gen"

MODEL_TYPES = ("generator", "reasoner")
DEFAULT_MODEL_TYPE = "generator"
BASE_MODEL_VARIANTS = ("nano", "super")

# Supported configurations: the precisions each variant has a checkpoint for, and
# the GPU counts it runs on. One GPU runs the latency profile only.
GENERATOR_PRECISIONS = {
    "edge-droid": ("bf16",),
    "nano": ("bf16", "fp8", "nvfp4"),
    "multiview": ("bf16", "fp8"),
    "nano-droid": ("bf16",),
    "super": ("bf16", "fp8", "nvfp4"),
    "super-t2i": ("bf16", "fp8"),
    "super-t2i-4step": ("bf16", "fp8"),
    "super-i2v": ("bf16", "fp8"),
    "super-i2v-4step": ("bf16", "fp8"),
}
REASONER_PRECISIONS = {
    "edge": ("bf16", "fp8"),
    "nano": ("bf16", "fp8", "nvfp4"),
    "super": ("bf16", "fp8", "nvfp4"),
}
GENERATOR_GPU_COUNTS = (1, 2, 4, 8)
# Every other Reasoner runs on one GPU.
REASONER_GPU_COUNTS = {("super", "bf16"): (1, 2)}

MODEL_VARIANTS = tuple(GENERATOR_PRECISIONS)
REASONER_MODEL_VARIANTS = tuple(REASONER_PRECISIONS)

PRECISION_MIN_CC = {
    "bf16": (8, 0),
    "fp8": (8, 9),
    "nvfp4": (10, 0),
}
PRECISIONS = tuple(PRECISION_MIN_CC)

# Exact variants whose base family is not their name prefix. Multiview is its
# own variant with its own checkpoint, built on the Nano architecture.
MODEL_VARIANT_FAMILIES = {
    "multiview": "nano",
}

MODEL_VARIANT_BY_SHAPE = {
    (2048, 28): "edge",
    (4096, 36): "nano",
    (5120, 64): "super",
}
PRECISION_BY_QUANTIZATION = {
    "FP8": "fp8",
    "FP8_BLOCK_SCALES": "fp8",
    "NVFP4": "nvfp4",
}

PERFORMANCE_PROFILES = ("latency", "throughput")
OFFLOAD_MODES = ("none", "model", "layer")
GUARD_OFFLOAD_MODES = ("resident", "offloaded")

DFLASH_DIRECTORIES = {
    "edge": "dflash-edge-bf16-v1",
    "nano": "dflash-nano-bf16-v1",
    "super": "dflash-super-v1",
}

# Checkpoints: versions of the NGC model nim/nvidia/cosmos3 for each supported
# configuration, and where each one goes in the model workspace.
BASE_GENERATOR_ARTIFACTS = {
    ("multiview", "bf16"): "generator-multiview-bf16-transfer-auto-fef769cb-v1.0.0-v6",
    ("multiview", "fp8"): "generator-multiview-fp8-b8dcc2f7-v1.0.0-v2",
    ("nano", "bf16"): "8b-bf16-v1-8480314-4b030c9a-v2",
    ("nano", "fp8"): "generator-nano-fp8-mixed-schedule-1af44289-v1.0.0-v2",
    ("nano", "nvfp4"): "generator-nano-nvfp4-fp8-last6-fp8-reasoner-mixed-schedule-v1.0.0",
    ("super", "bf16"): "32b-bf16-v1-8480314-4770783c-v2",
    ("super", "fp8"): "generator-super-fp8-f0cdb8ea-v1.0.0-v2",
    ("super", "nvfp4"): "generator-super-nvfp4-fp8-reasoner-mixed-schedule-v1.0.0",
}

SPECIALIZED_GENERATOR_ARTIFACTS = {
    "edge-droid": {
        "bf16": "generator-edge-bf16-policy-droid-68b17b3-v1.0.0-v2",
    },
    "nano-droid": {
        "bf16": "generator-nano-bf16-policy-droid-6706d768-v1.0.0-v2",
    },
    "super-i2v": {
        "bf16": "generator-super-bf16-image2video-100d2f5b-v1.0.0-v2",
        "fp8": "generator-super-fp8-image2video-f0cdb8ea-v1.0.0-v2",
    },
    "super-i2v-4step": {
        "bf16": "generator-super-bf16-image2video-4step-81da615b-v1.0.0-v2",
        "fp8": "generator-super-fp8-image2video-4step-60f8c060-v1.0.0-v2",
    },
    "super-t2i": {
        "bf16": "generator-super-bf16-text2image-c92432b9-v1.0.0-v2",
        "fp8": "generator-super-fp8-text2image-f0cdb8ea-v1.0.0-v2",
    },
    "super-t2i-4step": {
        "bf16": "generator-super-bf16-text2image-4step-0573a4b2-v1.0.0-v2",
        "fp8": "generator-super-fp8-text2image-4step-60f8c060-v1.0.0-v2",
    },
}

REASONER_ARTIFACT_VERSIONS = {
    ("edge", "bf16"): "reasoner-edge-bf16-final-v2",
    ("edge", "fp8"): "reasoner-edge-modelopt-fp8-v1.0.0",
    ("nano", "bf16"): "reasoner-nano-bf16-final-v2",
    ("nano", "fp8"): "reasoner-nano-modelopt-fp8-final_format_fix-v2",
    ("nano", "nvfp4"): "reasoner-nano-modelopt-nvfp4-full-quantize-final_format_fix-v2",
    ("super", "bf16"): "reasoner-super-bf16-final-v2",
    ("super", "fp8"): "reasoner-super-modelopt-fp8-final_format_fix-v2",
    ("super", "nvfp4"): "reasoner-super-modelopt-nvfp4-full-quantize-final_format_fix-v2",
}

DFLASH_ARTIFACT_VERSIONS = {
    "edge": "dflash-edge-bf16-v1-export-80000",
    "nano": "dflash-nano-bf16-v1-v2",
    "super": "dflash-super-v1-v2",
}


TEXT_GUARDRAIL_ARTIFACTS = [
    {
        "ngc_version": "1.0.0-blocklist-v2",
        "workspace_path": "cosmos3-gen/checkpoints/blocklist_filter/nvidia/Cosmos-Guardrail1",
    },
    {
        "ngc_version": "1.0.0-qwen3guard-gen-0.6b-hf-v2",
        "workspace_path": "cosmos3-gen/checkpoints/qwen_guard_filter",
    },
]

VIDEO_GUARDRAIL_ARTIFACTS = [
    {
        "ngc_version": "1.0.0-face-detection-v3",
        "workspace_path": "cosmos3-gen/checkpoints/detect_faces",
    },
    {
        "ngc_version": "1.0.0-siglip-v3",
        "workspace_path": "cosmos3-gen/checkpoints/siglip_filter",
    },
    {
        "ngc_version": "1.0.0-siglip-processor-v2",
        "workspace_path": "cosmos3-gen/checkpoints/siglip_filter_processor",
    },
]


def checkpoint_artifacts(model_type: str, model_variant: str, precision: str) -> list[dict]:
    """The checkpoints one configuration needs, as {"ngc_version", "workspace_path"}."""
    if model_type == "generator":
        if (model_variant, precision) in BASE_GENERATOR_ARTIFACTS:
            version = BASE_GENERATOR_ARTIFACTS[(model_variant, precision)]
        else:
            version = SPECIALIZED_GENERATOR_ARTIFACTS[model_variant][precision]
        return [
            {"ngc_version": version, "workspace_path": MODEL_WORKSPACE},
            *TEXT_GUARDRAIL_ARTIFACTS,
            *VIDEO_GUARDRAIL_ARTIFACTS,
        ]
    artifacts = [
        {
            "ngc_version": REASONER_ARTIFACT_VERSIONS[(model_variant, precision)],
            "workspace_path": MODEL_WORKSPACE,
        }
    ]
    if model_variant in DFLASH_ARTIFACT_VERSIONS:
        artifacts.append(
            {
                "ngc_version": DFLASH_ARTIFACT_VERSIONS[model_variant],
                "workspace_path": f"{MODEL_WORKSPACE}/{DFLASH_DIRECTORIES[model_variant]}",
            }
        )
    return artifacts

# Preserve host memory on unified-memory GPUs.
UNIFIED_MEMORY_GPU_MEMORY_UTILIZATION = 0.70

LINEAR_BACKENDS = ("auto", "cutlass", "flashinfer_cutlass", "flashinfer_cutedsl", "torch")


# (model_type, model_variant, precision, num_gpus, performance_profile) we support.
SUPPORTED_CORES = frozenset(
    {
        ("generator", variant, precision, num_gpus, profile)
        for variant, precisions in GENERATOR_PRECISIONS.items()
        for precision in precisions
        for num_gpus in GENERATOR_GPU_COUNTS
        for profile in PERFORMANCE_PROFILES
        if num_gpus > 1 or profile == "latency"
    }
    | {
        ("reasoner", variant, precision, num_gpus, None)
        for variant, precisions in REASONER_PRECISIONS.items()
        for precision in precisions
        for num_gpus in REASONER_GPU_COUNTS.get((variant, precision), (1,))
    }
)


def cublas_fp8_linear_backend(precision: str, sm_version: str) -> str | None:
    if precision == "fp8" and sm_version in {"sm_110", "sm_121"}:
        return "torch"
    return None
