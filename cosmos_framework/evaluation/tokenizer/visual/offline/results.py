# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    DAVIS_RECON_TASK_TO_IMAGE_SIZE,
    RECONSTRUCTION_RESULT_KEY_PREFIXES,
    RECONSTRUCTION_SPEED_RESULT_SUFFIXES,
    Any,
)


def _get_result_task_name(result_key: str) -> str:
    """Map a logged result key to its evaluation task name."""
    if result_key.startswith("imagenet_256_"):
        return "rec_imagenet_256"
    if result_key.startswith("imagenet_"):
        return "und_imagenet"
    if result_key.startswith("coco_"):
        return "und_coco_retrieval"
    if result_key.startswith("movirec_"):
        return "rec_movirec_fps15_256p"
    if result_key.startswith("activitynet_"):
        return "activitynet_framewise_psnr"
    for davis_task in DAVIS_RECON_TASK_TO_IMAGE_SIZE:
        result_prefix = f"{davis_task.removeprefix('rec_')}_"
        if result_key.startswith(result_prefix) and (
            result_key.removeprefix(result_prefix).startswith(RECONSTRUCTION_RESULT_KEY_PREFIXES)
            or result_key.removeprefix(result_prefix) in RECONSTRUCTION_SPEED_RESULT_SUFFIXES
        ):
            return davis_task
    if result_key.startswith("tokenbench_fps"):
        metric_suffixes = (
            "_psnr",
            "_ssim",
            "_lpips",
            "_rfvd",
            "_cds",
            "_cds_dmax",
            "_cds_latent_frames",
            "_eval_seconds",
            "_videos_per_second",
            "_model_encode_seconds",
            "_model_encode_videos_per_second",
            "_model_encode_frames_per_second",
            "_model_decode_seconds",
            "_model_decode_videos_per_second",
            "_model_decode_frames_per_second",
            "_model_total_seconds",
            "_model_total_videos_per_second",
            "_model_total_frames_per_second",
            "_reconstruction_samples",
            "_reconstruction_frames",
        )
        for metric_suffix in metric_suffixes:
            if result_key.endswith(metric_suffix):
                return f"rec_{result_key[: -len(metric_suffix)]}"
        return "rec_tokenbench"
    return "other"


def _format_result_value(result_key: str, value: Any) -> str:
    """Format a result value for compact tabular display."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    if result_key.endswith(("_samples", "_images", "_captions", "_videos")):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _is_structured_console_payload(value: Any) -> bool:
    """Return whether a result value is too verbose for console summaries."""
    return isinstance(value, (list, tuple, dict))


def _print_ascii_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    """Print an ASCII table with dynamic column widths."""
    if not rows:
        return

    column_widths = [len(header) for header in headers]
    for row in rows:
        for column_idx, cell in enumerate(row):
            column_widths[column_idx] = max(column_widths[column_idx], len(cell))

    def _format_row(row: tuple[str, ...]) -> str:
        return " | ".join(cell.ljust(column_widths[idx]) for idx, cell in enumerate(row))

    separator = "-+-".join("-" * width for width in column_widths)
    print(_format_row(headers))
    print(separator)
    for row in rows:
        print(_format_row(row))


def print_results(results: dict[str, Any], title: str = "Evaluation Results") -> None:
    """Print evaluation results in grouped summaries plus a full metric table."""
    print(f"\n{'=' * 70}")
    print(f" {title}")
    print(f"{'=' * 70}")

    suppressed_payload_keys = [key for key, value in results.items() if _is_structured_console_payload(value)]
    metadata_rows = [
        (key, _format_result_value(key, value))
        for key, value in results.items()
        if (not isinstance(value, (int, float)) or isinstance(value, bool))
        and not _is_structured_console_payload(value)
    ]
    metric_rows = [
        (_get_result_task_name(key), key, _format_result_value(key, value))
        for key, value in results.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not (key.startswith("tokenbench_fps") and key.endswith("_reconstruction_samples"))
    ]

    if metadata_rows:
        print("\n METADATA")
        print("-" * 50)
        _print_ascii_table(("Key", "Value"), metadata_rows)
    if suppressed_payload_keys:
        print("\n SUPPRESSED STRUCTURED PAYLOADS")
        print("-" * 50)
        for key in sorted(suppressed_payload_keys):
            print(f"  {key}")

    if metric_rows:
        print("\n ALL LOGGED METRICS")
        print("-" * 50)
        _print_ascii_table(("Task", "Result Key", "Value"), metric_rows)

    # Understanding metrics
    understanding_keys = [
        key
        for key in results
        if key.startswith("coco_") or (key.startswith("imagenet_") and not key.startswith("imagenet_256_"))
    ]
    if understanding_keys:
        print(f"\n UNDERSTANDING (Encoder Evaluation)")
        print("-" * 50)

        # ImageNet
        imagenet_keys = [k for k in understanding_keys if k.startswith("imagenet_")]
        if imagenet_keys:
            print("  ImageNet Zero-shot:")
            for key in sorted(imagenet_keys):
                value = results[key]
                if "acc" in key:
                    print(f"    {key}: {value:.2f}%")
                else:
                    print(f"    {key}: {value}")

        # COCO
        coco_keys = [k for k in understanding_keys if k.startswith("coco_")]
        if coco_keys:
            print("  COCO Retrieval:")
            for key in sorted(coco_keys):
                value = results[key]
                if "_r" in key:
                    print(f"    {key}: {value:.2f}%")
                else:
                    print(f"    {key}: {value}")

    # Reconstruction metrics
    reconstruction_result_stems = (
        "psnr_vae",
        "ssim_vae",
        "lpips_vae",
        "fid_vae",
        "cds_vae",
        "psnr_discrete",
        "ssim_discrete",
        "lpips_discrete",
        "fid_discrete",
        "reconstruction_samples",
    )
    reconstruction_prefixes: list[str] = []
    if any(stem in results for stem in reconstruction_result_stems):
        reconstruction_prefixes.append("")
    for key in results:
        for stem in reconstruction_result_stems:
            if key.endswith(stem) and key != stem:
                prefix = key[: -len(stem)]
                if prefix not in reconstruction_prefixes:
                    reconstruction_prefixes.append(prefix)
                break
    if reconstruction_prefixes:
        print(f"\n RECONSTRUCTION (Decoder Evaluation)")
        print("-" * 50)

        for prefix in reconstruction_prefixes:
            section_label = prefix.removesuffix("_").replace("_", " ").upper()
            print(f"  {section_label}:")

            vae_metric_keys = [
                f"{prefix}{metric_name}" for metric_name in ["psnr_vae", "ssim_vae", "lpips_vae", "fid_vae", "cds_vae"]
            ]
            if any(metric_key in results for metric_key in vae_metric_keys):
                print("    VAE (Continuous) Path:")
                for metric_name in ["psnr_vae", "ssim_vae", "lpips_vae", "fid_vae", "cds_vae"]:
                    metric_key = f"{prefix}{metric_name}"
                    if metric_key in results:
                        value = results[metric_key]
                        if "fid" in metric_name:
                            print(f"      {metric_key}: {value:.2f}")
                        else:
                            print(f"      {metric_key}: {value:.4f}")

            discrete_metric_keys = [
                f"{prefix}{metric_name}"
                for metric_name in ["psnr_discrete", "ssim_discrete", "lpips_discrete", "fid_discrete"]
            ]
            if any(metric_key in results for metric_key in discrete_metric_keys):
                print("    Discrete Path:")
                for metric_name in ["psnr_discrete", "ssim_discrete", "lpips_discrete", "fid_discrete"]:
                    metric_key = f"{prefix}{metric_name}"
                    if metric_key in results:
                        value = results[metric_key]
                        if "fid" in metric_name:
                            print(f"      {metric_key}: {value:.2f}")
                        else:
                            print(f"      {metric_key}: {value:.4f}")

            sample_count_key = f"{prefix}reconstruction_samples"
            if sample_count_key in results:
                print(f"    Total samples: {int(results[sample_count_key])}")
            elapsed_key = f"{prefix}eval_seconds"
            if elapsed_key in results:
                print(f"    {elapsed_key}: {results[elapsed_key]:.4f}")
            image_speed_key = f"{prefix}images_per_second"
            if image_speed_key in results:
                print(f"    {image_speed_key}: {results[image_speed_key]:.4f}")
            for metric_name in [
                "model_encode_seconds",
                "model_encode_images_per_second",
                "model_decode_seconds",
                "model_decode_images_per_second",
                "model_total_seconds",
                "model_total_images_per_second",
            ]:
                metric_key = f"{prefix}{metric_name}"
                if metric_key in results:
                    print(f"    {metric_key}: {results[metric_key]:.4f}")

    # TokenBench metrics
    tokenbench_prefixes = sorted(
        {
            key.rsplit("_", 1)[0]
            for key in results
            if key.startswith("tokenbench_fps")
            and key.endswith(
                (
                    "_psnr",
                    "_ssim",
                    "_lpips",
                    "_rfvd",
                    "_cds",
                    "_reconstruction_samples",
                    "_eval_seconds",
                    "_videos_per_second",
                    "_model_encode_seconds",
                    "_model_encode_videos_per_second",
                    "_model_encode_frames_per_second",
                    "_model_decode_seconds",
                    "_model_decode_videos_per_second",
                    "_model_decode_frames_per_second",
                    "_model_total_seconds",
                    "_model_total_videos_per_second",
                    "_model_total_frames_per_second",
                )
            )
        }
    )
    if tokenbench_prefixes:
        print(f"\n TOKENBENCH (Video Reconstruction)")
        print("-" * 50)
        for prefix in tokenbench_prefixes:
            print(f"  {prefix}:")
            for metric_name in [
                "psnr",
                "ssim",
                "lpips",
                "rfvd",
                "cds",
                "cds_dmax",
                "cds_latent_frames",
                "eval_seconds",
                "videos_per_second",
                "model_encode_seconds",
                "model_encode_videos_per_second",
                "model_encode_frames_per_second",
                "model_decode_seconds",
                "model_decode_videos_per_second",
                "model_decode_frames_per_second",
                "model_total_seconds",
                "model_total_videos_per_second",
                "model_total_frames_per_second",
            ]:
                metric_key = f"{prefix}_{metric_name}"
                if metric_key in results:
                    value = results[metric_key]
                    print(f"    {metric_key}: {value:.4f}")
            sample_count_key = f"{prefix}_reconstruction_samples"
            if sample_count_key in results:
                print(f"    Total samples: {int(results[sample_count_key])}")

    # MoViRec metrics
    movirec_keys = [key for key in results if key.startswith("movirec_")]
    if movirec_keys:
        print("\n MOVIREC (Video Reconstruction)")
        print("-" * 50)
        for metric_key in [
            "movirec_jedi_vjepa_probe_mse",
            "movirec_reconstruction_samples",
            "movirec_feature_elements",
            "movirec_vae_time_seconds",
            "movirec_vae_videos_per_second",
            "movirec_model_encode_seconds",
            "movirec_model_encode_videos_per_second",
            "movirec_model_decode_seconds",
            "movirec_model_decode_videos_per_second",
            "movirec_model_total_seconds",
            "movirec_model_total_videos_per_second",
            "movirec_decode_mismatch_count",
            "movirec_min_scored_frames",
            "movirec_max_scored_frames",
            "movirec_eval_seconds",
            "movirec_videos_per_second",
            "movirec_video_frames",
            "movirec_effective_jedi_frames",
            "movirec_source_fps",
            "movirec_resolution",
        ]:
            if metric_key not in results:
                continue
            value = results[metric_key]
            if isinstance(value, int):
                print(f"    {metric_key}: {value}")
            else:
                print(f"    {metric_key}: {value:.4f}")

    print(f"\n{'=' * 70}\n")


__all__ = ["print_results"]
