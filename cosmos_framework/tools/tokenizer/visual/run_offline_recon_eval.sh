#!/usr/bin/env bash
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

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGINAIRE_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"

cd "${IMAGINAIRE_ROOT}"

QWEN0P6_CONFIG="${QWEN0P6_CONFIG:-${CONFIG:-projects/cosmos3/cosmos3/configs/base/experiment/tokenizer/visual/experiment/uniae_s3_siglip2_so400m_singledec_l48_textdec_qwen0p6b_32node_gcp.py}}"
QWEN0P6_CKPT="${QWEN0P6_CKPT:-${CKPT:-s3://bucket/uniae/tok_experiments/uniae_s3_prod32_ditval_video_b1_50k_r1/checkpoints/iter_000050000.pt}}"
NEMO2B_CONFIG="${NEMO2B_CONFIG:-projects/cosmos3/cosmos3/configs/base/experiment/tokenizer/visual/experiment/uniae_s3_siglip2_so400m_singledec_l48_textdec_nemotron2b_unified_32node_gcp.py}"
NEMO2B_CKPT="${NEMO2B_CKPT:-s3://bucket/uniae/tok_experiments/unified_nemotron2b_vqa25to45cap25to5_v25i25_bmuon8_decadamw_dec0p1_qkeps1e5_imix553_capalignv1_capkeepalive_encpezero_decapekeep_encpad8m_wrecover2q64_ncclasync_dephase_vw3_syncwin_metricwin50_decfullckpt_100k_r4_seed42/checkpoints/iter_000050000}"
WAN22_CKPT="${WAN22_CKPT:-s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth}"
DCAE_CKPT="${DCAE_CKPT:-s3://bucket/pretrained/tokenizers/video/cosmos/dcae4x32x32_c64_t120_256p_fps_all_encoder_causal_decoder_chunk_causal_4_nogan_cosmos_pad_7_v0.2.pt}"
DCAE_MODEL_NAME="${DCAE_MODEL_NAME:-}"
OUT_ROOT="${OUT_ROOT:-logs/offline_textdec_recon}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
S3_CREDENTIAL="${S3_CREDENTIAL:-credentials/gcp_training.secret}"
VIDEO_RUNTIME="${VIDEO_RUNTIME:-e160_d160}"
INFERENCE_BACKEND="${INFERENCE_BACKEND:-dense_batched}"
COMPILE_DENSE_RUNTIME="${COMPILE_DENSE_RUNTIME:-0}"
DENSE_RUNTIME_COMPILE_FULLGRAPH="${DENSE_RUNTIME_COMPILE_FULLGRAPH:-0}"
DENSE_RUNTIME_COMPILE_TARGET="${DENSE_RUNTIME_COMPILE_TARGET:-all}"
DENSE_CHUNK_BATCH_SIZE="${DENSE_CHUNK_BATCH_SIZE:-4}"
MODEL="${MODEL:-uniae_nemo2b_online_protocol}"

export TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE="${TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE:-${DENSE_CHUNK_BATCH_SIZE}}"

# Semantic probes require both the SigLIP2 text model and tokenizer from one
# pinned snapshot. Resolve them once before torchrun so workers never race on a
# partial shared-cache download.
REQUESTED_ARGUMENTS="$*"
if [[ "${REQUESTED_ARGUMENTS}" == *"und_imagenet"* || "${REQUESTED_ARGUMENTS}" == *"und_coco_retrieval"* ]]; then
  python projects/cosmos3/cosmos3/tools/tokenizer/visual/data/download_pretrained_models.py \
    --model google/siglip2-so400m-patch16-naflex \
    --revision cc24074f717b612951c2dead130904ab9b65a81e \
    --snapshot-only
fi

UNIAE_DENSE_RUNTIME_FLAGS=()
if [[ "${COMPILE_DENSE_RUNTIME}" == "1" || "${COMPILE_DENSE_RUNTIME}" == "true" ]]; then
  if [[ "${INFERENCE_BACKEND}" != "dense_batched" ]]; then
    echo "COMPILE_DENSE_RUNTIME=1 requires INFERENCE_BACKEND=dense_batched." >&2
    exit 1
  fi
  UNIAE_DENSE_RUNTIME_FLAGS+=(--compile_dense_runtime)
  UNIAE_DENSE_RUNTIME_FLAGS+=(--dense_runtime_compile_target "${DENSE_RUNTIME_COMPILE_TARGET}")
  if [[ "${DENSE_RUNTIME_COMPILE_FULLGRAPH}" == "1" || "${DENSE_RUNTIME_COMPILE_FULLGRAPH}" == "true" ]]; then
    UNIAE_DENSE_RUNTIME_FLAGS+=(--dense_runtime_compile_fullgraph)
  fi
fi

DCAE_MODEL_FLAGS=()
if [[ -n "${DCAE_MODEL_NAME}" ]]; then
  DCAE_MODEL_FLAGS+=(--dcae_model_name "${DCAE_MODEL_NAME}")
fi

if [[ "${MODEL}" == "wan2p2" || "${MODEL}" == "all" ]]; then
  # Wan 2.2 dense-native reconstruction baseline.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model wan2pt2 \
    --checkpoint "${WAN22_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --output_dir "${OUT_ROOT}/wan2p2" \
    "$@"
fi

if [[ "${MODEL}" == "dc_ae" || "${MODEL}" == "all" ]]; then
  # DC-AE 4x32x32 dense-native reconstruction baseline.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model dc_ae \
    --checkpoint "${DCAE_CKPT}" \
    "${DCAE_MODEL_FLAGS[@]}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --output_dir "${OUT_ROOT}/dc_ae" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_nemo2b_online_protocol" || "${MODEL}" == "all" ]]; then
  # Canonical S3/S4 TokenBench protocol: online reconstruction settings over the full benchmark sets.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${NEMO2B_CONFIG}" \
    --checkpoint "${NEMO2B_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_ema \
    --tasks rec_tokenbench_fps16_240p rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_runtime tokenbench_resolution \
    --inference_backend sparse \
    --output_dir "${OUT_ROOT}/uniae_nemo2b_online_protocol" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_qwen0p6_pad0" || "${MODEL}" == "all" ]]; then
  # UniAE Qwen0.6B no padding / no trim baseline.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${QWEN0P6_CONFIG}" \
    --checkpoint "${QWEN0P6_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_regular_weights \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_pad_frames 0 \
    --video_encode_chunk_size_before_padding 0 \
    --no_video_pixel_trim \
    --video_runtime "${VIDEO_RUNTIME}" \
    --inference_backend "${INFERENCE_BACKEND}" \
    "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
    --output_dir "${OUT_ROOT}/uniae_qwen0p6_pad0" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_qwen0p6_pad1" || "${MODEL}" == "all" ]]; then
  # UniAE Qwen0.6B pad 1 frame on each side (2 total), decode all latents, then trim pixels.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${QWEN0P6_CONFIG}" \
    --checkpoint "${QWEN0P6_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_regular_weights \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_pad_frames 1 \
    --video_encode_chunk_size_before_padding 158 \
    --video_pixel_trim \
    --video_runtime "${VIDEO_RUNTIME}" \
    --inference_backend "${INFERENCE_BACKEND}" \
    "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
    --output_dir "${OUT_ROOT}/uniae_qwen0p6_pad1" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_qwen0p6_pad4" || "${MODEL}" == "all" ]]; then
  # UniAE Qwen0.6B pad 4 frames on each side (8 total), decode all latents, then trim pixels.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${QWEN0P6_CONFIG}" \
    --checkpoint "${QWEN0P6_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_regular_weights \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_pad_frames 4 \
    --video_encode_chunk_size_before_padding 152 \
    --video_pixel_trim \
    --video_runtime "${VIDEO_RUNTIME}" \
    --inference_backend "${INFERENCE_BACKEND}" \
    "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
    --output_dir "${OUT_ROOT}/uniae_qwen0p6_pad4" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_nemo2b_pad0" || "${MODEL}" == "all" ]]; then
  # UniAE Nemotron 2B no padding / no trim baseline.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${NEMO2B_CONFIG}" \
    --checkpoint "${NEMO2B_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_ema \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_pad_frames 0 \
    --video_encode_chunk_size_before_padding 0 \
    --no_video_pixel_trim \
    --video_runtime "${VIDEO_RUNTIME}" \
    --inference_backend "${INFERENCE_BACKEND}" \
    "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
    --output_dir "${OUT_ROOT}/uniae_nemo2b_pad0" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_nemo2b_pad1" || "${MODEL}" == "all" ]]; then
  # UniAE Nemotron 2B pad 1 frame on each side (2 total), decode all latents, then trim pixels.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${NEMO2B_CONFIG}" \
    --checkpoint "${NEMO2B_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_ema \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_pad_frames 1 \
    --video_encode_chunk_size_before_padding 158 \
    --video_pixel_trim \
    --video_runtime "${VIDEO_RUNTIME}" \
    --inference_backend "${INFERENCE_BACKEND}" \
    "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
    --output_dir "${OUT_ROOT}/uniae_nemo2b_pad1" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_nemo2b_pad1_chunk16" || "${MODEL}" == "all" ]]; then
  # UniAE Nemotron 2B pad 1 frame on each side, with 14 content + 2 boundary frames = 16 encoder frames.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${NEMO2B_CONFIG}" \
    --checkpoint "${NEMO2B_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_ema \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_pad_frames 1 \
    --video_encode_chunk_size_before_padding 14 \
    --video_pixel_trim \
    --video_runtime e16_d16 \
    --inference_backend "${INFERENCE_BACKEND}" \
    "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
    --output_dir "${OUT_ROOT}/uniae_nemo2b_pad1_chunk16" \
    "$@"
fi

if [[ "${MODEL}" == "uniae_nemo2b_pad4" || "${MODEL}" == "all" ]]; then
  # UniAE Nemotron 2B pad 4 frames on each side (8 total), decode all latents, then trim pixels.
  torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
    --recon_model uniae \
    --config "${NEMO2B_CONFIG}" \
    --checkpoint "${NEMO2B_CKPT}" \
    --s3_credential "${S3_CREDENTIAL}" \
    --use_ema \
    --tasks rec_davis_720x1280 rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
    --video_pad_frames 4 \
    --video_encode_chunk_size_before_padding 152 \
    --video_pixel_trim \
    --video_runtime "${VIDEO_RUNTIME}" \
    --inference_backend "${INFERENCE_BACKEND}" \
    "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
    --output_dir "${OUT_ROOT}/uniae_nemo2b_pad4" \
    "$@"
fi

if [[ "${MODEL}" != "wan2p2" && "${MODEL}" != "dc_ae" && "${MODEL}" != "uniae_nemo2b_online_protocol" && "${MODEL}" != "uniae_qwen0p6_pad0" && "${MODEL}" != "uniae_qwen0p6_pad1" && "${MODEL}" != "uniae_qwen0p6_pad4" && "${MODEL}" != "uniae_nemo2b_pad0" && "${MODEL}" != "uniae_nemo2b_pad1" && "${MODEL}" != "uniae_nemo2b_pad1_chunk16" && "${MODEL}" != "uniae_nemo2b_pad4" && "${MODEL}" != "all" ]]; then
  echo "Unsupported MODEL=${MODEL}. Use one of: wan2p2, dc_ae, uniae_nemo2b_online_protocol, uniae_qwen0p6_pad0, uniae_qwen0p6_pad1, uniae_qwen0p6_pad4, uniae_nemo2b_pad0, uniae_nemo2b_pad1, uniae_nemo2b_pad1_chunk16, uniae_nemo2b_pad4, all." >&2
  exit 1
fi
