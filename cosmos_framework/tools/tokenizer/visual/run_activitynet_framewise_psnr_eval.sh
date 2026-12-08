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
OUT_ROOT="${OUT_ROOT:-logs/activitynet_textdec_framewise_psnr}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
S3_CREDENTIAL="${S3_CREDENTIAL:-credentials/gcp_training.secret}"
ACTIVITYNET_S3_CREDENTIAL="${ACTIVITYNET_S3_CREDENTIAL:-credentials/gcp_training.secret}"
NUM_ACTIVITYNET_VIDEOS="${NUM_ACTIVITYNET_VIDEOS:-9999}"
VIDEO_RUNTIME="${VIDEO_RUNTIME:-e160_d160}"
INFERENCE_BACKEND="${INFERENCE_BACKEND:-dense_batched}"
COMPILE_DENSE_RUNTIME="${COMPILE_DENSE_RUNTIME:-0}"
DENSE_RUNTIME_COMPILE_FULLGRAPH="${DENSE_RUNTIME_COMPILE_FULLGRAPH:-0}"
DENSE_RUNTIME_COMPILE_TARGET="${DENSE_RUNTIME_COMPILE_TARGET:-all}"
DENSE_CHUNK_BATCH_SIZE="${DENSE_CHUNK_BATCH_SIZE:-4}"
RUN_EVAL="${RUN_EVAL:-1}"
RUN_PLOT="${RUN_PLOT:-1}"
BOUNDARY_RADIUS="${BOUNDARY_RADIUS:-20}"
BOUNDARY_REFERENCE_INNER_RADIUS="${BOUNDARY_REFERENCE_INNER_RADIUS:-12}"
BOUNDARY_DIP_RADIUS="${BOUNDARY_DIP_RADIUS:-2}"
DIP_BOUNDARY_INTERVAL="${DIP_BOUNDARY_INTERVAL:-160}"

export TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE="${TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE:-${DENSE_CHUNK_BATCH_SIZE}}"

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

declare -A GENERATED_EVAL_RESULT_PATHS=()

start_eval_result_capture() {
  local label="$1"
  local result_dir="${OUT_ROOT}/${label}"

  mkdir -p "${result_dir}"
  mktemp "${result_dir}/.activitynet-eval-start.XXXXXX"
}

record_generated_eval_result() {
  local label="$1"
  local checkpoint="$2"
  local recon_model="$3"
  local capture_marker="$4"
  local checkpoint_name="${checkpoint##*/}"
  local checkpoint_stem="${checkpoint_name%.*}"
  local result_dir="${OUT_ROOT}/${label}"
  local result_prefix="eval_results_${checkpoint_stem}_${recon_model}_"
  local candidate
  local candidate_name
  local evaluation_id
  local candidates=()

  while IFS= read -r candidate; do
    candidate_name="${candidate##*/}"
    evaluation_id="${candidate_name#${result_prefix}}"
    evaluation_id="${evaluation_id%.json}"
    if [[ "${evaluation_id}" =~ ^[0-9a-f]{16}$ ]]; then
      candidates+=("${candidate}")
    fi
  done < <(find "${result_dir}" -maxdepth 1 -type f -name "${result_prefix}*.json" -newer "${capture_marker}" -print | sort)
  rm -f -- "${capture_marker}"

  if [[ "${#candidates[@]}" != "1" ]]; then
    echo "Evaluation for ${label} emitted ${#candidates[@]} identifiable result JSONs; expected exactly one." >&2
    return 1
  fi
  GENERATED_EVAL_RESULT_PATHS["${label}"]="${candidates[0]}"
}

resolve_eval_results_path() {
  local label="$1"
  local checkpoint="$2"
  local recon_model="$3"
  local checkpoint_name="${checkpoint##*/}"
  local checkpoint_stem="${checkpoint_name%.*}"
  local result_dir="${OUT_ROOT}/${label}"
  local result_prefix="eval_results_${checkpoint_stem}_${recon_model}_"
  local legacy_path="${result_dir}/eval_results_${checkpoint_stem}_${recon_model}.json"
  local candidate
  local candidate_name
  local evaluation_id
  local candidates=()

  if [[ -n "${GENERATED_EVAL_RESULT_PATHS[${label}]:-}" ]]; then
    printf "%s" "${GENERATED_EVAL_RESULT_PATHS[${label}]}"
    return
  fi

  if [[ -d "${result_dir}" ]]; then
    while IFS= read -r candidate; do
      candidate_name="${candidate##*/}"
      evaluation_id="${candidate_name#${result_prefix}}"
      evaluation_id="${evaluation_id%.json}"
      if [[ "${evaluation_id}" =~ ^[0-9a-f]{16}$ ]]; then
        candidates+=("${candidate}")
      fi
    done < <(find "${result_dir}" -maxdepth 1 -type f -name "${result_prefix}*.json" -print | sort)
  fi

  if [[ "${#candidates[@]}" == "1" ]]; then
    printf "%s" "${candidates[0]}"
  elif [[ "${#candidates[@]}" == "0" ]]; then
    # Keep legacy read compatibility for results produced before identity-suffixed filenames.
    printf "%s" "${legacy_path}"
  else
    echo "Multiple identity-suffixed result JSONs exist for ${label}; run with RUN_EVAL=1 or remove the ambiguity." >&2
    return 1
  fi
}

run_wan_activitynet_eval() {
  local label="$1"
  local capture_marker
  shift

  capture_marker="$(start_eval_result_capture "${label}")"
  if ! torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
      --recon_model wan2pt2 \
      --checkpoint "${WAN22_CKPT}" \
      --s3_credential "${S3_CREDENTIAL}" \
      --tasks activitynet_framewise_psnr \
      --num_activitynet_videos "${NUM_ACTIVITYNET_VIDEOS}" \
      --activitynet_s3_credential "${ACTIVITYNET_S3_CREDENTIAL}" \
      --output_dir "${OUT_ROOT}/${label}" \
      "$@"; then
    rm -f -- "${capture_marker}"
    return 1
  fi
  record_generated_eval_result "${label}" "${WAN22_CKPT}" "wan2pt2" "${capture_marker}"
}

run_dcae_activitynet_eval() {
  local label="$1"
  local capture_marker
  shift

  capture_marker="$(start_eval_result_capture "${label}")"
  if ! torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
      --recon_model dc_ae \
      --checkpoint "${DCAE_CKPT}" \
      "${DCAE_MODEL_FLAGS[@]}" \
      --s3_credential "${S3_CREDENTIAL}" \
      --tasks activitynet_framewise_psnr \
      --num_activitynet_videos "${NUM_ACTIVITYNET_VIDEOS}" \
      --activitynet_s3_credential "${ACTIVITYNET_S3_CREDENTIAL}" \
      --output_dir "${OUT_ROOT}/${label}" \
      "$@"; then
    rm -f -- "${capture_marker}"
    return 1
  fi
  record_generated_eval_result "${label}" "${DCAE_CKPT}" "dc_ae" "${capture_marker}"
}

run_activitynet_eval() {
  local label="$1"
  local config="$2"
  local checkpoint="$3"
  local use_ema="$4"
  local pad_frames="$5"
  local chunk_size="$6"
  local video_runtime_override="$7"
  local ema_flags=()
  local video_runtime="${VIDEO_RUNTIME}"
  local capture_marker
  shift 7

  if [[ "${use_ema}" == "1" || "${use_ema}" == "true" ]]; then
    ema_flags+=(--use_ema)
  fi
  if [[ "${video_runtime_override}" != "0" ]]; then
    video_runtime="${video_runtime_override}"
  fi

  capture_marker="$(start_eval_result_capture "${label}")"
  if ! torchrun --nproc_per_node="${NPROC_PER_NODE}" -m cosmos_framework.evaluation.tokenizer.visual.offline \
      --recon_model uniae \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --s3_credential "${S3_CREDENTIAL}" \
      "${ema_flags[@]}" \
      --tasks activitynet_framewise_psnr \
      --num_activitynet_videos "${NUM_ACTIVITYNET_VIDEOS}" \
      --activitynet_s3_credential "${ACTIVITYNET_S3_CREDENTIAL}" \
      --video_pad_frames "${pad_frames}" \
      --video_encode_chunk_size_before_padding "${chunk_size}" \
      --video_pixel_trim \
      --video_runtime "${video_runtime}" \
      --inference_backend "${INFERENCE_BACKEND}" \
      "${UNIAE_DENSE_RUNTIME_FLAGS[@]}" \
      --output_dir "${OUT_ROOT}/${label}" \
      "$@"; then
    rm -f -- "${capture_marker}"
    return 1
  fi
  record_generated_eval_result "${label}" "${checkpoint}" "uniae" "${capture_marker}"
}

eval_results_path() {
  local label="$1"
  local checkpoint="$2"

  resolve_eval_results_path "${label}" "${checkpoint}" "uniae"
}

wan_eval_results_path() {
  local label="$1"

  resolve_eval_results_path "${label}" "${WAN22_CKPT}" "wan2pt2"
}

dcae_eval_results_path() {
  local label="$1"

  resolve_eval_results_path "${label}" "${DCAE_CKPT}" "dc_ae"
}

require_result_jsons() {
  local missing=0
  local path

  for path in "$@"; do
    if [[ ! -f "${path}" ]]; then
      echo "Missing result JSON: ${path}" >&2
      missing=1
    fi
  done

  if [[ "${missing}" != "0" ]]; then
    echo "Set RUN_EVAL=1 to generate the missing ActivityNet eval results first." >&2
    exit 1
  fi
}

plot_activitynet_group() {
  local group="$1"
  local output_name="$2"
  local boundary_bar_output_name="${output_name%.png}_boundary_dip_bar.png"
  shift 2
  local result_jsons=("$@")
  local plot_dir="${OUT_ROOT}/plots"

  mkdir -p "${plot_dir}"
  require_result_jsons "${result_jsons[@]}"

  python -m cosmos_framework.tools.tokenizer.visual.activitynet_framewise_psnr \
    --result_json "${result_jsons[@]}" \
    --label "Wan 2.2" "DC-AE" "pad0" "pad1" "pad4" \
    --output_dir "${plot_dir}" \
    --output_name "${output_name}" \
    --title "ActivityNet frame-wise PSNR: ${group} pixel-trim padding sweep" \
    --separate_rows

  python -m cosmos_framework.tools.tokenizer.visual.activitynet_framewise_psnr \
    --result_json "${result_jsons[@]}" \
    --label "Wan 2.2" "DC-AE" "pad0" "pad1" "pad4" \
    --output_dir "${plot_dir}" \
    --output_name "${boundary_bar_output_name}" \
    --title "ActivityNet boundary dip depth: ${group}" \
    --boundary_bar \
    --boundary_radius "${BOUNDARY_RADIUS}" \
    --boundary_reference_inner_radius "${BOUNDARY_REFERENCE_INNER_RADIUS}" \
    --boundary_dip_radius "${BOUNDARY_DIP_RADIUS}" \
    --fixed_boundary_interval "${DIP_BOUNDARY_INTERVAL}"
}

QWEN_PAD0_LABEL="uniae_qwen0p6_pad0_pixel_trim"
QWEN_PAD1_LABEL="uniae_qwen0p6_pad1_pixel_trim"
QWEN_PAD4_LABEL="uniae_qwen0p6_pad4_pixel_trim"
NEMO_PAD0_LABEL="uniae_nemo2b_pad0_pixel_trim"
NEMO_PAD1_LABEL="uniae_nemo2b_pad1_pixel_trim"
NEMO_PAD1_CHUNK16_LABEL="uniae_nemo2b_pad1_chunk16_pixel_trim"
NEMO_PAD4_LABEL="uniae_nemo2b_pad4_pixel_trim"
WAN_LABEL="wan2p2_baseline"
DCAE_LABEL="dc_ae_baseline"

if [[ "${RUN_EVAL}" == "1" || "${RUN_EVAL}" == "true" ]]; then
  run_wan_activitynet_eval "${WAN_LABEL}" "$@"
  run_dcae_activitynet_eval "${DCAE_LABEL}" "$@"

  run_activitynet_eval "${QWEN_PAD0_LABEL}" "${QWEN0P6_CONFIG}" "${QWEN0P6_CKPT}" "0" 0 0 "0" "$@"
  run_activitynet_eval "${QWEN_PAD1_LABEL}" "${QWEN0P6_CONFIG}" "${QWEN0P6_CKPT}" "0" 1 158 "0" "$@"
  run_activitynet_eval "${QWEN_PAD4_LABEL}" "${QWEN0P6_CONFIG}" "${QWEN0P6_CKPT}" "0" 4 152 "0" "$@"

  run_activitynet_eval "${NEMO_PAD0_LABEL}" "${NEMO2B_CONFIG}" "${NEMO2B_CKPT}" "0" 0 0 "0" "$@"
  run_activitynet_eval "${NEMO_PAD1_LABEL}" "${NEMO2B_CONFIG}" "${NEMO2B_CKPT}" "0" 1 158 "0" "$@"
  # 14 content frames + 2 repeated boundary frames = 16 encoder frames.
  run_activitynet_eval "${NEMO_PAD1_CHUNK16_LABEL}" "${NEMO2B_CONFIG}" "${NEMO2B_CKPT}" "0" 1 14 "e16_d16" "$@"
  run_activitynet_eval "${NEMO_PAD4_LABEL}" "${NEMO2B_CONFIG}" "${NEMO2B_CKPT}" "0" 4 152 "0" "$@"
fi

if [[ "${RUN_PLOT}" == "1" || "${RUN_PLOT}" == "true" ]]; then
  plot_activitynet_group \
    "UniAE-Q" \
    "activitynet_framewise_psnr_uniae_q_pad0_pad1_pad4_rows.png" \
    "$(wan_eval_results_path "${WAN_LABEL}")" \
    "$(dcae_eval_results_path "${DCAE_LABEL}")" \
    "$(eval_results_path "${QWEN_PAD0_LABEL}" "${QWEN0P6_CKPT}")" \
    "$(eval_results_path "${QWEN_PAD1_LABEL}" "${QWEN0P6_CKPT}")" \
    "$(eval_results_path "${QWEN_PAD4_LABEL}" "${QWEN0P6_CKPT}")"

  plot_activitynet_group \
    "UniAE-N" \
    "activitynet_framewise_psnr_uniae_n_pad0_pad1_pad4_rows.png" \
    "$(wan_eval_results_path "${WAN_LABEL}")" \
    "$(dcae_eval_results_path "${DCAE_LABEL}")" \
    "$(eval_results_path "${NEMO_PAD0_LABEL}" "${NEMO2B_CKPT}")" \
    "$(eval_results_path "${NEMO_PAD1_LABEL}" "${NEMO2B_CKPT}")" \
    "$(eval_results_path "${NEMO_PAD4_LABEL}" "${NEMO2B_CKPT}")"
fi
