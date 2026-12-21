# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

# Open-source Cosmos3 serving image on the prepared vLLM/Dynamo engine base.
# It applies the serving patches and enforces the codec policy: inherited codecs
# are purged and replaced by the audited FFmpeg 9 media stack.
# Build from this directory with `make build`: it builds engine-base/ once, then
# this image on top of it.

ARG FROM_IMAGE_NAME

# The engine base stages the media CLI and wheels under /opt/cosmos3-media.
FROM ${FROM_IMAGE_NAME} AS engine_base

# =============================================================================
# Stage 1: oss_runtime — patched engine, codec-clean media stack, serving code
# =============================================================================
FROM ${FROM_IMAGE_NAME} AS oss_runtime
USER root
# Serving packages come from the live Ubuntu archive with the engine base's
# APT configuration. The script purges inherited codecs and installs Git for the
# serving patches.
RUN --mount=type=bind,source=docker/os-packages,target=/tmp/cosmos3-os-packages,readonly \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    DEBIAN_FRONTEND=noninteractive sh /tmp/cosmos3-os-packages/install_runtime_os_packages.sh

# PEP 668: the base marks the system Python externally managed; this build
# manages it deliberately.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    UV_BREAK_SYSTEM_PACKAGES=1
RUN ln -sf /usr/bin/python3 /usr/bin/python

# --- Cosmos3 engine patches ---
# The engine base stages its DFlash diff; the verifier records its provenance.
COPY patches/vllm/verify_dflash_patch.py \
     /usr/local/share/cosmos3/verify_dflash_patch.py
RUN --mount=type=bind,source=patches,target=/tmp/cosmos3_patches \
    python3 /tmp/cosmos3_patches/vllm/patch_vllm_logger_shim.py && \
    python3 /tmp/cosmos3_patches/vllm/patch_connections.py && \
    VLLM_ROOT=$(python3 -c 'import vllm; print(vllm.__path__[0])') && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/early-cache-lookup.patch) && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/auto-derive-uuid.patch) && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/chat-top-k.patch) && \
    (cd "$(python3 -c 'import transformers; print(transformers.__path__[0])')/.." && \
        git apply -p1 /tmp/cosmos3_patches/transformers/qwen3-vl-short-video.patch) && \
    python3 /tmp/cosmos3_patches/dynamo/patch_decode_to_vllm.py && \
    python3 /tmp/cosmos3_patches/vllm/patch_video_media.py && \
    python3 /tmp/cosmos3_patches/vllm/patch_mem_snapshot_retry.py && \
    python3 /tmp/cosmos3_patches/vllm/patch_chat_item_tracker.py && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/streaming-cosmos3.patch) && \
    (cd "$VLLM_ROOT/.." && git apply --check -p1 \
        /tmp/cosmos3_patches/vllm/dflash-mm-scheduler-boundary.patch && \
        git apply -p1 /tmp/cosmos3_patches/vllm/dflash-mm-scheduler-boundary.patch) && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/edge-dflash-support.patch) && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/edge-modelopt-fp8.patch) && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/kv-scale-fp32.patch) && \
    (cd "$VLLM_ROOT/.." && git apply -p1 /tmp/cosmos3_patches/vllm/spec-decode-check-before-stream.patch) && \
    for patch in /tmp/cosmos3_patches/vllm/cve/*.patch; do \
        (cd "$VLLM_ROOT/.." && git apply -p1 --include='vllm/*' "$patch" && \
            git apply --numstat -p1 --include='vllm/*' "$patch" | cut -f3 \
            | xargs python3 -m py_compile) || exit 1; \
    done && \
    rm "$VLLM_ROOT/vllm-rs" && \
    python3 -m py_compile \
        "$VLLM_ROOT/model_executor/models/cosmos3_edge.py" \
        "$VLLM_ROOT/transformers_utils/configs/cosmos3_edge.py" \
        "$VLLM_ROOT/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py" \
        "$VLLM_ROOT/model_executor/layers/quantization/kv_cache.py" \
        "$VLLM_ROOT/v1/streaming/encoder_cache.py" \
        "$VLLM_ROOT/v1/streaming/eviction.py" \
        "$VLLM_ROOT/v1/streaming/mrope.py" \
        "$VLLM_ROOT/v1/streaming/reprefill.py" \
        "$VLLM_ROOT/v1/streaming/retention.py" \
        "$VLLM_ROOT/v1/core/sched/scheduler.py" \
        "$VLLM_ROOT/v1/core/kv_cache_manager.py" \
        "$VLLM_ROOT/v1/core/kv_cache_coordinator.py" \
        "$VLLM_ROOT/v1/core/single_type_kv_cache_manager.py" \
        "$VLLM_ROOT/v1/core/encoder_cache_manager.py" \
        "$VLLM_ROOT/v1/engine/async_llm.py" \
        "$VLLM_ROOT/v1/engine/output_processor.py" \
        "$VLLM_ROOT/v1/outputs.py" \
        "$VLLM_ROOT/v1/request.py" \
        "$VLLM_ROOT/v1/worker/gpu_model_runner.py" \
        "$VLLM_ROOT/v1/worker/gpu/model_runner.py" \
        "$VLLM_ROOT/v1/worker/gpu/model_states/default.py" \
        "$VLLM_ROOT/v1/worker/gpu/model_states/interface.py" \
        "$VLLM_ROOT/v1/worker/gpu/mm/encoder_cache.py" \
        "$VLLM_ROOT/v1/worker/gpu/mm/rope.py" && \
    python3 -c \
        'from vllm.v1.streaming.retention import StreamingRetentionParams; \
from vllm.v1.streaming.encoder_cache import compact_encoder_cache_tensor; \
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache; \
from vllm.v1.streaming.eviction import maybe_evict_old_segments; \
from vllm.v1.streaming.reprefill import rebuild_transcript_for_reprefill; \
from vllm.v1.streaming.mrope import StreamingMRopeTracker; \
from vllm.v1.outputs import ModelRunnerOutput; \
from vllm.engine.protocol import StreamingInput; \
assert "max_cached_positions" in ModelRunnerOutput.__dataclass_fields__; \
assert StreamingRetentionParams().max_video_segments == 30' && \
    python3 -c \
        'import importlib.util; \
assert importlib.util.find_spec("websockets") or importlib.util.find_spec("wsproto"), \
    "The streaming API is served over WebSocket, and uvicorn only speaks it \
when websockets or wsproto is importable (ws=auto falls back to rejecting \
upgrades with HTTP 400). It is inherited from the base image via \
fastapi[standard]; if a base bump drops it, add it to pyproject.toml."' && \
    python3 -m py_compile \
        "$VLLM_ROOT/entrypoints/logger.py" \
        "$VLLM_ROOT/multimodal/video_prune/evs.py" \
        "$VLLM_ROOT/multimodal/video.py" \
        "$VLLM_ROOT/multimodal/parse.py" \
        "$VLLM_ROOT/inputs/llm.py" \
        "$VLLM_ROOT/multimodal/processing/inputs.py" \
        "$VLLM_ROOT/multimodal/processing/processor.py" \
        "$VLLM_ROOT/renderers/base.py" \
        "$VLLM_ROOT/model_executor/model_loader/weight_utils.py" \
        "$VLLM_ROOT/config/multimodal.py" \
        "$VLLM_ROOT/config/model.py" \
        "$VLLM_ROOT/engine/arg_utils.py" \
        "$VLLM_ROOT/model_executor/models/qwen3_vl.py" \
        "$VLLM_ROOT/model_executor/models/cosmos3_edge.py" \
        "$VLLM_ROOT/v1/spec_decode/llm_base_proposer.py" \
        "$VLLM_ROOT/connections.py" \
        "$VLLM_ROOT/v1/engine/input_processor.py" && \
    omni_parent="$(python3 -c 'import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec("vllm_omni").origin).resolve().parents[1])')" && \
    { (cd "$omni_parent" && \
        git apply --check /tmp/cosmos3_patches/vllm-omni/multiview-av-cosmos3-integration.patch && \
        git apply /tmp/cosmos3_patches/vllm-omni/multiview-av-cosmos3-integration.patch) || { \
        echo "multiview patch does not apply to the engine base's vLLM-Omni" >&2; \
        exit 1; }; } && \
    CUDA_DRIVER_STUB="$(find -H /usr/local/cuda \
        -path '*/lib/stubs/libcuda.so' -print -quit)" && \
    test -n "$CUDA_DRIVER_STUB" && \
    mkdir -p /tmp/cuda-driver-stub && \
    ln -s "$CUDA_DRIVER_STUB" \
        /tmp/cuda-driver-stub/libcuda.so.1 && \
    LD_LIBRARY_PATH="/tmp/cuda-driver-stub:${LD_LIBRARY_PATH:-}" \
        python3 \
            /usr/share/cosmos3-engine-base/verify_image.py --load-native && \
    rm -rf /tmp/cuda-driver-stub && \
    python3 \
        /usr/local/share/cosmos3/verify_dflash_patch.py \
        --output /usr/local/share/cosmos3/serving-stack-vllm-manifest.json && \
    ln -s serving-stack-vllm-manifest.json \
        /usr/local/share/cosmos3/vllm-dflash-final-manifest.json && \
    python3 -c \
        'from vllm.entrypoints.logger import RequestLogger; assert RequestLogger' && \
    python3 -c \
        'from vllm.multimodal.parse import MultiModalDataParser as P; \
         items = P(video_needs_metadata=True).parse_mm_data({"video": [None]}); \
         assert len(items["video"]) == 1 and items["video"].get(0) is None' && \
    python3 -c \
        'from vllm.model_executor.models.registry import ModelRegistry; assert "Cosmos3ForConditionalGeneration" in ModelRegistry.get_supported_archs()' && \
    python3 -c \
        'from vllm.multimodal.video_prune.vidcom2 import compute_retention_mask; \
from vllm.config.multimodal import MultiModalConfig; \
import vllm.model_executor.models.qwen3_vl; \
c = MultiModalConfig(video_pruning_rate=0.75, video_pruning_method="vidcom2"); \
assert c.get_video_pruning_spec() == ("vidcom2", 0.75), c.get_video_pruning_spec()'

# Shared Generator runtime (vLLM-Omni and PyTorch are supplied by the engine base).
# Keep the engine's protobuf ABI while resolving the older Triton client metadata.
RUN uv pip install --system --break-system-packages --overrides /dev/stdin \
    'nvidia-pytriton>=0.7.0,<0.8.0' 'tritonclient[grpc]==2.51.0' \
    'numpy>=1.26.4,<2' 'iopath==0.1.10' 'pyarrow>=25.0.1,<26' 'einops>=0.8.1,<0.9' \
    'better-profanity>=0.7' 'nltk==3.10.3' 'scipy>=1.17.1,<1.18' \
    'imageio-ffmpeg>=0.6.0,<1' 'requests>=2.31' <<'OVERRIDES'
protobuf>=6.33.5
numpy>=1.26.4,<2
OVERRIDES
RUN --mount=type=bind,source=patches/pytriton/patch_pytriton.py,target=/tmp/patch_pytriton.py,readonly \
    python3 /tmp/patch_pytriton.py
ARG COSMOS_FRAMEWORK_COMMIT=a3fb34690e157972a9d04244c11b16022c9d6479

# --- Cosmos Framework (Nano-DROID action transforms and scheduler) ---
# Install only the package itself. Its broad dependency policy conflicts with
# engine-managed packages (notably NumPy and the base image's Transformers), while
# the narrow RoboLab path uses dependencies already supplied by this image.
# Preserve the source license, notice, and exact VCS provenance after removing
# the temporary checkout.
RUN set -eux; \
    framework_src=/tmp/cosmos-framework; \
    framework_legal=/usr/local/share/licenses/cosmos-framework; \
    git init "$framework_src"; \
    git -C "$framework_src" remote add origin https://github.com/NVIDIA/cosmos-framework.git; \
    # GitHub intermittently refuses anonymous fetches (HTTP 401); retry.
    for attempt in 1 2 3 4 5; do \
        git -C "$framework_src" fetch --depth 1 origin "$COSMOS_FRAMEWORK_COMMIT" && break; \
        test "$attempt" -lt 5; \
        sleep $((attempt * 5)); \
    done; \
    git -C "$framework_src" checkout --detach FETCH_HEAD; \
    actual_commit=$(git -C "$framework_src" rev-parse HEAD); \
    test "$actual_commit" = "$COSMOS_FRAMEWORK_COMMIT"; \
    install -d -m 0755 "$framework_legal"; \
    install -m 0644 "$framework_src/LICENSE" "$framework_legal/LICENSE"; \
    install -m 0644 "$framework_src/NOTICE" "$framework_legal/NOTICE"; \
    printf 'repository=%s\ncommit=%s\n' \
        'https://github.com/NVIDIA/cosmos-framework.git' \
        "$actual_commit" > "$framework_legal/PROVENANCE"; \
    python3 -m pip install --break-system-packages --no-cache-dir --no-deps "$framework_src"; \
    rm -rf "$framework_src"; \
    python3 -c "from cosmos_framework.data.generator.action.utils.transforms import ActionTransformPipeline; pipeline = ActionTransformPipeline(max_action_dim=8, cfg_dropout_rate=0.0); assert pipeline.max_action_dim == 8; from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import FlowUniPCMultistepScheduler; scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0); assert scheduler.config.num_train_timesteps == 1000"

# ONNX Runtime wheel selection
RUN --mount=type=bind,source=patches/onnxruntime/requirements.txt,target=/tmp/ort-requirements.txt,readonly \
    --mount=type=bind,source=patches/onnxruntime/verify_onnxruntime_gpu.py,target=/tmp/verify_onnxruntime_gpu.py,readonly \
    set -eu; \
    test "${CUDA_VERSION%%.*}" = "13"; \
    # vLLM-Omni installs the CPU distribution under the same import name. \
    python3 -m pip uninstall --break-system-packages -y onnxruntime onnxruntime-gpu; \
    # lmcache comes with the Dynamo base, is unused and carries a critical CVE. \
    python3 -m pip uninstall --break-system-packages -y lmcache; \
    python3 -m pip install --break-system-packages --no-cache-dir --no-deps \
        --index-url https://pypi.org/simple --only-binary=:all: --require-hashes \
        -r /tmp/ort-requirements.txt; \
    ORT_VERSION=1.32.0; \
    install -D -m 0644 /tmp/verify_onnxruntime_gpu.py \
        /usr/local/share/cosmos3/verify_onnxruntime_gpu.py; \
    printf '%s\n' "$ORT_VERSION" > \
        /usr/local/share/cosmos3/onnxruntime-gpu-version.txt; \
    /usr/bin/python3.12 /usr/local/share/cosmos3/verify_onnxruntime_gpu.py \
        --expected-version "$ORT_VERSION" --metadata-only

# TensorRT runtime for the video guardrails (DetectFaces + SigLIP). Engines are
# built from the shipped ONNX checkpoints on first start and cached under
# COSMOS3_GUARDRAILS__TRT_ENGINE_CACHE. Installed into the system interpreter like
# onnxruntime-gpu so virtual environments inherit it.
# The libs and bindings are wheels on pypi.nvidia.com; the `tensorrt` import
# shim is a small sdist.
ARG TENSORRT_VERSION="11.4.0.106"
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eu; \
    /usr/bin/python3.12 -m pip install --no-deps \
        --extra-index-url https://pypi.nvidia.com \
        "tensorrt-cu13==${TENSORRT_VERSION}" \
        "tensorrt-cu13-libs==${TENSORRT_VERSION}" \
        "tensorrt-cu13-bindings==${TENSORRT_VERSION}"; \
    # The Linux x86_64 libs wheel also bundles the Windows builder resources.
    TRT_LIBS="$(/usr/bin/python3.12 -c 'import os, tensorrt_libs; print(os.path.dirname(tensorrt_libs.__file__))')"; \
    rm -f "$TRT_LIBS"/libnvinfer_builder_resource_win_*; \
    /usr/bin/python3.12 -c \
        "import tensorrt, sys; assert tensorrt.__version__ == sys.argv[1], tensorrt.__version__" \
        "$TENSORRT_VERSION"

# --- Dynamo runtime without frontend FFmpeg ---
# The NGC vLLM runtime carries an image-only ai-dynamo-runtime wheel compiled
# with Dynamo's media-ffmpeg feature. Its _core extension therefore needs the
# FFmpeg 8 ABI removed above even though Cosmos performs worker-side video
# decoding through PyNvVideoCodec. Replace only that native wheel with NVIDIA's
# official generic wheel from the same nightly; keep the NGC image's ai-dynamo
# Python, vLLM, CUDA, NIXL, and other runtime components unchanged.
ARG DYNAMO_RUNTIME_VERSION="1.7.0.dev20261105"
ARG DYNAMO_RUNTIME_COMMIT="2fb3b132fc06398aa26724e0c3a0be4bc50c8ca6"
ARG DYNAMO_RUNTIME_SHA256_X86_64="8c62ebd2d37bd3491d2549bc930bd8686742b7d14571152f667fa6ef1ad72f17"
ARG DYNAMO_RUNTIME_SHA256_AARCH64="e81aa87cc0c31908e376a4827aae17fd6a85a46be8caf76f9342a654e0450dff"
RUN set -eux; \
    test "${DYNAMO_COMMIT_SHA:-}" = "${DYNAMO_RUNTIME_COMMIT}"; \
    case "$(uname -m)" in \
        x86_64) \
            wheel_arch=x86_64; \
            wheel_sha256="${DYNAMO_RUNTIME_SHA256_X86_64}" ;; \
        aarch64) \
            wheel_arch=aarch64; \
            wheel_sha256="${DYNAMO_RUNTIME_SHA256_AARCH64}" ;; \
        *) \
            echo "Unsupported Dynamo runtime architecture: $(uname -m)" >&2; \
            exit 1 ;; \
    esac; \
    wheel="ai_dynamo_runtime-${DYNAMO_RUNTIME_VERSION}-cp311-abi3-manylinux_2_28_${wheel_arch}.whl"; \
    wheel_path="/tmp/${wheel}"; \
    curl -fL --retry 5 --retry-delay 2 --retry-all-errors \
        -o "${wheel_path}" \
        "https://pypi.nvidia.com/ai-dynamo-runtime/${wheel}"; \
    echo "${wheel_sha256}  ${wheel_path}" | sha256sum -c -; \
    /usr/bin/python3.12 -m pip install \
        --no-cache-dir --no-deps --force-reinstall "${wheel_path}"; \
    rm -f "${wheel_path}"; \
    rm -f /opt/dynamo/wheelhouse/ai_dynamo_runtime-*.whl; \
    /usr/bin/python3.12 -c \
        'from importlib.metadata import version; expected="1.7.0.dev20261105"; actual=version("ai-dynamo-runtime"); assert actual == expected, (actual, expected)'; \
    core_path="$(/usr/bin/python3.12 -c \
        'from importlib.metadata import distribution; d=distribution("ai-dynamo-runtime"); print(next(d.locate_file(f) for f in d.files if str(f).endswith("dynamo/_core.abi3.so")))')"; \
    test -f "${core_path}"; \
    if grep -aEq 'lib(av(codec|device|filter|format|util)|swresample|swscale)[.]so' \
        "${core_path}"; then \
        echo "Official generic Dynamo _core unexpectedly links FFmpeg" >&2; \
        exit 1; \
    fi; \
    /usr/bin/python3.12 -c \
        'import dynamo._core as core; assert core.__version__ == "1.7.0-dev20261105", core.__version__'

# --- Reasoner video runtime ---
# Install the isolated, provenance-marked OpenCV/PyAV/PyNvVideoCodec wheels
# after removing every inherited copy from both system and venv paths. Install
# the engine base's separate encoder CLI first so this layer can prove a real
# RGB24 -> VP9 MP4 -> PyAV/OpenCV decode round trip without carrying a test
# encoder in libavcodec. The install script then removes /opt/cosmos3-media.
COPY --from=engine_base /opt/cosmos3-media/cli/ /
RUN --mount=type=bind,from=engine_base,source=/opt/cosmos3-media/wheels,target=/tmp/reasoner_video_wheels \
    --mount=type=bind,source=docker/media/scripts/install_media_runtime.sh,target=/tmp/install_media_runtime.sh,readonly \
    --mount=type=bind,source=docker/media/scripts/verify_media_runtime.py,target=/tmp/verify_media_runtime.py,readonly \
    --mount=type=cache,target=/root/.cache/pip \
    sh /tmp/install_media_runtime.sh

# --- NVDEC video backend ---
# H.264 and HEVC have no software decoder in the media stack above; vLLM video
# loading and the Generator's media fallback decode them through PyNvVideoCodec.
RUN --mount=type=bind,source=patches/vllm,target=/tmp/cosmos3_vllm_patches,readonly \
    python3 /tmp/cosmos3_vllm_patches/patch_video.py && \
    python3 -c \
        'from vllm.multimodal.video import VIDEO_LOADER_REGISTRY; assert "pynvvc" in VIDEO_LOADER_REGISTRY.name2class' && \
    VLLM_ROOT=$(python3 -c 'import vllm; print(vllm.__path__[0])') && \
    python3 -m py_compile "$VLLM_ROOT/multimodal/pynvvc_backend.py"

# --- Final runtime cleanup ---
# All network installs, source checkouts, git-applied patches, and wheel builds
# are complete. Remove build/admin tools, optional inherited backends, and
# orphan media, device, desktop, and system numerical libraries left after the
# inherited FFmpeg stack is removed. Keep gpgv for APT. Avoid autoremove here
# because dpkg cannot see dependencies loaded by Python extensions.
#
# Python's Ubuntu packages depend on the obsolete mime-support transition by
# package name even though they consume /etc/mime.types from media-types. Use a
# minimal virtual provider so the legacy transition and mailcap viewers can leave
# without breaking the Debian dependency graph.
RUN --mount=type=bind,source=docker/os-packages/mime-support-provider,target=/tmp/mime-support-provider,readonly \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    set -eux; \
    apt-get -o Acquire::Retries=8 update; \
    . /etc/os-release; \
    case "$VERSION_ID" in \
        24.04) \
            # noble's gpgv (gnupg 2.4) depends on libassuan0; apt requires
            # gpgv, so libassuan0 must survive the cleanup here.
            assuan_cleanup_package="" ;; \
        *) \
            assuan_cleanup_package=libassuan0 ;; \
    esac; \
    mime_support_provider_root=/tmp/mime-support-provider-build; \
    install -d -m 0755 "$mime_support_provider_root"; \
    cp -a /tmp/mime-support-provider/. "$mime_support_provider_root/"; \
    find "$mime_support_provider_root" -type d -exec chmod 00755 {} +; \
    test -z "$(find "$mime_support_provider_root" -type f \
        ! -path "$mime_support_provider_root/DEBIAN/control" \
        ! -path "$mime_support_provider_root/usr/share/doc/cosmos3-mime-support-provider/copyright" \
        -print -quit)"; \
    chmod 0644 \
        "$mime_support_provider_root/DEBIAN/control" \
        "$mime_support_provider_root/usr/share/doc/cosmos3-mime-support-provider/copyright"; \
    test "$(stat -c '%a' "$mime_support_provider_root/DEBIAN")" = 755; \
    dpkg-deb --build --root-owner-group \
        "$mime_support_provider_root" /tmp/cosmos3-mime-support-provider.deb; \
    apt-get install -y /tmp/cosmos3-mime-support-provider.deb; \
    runtime_cleanup_packages="\
        libtiff6 libproc2-0 libldap2 libasound2t64 libcdio19t64 \
        libmpg123-0t64 libflac12t64 libmpg123-0 libflac12 \
        git git-man curl cpio ssl-cert \
        libnsl2 libtirpc-common libtirpc3t64 \
        libasyncns0 libcaca0 \
        libcdio-cdda2 libcdio-paranoia2 libcdio19 \
        libdc1394-25 libflite1 libiec61883-0 libslang2 libusb-1.0-0 \
        libvidstab1.1 libxcursor1 libxrandr2 libxv1 libzimg2 \
        fontconfig fontconfig-config fonts-dejavu-core \
        libass9 libbluray2 libcairo-gobject2 libcairo2 libfontconfig1 \
        libgdk-pixbuf-2.0-0 libgdk-pixbuf2.0-common \
        libjbig0 libjpeg8 libpango-1.0-0 libpangocairo-1.0-0 \
        libpangoft2-1.0-0 librsvg2-2 libtiff5 libxrender1 \
        libfribidi0 mailcap shared-mime-info ucf \
        libelf1 libgl1 libgl1-mesa-dri libglx-mesa0 libglx0 \
        libsensors-config libsensors5 libxshmfence1 \
        libasound2 libasound2-data libopenal1 libsndio7.0 \
        libgfortran5 liblapack3 \
        dirmngr gnupg gnupg-l10n gnupg-utils gnupg2 \
        gpg gpg-agent gpg-wks-client gpg-wks-server gpgconf gpgsm \
        less usrmerge procps libprocps8 libldap-2.5-0 libnpth0 \
        dbus python3-dbus distro-info-data gir1.2-glib-2.0 libgirepository-1.0-1 \
        libcap2-bin liberror-perl openssh-client libfido2-1 libcbor0.10 \
        $assuan_cleanup_package libksba8 pinentry-curses \
        libpolkit-agent-1-0 libpolkit-gobject-1-0 \
        xauth libxmuu1 libsasl2-2 libsasl2-modules-db \
        libmpdec3 libglib2.0-bin libstemmer0d libyaml-0-2 \
        libargon2-1 libcryptsetup12 libdevmapper1.02.1 libkmod2 libjson-c5"; \
    set --; \
    for package in $runtime_cleanup_packages; \
    do \
        if dpkg-query -W -f='${db:Status-Abbrev}' "$package" 2>/dev/null \
            | grep -q '^ii'; then \
            set -- "$@" "$package"; \
        fi; \
    done; \
    if [ "$#" -gt 0 ]; then \
        apt-get remove --purge -y "$@"; \
    fi; \
    apt-get check; \
    /usr/bin/python3.12 -c \
        'import mimetypes; assert mimetypes.guess_type("video.mp4")[0] == "video/mp4"'; \
    /usr/bin/python3.12 -m pip uninstall -y uv mooncake-transfer-engine \
        >/tmp/cosmos3-pip-uninstall.log 2>&1 || true; \
    hub_kernel_packages="kernels kernels-data tomlkit sigstore sigstore-models \
        sigstore-rekor-types tuf securesystemslib id rfc3161-client rfc8785 \
        pyopenssl"; \
    /usr/bin/python3.12 -m pip uninstall -y $hub_kernel_packages; \
    rm -f /usr/local/bin/uv /usr/local/bin/uvx; \
    rm -rf \
        /opt/uv \
        /opt/dynamo/wheelhouse \
        /usr/local/bin/etcd \
        /usr/local/external/ffmpeg \
        /usr/local/src/ffmpeg \
        /usr/local/lib/libavcodec.so* \
        /usr/local/lib/libavdevice.so* \
        /usr/local/lib/libavfilter.so* \
        /usr/local/lib/libavformat.so* \
        /usr/local/lib/libavutil.so* \
        /usr/local/lib/libswresample.so* \
        /usr/local/lib/libswscale.so* \
        /usr/local/lib/python3.12/dist-packages/mooncake \
        /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine-*.dist-info \
        /usr/local/lib/python3.12/dist-packages/pkg_resources/tests/data/my-test-package* \
        /usr/local/lib/python3.12/dist-packages/imageio_ffmpeg/binaries/* \
        /tmp/cosmos3-mime-support-provider.deb \
        "$mime_support_provider_root" \
        /tmp/cosmos3-pip-uninstall.log; \
    rm -f \
        /usr/bin/ffmpeg /usr/bin/ffplay /usr/bin/ffprobe \
        /usr/bin/nats-server; \
    find \
        /usr/local/lib/python3.12/dist-packages/pip/_vendor/distlib \
        /usr/local/lib/python3.12/dist-packages/distlib \
        /usr/local/lib/python3.12/dist-packages/setuptools \
        -type f -name '*.exe' -delete; \
    for package in $runtime_cleanup_packages mime-support; \
    do \
        if dpkg-query -W -f='${db:Status-Abbrev}' "$package" 2>/dev/null \
            | grep -q '^ii'; then \
            echo "Unexpected build/admin package remains installed: $package" >&2; \
            exit 1; \
        fi; \
    done; \
    for package in $hub_kernel_packages requests-toolbelt semver; \
    do \
        if /usr/bin/python3.12 -c \
            'import importlib.metadata as m, sys; m.version(sys.argv[1])' \
            "$package" 2>/dev/null; then \
            echo "Unexpected Python package remains installed: $package" >&2; \
            exit 1; \
        fi; \
    done; \
    for package in apt e2fsprogs gpgv; \
    do \
        dpkg-query -W -f='${db:Status-Abbrev}' "$package" | grep -q '^ii'; \
    done; \
    dpkg-query -W -f='${db:Status-Abbrev}' libpython3.12-dev | grep -q '^ii'; \
    dpkg-query -W -f='${db:Status-Abbrev}' cosmos3-mime-support-provider \
        | grep -q '^ii'; \
    grep -q '^License: Apache-2.0$' \
        /usr/share/doc/cosmos3-mime-support-provider/copyright; \
    /usr/bin/python3.12 -c \
        'import hashlib, sqlite3, ssl, sysconfig; from pathlib import Path; assert (Path(sysconfig.get_path("include")) / "Python.h").is_file(); assert hashlib.sha256(b"cosmos3").digest()'; \
    perl -e 'die unless $^V'; \
    command -v gpgv; \
    test ! -e /usr/bin/ssh; \
    test ! -e /usr/local/bin/uv; \
    test ! -e /usr/local/bin/uvx; \
    test ! -e /opt/dynamo/wheelhouse; \
    test ! -e /usr/local/bin/etcd; \
    test ! -e /usr/bin/nats-server; \
    /usr/bin/python3.12 -c \
        'import importlib.util; import dynamo._core; assert importlib.util.find_spec("dynamo.frontend"); assert importlib.util.find_spec("dynamo.vllm")'; \
    test -z "$(find /usr/local/lib/python3.12/dist-packages \
        -type f -name '*.exe' -print -quit)"; \
    test -z "$(find /usr/local/lib/python3.12/dist-packages/pkg_resources/tests/data \
        -maxdepth 1 -name 'my-test-package*' -print -quit)"; \
    python3 -c 'import importlib.util; assert importlib.util.find_spec("mooncake") is None'


# --- Cosmos3 serving ---
# Build a wheel, then install it. Runtime imports never depend on the checkout.
# The engine base marks system Python externally managed (PEP 668).
RUN --mount=type=bind,source=.,target=/tmp/cosmos3-serving,rw \
    python3 -m pip wheel --no-deps --wheel-dir /tmp/cosmos3-wheels /tmp/cosmos3-serving && \
    python3 -m pip install --break-system-packages /tmp/cosmos3-wheels/*.whl && \
    rm -rf /tmp/cosmos3-wheels && \
    python3 -c 'from cosmos3_serving import build_launcher, parse_config; from cosmos3_serving.streaming.serving import OpenAIServingStreaming; from cosmos3_serving.generator.api import create_app; from cosmos3_serving.generator.runtime.pipeline import Cosmos3'

# --- Python CVE floors ---
# Upgrade inherited packages to versions that include the required security fixes.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=docker/verify_python_cve_contracts.py,target=/tmp/verify_python_cve_contracts.py,readonly \
    python3 -m pip install --break-system-packages --upgrade \
        "aiohttp==3.14.5" \
        "certifi==2026.10.23" \
        "dnspython==2.9.2" \
        "filelock==4.2.10" \
        "msgpack==1.2.4" \
        "nltk==3.10.4" \
        "pillow==13.0.0" \
        "pyasn1==0.6.5" \
        "pyjwt==2.14.0" \
        "urllib3==2.8.0" && \
    python3 /tmp/verify_python_cve_contracts.py
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/cosmos3

# The final merged filesystem must contain exactly the three FFmpeg 9 wheel
# bundles and the approved VP9 encoder CLI. This catches inherited apt payloads,
# imageio executables, stale source archives, and hash-renamed auditwheel DSOs.
RUN --mount=type=bind,source=docker/media/scripts/verify_codec_clean_rootfs.py,target=/tmp/verify_codec_clean_rootfs.py,readonly \
    python3 /tmp/verify_codec_clean_rootfs.py

# Final pre-flatten qualification: the serving integrations above must leave
# every engine artifact recorded in base provenance identical to it.
RUN python3 /usr/share/cosmos3-engine-base/verify_image.py

# The base leaves a root-owned flashinfer JIT cache under HOME=/home/dynamo; the
# uid-1000 runtime user cannot JIT into it, so drop it (re-JITs on use).
RUN mkdir -p /.cache && chmod -R 777 /.cache && \
    rm -rf "${HOME:?}/.cache/flashinfer" && \
    groupadd --gid 1000 --non-unique nvs && \
    useradd --create-home --shell /usr/sbin/nologin --uid 1000 --non-unique --gid 1000 nvs && \
    chmod 1777 /home/nvs
# Docker --user can select the model owner's UID instead of nvs. Both need a
# writable home for library-default caches; do not inherit /home/dynamo.
ENV HOME=/home/nvs
USER nvs:1000

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
ENTRYPOINT []
CMD ["python3", "-m", "cosmos3_serving.main"]

# =============================================================================
# Stage 2: oss_final — flattened release image
#
# OCI whiteouts hide purged base payloads without removing their bytes, so
# copy the validated rootfs into scratch: the exported image references no
# inherited layers. Scratch has no image config, so the ENV/LABEL metadata is
# restated below; per-arch values live in the selector stages so one Dockerfile
# serves both buildx targets.
# =============================================================================
FROM scratch AS codec_clean_config_common
# PyTriton creates a private workspace here. Long host cache paths exceed the Unix socket limit.
ENV PYTRITON_HOME=/tmp
ARG CODEC_CLEAN_NVARCH
ARG CODEC_CLEAN_TORCH_CUDA_ARCH_LIST
ARG CODEC_CLEAN_NVIDIA_REQUIRE_CUDA="cuda>=13.0 brand=unknown,driver>=535,driver<536 brand=grid,driver>=535,driver<536 brand=tesla,driver>=535,driver<536 brand=nvidia,driver>=535,driver<536 brand=quadro,driver>=535,driver<536 brand=quadrortx,driver>=535,driver<536 brand=nvidiartx,driver>=535,driver<536 brand=vapps,driver>=535,driver<536 brand=vpc,driver>=535,driver<536 brand=vcs,driver>=535,driver<536 brand=vws,driver>=535,driver<536 brand=cloudgaming,driver>=535,driver<536 brand=unknown,driver>=550,driver<551 brand=grid,driver>=550,driver<551 brand=tesla,driver>=550,driver<551 brand=nvidia,driver>=550,driver<551 brand=quadro,driver>=550,driver<551 brand=quadrortx,driver>=550,driver<551 brand=nvidiartx,driver>=550,driver<551 brand=vapps,driver>=550,driver<551 brand=vpc,driver>=550,driver<551 brand=vcs,driver>=550,driver<551 brand=vws,driver>=550,driver<551 brand=cloudgaming,driver>=550,driver<551 brand=unknown,driver>=565,driver<566 brand=grid,driver>=565,driver<566 brand=tesla,driver>=565,driver<566 brand=nvidia,driver>=565,driver<566 brand=quadro,driver>=565,driver<566 brand=quadrortx,driver>=565,driver<566 brand=nvidiartx,driver>=565,driver<566 brand=vapps,driver>=565,driver<566 brand=vpc,driver>=565,driver<566 brand=vcs,driver>=565,driver<566 brand=vws,driver>=565,driver<566 brand=cloudgaming,driver>=565,driver<566 brand=unknown,driver>=570,driver<571 brand=grid,driver>=570,driver<571 brand=tesla,driver>=570,driver<571 brand=nvidia,driver>=570,driver<571 brand=quadro,driver>=570,driver<571 brand=quadrortx,driver>=570,driver<571 brand=nvidiartx,driver>=570,driver<571 brand=vapps,driver>=570,driver<571 brand=vpc,driver>=570,driver<571 brand=vcs,driver>=570,driver<571 brand=vws,driver>=570,driver<571 brand=cloudgaming,driver>=570,driver<571 brand=unknown,driver>=575,driver<576 brand=grid,driver>=575,driver<576 brand=tesla,driver>=575,driver<576 brand=nvidia,driver>=575,driver<576 brand=quadro,driver>=575,driver<576 brand=quadrortx,driver>=575,driver<576 brand=nvidiartx,driver>=575,driver<576 brand=vapps,driver>=575,driver<576 brand=vpc,driver>=575,driver<576 brand=vcs,driver>=575,driver<576 brand=vws,driver>=575,driver<576 brand=cloudgaming,driver>=575,driver<576"

FROM codec_clean_config_common AS codec_clean_config_amd64
ARG CODEC_CLEAN_NVARCH=x86_64
ARG CODEC_CLEAN_TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.7 8.9 9.0 9.0a 10.0 11.0 12.0"

FROM codec_clean_config_common AS codec_clean_config_arm64
ARG CODEC_CLEAN_NVARCH=sbsa
ARG CODEC_CLEAN_TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.7 8.9 9.0 9.0a 10.0 11.0 12.0"

# BuildKit sets TARGETARCH from --platform or the builder's native platform.
# Do not declare it as a global ARG: that replaces BuildKit's value.
FROM codec_clean_config_${TARGETARCH} AS oss_final
COPY --from=oss_runtime / /

# Apply the DROID CFG guidance interval after engine-base verification.
RUN --mount=type=bind,source=patches/vllm-omni/policy-droid-accuracy-fix.patch,target=/tmp/policy-droid-accuracy-fix.patch,readonly \
    omni_parent="$(/usr/bin/python3.12 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm_omni").origin).resolve().parents[1])')" && \
    patch --batch --forward --fuzz=0 --dry-run -d "$omni_parent" -p1 -i /tmp/policy-droid-accuracy-fix.patch && \
    patch --batch --forward --fuzz=0 -d "$omni_parent" -p1 -i /tmp/policy-droid-accuracy-fix.patch

ENV PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    NVARCH="${CODEC_CLEAN_NVARCH}" \
    NVIDIA_REQUIRE_CUDA="${CODEC_CLEAN_NVIDIA_REQUIRE_CUDA}" \
    NV_CUDA_CUDART_VERSION=13.0.96-1 \
    CUDA_VERSION=13.0.2 \
    LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    DEBIAN_FRONTEND=noninteractive \
    UV_HTTP_TIMEOUT=500 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/opt/uv/cache \
    VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
    TORCH_CUDA_ARCH_LIST="${CODEC_CLEAN_TORCH_CUDA_ARCH_LIST}" \
    VLLM_USAGE_SOURCE=production-docker-image \
    COSMOS3_ENGINE_BASE_PROVENANCE=/usr/share/cosmos3-engine-base/provenance.json \
    PYTHONDONTWRITEBYTECODE=1 \
    IMAGEIO_FFMPEG_EXE=/usr/local/bin/ffmpeg \
    HOME=/home/nvs

LABEL maintainer="NVIDIA CORPORATION" \
    org.opencontainers.image.title="Cosmos3 serving stack" \
    org.opencontainers.image.description="Cosmos3 serving image built on the project-owned engine base" \
    ai.nvidia.cosmos3.engine-base.provenance="/usr/share/cosmos3-engine-base/provenance.json" \
    ai.nvidia.cosmos3.serving-stack.vllm.verification-receipt="/usr/local/share/cosmos3/serving-stack-vllm-manifest.json"

WORKDIR /opt/cosmos3
USER nvs:1000
ENTRYPOINT []
CMD ["python3", "-m", "cosmos3_serving.main"]
