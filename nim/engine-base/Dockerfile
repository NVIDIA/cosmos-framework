# syntax=docker/dockerfile:1.10
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

# Cosmos3 engine-base source of truth. Source updates are deliberate edits to
# this block; the build verifies every mutable Git ref against its immutable
# object identity before compiling or installing it.
ARG DYNAMO_BASE_IMAGE="nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261105-2fb3b13@sha256:0e56b661d4e9d350a3eb5f089763df170ea251ba490fdb10a7756f31d4f7976c"
ARG VLLM_BUILD_BASE_IMAGE_AMD64="registry-1.docker.io/pytorch/manylinux2_28-builder:cuda13.0@sha256:dc360e1952f849737c4325b0e32b6cb3d5f247dcbaf83ef6776021cb8b6281f4"
ARG VLLM_BUILD_BASE_IMAGE_ARM64="registry-1.docker.io/pytorch/manylinuxaarch64-builder:cuda13.0@sha256:bdc569fcc67b6a86b8467c0dbbe8a2be78e03a86bcce04e16bbde74b9bec4a80"
ARG VLLM_REPOSITORY="https://github.com/vllm-project/vllm.git"
ARG VLLM_TAG="v0.32.0"
ARG VLLM_COMMIT="5df63a7203cdb9328d824a27b682e77c7b9928be"
# Pin a commit from vLLM-Omni's cosmos/v0.32.0 branch.
ARG VLLM_OMNI_REPOSITORY="https://github.com/vllm-project/vllm-omni.git"
ARG VLLM_OMNI_COMMIT="c6da726e2eb70664f632db74d1cafb9bdc599632"
ARG VLLM_OMNI_VERSION="0.32.0+nv.cosmos3.1.gc6da726e"
ARG DIFFUSERS_VERSION="0.40.0"
ARG TRANSFORMERS_VERSION="5.19.0"
ARG SAGEATTENTION_REPOSITORY="https://github.com/thu-ml/SageAttention.git"
ARG SAGEATTENTION_VERSION="2.2.0"
ARG SAGEATTN3_VERSION="1.0.0"
ARG SAGEATTN3_CUDA_ARCH_LIST="12.0;12.1"
ARG CUTLASS_COMMIT="f614dc40e17fb3ddb1b7b474318b48a8d5d21a2c"
ARG CUTLASS_ARCHIVE_SHA256="83bbbdbd515d6233f078c795d7a920828f011ee4365a45085c016fa46b79de72"
ARG SAGEATTENTION_COMMIT="01be8ec90e41bbf00766d4ee1b37865e558e8a18"
ARG SAGEATTENTION_PATCH_SHA256="21634b1027b1198e05e2e24316f1eef42900095fc186c9aa134c97a77dd4758a"
ARG SAGEATTENTION_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0;12.1"
ARG DFLASH_PATCH_SHA256="6a15a8d1249b8c33ebf6d48ec03d60a6eaed453bdcbcd710b21706bc5a2297a1"
ARG DFLASH_DISCARDED_REQUEST_PATCH_SHA256="5601335ec9e9bc04db94147e32490ebb387d014e546b6c524a2756457084997c"
ARG DFLASH_BACKUP_PATCH_SHA256="cde8701cd10d2fdcb5ffa4d8c70190f582a4908d3ec549139e11ce8c7390e035"
ARG STABLE_LIBTORCH_ONLY_PATCH_SHA256="4780d5963c8801d7d4f4cc3f02c2dd5f00f286316b99d106d2a6091ae3717ef1"
ARG EVS_MROPE_PATCH_SHA256="ec20e476fbf68f79540ffea96b61c9d07a96dc3b4a35826cbade85959c03160d"
ARG MMAP_READONLY_PATCH_SHA256="e8b31f00f271865d8c13fd57eeb422fbad079cfef01cb83e28566abf917005f7"
ARG FFMPEG_VERSION="9.0.2"
ARG FFMPEG_SHA256="8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e"
ARG DAV1D_VERSION="1.5.3"
ARG DAV1D_SHA256="732010aa5ef461fa93355ed2c6c5fedb48ddc4b74e697eaabe8907eaeb943011"
ARG OPENCV_VERSION="4.14.0.94"
ARG OPENCV_PYTHON_TAG="94"
ARG OPENCV_PYTHON_SHA="2ba8bf62f2f1215ab620416b041c9659005fa25c"
ARG OPENCV_SHA="0654a42e19215ef25b1d367d822f3c630447e7c7"
ARG OPENCV_FFMPEG9_PATCH_SHA256="fa36de7d2e2ba9bab5654efa825453e36a1f926742112d6eb9f74504777562e7"
ARG OPENCV_NO_MJPEG_PATCH_SHA256="6ad46e7f66a213dda70b335bfd7f82549f14d64d523f774a75cab88d40440c65"
ARG PYAV_VERSION="18.1.0"
ARG PYAV_SHA="7e3d950a8b72062502c1a60d672f8ca565313af5"
ARG PYAV_CODEC_NAME_PATCH_SHA256="a1bda1c6c5a4920d2751e29f774a1f02940cc719a528472f2d34ac548ced21ce"
ARG PYNVVIDEOCODEC_VERSION="2.2.0"
ARG PYNVVIDEOCODEC_SHA256="0a3ee073a72205117a1fb1c8c60f280f5cb8aee93639c37a4949099c8766d602"
ARG DLPACK_V08_SHA256="80b470d7f5b032b996ce999e470c375cd0a09a20965c168369635b448bb121f4"
ARG MEDIA_LOCAL_VERSION="nv.c3.ffmpeg9.0.2.r3"
ARG ENGINE_BASE_VERSION="dynamo-20261105-vllm-0.32.0-omni-nv1-gc6da726e-media-ffmpeg9.0.2.r3"
ARG TARGETARCH="amd64"
# Build inputs kept aligned with vLLM v0.32.0's upstream Dockerfile. The
# Dynamo runtime itself is CUDA 13.0.2; the target-only native module remains
# compatible with that runtime, as verified in the final stage.
ARG CUDA_VERSION="13.0.3"
ARG PYTHON_VERSION="3.12"
ARG UV_VERSION="0.11.25"
ARG UV_SHA256_AMD64="1db18b5e76fa645a7f3865773139bdec8e2d46adbdbb35e7410b34fa8015ccd2"
ARG UV_SHA256_ARM64="e0e9d73f74e06a7dcd53910d5962146ab48f0af9c92cc8df33a37baa0121014d"
ARG PYTORCH_CUDA_INDEX_BASE_URL="https://download.pytorch.org/whl"
ARG TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.7 8.9 9.0 9.0a 10.0 11.0 12.0 12.1"
ARG MAX_JOBS="8"
ARG NVCC_THREADS="2"


# ---------------------------------------------------------------------------
# Fetch and verify pinned source refs in a separate build stage.
# ---------------------------------------------------------------------------
FROM ${DYNAMO_BASE_IMAGE} AS source-base
USER root
COPY apt.conf /etc/apt/apt.conf.d/50cosmos3
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates git && \
    rm -rf /var/lib/apt/lists/*

FROM source-base AS vllm-source
ARG VLLM_REPOSITORY
ARG VLLM_TAG
ARG VLLM_COMMIT
ARG DFLASH_PATCH_SHA256
ARG DFLASH_DISCARDED_REQUEST_PATCH_SHA256
ARG DFLASH_BACKUP_PATCH_SHA256
ARG STABLE_LIBTORCH_ONLY_PATCH_SHA256
ARG EVS_MROPE_PATCH_SHA256
ARG MMAP_READONLY_PATCH_SHA256
WORKDIR /src/vllm
# GitHub intermittently refuses anonymous fetches (HTTP 401); retry.
RUN git init . && \
    git remote add origin "${VLLM_REPOSITORY}" && \
    for attempt in 1 2 3 4 5; do \
        git fetch --force --no-tags --depth=1 origin \
            "refs/tags/${VLLM_TAG}:refs/tags/${VLLM_TAG}" && break; \
        test "$attempt" -lt 5 || exit 1; \
        sleep $((attempt * 5)); \
    done && \
    actual_commit="$(git rev-parse "refs/tags/${VLLM_TAG}^{commit}")" && \
    test "${actual_commit}" = "${VLLM_COMMIT}" && \
    git checkout --detach "${actual_commit}"

COPY patches/dflash-qwen3vl-mrope-runtime-rmsnorm-rounding.patch \
     /tmp/dflash.patch
COPY patches/dflash-discarded-request-kv.patch \
     /tmp/dflash-discarded-request-kv.patch
COPY patches/dflash-partial-prefill-backup.patch /tmp/dflash-partial-prefill-backup.patch
COPY patches/stable-libtorch-only.patch /tmp/stable-libtorch-only.patch
COPY patches/evs-mrope-chunk-boundary.patch \
     /tmp/evs-mrope-chunk-boundary.patch
COPY patches/mmap-readonly-cosmos3.patch /tmp/mmap-readonly-cosmos3.patch
RUN printf '%s  %s\n' "${DFLASH_PATCH_SHA256}" /tmp/dflash.patch \
        | sha256sum --check --strict - && \
    printf '%s  %s\n' "${DFLASH_DISCARDED_REQUEST_PATCH_SHA256}" \
        /tmp/dflash-discarded-request-kv.patch \
        | sha256sum --check --strict - && \
    printf '%s  %s\n' "${DFLASH_BACKUP_PATCH_SHA256}" \
        /tmp/dflash-partial-prefill-backup.patch | sha256sum --check --strict - && \
    printf '%s  %s\n' "${STABLE_LIBTORCH_ONLY_PATCH_SHA256}" \
        /tmp/stable-libtorch-only.patch | sha256sum --check --strict - && \
    printf '%s  %s\n' "${EVS_MROPE_PATCH_SHA256}" \
        /tmp/evs-mrope-chunk-boundary.patch \
        | sha256sum --check --strict - && \
    printf '%s  %s\n' "${MMAP_READONLY_PATCH_SHA256}" \
        /tmp/mmap-readonly-cosmos3.patch | sha256sum --check --strict - && \
    git apply --check /tmp/dflash.patch && \
    git apply /tmp/dflash.patch && \
    git apply --check /tmp/dflash-discarded-request-kv.patch && \
    git apply /tmp/dflash-discarded-request-kv.patch && \
    git apply --check /tmp/dflash-partial-prefill-backup.patch && \
    git apply /tmp/dflash-partial-prefill-backup.patch && \
    git apply --check /tmp/stable-libtorch-only.patch && \
    git apply /tmp/stable-libtorch-only.patch && \
    git apply --check /tmp/evs-mrope-chunk-boundary.patch && \
    git apply /tmp/evs-mrope-chunk-boundary.patch && \
    git apply --check /tmp/mmap-readonly-cosmos3.patch && \
    git apply /tmp/mmap-readonly-cosmos3.patch && \
    git diff --check

FROM source-base AS vllm-omni-source
ARG VLLM_OMNI_REPOSITORY
ARG VLLM_OMNI_COMMIT
WORKDIR /src/vllm-omni
RUN git init . && \
    git remote add origin "${VLLM_OMNI_REPOSITORY}" && \
    git fetch --no-tags --depth=1 origin "${VLLM_OMNI_COMMIT}" && \
    actual_commit="$(git rev-parse "FETCH_HEAD^{commit}")" && \
    test "${actual_commit}" = "${VLLM_OMNI_COMMIT}" && \
    git checkout --detach "${actual_commit}"


# ---------------------------------------------------------------------------
# Recreate only vLLM v0.32.0's native build environment, then compile the
# extension containing the two DFlash-modified layernorm translation units.
# Runtime-only vLLM requirements do not participate in this CMake target.
# ---------------------------------------------------------------------------
FROM --platform=linux/amd64 ${VLLM_BUILD_BASE_IMAGE_AMD64} AS vllm-build-image-amd64
FROM --platform=linux/arm64 ${VLLM_BUILD_BASE_IMAGE_ARM64} AS vllm-build-image-arm64
FROM vllm-build-image-${TARGETARCH} AS vllm-build-base
ARG TARGETARCH
ARG PYTHON_VERSION
ARG UV_VERSION
ARG UV_SHA256_AMD64
ARG UV_SHA256_ARM64
ENV UV_HTTP_TIMEOUT=500 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/opt/uv/cache \
    UV_INSTALL_DIR=/opt/uv/bin \
    PATH=/opt/venv/bin:/opt/uv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv
RUN dnf install -y --setopt=install_weak_deps=False \
        ccache curl git patch rdma-core-devel sudo && \
    dnf clean all && \
    rm -rf /var/cache/dnf
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" \
        "${UV_INSTALL_DIR}" && \
    chmod -R a+rX /opt/uv && \
    case "${TARGETARCH}" in \
        amd64) uv_arch=x86_64; uv_sha256="${UV_SHA256_AMD64}" ;; \
        arm64) uv_arch=aarch64; uv_sha256="${UV_SHA256_ARM64}" ;; \
        *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 2 ;; \
    esac && \
    uv_archive="uv-${uv_arch}-unknown-linux-gnu.tar.gz" && \
    curl --proto '=https' --tlsv1.2 -fsSL \
        --retry 5 --retry-delay 2 \
        "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${uv_archive}" \
        -o "/tmp/${uv_archive}" && \
    printf '%s  %s\n' "${uv_sha256}" "/tmp/${uv_archive}" \
        | sha256sum --check --strict - && \
    tar -xzf "/tmp/${uv_archive}" --strip-components=1 \
        -C "${UV_INSTALL_DIR}" && \
    rm -f "/tmp/${uv_archive}" && \
    py_nodot="$(printf '%s' "${PYTHON_VERSION}" | tr -d '.')" && \
    manylinux_python="/opt/python/cp${py_nodot}-cp${py_nodot}/bin/python${PYTHON_VERSION}" && \
    uv venv --seed /opt/venv --python "${manylinux_python}" && \
    rm -f /usr/bin/python3 /usr/bin/python3-config /usr/bin/pip && \
    ln -sf /opt/venv/bin/python3 /usr/bin/python3 && \
    ln -sf /opt/venv/bin/python3-config /usr/bin/python3-config && \
    ln -sf /opt/venv/bin/pip /usr/bin/pip && \
    python3 --version && \
    python3 -m pip --version
ENV UV_LINK_MODE=copy \
    VLLM_ENABLE_CUDA_COMPATIBILITY=0

FROM vllm-build-base AS vllm-native
ARG TARGETARCH
ARG CUDA_VERSION
ARG VLLM_BUILD_BASE_IMAGE_AMD64
ARG VLLM_BUILD_BASE_IMAGE_ARM64
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG TORCH_CUDA_ARCH_LIST
ARG MAX_JOBS
ARG NVCC_THREADS
ARG VLLM_COMMIT
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    CCACHE_DIR=/root/.cache/ccache

WORKDIR /workspace
COPY --from=vllm-source /src/vllm/requirements/build/cuda.txt \
     requirements/build/cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 \
        -r requirements/build/cuda.txt \
        --extra-index-url \
        "${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(printf '%s' "${CUDA_VERSION}" \
            | cut -d. -f1,2 | tr -d '.')"

COPY --from=vllm-source /src/vllm/CMakeLists.txt CMakeLists.txt
COPY --from=vllm-source /src/vllm/cmake cmake/
COPY --from=vllm-source /src/vllm/csrc csrc/
COPY scripts/verify_native_build.py /tmp/verify_native_build.py

RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=cache,target=/root/.cache/ccache,sharing=locked \
    --mount=type=cache,id=cosmos3-engine-stable-${TARGETARCH},target=/build,sharing=locked \
    --mount=type=cache,id=cosmos3-engine-deps-${TARGETARCH},target=/workspace/.deps,sharing=locked \
    case "${MAX_JOBS}:${NVCC_THREADS}" in \
        *[!0-9:]* | 0:* | *:0) \
            echo 'MAX_JOBS and NVCC_THREADS must be positive integers' >&2; \
            exit 2 ;; \
    esac && \
    compile_jobs=$((MAX_JOBS / NVCC_THREADS)) && \
    if [ "${compile_jobs}" -lt 1 ]; then compile_jobs=1; fi && \
    printf 'Building with %s outer compile units and %s NVCC threads per unit\n' \
        "${compile_jobs}" "${NVCC_THREADS}" && \
    cmake -S /workspace -B /build -G Ninja \
        -U MACHETE_GEN_SCRIPT_HASH \
        -U MARLIN_GEN_SCRIPT_HASH_AND_ARCH \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        -DCMAKE_JOB_POOL_COMPILE:STRING=compile \
        -DCMAKE_JOB_POOLS:STRING="compile=${compile_jobs}" \
        -DFETCHCONTENT_BASE_DIR=/workspace/.deps \
        -DNVCC_THREADS="${NVCC_THREADS}" \
        -DVLLM_PYTHON_EXECUTABLE=/opt/venv/bin/python3 \
        -DVLLM_STABLE_LIBTORCH_ONLY=ON \
        -DVLLM_TARGET_DEVICE=cuda && \
    cmake --build /build --target _C_stable_libtorch \
        --parallel "${compile_jobs}" && \
    rm -rf /out && \
    cmake --install /build --prefix /out \
        --component _C_stable_libtorch && \
    case "${TARGETARCH}" in \
        amd64) vllm_build_image="${VLLM_BUILD_BASE_IMAGE_AMD64}" ;; \
        arm64) vllm_build_image="${VLLM_BUILD_BASE_IMAGE_ARM64}" ;; \
        *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 2 ;; \
    esac && \
    VLLM_SOURCE_COMMIT="${VLLM_COMMIT}" \
    VLLM_BUILD_IMAGE="${vllm_build_image}" \
    VLLM_BUILD_TARGETARCH="${TARGETARCH}" \
    VLLM_BUILD_CUDA_VERSION="${CUDA_VERSION}" \
        python3 /tmp/verify_native_build.py \
            --source-root /workspace \
            --build-requirements /workspace/requirements/build/cuda.txt \
            --native /out/vllm/_C_stable_libtorch.abi3.so \
            --output-dir /out


# ---------------------------------------------------------------------------
# Build SageAttention independently, keeping the vLLM native stage cache intact.
# ---------------------------------------------------------------------------
FROM vllm-build-base AS engine-build-deps
ARG CUDA_VERSION
ARG PYTORCH_CUDA_INDEX_BASE_URL
WORKDIR /workspace
COPY --from=vllm-source /src/vllm/requirements/build/cuda.txt \
     requirements/build/cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 \
        -r requirements/build/cuda.txt \
        --extra-index-url \
        "${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(printf '%s' "${CUDA_VERSION}" \
            | cut -d. -f1,2 | tr -d '.')"

FROM source-base AS sageattention-source
ARG SAGEATTENTION_REPOSITORY
ARG SAGEATTENTION_COMMIT
ARG SAGEATTENTION_PATCH_SHA256
WORKDIR /src/sageattention
COPY patches/sageattention-blackwell-fixes-and-gpu-less-build.patch \
     /tmp/sageattention.patch
# GitHub intermittently refuses anonymous fetches (HTTP 401); retry.
RUN printf '%s  %s\n' "${SAGEATTENTION_PATCH_SHA256}" /tmp/sageattention.patch \
        | sha256sum --check --strict - && \
    git init . && git remote add origin "${SAGEATTENTION_REPOSITORY}" && \
    for attempt in 1 2 3 4 5; do \
        git fetch --force --no-tags --depth=1 origin \
            "${SAGEATTENTION_COMMIT}" && break; \
        test "$attempt" -lt 5 || exit 1; \
        sleep $((attempt * 5)); \
    done && \
    test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "${SAGEATTENTION_COMMIT}" && \
    git checkout --detach FETCH_HEAD && \
    git apply --check /tmp/sageattention.patch && \
    git apply /tmp/sageattention.patch

FROM engine-build-deps AS sageattention-wheel
ARG SAGEATTENTION_CUDA_ARCH_LIST
ARG MAX_JOBS
ARG NVCC_THREADS
COPY --from=sageattention-source /src/sageattention /src/sageattention
WORKDIR /src/sageattention
RUN --mount=type=cache,target=/opt/uv/cache \
    cuda_include="$(python3 -c 'import importlib.metadata as m; print(next(d.locate_file(f).parent for d in m.distributions() for f in (d.files or ()) if str(f).endswith("/cusparse.h")))')" && \
    compile_jobs=$((MAX_JOBS / NVCC_THREADS)) && \
    if [ "${compile_jobs}" -lt 1 ]; then compile_jobs=1; fi && \
    CPATH="${cuda_include}${CPATH:+:${CPATH}}" \
    LIBRARY_PATH="/usr/local/cuda/lib64/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}" \
    TORCH_CUDA_ARCH_LIST="${SAGEATTENTION_CUDA_ARCH_LIST}" \
    EXT_PARALLEL=1 MAX_JOBS="${compile_jobs}" \
    NVCC_APPEND_FLAGS="--threads ${NVCC_THREADS}" \
        python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir /sage-wheel .

FROM engine-build-deps AS sageattn3-wheel
ARG SAGEATTN3_CUDA_ARCH_LIST
ARG CUTLASS_COMMIT
ARG CUTLASS_ARCHIVE_SHA256
ARG MAX_JOBS
ARG NVCC_THREADS
COPY --from=sageattention-source /src/sageattention /src/sageattention
WORKDIR /src/sageattention/sageattention3_blackwell
RUN curl --fail --location --retry 5 --retry-delay 2 \
        "https://codeload.github.com/NVIDIA/cutlass/tar.gz/${CUTLASS_COMMIT}" \
        --output /tmp/cutlass.tar.gz && \
    printf '%s  %s\n' "${CUTLASS_ARCHIVE_SHA256}" /tmp/cutlass.tar.gz \
        | sha256sum --check --strict - && \
    mkdir -p csrc/cutlass && \
    tar -xzf /tmp/cutlass.tar.gz --strip-components=1 -C csrc/cutlass && \
    rm /tmp/cutlass.tar.gz
RUN --mount=type=cache,target=/opt/uv/cache \
    cuda_include="$(python3 -c 'import importlib.metadata as m; print(next(d.locate_file(f).parent for d in m.distributions() for f in (d.files or ()) if str(f).endswith("/cusparse.h")))')" && \
    compile_jobs=$((MAX_JOBS / NVCC_THREADS)) && \
    if [ "${compile_jobs}" -lt 1 ]; then compile_jobs=1; fi && \
    CPATH="${cuda_include}${CPATH:+:${CPATH}}" \
    LIBRARY_PATH="/usr/local/cuda/lib64/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}" \
    TORCH_CUDA_ARCH_LIST="${SAGEATTN3_CUDA_ARCH_LIST}" \
    MAX_JOBS="${compile_jobs}" NVCC_APPEND_FLAGS="--threads ${NVCC_THREADS}" \
        python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir /sage3-wheel .

FROM scratch AS sageattention-wheel-export
COPY --from=sageattention-wheel /sage-wheel/ /
COPY --from=sageattn3-wheel /sage3-wheel/ /


# ---------------------------------------------------------------------------
# The verified source is a detached commit. Supply its PEP 440 version to
# setuptools-scm when building the wheel.
# ---------------------------------------------------------------------------
FROM source-base AS vllm-omni-wheel
ARG VLLM_OMNI_VERSION
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    VLLM_OMNI_TARGET_DEVICE=cuda \
    VLLM_OMNI_VERSION_OVERRIDE=${VLLM_OMNI_VERSION} \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_OMNI=${VLLM_OMNI_VERSION}
COPY --from=vllm-omni-source /src/vllm-omni /src/vllm-omni
WORKDIR /src/vllm-omni
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip wheel --no-deps --wheel-dir /out . && \
    python3 -c 'from email.parser import Parser; from pathlib import Path; import os, zipfile; wheels=list(Path("/out").glob("*.whl")); assert len(wheels)==1, wheels; z=zipfile.ZipFile(wheels[0]); metadata=next(n for n in z.namelist() if n.endswith(".dist-info/METADATA")); parsed=Parser().parsestr(z.read(metadata).decode()); expected=os.environ["VLLM_OMNI_VERSION_OVERRIDE"]; assert parsed["Name"]=="vllm-omni", parsed["Name"]; assert parsed["Version"]==expected, (parsed["Version"], expected)'


# ---------------------------------------------------------------------------
# Build the media payloads that the serving image installs: a minimal FFmpeg 9
# CLI and source-built PyAV, OpenCV, and PyNvVideoCodec wheels. Only the media
# pins and Dynamo are inputs, so vLLM and vLLM-Omni pin bumps reuse the cache.
#
# The CLI does one job: raw RGB24 frames on stdin to libvpx-vp9 in an MP4
# response. It is statically linked to libav* so its component surface does
# not grow with the shared FFmpeg that the wheels bundle.
# ---------------------------------------------------------------------------
FROM source-base AS ffmpeg-cli
ARG FFMPEG_VERSION
ARG FFMPEG_SHA256

# apt's default three retries back off for only ~8 s; eight ride out ~2 min
# of Ubuntu archive errors. Every media apt fetch does this.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get -o Acquire::Retries=8 update && \
    apt-get -o Acquire::Retries=8 -y install \
    build-essential \
    ca-certificates \
    curl \
    pkg-config \
    xz-utils \
    yasm \
    nasm \
    libvpx-dev

WORKDIR /ffmpeg_sources
RUN --mount=type=bind,source=media/scripts/build_ffmpeg_cli.sh,target=/tmp/build_ffmpeg_cli.sh,readonly \
    sh /tmp/build_ffmpeg_cli.sh

# The wheels are built against one narrowly configured shared FFmpeg and carry
# private copies of it; /opt/ffmpeg never leaves this stage. H.264 and HEVC
# remain descriptor/demux-only and are decoded through NVDEC. Only the
# product-approved open software decoders are registered.
FROM source-base AS media-wheels
# PEP 668: the base marks the system Python externally managed; this build
# manages it deliberately in this build stage only.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    UV_BREAK_SYSTEM_PACKAGES=1
ARG FFMPEG_VERSION
ARG FFMPEG_SHA256
ARG DAV1D_VERSION
ARG DAV1D_SHA256
ARG OPENCV_VERSION
ARG OPENCV_PYTHON_TAG
ARG OPENCV_PYTHON_SHA
ARG OPENCV_SHA
ARG OPENCV_FFMPEG9_PATCH_SHA256
ARG OPENCV_NO_MJPEG_PATCH_SHA256
ARG PYAV_VERSION
ARG PYAV_SHA
ARG PYAV_CODEC_NAME_PATCH_SHA256
ARG PYNVVIDEOCODEC_VERSION
ARG PYNVVIDEOCODEC_SHA256
ARG DLPACK_V08_SHA256
ARG MEDIA_LOCAL_VERSION
ARG MAX_JOBS
ENV BUILD_JOBS=${MAX_JOBS}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get -o Acquire::Retries=8 update && \
    apt-get -o Acquire::Retries=8 install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        meson \
        ninja-build \
        git \
        nasm \
        patchelf \
        yasm \
        pkg-config \
        unzip \
        xz-utils \
        zlib1g-dev \
        libnuma-dev \
        libpython3-dev \
        python3-dev \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

# PyAV links all seven libav libraries, even though C3 only needs demuxing,
# software video decode, and pixel conversion. --disable-everything keeps those
# libraries linkable while the registry contains exactly four demuxers, three
# software decoders, two NVDEC handoff bitstream filters, and the file protocol.
# FFmpeg 9's native AV1 entry is a hardware-acceleration facade, not a software
# implementation, so the approved AV1 CPU path is the pinned BSD-licensed dav1d
# decoder statically linked into libavcodec.
RUN --mount=type=bind,source=media/scripts/build_ffmpeg_shared.sh,target=/tmp/build_ffmpeg_shared.sh,readonly \
    sh /tmp/build_ffmpeg_shared.sh

RUN --mount=type=bind,source=media/scripts/verify_ffmpeg_components.py,target=/tmp/verify_ffmpeg_components.py,readonly \
    python3 /tmp/verify_ffmpeg_components.py

RUN --mount=type=bind,source=media/scripts/finalize_ffmpeg_shared.sh,target=/tmp/finalize_ffmpeg_shared.sh,readonly \
    sh /tmp/finalize_ffmpeg_shared.sh

ENV PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig
ENV LD_LIBRARY_PATH=/opt/ffmpeg/lib
ENV CMAKE_ARGS="-DWITH_FFMPEG=ON -DOPENCV_FFMPEG_USE_FIND_PACKAGE=OFF -DVIDEOIO_ENABLE_OPENCV_MJPEG=OFF"
# Force CMake/scikit-build to use Unix Makefiles instead of Ninja.
# Ninja's pip-installed binary (/usr/local/bin/ninja, shipped with the
# `cmake` Python wheel) segfaults under qemu-user during arm64 cross-builds
# — even on trivial commands like `ninja --version`. Make is older, simpler,
# and qemu emulates it reliably.
ENV CMAKE_GENERATOR="Unix Makefiles"

# Build the opencv-python-headless wheel from source against /opt/ffmpeg.
# Then run auditwheel to bundle the FFmpeg .so files into the wheel so the
# final image only needs to pip-install one self-contained artifact.
# --ignore-installed: the noble base carries apt-managed wheel/setuptools
# without pip RECORD files, and pip 24+ hard-fails uninstalling those
# (uninstall-no-record-file). Overwrite in place instead; this is a
# build-stage-only toolchain that never ships.
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install --index-url https://pypi.org/simple --no-cache-dir \
        --ignore-installed \
        "auditwheel==6.4.2" \
        "Cython==3.1.3" \
        "numpy==2.0.2" \
        "packaging==25.0" \
        "pip==25.2" \
        "scikit-build==0.18.1" \
        "setuptools==80.9.0" \
        "wheel==0.45.1"

# Belt-and-suspenders for the ninja segfault under qemu-user (see CMAKE_GENERATOR
# comment above). Some scikit-build versions hardcode `-G Ninja` if a ninja
# binary is on PATH, regardless of the CMAKE_GENERATOR env var. Deleting the
# ninja binaries (both the pip-installed one bundled with `cmake` wheel and
# the apt-installed /usr/bin/ninja from ninja-build) forces scikit-build's
# fallback path, which is Unix Makefiles.
RUN rm -f /usr/local/bin/ninja /usr/bin/ninja /usr/local/bin/ninja-build

# OpenCV 4.14.0 predates FFmpeg 9's final AVCodec API removals. The packaging
# helper applies the exact upstream compatibility commits and removes OpenCV's
# independent built-in MJPEG implementation.
RUN --mount=type=bind,source=media/scripts/build_opencv_wheel.sh,target=/tmp/build_opencv_wheel.sh,readonly \
    --mount=type=bind,source=media/patches,target=/tmp/media-patches,readonly \
    --mount=type=cache,target=/root/.cache/pip \
    sh /tmp/build_opencv_wheel.sh prepare

ENV ENABLE_HEADLESS=1
ENV ENABLE_CONTRIB=0
ENV OPENCV_PYTHON_SKIP_GIT_COMMANDS=1
ENV OPENCV_PYTHON_LOCAL_VERSION=${MEDIA_LOCAL_VERSION}

RUN --mount=type=bind,source=media/scripts/build_opencv_wheel.sh,target=/tmp/build_opencv_wheel.sh,readonly \
    --mount=type=cache,target=/root/.cache/pip \
    sh /tmp/build_opencv_wheel.sh build

RUN --mount=type=bind,source=media/scripts/build_opencv_wheel.sh,target=/tmp/build_opencv_wheel.sh,readonly \
    sh /tmp/build_opencv_wheel.sh repair

# ----------------------------------------------------------------------------
# PyAV — built from source against /opt/ffmpeg
# ----------------------------------------------------------------------------
# PyAV's binary wheels still carry FFmpeg 8.1.2. Build the FFmpeg-9-supported
# 18.1.0 release from its immutable commit and add a descriptor-backed stream
# property so H.264/HEVC can be identified when their decoder is absent.
RUN --mount=type=bind,source=media/scripts/build_pyav_wheel.sh,target=/tmp/build_pyav_wheel.sh,readonly \
    --mount=type=bind,source=media/patches,target=/tmp/media-patches,readonly \
    --mount=type=cache,target=/root/.cache/pip \
    sh /tmp/build_pyav_wheel.sh prepare

RUN --mount=type=bind,source=media/scripts/build_pyav_wheel.sh,target=/tmp/build_pyav_wheel.sh,readonly \
    --mount=type=cache,target=/root/.cache/pip \
    sh /tmp/build_pyav_wheel.sh build

RUN --mount=type=bind,source=media/scripts/build_pyav_wheel.sh,target=/tmp/build_pyav_wheel.sh,readonly \
    sh /tmp/build_pyav_wheel.sh repair

# PyNvVideoCodec's binary distribution embeds its own FFmpeg 8 source and ABI.
# Build NVIDIA's 2.2.0 source against /opt/ffmpeg, remove the bundled source
# tree before packaging, and cover every GPU architecture declared by C3.
RUN --mount=type=bind,source=media/scripts/build_pynvvideocodec_wheel.sh,target=/tmp/build_pynvvideocodec_wheel.sh,readonly \
    sh /tmp/build_pynvvideocodec_wheel.sh prepare

RUN --mount=type=bind,source=media/scripts/build_pynvvideocodec_wheel.sh,target=/tmp/build_pynvvideocodec_wheel.sh,readonly \
    sh /tmp/build_pynvvideocodec_wheel.sh build

# Reject the exact upstream packaging failure modes before the wheels can enter
# the runtime: stale FFmpeg source archives, ABI 62/60 libraries, or unmarked
# distribution versions.
RUN --mount=type=bind,source=media/scripts/verify_media_wheels.py,target=/tmp/verify_media_wheels.py,readonly \
    python3 /tmp/verify_media_wheels.py

# PyNvVideoCodec links this encode library at import time even for decode-only
# use. Build the tiny fallback in the wheel stage so no compiler packages enter
# the runtime image. A mounted real driver library takes precedence at runtime.
RUN --mount=type=bind,source=media/src/nvenc_stub.c,target=/tmp/nvenc_stub.c,readonly \
    gcc -shared -o /wheels/libnvidia-encode.so.1 /tmp/nvenc_stub.c


# ---------------------------------------------------------------------------
# Runtime image: overlay the patched vLLM artifacts and replace the stock Omni
# package with the pinned Cosmos wheel. No local vLLM-Omni patch stack is applied.
# ---------------------------------------------------------------------------
FROM ${DYNAMO_BASE_IMAGE} AS cosmos3-engine-base
ARG SAGEATTENTION_REPOSITORY
ARG SAGEATTN3_VERSION
ARG SAGEATTN3_CUDA_ARCH_LIST
ARG CUTLASS_COMMIT
ARG SAGEATTENTION_VERSION
ARG SAGEATTENTION_COMMIT
ARG SAGEATTENTION_PATCH_SHA256
ARG SAGEATTENTION_CUDA_ARCH_LIST
ARG DYNAMO_BASE_IMAGE
ARG VLLM_TAG
ARG VLLM_COMMIT
ARG VLLM_OMNI_COMMIT
ARG VLLM_OMNI_VERSION
ARG DIFFUSERS_VERSION
ARG TRANSFORMERS_VERSION
ARG DFLASH_PATCH_SHA256
ARG DFLASH_DISCARDED_REQUEST_PATCH_SHA256
ARG DFLASH_BACKUP_PATCH_SHA256
ARG STABLE_LIBTORCH_ONLY_PATCH_SHA256
ARG EVS_MROPE_PATCH_SHA256
ARG MMAP_READONLY_PATCH_SHA256
ARG ENGINE_BASE_VERSION
USER root
# This stage starts from Dynamo again; persist the APT policy for serving.
COPY apt.conf /etc/apt/apt.conf.d/50cosmos3
RUN test "$(python3 -c 'import importlib.metadata as m; print(m.version("vllm"))')" \
        = "${VLLM_TAG#v}" && \
    test "${VLLM_BUILD_COMMIT:-}" = "${VLLM_COMMIT}" && \
    test "$(python3 -c 'import importlib.metadata as m; print(m.version("transformers"))')" \
        = "${TRANSFORMERS_VERSION}"
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    COSMOS3_ENGINE_BASE_VERSION=${ENGINE_BASE_VERSION} \
    COSMOS3_ENGINE_BASE_DYNAMO_IMAGE=${DYNAMO_BASE_IMAGE} \
    COSMOS3_ENGINE_BASE_VLLM_TAG=${VLLM_TAG} \
    COSMOS3_ENGINE_BASE_VLLM_COMMIT=${VLLM_COMMIT} \
    COSMOS3_ENGINE_BASE_VLLM_OMNI_COMMIT=${VLLM_OMNI_COMMIT} \
    COSMOS3_ENGINE_BASE_VLLM_OMNI_VERSION=${VLLM_OMNI_VERSION} \
    VLLM_BUILD_COMMIT=${VLLM_COMMIT} \
    VLLM_IMAGE_TAG=cosmos3-engine-base:${ENGINE_BASE_VERSION}

COPY --from=vllm-native /out/ /opt/cosmos3-engine-base/
COPY --from=vllm-source /src/vllm/vllm/multimodal/video_prune/evs.py \
     /opt/cosmos3-engine-base/python/vllm/multimodal/video_prune/evs.py
COPY --from=vllm-source /src/vllm/vllm/v1/worker/gpu/model_states/mm_pruning.py \
     /opt/cosmos3-engine-base/python/vllm/v1/worker/gpu/model_states/mm_pruning.py
COPY --from=vllm-source /src/vllm/vllm/model_executor/model_loader/weight_utils.py \
     /opt/cosmos3-engine-base/python/vllm/model_executor/model_loader/weight_utils.py
COPY --from=vllm-source /src/vllm/vllm/v1/spec_decode/dflash.py \
     /opt/cosmos3-engine-base/python/vllm/v1/spec_decode/dflash.py
COPY --from=vllm-source /src/vllm/vllm/v1/spec_decode/llm_base_proposer.py \
     /opt/cosmos3-engine-base/python/vllm/v1/spec_decode/llm_base_proposer.py
COPY --from=vllm-source /src/vllm/vllm/v1/spec_decode/utils.py \
     /opt/cosmos3-engine-base/python/vllm/v1/spec_decode/utils.py
COPY --from=vllm-omni-wheel /out/ /opt/cosmos3-engine-base/omni-wheel/
COPY --from=sageattention-wheel /sage-wheel/ /opt/cosmos3-engine-base/sage-wheel/
COPY --from=sageattn3-wheel /sage3-wheel/ /opt/cosmos3-engine-base/sage3-wheel/
COPY patches/dflash-qwen3vl-mrope-runtime-rmsnorm-rounding.patch \
     patches/dflash-discarded-request-kv.patch \
     patches/dflash-partial-prefill-backup.patch \
     patches/stable-libtorch-only.patch \
     patches/evs-mrope-chunk-boundary.patch \
     patches/mmap-readonly-cosmos3.patch \
     /usr/share/cosmos3-engine-base/patches/
COPY scripts/install_engine.py scripts/verify_image.py \
     scripts/verify_python_dependencies.py \
     /usr/share/cosmos3-engine-base/

# The pinned Dynamo image intentionally uninstalls several media distributions
# after building vLLM, so a global pip check is already red before this overlay.
# It still ships opencv-python-headless, which would share the cv2 namespace with
# vLLM-Omni's guardrail opencv-python, so remove it before the baseline snapshot.
# Preserve that exact baseline and the base's Torch/NCCL pair, reject new global
# defects, and require the Omni closure under the base's explicit uv override.
# FA4 b33 works with FFI 0.1.11; newer FFI breaks the pinned TileLang runtime.
# fa3-fwd is Omni's Hopper dense FlashAttention; the 0.28 Dynamo base shipped it.
RUN test "${UV_OVERRIDE:-}" = "/etc/uv-overrides.txt" && \
    printf '\napache-tvm-ffi==0.1.11\n' >> /etc/uv-overrides.txt && \
    uv pip uninstall --system vllm-omni opencv-python-headless && \
    python3 /usr/share/cosmos3-engine-base/verify_python_dependencies.py \
        snapshot \
        --overrides /etc/uv-overrides.txt \
        --preserve torch \
        --preserve nvidia-nccl-cu13 \
        --preserve apache-tvm-ffi \
        --output /tmp/cosmos3-dependency-baseline.json && \
    VLLM_OMNI_TARGET_DEVICE=cuda \
        uv pip install --system --no-cache \
            --overrides /etc/uv-overrides.txt \
            "diffusers==${DIFFUSERS_VERSION}" \
            "flash-attn-4==4.0.0b33" \
            "fa3-fwd==0.0.3" \
            "vllm-omni[fa4]==${VLLM_OMNI_VERSION}" \
            /opt/cosmos3-engine-base/sage-wheel/*.whl \
            /opt/cosmos3-engine-base/sage3-wheel/*.whl \
            /opt/cosmos3-engine-base/omni-wheel/*.whl && \
    python3 /usr/share/cosmos3-engine-base/verify_python_dependencies.py \
        verify \
        --baseline /tmp/cosmos3-dependency-baseline.json \
        --root "vllm-omni[fa4]==${VLLM_OMNI_VERSION}" \
        --overrides /etc/uv-overrides.txt \
        --require-absent opencv-python-headless \
        --require-absent torchcodec \
        --output \
            /usr/share/cosmos3-engine-base/dependency-verification.json && \
    test "$(python3 -c 'import importlib.metadata as m; print(m.version("diffusers"))')" \
        = "${DIFFUSERS_VERSION}" && \
    test "$(python3 -c 'import importlib.metadata as m; print(m.version("transformers"))')" \
        = "${TRANSFORMERS_VERSION}" && \
    DYNAMO_BASE_IMAGE="${DYNAMO_BASE_IMAGE}" \
    VLLM_TAG="${VLLM_TAG}" \
    VLLM_COMMIT="${VLLM_COMMIT}" \
    VLLM_OMNI_COMMIT="${VLLM_OMNI_COMMIT}" \
    VLLM_OMNI_VERSION="${VLLM_OMNI_VERSION}" \
    DIFFUSERS_VERSION="${DIFFUSERS_VERSION}" \
    TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION}" \
    SAGEATTENTION_REPOSITORY="${SAGEATTENTION_REPOSITORY}" \
    SAGEATTN3_VERSION="${SAGEATTN3_VERSION}" \
    SAGEATTN3_CUDA_ARCH_LIST="${SAGEATTN3_CUDA_ARCH_LIST}" \
    CUTLASS_COMMIT="${CUTLASS_COMMIT}" \
    SAGEATTENTION_VERSION="${SAGEATTENTION_VERSION}" \
    SAGEATTENTION_COMMIT="${SAGEATTENTION_COMMIT}" \
    SAGEATTENTION_PATCH_SHA256="${SAGEATTENTION_PATCH_SHA256}" \
    SAGEATTENTION_CUDA_ARCH_LIST="${SAGEATTENTION_CUDA_ARCH_LIST}" \
    DFLASH_PATCH_SHA256="${DFLASH_PATCH_SHA256}" \
    DFLASH_DISCARDED_REQUEST_PATCH_SHA256="${DFLASH_DISCARDED_REQUEST_PATCH_SHA256}" \
    DFLASH_BACKUP_PATCH_SHA256="${DFLASH_BACKUP_PATCH_SHA256}" \
    STABLE_LIBTORCH_ONLY_PATCH_SHA256="${STABLE_LIBTORCH_ONLY_PATCH_SHA256}" \
    EVS_MROPE_PATCH_SHA256="${EVS_MROPE_PATCH_SHA256}" \
    MMAP_READONLY_PATCH_SHA256="${MMAP_READONLY_PATCH_SHA256}" \
    ENGINE_BASE_VERSION="${ENGINE_BASE_VERSION}" \
        python3 /usr/share/cosmos3-engine-base/install_engine.py \
            --staging-root /opt/cosmos3-engine-base \
            --omni-wheel /opt/cosmos3-engine-base/omni-wheel/*.whl \
            --sageattention-wheel /opt/cosmos3-engine-base/sage-wheel/*.whl \
            --sageattn3-wheel /opt/cosmos3-engine-base/sage3-wheel/*.whl \
            --dependency-report \
                /usr/share/cosmos3-engine-base/dependency-verification.json \
            --manifest /usr/share/cosmos3-engine-base/provenance.json && \
    driver_stub="$(find -H /usr/local/cuda \
        -path '*/lib/stubs/libcuda.so' -print -quit)" && \
    test -n "${driver_stub}" && \
    mkdir -p /tmp/cosmos3-libcuda && \
    ln -s "${driver_stub}" /tmp/cosmos3-libcuda/libcuda.so.1 && \
    LD_LIBRARY_PATH="/tmp/cosmos3-libcuda:${LD_LIBRARY_PATH:-}" \
        python3 /usr/share/cosmos3-engine-base/verify_image.py --load-native && \
    rm -rf /tmp/cosmos3-libcuda /tmp/cosmos3-dependency-baseline.json \
        /tmp/torchinductor_root \
        /opt/cosmos3-engine-base

# Staged for the serving build only: off PATH and the loader path, so the
# engine runtime is unchanged. The serving build installs both and removes
# /opt/cosmos3-media before its scratch-flattened export.
COPY --from=ffmpeg-cli /staged/ /opt/cosmos3-media/cli/
COPY --from=media-wheels /wheels/ /opt/cosmos3-media/wheels/

LABEL org.opencontainers.image.title="Cosmos3 engine base" \
      org.opencontainers.image.description="Dynamo vLLM runtime with Cosmos3 DFlash and vLLM-Omni from the Cosmos branch" \
      org.opencontainers.image.version="${ENGINE_BASE_VERSION}" \
      ai.nvidia.cosmos3.engine-base.version="${ENGINE_BASE_VERSION}" \
      ai.nvidia.cosmos3.engine-base.dynamo.image="${DYNAMO_BASE_IMAGE}" \
      ai.nvidia.cosmos3.engine-base.vllm.tag="${VLLM_TAG}" \
      ai.nvidia.cosmos3.engine-base.vllm.commit="${VLLM_COMMIT}" \
      ai.nvidia.cosmos3.engine-base.vllm-omni.commit="${VLLM_OMNI_COMMIT}" \
      ai.nvidia.cosmos3.engine-base.vllm-omni.version="${VLLM_OMNI_VERSION}"

ENTRYPOINT []
