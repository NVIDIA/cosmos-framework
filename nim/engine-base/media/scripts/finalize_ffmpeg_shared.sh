#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Stage licenses/provenance and make the shared FFmpeg build visible to later
# wheel-build steps.
set -eux

: "${FFMPEG_VERSION:?FFMPEG_VERSION is required}"
: "${FFMPEG_SHA256:?FFMPEG_SHA256 is required}"
: "${DAV1D_VERSION:?DAV1D_VERSION is required}"
: "${DAV1D_SHA256:?DAV1D_SHA256 is required}"

cd /build/ffmpeg-src
mkdir -p /wheels/licenses/ffmpeg
cp LICENSE.md COPYING.LGPLv2.1 COPYING.LGPLv3 /wheels/licenses/ffmpeg/
printf '%s\n' \
    "FFmpeg version: ${FFMPEG_VERSION}" \
    "Source: https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" \
    "SHA256: ${FFMPEG_SHA256}" \
    "Demuxers: mov, matroska, flv, avi" \
    "Software decoders: libdav1d (AV1), vp8, vp9" \
    "Software encoders: none" \
    "H.264/HEVC: demux and NVDEC handoff only" \
    "GPL enabled: no" \
    "nonfree enabled: no" \
    "version3 enabled: no" \
    > /wheels/licenses/ffmpeg/SHARED-BUILD-PROVENANCE.txt

mkdir -p /wheels/licenses/dav1d
cp /build/dav1d-src/COPYING /wheels/licenses/dav1d/
printf '%s\n' \
    "dav1d version: ${DAV1D_VERSION}" \
    "Source: https://downloads.videolan.org/pub/videolan/dav1d/${DAV1D_VERSION}/dav1d-${DAV1D_VERSION}.tar.xz" \
    "SHA256: ${DAV1D_SHA256}" \
    "License: BSD-2-Clause" \
    "Linkage: static PIC archive incorporated into shared libavcodec" \
    > /wheels/licenses/dav1d/PROVENANCE.txt

echo "/opt/ffmpeg/lib" > /etc/ld.so.conf.d/ffmpeg-builder.conf
ldconfig
grep -a -q "FFmpeg version ${FFMPEG_VERSION}" /opt/ffmpeg/lib/libavcodec.so
