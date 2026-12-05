#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Build the standalone C3 raw-RGB to VP9/MP4 encoder with an exact FFmpeg
# registry. Build dependencies and version pins remain visible in the
# Dockerfile stage that invokes this script.
set -eux

: "${FFMPEG_VERSION:?FFMPEG_VERSION is required}"
: "${FFMPEG_SHA256:?FFMPEG_SHA256 is required}"

cd /ffmpeg_sources
# --retry-all-errors also retries connection resets, which --retry alone treats as fatal.
curl -fL --retry 5 --retry-delay 2 --retry-all-errors \
    -o "ffmpeg-${FFMPEG_VERSION}.tar.xz" \
    "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"
echo "${FFMPEG_SHA256}  ffmpeg-${FFMPEG_VERSION}.tar.xz" | sha256sum -c -
mkdir -p ffmpeg-src /staged/usr/local/bin /staged/usr/local/share/ffmpeg
tar -xJf "ffmpeg-${FFMPEG_VERSION}.tar.xz" \
    --strip-components=1 -C ffmpeg-src
cd ffmpeg-src
# FFmpeg 9 resolves its stdin alias ("-i -") through fd:, which is the exact
# command emitted by imageio-ffmpeg. The older pipe: protocol does not satisfy
# that alias and is not otherwise needed by this CLI.
./configure \
    --prefix=/opt/ffmpeg-cli \
    --bindir=/staged/usr/local/bin \
    --disable-shared \
    --enable-static \
    --disable-autodetect \
    --disable-debug \
    --disable-doc \
    --disable-network \
    --disable-everything \
    --enable-ffmpeg \
    --disable-ffplay \
    --disable-ffprobe \
    --enable-protocol=fd,file \
    --enable-demuxer=rawvideo \
    --enable-decoder=rawvideo \
    --enable-encoder=libvpx_vp9 \
    --enable-muxer=mp4 \
    --enable-filter=format,scale \
    --enable-libvpx

actual_components="$(sed -nE \
    's/^#define (CONFIG_[A-Z0-9_]+_(BSF|DECODER|ENCODER|HWACCEL|PARSER|DEMUXER|MUXER|PROTOCOL|FILTER|INDEV|OUTDEV)) 1$/\1/p' \
    config_components.h | LC_ALL=C sort)"
expected_components="$(printf '%s\n' \
    CONFIG_AAC_ADTSTOASC_BSF \
    CONFIG_AC3_PARSER \
    CONFIG_AFORMAT_FILTER \
    CONFIG_ANULL_FILTER \
    CONFIG_ATRIM_FILTER \
    CONFIG_CROP_FILTER \
    CONFIG_FD_PROTOCOL \
    CONFIG_FILE_PROTOCOL \
    CONFIG_FORMAT_FILTER \
    CONFIG_HFLIP_FILTER \
    CONFIG_LIBVPX_VP9_ENCODER \
    CONFIG_MOV_MUXER \
    CONFIG_MP4_MUXER \
    CONFIG_NULL_FILTER \
    CONFIG_RAWVIDEO_DECODER \
    CONFIG_RAWVIDEO_DEMUXER \
    CONFIG_ROTATE_FILTER \
    CONFIG_SCALE_FILTER \
    CONFIG_TRANSPOSE_FILTER \
    CONFIG_TRIM_FILTER \
    CONFIG_VFLIP_FILTER \
    CONFIG_VP9_SUPERFRAME_BSF | LC_ALL=C sort)"
if [ "$actual_components" != "$expected_components" ]; then
    printf 'Unexpected FFmpeg CLI component inventory.\nExpected:\n%s\nActual:\n%s\n' \
        "$expected_components" "$actual_components" >&2
    exit 1
fi

make -j"$(nproc)"
make install
grep -qx '#define CONFIG_GPL 0' config.h
grep -qx '#define CONFIG_NONFREE 0' config.h
grep -qx '#define CONFIG_VERSION3 0' config.h
cp LICENSE.md COPYING.LGPLv2.1 COPYING.LGPLv3 \
    /staged/usr/local/share/ffmpeg/
printf '%s\n' \
    "FFmpeg version: ${FFMPEG_VERSION}" \
    "Source: https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" \
    "SHA256: ${FFMPEG_SHA256}" \
    "Purpose: raw RGB24 to libvpx-vp9 MP4 command-line encoder" \
    "GPL enabled: no" \
    "nonfree enabled: no" \
    "version3 enabled: no" \
    > /staged/usr/local/share/ffmpeg/CLI-BUILD-PROVENANCE.txt
/staged/usr/local/bin/ffmpeg -hide_banner -version \
    | grep -q "ffmpeg version ${FFMPEG_VERSION}"
test -z "$(find /staged -type f \( -name '*.a' -o -name '*.h' \) -print -quit)"
