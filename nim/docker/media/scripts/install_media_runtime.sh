#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Replace every inherited Python media stack with the three source-built
# FFmpeg 9 wheels, install legal provenance, and run the in-image media smoke.
set -eux

wheel_root="${MEDIA_WHEEL_ROOT:-/tmp/reasoner_video_wheels}"
verify_script="${MEDIA_VERIFY_SCRIPT:-/tmp/verify_media_runtime.py}"

pip install --extra-index-url https://pypi.org/simple "cvcuda-cu13==0.16.0"
pip uninstall -y \
    av \
    opencv-contrib-python \
    opencv-contrib-python-headless \
    opencv-python \
    opencv-python-headless \
    PyNvVideoCodec || true

for root in \
    /usr/local/lib/python3.12/dist-packages \
    /usr/local/lib/python3.12/site-packages
do
    rm -rf \
        "$root"/av \
        "$root"/av-*.dist-info \
        "$root"/av.libs \
        "$root"/cv2 \
        "$root"/opencv_python* \
        "$root"/PyNvVideoCodec \
        "$root"/PyNvVideoCodec-*.dist-info \
        "$root"/pynvvideocodec-*.dist-info \
        "$root"/imageio_ffmpeg/binaries/*
done

rm -rf /usr/local/external/ffmpeg /opt/ffmpeg /opt/cosmos3-media
pip install --no-cache-dir --no-deps --force-reinstall "$wheel_root"/*.whl

if [ "$(uname -m)" = aarch64 ]; then
    libdir=/usr/lib/aarch64-linux-gnu
else
    libdir=/usr/lib/x86_64-linux-gnu
fi
install -m 0755 "$wheel_root/libnvidia-encode.so.1" "$libdir/libnvidia-encode.so.1"
mkdir -p /usr/local/share/licenses/ffmpeg /usr/local/share/licenses/dav1d
cp "$wheel_root"/licenses/ffmpeg/* /usr/local/share/licenses/ffmpeg/
cp "$wheel_root"/licenses/dav1d/* /usr/local/share/licenses/dav1d/
ldconfig

cuda_driver_stub="$(find -H /usr/local/cuda \
    -path '*/lib/stubs/libcuda.so' -print -quit)"
test -n "$cuda_driver_stub"
mkdir -p /tmp/pynv-cuda-driver-stub
ln -s "$cuda_driver_stub" /tmp/pynv-cuda-driver-stub/libcuda.so.1
LD_LIBRARY_PATH="/tmp/pynv-cuda-driver-stub:${LD_LIBRARY_PATH:-}" \
    python3 "$verify_script"
rm -rf /tmp/pynv-cuda-driver-stub
