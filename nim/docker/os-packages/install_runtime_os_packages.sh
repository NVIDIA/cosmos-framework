#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# --- System packages ---
# Purge base packages the image never uses (they trip Syft license scans):
# build/admin tools, the PackageKit/Launchpad/python3.10 group, and every
# inherited codec library incl. noble's t64 renames and the base's own
# from-source FFmpeg 8 under /usr/local (verify_codec_clean_rootfs enforces
# the result; the audited FFmpeg 9 CLI replaces /usr/local/bin/ffmpeg). Only
# dpkg-known names are passed to apt; no autoremove (dpkg cannot see natively
# loaded Python deps). libvpx stays: the VP9 CLI's one external codec.
# sudo's pre-removal script needs SUDO_FORCE_REMOVE=yes (no root password).
# python3-jwt 2.7.0 and python3-oauthlib are orphans of the Launchpad group;
# the image imports PyJWT from the upgraded pip copy.
# GnuPG, OpenSSL, APT, and Brotli move to security-update floors instead of a
# broad apt upgrade so CUDA and base runtime contracts do not shift implicitly.
set -eux

# Packages come from the live Ubuntu archive. BuildKit reuses this layer until
# the engine base or this script changes, so raise a floor below to pull a new
# security update. apt's default three retries back off for only ~8 s; every
# fetching apt-get below retries eight times (~2 min) instead.
# Git is needed by the later pinned Cosmos Framework checkout.
apt-get -o Acquire::Retries=8 update
apt-get -o Acquire::Retries=8 install -y --no-install-recommends git
excluded_packages="\
    software-properties-common packagekit \
    gir1.2-packagekitglib-1.0 iso-codes \
    libappstream4 libdw1 libgstreamer1.0-0 libip4tc2 \
    libpackagekit-glib2-18 libpython3.10-minimal libpython3.10-stdlib \
    libxmlb2 python-apt-common python3-apt python3-launchpadlib \
    python3-lazr.restfulclient python3-lazr.uri \
    python3-software-properties python3-wadllib \
    python3.10 python3.10-minimal"
inherited_codec_packages="\
    libaom3 libcodec2-1.0 libdav1d5 libde265-0 libflac8 libgme0 \
    libgsm1 libmp3lame0 libmpg123-0 libopenmpt0 libopus0 libshine3 \
    libsndfile1 libspeex1 libtheora0 libtwolame0 libvorbis0a \
    libvorbisenc2 libvorbisfile3 libx264-163 libx265-199 libxvidcore4 \
    libflac12t64 libmpg123-0t64"
set --
for package in \
    rsync sshpass lshw sudo \
    ffmpeg libavcodec58 libavdevice58 libavfilter7 libavformat58 \
    libavutil56 libpostproc55 libswresample3 libswscale5 \
    libacl1-dev libattr1-dev libext2fs-dev \
    libgmp-dev libgmpxx4ldbl nettle-dev \
    autossh openssh-server openssh-sftp-server \
    libjsoncpp-dev liblz4-dev libyaml-cpp-dev \
    libpopt0 libwrap0 \
    python3-jwt python3-oauthlib \
    $excluded_packages $inherited_codec_packages
do
    if dpkg-query --show "$package" >/dev/null 2>&1; then
        set -- "$@" "$package"
    fi
done
if [ "$#" -gt 0 ]; then
    SUDO_FORCE_REMOVE=yes apt-get remove --purge -y "$@"
fi
rm -rf \
    /usr/local/src/ffmpeg \
    /usr/local/lib/libavcodec* /usr/local/lib/libavdevice* \
    /usr/local/lib/libavfilter* /usr/local/lib/libavformat* \
    /usr/local/lib/libavutil* /usr/local/lib/libpostproc* \
    /usr/local/lib/libswresample* /usr/local/lib/libswscale* \
    /usr/local/lib/pkgconfig/libavcodec* /usr/local/lib/pkgconfig/libavdevice* \
    /usr/local/lib/pkgconfig/libavfilter* /usr/local/lib/pkgconfig/libavformat* \
    /usr/local/lib/pkgconfig/libavutil* /usr/local/lib/pkgconfig/libpostproc* \
    /usr/local/lib/pkgconfig/libswresample* /usr/local/lib/pkgconfig/libswscale* \
    /usr/local/include/libavcodec /usr/local/include/libavdevice \
    /usr/local/include/libavfilter /usr/local/include/libavformat \
    /usr/local/include/libavutil /usr/local/include/libpostproc \
    /usr/local/include/libswresample /usr/local/include/libswscale
. /etc/os-release
case "$VERSION_ID" in
    24.04) ssl_runtime_package=libssl3t64; vpx_runtime_package=libvpx9 ;;
    *) ssl_runtime_package=libssl3; vpx_runtime_package=libvpx7 ;;
esac
apt-get -o Acquire::Retries=8 install -y --no-install-recommends \
    apt libapt-pkg6.0t64 libbrotli1 \
    curl ca-certificates "$vpx_runtime_package" \
    dirmngr gnupg gnupg-l10n gnupg-utils gnupg2 \
    gpg gpg-agent gpg-wks-client gpg-wks-server gpgconf gpgsm gpgv \
    "$ssl_runtime_package" openssl
for package in \
    dirmngr gnupg gnupg-l10n gnupg-utils gnupg2 \
    gpg gpg-agent gpg-wks-client gpg-wks-server gpgconf gpgsm gpgv
do
    installed_version="$(dpkg-query -W -f='${Version}' "$package")"
    dpkg --compare-versions "$installed_version" ge 2.4.4-2ubuntu17.6
done
for package in "$ssl_runtime_package" openssl
do
    installed_version="$(dpkg-query -W -f='${Version}' "$package")"
    dpkg --compare-versions "$installed_version" ge 3.0.13-0ubuntu3.16
done
for package in apt libapt-pkg6.0t64
do
    installed_version="$(dpkg-query -W -f='${Version}' "$package")"
    dpkg --compare-versions "$installed_version" ge 2.8.4ubuntu0.1
done
installed_version="$(dpkg-query -W -f='${Version}' libbrotli1)"
dpkg --compare-versions "$installed_version" ge 1.1.0-2ubuntu0.1
for package in $excluded_packages
do
    if dpkg-query -W -f='${db:Status-Abbrev}' "$package" 2>/dev/null \
        | grep -q '^ii'; then
        echo "Excluded package is still installed: $package" >&2
        exit 1
    fi
done
for package in $inherited_codec_packages
do
    if dpkg-query -W -f='${db:Status-Abbrev}' "$package" 2>/dev/null \
        | grep -q '^ii'; then
        echo "Unexpected inherited codec package remains installed: $package" >&2
        exit 1
    fi
done
# The base ships python3.12 at an older Ubuntu revision; install the PAM, Perl,
# and Python packages (including Triton JIT headers) from the archive so they
# receive its security updates.
apt-get -o Acquire::Retries=8 install -y --no-install-recommends \
    libpam-modules libperl5.38t64 perl \
    libpython3.12t64 libpython3.12-dev libpython3.12-stdlib \
    python3.12 python3.12-dev python3.12-venv
apt-get check
rm -rf /var/lib/apt/lists/*
! command -v sudo
