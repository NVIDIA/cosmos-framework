# FFmpeg 9 media packaging

C3 ships two media surfaces:

- a minimal FFmpeg CLI for raw RGB24 on FFmpeg 9's `fd:`-backed stdin alias
  (`-i -`) to libvpx-VP9 MP4 output; and
- source-built OpenCV, PyAV, and PyNvVideoCodec wheels linked to a narrowly
  configured shared FFmpeg 9.0.2 stack.

The engine base builds the CLI and the wheels once per pin and stages them
under `/opt/cosmos3-media`. The scripts in this directory build them. The
serving image installs them and verifies the runtime.

The shared stack demuxes ISO-BMFF (MP4/MOV), Matroska/WebM, FLV, and AVI.
AVI support in wheel revision `r3` enables container probing for both Reasoner
and Generator; H.264/HEVC/MPEG-4 Part 2 still decode only through NVDEC.
VP8/VP9/AV1 retain the approved software path, and other codecs remain rejected.

The engine-base Dockerfile owns the source/version arguments, build
dependencies, and stage boundaries. It bind-mounts individual helpers from
`scripts/` so packaging source never enters an image layer. The media stages
start from Dynamo and depend only on their own pins, so vLLM and vLLM-Omni pin
changes reuse their cached builds.

The patches under `patches/` are applied only to immutable upstream source
revisions. The build runs `git apply --check` before applying each patch and
verifies the source commit first.

- `opencv-4.14-ffmpeg9.patch` is the exact 58-line compatibility delta from
  OpenCV PR [#29533](https://github.com/opencv/opencv/pull/29533), comprising
  commits `700cd32f`, `83ed22ca`, and `c0166c61`, rebased onto OpenCV 4.14.0
  commit `0654a42e19215ef25b1d367d822f3c630447e7c7`.
- `opencv-4.14-disable-builtin-mjpeg.patch` adds a default-on CMake switch for
  OpenCV's independent `CV_MJPEG` decoder/encoder. The C3 build sets it off
  while retaining FFmpeg VideoIO for the explicit VP8/VP9/AV1 allow-list.
- `pyav-codec-name-without-decoder.patch` exposes the codec descriptor name
  from `AVStream.codecpar`. This lets routing identify H.264/HEVC even though
  the corresponding software decoders are intentionally absent.

The shared FFmpeg build also statically links pinned dav1d 1.5.3 for the
approved AV1 software path. FFmpeg 9's native `av1` decoder is deliberately not
enabled: it only exposes hardware-acceleration hooks and returns `ENOSYS` when
used as a CPU decoder. The source archive checksum, exact component inventory,
static linkage, license, and runtime canonical codec name are all build gates.

Pinned SHA-256 values and component allow-lists are enforced by the build
scripts and `scripts/verify_*.py` during the engine-base build. The serving
image's runtime tests check the built image again.
