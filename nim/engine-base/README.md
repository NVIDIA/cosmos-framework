# Cosmos3 engine base

This directory is the complete Docker build context for the shared Cosmos3
engine image. The image layers the following onto NVIDIA Dynamo's vLLM runtime:

- core-vLLM patches covering native DFlash rounding, padded DFlash input safety,
  stable-libtorch build scoping, EVS MRoPE chunk boundaries, and read-only
  checkpoint mmap;
- a target-only rebuild of `vllm/_C_stable_libtorch.abi3.so` for the native
  DFlash layernorm changes;
- `vllm-omni` built from a pinned commit on the [`cosmos/v0.32.0` branch](https://github.com/vllm-project/vllm-omni/tree/cosmos/v0.32.0),
  including its pinned `fa4` extra for FlashAttention 4;
- SageAttention 2.2.0 and SageAttention 3 built from one exact upstream commit
  plus one local patch; and
- the audited FFmpeg 9 CLI and OpenCV/PyAV/PyNvVideoCodec wheels that the
  serving image installs, staged under `/opt/cosmos3-media` (see [Media](#media)).

It intentionally contains no Cosmos3 serving code, model manifest, or
GPU ONNX Runtime, and does not install the staged media wheels. It does contain vLLM-Omni's
declared dependency closure, including guardrail, media, and CPU ONNX Runtime
packages. The downstream serving build replaces or purges those packages with
its qualified media and GPU ONNX Runtime variants, and removes `/opt/cosmos3-media`,
before its scratch-flattened export.

## Source updates

The `ARG` defaults at the top of `Dockerfile` are the source of truth. Keep every
source paired with an immutable identity:

- Dynamo is pinned by OCI digest.
- each architecture-specific manylinux native builder is pinned by OCI digest.
- vLLM is pinned by tag and commit.
- vLLM-Omni is fetched and verified by exact commit.
- vLLM-Omni has an explicit PEP 440 package version because a detached
  commit cannot be converted into the intended release version by setuptools-scm.
- SageAttention is fetched and verified by exact upstream commit; its patch is
  pinned by SHA-256.
- the native builder's `uv` release archive is pinned by version and a separate
  SHA-256 for each architecture.
- media sources (FFmpeg, dav1d, OpenCV, PyAV, PyNvVideoCodec, DLPack) and
  their patches are pinned by commit or SHA-256.

Ubuntu packages come from the live archive and security pockets that the Dynamo
base configures; they are not pinned to a date. `apt.conf` makes `apt-get
update` fail when any repository cannot refresh and includes phased updates on
every builder. Both Dynamo stages install it, so serving-image builds inherit
it. Packages already installed in the pinned Dynamo image are unchanged until
an installation requires an update.

The build fails if a ref resolves differently. Core vLLM and Transformers must
already match the Dynamo contract. After removing Dynamo's stock Omni package,
the runtime overlay snapshots the inherited unsatisfied Python dependency
edges, then uses the base image's `uv` resolver and its pinned
`/etc/uv-overrides.txt` policy to install the exact Diffusers version and
verified vLLM-Omni wheel with their declared CUDA dependency set. The base's Torch
and NCCL distribution versions must remain exactly version-identical
across that overlay; this preserves Dynamo's deliberate NCCL override instead
of reverting to Torch's nominal transitive pin. The post-install gate hashes
the override file, rejects every new global dependency defect, and separately
requires the complete effective `vllm-omni` closure to be satisfied, including
selected dependency extras such as `imageio[ffmpeg]`.
The installed-image gate also checks stable source markers for the pinned revision's
Cosmos3 mixed-precision runtime and asynchronous output lifecycle fixes; it
therefore fails if the expected behavior is absent from the built wheel even
when package metadata looks valid.

This scoped boundary is intentional. Dynamo removes `torchcodec`, and the
overlay removes `opencv-python-headless`, even though vLLM metadata references
them. Keeping the latter beside vLLM-Omni's guardrail-required
`opencv-python` would make two distributions own the same `cv2` namespace, and
the latter would add an unqualified media runtime. Both distributions must
remain absent from this image. The serving build later purges vLLM-Omni's stock
media packages and installs its qualified OpenCV/PyAV/PyNvVideoCodec FFmpeg 9
stack. The dependency verification report and complete installed distribution
inventory are recorded in image provenance. Do not override source identity
arguments in CI. Edit the Dockerfile pins and review the change.

No local vLLM-Omni patches are applied here. Product changes to Omni belong in
the Cosmos branch and must arrive through a new exact commit (preferably with a release
tag when one is available). The `sageattention-*` file under `patches/` applies
to SageAttention; the others affect core vLLM only. Their hashes are
authoritative Dockerfile inputs and are checked before application.

## SageAttention 2.2 and SageAttention 3

Use **SageAttention 2.2** and **SageAttention 3** as the display names.
The 2.2 package includes the SageAttention2++ implementation; the explicit
version distinguishes the installed release. Package names and upstream backend
identifiers remain as shown below.

Both packages come from [`thu-ml/SageAttention`](https://github.com/thu-ml/SageAttention)
commit `01be8ec` (upstream PR #401) plus
`patches/sageattention-blackwell-fixes-and-gpu-less-build.patch`. The patch
carries the SageAttention 3 correctness fixes and GPU-less build support.
CUTLASS is pinned separately for SageAttention 3 and downloaded as a
SHA-256-verified source archive, avoiding Git authentication in the wheel builder.

Independent wheel stages reuse the vLLM builder's Torch/CUDA toolchain. Explicit
architecture lists allow both native ARM64 and AMD64 CI builds to run without a
GPU. Each SageAttention 2.2 attention extension compiles only for its GPU family. SageAttention 3
builds SM120a and SM121a cubins; it does not inspect the build worker's GPU when
an explicit list is supplied.

| Name              | Backend identifier | Package               | Supported GPU capabilities     |
| ----------------- | ------------------ | --------------------- | ------------------------------ |
| SageAttention 2.2 | `SAGE_ATTN`        | `sageattention` 2.2.0 | 8.0, 8.6, 8.9, 9.0, 12.0, 12.1 |
| SageAttention 3   | `SAGE_ATTN_3`      | `sageattn3` 1.0.0     | 12.0, 12.1                     |

The corrected SageAttention 3 kernel uses SM120 block-scaled instructions. It does not
support B200/GB200 (SM100), despite their Blackwell family name. GH200 (SM90)
can run SageAttention 2.2 only. SageAttention 3 execution validation requires an SM120/SM121 GPU.

The [Generator configuration](../cosmos3_serving/configs/generator.py) selects
an attention backend for your GPU. To use SageAttention 2.2, add
`-e COSMOS3_ACCELERATION__ATTENTION_BACKEND=SAGE_ATTN` to the
[Generator Docker command](../README.md#run). For SageAttention 3 on SM120 or
SM121, use `SAGE_ATTN_3` as the value.

Keep vLLM-Omni pinned to an exact commit for reproducible builds. This
integration requires an updated vLLM-Omni revision containing the SageAttention 3
adapter changes (GQA support, head dimensions, and SM120/SM121 validation).
Update `VLLM_OMNI_COMMIT` and `VLLM_OMNI_VERSION` together, along with
`ENGINE_BASE_VERSION`.
Publish the selected source revision before updating the pins so CI can fetch
it. When these adapter changes land upstream, advance both pins to the accepted
revision and its package version.

Omni owns backend selection, compile wrappers, GQA layout handling, and hardware
validation. No serving-side monkey patch is used. Explicit masks are unsupported by both
backends; profile/shape combinations requiring Ulysses padding masks must use a
mask-capable backend. SageAttention 3 supports native GQA and head dimensions 64/128 in
Omni. Its FP4 approximation is not a guarantee of model-level visual quality;
vLLM-Omni's regression tests cover kernel correctness separately.

The build records package versions, source/CUTLASS commits, architecture lists,
wheel hashes, and installed Python/native file hashes. Image verification checks
those files and imports every native extension using a driver stub on CPU-only
builders. Import checks do not substitute for GPU execution tests.

From this directory, export both wheels with:

```bash
docker buildx build --platform linux/arm64 --build-arg TARGETARCH=arm64 \
  --target sageattention-wheel-export --output type=local,dest=/tmp/sage-wheels \
  .
```

Use `linux/amd64` and `TARGETARCH=amd64` on the native x86 builder.

## Media

The media stages start from Dynamo and depend only on their own pins, so vLLM
and vLLM-Omni pin bumps reuse their cache. See [`media/`](media/README.md).

- `/opt/cosmos3-media/cli/` holds a rootfs overlay with the static raw-RGB24 to
  libvpx-VP9 MP4 CLI (`usr/local/bin/ffmpeg`) and its legal files.
- `/opt/cosmos3-media/wheels/` holds the OpenCV, PyAV, and PyNvVideoCodec
  wheels, built against one shared FFmpeg 9 with dav1d linked statically, plus
  their legal files and the NVENC fallback stub.

Neither is on `PATH` or the loader path, so the engine runtime is unchanged.
The serving image installs both and removes `/opt/cosmos3-media`.

## Local build

The wrapper fetches the pinned public vLLM-Omni commit over HTTPS.

```bash
./build.sh amd64 \
  --load \
  -t cosmos3-engine-base:dev
```

## Native builds

Compile natively on each architecture. `TARGETARCH` automatically selects the
matching vLLM build image:

| Target        | Build image                                                                                                                              |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `linux/amd64` | `registry-1.docker.io/pytorch/manylinux2_28-builder:cuda13.0@sha256:dc360e1952f849737c4325b0e32b6cb3d5f247dcbaf83ef6776021cb8b6281f4`    |
| `linux/arm64` | `registry-1.docker.io/pytorch/manylinuxaarch64-builder:cuda13.0@sha256:bdc569fcc67b6a86b8467c0dbbe8a2be78e03a86bcce04e16bbde74b9bec4a80` |

`MAX_JOBS` and `NVCC_THREADS` are optional build-tuning arguments. They do not
change source identity. The build runs
`max(1, floor(MAX_JOBS / NVCC_THREADS))` outer CMake/Ninja compilation units,
each with `NVCC_THREADS` passed to nvcc; use divisible values to avoid silently
discarding part of the nominal job budget. The target-only CMake build keeps
architecture-specific BuildKit caches for compiler outputs and fetched
dependencies. Its Python environment is intentionally populated from the
pinned vLLM source's
`requirements/build/cuda.txt` only. The full `requirements/cuda.txt` runtime
set is not a native build input and would needlessly compile packages such as
TileLang and Z3 on arm64. The build gate checks that the exact source-declared
Torch pin is installed and that its CUDA major/minor matches the native CUDA
toolchain; the final image still loads the extension and checks its registered
operations against Dynamo's runtime. The builder downloads `uv` as its pinned
architecture-specific GitHub release tarball, verifies the SHA-256 before
extracting it, and never executes the project's remote installer script.

## Verification and provenance

The Docker build verifies:

1. exact source refs and patch hashes;
2. source markers for all installed core-vLLM overlays and the target-only
   native artifact;
3. the inherited Dynamo vLLM/Transformers tuple, the exact Diffusers/Omni
   overlay, a no-new-global-defects comparison, and the recursive Omni closure;
4. the installed native artifact and registered RMSNorm operations; and
5. the Cosmos3 Omni video-output behavior.

The final image retains a re-runnable verifier and provenance manifest:

```bash
docker run --rm --entrypoint python3 cosmos3-engine-base:dev \
  /usr/share/cosmos3-engine-base/verify_image.py
```

GPU-independent context tests run without Docker or private credentials:

```bash
python3 -m unittest discover -s tests -v
```

The installed `/usr/share/cosmos3-engine-base/provenance.json` records the
Dynamo digest, vLLM tag/commit and Omni commit identities, all four patch
hashes, Omni wheel and installed native/Python hashes, the complete installed
Python distribution inventory, and a hash and summary of
`/usr/share/cosmos3-engine-base/dependency-verification.json`. The retained
dependency report contains the inherited and post-overlay global issue sets,
resolved edges, the full visited Omni closure, the hashed effective uv override,
the preserved base Torch/NCCL versions, and the intentional absence contract.
Native-build provenance also records the digest-pinned builder,
target architecture, hash and Torch pin of `requirements/build/cuda.txt`, CUDA
version, Python and PyTorch versions, and CMake/GCC/NVCC identities. The image
exposes those content identities through `COSMOS3_ENGINE_BASE_*` environment
variables and `ai.nvidia.cosmos3.engine-base.*` labels so the
scratch-flattened serving image can restate them accurately.
