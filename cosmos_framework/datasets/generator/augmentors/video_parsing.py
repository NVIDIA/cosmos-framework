# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import random
from collections.abc import Mapping
from typing import Optional

import numpy as np
import omegaconf
import torch
from einops import rearrange
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchvision.transforms.v2 import Resize, UniformTemporalSubsample

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.augmentors.image.misc import obtain_augmentation_size
from cosmos_framework.datasets.generator.utils import VIDEO_RES_SIZE_INFO
from cosmos_framework.model.tokenizer.visual.uniae.frame_math import (
    align_uniae_num_video_frames,
    get_uniae_chunk_frames,
    normalize_uniae_chunk_frames,
)
from cosmos_framework.runtime.logging import log

# Map dataset_resolution_type to resolution tier key in VIDEO_RES_SIZE_INFO
_DATASET_RESOLUTION_TIER: dict[str, str] = {"gt480p": "480", "gt720p": "720", "gt1080p": "1080", "gt1440p": "1440"}

_MIN_FPS = 10
_MAX_FPS = 60
_UNIAE_TEMPORAL_COMPRESSION_FACTOR = 4


class VideoParsing(Augmentor):
    """
    This augmentor is used to parse the video bytes and get the video frames.
    the return dict is back-compatible with old datasets, which video decoding happens in the decoder stage.

    Uses TorchCodec for video decoding, with optional audio extraction.
    """

    def __init__(self, input_keys: list, output_keys: Optional[list] = None, args: Optional[dict] = None) -> None:
        super().__init__(input_keys, output_keys, args)
        assert len(input_keys) == 2, "VideoParsing augmentor only supports two input keys"
        self.meta_key = input_keys[0]
        self.video_key = input_keys[1]

        self.key_for_caption = args["key_for_caption"]
        assert self.key_for_caption in [
            "t2w_windows",
            "i2w_windows_later_frames",
        ], "key_for_caption must be either t2w_windows or i2w_windows_later_frames"
        self.min_duration = args["min_duration"]
        self.min_fps = args["min_fps"]
        self.max_fps = args["max_fps"]
        self.num_frames = args["num_video_frames"]
        self.use_native_fps = args["use_native_fps"]  # orginal fps if (total_frames // self.num_frames == 1).
        # a list of allowed num_multiplers (how many frames are skipped)
        # default is 1 - 100 which allows virtually any num_multipler possible
        self.allowed_num_multiplers = args.get("allowed_num_multiplers", list(range(1, 100)))
        log.info(f"allowed_num_multiplers in video_parsing with use_native_fps: {self.allowed_num_multiplers}")
        self.use_original_fps = args["use_original_fps"]  # use original fps without sampling

        # Dynamic FPS mode: sample stride from valid range based on video properties
        self.use_dynamic_fps = args.get("use_dynamic_fps", False)
        # low_fps_bias: 0.0 = favor original FPS (stride=1), 0.5 = uniform, 1.0 = favor slow-mo (high stride)
        self.low_fps_bias = args.get("low_fps_bias", 0.5)
        assert 0.0 <= self.low_fps_bias <= 1.0, f"low_fps_bias must be in [0, 1], got {self.low_fps_bias}"

        # Validate mutually exclusive modes
        mode_count = sum([self.use_dynamic_fps, self.use_native_fps, self.use_original_fps])
        assert mode_count <= 1, (
            f"Only one FPS mode can be enabled at a time. Got: "
            f"use_dynamic_fps={self.use_dynamic_fps}, "
            f"use_native_fps={self.use_native_fps}, "
            f"use_original_fps={self.use_original_fps}"
        )

        if self.use_dynamic_fps:
            log.info(
                f"use_dynamic_fps mode enabled: stride will be sampled from valid range per video "
                f"with low_fps_bias={self.low_fps_bias} (0.0=favor original FPS, 0.5=uniform, 1.0=favor slow-mo)"
            )

        if self.use_native_fps or self.use_original_fps:
            assert self.num_frames > 0, "num_frames must be greater than 0 when use_native_fps is True"
        if self.use_dynamic_fps:
            assert self.num_frames > 0, "num_frames must be greater than 0 when use_dynamic_fps is True"
        if self.num_frames > 0:
            self.sampler = UniformTemporalSubsample(self.num_frames)
        self.video_decode_num_threads = args.get("video_decode_num_threads", 1)

        # Audio extraction parameters
        self.extract_audio = args.get("extract_audio", False)
        self.audio_sample_rate = args.get("audio_sample_rate", 44100)
        self.seek_mode = args.get("seek_mode", "exact")

    def _extract_audio_chunk(
        self, video_bytes: bytes, video_fps: float, frame_indices: list[int]
    ) -> torch.Tensor | None:  # returns [C,N_audio] or None
        """
        Extract audio chunk corresponding to the given frame indices.

        Args:
            video_bytes: Raw video bytes
            video_fps: Video frames per second
            frame_indices: List of frame indices being extracted

        Returns:
            Audio tensor of shape (C, N) or None if audio extraction fails
        """
        try:
            # Create audio decoder
            audio_decoder = AudioDecoder(video_bytes)

            # Calculate time range for audio corresponding to video frames
            time_start = frame_indices[0] / video_fps
            time_end = (frame_indices[-1] + 1) / video_fps  # +1 to include the last frame's duration

            # Get audio samples for the specific time range
            audio_metadata = audio_decoder.metadata
            orig_sample_rate = audio_metadata.sample_rate

            audio_samples = audio_decoder.get_samples_played_in_range(start_seconds=time_start, stop_seconds=time_end)
            audio_chunk = audio_samples.data  # [C,N_orig]

            # Resample if needed
            if orig_sample_rate != self.audio_sample_rate:
                import librosa

                audio_np = audio_chunk.numpy()
                resampled_audio_np = librosa.resample(
                    audio_np, orig_sr=orig_sample_rate, target_sr=self.audio_sample_rate, axis=-1
                )
                audio_chunk = torch.from_numpy(resampled_audio_np)  # [C,N_resampled]

            # Clean up audio decoder
            del audio_decoder

            return audio_chunk

        except Exception as e:
            log.warning(f"Failed to extract audio: {e}", rank0_only=False)
            return None

    def _sample_stride_with_bias(self, max_stride: int) -> int:
        """Sample a stride from [1, max_stride] with bias controlled by low_fps_bias.

        Args:
            max_stride: Maximum valid stride value.

        Returns:
            Sampled stride value.

        The bias controls the probability distribution:
        - low_fps_bias=0.0: Favor stride=1 (original FPS)
        - low_fps_bias=0.5: Uniform distribution
        - low_fps_bias=1.0: Favor high strides (slow-mo / lower FPS)
        """
        if max_stride == 1:
            return 1

        # Linear interpolation from (1 - bias) to bias, clamped to min 0.01
        strides = np.arange(1, max_stride + 1)
        weights = np.linspace(1 - self.low_fps_bias, self.low_fps_bias, max_stride)
        weights = np.maximum(weights, 0.01)
        probs = weights / weights.sum()

        return int(np.random.choice(strides, p=probs))

    def __call__(self, data_dict: dict) -> dict | None:
        try:
            meta_dict = data_dict[self.meta_key]
            video = data_dict[self.video_key]
        except Exception as e:
            log.warning(
                f"Cannot find video. url: {data_dict['__url__']}, key: {data_dict['__key__']}", rank0_only=False
            )
            return None

        if not isinstance(video, bytes):
            return data_dict

        video_info = {
            "fps": meta_dict["framerate"],
            "n_orig_video_frames": meta_dict["nb_frames"],
        }

        if video_info["fps"] < self.min_fps:
            log.warning(f"Video FPS {video_info['fps']} is less than min_fps {self.min_fps}", rank0_only=False)
            return None
        if video_info["fps"] > self.max_fps:
            log.warning(f"Video FPS {video_info['fps']} is greater than max_fps {self.max_fps}", rank0_only=False)
            return None

        options: list = list((i, item) for i, item in enumerate(meta_dict[self.key_for_caption]))

        # Skip the last window if possible.
        # All windows except the last are 5 seconds long. The last window has a duration in the range [2.5s, 7.5), which is less preferred.
        if len(options) > 1:
            options = options[:-1]

        # shuffle options
        random.shuffle(options)
        video_frames = None
        dynamic_conditioning_fps = None  # Track conditioning FPS for dynamic mode
        for chunk_index, option in options:
            start_frame = option["start_frame"]
            end_frame = option["end_frame"]
            if (end_frame - start_frame) < self.min_duration * video_info["fps"]:
                continue

            if self.use_native_fps or self.use_original_fps or self.use_dynamic_fps:
                if (end_frame - start_frame) < self.num_frames:
                    continue

            # Create video decoder with torchcodec (directly from bytes)
            video_decoder = VideoDecoder(
                video, seek_mode=self.seek_mode, num_ffmpeg_threads=self.video_decode_num_threads
            )

            if self.use_dynamic_fps or self.use_native_fps or self.use_original_fps:
                # Shared: Handle alpamayo - skip first 5 frames
                if "alpamayo" in data_dict["__url__"].root:
                    start_frame += 5
                if (end_frame - start_frame) < self.num_frames:
                    continue

                total_frames = end_frame - start_frame

                # Compute num_multiplier based on mode
                if self.use_dynamic_fps:
                    # Dynamic FPS mode: compute valid strides and sample with bias
                    max_stride = total_frames // self.num_frames
                    if max_stride < 1:
                        # Not enough frames even for stride=1, skip this chunk
                        continue

                    # Sample stride with low_fps_bias controlling the distribution
                    num_multiplier = self._sample_stride_with_bias(max_stride)

                    # Compute conditioning FPS based on sampled stride
                    dynamic_conditioning_fps = video_info["fps"] / num_multiplier

                    fps_mode_desc = (
                        "original_fps (contiguous)" if num_multiplier == 1 else f"subsampled (stride={num_multiplier})"
                    )
                    log.info(
                        f"Dynamic FPS mode: video_fps={video_info['fps']}, total_frames={total_frames}, "
                        f"max_stride={max_stride}, sampled_stride={num_multiplier}, "
                        f"conditioning_fps={dynamic_conditioning_fps:.2f}, mode={fps_mode_desc}, "
                        f"low_fps_bias={self.low_fps_bias}",
                        rank0_only=False,
                    )
                elif self.use_native_fps:
                    # take mid self.num_frames frames from start frame to end frame.
                    # always try lower fps if possible.
                    num_multiplier = total_frames // self.num_frames
                    if num_multiplier not in self.allowed_num_multiplers:
                        log.debug(
                            f"Skipping chunk (native_fps): stride not allowed. num_multiplier={num_multiplier}, allowed={self.allowed_num_multiplers}"
                        )
                        continue
                else:  # self.use_original_fps
                    # Original FPS mode: no frame skipping
                    num_multiplier = 1

                # Shared: Check if we have enough frames for the selected stride
                expected_length = self.num_frames * num_multiplier
                if total_frames < expected_length:
                    log.info(
                        f"Skipping chunk: not enough frames for stride. total_frames={total_frames}, expected={expected_length}, num_multiplier={num_multiplier}",
                        rank0_only=False,
                    )
                    continue

                # Shared: Select frames from the center of the window
                _start_frame = start_frame + (total_frames - expected_length) // 2
                _end_frame = _start_frame + expected_length
                frame_indices = list(range(_start_frame, _end_frame, num_multiplier))
                assert len(frame_indices) == self.num_frames, "frame_indices length is not equal to num_frames"

                # Decode frames with torchcodec
                frame_batch = video_decoder.get_frames_at(frame_indices)
                video_frames = frame_batch.data  # [T,C,H,W]
                video_frames = video_frames.permute(1, 0, 2, 3)  # [C,T,H,W]

                # Clean up video decoder
                del video_decoder

                # Extract audio if requested
                audio_chunk = None
                if self.extract_audio:
                    audio_chunk = self._extract_audio_chunk(video, video_info["fps"], frame_indices)  # [C,N_audio]

                break

            else:
                frame_indices = list(range(start_frame, end_frame))
                num_multiplier = 1  # No frame skipping in this block of code.

                # online hot-fix for alpamayo data. Skip the first 5 frames as there is chance that the first five frames contain black frames.
                if "alpamayo" in data_dict["__url__"].root:
                    assert len(frame_indices) >= 5, (
                        "Getting less than 5 frames for alpamayo videos. There is no way to skip the first five frames."
                    )
                    frame_indices = frame_indices[5:]
                    start_frame += 5

                # Decode frames with torchcodec
                try:
                    frame_batch = video_decoder.get_frames_at(frame_indices)
                except Exception as e:
                    # Some segmentation videos for Transfer are not long enough as the target video, skip them.
                    log.warning(
                        f"Video is not long enough, return None. url: {data_dict['__url__']}, key: {data_dict['__key__']}, error: {e}, start_frame: {start_frame}, end_frame: {end_frame}, frame_indices: {frame_indices}",
                        rank0_only=False,
                    )
                    return None
                video_frames = frame_batch.data  # [T,C,H,W]
                video_frames = video_frames.permute(1, 0, 2, 3)  # [C,T,H,W]

                # Clean up video decoder
                del video_decoder

                # Extract audio if requested
                audio_chunk = None
                if self.extract_audio:
                    audio_chunk = self._extract_audio_chunk(video, video_info["fps"], frame_indices)  # [C,N_audio]

                break

        if video_frames is None:
            log.warning(
                f"No valid video frames found, return None. url: {data_dict['__url__']}, key: {data_dict['__key__']}",
                rank0_only=False,
            )
            return None

        video_info["chunk_index"] = chunk_index
        video_info["frame_start"] = start_frame
        video_info["frame_end"] = end_frame
        video_info["num_frames"] = end_frame - start_frame  # type: ignore
        if self.num_frames > 0 and not (self.use_dynamic_fps or self.use_native_fps or self.use_original_fps):
            # Uniform temporal subsampling mode (default when no FPS mode is enabled)
            video_frames = rearrange(
                self.sampler(rearrange(video_frames, "c t h w -> t c h w")), "t c h w -> c t h w"
            )  # [C,T_sub,H,W] where T_sub = self.num_frames
            num_multiplier = (
                end_frame - start_frame
            ) / self.num_frames  # Specifically for the uniform temporal subsampling case.

        video_info["video"] = video_frames
        video_info["num_multiplier"] = num_multiplier  # Store the frame skipping multiplier


        # 1. Our video parser stores the original video FPS of the video.
        # 2. We have multiple modes of frame selection -- consecutive chunk of frames or subsampled frames.
        # Here's what we do in each case:
        #
        # A. Dynamic FPS mode (use_dynamic_fps=True):
        #    - We compute max possible stride based on total_frames // num_frames.
        #    - We sample a stride uniformly from [1, max_stride].
        #    - We compute conditioning_fps = native_fps / stride.
        #    - This gives us a diverse range of effective FPS values.
        #
        # B. Consecutive chunk of frames (use_original_fps=True):
        #    - We use the stored FPS and the number of frames in the video.
        #    - We calculate the duration in seconds using the above two values.
        #    - conditioning_fps = native_fps (num_multiplier=1)
        #
        # C. Subsampled frames (use_native_fps=True or uniform subsampling):
        #    - We check the skipping_rate (1 / num_multiplier) in case of subsampling.
        #    - We adjust the conditioning FPS by the skipping_rate (faithful to original video's motion).
        #    - conditioning_fps = native_fps / num_multiplier
        #    - We calculate the duration in seconds using the adjusted conditioning FPS and the number of frames.
        if dynamic_conditioning_fps is not None:
            # Dynamic FPS mode: use the pre-computed conditioning FPS
            video_info["conditioning_fps"] = dynamic_conditioning_fps
        else:
            # Other modes: compute effective FPS from stride
            video_info["conditioning_fps"] = (
                video_info["fps"] / num_multiplier
            )  # Effective FPS for RoPE modulation and text timestamps

        # Add audio if extracted
        if audio_chunk is not None:
            video_info["audio"] = audio_chunk
            video_info["audio_sample_rate"] = self.audio_sample_rate

        # update data_dict, make it back-compatible with old datasets, which video decoding happens in the decoder stage.
        data_dict[self.video_key] = video_info

        return data_dict


class VideoParsingWithFullFrames(Augmentor):
    """
    This augmentor is used to parse the video bytes and get the video frames.
    The caption is assumed to be for the entire video frames, rather than VideoParsing which assume captions are for a specific chunk of frames
    """

    def __init__(self, input_keys: list, output_keys: Optional[list] = None, args: Optional[dict] = None) -> None:
        super().__init__(input_keys, output_keys, args)
        assert len(input_keys) == 2, "VideoParsingWithFullFrames augmentor only supports two input keys"
        self.meta_key = input_keys[0]
        self.video_key = input_keys[1]
        self.args = args

        # Dynamic FPS mode options
        # If use_dynamic_fps=True, then we sample fps from a valid range of values.
        # If use_dynamic_fps=False, then we use the original fps of the video (no frame skipping).
        self.use_dynamic_fps = args.get("use_dynamic_fps", False)
        # low_fps_bias: 0.0 = favor original FPS (stride=1), 0.5 = uniform, 1.0 = favor slow-mo (high stride)
        self.max_stride = args.get("max_stride", 3)
        self.min_stride = args.get("min_stride", 1)
        assert self.max_stride >= self.min_stride, (
            f"max_stride ({self.max_stride}) must be >= min_stride ({self.min_stride})"
        )
        # Optional explicit categorical stride distribution: {stride_int: probability_float}.
        # When set (e.g. {1: 0.5, 2: 0.5}), _sample_stride_with_bias samples the per-video
        # stride from this map instead of the exp-decay scheme (used for FPS-mixing ablations).
        # Default None => unchanged exp-decay behavior (no effect on any existing config).
        _stride_config_raw = args.get("stride_config", None)
        if _stride_config_raw is not None:
            # Coerce to {int: float}. OmegaConf/YAML round-trip serializes int keys as strings
            # (e.g. {"2": 1.0}) and may hand us a DictConfig; normalize both so downstream
            # sampling always sees int strides + float probabilities.
            self.stride_config = {int(k): float(v) for k, v in dict(_stride_config_raw).items()}
            assert len(self.stride_config) > 0, "stride_config must be a non-empty mapping"
            assert all(k >= 1 for k in self.stride_config), (
                f"stride_config keys must be strides >= 1, got {list(self.stride_config)!r}"
            )
            _prob_sum = float(sum(self.stride_config.values()))
            assert abs(_prob_sum - 1.0) < 1e-6, f"stride_config probabilities must sum to 1.0, got {_prob_sum}"
        else:
            self.stride_config = None
        self.min_fps = args.get("min_fps", _MIN_FPS)
        self.max_fps = args.get("max_fps", _MAX_FPS)
        if self.use_dynamic_fps:
            log.info(f"use_dynamic_fps mode enabled: stride will be sampled from valid range per video ")

        self.video_decode_num_threads = args.get("video_decode_num_threads", 1)
        self.seek_mode = args.get("seek_mode", "exact")

        self.size = args.get("size", None)
        self.perform_resize = self.size is not None

        # Audio extraction parameters
        self.extract_audio = args.get("extract_audio", False)
        self.audio_sample_rate = args.get("audio_sample_rate", 48000)
        # When True, emit placeholder sound=None and audio_sample_rate
        # without extracting audio.  Keeps output keys consistent across
        # datasets that share the same dataloader (some with audio, some
        # without).
        self.emit_placeholder_sound = args.get("emit_placeholder_sound", False)

        # Resolution filter: when not "all", skip samples whose (width, height) are below the
        # minimum for this aspect ratio in VIDEO_RES_SIZE_INFO[tier].
        self.dataset_resolution_type = args.get("dataset_resolution_type", "all")
        self.resolution_tier = _DATASET_RESOLUTION_TIER.get(self.dataset_resolution_type)

        # VAE temporal alignment mode.
        # causal_vae=True  (default): align to 1+4N                      (causal VAE, e.g. Wan 2.2)
        # causal_vae=False: align to 1+effective_chunk_frames*N (UniAE with chunk structure)
        #                   or 4N                               (generic non-causal VAE)
        self.causal_vae = args.get("causal_vae", True)
        self.target_resolution_key = None if args.get("resolution") is None else str(args["resolution"])
        self.uniae_pad_frames = None if args.get("uniae_pad_frames") is None else int(args["uniae_pad_frames"])
        self.uniae_chunk_frames = self._normalize_uniae_chunk_frames(args.get("uniae_chunk_frames", None))

    def _normalize_uniae_chunk_frames(
        self, uniae_chunk_frames: int | Mapping[str, int] | None
    ) -> int | dict[str, int] | None:
        return normalize_uniae_chunk_frames(
            uniae_chunk_frames,
            pad_frames=self.uniae_pad_frames,
            temporal_compression_factor=_UNIAE_TEMPORAL_COMPRESSION_FACTOR,
            missing_pad_message="uniae_pad_frames must be specified if uniae_chunk_frames is specified",
            temporal_divisibility_name="UniAE temporal compression factor",
        )

    def _get_uniae_chunk_frames(self, spatial_shape: tuple[int, int] | None = None) -> int:
        assert self.uniae_chunk_frames is not None
        return get_uniae_chunk_frames(
            self.uniae_chunk_frames,
            spatial_shape=spatial_shape,
            target_resolution_key=self.target_resolution_key,
        )

    def _align_uniae_num_video_frames(self, num_video_frames: int, spatial_shape: tuple[int, int] | None = None) -> int:
        assert self.uniae_pad_frames is not None
        assert self.uniae_chunk_frames is not None
        return align_uniae_num_video_frames(
            num_video_frames,
            self.uniae_chunk_frames,
            pad_frames=self.uniae_pad_frames,
            temporal_compression_factor=_UNIAE_TEMPORAL_COMPRESSION_FACTOR,
            spatial_shape=spatial_shape,
            target_resolution_key=self.target_resolution_key,
        )

    def _sample_stride_with_bias(self, max_stride: int, min_stride: int = 1) -> int:
        """Sample a stride from [min_stride, max_stride] with bias controlled by low_fps_bias.

        Args:
            max_stride: Maximum valid stride value.
            min_stride: Minimum valid stride value.

        Returns:
            Sampled stride value.
            max_stride=3, min_stride=1, probs = [0.86681333, 0.11731043, 0.01587624]
            These values are chosen to approximately match our old ablations.
            TODO: Do ablations with this scheme
        """
        # FPS-mixing ablation: when an explicit categorical stride distribution is configured,
        # sample the per-video stride from it directly (ignores the exp-decay scheme below).
        if self.stride_config is not None:
            _strides = list(self.stride_config.keys())
            _probs = list(self.stride_config.values())
            return int(np.random.choice(_strides, p=_probs))
        assert max_stride >= min_stride, f"max_stride ({max_stride}) must be >= min_stride ({min_stride})"
        if max_stride == min_stride:
            return min_stride

        # Samples native fps stride mostly and picks low fps with some probability.
        strides = np.arange(min_stride, max_stride + 1)
        weights = np.exp(-2 * strides)
        probs = weights / weights.sum()
        return int(np.random.choice(strides, p=probs))

    def _validate_and_probe(self, video: Optional[bytes], meta_dict: dict, data_dict: dict) -> bool:
        """Validate video bytes, back-fill missing metadata via probing, and
        enforce fps/resolution filters.
        Returns True if the video is valid, False otherwise.
        """

        if not isinstance(video, bytes):
            raise ValueError(f"Video is not bytes. url: {data_dict['__url__']}, key: {data_dict['__key__']}")

        if len(video) == 0:
            log.warning(
                f"Empty video bytes. url: {data_dict['__url__']}, key: {data_dict['__key__']}", rank0_only=False
            )
            return False

        # Back-fill missing metadata keys (width, height, framerate, nb_frames) by probing the
        # video stream header.  Also probe when the sidecar framerate looks abnormal to verify
        # against the actual video stream.
        _needs_probe = any(k not in meta_dict for k in ("width", "height", "framerate", "nb_frames"))
        _metadata_fps = meta_dict.get("framerate", 0)
        _fps_suspicious = _metadata_fps > _MAX_FPS or _metadata_fps < _MIN_FPS
        _needs_probe = _needs_probe or _fps_suspicious
        if _needs_probe:
            _probe = VideoDecoder(video, seek_mode=self.seek_mode)
            meta_dict.setdefault("width", _probe.metadata.width)
            meta_dict.setdefault("height", _probe.metadata.height)
            meta_dict.setdefault("nb_frames", _probe.metadata.num_frames)
            meta_dict["framerate"] = _probe.metadata.average_fps
            del _probe

        # Skip videos with framerates outside [min_fps, max_fps]
        if meta_dict["framerate"] > self.max_fps:
            log.warning(
                f"Skipping video with framerate {meta_dict['framerate']} > max_fps {self.max_fps}. "
                f"url: {data_dict['__url__']}, key: {data_dict['__key__']}",
                rank0_only=False,
            )
            return False
        if meta_dict["framerate"] < self.min_fps:
            log.warning(
                f"Skipping video with framerate {meta_dict['framerate']} < min_fps {self.min_fps}. "
                f"url: {data_dict['__url__']}, key: {data_dict['__key__']}",
                rank0_only=False,
            )
            return False

        # Resolution check: skip sample if (width, height) are below the minimum for this aspect ratio
        width = meta_dict["width"]
        height = meta_dict["height"]
        aspect_ratio: str | None = None

        if "__url__" in data_dict:
            aspect_ratio = data_dict["__url__"].meta.opts["aspect_ratio"]

        # If the resolution of the video is smaller than the minimum resolution for the aspect ratio, skip the sample. This will ensure that we do not upsample any video.
        if self.resolution_tier is not None:
            min_w, min_h = VIDEO_RES_SIZE_INFO[self.resolution_tier][aspect_ratio]
            if width < min_w and height < min_h:
                return False

        return True

    def _pop_audio_bytes(self, data_dict: dict, video_bytes: bytes) -> tuple[bytes, str, bool] | None:
        """Return the selected audio payload and its timeline semantics."""
        if "audio_bytes" not in data_dict:
            return video_bytes, "original", False

        external_audio_bytes = data_dict.pop("audio_bytes")
        audio_source = "external"
        timeline_is_window_relative = False
        meta_dict = data_dict.get(self.meta_key)
        if isinstance(meta_dict, dict):
            configured_audio_source = meta_dict.get("audio_source")
            if isinstance(configured_audio_source, str) and configured_audio_source:
                audio_source = configured_audio_source
            timeline_is_window_relative = meta_dict.get("audio_timeline_is_window_relative") is True
        if not isinstance(external_audio_bytes, bytes) or not external_audio_bytes:
            log.warning(
                f"Invalid selected {audio_source!r} audio bytes. "
                f"url: {data_dict.get('__url__')}, key: {data_dict.get('__key__')}",
                rank0_only=False,
            )
            return None
        return external_audio_bytes, audio_source, timeline_is_window_relative

    @staticmethod
    def _audio_decode_time_range(
        audio_time_range: tuple[float, float], timeline_is_window_relative: bool
    ) -> tuple[float, float]:
        """Map source-video timestamps onto the selected audio artifact."""
        if not timeline_is_window_relative:
            return audio_time_range
        start_seconds, stop_seconds = audio_time_range
        # Current video+audio midtraining populations use only starting caption chunks. The selected SAM WAV
        # begins at that same window, so decode it from local time zero while preserving the selected duration.
        # Supporting later caption chunks requires carrying their offset relative to the external audio window.
        return 0.0, stop_seconds - start_seconds

    def __call__(self, data_dict: dict) -> dict | None:

        # if in future we need to train with batch size > 1, need to pad frames
        try:
            meta_dict = data_dict[self.meta_key]
            video = data_dict[self.video_key]
        except Exception as e:
            log.warning(
                f"Cannot find video. url: {data_dict['__url__']}, key: {data_dict['__key__']}", rank0_only=False
            )
            return None

        if not self._validate_and_probe(video, meta_dict, data_dict):
            return None

        audio_bytes = video
        audio_source = "original"
        audio_timeline_is_window_relative = False
        if self.extract_audio:
            selected_audio = self._pop_audio_bytes(data_dict, video)
            if selected_audio is None:
                return None
            audio_bytes, audio_source, audio_timeline_is_window_relative = selected_audio

        # Resize video frames if size is specified. This computes a scaling ratio that fits the
        # video within the target size bounds while preserving the original aspect ratio.
        # The resize transform is applied during decoding via VideoDecoder's transforms parameter.
        if self.perform_resize:
            img_size = obtain_augmentation_size(data_dict, {"size": self.size})
            assert isinstance(img_size, (tuple, omegaconf.listconfig.ListConfig)), (
                f"Arg size in resize should be a tuple, get {type(img_size)}, {img_size}"
            )
            img_w, img_h = img_size
            orig_w, orig_h = meta_dict["width"], meta_dict["height"]

            # Compute uniform scaling ratio to fit video within target bounds (aspect-ratio preserving)
            scaling_ratio = min((img_w / orig_w), (img_h / orig_h))
            target_size = (int(scaling_ratio * orig_h + 0.5), int(scaling_ratio * orig_w + 0.5))

            assert target_size[0] <= img_h and target_size[1] <= img_w, (
                f"Resize error. orig {(orig_w, orig_h)} desire {img_size} compute {target_size}"
            )
            transform = [Resize(target_size)]
            output_spatial_shape = target_size
        else:
            transform = None
            output_spatial_shape = (meta_dict["height"], meta_dict["width"])

        audio_time_range: tuple[float, float] | None = None

        # Adding try-expcept because some of the data is bad and video decoding call fail.
        try:
            video_decoder = VideoDecoder(
                video,
                seek_mode=self.seek_mode,
                num_ffmpeg_threads=self.video_decode_num_threads,
                transforms=transform,
            )
            decoder_len = len(video_decoder)

            stride = self._sample_stride_with_bias(self.max_stride, self.min_stride)
            frame_indices = np.arange(0, decoder_len, stride).tolist()

            # Align frame count to the active VAE temporal contract.
            # causal_vae=True: 1+4N (causal VAE, e.g. Wan 2.2).
            # causal_vae=False: UniAE chunk/pad alignment if configured; otherwise 4N.
            num_video_frames = min(len(frame_indices), self.args.get("max_num_frames", 1000))
            if self.causal_vae:
                N = (num_video_frames - 1) // 4
                num_video_frames = 1 + 4 * N
            else:
                # If this is UniAE, we need to align the frame count to the chunk size and padding.
                if self.uniae_chunk_frames is not None:
                    # T is valid when r = (T-1) % effective_chunk_frames satisfies:
                    #   r == 0  (exact multiple of chunks)
                    #   OR r % 4 == target_r  where target_r = (-2*pad_frames) % 4
                    # Compute minimum trim delta in O(1):
                    #   delta = steps to nearest r' <= r satisfying the condition.
                    num_video_frames = self._align_uniae_num_video_frames(num_video_frames, output_spatial_shape)

                    if num_video_frames == 0:
                        log.warning(
                            f"VideoParsingWithFullFrames: video too short for UniAE. "
                            f"url: {data_dict['__url__']}, key: {data_dict['__key__']}",
                            rank0_only=False,
                        )
                        return None
                else:
                    N = num_video_frames // 4
                    num_video_frames = 4 * N
            frame_indices = frame_indices[0:num_video_frames]

            frame_batch = video_decoder.get_frames_at(frame_indices)
            video_frames = frame_batch.data  # [T,C,H,W]
            video_frames = video_frames.permute(1, 0, 2, 3)  # [C,T,H,W]  (T = num_video_frames)
            if self.extract_audio:
                audio_time_range = self._get_audio_time_range(
                    video_fps=meta_dict["framerate"],
                    frame_indices=frame_indices,
                    frame_stride=stride,
                    frame_end_exclusive=decoder_len,
                    first_frame_pts_seconds=float(frame_batch.pts_seconds[0].item()),
                    last_frame_pts_seconds=float(frame_batch.pts_seconds[-1].item()),
                )

            del video_decoder
        except Exception as e:
            log.warning(
                f"Failed to decode video. url: {data_dict['__url__']}, key: {data_dict['__key__']}, error: {e}",
                rank0_only=False,
            )
            return None

        video_info = {
            "frame_start": frame_indices[0],
            "frame_end": frame_indices[-1],
            "num_frames": len(frame_indices),
            "video": video_frames,
            "fps": meta_dict["framerate"],
            "conditioning_fps": meta_dict["framerate"] / stride,
            "n_orig_video_frames": num_video_frames,
        }

        # Extract audio for the same time range as the video frames
        if self.extract_audio:
            if audio_time_range is not None:
                audio_time_range = self._audio_decode_time_range(
                    audio_time_range,
                    audio_timeline_is_window_relative,
                )
            audio_chunk = (
                None
                if audio_time_range is None
                else self._extract_audio_chunk(
                    audio_bytes=audio_bytes,
                    start_seconds=audio_time_range[0],
                    stop_seconds=audio_time_range[1],
                )
            )
            if audio_chunk is not None:
                video_info["sound"] = audio_chunk
            else:
                video_info["sound"] = None
                if audio_source != "original":
                    log.warning(
                        f"Selected {audio_source!r} audio produced no sound. "
                        f"url: {data_dict.get('__url__')}, key: {data_dict.get('__key__')}",
                        rank0_only=False,
                    )
            # Always include audio_sample_rate when extract_audio is enabled,
            # even if audio extraction failed, so the collate function has a
            # consistent set of keys across all samples in the batch.
            video_info["audio_sample_rate"] = self.audio_sample_rate
        elif self.emit_placeholder_sound:
            video_info["sound"] = None
            video_info["audio_sample_rate"] = self.audio_sample_rate

        data_dict[self.video_key] = video_info

        return data_dict

    @staticmethod
    def _get_audio_time_range(
        *,
        video_fps: float,
        frame_indices: list[int],
        frame_stride: int,
        frame_end_exclusive: int,
        first_frame_pts_seconds: float,
        last_frame_pts_seconds: float,
    ) -> tuple[float, float] | None:
        """Return the PTS interval played by the sampled video frames.

        ``frame_end_exclusive`` is the hard media or caption-chunk boundary. The
        last sampled frame plays for one full sampled stride unless that boundary
        is reached first.
        """
        if (
            not frame_indices
            or not np.isfinite(video_fps)
            or video_fps <= 0
            or frame_stride < 1
            or frame_indices[0] < 0
            or frame_end_exclusive <= frame_indices[-1]
            or not np.isfinite(first_frame_pts_seconds)
            or not np.isfinite(last_frame_pts_seconds)
            or last_frame_pts_seconds < first_frame_pts_seconds
        ):
            return None

        stop_frame_exclusive = min(frame_indices[-1] + frame_stride, frame_end_exclusive)
        last_frame_span = stop_frame_exclusive - frame_indices[-1]
        start_seconds = first_frame_pts_seconds
        stop_seconds = last_frame_pts_seconds + last_frame_span / video_fps
        if stop_seconds <= start_seconds:
            return None
        return start_seconds, stop_seconds

    def _extract_audio_chunk(
        self, audio_bytes: bytes, start_seconds: float, stop_seconds: float
    ) -> torch.Tensor | None:  # returns [C,N_audio] or None
        """Load and align audio to a half-open interval on the media timeline.

        Args:
            audio_bytes: Raw bytes containing either embedded or standalone audio.
            start_seconds: Inclusive video playback timestamp.
            stop_seconds: Exclusive video playback timestamp.

        Returns:
            Audio tensor of shape (C, N) or None if extraction fails.
        """
        if not np.isfinite(start_seconds) or not np.isfinite(stop_seconds) or stop_seconds <= start_seconds:
            return None

        try:
            # Quick check: probe container for audio streams before AudioDecoder init.
            # AudioDecoder is slow when no audio stream exists. We use torchcodec._core
            # (internal API) to read container metadata without setting up a decode pipeline.
            # If this breaks on a future torchcodec upgrade, remove this block — AudioDecoder
            # will still work, just slower on videos without audio.
            try:
                from torchcodec._core import create_from_bytes, get_container_metadata

                _handle = create_from_bytes(audio_bytes)
                _meta = get_container_metadata(_handle)
                _has_audio = _meta.best_audio_stream_index is not None
                del _handle, _meta
                if not _has_audio:
                    return None
            except (ImportError, AttributeError):
                pass  # Fall through to AudioDecoder if _core API is unavailable

            audio_decoder = AudioDecoder(audio_bytes)
            all_samples = audio_decoder.get_all_samples()
            audio = all_samples.data  # [C,N_orig]
            orig_sr = all_samples.sample_rate
            audio_pts_seconds = float(all_samples.pts_seconds)
            del audio_decoder, all_samples

            if orig_sr != self.audio_sample_rate:
                import librosa

                audio = torch.from_numpy(
                    librosa.resample(audio.numpy(), orig_sr=orig_sr, target_sr=self.audio_sample_rate, axis=-1)
                )  # [C,N_resampled]

            target_num_samples = round((stop_seconds - start_seconds) * self.audio_sample_rate)
            if target_num_samples <= 0 or audio.ndim != 2 or audio.shape[0] == 0:
                return None

            # AudioSamples.pts_seconds is the media timestamp of decoded sample zero.
            # Place the decoded waveform on the requested video timeline so late audio
            # starts and early audio ends remain silence instead of shifting the signal.
            audio_start_offset = round((audio_pts_seconds - start_seconds) * self.audio_sample_rate)
            source_start = max(-audio_start_offset, 0)
            destination_start = max(audio_start_offset, 0)
            copy_num_samples = min(
                audio.shape[-1] - source_start,
                target_num_samples - destination_start,
            )
            aligned_audio = audio.new_zeros((audio.shape[0], target_num_samples))  # [C,N_target]
            if copy_num_samples > 0:
                aligned_audio[:, destination_start : destination_start + copy_num_samples] = audio[
                    :, source_start : source_start + copy_num_samples
                ]  # [C,N_overlap]

            return aligned_audio  # [C,N_audio]

        except Exception as e:
            log.warning(f"Failed to extract audio: {e}", rank0_only=False)
            return None


class VideoParsingChunkedFrames(VideoParsingWithFullFrames):
    """
    This augmentor is used to parse the video bytes and get the video frames for a chunk of frames.
    In the new scheme, we process
    - Full frames if num_frames < 400
    - If num_frames >= 400, we caption only for the first n frame chunk
    In this case, the video extraction needs to only extract the first n frame chunk

    Additionally, in robotics and AV data, we do multi-chunk captioning.
    In this case, we need to sample a chunk uniformly at random and extract the video frames only for that chunk.

    The chunk's frame range is supplied by an upstream ``TextTransformForVideoJsonCaption``
    augmentor via ``data_dict["chunk_start_frame"]`` and ``data_dict["chunk_end_frame"]``.
    Only frames in ``[chunk_start_frame, chunk_end_frame)`` (and the matching audio range)
    are decoded.

    With ``fit_stride_to_max_num_frames=True``, use the smallest integer stride that fits the
    caption window into ``max_num_frames``. Causal VAE alignment drops up to three trailing
    samples while preserving that stride.
    """

    def __init__(self, input_keys: list, output_keys: Optional[list] = None, args: Optional[dict] = None) -> None:
        super().__init__(input_keys, output_keys, args)
        self.keep_metas: bool = self.args.get("keep_metas", False)
        self.fit_stride_to_max_num_frames: bool = bool((args or {}).get("fit_stride_to_max_num_frames", False))
        self.max_num_frames: int = int((args or {}).get("max_num_frames", 1000))
        if self.fit_stride_to_max_num_frames and self.max_num_frames < 1:
            raise ValueError(f"max_num_frames must be >= 1 to fit the stride, got {self.max_num_frames}.")

    def _chunk_stride(self, chunk_num_frames: int) -> int:
        """Stride for a chunk of ``chunk_num_frames`` frames: fitted to ``max_num_frames``, or sampled."""
        if self.fit_stride_to_max_num_frames:
            # ceil(n / s) <= max_num_frames for s = ceil(n / max_num_frames), and no smaller s satisfies it.
            return max(1, -(-chunk_num_frames // self.max_num_frames))
        return self._sample_stride_with_bias(self.max_stride, self.min_stride)

    def __call__(self, data_dict: dict) -> dict | None:

        # if in future we need to train with batch size > 1, need to pad frames
        try:
            meta_dict = data_dict[self.meta_key]
            video = data_dict[self.video_key]
        except Exception as e:
            log.warning(
                f"Cannot find video. url: {data_dict['__url__']}, key: {data_dict['__key__']}", rank0_only=False
            )
            return None

        if not self._validate_and_probe(video, meta_dict, data_dict):
            return None

        audio_bytes = video
        audio_source = "original"
        audio_timeline_is_window_relative = False
        if self.extract_audio:
            selected_audio = self._pop_audio_bytes(data_dict, video)
            if selected_audio is None:
                return None
            audio_bytes, audio_source, audio_timeline_is_window_relative = selected_audio

        # The chunk frame range must be supplied by an upstream caption-parsing augmentor
        # (e.g. TextTransformForVideoJsonCaption).
        if "chunk_start_frame" not in data_dict or "chunk_end_frame" not in data_dict:
            log.warning(
                f"VideoParsingChunkedFrames: missing chunk_start_frame/chunk_end_frame in data_dict. "
                f"url: {data_dict['__url__']}, key: {data_dict['__key__']}",
                rank0_only=False,
            )
            return None
        chunk_start = int(data_dict["chunk_start_frame"])
        chunk_end = int(data_dict["chunk_end_frame"])

        # Resize video frames if size is specified. This computes a scaling ratio that fits the
        # video within the target size bounds while preserving the original aspect ratio.
        # The resize transform is applied during decoding via VideoDecoder's transforms parameter.
        if self.perform_resize:
            img_size = obtain_augmentation_size(data_dict, {"size": self.size})
            assert isinstance(img_size, (tuple, omegaconf.listconfig.ListConfig)), (
                f"Arg size in resize should be a tuple, get {type(img_size)}, {img_size}"
            )
            img_w, img_h = img_size
            orig_w, orig_h = meta_dict["width"], meta_dict["height"]

            # Compute uniform scaling ratio to fit video within target bounds (aspect-ratio preserving)
            scaling_ratio = min((img_w / orig_w), (img_h / orig_h))
            target_size = (int(scaling_ratio * orig_h + 0.5), int(scaling_ratio * orig_w + 0.5))

            assert target_size[0] <= img_h and target_size[1] <= img_w, (
                f"Resize error. orig {(orig_w, orig_h)} desire {img_size} compute {target_size}"
            )
            transform = [Resize(target_size)]
            output_spatial_shape = target_size
        else:
            transform = None
            output_spatial_shape = (meta_dict["height"], meta_dict["width"])

        audio_time_range: tuple[float, float] | None = None

        # Adding try-expcept because some of the data is bad and video decoding call fail.
        try:
            video_decoder = VideoDecoder(
                video,
                seek_mode=self.seek_mode,
                num_ffmpeg_threads=self.video_decode_num_threads,
                transforms=transform,
            )
            decoder_len = len(video_decoder)

            # Clamp the chunk range to what the decoder actually has.
            chunk_start_clamped = max(0, min(chunk_start, decoder_len))
            chunk_end_clamped = max(chunk_start_clamped, min(chunk_end, decoder_len))
            if chunk_end_clamped <= chunk_start_clamped:
                log.warning(
                    f"VideoParsingChunkedFrames: empty chunk after clamping. "
                    f"chunk=[{chunk_start},{chunk_end}), decoder_len={decoder_len}, "
                    f"url: {data_dict['__url__']}, key: {data_dict['__key__']}",
                    rank0_only=False,
                )
                del video_decoder
                return None

            stride = self._chunk_stride(chunk_end_clamped - chunk_start_clamped)
            frame_indices = np.arange(chunk_start_clamped, chunk_end_clamped, stride).tolist()

            # Align frame count to the active VAE temporal contract.
            # causal_vae=True: 1+4N (causal VAE, e.g. Wan 2.2).
            # causal_vae=False: UniAE chunk/pad alignment if configured; otherwise 4N.
            num_video_frames = min(len(frame_indices), self.max_num_frames)
            if self.causal_vae:
                N = (num_video_frames - 1) // 4
                num_video_frames = 1 + 4 * N
            else:
                if self.uniae_chunk_frames is not None:
                    num_video_frames = self._align_uniae_num_video_frames(num_video_frames, output_spatial_shape)
                else:
                    N = num_video_frames // 4
                    num_video_frames = 4 * N
            if num_video_frames < 1:
                log.warning(
                    f"VideoParsingChunkedFrames: chunk too short for stride. "
                    f"chunk=[{chunk_start_clamped},{chunk_end_clamped}), stride={stride}, "
                    f"url: {data_dict['__url__']}, key: {data_dict['__key__']}",
                    rank0_only=False,
                )
                del video_decoder
                return None
            frame_indices = frame_indices[:num_video_frames]

            frame_batch = video_decoder.get_frames_at(frame_indices)
            video_frames = frame_batch.data  # [T,C,H,W]
            video_frames = video_frames.permute(1, 0, 2, 3)  # [C,T,H,W]  (T = num_video_frames)
            if self.extract_audio:
                audio_time_range = self._get_audio_time_range(
                    video_fps=meta_dict["framerate"],
                    frame_indices=frame_indices,
                    frame_stride=stride,
                    frame_end_exclusive=chunk_end_clamped,
                    first_frame_pts_seconds=float(frame_batch.pts_seconds[0].item()),
                    last_frame_pts_seconds=float(frame_batch.pts_seconds[-1].item()),
                )

            del video_decoder
        except Exception as e:
            log.warning(
                f"Failed to decode video. url: {data_dict['__url__']}, key: {data_dict['__key__']}, error: {e}",
                rank0_only=False,
            )
            return None

        video_info = {
            "frame_start": frame_indices[0],
            "frame_end": frame_indices[-1],
            "num_frames": len(frame_indices),
            "video": video_frames,
            "fps": meta_dict["framerate"],
            "conditioning_fps": meta_dict["framerate"] / stride,
            "n_orig_video_frames": num_video_frames,
        }

        # Extract audio for the same time range as the chunk's video frames.
        if self.extract_audio:
            if audio_time_range is not None:
                audio_time_range = self._audio_decode_time_range(
                    audio_time_range,
                    audio_timeline_is_window_relative,
                )
            audio_chunk = (
                None
                if audio_time_range is None
                else self._extract_audio_chunk(
                    audio_bytes=audio_bytes,
                    start_seconds=audio_time_range[0],
                    stop_seconds=audio_time_range[1],
                )
            )
            if audio_chunk is not None:
                video_info["sound"] = audio_chunk
            else:
                video_info["sound"] = None
                if audio_source != "original":
                    log.warning(
                        f"Selected {audio_source!r} audio produced no sound. "
                        f"url: {data_dict.get('__url__')}, key: {data_dict.get('__key__')}",
                        rank0_only=False,
                    )
            # Always include audio_sample_rate when extract_audio is enabled,
            # even if audio extraction failed, so the collate function has a
            # consistent set of keys across all samples in the batch.
            video_info["audio_sample_rate"] = self.audio_sample_rate
        elif self.emit_placeholder_sound:
            video_info["sound"] = None
            video_info["audio_sample_rate"] = self.audio_sample_rate

        data_dict[self.video_key] = video_info

        # Retain metadata only when a downstream audio-caption stage still needs it.
        if not self.keep_metas:
            data_dict.pop(self.meta_key, None)
        # Drop the chunk range markers now that the chunk has been decoded.
        data_dict.pop("chunk_start_frame", None)
        data_dict.pop("chunk_end_frame", None)

        return data_dict
