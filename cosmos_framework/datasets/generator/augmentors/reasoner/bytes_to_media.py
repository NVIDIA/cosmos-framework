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

"""Augmentors for handling video loading from pickled bytes.
Copied from projects/cosmos/reason1/datasets/augmentors/bytes_to_media.py
Changes:
    1: fully support start frame end frame, s.t. we could remove the  projects/cosmos/reason1/datasets/augmentors/bytes_to_media.py class for predict2 video support
    2: add processor in init, as we need to read the processing config during the video decoding process
"""

import io
import pickle as pkl
from typing import Dict, Optional

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchcodec.decoders import AudioDecoder, VideoDecoder

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.decoders.torchcodec_video import probe_video
from cosmos_framework.data.generator.processors.video_preprocess import tensor_to_pil_images
from cosmos_framework.data.reasoner.processors.qwen3vl_processor import Qwen3VLProcessor
from cosmos_framework.data.reasoner.processors.source_video_timing import (
    SOURCE_VIDEO_TIMING_KEY,
    require_source_pts_processor,
    validate_source_video_timing,
    validate_video_timestamp_mode,
)
from cosmos_framework.data.reasoner.processors.video_source_metadata import VIDEO_METADATA_KEY
from cosmos_framework.datasets.generator.reasoner.media_presentation import (
    MEDIA_POLICIES,
    MediaPresentationPolicy,
    processor_media_defaults,
)
from cosmos_framework.datasets.generator.reasoner.video_decoder_qwen import (
    VideoDecodeTimeoutError,
    VideoTemporalMode,
    _video_decoder_qwen_func,
    decode_presented_video,
)
from cosmos_framework.runtime.logging import log

# A media key's extension decides whether it is decoded as a video or an image; only a key whose extension is not
# listed falls back to the name rules (see BytesToMedia._is_video_key and _is_image_key). Adding an extension here
# changes how such keys decode, so check the data (and any offline pack epoch measured with the old lists) first.
_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4",)
_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")


def _extension_media_kind(name: str) -> str | None:
    """Return "video" or "image" from the key's extension, or None when the extension is not a known one."""
    name_lower = name.lower()
    if name_lower.endswith(_VIDEO_EXTENSIONS):
        return "video"
    if name_lower.endswith(_IMAGE_EXTENSIONS):
        return "image"
    return None


class BytesToMedia(Augmentor):
    """
    Converts PKL bytes stored in a data dictionary into media.

    Handles input formats for the specified input key:
        A dictionary mapping media names (str) to bytes objects.

    The output format is a dictionary mapping names to their respective decoded objects:
    Input dict[str, bytes | decoded audio] -> Output dict[str, torch.Tensor | np.ndarray | PIL.Image]

    Corrupted or non-decodable bytes are skipped with a warning. Encoded audio
    is decoded to a mono 16 kHz waveform for the downstream audio processor.
    """

    def __init__(
        self,
        input_key: str = "media",
        output_key: str = "media",
        min_fps_thres: int = 4,
        max_fps_thres: float = 60.0,
        target_fps: float = 4.0,
        min_video_token_length: int = 16,
        max_video_token_length: int = 8192,
        max_video_frames: int | None = None,
        num_threads: int = 0,
        random_augmentation: bool = False,
        is_input_pickle_byptes: bool = True,
        use_start_frame_end_frame: bool = False,
        frame_count_random_range: Optional[list[int]] = None,
        processor: Qwen3VLProcessor = None,
        extract_audio: bool = False,
        audio_sample_rate: int = 16_000,
        video_timestamp_mode: str = "qwen_index",
        video_temporal_mode: VideoTemporalMode = "native",
        decoding_timeout: int = 60,
        raise_on_decode_timeout: bool = False,
        media_policy: str = "budget",
        total_decoding_timeout: int | None = None,
        video_fps: float | None = None,
        video_total_tokens: int | None = None,
        video_max_frames: int | None = None,
        video_min_frames: int | None = None,
        video_min_pair_tokens: int | None = None,
    ) -> None:
        """
        Args:
            input_key (str): Key in the data_dict containing video/image data.
            output_key (str): Key to store the resulting video frame tensors or PIL images.
            min_fps_thres (int): Minimum FPS threshold for video decoding.
            max_fps_thres (int): Maximum FPS threshold for video decoding.
            target_fps (float): Target FPS for video decoding.
            min_video_token_length (int): Minimum token length for video decoding.
            max_video_token_length (int): Maximum token length for video decoding.
            num_threads (int): Number of threads for video decoding.
            random_augmentation (bool): Whether to apply random augmentation during decoding.
            is_input_pickle_byptes (bool): Whether the input key is in the data_dict instead of pkl files. (For cosmos predict2 videos)
            use_start_frame_end_frame (bool): Whether to use start_frame and end_frame to decode the video. (For cosmos predict2 videos)
            frame_count_random_range (list[int], optional): Random frame count range. Defaults to None.
            extract_audio (bool): Whether to decode the audio stream from video containers.
            audio_sample_rate (int): Target sample rate for decoded mono audio.
            decoding_timeout (int): Maximum wait for decoding one chunk of video frames, in seconds.
            raise_on_decode_timeout (bool): Keep resource failures out of immutable packing catalogs.
            media_policy (str): "budget" decodes every video here, sized by the per-sample budget. "per_item" decodes
                every video here by one rule, the processor's saved config (``processor_media_defaults``: its fps,
                frame limits and pixel budget of all frames together), frames shrunk while decoding; the budget and
                fps-filter options above then do not apply to videos (num_threads and the timeouts still do). Images
                are decoded as always and left to
                the processor, which applies the same config to them. A vLLM server loading the same checkpoint
                shows the model the same media (set its engine video fps to the config's).
            total_decoding_timeout (int, optional): Maximum wait for decoding one whole video, in seconds, on top of
                the per-chunk limit; None bounds only the chunks.
            video_fps .. video_min_pair_tokens: per_item only. ``MediaPresentationPolicy`` video fields; None (the
                default) takes the config's value, a value applies to every video alike and in training only.
        """
        validate_video_timestamp_mode(video_timestamp_mode)
        if media_policy not in MEDIA_POLICIES:
            raise ValueError(f"media_policy must be one of {MEDIA_POLICIES}, got {media_policy!r}")
        if media_policy == "per_item":
            unsupported = {
                "use_start_frame_end_frame": use_start_frame_end_frame,
                "random_augmentation": random_augmentation,
                "frame_count_random_range": frame_count_random_range is not None,
                "video_timestamp_mode != 'qwen_index'": video_timestamp_mode != "qwen_index",
                "video_temporal_mode != 'native'": video_temporal_mode != "native",
            }
            enabled = [name for name, value in unsupported.items() if value]
            if enabled:
                raise ValueError(f"media_policy='per_item' does not support: {', '.join(enabled)}")
            if not getattr(processor, "use_smart_resize", False):
                raise ValueError("media_policy='per_item' needs a Qwen-style processor that smart-resizes media")
            defaults = processor_media_defaults(processor)
            if defaults is None:
                raise ValueError(
                    "media_policy='per_item' reads its video rule from the processor's saved config, which this "
                    "processor does not expose (processor.processor.video_processor.size, fps, min_frames, max_frames)"
                )
            given = {
                "video_fps": video_fps,
                "video_total_tokens": video_total_tokens,
                "video_max_frames": video_max_frames,
                "video_min_frames": video_min_frames,
                "video_min_pair_tokens": video_min_pair_tokens,
            }
            self.per_item_policy: MediaPresentationPolicy | None = MediaPresentationPolicy(
                **{**defaults, **{name: value for name, value in given.items() if value is not None}}
            )
        else:
            self.per_item_policy = None
        self.media_policy = media_policy
        if decoding_timeout <= 0:
            raise ValueError("decoding_timeout must be positive")
        if total_decoding_timeout is not None and total_decoding_timeout <= 0:
            raise ValueError("total_decoding_timeout must be positive when set")
        self.video_timestamp_mode: str = video_timestamp_mode
        if video_timestamp_mode == "source_pts":
            require_source_pts_processor(processor)
            if extract_audio:
                raise ValueError("source_pts does not support audio extraction")
        self.input_key = input_key
        self.output_key = output_key
        if video_temporal_mode not in ("native", "framewise"):
            raise ValueError(f"Unsupported video_temporal_mode: {video_temporal_mode!r}")
        self.video_decoder_params = {
            "min_fps_thres": min_fps_thres,
            "max_fps_thres": max_fps_thres,
            "target_fps": target_fps,
            "min_video_token_length": min_video_token_length,
            "max_video_token_length": max_video_token_length,  # per sample; _get_decoder_params splits it across videos
            "max_video_frames": max_video_frames,
            "num_threads": num_threads,
            "random_augmentation": random_augmentation,
            "frame_count_random_range": frame_count_random_range,
            "video_temporal_mode": video_temporal_mode,
            "decoding_timeout": decoding_timeout,
            "raise_on_decode_timeout": raise_on_decode_timeout,
            "total_decoding_timeout": total_decoding_timeout,
        }
        self.is_input_pickle_byptes = is_input_pickle_byptes
        self.use_start_frame_end_frame = use_start_frame_end_frame
        self.processor = processor
        self.extract_audio = extract_audio
        self.audio_sample_rate = audio_sample_rate
        self.video_decoder_params["video_timestamp_mode"] = video_timestamp_mode

    def _is_video_key(self, name: str) -> bool:
        """Returns whether the media key will be decoded as video.

        The extension decides first: a key with an image extension is an image even when its name contains "video"
        (for example frames of a ``..._videotrack_..._image_0.jpg`` tracking sample), since decoding it as video
        would give a one-frame video where the conversation refers to an image. Only a key without a known extension
        is classified by its name.
        """
        kind = _extension_media_kind(name)
        if kind is not None:
            return kind == "video"
        name_lower = name.lower()
        if self.use_start_frame_end_frame:
            return "video" in name_lower or ".mp4" in name_lower
        control_video_names = (
            "control_input_world_scenario",
            "control_input_seg",
            "control_input_blur",
            "control_input_depth",
            "control_input_edge",
        )
        return "video" in name_lower or ".mp4" in name_lower or name_lower in control_video_names

    @staticmethod
    def _is_image_key(name: str) -> bool:
        """Returns whether a key that is not a video key is decoded as an image: by extension, else by name."""
        kind = _extension_media_kind(name)
        if kind is not None:
            return kind == "image"
        name_lower = name.lower()
        return "image" in name_lower or ".jpg" in name_lower or ".jpeg" in name_lower or ".png" in name_lower

    @staticmethod
    def _is_audio_key(name: str) -> bool:
        """Return whether a media key denotes an audio clip."""
        name_lower = name.lower()
        return "audio" in name_lower or "sound" in name_lower or name_lower.endswith((".wav", ".flac", ".mp3"))

    def _bytes_to_audio_waveform(
        self,
        media_bytes: bytes,
        identifier: str,
        start_frame: int | None = None,
        end_frame: int | None = None,
    ) -> torch.Tensor | None:
        """Decode standalone audio or a video audio stream to mono 16 kHz."""
        try:
            decoder = AudioDecoder(
                media_bytes,
                sample_rate=self.audio_sample_rate,
                num_channels=1,
            )
            if start_frame is not None and end_frame is not None:
                video_metadata = VideoDecoder(
                    media_bytes, num_ffmpeg_threads=self.video_decoder_params["num_threads"]
                ).metadata
                samples = decoder.get_samples_played_in_range(
                    start_seconds=start_frame / video_metadata.average_fps,
                    stop_seconds=end_frame / video_metadata.average_fps,
                )
            else:
                samples = decoder.get_all_samples()
            return samples.data.squeeze(0).contiguous()
        except Exception as e:
            log.warning(f"Skipping audio for '{identifier}': Error decoding media bytes: {e}")
            return None

    def _probe_video_duration_seconds(
        self,
        video_bytes: bytes,
        identifier: str,
        start_frame: int | None = None,
        end_frame: int | None = None,
    ) -> float | None:
        """Probe the effective video duration in seconds used for proportional budget allocation."""
        try:
            metadata = probe_video(video_bytes, num_threads=self.video_decoder_params["num_threads"])
            frame_count = (
                max(end_frame - start_frame, 0)
                if start_frame is not None and end_frame is not None
                else metadata.num_frames
            )
            video_fps = metadata.average_fps
            if frame_count <= 0 or video_fps <= 0:
                return None
            return frame_count / video_fps
        except Exception as e:
            log.warning(f"Could not probe video duration for '{identifier}': {e}")
            return None

    def _get_video_durations(self, data: dict, data_dict: Dict) -> dict[str, float]:
        """Return per-video durations in seconds, or an empty dict if any probe fails."""
        start_frame = data_dict.get("start_frame")
        end_frame = data_dict.get("end_frame")
        video_durations: dict[str, float] = {}
        video_names = [name for name, item in data.items() if isinstance(item, bytes) and self._is_video_key(name)]

        for name in video_names:
            duration_seconds = self._probe_video_duration_seconds(
                data[name],
                identifier=f"{self.input_key}['{name}']",
                start_frame=start_frame,
                end_frame=end_frame,
            )
            if duration_seconds is None or duration_seconds <= 0:
                return {}
            video_durations[name] = duration_seconds

        return video_durations

    def _get_decoder_params(
        self,
        video_count: int,
        video_duration: float | None = None,
        total_video_duration: float | None = None,
    ) -> dict:
        """Scale the decoder pixel budget by video count, weighted by video duration when available."""
        decoder_params = dict(self.video_decoder_params)
        if video_count <= 1:
            return decoder_params

        max_video_token_length = decoder_params["max_video_token_length"]
        min_video_token_length = decoder_params["min_video_token_length"]
        if video_duration is not None and total_video_duration:
            scaled_video_token_length = round(max_video_token_length * video_duration / total_video_duration)
        else:
            scaled_video_token_length = max_video_token_length // video_count

        decoder_params["max_video_token_length"] = max(
            min_video_token_length,
            scaled_video_token_length,
        )
        return decoder_params

    def _bytes_to_video_frames(
        self,
        video_bytes: bytes,
        identifier: str = "video",
        start_frame: int | None = None,
        end_frame: int | None = None,
        video_count: int = 1,
        video_duration: float | None = None,
        total_video_duration: float | None = None,
    ) -> Optional[Dict]:
        """Converts video bytes to video frame tensors using the video decoder."""
        try:
            result = _video_decoder_qwen_func(
                key=f"{identifier}.mp4",  # Add .mp4 extension for the decoder
                data=video_bytes,
                processor=self.processor,
                start_frame=start_frame,
                end_frame=end_frame,
                **self._get_decoder_params(
                    video_count,
                    video_duration=video_duration,
                    total_video_duration=total_video_duration,
                ),
            )
            if result is None:
                if self.video_timestamp_mode == "source_pts":
                    raise ValueError("source_pts decoder returned no frames or timing record")
                log.warning(f"Skipping item '{identifier}': Video decoder returned None.")
                return None
            if self.video_timestamp_mode == "source_pts":
                validate_source_video_timing(result.get(SOURCE_VIDEO_TIMING_KEY), result["videos"].shape[1])
            result["videos"] = tensor_to_pil_images(
                result["videos"], channels_first=True
            )  # 3,T,H,W -> list of PIL images
            return result
        except VideoDecodeTimeoutError:
            # A timeout depends on worker load, not on the source row. Packed
            # preprocessing must stop rather than seal a different sample set.
            raise
        except Exception as e:
            if self.video_timestamp_mode == "source_pts":
                raise ValueError(f"source_pts failed to decode and align video {identifier!r}") from e
            log.warning(f"Skipping item '{identifier}': Error decoding video bytes: {e}")
            return None

    def _bytes_to_video_frames_per_item(self, video_bytes: bytes, identifier: str) -> Optional[Dict]:
        """Decode one video by the processor config's rule (``media_policy="per_item"``); frames shrink while decoding."""
        try:
            result = decode_presented_video(
                identifier,
                video_bytes,
                self.processor,
                self.per_item_policy,
                num_threads=self.video_decoder_params["num_threads"],
                decoding_timeout=self.video_decoder_params["decoding_timeout"],
                raise_on_decode_timeout=self.video_decoder_params["raise_on_decode_timeout"],
                total_decoding_timeout=self.video_decoder_params["total_decoding_timeout"],
            )
        except VideoDecodeTimeoutError:
            # A timeout depends on worker load, not on the source row; see _bytes_to_video_frames.
            raise
        except Exception as e:
            log.warning(f"Skipping item '{identifier}': Error decoding video bytes: {e}")
            return None
        if result is None:
            log.warning(f"Skipping item '{identifier}': video decoding timed out.")
            return None
        result["videos"] = tensor_to_pil_images(result["videos"], channels_first=True)  # [C,T,H,W] -> PIL frames
        return result

    def _perhaps_unpickle_image_bytes(self, image_bytes: bytes) -> bytes:
        """Unpickles the image bytes if it's double-pickled."""
        if image_bytes[:3] == b"\x80\x04\x95":
            nested_data = pkl.loads(image_bytes)
            if isinstance(nested_data, dict) and "image" in nested_data:
                image_bytes = nested_data["image"]
            else:
                image_bytes = nested_data
        return image_bytes

    def _bytes_to_pil(self, image_bytes: bytes, identifier: str = "image") -> Optional[Image.Image]:
        """Converts a single bytes object to a PIL Image."""
        image_bytes = self._perhaps_unpickle_image_bytes(image_bytes)
        try:
            with io.BytesIO(image_bytes) as stream:
                img = Image.open(stream)
                img.load()  # Verify the image data
                return img.convert("RGB")  # Convert to standard RGB format
        except UnidentifiedImageError:
            log.warning(f"Skipping item '{identifier}': Cannot identify image file from bytes.")
        except Exception as e:
            log.warning(f"Skipping item '{identifier}': Error decoding image bytes: {e}")
        return None

    def __call__(self, data_dict: Dict) -> Dict:
        """
        Processes the data_dict to convert video/image bytes to their respective formats.

        Args:
            data_dict (Dict): The input data dictionary.

        Returns:
            Dict: The modified data dictionary with video frame tensors and/or PIL images.
        """
        input_key = self.input_key
        output_key = self.output_key

        if input_key not in data_dict:
            log.debug(
                f"Input key '{input_key}' not found in data_dict. Skipping BytesToMedia. Available keys: {data_dict.keys()}"
            )
            return data_dict

        raw = data_dict[input_key]
        if self.is_input_pickle_byptes:
            if isinstance(raw, bytes):
                # Old webdataset (<1.0.2): .pkl files not auto-decoded, raw bytes arrive here
                data = pkl.loads(raw)
            elif isinstance(raw, dict):
                # New webdataset (>=1.0.2): basichandlers runs as default post-handler,
                # auto-decoding .media.pkl before this augmentor — use directly
                data = raw
            else:
                raise ValueError(f"Input key '{input_key}' has unexpected type {type(raw)}; expected bytes or dict.")
        else:
            data = raw
        output_data = {}

        if isinstance(data, dict):
            if self.video_timestamp_mode == "source_pts" and any(self._is_audio_key(name) for name in data):
                raise ValueError("source_pts does not support audio media")
            video_count = sum(1 for name, item in data.items() if isinstance(item, bytes) and self._is_video_key(name))
            per_item = self.media_policy == "per_item"
            video_durations = self._get_video_durations(data, data_dict) if video_count > 1 and not per_item else {}
            total_video_duration = sum(video_durations.values()) if video_durations else None
            for name, item in data.items():
                if isinstance(item, bytes):
                    # Determine if this is video or image based on the key name
                    if self._is_video_key(name) and per_item:
                        # One rule for every video, from the processor's saved config; no per-sample budget.
                        result = self._bytes_to_video_frames_per_item(item, identifier=f"{input_key}['{name}']")
                        if result:
                            if self.extract_audio:
                                audio = self._bytes_to_audio_waveform(
                                    item,
                                    identifier=f"{input_key}['{name}']",
                                )  # [N_audio] or None
                                if audio is not None:
                                    result["audio"] = audio  # [N_audio]
                            output_data[name] = result
                    elif self._is_video_key(name) and not self.use_start_frame_end_frame:
                        # Decode as video
                        result = self._bytes_to_video_frames(
                            item,
                            identifier=f"{input_key}['{name}']",
                            video_count=video_count,
                            video_duration=video_durations.get(name),
                            total_video_duration=total_video_duration,
                        )
                        if result:
                            if self.extract_audio:
                                audio = self._bytes_to_audio_waveform(
                                    item,
                                    identifier=f"{input_key}['{name}']",
                                )
                                if audio is not None:
                                    result["audio"] = audio
                            output_data[name] = result
                    elif self._is_video_key(name) and self.use_start_frame_end_frame:
                        assert "start_frame" in data_dict.keys() and "end_frame" in data_dict.keys(), (
                            f"start_frame and end_frame are not in data_dict.keys(): {data_dict.keys()}"
                        )
                        start_frame = data_dict["start_frame"]
                        end_frame = data_dict["end_frame"]
                        result = self._bytes_to_video_frames(
                            item,
                            identifier=f"{input_key}['{name}']",
                            start_frame=start_frame,
                            end_frame=end_frame,
                            video_count=video_count,
                            video_duration=video_durations.get(name),
                            total_video_duration=total_video_duration,
                        )
                        if result:
                            if self.extract_audio:
                                audio = self._bytes_to_audio_waveform(
                                    item,
                                    identifier=f"{input_key}['{name}']",
                                    start_frame=start_frame,
                                    end_frame=end_frame,
                                )
                                if audio is not None:
                                    result["audio"] = audio
                                    if VIDEO_METADATA_KEY in result:
                                        result["audio_start_seconds"] = start_frame / result[VIDEO_METADATA_KEY]["fps"]
                            output_data[name] = result

                    elif self._is_image_key(name):
                        # Decode as image
                        result = self._bytes_to_pil(item, identifier=f"{input_key}['{name}']")
                        if result:
                            output_data[name] = result
                    elif self._is_audio_key(name):
                        audio = self._bytes_to_audio_waveform(
                            item,
                            identifier=f"{input_key}['{name}']",
                        )
                        if audio is not None:
                            output_data[name] = audio
                    else:
                        log.warning(
                            f"Skipping item with key '{name}' in '{input_key}': Key does not contain 'video', '.mp4', '.jpg', '.jpeg', '.png', or 'image'."
                        )
                elif self._is_audio_key(name) and isinstance(item, np.ndarray | torch.Tensor):
                    # Preserve already-decoded waveforms for custom/in-memory datasets.
                    output_data[name] = item
                else:
                    log.warning(f"Skipping item with key '{name}' in '{input_key}': Expected bytes, got {type(item)}.")
        else:
            raise ValueError(
                f"Input key '{input_key}' has unsupported type {type(data)}. "
                f"Expected dict[str, bytes] for video/image data."
            )

        # Add the processed data and optionally remove the input key
        data_dict[output_key] = output_data
        if input_key != output_key:
            del data_dict[input_key]

        return data_dict
