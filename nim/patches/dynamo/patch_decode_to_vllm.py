# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Route Dynamo worker video URLs through vLLM's media pipeline.

Dynamo normally decodes video URLs before constructing a vLLM ``TokensPrompt``.
That bypasses vLLM's URL-derived UUID lookup and its selected video backend. This
adapter keeps URL-based videos unresolved in Dynamo and adds the small
tokenized-prompt bridge needed for vLLM to own UUID derivation, early processor
cache lookup, fetching, codec routing, and decoding.

The bridge lives with the Dynamo patches because ordinary vLLM chat requests
already take this path. Dynamo's native ``media_io_kwargs`` forwarding is
preserved. The temporary ``mm_processor_kwargs.cosmos3_mm_uuid`` compatibility key
is still accepted for one video and stripped before Hugging Face processing.

The patch is idempotent and fails closed when either pinned upstream file no
longer matches its expected pre-image.
"""

from importlib.util import find_spec
from pathlib import Path
import py_compile


DYNAMO_MARKER = "# Cosmos3: route URL video decoding through vLLM"
VLLM_MARKER = "# Cosmos3: resolve Dynamo tokenized video URLs in vLLM"

DYNAMO_HELPERS_ANCHOR = '''def mark_forwarded_mm_hashes_for_routing(
    mm_hashes: Sequence[str | None],
) -> list[str | None]:
'''

DYNAMO_HELPERS = '''COSMOS3_MM_UUID_KEY = "cosmos3_mm_uuid"
_COSMOS3_PRIVATE_MM_KEYS = (COSMOS3_MM_UUID_KEY,)


def _cosmos3_normalize_mm_uuid(value: str) -> str:
    """Return a collision-resistant fixed-width identity for the pinned vLLM."""
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _cosmos3_mm_meta(request: dict[str, Any]) -> dict[str, Any]:
    """Read processor kwargs from direct or router-mediated requests."""
    kwargs = request.get("mm_processor_kwargs")
    if kwargs is None:
        extra_args = request.get("extra_args")
        if isinstance(extra_args, dict):
            kwargs = extra_args.get("mm_processor_kwargs")
    return kwargs if isinstance(kwargs, dict) else {}


def _cosmos3_mm_uuid(request: dict[str, Any]) -> str | None:
    value = _cosmos3_mm_meta(request).get(COSMOS3_MM_UUID_KEY)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("cosmos3_mm_uuid must be a non-empty string")
    return value


def _cosmos3_strip_private(
    mm_processor_kwargs: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Drop transport metadata before hashing or HF processor construction."""
    if not isinstance(mm_processor_kwargs, dict):
        return mm_processor_kwargs
    cleaned = {
        key: value
        for key, value in mm_processor_kwargs.items()
        if key not in _COSMOS3_PRIVATE_MM_KEYS
    }
    return cleaned or None


def _cosmos3_media_io_kwargs(request: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Read native per-modality media options from direct or routed requests."""
    media_io_kwargs = request.get("media_io_kwargs")
    if media_io_kwargs is None:
        extra_args = request.get("extra_args")
        if isinstance(extra_args, dict):
            media_io_kwargs = extra_args.get("media_io_kwargs")
    if media_io_kwargs is None:
        return {}
    if not isinstance(media_io_kwargs, dict):
        raise ValueError("media_io_kwargs must be an object")
    video_kwargs = media_io_kwargs.get("video")
    if video_kwargs is not None and not isinstance(video_kwargs, dict):
        raise ValueError("media_io_kwargs['video'] must be an object")
    return media_io_kwargs


def _cosmos3_unresolved_video_sources(video_items: list[Any]) -> list[str] | None:
    """Return URL-variant sources, or None when Dynamo must load the items."""
    sources = []
    for item in video_items:
        if not isinstance(item, dict):
            return None
        source = item.get(URL_VARIANT_KEY)
        if not isinstance(source, str) or not source:
            return None
        sources.append(source)
    return sources


'''

DYNAMO_VIDEO_ANCHOR = '''            video_items = mm_map.get(VIDEO_URL_KEY, [])
            if video_items:
                video_io_kwargs = _video_media_io_kwargs(request)
                videos = await self.video_loader.load_video_batch(
                    video_items, video_io_kwargs
                )
                if videos:
                    vllm_mm_data["video"] = videos[0] if len(videos) == 1 else videos
'''

DYNAMO_VIDEO_REPLACEMENT = '''            video_items = mm_map.get(VIDEO_URL_KEY, [])
            video_sources = _cosmos3_unresolved_video_sources(video_items)
            if video_items and video_sources is not None:
                # vLLM owns UUID lookup, fetch, codec routing, and decode.
                vllm_mm_data["video"] = video_sources
            elif video_items:
                # Preserve Dynamo's native path for decoded/non-URL media.
                video_io_kwargs = _video_media_io_kwargs(request)
                videos = await self.video_loader.load_video_batch(
                    video_items, video_io_kwargs
                )
                if videos:
                    vllm_mm_data["video"] = (
                        videos[0] if len(videos) == 1 else videos
                    )
'''

DYNAMO_PREPARE_ANCHOR = '''        mm_processor_kwargs = get_mm_processor_kwargs(request)
        request_for_prompt = dict(request)
'''

DYNAMO_PREPARE_REPLACEMENT = '''        mm_processor_kwargs = _cosmos3_strip_private(
            get_mm_processor_kwargs(request)
        )
        request_for_prompt = dict(request)
'''

DYNAMO_PROMPT_ANCHOR = '''        prompt_kwargs: dict[str, Any] = {
            "prompt_token_ids": self._expand_kimi_k3_pads(
                request["token_ids"],
                multi_modal_data,
            ),
            "multi_modal_data": multi_modal_data,
        }
'''

DYNAMO_PROMPT_REPLACEMENT = '''        # Keep the temporary explicit UUID protocol. URL-derived UUIDs are
        # intentionally left to vLLM's tokenized-video bridge below.
        cosmos3_uuid = _cosmos3_mm_uuid(request)
        if cosmos3_uuid is not None:
            video_items = (
                (request.get("multi_modal_data") or {}).get(VIDEO_URL_KEY, [])
            )
            if len(video_items) != 1:
                raise ValueError(
                    "cosmos3_mm_uuid supports exactly one video, "
                    f"got {len(video_items)}"
                )
            if not multi_modal_data or "video" not in multi_modal_data:
                raise ValueError("cosmos3_mm_uuid requires one video input")
            mm_uuids = dict(mm_uuids or {})
            mm_uuids["video"] = [_cosmos3_normalize_mm_uuid(cosmos3_uuid)]
        mm_processor_kwargs = _cosmos3_strip_private(mm_processor_kwargs)

        prompt_kwargs: dict[str, Any] = {
            "prompt_token_ids": self._expand_kimi_k3_pads(
                request["token_ids"],
                multi_modal_data,
            ),
            "multi_modal_data": multi_modal_data,
        }
        media_io_kwargs = _cosmos3_media_io_kwargs(request)
        if media_io_kwargs:
            prompt_kwargs["media_io_kwargs"] = media_io_kwargs
'''

VLLM_IMPORT_ANCHOR = '''from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY as mm_registry
'''

VLLM_IMPORT_REPLACEMENT = '''from vllm import envs
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY as mm_registry
'''

VLLM_MEDIA_IMPORT_ANCHOR = '''from vllm.multimodal.gpu_ipc_memory import maybe_init_mm_gpu_ipc_pool
from vllm.multimodal.parse import (
'''

VLLM_MEDIA_IMPORT_REPLACEMENT = '''from vllm.multimodal.gpu_ipc_memory import maybe_init_mm_gpu_ipc_pool
from vllm.multimodal.media import MediaConnector, derive_media_uuid
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.multimodal.parse import (
'''

VLLM_PROCESSOR_IMPORT_ANCHOR = '''from vllm.tokenizers import TokenizerLike
from vllm.utils.async_utils import make_async
'''

VLLM_PROCESSOR_IMPORT_REPLACEMENT = '''from vllm.tokenizers import TokenizerLike
from vllm.transformers_utils.processor import get_video_processor_cls_name
from vllm.utils.async_utils import make_async
'''

VLLM_METHOD_ANCHOR = '''    def _process_multimodal(
        self,
        prompt: list[int],
'''

VLLM_METHOD = '''    def _resolve_dynamo_video_sources(
        self,
        prompt: list[int],
        mm_data: MultiModalDataDict,
        mm_uuids: MultiModalUUIDDict | None,
        mm_processor: BaseMultiModalProcessor,
        mm_processor_kwargs: Mapping[str, object] | None,
        media_io_kwargs: Mapping[str, Mapping[str, object]],
        *,
        skip_mm_cache: bool,
    ) -> tuple[
        MultiModalDataDict,
        MultiModalUUIDDict | None,
        Mapping[str, Mapping[str, object]],
    ]:
        """Resolve URL videos supplied by Dynamo's tokenized-prompt adapter."""
        video_data = mm_data.get("video")
        if isinstance(video_data, str):
            video_items: list[Any] = [video_data]
        elif isinstance(video_data, (list, tuple)) and any(
            isinstance(item, str) for item in video_data
        ):
            video_items = list(video_data)
        else:
            return mm_data, mm_uuids, media_io_kwargs

        mm_config = self.model_config.get_multimodal_config()
        media_io_kwargs = (
            merge_media_io_kwargs(
                mm_config.media_io_kwargs,
                dict(media_io_kwargs),
            )
            or {}
        )

        resolved_mm_uuids = dict(mm_uuids or {})
        existing_video_uuids = resolved_mm_uuids.get("video")
        if existing_video_uuids is None:
            video_uuids: list[str | None] = [None] * len(video_items)
        else:
            video_uuids = list(existing_video_uuids)
            if len(video_uuids) != len(video_items):
                raise ValueError(
                    "If given, multi_modal_uuids['video'] must have the same "
                    "length as multi_modal_data['video']."
                )

        if envs.VLLM_UUID_AUTO_DERIVE:
            video_uuids = [
                derive_media_uuid(item)
                if uuid is None and isinstance(item, str)
                else uuid
                for item, uuid in zip(video_items, video_uuids)
            ]
        if any(uuid is not None for uuid in video_uuids):
            resolved_mm_uuids["video"] = video_uuids

        mm_uuid_items = parse_mm_uuids(resolved_mm_uuids or None)
        cached = [False] * len(video_items)
        cache = self._mm_processor_cache
        if (
            envs.VLLM_EARLY_UUID_LOOKUPS
            and not skip_mm_cache
            and cache is not None
        ):
            probe_items = mm_processor.info.parse_mm_data(
                {"video": [None] * len(video_items)}
            )
            probe_inputs = MMProcessorInputs(
                prompt,
                probe_items,
                mm_uuid_items,
                hf_processor_mm_kwargs=mm_processor_kwargs or {},
                media_io_kwargs=media_io_kwargs,
            )
            hashes = probe_inputs.get_mm_hashes(
                mm_processor.info.model_id,
                mm_config.mm_hasher_algorithm,
            ).get("video", [])
            if len(hashes) != len(video_items):
                raise RuntimeError(
                    "Video UUID hash count does not match unresolved inputs."
                )
            cached = [
                isinstance(item, str)
                and uuid is not None
                and cache.is_cached_item(mm_hash)
                for item, uuid, mm_hash in zip(video_items, video_uuids, hashes)
            ]

        connector = None
        video_processor = get_video_processor_cls_name(self.model_config)
        resolved_items = []
        for item, uuid, is_cached in zip(video_items, video_uuids, cached):
            if not isinstance(item, str):
                resolved_items.append(item)
            elif is_cached:
                resolved_items.append(None)
            else:
                if connector is None:
                    connector = MediaConnector(
                        media_io_kwargs=dict(media_io_kwargs),
                        allowed_local_media_path=(
                            self.model_config.allowed_local_media_path
                        ),
                        allowed_media_domains=(
                            self.model_config.allowed_media_domains
                        ),
                    )
                resolved_items.append(
                    connector.fetch_video(
                        item,
                        video_processor=video_processor,
                        uuid=uuid,
                    )
                )

        resolved_mm_data = dict(mm_data)
        resolved_mm_data["video"] = resolved_items
        return resolved_mm_data, resolved_mm_uuids or None, media_io_kwargs

'''

VLLM_CALL_ANCHOR = '''        mm_req_id = f"renderer{self.api_process_rank}-mm-{self._mm_req_counter.inc(1)}"

        mm_data_items = mm_processor.info.parse_mm_data(mm_data)
'''

VLLM_CALL_REPLACEMENT = '''        mm_req_id = f"renderer{self.api_process_rank}-mm-{self._mm_req_counter.inc(1)}"

        media_io_kwargs = dict(media_io_kwargs or {})
        mm_data, mm_uuids, media_io_kwargs = self._resolve_dynamo_video_sources(
            prompt,
            mm_data,
            mm_uuids,
            mm_processor,
            mm_processor_kwargs,
            media_io_kwargs,
            skip_mm_cache=skip_mm_cache,
        )
        mm_data_items = mm_processor.info.parse_mm_data(mm_data)
'''

DYNAMO_EDITS = (
    ("helpers", DYNAMO_HELPERS_ANCHOR, DYNAMO_HELPERS + DYNAMO_HELPERS_ANCHOR),
    ("pass unresolved video sources", DYNAMO_VIDEO_ANCHOR, DYNAMO_VIDEO_REPLACEMENT),
    ("strip private processor kwargs", DYNAMO_PREPARE_ANCHOR, DYNAMO_PREPARE_REPLACEMENT),
    ("forward UUID and media options", DYNAMO_PROMPT_ANCHOR, DYNAMO_PROMPT_REPLACEMENT),
)

VLLM_EDITS = (
    ("env import", VLLM_IMPORT_ANCHOR, VLLM_IMPORT_REPLACEMENT),
    ("media imports", VLLM_MEDIA_IMPORT_ANCHOR, VLLM_MEDIA_IMPORT_REPLACEMENT),
    ("processor import", VLLM_PROCESSOR_IMPORT_ANCHOR, VLLM_PROCESSOR_IMPORT_REPLACEMENT),
    ("tokenized video resolver", VLLM_METHOD_ANCHOR, VLLM_METHOD + VLLM_METHOD_ANCHOR),
    ("tokenized video resolver call", VLLM_CALL_ANCHOR, VLLM_CALL_REPLACEMENT),
)


def _patch_file(
    path: Path,
    edits: tuple[tuple[str, str, str], ...],
    marker: str,
    label: str,
) -> None:
    if not path.is_file():
        raise RuntimeError(f"[patch_decode_to_vllm] {label} target not found: {path}")

    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"[patch_decode_to_vllm] {label} already installed, skipping")
        return

    for name, anchor, replacement in edits:
        occurrences = text.count(anchor)
        if occurrences != 1:
            raise RuntimeError(
                f"[patch_decode_to_vllm] expected exactly one {label} '{name}' "
                f"anchor in {path}, found {occurrences}"
            )
        text = text.replace(anchor, replacement)

    path.write_text(text.rstrip() + f"\n\n{marker}\n", encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    print(f"[patch_decode_to_vllm] installed {label}: {path}")


def install_decode_to_vllm(request_processor: Path, renderer_base: Path) -> None:
    _patch_file(
        request_processor,
        DYNAMO_EDITS,
        DYNAMO_MARKER,
        "Dynamo URL forwarding",
    )
    _patch_file(
        renderer_base,
        VLLM_EDITS,
        VLLM_MARKER,
        "vLLM tokenized-video bridge",
    )


def _installed_paths() -> tuple[Path, Path]:
    dynamo_spec = find_spec("dynamo")
    dynamo_locations = (
        list(dynamo_spec.submodule_search_locations)
        if dynamo_spec is not None
        else []
    )
    dynamo_candidates = [
        Path(location) / "vllm" / "multimodal_utils" / "request_processor.py"
        for location in dynamo_locations
    ]
    request_processors = [path for path in dynamo_candidates if path.is_file()]

    vllm_spec = find_spec("vllm")
    vllm_locations = (
        list(vllm_spec.submodule_search_locations) if vllm_spec is not None else []
    )
    renderer_candidates = [
        Path(location) / "renderers" / "base.py" for location in vllm_locations
    ]
    renderers = [path for path in renderer_candidates if path.is_file()]

    if len(request_processors) != 1 or len(renderers) != 1:
        raise RuntimeError(
            "[patch_decode_to_vllm] expected one installed Dynamo request "
            f"processor and one vLLM renderer, found {request_processors or 'none'} "
            f"and {renderers or 'none'}"
        )
    return request_processors[0], renderers[0]


def main() -> None:
    install_decode_to_vllm(*_installed_paths())


if __name__ == "__main__":
    main()
