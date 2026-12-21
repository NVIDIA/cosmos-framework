# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lazy SFT source of checksum-pinned, text-only agent segments."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from cosmos_framework.posttrain.schema import RecordedSegment, RecordedSFTTarget
from cosmos_framework.posttrain.utils.identity import canonical_json_sha256

RECORDED_SFT_PROTOCOL = "posttrain.recorded-sft.v1"


def recorded_content_identity(token_ids: Sequence[int], tokenizer_sha256: str) -> str:
    """Identity of encoded context, independent of routing, logprobs and the selected loss mask."""
    return canonical_json_sha256(
        {"token_ids": list(token_ids), "tokenizer": tokenizer_sha256}, context="recorded SFT context"
    )


class RecordedSFTDataset:
    """The manifest pins every original segment; the production packer verifies bytes when loading it."""

    rows: list[RecordedSFTTarget]
    fingerprint: str

    def __init__(self, manifest_path: str) -> None:
        document = json.loads(Path(manifest_path).read_text())
        if document["protocol"] != RECORDED_SFT_PROTOCOL:
            raise ValueError(f"{manifest_path}: unsupported recorded SFT protocol")
        if document["media_policy"] != "no_published_media_payloads":
            raise ValueError(f"{manifest_path}: recorded SFT requires text-only publication inventories")
        self.rows = []
        for index, row in enumerate(document["rows"]):
            recording = RecordedSegment(
                **{
                    **row["recording"],
                    "excluded_spans": tuple(tuple(span) for span in row["recording"]["excluded_spans"]),
                }
            )
            if (
                not Path(recording.directory).is_absolute()
                or recording.failed
                or recording.tokens < 2
                or recording.trained_tokens < 1
            ):
                raise ValueError(f"{manifest_path}: row {index} is not a complete trainable segment")
            if not isinstance(row["item"], str) or not row["item"]:
                raise ValueError(f"{manifest_path}: row {index} has no task identity")
            self.rows.append(
                RecordedSFTTarget(recording, document["tokenizer_sha256"], row["content_sha256"], row["item"])
            )
        if not self.rows:
            raise ValueError(f"{manifest_path}: no recorded SFT rows")
        self.fingerprint = canonical_json_sha256(document, context="recorded SFT manifest")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> RecordedSFTTarget:
        return self.rows[index]

    def cursor_fingerprint(self) -> str:
        return self.fingerprint
