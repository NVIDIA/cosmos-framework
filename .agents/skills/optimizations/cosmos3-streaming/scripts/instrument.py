#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Build-time instrumentation for a disposable copy of the pinned OSS scheduler."""

import sys
from pathlib import Path


def instrument(source):
    # One image per update. The pinned opening segment ages exactly once per
    # append and survives transcript reconstruction. The first image has age 0.
    hook = "        rebuild_transcript_for_reprefill(request, self.encoder_cache_manager)"
    marker = """        logger.info(
            "REFILL_FRAME req=%s answered=%s frame=%d",
            request.request_id, discard_next_sample,
            max((s.age_chunks for s in request.session_history if s.pinned), default=0),
        )
"""
    terminal = "            # Tombstone the session id so a stale post-abort chunk ADD"
    done = """            logger.info("REFILL_DONE req=%s count=%d", request_id, request.reprefill_count)
"""
    # Leave the natural decision intact, including when the probe is disabled.
    original = """        if request.streaming_retention is not None and should_trigger_reprefill(
            request,
            request.streaming_retention,
            self._model_max_position,
        ):"""
    probe = """        diagnostic_reset = False
        if request.streaming_retention is not None and not request.reprefill_count and not output_folded:
            import os
            target = os.environ.get("COSMOS_SKILL_IDLE_RESET_AFTER")
            diagnostic_reset = target is not None and int(target) == max(
                (s.age_chunks for s in request.session_history if s.pinned), default=0
            )
            if diagnostic_reset:
                logger.info("REFILL_PROBE req=%s frame=%s", request.request_id, target)
        if request.streaming_retention is not None and (
            should_trigger_reprefill(request, request.streaming_retention, self._model_max_position)
            or diagnostic_reset
        ):"""
    for needle, replacement in ((hook, marker + hook), (terminal, done + terminal), (original, probe)):
        if source.count(needle) != 1:
            raise ValueError("Expected the pinned Cosmos streaming scheduler. Check the base image.")
        source = source.replace(needle, replacement)
    compile(source, "scheduler.py", "exec")
    return source


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass a scheduler.py path in the disposable build layer")
    path = Path(sys.argv[1])
    path.write_text(instrument(path.read_text()))
