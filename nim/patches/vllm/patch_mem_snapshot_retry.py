# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Patch vllm/utils/mem_utils.py to retry ``mem_get_info`` on transient refusal.

On a unified-memory part the NVIDIA resource manager cannot always obtain the
physically contiguous kernel pages it needs once a large model is resident, and
returns ``NV_ERR_NO_MEMORY``. The first CUDA call in a fresh worker can trigger
context creation even when that call only queries memory. A bounded retry
allows a transient refusal to clear. Persistent failures still reach the
caller, and vLLM can report an undersized KV cache once the query succeeds.
"""

from importlib.util import find_spec
from pathlib import Path
import sys


def _vllm_root() -> Path:
    spec = find_spec("vllm")
    locations = None if spec is None else spec.submodule_search_locations
    if not locations:
        raise RuntimeError("Installed vLLM package was not found")
    return Path(next(iter(locations)))


PATH = _vllm_root() / "utils" / "mem_utils.py"
if not PATH.exists():
    raise RuntimeError(f"[patch_mem_snapshot_retry] target not found: {PATH}")

text = PATH.read_text()

OLD = (
    "        self.free_memory, self.total_memory = torch.accelerator.get_memory_info(device)"
)

NEW = (
    "        # Patched by Cosmos3: the RM can transiently refuse the contiguous\n"
    "        # kernel allocation that context creation needs on unified memory\n"
    "        # (NV_ERR_NO_MEMORY). mem_get_info allocates nothing, so retrying\n"
    "        # is safe; without it a single refusal kills the engine and masks\n"
    "        # the real error.\n"
    "        import logging as _cosmos3_logging\n"
    "        import time as _cosmos3_time\n"
    "        _cosmos3_log = _cosmos3_logging.getLogger(__name__)\n"
    "        _cosmos3_tries = 10\n"
    "        _cosmos3_backoff = 0.5\n"
    "        for _cosmos3_attempt in range(_cosmos3_tries):\n"
    "            try:\n"
    "                self.free_memory, self.total_memory = "
    "torch.accelerator.get_memory_info(device)\n"
    "                if _cosmos3_attempt:\n"
    "                    _cosmos3_log.warning(\n"
    "                        '[COSMOS3_BOOT] mem_get_info succeeded on attempt %d/%d '\n"
    "                        'after transient RM refusal; free=%.2f GiB',\n"
    "                        _cosmos3_attempt + 1, _cosmos3_tries,\n"
    "                        self.free_memory / (1024 ** 3),\n"
    "                    )\n"
    "                break\n"
    "            except Exception as _cosmos3_exc:\n"
    "                if _cosmos3_attempt == _cosmos3_tries - 1:\n"
    "                    _cosmos3_log.error(\n"
    "                        '[COSMOS3_BOOT] mem_get_info still refused after %d attempts',\n"
    "                        _cosmos3_tries,\n"
    "                    )\n"
    "                    raise\n"
    "                _cosmos3_hi = ''\n"
    "                try:\n"
    "                    with open('/proc/buddyinfo') as _cosmos3_bi:\n"
    "                        for _cosmos3_line in _cosmos3_bi:\n"
    "                            if 'Normal' in _cosmos3_line:\n"
    "                                _cosmos3_hi = ' '.join(_cosmos3_line.split()[-4:])\n"
    "                except OSError:\n"
    "                    pass\n"
    "                _cosmos3_log.warning(\n"
    "                    '[COSMOS3_BOOT] mem_get_info refused on attempt %d/%d (%s); '\n"
    "                    'high-order free blocks (o10..o13): %s; retrying in %.1fs',\n"
    "                    _cosmos3_attempt + 1, _cosmos3_tries, type(_cosmos3_exc).__name__,\n"
    "                    _cosmos3_hi or 'n/a', _cosmos3_backoff,\n"
    "                )\n"
    "                _cosmos3_time.sleep(_cosmos3_backoff)"
)

if "_cosmos3_attempt" in text:
    print("[patch_mem_snapshot_retry] already patched, skipping")
    sys.exit(0)

if OLD not in text:
    raise RuntimeError(
        "[patch_mem_snapshot_retry] expected vLLM pattern "
        f"(MemorySnapshot.measure mem_get_info call) not found in {PATH}; "
        "patch was not applied"
    )

PATH.write_text(text.replace(OLD, NEW))
print("[patch_mem_snapshot_retry] installed mem_get_info retry")
