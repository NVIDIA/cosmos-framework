# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CP pack ownership: the contract between an offline-pack loader and the reasoner executor.

Every rank of a context-parallel group of size ``C`` reads the group's pack stream, but only one rank builds
each step's pack: the owner of stream step ``t`` is CP rank ``t % C``, where ``t`` counts from the start of the
stream (not from a checkpoint). The owner's batch is the pack, its pixel rows laid out rank by rank for the
group; every other rank's batch is a placeholder that carries the step and the loader's bookkeeping but no
model inputs. At each step the executor has the owner send the group the pack's text and each rank its pixel
rows. A pack is therefore built once per CP group, and the stream needs no particular length or layout.
"""

# The stream step of an owned pack or a placeholder, which names its owner.
CP_PACK_STEP_KEY = "cp_pack_step"
# Marks a placeholder: a step this rank does not own.
CP_PACK_PLACEHOLDER_KEY = "cp_pack_placeholder"


def cp_pack_owner(step: int, context_parallel_size: int) -> int:
    """The CP rank that builds and sends the pack of stream step ``step``."""
    if step < 0 or context_parallel_size < 1:
        raise ValueError(f"Invalid stream step {step} or CP size {context_parallel_size}")
    return step % context_parallel_size
