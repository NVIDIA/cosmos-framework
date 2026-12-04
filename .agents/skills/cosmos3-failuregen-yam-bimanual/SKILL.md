---
name: cosmos3-failuregen-yam-bimanual
description: >
  Generate candidate dual-arm YAM robot video continuations with a
  post-trained Cosmos3-Nano forward-dynamics model. Use for FailureGen,
  donor-to-host action transfer, handover drops, pickup misses, pickup slips,
  robot failure video generation, and review of generated failure candidates.
---

# Cosmos 3 FailureGen for YAM bimanual robots

This skill is the recipe. Read and follow [README.md](README.md) in this
directory before changing checkpoints, framework revisions, donor/host pairs,
actions, or seeds. The application package, configuration, tests, guides, and
preview media referenced by the recipe are bundled under `assets/`.

Use the pinned public inference bundle and the compatible framework revision in
the recipe. The reference configuration uses four GB200 GPUs. Review generated
outcomes before assigning failure labels or using clips as training data.
