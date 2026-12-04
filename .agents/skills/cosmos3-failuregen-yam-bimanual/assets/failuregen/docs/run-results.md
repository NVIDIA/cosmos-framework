# Review generated continuations

The recipe produces three candidate continuations from fixed motion transfers:
handover drop, pickup miss, and pickup slip. Use the side-by-side players to
compare each generated video with its recorded donor and host.

## What to inspect

- Does the video preserve a coherent host scene and plausible robot motion?
- Does the transferred motion produce the intended event, another event, or
  a successful continuation?
- Are the object and grippers visible at the relevant time?
- Is the result clear enough to label, or should it be marked uncertain or
  rejected because of visual artifacts?

The intended transfer name is not a ground-truth label for the generated video.
Assign labels from the observed event, using the
[annotation guide](annotation-format.md). Retain the conditioning actions,
source references, seed, and checkpoint/configuration hashes with each clip.

## Using reviewed clips downstream

Reviewed synthetic clips can be considered as additional training data for a
failure detector. Detector training and evaluation require a separate workflow
with independently reviewed labels, appropriate data splits, and a held-out
evaluation set. This three-example recipe does not measure detection accuracy,
failure-generation yield, or the effect of synthetic augmentation.

See [Validate your run](notebook-validation.md) for expected file formats and
output checks, and the [generation workflow](generation-workflow.md) for action
preparation and checkpoint compatibility.
