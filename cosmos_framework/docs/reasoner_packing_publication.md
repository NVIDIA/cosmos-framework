# Publish and reuse packed recipe artifacts

This extends [local packed training](reasoner_packed_training.md) with immutable
artifact publication and rank-zero preparation / lookup. It depends on the
local consumer and can be used independently of CP2/CP4.

## Inputs and outputs

Inputs are already measured source catalogs and their recipe manifest. The
publication layer copies catalogs / pack indices and seals content identities;
it does not tokenize raw conversations at GPU startup. Object-store catalogs
must pin remotely accessible source tables. Publishing local-only source paths
to an S3 catalog is rejected.

`PackingObjectStore` supports shared local paths and S3. Publication receipts
bind immutable inventories, manifests and checksums. Runtime validates pinned identities and actual inventory bytes before the
packed reader opens the published Lance snapshot URIs directly. Local publication
files are sealed with mode `0444`; parent-directory permissions and ACLs determine
which training users can reach them. Remote verification streams and hashes each
object, so startup cost grows with the published inventory size. Remote storage must
honor conditional create. S3 conditional conflicts reuse a verified winner or
retry at most three creates when no object exists; unrelated failures propagate.
Read-back cannot compensate for a backend that ignores the create precondition.

The entry points are `publish_catalog`, `publish_recipe`, and the preparation /
resolution APIs in `datasets/lance/packing_publication.py`. The source-manifest
APIs in `recipe_global_pack_artifact`, `recipe_global_all_samples_artifact` and
`recipe_global_coverage_artifact` retain weighted, all-samples and coverage plus
extra weighted draw planning, respectively.

## Opt in through the recipe loader

Use `data_train=lance_recipe_selectable` with
`data_setting.offline_pack_enabled=True`, or `data_train=lance_offline_pack_recipe`.
Keep `offline_pack_recipe_auto_prepare=False` for prepared production runs.
For an explicit published recipe, provide both
`data_setting.offline_pack_recipe_manifest` (the manifest URI) and
`data_setting.offline_pack_recipe_manifest_sha256`.

Startup auto-prepare is experimental and is not qualified for production
requeues or preparations exceeding the process-group timeout. For an intentional
preparation launch, configure the source manifest,
output root and published storage root, then enable
`data_setting.offline_pack_recipe_auto_prepare=True`. Rank zero resolves, builds
or reuses the artifact and broadcasts either the result or its error to all
ranks. It must finish before any rank constructs the pack reader.
Do long-running measurement and packing on CPU before allocating training GPUs.

Planning requirements include total draws, weighted extras, required epochs,
minimum packs, shard membership bounds and packing workers. A changed
`data_setting.offline_pack_minimum_required_packs` launch requirement (default
`0`, applied per packing epoch) can reuse an already sufficient published artifact
without changing its content identity or rebuilding it. An insufficient plan is
rejected even with auto-prepare enabled: raising the minimum alone cannot produce
more packs. Increase the content-changing draw settings or provide a different
plan. Legacy references created before this lookup correction require their
original minimum for automatic lookup, or an explicit manifest URI and SHA pin.

## Resume and failure behavior

Before automatic lookup/build, the official training entry checks the actual
checkpointer's same-job or warm-start decision. Resuming optimizer, trainer or
dataloader state requires the exact manifest URI and checksum. A model-only
initialization can auto-prepare; a training resume cannot silently select a
replacement manifest. The optional conservative resume flag can require pins
but cannot disable the checkpointer's real resume decision. Resolved pins are not
yet persisted automatically with checkpoints; provide them explicitly for a
production resume.

Interrupted publication cannot expose an incomplete inventory as a valid
artifact. Checksums, relative-path validation, immutable receipts and explicit
failure broadcast retain the local reader's integrity checks. Keep credentials
and source-table access available to every training rank.

This layer publishes recipe-global artifacts; it does not upload the segmented
train/validation schedule tree automatically. For the MR1 finite split workflow,
keep both immutable schedules and their receipts on shared storage and use the
paired segmented loaders. The ordinary recipe-global loader repeats its prepared
plan; it is distinct from the finite segmented cursor.

Tests publish real small Lance catalogs, source manifests and recipe artifacts
to local/shared paths. They check content-preserving reuse, missing/corrupt files,
interruption before the final manifest, retry and concurrent publication. Separate
tests exercise the official resume preflight with real legacy and DCP checkpointers,
config-to-resolver minimum forwarding, actual reference lookup at changed minima,
shared-file permission bits, and byte verification with botocore-parsed S3/GCS HEAD
responses. Remote response bodies are mocked; these are not live cloud tests.

Live remote uploads, production credentials/network behavior and distributed
coordinator failure propagation still need deployment qualification. The local
publication and checkpoint-selection tests do not execute a model training or
checkpoint save/load cycle.
