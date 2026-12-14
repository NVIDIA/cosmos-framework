# Multi-view attention

This document summarizes the multi-view FlexAttention mask used by the GEN tower.
Mask metadata, visibility predicates, PyTorch BlockMasks, and cuDNN interval
endpoints live in `model/mot/attention/multiview_mask.py`. Backend selection and execution remain in
`model/attention/flex/torch_backend.py` and `model/attention/flex/cudnn.py`; task-specific packing into
`SensorMaskItem` and `CaptionMaskItem` records is built in
`cosmos3_vfm_network._multiview_mask_items`.

The real attention is rectangular when text/UND tokens are present: GEN tokens are
queries, and keys are `[UND | GEN]`. Every GEN query attends to every same-sample
UND key. The diagrams below omit UND keys and materialize only the GEN-to-GEN
quadrant.

The diagrams are group-level views. A cell such as `V10` stands for all spatial
tokens in vision frame `t=1`, view `v=0`; every token in that group has the same
mask visibility. Rows are keys, columns are queries, and `1` means the query may
attend to that key.

## Shared predicate

Each GEN token carries these mask fields:

- `sample_id`: keeps attention inside one packed sample.
- `frame_id` and `view_id`: define the multi-view grid.
- `is_control`: marks clean control streams.
- `is_noisy`: records whether the token came from a noisy frame. The current
  sensor-to-sensor rules do not distinguish clean sensor tokens from noisy sensor
  tokens; both use the same `attention_scope`.
- `timestamp`: used only by windowed `decomposed` attention.

Within one sample, the predicate is:

- sensor query -> sensor key: allowed inside `attention_scope`.
- sensor query -> control key: same view, any frame.
- control query -> control key: same view, any frame.
- control query -> sensor key: same view, any frame and noise state. This edge is
  always on; the `control_attends_sensor` switch that once made it optional was
  removed, and saved configurations that carry it load with the key dropped.

`attention_scope` only affects sensor-to-sensor edges:

- `all_views`: any sensor frame and any view in the sample.
- `same_view`: any frame in the query's own view.
- `decomposed`: same view at any frame, plus the query's own frame across views.
  With `cross_view.temporal_window_bounds`, the own-frame term becomes keys at
  real capture times within an inclusive `(start, end)` offset from the query.
  Always use explicit `(start, end)` tuples in new configs and examples (two-element
  lists in YAML): `(-0.4, 0.0)` is past-only; `(-0.2, 0.2)` is symmetric with a
  0.4-second total width. Both bounds must be finite with `start <= end`; they do
  not have to straddle zero. Configs and attention helpers reject scalar inputs.
  Checked-in recipes use explicit tuples; interactive replay retains its separate causal-duration
  setting and translates it to bounds when calling shared attention.

## Backend selection and maskless temporal windows

`backend="auto"` prefers maskless attention when the configuration is supported,
then FlexAttention with FlashAttention-4 when available, then FlexAttention with
Triton. Maskless supports `same_view` and `decomposed`; `all_views` uses a masked
backend. Enabling `action_gen` permits maskless attention for camera-pose controls.
Explicit `maskless`, `flex_flash`,
`flex_triton`, or `flex_cudnn` selections pin the backend and reject unsupported configurations.
Batch geometry is validated after selection; an unsupported batch does not
silently switch backends.

All multiview Flex backends (`flex_triton`, `flex_flash`, and `flex_cudnn`) require
`attention_io_layout="sequence_sharded"` and use ordinary Ulysses transport when
context parallelism is enabled. Context parallelism may be disabled. Replicated
attention I/O raises `ValueError` before parallelization setup; this restriction
also applies when `auto` resolves to a Flex backend.

Maskless attention always counts each permitted query-key edge once. It supports
`cross_view.temporal_window_bounds`:

```python
MultiviewAttentionConfig(
    backend="maskless",
    mask=MultiviewAttentionMaskConfig(
        attention_scope="decomposed",
        cross_view=CrossViewAttentionMaskConfig(
            temporal_window_bounds=(-0.4, 0.0),
            attends_first_frame=False,
        ),
    ),
)
```

Configs saved with the earlier `mask.cross_view_temporal_window` block (`bounds`,
`includes_first_frame`) and the mask-level `*_attends_cross_view_action` flags are
upgraded to `mask.cross_view` when they load.

Its temporal passes group sensor queries by float32 frame-start capture time and
gather keys from other sensor views within the interval. This includes RGB↔LiDAR
with different frame rates. A binary hierarchy partitions directed view pairs
into disjoint rectangles. Each query occurs at most once per hierarchy depth;
its keys are disjoint across depths. Keys can repeat across different queries.
Variable-length dense attention computes one call per hierarchy depth without a
token mask. Plans are built once per forward.

Own-view keys occur only in the same-view pass. The positive log-sum-exp merge
therefore counts each permitted key once. Controls do not enter the temporal
passes. Same-view/control/caption rules and sample isolation remain unchanged.
Samples with only one view group have no cross-view work. A lone camera plus
LiDAR has two view groups and does use cross-sensor attention.

`mask.cross_view.attends_first_frame=True` also admits each sample's first
frame (capture time 0, the given frame under I2V) for every sensor query time,
and for every action query under `action_attends_sensor`. The planner widens the same window table rather than adding a pass, so a
first frame already inside the window is admitted once and own-view keys remain
excluded. It needs a window and the `decomposed` scope. The shared predicate in
`multiview_mask.py` applies the same first-frame rule to all masked backends.

`None` preserves midpoint-quantised instant grouping, while still excluding
own-view keys from the cross-view passes. With shared clocks this matches the
masked decomposed scope. With mixed frame rates, midpoint grouping can differ
from the masked backend's frame-index matching; explicit temporal windows use
the same float32 timestamp bounds and tolerance as the masked backend.
Existing checkpoints that used overlapping maskless passes now receive the
disjoint counting behavior. Enabling a window adds no weights but changes
connectivity and can duplicate KV storage/work across query times; benchmark
memory and training speed before scaling. It does not make same-view attention
causal.

## Same-view attention

Same-view attention always covers every frame of the view; it has no temporal window.
The former `mask.same_view_temporal_window` bounds (and the earlier frame-count
`*_window` mask fields) were removed. A saved config that leaves them unset loads
unchanged. One that sets any of them is refused, because its weights were trained
with narrower same-view attention than current code runs.

## Cross-view action rules

`mask.cross_view` also decides what camera-pose action rows reach on the other views of
their sample. All three rules need the `decomposed` scope and use the cross-view time rule:
`temporal_window_bounds` when set, otherwise the shared instant.

| Rule                    | Query         | Keys on the other views                                                       |
| ----------------------- | ------------- | ----------------------------------------------------------------------------- |
| `sensor_attends_action` | sensor tokens | action rows                                                                   |
| `action_attends_action` | action rows   | action rows                                                                   |
| `action_attends_sensor` | action rows   | non-control sensor tokens, plus their first frame under `attends_first_frame` |

A view's own action rows stay under the same-view control rules. Action rows are timed
from video frame 1 (row `r` is the step into frame `r + 1`), so they are never first-frame
keys; an action item that would start at frame 0 is refused. The rules apply to camera-pose
action controls in the camera-major layout.

Ordinary single-camera packs without layout metadata continue to use two-way attention.

The separate-camera robot action conditioning layout (`multiview_action_conditioning`,
with its `multiview_threeway_kv` causal students) was removed together with the bimanual
multiview sim recipes. Saved or published configurations that carry the key as `null`
still load; configurations that set it, or select `multiview_threeway_kv`, are refused.

## Generation With Camera-Trajectory Controls

MultiCamVideo forward-dynamics generation packs a target vision item and one
camera-pose action control item. The first vision frame is clean conditioning.
The remaining vision frames are noisy targets. Camera actions use
`action_start_frame_offset=1` in their mRoPE positions, so action block `A1v`
sits at the temporal position of target vision frame `V1v`; there is no `A0v`
for the clean source frame. The mask does not pair action steps with frames.

This is the effective mask for 3 views and two generated target frames, under the
current generation config's `attention_scope="all_views"`:

```text
K \ Q | A10 A11 A12 A20 A21 A22 | V00 V01 V02 V10 V11 V12 V20 V21 V22
------+-------------------------+-------------------------------------
A10   |  1   .   .   1   .   .  |  1   .   .   1   .   .   1   .   .
A11   |  .   1   .   .   1   .  |  .   1   .   .   1   .   .   1   .
A12   |  .   .   1   .   .   1  |  .   .   1   .   .   1   .   .   1
A20   |  1   .   .   1   .   .  |  1   .   .   1   .   .   1   .   .
A21   |  .   1   .   .   1   .  |  .   1   .   .   1   .   .   1   .
A22   |  .   .   1   .   .   1  |  .   .   1   .   .   1   .   .   1
------+-------------------------+-------------------------------------
V00   |  1   .   .   1   .   .  |  1   1   1   1   1   1   1   1   1
V01   |  .   1   .   .   1   .  |  1   1   1   1   1   1   1   1   1
V02   |  .   .   1   .   .   1  |  1   1   1   1   1   1   1   1   1
V10   |  1   .   .   1   .   .  |  1   1   1   1   1   1   1   1   1
V11   |  .   1   .   .   1   .  |  1   1   1   1   1   1   1   1   1
V12   |  .   .   1   .   .   1  |  1   1   1   1   1   1   1   1   1
V20   |  1   .   .   1   .   .  |  1   1   1   1   1   1   1   1   1
V21   |  .   1   .   .   1   .  |  1   1   1   1   1   1   1   1   1
V22   |  .   .   1   .   .   1  |  1   1   1   1   1   1   1   1   1
```

The important property is that camera controls are confined by view, not by
time: `V10` can see `A10` and `A20`, the whole view-0 trajectory, but not `A11`,
`A12`, or any other view's action block. Every frame of a view reads the same
trajectory, including the clean first frame. In the other direction, `A1v` and
`A2v` read every vision frame of view `v` and no other view's. Vision queries
still attend all vision keys, including the clean first frame and all noisy
target frames from all views.

## AV Transfer With Clean Video Or Sensor Controls

AV transfer packs each control stream before the target stream in the same
modality. For WSM video transfer this means `[clean control video, target RGB]`.
For LiDAR-only transfer it means `[HD-map/range control, target range]`. For
joint camera+LiDAR transfer, camera and LiDAR items use disjoint `view_offset`
ranges so a camera token cannot match a LiDAR token merely because it shares a
local frame index.

In `_multiview_mask_items`, every vision or LiDAR item except the stream's last
item is marked `is_control=True`; the last item is the target sensor item. The
target item may contain clean conditioning frames and noisy target frames, but
both are non-control sensor tokens for the mask.

The common 11-view WSM transfer ablations use the same predicate with different
`attention_scope` settings. The materialization below uses 3 views, two frames,
one clean control video `C`, one target video `V`, and `attention_scope="decomposed"`:

```text
K \ Q | C00 C01 C02 C10 C11 C12 | V00 V01 V02 V10 V11 V12
------+-------------------------+-------------------------
C00   |  1   .   .   1   .   .  |  1   .   .   1   .   .
C01   |  .   1   .   .   1   .  |  .   1   .   .   1   .
C02   |  .   .   1   .   .   1  |  .   .   1   .   .   1
C10   |  1   .   .   1   .   .  |  1   .   .   1   .   .
C11   |  .   1   .   .   1   .  |  .   1   .   .   1   .
C12   |  .   .   1   .   .   1  |  .   .   1   .   .   1
------+-------------------------+-------------------------
V00   |  1   .   .   1   .   .  |  1   1   1   1   .   .
V01   |  .   1   .   .   1   .  |  1   1   1   .   1   .
V02   |  .   .   1   .   .   1  |  1   1   1   .   .   1
V10   |  1   .   .   1   .   .  |  1   .   .   1   1   1
V11   |  .   1   .   .   1   .  |  .   1   .   1   1   1
V12   |  .   .   1   .   .   1  |  .   .   1   1   1   1
```

This matrix shows three transfer-specific effects:

- Target sensor queries see every clean control cell of their own view, at any
  time.
- Clean control queries attend every control cell and every target sensor cell
  of their own view, at any time: `Ctv -> Vsv` is visible for every pair of
  times `t`, `s` and each view `v`.
- Target sensor-to-sensor attention follows `decomposed`: same view across
  time, plus same frame across views.

For `attention_scope="all_views"`, replace the target-sensor quadrant with all
ones. For `attention_scope="same_view"`, keep only the same-view columns in that
quadrant. The control-query quadrants do not change with `attention_scope`.

For joint camera+LiDAR transfer, the same matrix applies independently to each
sensor's control/target pair on its own view-offset range. Cross-sensor
sensor-to-sensor visibility then comes only from `attention_scope`: `all_views`
can couple camera and LiDAR target tokens; `decomposed` needs
`cross_view.temporal_window_bounds` so the temporal half compares real capture
time instead of unrelated per-sensor frame indexes.
