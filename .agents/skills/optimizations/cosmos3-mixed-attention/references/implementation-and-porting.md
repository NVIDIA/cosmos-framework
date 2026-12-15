# Port mixed attention to another model

## Find the attention boundary

For native Cosmos Framework, follow the [MoT attention calls](../../../../../cosmos_framework/model/mot/attention/mot_attention.py) into the [attention frontend](../../../../../cosmos_framework/model/attention/frontend.py) and [backend compatibility checks](../../../../../cosmos_framework/model/attention/backends.py).
Record tensor order, masking, conditioning, scale, grouped-query head ratio and where sequence sharding happens.
The bundled JSON is consumed by vLLM-Omni. Native Framework needs its own integration to apply the same scheduling policy.

For a fine-tune with the same model class, first confirm the operation inventory, head dimensions and patch geometry
still match. Run dense versus mixed on the new data before changing code. Recalibrate if conditioning, weights,
precision or sampling changed. An identical layer count does not imply identical sensitivity.

## Worked example for an unsupported vLLM-Omni transformer

Suppose a 24-block video transformer has noncausal latent self-attention and masked text cross-attention.
Start with one eligible call, the self-attention in block 7. This is an illustrative wiring test, not a choice
based on measured sensitivity. Keep the original dense path available throughout.

1. **Declare the inventory.** Follow the [pipeline declaration](https://github.com/rahul-steiger-nv/vllm-omni/blob/64fcec02fbe67bc2d45bca3784a127883fdafac8/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py#L1257-L1258).
   Declare the component that owns the operation, for example `attention_strategy_components = ("transformer",)`.
   Only declare `attention_schedule_modes` the pipeline actually dispatches. Remove the Nano transfer schedule
   in a port that has no transfer mode.
2. **Register each eligible operation.** At [layer construction](https://github.com/rahul-steiger-nv/vllm-omni/blob/64fcec02fbe67bc2d45bca3784a127883fdafac8/vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py#L1673-L1680),
   use a unique identity and a stable global layer index. For example, use
   `AttentionOperation(f"video.{i}", i, "video.gen", "self", component="transformer")`.
   Pass it to [build_attention](https://github.com/rahul-steiger-nv/vllm-omni/blob/64fcec02fbe67bc2d45bca3784a127883fdafac8/vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py#L845-L870)
   with the same role, local head counts, scale and causal flag. Leave masked cross-attention on its original backend.
   If a mask or packed sequence cannot be represented by the provider, keep the call dense. Never discard the mask.
3. **Bind and dispatch.** Call `finalize_attention_strategy(self)` once after building the layers.
   Follow the [transformer forward entry point](https://github.com/rahul-steiger-nv/vllm-omni/blob/64fcec02fbe67bc2d45bca3784a127883fdafac8/vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py#L2298)
   and its [runner dispatch](https://github.com/rahul-steiger-nv/vllm-omni/blob/64fcec02fbe67bc2d45bca3784a127883fdafac8/vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py#L2469-L2474).
   Pass the layout down to `self.attn.for_layout(attention_layout)`. Keep model weights shared.
4. **Provide logical progress.** Count [global latent patches](https://github.com/rahul-steiger-nv/vllm-omni/blob/64fcec02fbe67bc2d45bca3784a127883fdafac8/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py#L2427-L2440)
   before sharding. Set the step index and total steps outside compiled blocks. Both guidance branches must see the
   same step. Counting transformer calls instead will advance the schedule twice for sequential CFG.
   Clear request state on success and failure. Run transfer followed by generation on the same engine to catch leaks.
5. **Start dense by default.** Copy the Flash presets, replace both Nano layouts with the fragment below and
   point the second schedule phase at `trial`. Use an eligible long request. Do not carry Nano role names or
   its protected layer list into the port. The bundled mixed layout defaults to sparse and lists dense
   exceptions. A deployment that defaults to dense and lists the 30 sparse layers can match every known
   Nano call yet handle a new role differently. Compare assignments by role and layer before reusing a file.

```json
{
  "dense": {"default": "dense"},
  "trial": {
    "default": "dense",
    "overrides": [{"attention_role": "video.gen", "layers": [7], "use": "sparse"}]
  }
}
```

## Acceptance checks

- First map both phases to dense. Verify the original and wrapped model agree with identical inputs.
  If they differ, inspect Q/K normalization, rotary embeddings, scale, masks and tensor ordering before tuning.
- Enable the trial. At the boundary only block 7 should change. Compare that kernel with FP32 attention over
  the selected mask. Compare the resulting video separately with the fully dense trajectory.
- Warm both layouts. Confirm execution after warmup without repeated compilation. Repeat with the intended
  head sharding and guidance configuration. If rank-local counts change the switch point, fix the global token count.
- Expand the candidate list using [paired ablations](calibration-and-ablation.md). The bundled CPU and GPU
  helpers assume Nano's 36 layers. Replace those expectations with the new inventory in the model's own tests.
