# Reading and changing a recipe

Trace one call through [Flash](../assets/flash.json) or [Sage](../assets/sage.json) before editing. The engine selects a layout for the step, then a preset for each attention operation.

1. **Mode.** A matching `additional_schedules.transfer` takes precedence, even for small requests. The open-ended dense phase covers the entire trajectory. Without it, transfer follows the ordinary rules.
2. **Size.** For ordinary requests, `small_request.below_tokens` is exclusive. Use the global video latent patch count before sharding. A prompt's text length and a rank's local sequence length are both misleading here.
3. **Time.** The first phase ends just before `until: 10`. The final `null` runs to completion. When porting to a different step count, compare a fixed prefix with `step_fraction`. For example, a boundary of 0.25 on a 35-step schedule rounds up to nine dense steps. A four-step distilled model would stay entirely dense with the original ten-step prefix.
4. **Layout.** Start from the layout default and apply the matching role and layer override. Overlapping matches are rejected. The bundled mixed layout defaults to sparse, so a newly introduced role could silently receive sparsity. For a new architecture, default to dense and explicitly list eligible generation layers.
5. **Preset.** Follow `use` to the backend or selector configuration. A layout named dense can still dispatch different kernels by role. Changing a shared preset affects every layout that references it.

## Why preserve six layers and a separate transfer schedule?

Cosmos3 Nano experiments found that applying sparsity uniformly after warmup hurt quality. The [six exceptions](../SKILL.md#choose-a-recipe) span early, middle and late layers. Protecting just the first and last layers would miss layer 22. The experiments do not establish a minimal safe set.

Transfer must preserve conditioning throughout the clip. A plausible video can still violate a supplied trajectory or spatial constraint. Keep transfer dense until a separate paired evaluation establishes acceptable control fidelity. The [named schedule mechanism](https://github.com/vllm-project/vllm-omni/pull/12049) lets you test a transfer-only change without changing ordinary generation. Keep the original dense schedule as the rollback configuration.
