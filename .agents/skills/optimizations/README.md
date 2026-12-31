# Inference optimization skills

Choose a skill by the work you want to speed up. The examples use Cosmos3. For other models, check the engine and architecture requirements in each skill before applying a recipe.

To build the [Framework image](../../../nim/README.md) and send a first request, start with the [NIM serving skill](../inference/nim-serving/SKILL.md).

| Task                                                                   | Skill                                               | First check                                                                                                                                 |
| ---------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Choose which diffusion steps and layers can use sparse attention       | [Mixed attention](mixed-attention/SKILL.md)         | Inspect Flash and Sage routing on CPU, including the dense Transfer schedule.                                                               |
| Export a BF16 Generator checkpoint to FP8 or NVFP4                     | [Quantization](../cosmos3-quantization/SKILL.md)    | Check GPU memory for calibration and inspect a small export before comparing quality against BF16.                                          |
| Fit a Generator into available GPU memory                              | [Weight offloading](offloading/SKILL.md)            | Compare component and layer placement. Preview the launch for your image before measuring memory and latency.                               |
| Decide whether to reuse transformer residuals after fine-tuning        | [DiT caching](dit-caching/SKILL.md)                 | Check whether positive and negative guidance branches skip the same steps in a sample trace.                                                |
| Reduce visual tokens for a video question                              | [Video token pruning](video-token-pruning/SKILL.md) | Compare EVS and VidCom² against an unpruned answer with the same sampled frames.                                                            |
| Decide whether speculative decoding helps a Reasoner workload          | [Speculative decoding](evaluate-specdec/SKILL.md)   | Compare standard decoding with DFlash or n-gram lookup. Check answer quality separately from latency and throughput.                        |
| Train a draft model for a new or fine-tuned Reasoner                   | [Train DFlash](train-dflash/SKILL.md)               | Check the target weights and layer order, then train and export a small draft before scaling up.                                            |
| Answer a sequence of camera frames while retaining recent history      | [Video streaming](video-streaming/SKILL.md)         | Replay 12 frames on CPU with simulated replies and check the session closes with the same count.                                            |
| Reuse cached video inputs for repeated questions across model replicas | [Session affinity](session-affinity/SKILL.md)       | Compare worker counters with and without a stable Dynamo session ID. The Docker example uses the OSS NIM image and one GPU for two workers. |

The Framework container uses `COSMOS3_` variables. Its [Generator](../../../nim/docs/generator-optimizations.md) and [Reasoner](../../../nim/docs/reasoner-optimizations.md) references list the supported settings. Examples for the [packaged NIM](../cookbooks/cosmos3/nim/README.md) use that image’s own launch options and profiles.
