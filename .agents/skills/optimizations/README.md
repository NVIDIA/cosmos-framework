# Cosmos3 NIM optimization skills

Start with the [serving skill](../cosmos3-inference/cosmos3-serving/SKILL.md) to build the [Framework image](../../../nim/README.md) and send a first request. Then choose a skill by the work you want to speed up.

| Task                                                                                   | Skill                                                              | First check                                                                                                                                |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| Decide which denoising steps and layers of the Nano Generator can use sparse attention | [Mixed attention](cosmos3-mixed-attention/SKILL.md)                | Inspect Flash and Sage routing on CPU, including the dense Transfer schedule.                                                              |
| Reduce the Reasoner’s visual tokens for a video question                               | [Video token pruning](video-token-pruning/SKILL.md)                | Compare EVS and VidCom² against an unpruned answer with the same sampled frames.                                                           |
| Answer a sequence of camera frames while retaining recent history                      | [Streaming](cosmos3-streaming/SKILL.md)                            | Replay 12 frames on CPU with simulated replies and check the session closes with the same count.                                           |
| Reuse cached video inputs for repeated questions across Reasoner replicas              | [Session affinity](cosmos3-optimization-session-affinity/SKILL.md) | Compare worker counters with and without a stable Dynamo session ID. The Docker example uses the packaged NIM and one GPU for two workers. |

The Framework container uses `COSMOS3_` variables. Its [Generator](../../../nim/docs/generator-optimizations.md) and [Reasoner](../../../nim/docs/reasoner-optimizations.md) references list the supported settings. Examples for the [packaged NIM](../cookbooks/cosmos3/nim/README.md) use that image’s own launch options and profiles.
