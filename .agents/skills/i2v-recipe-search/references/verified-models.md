<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Verified model bindings

The same metric and ranking helpers handled two external I2V backends in a local pilot on December 11, 2026. Each model rendered the same input image, dashcam prompt, and seed into 49-frame clips at 24 fps. Each run used one RTX PRO 6000 Blackwell Workstation Edition, Diffusers 0.40.0, and PyTorch 2.13.0 with CUDA 13.0. The pipeline used BF16, with a float32 VAE for Wan and VAE tiling for HunyuanVideo.

Use the following bindings to map the common search parameters into the model's installed runtime. The checkpoints are public and pinned to the tested revisions. Reuse an environment that imports the appropriate pipeline and check its GPU access and model files before loading. The measured inference environment also used Transformers 5.14.1 and Accelerate 1.12.0. Encoding used ImageIO 2.37.4 and imageio-ffmpeg 0.6.0. The local pixel evaluator used PyAV 18.1.0 and NumPy 2.4.6.

| Model and checkpoint                                                                                                                                         | Diffusers pipeline                   | Scheduler and shift field                  | Pilot baseline and output                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ | ------------------------------------------ | ---------------------------------------------------------- |
| [Wan2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635)                                       | `WanImageToVideoPipeline`            | `UniPCMultistepScheduler`, `flow_shift`    | 50 steps, shift 3, guidance 5, 832×480                     |
| [HunyuanVideo 1.5 480p I2V](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v/tree/5a700ee883ff4c1b3d887ec4188755a7a5e2f698) | `HunyuanVideo15ImageToVideoPipeline` | `FlowMatchEulerDiscreteScheduler`, `shift` | 50 steps, shift 5, guidance 6, 816×480 aspect-ratio bucket |

Pass `num_inference_steps` to both pipelines. Rebuild the scheduler for each request from its resolved configuration using `from_config` with the shift field shown above. Confirm the schedule length and effective timesteps after generation. Keep the checkpoint, image, prompt, seed policy, guidance, encoding, and timing scope matched with the baseline. General runtime details are in the [Wan pipeline docs](https://huggingface.co/docs/diffusers/en/api/pipelines/wan), the [HunyuanVideo pipeline docs](https://huggingface.co/docs/diffusers/en/api/pipelines/hunyuan_video15), and the [HunyuanVideo release recipe](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5#recommended-inference-configurations).

- **Wan.** The tested TI2V checkpoint uses `expand_timesteps` for image conditioning. Verify it resolves to true. Include `ftfy==6.3.1` in the inference environment and test `import ftfy` before downloading weights. A missing `ftfy` caused prompt cleaning to fail during the initial preflight run.
- **HunyuanVideo.** This is the non-distilled 480p checkpoint. Guidance comes from the checkpoint's `ClassifierFreeGuidance` config. The pipeline selects output dimensions through its image processor. Save the resolved aspect-ratio bucket and validate the output against it. The step-distilled checkpoint has a different schedule and requires a separate baseline.

For Cosmos models, resolve the baseline and overrides from the [Framework inference guide](../../../../docs/inference.md) or the selected backend. Reuse the records schema after generating the same set of artifacts.

## What the pilot measured

The original and warm baseline videos matched byte for byte for both models. The comparison excluded the conditioning frame and uses the same RGB24 MSE evaluator as the skill. The table displays PSNR derived from that MSE. These are measured shortlist points for one case and seed, with one warm timing per point. Full visual acceptance is pending.

| Model             | Candidate         | Warm baseline | Warm candidate | Speedup | PSNR vs. its baseline | Peak allocated GPU memory |
| ----------------- | ----------------- | ------------: | -------------: | ------: | --------------------: | ------------------------: |
| Wan2.2 TI2V-5B    | 25 steps, shift 5 |       29.11 s |        17.09 s |   1.70× |              19.65 dB |                  31.2 GiB |
| HunyuanVideo 1.5  | 35 steps, shift 7 |      303.17 s |       213.93 s |   1.42× |              32.74 dB |                  37.8 GiB |
| HunyuanVideo 1.5  | 25 steps, shift 7 |      303.17 s |       154.36 s |   1.96× |              29.43 dB |                  37.8 GiB |

In Wan's pilot, raising shift from 3 to 5 improved similarity by 2.71 dB at 25 steps and reduced it by 1.32 dB at 35 steps. In HunyuanVideo's pilot, raising shift from 5 to 7 improved similarity by 4.01 dB at 35 steps. Search shift jointly with steps when both are supported. Treat numerical settings and measured speedups as specific to the recorded cases and runtimes.
