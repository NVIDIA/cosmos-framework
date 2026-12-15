# Reasoner and direct vLLM

## Reasoner NIM

The [Reasoner profile matrix](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/support-matrix.md#L85-L94)
lists no CPU model offload. Use `NIM_MODEL_TYPE=reasoner` and omit Generator selectors such as
`NIM_OFFLOAD_MODE` and `NIM_PERF_PROFILE`. Select a compatible model size, precision and tensor-parallel
profile. Reducing context or concurrency helps KV pressure. It cannot shrink the resident weights.

The reasoner inside the Generator prepares conditioning. Its component swap applies only to generation.

## Direct vLLM

For direct serving, use the [Cosmos3 Reasoner cookbook](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/README.md#L665-L694)
and check `vllm serve --help=all` for the options in your build. The examples use the
[vLLM 0.35.0 weight offload interface](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/offload.py).
Use one idle GPU and one server at a time. Start with
`vllm serve nvidia/Cosmos3-Nano --host 127.0.0.1 --tensor-parallel-size 1 --mm-encoder-tp-mode data`.
Omit `--omni`. Append one of the following option sets before launching.

| Goal                            | Options                                                                                                |
| ------------------------------- | ------------------------------------------------------------------------------------------------------ |
| Resident reference              | No weight offload options                                                                              |
| Stream selected layers          | `--offload-backend prefetch --offload-group-size 8 --offload-num-in-group 2 --offload-prefetch-step 1` |
| Set a per-GPU CPU weight budget | `--offload-backend uva --cpu-offload-gb 4`                                                             |

For example, launch the prefetch trial with

```bash
vllm serve nvidia/Cosmos3-Nano --host 127.0.0.1 --tensor-parallel-size 1 --mm-encoder-tp-mode data \
  --offload-backend prefetch --offload-group-size 8 --offload-num-in-group 2 --offload-prefetch-step 1
```

The 4 GiB budget and 8/2 grouping are illustrative. Only modules passed through the
[vLLM layer wrapper](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/utils.py)
are candidates. Inspect the actual module and byte counts before assuming the vision tower or every decoder
layer participates. A CLI accepting an option does not prove the checkpoint uses it.

### Choose a mechanism

- [Prefetch](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/offloader/prefetch.py)
  selects the tail of each group by eligible module index. With 8/2, indices 6 and 7 are adjacent.
  A partial final group ending at index 13 adds no selected modules. Pinned host copies feed reusable GPU
  buffers on a copy stream. The consumer waits before use and the producer waits before reusing a slot.
  Fixed addresses help compiled execution and graph capture. The last transfers prepare the next forward.
- [UVA](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/offloader/uva.py)
  lets supported GPU kernels access mapped host weights. Where the implementation falls back to a functional
  call it moves weights on demand. The budget is per GPU. Do not add the group options to this experiment.

Start with lookahead one. Increase it only when a trace shows exposed copy waits and GPU memory permits
additional slots. The distance counts selected modules. Reducing the selected fraction can be more effective
on short decode steps. Count **bytes**, since layers differ in size.

### Confirm the path

Wait for `/health` and inspect the log for `[PrefetchOffloader] Initialized` with a nonzero module count
and buffer pool size, or `Total CPU offloaded parameters` for UVA. If absent, check the model wrapper,
version and parameter filters. Compare the same chat request via `/v1/chat/completions` at fixed context,
batch and output length. Report time to first token and inter-token latency separately. A long prefill
can hide transfers that recur during every short decode iteration.
