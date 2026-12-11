# Multiview daytime example

Both examples use the seven synchronized camera controls and matching captions
from [NVIDIA’s Cosmos3-Nano-Transfer-Auto daytime sample](https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto/blob/29c7f8ca0ee0c22b94dfadaae56f3ea8ee46d409/assets/sample_data/README.md).
The sample credits the [NVIDIA PhysicalAI Autonomous Vehicles dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles).

Start a Generator with the `multiview` variant. From the serving directory run

```bash
python -m examples.run_generator multiview --url http://localhost:8000
python -m examples.run_generator multiview-lidar --url http://localhost:8000
```

The client downloads the inputs it needs on first use and verifies the files
against [NVIDIA’s checksums](SHA256SUMS). Its cache lives under
`${XDG_CACHE_HOME:-$HOME/.cache}/cosmos3/multiview/`. Subsequent runs can use
that cache offline. Requests use the example’s text captions and world scenario
map (WSM) videos to generate 200 frames per camera at 30 FPS.

`multiview-lidar` also downloads the scene’s HD-map control archive. The client
converts its 100 sweeps to a local float32 safetensors file (about 264 MiB),
keeping the nearest occupied return in each pair of azimuth columns. The three
channels hold range in metres, unit intensity for occupied rays, and validity.
The 200-frame example uses the first 67 sweeps at 10 Hz.

To supply your own prepared scene, set `COSMOS3_MULTIVIEW_INPUT_ROOT` to a
directory containing `inputs.json` and its referenced controls. The joint
example accepts the seven daytime cameras or the full eleven-camera rig.
