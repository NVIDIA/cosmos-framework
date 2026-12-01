# Cosmos3 request examples

Editable requests for a running Cosmos3 server, plus the runners the smoke
tests use. Each modality file (`t2v.py`, `i2v.py`, `transfer.py`,
`action.py`, ...) holds request data only; `generator_cases.py` names them as
case IDs.

Run from the directory containing the serving Makefile:

```bash
python -m examples.run_generator --list
python -m examples.run_generator t2v --url http://localhost:8000
python -m examples.run_reasoner --list
python -m examples.run_reasoner image_caption --url http://localhost:8000
```

`all` runs every ordinary case. Specialist cases (`t2i-4step`, `i2v-4step`,
`edge-droid`, `nano-droid`, `multiview`, `multiview-lidar`) need a server
started with the matching model variant, so they run only when named.
Generator cases run at 480p unless `--resolution 720` is given. Each case
writes its exact request and response under `--output-root`.

The image-to-video and Reasoner streaming examples use the mountain-road photo
[`car_driving.jpg` from the NVIDIA Cosmos Cookbook](https://github.com/NVIDIA/cosmos/blob/c2392d18924ac9df26d0d7c3cb6731f9926abcd2/cookbooks/cosmos3/generator/audiovisual/assets/images/image2video/car_driving.jpg).
The Reasoner frame examples use Pillow to resize photos that exceed the streaming API's 4 MP limit.

The streaming-video clients (`streaming_rest.py`, `streaming_ws.py`,
`streaming_ws_simple.py`) need a Reasoner started with
`COSMOS3_STREAMING__ENABLED=true`; the WebSocket clients also need the
`websockets` package.

The Multiview examples download NVIDIA’s public seven-camera daytime sample on first use. See
[`assets/multiview/README.md`](assets/multiview/README.md).
