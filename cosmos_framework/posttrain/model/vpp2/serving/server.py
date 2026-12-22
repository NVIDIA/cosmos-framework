# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Serve VPP2 through the common model API on Ray's assigned GPU.

Run with the VPP2 interpreter. Neither the model nor its observation codec is vendored.
The upstream CLI overwrites CUDA_VISIBLE_DEVICES; this entry preserves Ray's assignment.
"""

import argparse
import asyncio
import hashlib
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("robodojo-root", "bundle", "wan", "output-dir", "identity"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--expected-step", type=int, required=True)
    parser.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--engine", choices=["torch", "vllm-omni"], default="torch")
    # Control steps executed from each predicted chunk before replanning; unset keeps the model package's own
    # ``INFERENCE["replan"]``. Everything downstream reads the resolved value (``metadata.replan_steps``).
    parser.add_argument("--replan-steps", type=int, choices=range(1, 33), default=None)
    parser.add_argument("--max-batch-size", type=int, default=2)
    parser.add_argument("--batch-wait-ms", type=float, default=10)
    parser.add_argument("--omni-replicas", type=int, default=1)
    args = parser.parse_args()
    if args.engine != "vllm-omni" and args.omni_replicas != 1:
        parser.error("--omni-replicas requires --engine vllm-omni")
    root, bundle = Path(args.robodojo_root).resolve(), Path(args.bundle).resolve()
    sys.path[:0] = [str(root), str(root / "XPolicyLab")]
    import yaml
    from vpp2.robodojo import INFERENCE, validate_bundle

    validate_bundle(bundle, args.expected_step)
    config = yaml.safe_load((root / "XPolicyLab/policy/VPP2/deploy.yml").read_text())
    config.update(
        checkpoint_path=str(bundle / "action.pt"),
        dataset_stats_path=str(bundle / "dataset_stats.json"),
        wan_model_dir=str(Path(args.wan).resolve()),
        sigma_shift=INFERENCE["shift"],
        num_inference_steps=INFERENCE["steps"],
        seed=INFERENCE["seed"],
        ckpt_name=args.identity,
        action_horizon=INFERENCE["horizon"],
        replan_steps=INFERENCE["replan"] if args.replan_steps is None else args.replan_steps,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if args.engine == "vllm-omni":
        from cosmos_framework.posttrain.model.vpp2.serving.omni import OmniModel

        model = OmniModel(
            config, root, max_batch=args.max_batch_size, wait_ms=args.batch_wait_ms, replicas=args.omni_replicas
        )
    else:
        from cosmos_framework.posttrain.model.vpp2.serving.inference import StatelessModel

        model = StatelessModel(config)

    from cosmos_framework.posttrain.model.serving import serve_model

    asyncio.run(
        serve_model(
            VPP2Serving(model, omni=args.engine == "vllm-omni"),
            identity=args.identity,
            token=Path(args.token_file).read_text().strip(),
            host=args.host,
            port=args.port,
            output=output,
            metadata=dict(
                engine=args.engine,
                checkpoint_step=args.expected_step,
                manifest_sha256=hashlib.sha256((bundle / "manifest.json").read_bytes()).hexdigest(),
            ),
        )
    )


class VPP2Serving:
    """VPP2 implementation of ModelServing plus ordered session history."""

    def __init__(self, model, *, omni: bool):
        from cosmos_framework.posttrain.model.vpp2.serving.history import History
        from cosmos_framework.posttrain.model.vpp2.serving.sessions import Sessions

        self.model, self.omni = model, omni

        self.metadata = dict(model.describe())
        History(self.metadata)  # Validate the model contract without selecting an upload policy.
        self.sessions = Sessions(self.describe())
        self.lock = asyncio.Lock()

    def describe(self) -> dict:
        from cosmos_framework.posttrain.model.vpp2.serving.history import MAX_OBSERVE_BATCH_FRAMES

        metadata = self.metadata
        matched = metadata["replan_steps"] == metadata["history_stride"]
        return dict(
            metadata,
            observe_batch_max_frames=MAX_OBSERVE_BATCH_FRAMES,
            history_upload_mode="sampled" if matched else "dense",
            observation_stride=metadata["history_stride"] if matched else 1,
            supported_history_upload_modes=["dense", "sampled"],
            requires_observation_steps=False,
            session_infer_context=True,
        )

    def is_ready(self) -> bool:
        return not getattr(self.model, "failed", False) if self.omni else True

    async def infer(self, request: dict) -> list:
        import msgpack
        import msgpack_numpy

        if self.omni:
            result = await self.model.predict(request)
        else:
            from cosmos_framework.posttrain.model.vpp2.serving.inference import decode_request

            async with self.lock:
                result = await asyncio.to_thread(lambda: self.model.predict(decode_request(request)))
        # Preserve ndarray dtype/shape in VPP2's wire schema. The shared host only
        # accepts MessagePack values and must not depend on this model's codec.
        return msgpack.unpackb(
            msgpack.packb(result, default=msgpack_numpy.encode, use_bin_type=True), raw=False, strict_map_key=False
        )

    async def infer_batch(self, requests: list[dict]) -> list:
        # The native scheduler groups concurrent requests; no second batching queue.
        return list(await asyncio.gather(*(self.infer(request) for request in requests)))

    async def session_open(self, request: dict) -> dict:
        return self.sessions.open(request["session_id"])

    async def session_observe(self, request: dict) -> dict:
        return await self.sessions.call(dict(request, operation="observe"), self.infer)

    async def session_infer(self, request: dict) -> dict:
        return await self.sessions.call(dict(request, operation="predict"), self.infer)

    async def session_close(self, request: dict) -> None:
        await self.sessions.release(request)

    async def close(self) -> None:
        if self.omni:
            await self.model.close()


if __name__ == "__main__":
    main()
