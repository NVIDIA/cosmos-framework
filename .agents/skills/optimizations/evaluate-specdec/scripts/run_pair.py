#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Measure none, DFlash and optionally n-gram sequentially, then write a paired report."""

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from measure import ASSETS, METHODS, endpoint, measure, options, positive, workload
from summarize import report


def stop(process):
    """Drain our session, including workers that outlive the API process."""
    for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(process.pid, sig)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(0.25)
        except ProcessLookupError:
            process.wait(timeout=5)
            return
    raise RuntimeError("vLLM process group did not exit; refusing to start another server")


@contextmanager
def native(args, method):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    identity = {
        "target": str(args.model),
        "model": "reasoner",
        "precision": "bf16",
        "compute_dtype": "bfloat16",
        "kv": "bfloat16",
        "flashinfer_autotune": False,
        "max_num_seqs": args.max_num_seqs,
        "hardware": args.hardware,
        "runtime": f"vllm {version('vllm')}",
        "vllm_args": args.vllm_args,
        "trust_remote_code": args.trust_remote_code,
    }
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(args.model)]
    command.extend(["--served-model-name", identity["model"], "--host", "127.0.0.1", "--port", str(port)])
    command.extend(
        [
            "--dtype",
            "bfloat16",
            "--kv-cache-dtype",
            "bfloat16",
            "--no-enable-flashinfer-autotune",
            "--no-enable-prefix-caching",
            "--max-num-seqs",
            str(args.max_num_seqs),
            *args.vllm_args,
        ]
    )
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    if method == "dflash":
        identity["draft"] = str(args.draft)
        identity["draft_precision"] = "bf16"
        spec = {"method": "dflash", "model": str(args.draft), "num_speculative_tokens": args.length}
        command.extend(["--speculative-config", json.dumps(spec)])
    elif method == "ngram":
        spec = {
            "method": "ngram_gpu",
            "num_speculative_tokens": args.ngram_length,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 5,
        }
        command.extend(["--speculative-config", json.dumps(spec)])
    log = args.out / f"{method}.log"
    print(f"Starting {method} on GPU {args.gpu}; log: {log}", flush=True)
    with log.open("x") as file:
        process = subprocess.Popen(
            command,
            start_new_session=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu},
            stdout=file,
            stderr=subprocess.STDOUT,
        )
        try:
            yield f"http://127.0.0.1:{port}", identity, process
        finally:
            stop(process)


def check_bf16(root, cfg):
    """Check actual safetensor headers; --dtype alone only controls compute."""
    from safetensors import safe_open

    for section in (cfg, cfg.get("text_config") or {}):
        if any(
            section.get(k) is not None
            for k in ("quantization_config", "compression_config", "quant_method", "quant_algo")
        ):
            raise ValueError(f"{root}: use endpoint mode with accurate precision labels for quantized models")
        if any(section.get(k) not in (None, "bfloat16", "bf16") for k in ("dtype", "torch_dtype")):
            raise ValueError(f"{root}: expected BF16 weight metadata, not a compute dtype override")
    # The stock OSS Edge Reasoner keeps its tensors under transformer/.
    if (root / "hf_quant_config.json").exists():
        raise ValueError(f"{root}: unexpected hf_quant_config.json for BF16")
    index = root / "model.safetensors.index.json"
    if not index.exists() and (root / "transformer/model.safetensors.index.json").exists():
        index = root / "transformer/model.safetensors.index.json"
    mapping = {}
    if index.exists():
        mapping = json.loads(index.read_text()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Invalid weight map: {index}")
        names = sorted(set(mapping.values()))
    else:
        names = [
            str(p.relative_to(root))
            for pattern in ("*.safetensors", "transformer/*.safetensors")
            for p in root.glob(pattern)
        ]
        if not names:
            raise ValueError(f"No safetensors in {root}")
    for name in names:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid shard name: {name}")
        path = index.parent / name
        if path.with_name("hf_quant_config.json").exists():
            raise ValueError(f"{path}: unexpected hf_quant_config.json for BF16")
        with safe_open(path, framework="np") as tensors:
            keys = set(tensors.keys())
            if not keys or any(key not in keys for key, shard in mapping.items() if shard == name):
                raise ValueError(f"Missing weights in {name}")
            for key in keys:
                dtype = tensors.get_slice(key).get_dtype()
                if dtype != "BF16":
                    raise ValueError(f"{name}: expected BF16, found {dtype} for {key}")


def validate_native(args):
    for path in (args.model, args.draft):
        if not path or not (path / "config.json").is_file():
            raise ValueError("--model and --draft must be local checkpoint directories with config.json")
    args.model, args.draft = args.model.resolve(), args.draft.resolve()
    if args.model == args.draft:
        raise ValueError("Target and draft directories must differ")
    target = json.loads((args.model / "config.json").read_text())
    draft = json.loads((args.draft / "config.json").read_text())
    if "DFlashDraftModel" not in draft.get("architectures", []) or not (args.draft / "model.safetensors").is_file():
        raise ValueError("Use a compact DFlash export, not a training checkpoint")
    if type(draft.get("block_size")) is not int or args.length >= draft["block_size"]:
        raise ValueError("Choose a proposal count below the trained block size (it includes the anchor)")
    text = target.get("text_config") or target
    ids = (draft.get("dflash_config") or {}).get("target_layer_ids")
    if not (
        type(text.get("num_hidden_layers")) is int
        and isinstance(ids, list)
        and ids
        and len(ids) == draft.get("num_hidden_layers")
        and all(type(i) is int and 0 <= i < text["num_hidden_layers"] for i in ids)
        and ids == sorted(set(ids))
    ):
        raise ValueError(
            "Expected one strictly increasing, in-range target_layer_id per draft layer; do not edit the export"
        )
    check_bf16(args.model, target)
    check_bf16(args.draft, draft)
    for key in ("hidden_size", "vocab_size"):
        if key in text and draft.get(key) != text[key]:
            raise ValueError(f"Target/draft {key} mismatch")
    if args.oss_example:
        sample = args.oss_example / "examples/assets/robot_153.jpg"
        if sample.read_bytes() != (ASSETS / sample.name).read_bytes():
            raise ValueError("The OSS example must have the same hydrated robot JPEG as this skill")
        if not (args.oss_example / "examples/first_request.sh").is_file():
            raise ValueError("Pass the Framework nim/ directory to --oss-example")
    if not args.gpu or "," in args.gpu or args.gpu == "-1":
        raise ValueError("Select exactly one idle GPU with --gpu")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and args.gpu not in visible.split(","):
        raise ValueError("Select a device from the allocated CUDA_VISIBLE_DEVICES")
    args.hardware = subprocess.check_output(
        ["nvidia-smi", "-i", args.gpu, "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    scheduler = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    scheduler.add_argument("--max-num-seqs", "--max_num_seqs", type=positive, default=max(4, args.concurrency))
    limits, args.vllm_args = scheduler.parse_known_args(shlex.split(args.vllm_args))
    args.max_num_seqs = limits.max_num_seqs
    reserved = {
        "--model",
        "--served-model-name",
        "--host",
        "--port",
        "--dtype",
        "--kv-cache-dtype",
        "--enable-flashinfer-autotune",
        "--no-enable-flashinfer-autotune",
        "--hf-overrides",
        "--config",
        "-sc",
        "--trust-remote-code",
        "--api-key",
        "--hf-token",
        "--quantization",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "--pipeline-parallel-size",
        "--data-parallel-size",
        "-tp",
        "-pp",
        "-dp",
        "-q",
    }
    for arg in args.vllm_args:
        key = arg.split("=")[0].replace("_", "-")
        if key in reserved or key.startswith(("--speculative", "--kernel-config")):
            raise ValueError(f"Cannot override {key} via --vllm-args")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--strict-quality", action="store_true", help="Exit nonzero on failed checks or truncation")
    parser.add_argument("--ngram", action="store_true", help="Add n-gram after DFlash")
    local = parser.add_argument_group("Managed native vLLM (one idle GPU, BF16)")
    local.add_argument("--model", type=Path, help="Local target checkpoint")
    local.add_argument("--draft", type=Path, help="Local DFlash export")
    local.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    local.add_argument("--trust-remote-code", action="store_true")
    local.add_argument("--oss-example", type=Path, metavar="NIM_DIR", help="Run the OSS example after timing DFlash")
    local.add_argument("--vllm-args", default="", help="Quoted extra server flags shared by all runs")
    deployed = parser.add_argument_group("Existing services (never stopped)")
    for method in METHODS:
        deployed.add_argument(f"--{method}-url")
        deployed.add_argument(
            f"--{method}-identity",
            type=json.loads,
            help="JSON with model, target, precision, hardware, runtime and (DFlash) draft",
        )
    args = parser.parse_args()
    prompts = workload(args)
    methods = METHODS if args.ngram else METHODS[:2]
    services = {}
    if args.model:
        validate_native(args)
    elif args.draft or args.trust_remote_code or args.vllm_args or args.oss_example:
        parser.error("Native flags require --model")
    for method in METHODS:
        url, identity = getattr(args, method + "_url"), getattr(args, method + "_identity")
        if not args.model and method in methods:
            services[method] = endpoint(method, url, identity)
        elif url or identity:
            parser.error(f"Unexpected {method} endpoint; select deployed mode and enable the method")
    if len({url for url, _ in services.values()}) != len(services):
        parser.error("Use distinct service URLs, or use measure.py separately after each restart")

    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    runs = []
    for method in methods:
        if args.model:
            with native(args, method) as service:
                runs.append(measure(args, prompts, method, *service))
                if args.oss_example and method == "dflash":
                    env = dict(os.environ, COSMOS_URL=service[0], OUTPUT_DIR=str(args.out.resolve()))
                    env.pop("COSMOS_MODEL", None)
                    subprocess.run(
                        ["bash", "examples/first_request.sh", "reasoner"],
                        cwd=args.oss_example,
                        env=env,
                        timeout=args.start_timeout,
                        check=True,
                    )
        else:
            runs.append(measure(args, prompts, method, *services[method]))
    if not report(args.out, runs, strict_quality=args.strict_quality):
        raise SystemExit("Invalid pair or failed strict checks; inspect report.md and request records")


def terminate(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
