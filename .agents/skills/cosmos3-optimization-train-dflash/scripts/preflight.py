#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Check a local Cosmos3 Reasoner, ModelOpt checkout, training data and host before torchrun."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SPEC = Path("examples/speculative_decoding")
RECIPE = Path("modelopt_recipes/general/speculative_decoding/dflash.yaml")
SMOKE = Path(__file__).resolve().parents[1] / "assets/train-smoke.jsonl"
VLM_DEFAULTS = {
    "VLM_MIN_PIXELS": 50176,
    "VLM_MAX_PIXELS": 802816,
    "VLM_VIDEO_MIN_PIXELS": 100352,
    "VLM_VIDEO_MAX_PIXELS": 2097152,
    "VLM_MAX_PROMPT_TOKENS": 8192,
    "VLM_MAX_ASSISTANT_TOKENS": 2048,
}
TARGETS = {
    "edge": ("cosmos3_edge", "Cosmos3EdgeForConditionalGeneration", 100),
    "nano": ("qwen3_vl", "Qwen3VLForConditionalGeneration", 151669),
}
TEXT = {
    "edge": dict(
        hidden_size=2048,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=9216,
        vocab_size=131072,
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        rope_theta=100000000,
    ),
    "nano": dict(
        hidden_size=4096,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=12288,
        vocab_size=151936,
        max_position_embeddings=262144,
        rms_norm_eps=1e-6,
        rope_theta=5000000,
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(path):
    require(path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK), f"Missing or unreadable: {path}")
    return path


def read_json(path):
    value = json.loads(nonempty(path).read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_precision(root, cfg):
    # Legacy ModelOpt exports can declare quantization outside config.json.
    for section in (cfg, cfg.get("text_config") or {}):
        require(
            all(
                section.get(k) is None
                for k in ("quantization_config", "compression_config", "quant_method", "quant_algo")
            )
            and all(section.get(k) in (None, "bfloat16", "bf16") for k in ("dtype", "torch_dtype")),
            f"{root}: use an unquantized BF16 checkpoint",
        )
    require(not (root / "hf_quant_config.json").exists(), f"{root}: unexpected hf_quant_config.json for BF16")


def weight_files(root, variant=None, depth=None):
    from safetensors import safe_open

    index = root / "model.safetensors.index.json"
    mapping = {}
    if index.exists():
        mapping = read_json(index)["weight_map"]
        require(isinstance(mapping, dict) and mapping, "Missing shard map")
        names = sorted(set(mapping.values()))
    else:
        names = ["model.safetensors"]
    required = {}
    if variant:
        text = TEXT[variant]
        h = text["hidden_size"]
        required = dict.fromkeys(("embed_tokens.weight", "lm_head.weight"), [text["vocab_size"], h])
        if depth:
            required["dflash_module.fc.weight"] = [h, depth * h]
    for name in names:
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, f"Unsafe shard path: {name}")
        require(
            not (root / name).with_name("hf_quant_config.json").exists(), f"{name}: unexpected hf_quant_config.json"
        )
        with safe_open(str(nonempty(root / name)), framework="np") as tensors:
            keys = set(tensors.keys())
            require(keys, f"No tensors: {name}")
            require(all(key in keys for key, shard in mapping.items() if shard == name), f"Bad shard index: {name}")
            for key in keys:
                dtype = tensors.get_slice(key).get_dtype()
                require(dtype == "BF16", f"{name}: expected BF16, found {dtype} for {key}")
            for suffix in list(required):
                key = next((k for k in keys if k == suffix or k.endswith("." + suffix)), None)
                if key is not None:
                    tensor = tensors.get_slice(key)
                    shape = required.pop(suffix)
                    require(tensor.get_shape() == shape, f"{name}: expected {key} BF16 {shape}")
    require(not required, f"Missing target/checkpoint tensors: {sorted(required)}")
    return names


def target(root, variant, checkpoint=False):
    cfg = read_json(root / "config.json")
    kind, arch, mask = TARGETS[variant]
    allowed = [arch, "DFlash" + arch] if checkpoint else [arch]
    require(
        cfg.get("model_type") == kind and any(a in cfg.get("architectures", []) for a in allowed),
        f"Need {variant} {arch} ({kind}); convert Nano Omni to a Reasoner first",
    )
    check_precision(root, cfg)
    text = cfg["text_config"].copy()
    for key in ("rope_parameters", "rope_scaling"):
        rope = text.get(key) or {}
        if "rope_theta" in rope:
            text["rope_theta"] = rope["rope_theta"]
            break
    for key, expected in TEXT[variant].items():
        require(text.get(key) == expected, f"{variant} {key}: expected {expected}, found {text.get(key)}")
    require(
        mask < text["vocab_size"] and mask not in (cfg.get("image_token_id"), cfg.get("video_token_id")),
        "Mask ID is out of bounds or collides with a media token",
    )
    require("vision_config" in cfg, "Missing vision_config")
    return TEXT[variant]


def target_hash(root, variant):
    """Bind the run to weights and processor, including nested shards (but not cache metadata)."""
    names = set(weight_files(root, variant))
    for pattern in ("*.json", "*.jinja", "*.txt", "*.py"):
        names.update(path.name for path in root.glob(pattern))
    hashes = {name: sha256(root / name) for name in sorted(names)}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def layers(total, depth, ids):
    require(1 <= depth <= total, "Draft depth must be positive and no larger than target depth")
    if ids is None:
        # ModelOpt build_target_layer_ids (ordinary DFlash, one tap per layer).
        ids = [total // 2] if depth == 1 else [round(1 + i * (total - 4) / (depth - 1)) for i in range(depth)]
    require(
        isinstance(ids, list)
        and len(ids) == depth
        and all(type(i) is int and 0 <= i < total for i in ids)
        and len(set(ids)) == depth,
        "Need one distinct, in-range zero-based target layer per draft layer",
    )
    require(
        ids == sorted(ids),
        "target_layer_ids must be strictly increasing: ModelOpt concatenates in input order, "
        "vLLM captures in decoder order. Do not reorder an existing draft's config.",
    )
    return ids


def check_row(row):
    require(isinstance(row, dict) and not row.get("generation_error"), "Invalid row or failed generation")
    messages = row.get("messages") or row.get("conversations")
    require(isinstance(messages, list) and messages, "Expected nonempty messages")
    media = set()
    expected = "user"
    for i, message in enumerate(messages):
        require(isinstance(message, dict), "Expected a message object")
        role = message.get("role")
        require(role == expected or (i == 0 and role == "system"), f"Expected {expected} turn")
        content = message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        require(isinstance(parts, list) and parts, "Expected text or a list of typed parts")
        has_text = False
        for part in parts:
            require(isinstance(part, dict), "Expected a content object")
            kind = part.get("type")
            require(kind in ("image", "video", "text"), "Unsupported content type")
            value = part.get(kind)
            require(isinstance(value, str), f"Expected a {kind} string")
            if kind == "text":
                has_text |= bool(value.strip())
            else:
                require(role == "user" and Path(value).is_absolute(), "Media must use absolute local user paths")
                nonempty(Path(value))
                media.add(kind)
        require(has_text, f"Empty {role} text")
        expected = "assistant" if role == "user" else "user"
    require(messages[-1]["role"] == "assistant", "Need a final assistant completion")
    return media


def check_data(args):
    from modelopt.torch.utils.plugins.transformers_dataset import IGNORE_TOKEN_ID, VisionLanguageDataCollator

    collate = VisionLanguageDataCollator(
        processor=str(args.model),
        train_len=args.seq_len,
        local_image_path="/",
        return_labels=True,
        answer_only_loss=True,
        shift_labels=False,
    )
    seen = set()
    digest = hashlib.sha256()
    rows = checked = 0
    minimum = args.seq_len
    with nonempty(args.data).open("rb") as stream:
        for rows, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = json.loads(line)
                kinds = frozenset(check_row(row))
                if args.probe_rows and rows > args.probe_rows and kinds in seen:
                    continue
                seen.add(kinds)
                batch = collate([row])
                valid = batch["labels"][0] != IGNORE_TOKEN_ID
                eligible = valid[: args.seq_len - args.block_size + 1]
                require(
                    (eligible[:-1] & eligible[1:]).any().item(),
                    "No usable assistant span for DFlash anchors; inspect chat template, caps and sequence length",
                )
                minimum = min(minimum, int(eligible.sum()))
                checked += 1
            except Exception as exc:
                raise ValueError(f"{args.data}:{rows}: {exc}") from exc
    print(f"Rows={rows}; collated={checked}; minimum eligible assistant tokens={minimum}")
    require(rows >= args.gpus, "Need at least one row per rank with drop_last")
    return {"sha256": digest.hexdigest(), "rows": rows, "collated": checked, "min_eligible_tokens": minimum}


def disk(path, minimum):
    while not path.exists():
        path = path.parent
    require(path.is_dir() and os.access(path, os.W_OK | os.X_OK), f"Not writable: {path}")
    free = shutil.disk_usage(path).free
    print(f"Disk at {path}: {free / 2**30:.1f} GiB free; lower bound {minimum / 2**30:.1f} GiB")
    require(free >= minimum, "Insufficient free space even before optimizer state and cache")


def source(root):
    for name in (SPEC / "main.py", SPEC / "scripts/export_hf_checkpoint.py", RECIPE):
        nonempty(root / name)
    sys.path[:0] = [str(root / SPEC), str(root)]
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def environment(args, cpu_only=False):
    import torch
    import transformers

    revision = source(args.modelopt)
    import main as training
    import modelopt

    require(Path(modelopt.__file__).resolve().is_relative_to(args.modelopt), "Wrong ModelOpt import path")
    require(Path(training.__file__).resolve() == args.modelopt / SPEC / "main.py", "Wrong training entry point")
    expected = "5.18.0.dev0" if args.variant == "edge" else "5.12.1"
    require(transformers.__version__ == expected, f"Use {args.variant} transformers=={expected}")
    versions = {"modelopt_revision": revision, "torch": str(torch.__version__), "transformers": expected}
    print(json.dumps(versions))
    if not cpu_only:
        require(torch.cuda.is_available() and torch.cuda.device_count() >= args.gpus, "Insufficient visible CUDA GPUs")
        text = TEXT[args.variant]
        # Conservative lower bound: only the untied BF16 embedding and output head plus Q/O projections.
        h = text["hidden_size"]
        floor = 4 * h * (text["vocab_size"] + (text["num_hidden_layers"] + args.depth) * h)
        for index in range(args.gpus):
            with torch.cuda.device(index):
                require(torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 required")
                free, total = torch.cuda.mem_get_info()
                print(f"GPU {index}: {torch.cuda.get_device_name()} {free / 2**30:.1f}/{total / 2**30:.1f} GiB free")
                require(free >= floor, f"GPU {index} lacks even the space for embedding, head and Q/O projections")
    return versions


def arguments(parser):
    parser.add_argument("--variant", required=True, choices=TARGETS)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--modelopt", required=True, type=Path)
    parser.add_argument("--trust-remote-code", action="store_true", help="Only for reviewed checkpoints")


def train_arguments(parser):
    arguments(parser)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--block-size", type=int, choices=[8, 16], default=8)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--target-layers", type=lambda s: list(map(int, s.split(","))))
    parser.add_argument("--probe-rows", type=int, default=4, help="Collate first N rows plus modality probes; 0 = all")


def normalize(args):
    smoke = args.profile == "smoke"
    args.model = args.model.resolve(strict=True)
    args.modelopt = args.modelopt.resolve(strict=True)
    require(not args.run.is_symlink(), "Use the real run directory")
    args.run = args.run.resolve()
    require(not args.run.is_relative_to(args.model), "Keep run outside the target")
    args.data = (args.data or SMOKE).resolve(strict=True)
    require(smoke or args.data != SMOKE, "Full runs require your own --data")
    args.gpus = (1 if smoke else 8) if args.gpus is None else args.gpus
    args.seq_len = (256 if smoke else 16384) if args.seq_len is None else args.seq_len
    require(args.gpus in (1, 2, 4, 8) and (not smoke or args.gpus == 1), "Smoke: 1 GPU; full: 1, 2, 4 or 8 GPUs")
    require(args.probe_rows >= 0, "Negative --probe-rows")
    cfg = target(args.model, args.variant)
    require(
        args.block_size < args.seq_len <= cfg["max_position_embeddings"] and args.seq_len % args.block_size == 0,
        "Sequence length must exceed and be divisible by block size, within the target context",
    )
    args.target_layers = layers(cfg["num_hidden_layers"], args.depth, args.target_layers)
    for name, value in VLM_DEFAULTS.items():
        require(int(os.environ.setdefault(name, str(value))) > 0, f"Invalid {name}")
    os.environ.update(WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", TORCH_NCCL_ASYNC_ERROR_HANDLING="1")


def check(args, cpu_only=False):
    names = weight_files(args.model, args.variant)
    disk(args.run, 2 * sum((args.model / name).stat().st_size for name in names))
    versions = environment(args, cpu_only)
    from transformers import AutoConfig, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    require(type(cfg) in AutoModelForImageTextToText._model_mapping, "No registered VLM for this checkpoint")
    data = check_data(args)
    print(
        json.dumps(
            {
                "variant": args.variant,
                "versions": versions,
                "cpu_only": cpu_only,
                "target_layer_ids": args.target_layers,
                "block_size": args.block_size,
                "seq_len": args.seq_len,
                "data": data,
            },
            sort_keys=True,
        )
    )
    print(f"Preflight OK ({'CPU only' if cpu_only else 'CUDA'}); target layers={args.target_layers}")
    return versions, data["sha256"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    train_arguments(cli)
    cli.add_argument("--cpu-only", action="store_true", help="Skip GPU checks, not the processor or data checks")
    options = cli.parse_args()
    normalize(options)
    check(options, options.cpu_only)
