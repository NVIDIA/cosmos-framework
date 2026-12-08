# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run ImageNet zero-shot evaluation with pretrained SigLIP2 model.

This script validates the ImageNet validation setup by running zero-shot
classification using the pretrained SigLIP2 SO400M model.

Expected accuracy for SigLIP2 SO400M on ImageNet:
- Top-1: ~70-75%

Usage:
    # Test with 10240 samples (matches 4-GPU distributed eval)
    python projects/cosmos3/cosmos3/tools/tokenizer/visual/run_imagenet_zeroshot.py

    # Test with more samples
    python projects/cosmos3/cosmos3/tools/tokenizer/visual/run_imagenet_zeroshot.py --num_samples 20000

    # Use local cache
    python projects/cosmos3/cosmos3/tools/tokenizer/visual/run_imagenet_zeroshot.py --local_cache /tmp/imagenet_val_cache
"""

import argparse
import glob as glob_module
import io
import json
import os
import sys
import tarfile
from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../../../.."))

from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
    imagenet_classes,
    imagenet_templates,
)
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import stack_with_bounded_inputs


def get_s3_client(credentials_path: str) -> Any:
    """Create S3 client from credentials file."""
    import boto3

    with open(credentials_path, "r") as f:
        creds = json.load(f)

    return boto3.client(
        "s3",
        endpoint_url=creds.get("endpoint_url"),
        aws_access_key_id=creds.get("aws_access_key_id"),
        aws_secret_access_key=creds.get("aws_secret_access_key"),
    )


def load_imagenet_samples(
    num_samples: int,
    credentials_path: str = "credentials/gcp_training.secret",
    local_cache_dir: str | None = "/tmp/imagenet_val_cache",
) -> list[dict]:
    """Load ImageNet validation samples.

    Returns list of dicts with 'image' (PIL.Image) and 'label' (str) keys.
    """
    samples = []

    # Try local cache first
    if local_cache_dir and os.path.exists(local_cache_dir):
        tar_files = sorted(glob_module.glob(os.path.join(local_cache_dir, "**/*.tar"), recursive=True))
        if tar_files:
            print(f"Using local cache: {local_cache_dir} ({len(tar_files)} tar files)")

            for tar_path in tqdm(tar_files, desc="Loading from cache"):
                if len(samples) >= num_samples:
                    break

                try:
                    with tarfile.open(tar_path, "r") as tar:
                        members = tar.getnames()
                        sample_keys = sorted(set(m.rsplit(".", 1)[0] for m in members))

                        for key in sample_keys:
                            if len(samples) >= num_samples:
                                break

                            image_data = None
                            json_data = None

                            for ext in ["jpeg", "jpg", "png", "webp"]:
                                try:
                                    member = tar.getmember(f"{key}.{ext}")
                                    image_data = tar.extractfile(member).read()
                                    break
                                except KeyError:
                                    continue

                            try:
                                member = tar.getmember(f"{key}.json")
                                json_data = json.loads(tar.extractfile(member).read().decode("utf-8"))
                            except KeyError:
                                pass

                            if image_data and json_data:
                                img = Image.open(io.BytesIO(image_data)).convert("RGB")
                                # Use clip_label which matches imagenet_classes
                                label = json_data.get("clip_label", json_data.get("simple_label", "unknown"))
                                samples.append({"image": img, "label": label})

                except Exception as e:
                    print(f"Error reading {tar_path}: {e}")
                    continue

            print(f"Loaded {len(samples)} samples from local cache")
            return samples

    # Fall back to S3
    print("Loading from S3 (this may be slow)...")
    client = get_s3_client(credentials_path)
    bucket = "bucket3"
    prefix = "evaluation_images/imagenet1k/val/"

    paginator = client.get_paginator("list_objects_v2")
    tar_files = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".tar"):
                tar_files.append(obj["Key"])

    tar_files = sorted(tar_files)
    print(f"Found {len(tar_files)} tar files")

    for tar_key in tqdm(tar_files, desc="Downloading and processing"):
        if len(samples) >= num_samples:
            break

        response = client.get_object(Bucket=bucket, Key=tar_key)
        tar_bytes = io.BytesIO(response["Body"].read())

        with tarfile.open(fileobj=tar_bytes, mode="r") as tar:
            members = tar.getnames()
            sample_keys = sorted(set(m.rsplit(".", 1)[0] for m in members))

            for key in sample_keys:
                if len(samples) >= num_samples:
                    break

                image_data = None
                json_data = None

                for ext in ["jpeg", "jpg", "png", "webp"]:
                    try:
                        member = tar.getmember(f"{key}.{ext}")
                        image_data = tar.extractfile(member).read()
                        break
                    except KeyError:
                        continue

                try:
                    member = tar.getmember(f"{key}.json")
                    json_data = json.loads(tar.extractfile(member).read().decode("utf-8"))
                except KeyError:
                    pass

                if image_data and json_data:
                    img = Image.open(io.BytesIO(image_data)).convert("RGB")
                    label = json_data.get("clip_label", json_data.get("simple_label", "unknown"))
                    samples.append({"image": img, "label": label})

    print(f"Loaded {len(samples)} samples from S3")
    return samples


def build_zeroshot_classifier(
    model: Any,
    processor: Any,
    classnames: list[str],
    templates: list[str],
    device: str = "cuda",
) -> torch.Tensor:
    """Build zero-shot classifier weights from class names and templates."""
    print(f"Building zero-shot classifier for {len(classnames)} classes...")

    tokenizer = processor.tokenizer
    zeroshot_weights = []

    with torch.no_grad():
        for classname in tqdm(classnames, desc="Encoding class prompts"):
            texts = [template.format(classname) for template in templates]

            inputs = tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(device)

            if hasattr(model, "get_text_features"):
                text_embeds = model.get_text_features(**inputs)
            else:
                text_outputs = model.text_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
                if hasattr(text_outputs, "pooler_output") and text_outputs.pooler_output is not None:
                    text_embeds = text_outputs.pooler_output
                else:
                    text_embeds = text_outputs.last_hidden_state.mean(dim=1)

            text_embeds = F.normalize(text_embeds, dim=-1)
            class_embedding = text_embeds.mean(dim=0)
            class_embedding = F.normalize(class_embedding, dim=-1)
            zeroshot_weights.append(class_embedding)

    zeroshot_weights = stack_with_bounded_inputs(zeroshot_weights, dim=1)  # [D,num_classes]
    return zeroshot_weights


def compute_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    topk: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    """Compute top-k accuracy."""
    maxk = max(topk)
    batch_size = labels.size(0)

    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(labels.view(1, -1).expand_as(pred))

    results = {}
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        results[f"top{k}"] = correct_k.item() / batch_size * 100

    return results


@torch.no_grad()
def evaluate_zeroshot(
    model: Any,
    processor: Any,
    samples: list[dict[str, Any]],
    zeroshot_weights: torch.Tensor,
    class_to_idx: dict[str, int],
    batch_size: int = 64,
    device: str = "cuda",
) -> dict[str, float]:
    """Run zero-shot evaluation on samples."""
    model.eval()

    all_logits = []
    all_labels = []
    skipped = 0

    num_batches = (len(samples) + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc="Evaluating"):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(samples))
        batch_samples = samples[start_idx:end_idx]

        images = []
        labels = []

        for sample in batch_samples:
            label = sample["label"]

            if label in class_to_idx:
                label_idx = class_to_idx[label]
            else:
                label_lower = label.lower()
                found = False
                for name, idx in class_to_idx.items():
                    if name.lower() == label_lower:
                        label_idx = idx
                        found = True
                        break
                if not found:
                    skipped += 1
                    continue

            images.append(sample["image"])
            labels.append(label_idx)

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt").to(device)

        if hasattr(model, "get_image_features"):
            image_embeds = model.get_image_features(**inputs)
        else:
            vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
            if hasattr(vision_outputs, "pooler_output") and vision_outputs.pooler_output is not None:
                image_embeds = vision_outputs.pooler_output
            else:
                image_embeds = vision_outputs.last_hidden_state.mean(dim=1)

        image_embeds = F.normalize(image_embeds, dim=-1)
        logits = 100.0 * image_embeds @ zeroshot_weights

        all_logits.append(logits.cpu())
        all_labels.extend(labels)

    if skipped > 0:
        print(f"Warning: Skipped {skipped} samples with unknown labels")

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.tensor(all_labels)

    return compute_accuracy(all_logits, all_labels, topk=(1, 5))


def analyze_label_distribution(samples: list[dict[str, Any]], class_to_idx: dict[str, int]) -> None:
    """Analyze label distribution in samples."""
    label_counts = defaultdict(int)
    unknown_labels = set()

    for sample in samples:
        label = sample["label"]
        if label in class_to_idx:
            label_counts[label] += 1
        else:
            label_lower = label.lower()
            found = False
            for name in class_to_idx:
                if name.lower() == label_lower:
                    label_counts[name] += 1
                    found = True
                    break
            if not found:
                unknown_labels.add(label)

    print(f"\n{'=' * 60}")
    print("LABEL DISTRIBUTION ANALYSIS")
    print(f"{'=' * 60}")
    print(f"Total samples: {len(samples)}")
    print(f"Unique known labels: {len(label_counts)}")
    print(f"Unknown labels: {len(unknown_labels)}")

    if unknown_labels:
        print(f"\nUnknown labels (first 10): {list(unknown_labels)[:10]}")

    print(
        f"\nClass coverage: {len(label_counts)}/{len(class_to_idx)} ({100 * len(label_counts) / len(class_to_idx):.1f}%)"
    )

    print("\nFirst 20 labels (in order of appearance):")
    seen = set()
    count = 0
    for sample in samples:
        label = sample["label"]
        if label not in seen:
            seen.add(label)
            print(f"  {count}: {label}")
            count += 1
            if count >= 20:
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Test ImageNet zero-shot with SigLIP2")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10240,
        help="Number of samples to evaluate (default: 10240 = 10 batches x 256 x 4 GPUs)",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for inference (default: 64)")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (default: cuda if available)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="google/siglip2-so400m-patch16-naflex",
        help="SigLIP2 model name from HuggingFace",
    )
    parser.add_argument(
        "--credentials", type=str, default="credentials/gcp_training.secret", help="Path to S3/GCP credentials"
    )
    parser.add_argument(
        "--local_cache", type=str, default="/tmp/imagenet_val_cache", help="Local cache directory for ImageNet val data"
    )
    parser.add_argument("--analyze_labels", action="store_true", help="Analyze label distribution before evaluation")

    args = parser.parse_args()

    print(f"{'=' * 60}")
    print("SIGLIP2 IMAGENET ZERO-SHOT EVALUATION")
    print(f"{'=' * 60}")
    print(f"Model: {args.model_name}")
    print(f"Device: {args.device}")
    print(f"Num samples: {args.num_samples}")
    print(f"Batch size: {args.batch_size}")
    print()

    # Load model and processor
    print("Loading SigLIP2 model and processor...")
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(args.model_name, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)

    model = model.to(args.device)
    model.eval()

    print(f"Model type: {type(model).__name__}")
    print(f"Has get_image_features: {hasattr(model, 'get_image_features')}")
    print(f"Has get_text_features: {hasattr(model, 'get_text_features')}")

    # Build class name to index mapping
    class_to_idx = {name: idx for idx, name in enumerate(imagenet_classes)}
    print(f"Number of ImageNet classes: {len(class_to_idx)}")

    # Load samples
    print(f"\nLoading {args.num_samples} ImageNet validation samples...")
    samples = load_imagenet_samples(
        num_samples=args.num_samples,
        credentials_path=args.credentials,
        local_cache_dir=args.local_cache,
    )

    if not samples:
        print("ERROR: No samples loaded!")
        return

    # Analyze labels if requested
    if args.analyze_labels:
        analyze_label_distribution(samples, class_to_idx)

    # Build zero-shot classifier
    print("\nBuilding zero-shot classifier...")
    zeroshot_weights = build_zeroshot_classifier(
        model=model,
        processor=processor,
        classnames=imagenet_classes,
        templates=imagenet_templates,
        device=args.device,
    )
    print(f"Classifier weights shape: {zeroshot_weights.shape}")

    # Run evaluation
    print("\nRunning zero-shot evaluation...")
    results = evaluate_zeroshot(
        model=model,
        processor=processor,
        samples=samples,
        zeroshot_weights=zeroshot_weights,
        class_to_idx=class_to_idx,
        batch_size=args.batch_size,
        device=args.device,
    )

    # Print results
    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")
    print(f"Samples evaluated: {len(samples)}")
    print(f"Top-1 Accuracy: {results['top1']:.2f}%")
    print(f"Top-5 Accuracy: {results['top5']:.2f}%")
    print()
    print("Expected for SigLIP2 SO400M on full ImageNet val:")
    print("  Top-1: ~70-75%")
    print("  Top-5: ~90-92%")


if __name__ == "__main__":
    main()
