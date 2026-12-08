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

"""Pre-download HuggingFace models to shared NFS cache.

Run this script BEFORE submitting multi-node training jobs to avoid
race conditions where all ranks try to download models simultaneously.

Usage:
    # Download all required models to your cache directory
    python projects/cosmos3/cosmos3/tools/tokenizer/visual/data/download_pretrained_models.py

    # Specify custom cache directory
    python projects/cosmos3/cosmos3/tools/tokenizer/visual/data/download_pretrained_models.py \
        --cache_dir /path/to/cache

    # Download specific model only
    python projects/cosmos3/cosmos3/tools/tokenizer/visual/data/download_pretrained_models.py \
        --model google/siglip2-so400m-patch16-naflex
"""

import argparse
import os
import sys
from pathlib import Path


def _ensure_repo_root_on_sys_path() -> None:
    """Add the package project root to sys.path so direct path execution can import `cosmos3.*`."""
    repo_root = Path(__file__).resolve().parents[5]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


_ensure_repo_root_on_sys_path()

from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    SEMANTIC_SIGLIP2_MODEL_ID,
    SEMANTIC_SIGLIP2_REQUIRED_FILES,
    SEMANTIC_SIGLIP2_REVISION,
)
from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_hf_cache_dir, resolve_user_root

# Models required by cosmos3/tokenizer
REQUIRED_MODELS = {
    # Main vision-language model + tokenizer (both use the same model)
    # - sparse_autoencoder.py:1085 - Siglip2Model for encoder/teacher
    # - sparse_preprocessors.py:142 - AutoTokenizer for text preprocessing
    "google/siglip2-so400m-patch16-naflex": {
        "type": "siglip2_full",
        "description": "SigLIP2 SO400M - encoder, teacher, and tokenizer",
    },
    # Qwen3-0.6B text decoder for S3 mid-training (ITG loss)
    # - text_decoder.py - AutoModelForCausalLM for text generation
    # - sparse_preprocessors.py:134 - AutoTokenizer for caption preprocessing
    "Qwen/Qwen3-0.6B": {
        "type": "causal_lm_full",
        "description": "Qwen3-0.6B - text decoder and tokenizer for ITG",
    },
    # Nemotron-3-2B text decoder for S3/S4 training and offline evaluation.
}
DEFAULT_REQUIRED_MODEL_NAMES = (
    "google/siglip2-so400m-patch16-naflex",
    "Qwen/Qwen3-0.6B",
)


def get_default_cache_dir() -> str:
    """Get the default tokenizer HuggingFace cache directory."""
    return str(resolve_hf_cache_dir())


def download_model_snapshot(
    model_name: str,
    cache_dir: str,
    revision: str | None,
    required_files: tuple[str, ...] | None = None,
) -> bool:
    """Materialize repository files without instantiating a multi-billion-parameter model."""
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=model_name,
            cache_dir=cache_dir,
            revision=revision,
            allow_patterns=list(required_files) if required_files is not None else None,
        )
        print("  ✓ Successfully downloaded repository snapshot")
        return True
    except Exception as error:
        print(f"  ✗ Failed to download repository snapshot: {error}")
        return False


def download_siglip2_model(model_name: str, cache_dir: str, revision: str | None = None) -> bool:
    """Download SigLIP2 model (vision + text).

    Args:
        model_name: HuggingFace model name
        cache_dir: Directory to cache the model
        revision: Exact HuggingFace snapshot revision when reproducibility is required

    Returns:
        True if successful, False otherwise
    """
    try:
        from transformers import Siglip2Model

        print(f"  Downloading Siglip2Model from {model_name}...")
        model = Siglip2Model.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            revision=revision,
        )
        print(f"  ✓ Successfully downloaded Siglip2Model")

        # Also verify we can access vision and text components
        _ = model.vision_model
        _ = model.text_model
        print(f"  ✓ Verified vision_model and text_model components")

        # Clean up memory
        del model
        return True

    except Exception as e:
        print(f"  ✗ Failed to download Siglip2Model: {e}")
        return False


def download_causal_lm_model(model_name: str, cache_dir: str, revision: str | None = None) -> bool:
    """Download a causal LM used as a text decoder.

    Args:
        model_name: HuggingFace model name
        cache_dir: Directory to cache the model
        revision: Exact HuggingFace snapshot revision when reproducibility is required

    Returns:
        True if successful, False otherwise
    """
    try:
        from transformers import AutoModelForCausalLM

        print(f"  Downloading AutoModelForCausalLM from {model_name}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            revision=revision,
            torch_dtype="bfloat16",
            trust_remote_code=True,
        )
        print(f"  ✓ Successfully downloaded causal LM")
        print(f"    hidden_size: {model.config.hidden_size}")
        print(f"    num_layers: {model.config.num_hidden_layers}")
        print(f"    vocab_size: {model.config.vocab_size}")

        del model
        return True

    except Exception as e:
        print(f"  ✗ Failed to download causal LM: {e}")
        return False


def download_tokenizer(model_name: str, cache_dir: str, revision: str | None = None) -> bool:
    """Download tokenizer.

    Args:
        model_name: HuggingFace model name
        cache_dir: Directory to cache the tokenizer
        revision: Exact HuggingFace snapshot revision when reproducibility is required

    Returns:
        True if successful, False otherwise
    """
    try:
        from transformers import AutoTokenizer

        print(f"  Downloading AutoTokenizer from {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            revision=revision,
            trust_remote_code=True,
        )
        print(f"  ✓ Successfully downloaded AutoTokenizer")
        print(f"    Vocab size: {tokenizer.vocab_size}")

        del tokenizer
        return True

    except Exception as e:
        print(f"  ✗ Failed to download AutoTokenizer: {e}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-download HuggingFace models for multi-node training")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Cache directory (default: auto-detected from username)",
    )
    parser.add_argument(
        "--user",
        type=str,
        default=None,
        help="Username for cache path (default: auto-detected)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Download specific model only (default: download all required models)",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Exact HuggingFace revision for --model (explicit SigLIP2 downloads default to the semantic pin)",
    )
    parser.add_argument(
        "--snapshot-only",
        "--snapshot_only",
        action="store_true",
        help="Download repository files without instantiating the model (requires --model)",
    )
    args = parser.parse_args()
    if args.snapshot_only and args.model is None:
        parser.error("--snapshot-only requires --model")

    # Set cache directory
    if args.cache_dir:
        cache_dir = args.cache_dir
    elif args.user:
        cache_dir = str(resolve_user_root(args.user) / "cosmos-framework-cache" / "huggingface")
    else:
        cache_dir = get_default_cache_dir()

    # Set environment variables
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = os.path.join(cache_dir, "hub")
    os.environ["TRANSFORMERS_CACHE"] = os.path.join(cache_dir, "transformers")

    # Create cache directory
    os.makedirs(cache_dir, exist_ok=True)

    print("=" * 60)
    print("Pre-downloading HuggingFace models for cosmos3/tokenizer")
    print("=" * 60)
    print(f"Cache directory: {cache_dir}")
    print()

    # Check for HF_TOKEN
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        print("HF_TOKEN: set")
    else:
        print("HF_TOKEN: not set (some gated models may fail)")
    print()

    # Determine which models to download
    if args.model:
        if args.model not in REQUIRED_MODELS:
            print(f"Warning: {args.model} not in required models list")
            models_to_download = {args.model: {"type": "unknown", "description": "user-specified"}}
        else:
            models_to_download = {args.model: REQUIRED_MODELS[args.model]}
    else:
        models_to_download = {name: REQUIRED_MODELS[name] for name in DEFAULT_REQUIRED_MODEL_NAMES}

    # Download models
    success_count = 0
    fail_count = 0

    for model_name, model_info in models_to_download.items():
        revision = args.revision
        if args.model == SEMANTIC_SIGLIP2_MODEL_ID and revision is None:
            revision = SEMANTIC_SIGLIP2_REVISION
        print(f"[{model_info['type']}] {model_name}")
        print(f"  Description: {model_info['description']}")
        if revision is not None:
            print(f"  Revision: {revision}")

        if args.snapshot_only:
            required_files = SEMANTIC_SIGLIP2_REQUIRED_FILES if model_name == SEMANTIC_SIGLIP2_MODEL_ID else None
            success = download_model_snapshot(model_name, cache_dir, revision, required_files)
        elif model_info["type"] == "siglip2":
            success = download_siglip2_model(model_name, cache_dir, revision)
        elif model_info["type"] == "tokenizer":
            success = download_tokenizer(model_name, cache_dir, revision)
        elif model_info["type"] == "siglip2_full":
            # Download both model and tokenizer from the same model name
            success1 = download_siglip2_model(model_name, cache_dir, revision)
            success2 = download_tokenizer(model_name, cache_dir, revision)
            success = success1 and success2
        elif model_info["type"] == "causal_lm_full":
            # Download a causal LM (for text decoder) and its tokenizer.
            success1 = download_causal_lm_model(model_name, cache_dir, revision)
            success2 = download_tokenizer(model_name, cache_dir, revision)
            success = success1 and success2
        else:
            # Try both
            success = download_siglip2_model(model_name, cache_dir, revision)
            if not success:
                success = download_tokenizer(model_name, cache_dir, revision)

        if success:
            success_count += 1
        else:
            fail_count += 1
        print()

    # Summary
    print("=" * 60)
    print(f"Download complete: {success_count} succeeded, {fail_count} failed")
    print("=" * 60)

    if fail_count == 0:
        print()
        print("All models downloaded successfully!")
        print()
        print("You can now submit multi-node training jobs with:")
        print("  PYTHONPATH=. python projects/cosmos3/cosmos3/scripts/training/tokenizer/visual/_submit_gb200.py \\")
        print("      --exp_name uniae_siglip2_so400m_video_s1_gcp \\")
        print("      --nnode 8")
    else:
        print()
        print("Some models failed to download. Please check errors above.")
        print("You may need to set HF_TOKEN for gated models:")
        print("  export HF_TOKEN=your_huggingface_token")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
