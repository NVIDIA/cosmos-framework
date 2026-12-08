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

"""Diff two model-input-probe dumps (i4 vs cosmos-rl).

Loads ``stepNNNNN_rankNNN.pt`` files written by ``input_probe.py`` from two
directories and compares every cached model/loss tensor exactly, including
labels, pixels, vision grids, position ids, and masks. Known i4-only telemetry
keys are ignored by default because the i4 HF wrapper strips them before the
raw model forward; pass ``--strict-keys`` to include them.

Usage:
    .venv/bin/python cosmos_framework/tools/compare_input_probes.py \
        --i4-dir  /lustre/.../input_probe/i4_det_13 \
        --crl-dir /lustre/.../input_probe/cosmos_rl
"""

from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict
from typing import Any

import torch

_FNAME = re.compile(r"step(\d+)_rank(\d+)\.pt$")
_LOSS_FNAME = re.compile(r"step(\d+)_rank(\d+)_loss_reduction\.pt$")
_IDENTITY_KEYS = {"__key__", "__url__"}
_BENIGN_KEYS = {
    "__key__",
    "__url__",
    "_aug_step_times",
    "_sample_time",
    "collated",
    "content_tokens",
    "dataset_name",
    "dataset_num_urls",
    "dataset_weight",
    "dialog_str",
    "ignore_index",
    "pad_token_id",
    "predicted_runtime_ms",
    "raw_image",
    "raw_video",
    "sample_epoch",
    "sample_index",
    "sample_rank",
    "sample_worker_id",
    "seq_max_len",
    "sum_len_sq",
    "supervised_tokens",
    "token_mask",
}


def _index(d: str) -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    if not os.path.isdir(d):
        return out
    for f in os.listdir(d):
        m = _FNAME.search(f)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = os.path.join(d, f)
    return out


def _index_loss(d: str) -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    if not os.path.isdir(d):
        return out
    for filename in os.listdir(d):
        match = _LOSS_FNAME.search(filename)
        if match:
            out[(int(match.group(1)), int(match.group(2)))] = os.path.join(d, filename)
    return out


def _load(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _parity_path(path: str) -> str:
    return path.removesuffix(".pt") + "_parity.pt"


def _flatten(value: object, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key, nested_value in value.items():
            nested_prefix = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(nested_value, nested_prefix))
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for index, nested_value in enumerate(value):
            result.update(_flatten(nested_value, f"{prefix}[{index}]"))
        return result
    return {prefix: value}


def _cmp_tensor(a: torch.Tensor | None, b: torch.Tensor | None) -> str:
    if a is None and b is None:
        return "both-absent"
    if (a is None) != (b is None):
        return f"PRESENCE i4={a is not None} crl={b is not None}"
    if tuple(a.shape) != tuple(b.shape):
        return f"SHAPE i4={tuple(a.shape)} crl={tuple(b.shape)}"
    if a.dtype != b.dtype:
        return f"DTYPE i4={a.dtype} crl={b.dtype}"
    a_bytes = a.contiguous().reshape(-1).view(torch.uint8)  # [N_bytes]
    b_bytes = b.contiguous().reshape(-1).view(torch.uint8)  # [N_bytes]
    if torch.equal(a_bytes, b_bytes):
        return "equal"

    n_byte_diff = int((a_bytes != b_bytes).sum().item())
    n_diff = int((a != b).sum().item())
    if a.is_floating_point():
        diff = (a.to(torch.float64) - b.to(torch.float64)).abs()  # [*shape]
        return (
            f"VALUES max|Δ|={diff.max().item():.9g} "
            f"n_diff={n_diff}/{a.numel()} byte_diff={n_byte_diff}/{a_bytes.numel()}"
        )
    if a.is_complex():
        diff = (a.to(torch.complex128) - b.to(torch.complex128)).abs()  # [*shape]
        return (
            f"VALUES max|Δ|={diff.max().item():.9g} "
            f"n_diff={n_diff}/{a.numel()} byte_diff={n_byte_diff}/{a_bytes.numel()}"
        )
    return f"VALUES n_diff={n_diff}/{a.numel()} byte_diff={n_byte_diff}/{a_bytes.numel()}"


def _is_tensor_fingerprint(value: Any) -> bool:
    return isinstance(value, dict) and "shape" in value and "dtype" in value


def _is_none_value(record: dict[str, Any], key: str) -> bool:
    value = record.get(key)
    return isinstance(value, dict) and value.get("type") == "NoneType"


def _is_benign_parity_field(section: str, field: str, strict: bool, ignored_tensors: set[str]) -> bool:
    if strict:
        return False
    if ".mesh_dim_names[" in field:
        return True
    if field == "model.config_sha256":
        return True
    return section == "pre_forward" and any(
        field == f"effective_inputs.{key}" or field.startswith(f"effective_inputs.{key}.")
        for key in _BENIGN_KEYS | ignored_tensors
    )


def _forward_keys(record: dict[str, Any], strict_keys: bool) -> set[str]:
    keys = set(record.get("forward_keys", record.get("keys", [])))
    if not strict_keys:
        keys -= _BENIGN_KEYS
    return keys


def _cmp_fingerprint(a: dict[str, Any] | None, b: dict[str, Any] | None) -> str:
    if a is None and b is None:
        return "both-absent"
    if (a is None) != (b is None):
        return f"PRESENCE i4={a is not None} crl={b is not None}"
    for field in ("shape", "dtype", "numel", "nbytes"):
        if field in a and field in b and a[field] != b[field]:
            return f"{field.upper()} i4={a[field]} crl={b[field]}"
    for hash_name in ("sha256", "sha1"):
        if hash_name in a and hash_name in b:
            return "equal" if a[hash_name] == b[hash_name] else f"{hash_name.upper()} differs"
    for field in ("sum", "mean", "absmax"):
        if field in a and field in b and a[field] != b[field]:
            return f"{field.upper()} i4={a[field]} crl={b[field]}"
    return "equal"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--i4-dir", required=True)
    ap.add_argument("--crl-dir", required=True)
    ap.add_argument("--max-print", type=int, default=40, help="max per-step lines to print")
    ap.add_argument("--expected-steps", type=int)
    ap.add_argument("--expected-ranks", type=int)
    ap.add_argument("--ignore-tensors", default="", help="comma-separated direct tensor keys")
    ap.add_argument(
        "--strict-keys",
        action="store_true",
        help="include telemetry/debug keys that are normally stripped before the raw model forward",
    )
    args = ap.parse_args()
    ignored_tensors = {key.strip() for key in args.ignore_tensors.split(",") if key.strip()}

    ai = _index(args.i4_dir)
    ac = _index(args.crl_dir)
    coverage_error = False
    if args.expected_steps is not None and args.expected_ranks is not None:
        expected = {(step, rank) for step in range(args.expected_steps) for rank in range(args.expected_ranks)}
        for name, index in (("i4", ai), ("crl", ac)):
            missing = sorted(expected - set(index))
            if missing:
                coverage_error = True
                print(f"{name} missing {len(missing)} input probes; first={missing[:5]}")
    common = sorted(set(ai) & set(ac))
    print(f"i4 files={len(ai)}  crl files={len(ac)}  common (step,rank)={len(common)}")
    if not common:
        print("No overlapping (step, rank) dumps yet. Are both jobs past step 0?")
        print(f"  i4 sample keys : {sorted(ai)[:5]}")
        print(f"  crl sample keys: {sorted(ac)[:5]}")
        raise SystemExit(1)

    agg: dict[str, int] = defaultdict(int)
    seq_len_mismatch: list[tuple[int, int, int, int]] = []
    printed = 0
    for step, rank in common:
        ri = _load(ai[(step, rank)])
        rc = _load(ac[(step, rank)])
        reci, recc = ri["record"], rc["record"]
        ti, tc = ri["tensors"], rc["tensors"]
        issues: list[str] = []

        # Compare effective forward-key presence. Treat an explicit None as
        # equivalent to omitting an argument whose model default is None.
        ki = _forward_keys(reci, args.strict_keys)
        kc = _forward_keys(recc, args.strict_keys)
        i4_only = {key for key in ki - kc if not _is_none_value(reci, key)}
        crl_only = {key for key in kc - ki if not _is_none_value(recc, key)}
        ki -= {key for key in ki - kc if _is_none_value(reci, key)}
        kc -= {key for key in kc - ki if _is_none_value(recc, key)}
        if ki != kc:
            issues.append(f"KEYS i4-only={sorted(i4_only)} crl-only={sorted(crl_only)}")
            agg["keys"] += 1

        # Padded sequence length is useful even for legacy schema-v1 dumps.
        si, sc = reci.get("seq_len"), recc.get("seq_len")
        if si != sc:
            issues.append(f"SEQ_LEN i4={si} crl={sc}")
            agg["seq_len"] += 1
            seq_len_mismatch.append((step, rank, si, sc))

        for key in sorted(_IDENTITY_KEYS):
            if key in reci and key in recc and reci[key] != recc[key]:
                issues.append(f"{key}: sample identity differs")
                agg[f"identity:{key}"] += 1

        # Schema v2 saves every direct tensor in full. The fingerprint fallback
        # keeps comparisons useful for older dumps that only stored small masks.
        tensor_keys = {
            key
            for key in set(ti) | set(tc) | set(reci) | set(recc)
            if (args.strict_keys or key not in _BENIGN_KEYS)
            and (
                key in ti or key in tc or _is_tensor_fingerprint(reci.get(key)) or _is_tensor_fingerprint(recc.get(key))
            )
        }
        for key in sorted(tensor_keys):
            if key in ignored_tensors or (not args.strict_keys and key in _BENIGN_KEYS):
                continue
            if key in ti or key in tc:
                res = _cmp_tensor(ti.get(key), tc.get(key))
            else:
                fi = reci.get(key) if _is_tensor_fingerprint(reci.get(key)) else None
                fc = recc.get(key) if _is_tensor_fingerprint(recc.get(key)) else None
                res = _cmp_fingerprint(fi, fc)
            if res not in ("equal", "both-absent"):
                issues.append(f"{key}: {res}")
                agg[f"tensor:{key}"] += 1

        parity_i4_path = _parity_path(ai[(step, rank)])
        parity_crl_path = _parity_path(ac[(step, rank)])
        parity_i4_exists = os.path.exists(parity_i4_path)
        parity_crl_exists = os.path.exists(parity_crl_path)
        if parity_i4_exists != parity_crl_exists:
            issues.append(f"PARITY PRESENCE i4={parity_i4_exists} crl={parity_crl_exists}")
            agg["parity:presence"] += 1
        elif parity_i4_exists:
            parity_i4 = _load(parity_i4_path).get("sections", {})
            parity_crl = _load(parity_crl_path).get("sections", {})
            for section in sorted(set(parity_i4) | set(parity_crl)):
                flat_i4 = _flatten(parity_i4.get(section))
                flat_crl = _flatten(parity_crl.get(section))
                differing_fields = [
                    field
                    for field in sorted(set(flat_i4) | set(flat_crl))
                    if not _is_benign_parity_field(section, field, args.strict_keys, ignored_tensors)
                    and (field not in flat_i4 or field not in flat_crl or flat_i4[field] != flat_crl[field])
                ]
                if differing_fields:
                    preview = differing_fields[:5]
                    suffix = (
                        f" (+{len(differing_fields) - len(preview)} more)"
                        if len(differing_fields) > len(preview)
                        else ""
                    )
                    issues.append(f"parity:{section} differs at {preview}{suffix}")
                    agg[f"parity:{section}"] += 1

        if issues and printed < args.max_print:
            print(f"[step {step:4d} rank {rank:3d}] " + " | ".join(issues))
            printed += 1

    print("\n=== aggregate mismatches across", len(common), "(step,rank) pairs ===")
    if not agg:
        schema_versions = {_load(path)["record"].get("schema_version", 1) for path in (ai[common[0]], ac[common[0]])}
        if min(schema_versions) >= 2:
            print("  NONE — all cached model-forward tensors and labels are byte-identical.")
        else:
            print("  NONE among values available in legacy probe dumps.")
            print("  Re-run both jobs with schema-v2 probes for exact pixels/grids/labels.")
    else:
        for k, v in sorted(agg.items(), key=lambda x: -x[1]):
            print(f"  {k:16s}: {v} pairs differ")
    if seq_len_mismatch:
        ex = seq_len_mismatch[:10]
        print("\n  seq_len examples (step, rank, i4, crl):", ex)

    loss_i4 = _index_loss(args.i4_dir)
    loss_crl = _index_loss(args.crl_dir)
    common_loss = sorted(set(loss_i4) & set(loss_crl))
    if args.expected_steps is not None and args.expected_ranks is not None:
        expected = {(step, rank) for step in range(args.expected_steps) for rank in range(args.expected_ranks)}
        for name, index in (("i4", loss_i4), ("crl", loss_crl)):
            missing = sorted(expected - set(index))
            if missing:
                coverage_error = True
                print(f"{name} missing {len(missing)} loss probes; first={missing[:5]}")
    print(f"\nloss-reduction files: i4={len(loss_i4)} crl={len(loss_crl)} common (step,rank)={len(common_loss)}")
    loss_agg: dict[str, int] = defaultdict(int)
    loss_printed = 0
    for step, rank in common_loss:
        record_i4 = {key: value for key, value in _load(loss_i4[(step, rank)]).items() if key != "tag"}
        record_crl = {key: value for key, value in _load(loss_crl[(step, rank)]).items() if key != "tag"}
        flat_i4 = _flatten(record_i4)
        flat_crl = _flatten(record_crl)
        differences = [
            field
            for field in sorted(set(flat_i4) | set(flat_crl))
            if field not in flat_i4 or field not in flat_crl or flat_i4[field] != flat_crl[field]
        ]
        if differences:
            for field in differences:
                loss_agg[field.split(".", 1)[0]] += 1
            if loss_printed < args.max_print:
                preview = differences[:10]
                suffix = f" (+{len(differences) - len(preview)} more)" if len(differences) > len(preview) else ""
                print(f"[loss step {step:4d} rank {rank:3d}] differs at {preview}{suffix}")
                loss_printed += 1
    if not loss_agg:
        print("  NONE — all local and reduced weighted-loss values are byte-identical.")
    else:
        print("=== aggregate loss-reduction mismatch fields ===")
        for key, value in sorted(loss_agg.items(), key=lambda item: -item[1]):
            print(f"  {key:24s}: {value}")
    if coverage_error or agg or loss_agg:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
