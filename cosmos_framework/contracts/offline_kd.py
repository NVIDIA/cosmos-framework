# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline KD settings: Megatron-LM's ``--kd-*`` flags, the recipe of record, and the resume comparison (``kd_recipe``).

Plain Python, so configs can import it; the loss is ``model.reasoner.offline_kd``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

#: dpl.teacher_cache/2.2: columns and tail draws per row (Megatron ``K22`` / ``M22``).
CACHE_TOP_K, CACHE_DRAWS = 64, 4
TAIL_MODES = ("bucket", "sampled", "data_draw", "drop")
#: Megatron ``kd_recipe.RECIPE`` (the ``OfflineKDConfig`` defaults) and the settings a resume compares
#: (``RESUME_FIELDS``; ``resume_changes`` also compares the teacher identifier, which Megatron does not).
RECIPE = {"alpha": 0.8, "top_k": CACHE_TOP_K, "temperature": 1.0, "tail": "sampled", "tail_samples": CACHE_DRAWS}
RECIPE_TEXT = ", ".join(f"{name} {value}" for name, value in RECIPE.items()) + ", y not in the exact set"
RESUME_FIELDS = ("alpha", "top_k", "temperature", "tail", "tail_samples", "exact_y", "data_draw_calibration")
STATE_KEY = "offline_kd"  # The KD settings' leaf in a checkpoint's trainer state (callbacks.offline_kd_metrics).

#: Teacher batch keys ([B,T,...], aligned with the next-token targets): the loader's output, the loss's input.
TEACHER_FORWARD_KEYS = (
    "teacher_topk_ids",
    "teacher_topk_logp",
    "teacher_tail_logp",
    "teacher_sample_ids",
    "teacher_sample_logp",
    "teacher_next_logp",
    "teacher_next_token",
    "teacher_has",
)
#: ``teacher_next_token`` where the loader's token check dropped the row (Megatron ``DROPPED_NEXT``).
DROPPED_NEXT = -2
TEACHER_FLOAT_KEYS = ("teacher_topk_logp", "teacher_tail_logp", "teacher_sample_logp", "teacher_next_logp")
#: Order of ``OfflineKDStatistics.metric_sums`` (local sums of one microbatch).
METRIC_SUMS = ("ce", "objective", "kl", "covered", "tail_mass", "mismatch", "y_outside", "tail_term", "valid")
#: Megatron's KD report (``make_loss_func``): name -> (numerator, denominator) in ``METRIC_SUMS``.
METRICS = {
    "lm loss": ("ce", "valid"),
    "kd train loss": ("objective", "valid"),
    "kd loss": ("kl", "covered"),
    "kd coverage": ("covered", "valid"),
    "teacher tail mass": ("tail_mass", "covered"),
    "kd token mismatch": ("mismatch", "valid"),
    "kd y outside topk": ("y_outside", "covered"),
    "kd tail term": ("tail_term", "covered"),
}


@dataclass(frozen=True)
class OfflineKDConfig:
    """Megatron's ``--kd-*`` settings (defaults: the recipe of record)."""

    alpha: float = RECIPE["alpha"]
    top_k: int = RECIPE["top_k"]
    temperature: float = RECIPE["temperature"]
    tail: str = RECIPE["tail"]
    tail_samples: int = RECIPE["tail_samples"]
    exact_y: bool = False
    data_draw_calibration: str | None = None  # --kd-data-draw-calib: JSON {"edges": [...], "c": [...]}
    verify_tokens: bool = True  # not --kd-no-verify-tokens
    max_token_mismatch: int = 0  # --pack-plan-max-token-mismatch per sample; -1 = no limit
    min_coverage: float | None = 1.0  # PACK_PLAN_MIN_KD_COVERAGE; None = not checked
    off_recipe: str | None = None  # --kd-off-recipe REASON
    change_at_resume: str | None = None  # --kd-change-at-resume REASON

    @property
    def variant(self) -> bool:  # The scaling ladder's report adds "kd y outside topk" / "kd tail term".
        return self.tail != "bucket" or self.exact_y

    def settings(self) -> dict[str, Any]:
        """The KD settings saved with a checkpoint and compared at a resume. The data-draw calibration enters as the
        table the loss reads ("none" without one), so an edit in place stops a resume and a moved copy does not."""
        out = {name: getattr(self, name) for name in RESUME_FIELDS}
        out["data_draw_calibration"] = calibration_table(self.data_draw_calibration)
        return out

    def differences(self) -> list[str]:
        """Megatron ``kd_recipe.differences`` for the settings that exist here ([] = on the recipe)."""
        out = []
        for name, value in RECIPE.items():
            if name == "tail_samples" and self.tail != RECIPE["tail"]:
                continue  # Only the sampled tail draws.
            if getattr(self, name) != value:
                out.append(f"{name} {getattr(self, name)} (recipe {value})")
        if self.exact_y:
            out.append("exact_y")
        if not self.verify_tokens:
            out.append("verify_tokens off")
        if self.max_token_mismatch != 0:
            out.append(f"max_token_mismatch {self.max_token_mismatch}")
        if self.min_coverage is None or self.min_coverage < 1.0:
            out.append(f"min_coverage {self.min_coverage}")
        return out

    def check(self) -> str:
        """Megatron ``kd_recipe.check`` and ``kd_packplan`` argument checks; return the start-up line."""
        problems = []
        if not 0.0 <= self.alpha <= 1.0:
            problems.append(f"alpha {self.alpha} must be in [0, 1]")
        if self.tail not in TAIL_MODES:
            problems.append(f"tail {self.tail!r} not in {TAIL_MODES}")
        if self.temperature <= 0:
            problems.append(f"temperature {self.temperature} must be > 0")
        if (self.tail != "bucket" or self.exact_y) and self.temperature != 1.0:
            problems.append("tail / exact_y other than the bucket need T 1")
        if self.exact_y and self.tail in ("data_draw", "drop"):
            problems.append(f"exact_y cannot be combined with tail {self.tail}")
        if not 1 <= self.top_k <= CACHE_TOP_K:
            problems.append(f"top_k {self.top_k}: the cache has {CACHE_TOP_K} columns")
        if (self.tail == "sampled" or self.exact_y) and self.top_k != CACHE_TOP_K:
            problems.append(f"tail sampled / exact_y need top_k {CACHE_TOP_K}")
        if self.tail == "sampled" and not 1 <= self.tail_samples <= CACHE_DRAWS:
            problems.append(f"tail_samples {self.tail_samples}: the cache stores {CACHE_DRAWS} draws")
        if self.data_draw_calibration is not None and self.tail != "data_draw":
            problems.append("data_draw_calibration without tail data_draw")
        if self.off_recipe is not None and not str(self.off_recipe).strip():
            problems.append("kd_off_recipe needs a reason")
        if self.min_coverage is not None and not 0.0 < self.min_coverage <= 1.0:
            problems.append(f"min_coverage {self.min_coverage} must be in (0, 1] or None")
        if self.max_token_mismatch < -1:
            problems.append(f"max_token_mismatch {self.max_token_mismatch} must be >= -1 (-1 = no limit)")
        diffs = self.differences()
        if diffs and not self.off_recipe:
            problems.append(f"off the recipe of record without kd_off_recipe: {'; '.join(diffs)} ({RECIPE_TEXT})")
        if self.off_recipe and not diffs:
            problems.append(f"kd_off_recipe {self.off_recipe!r} on the recipe of record: drop it")
        if problems:
            raise ValueError("[offline-kd] " + "; ".join(problems))
        if diffs:
            return f"[offline-kd] OFF the recipe of record ({self.off_recipe!r}): {'; '.join(diffs)}"
        return f"[offline-kd] on the recipe of record: {RECIPE_TEXT}"


#: Policy field ``kd_<name>`` -> ``OfflineKDConfig.<name>``; the calibration is ``kd_data_draw_calib``.
POLICY_FIELDS = ("alpha", "top_k", "temperature", "tail", "tail_samples", "exact_y", "verify_tokens",
                 "max_token_mismatch", "min_coverage", "off_recipe", "change_at_resume")  # fmt: skip


def offline_kd_config(policy: Any) -> OfflineKDConfig | None:
    """The policy's KD settings. Without KD, a KD setting off its default stops the run: it would train CE only."""
    if getattr(policy, "offline_kd", False):  # a config.yaml saved before KD reaches here without the key
        return OfflineKDConfig(**{name: getattr(policy, f"kd_{name}") for name in POLICY_FIELDS},
                               data_draw_calibration=policy.kd_data_draw_calib)  # fmt: skip
    default = OfflineKDConfig()
    changed = [f"kd_{name}" for name in POLICY_FIELDS if name != "change_at_resume"
               and getattr(policy, f"kd_{name}", getattr(default, name)) != getattr(default, name)]  # fmt: skip
    if getattr(policy, "kd_data_draw_calib", None) is not None:
        changed.append("kd_data_draw_calib")
    if changed:
        raise ValueError(f"{', '.join(changed)} set without offline_kd: this run would train CE only (set "
                         "offline_kd=true with data_train=text_pretrain_pack_plan_kd, or drop them)")  # fmt: skip
    return None  # kd_change_at_resume may stay: a run without KD resuming a KD checkpoint needs it


def reduce_metric_sums(sums: Any, variant: bool) -> dict[str, float]:
    """Megatron's ``[sum, count]`` report values of one step's ``metric_sums`` tensor (summed over microbatches and
    ranks); the last two entries only for a ``variant`` tail, as ``make_loss_func``."""
    s = dict(zip(METRIC_SUMS, sums.tolist(), strict=True))
    names = list(METRICS)[: None if variant else -2]
    return {name: s[METRICS[name][0]] / max(s[METRICS[name][1]], 1.0) for name in names}


def calibration_table(path: str | None) -> dict[str, list[float]] | str:
    """The ``{"edges", "c"}`` table of a data-draw calibration JSON as floats, as ``DataDrawCalibration`` reads it;
    "none" without a calibration."""
    if not path:  # None or "": the loss runs without a calibration
        return "none"
    with open(path) as f:
        table = json.load(f)
    return {key: [float(x) for x in table[key]] for key in ("edges", "c")}


def resume_changes(saved: dict[str, Any] | None, now: dict[str, Any]) -> list[str]:
    """Megatron ``kd_recipe.resume_changes`` for a KD run: the settings that differ from the checkpoint's ``saved``
    (None = trained without KD); a field the checkpoint lacks is not compared. Beyond Megatron's check 5, the teacher's
    content identifier (``teacher``, saved by ``callbacks.offline_kd_metrics``) is compared when both carry one."""
    if saved is None:
        return ["KD off in the checkpoint's run, on now"]
    out = []
    for name in (*RESUME_FIELDS, "teacher"):
        if name == "tail_samples" and not saved.get("tail") == "sampled" == now["tail"]:
            continue
        old, new = saved.get(name), (now.get(name) if name == "teacher" else now[name])
        if old is None or new is None:
            continue
        if not (abs(float(old) - new) <= 1e-12 if isinstance(new, float) else old == new):
            out.append(f"{name} {old} -> {new}")
    return out
