# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
the internal repository Attention Subpackage:
Unit tests for backend filtering via environment variables.
"""

import os
import unittest
from unittest.mock import patch

import pytest
import torch

from cosmos_framework.model.attention.support.environment import (
    filter_attention_backends,
    filter_attention_merge_backends,
    filter_multi_dim_attention_backends,
    is_torch_exporting,
    parse_backend_filter,
)


@pytest.mark.L0
class TestParseBackendFilter(unittest.TestCase):
    """Test the parse_backend_filter function."""

    def test_basic_functionality(self):
        """Test basic ban-list and allow-list functionality."""
        default = ["flash2", "natten", "cudnn"]

        # Empty/None returns defaults
        assert parse_backend_filter(None, default) == default
        assert parse_backend_filter("", default) == default
        assert parse_backend_filter("  ", default) == default

        # Ban-list mode
        assert parse_backend_filter("-flash2", default) == ["natten", "cudnn"]
        assert parse_backend_filter("-flash2,-cudnn", default) == ["natten"]
        assert parse_backend_filter("-flash2,-natten", ["flash2", "natten"]) == []

        # Allow-list mode
        assert parse_backend_filter("natten", default) == ["natten"]
        assert parse_backend_filter("flash2,natten", default) == ["flash2", "natten"]

        # Preserves order from defaults
        default_ordered = ["flash3", "flash2", "natten", "cudnn"]
        assert parse_backend_filter("cudnn,flash2", default_ordered) == ["flash2", "cudnn"]

        # Whitespace handling
        assert parse_backend_filter(" flash2 , natten ", default) == ["flash2", "natten"]
        assert parse_backend_filter(" -flash2 , -cudnn ", default) == ["natten"]

        # Empty items ignored
        assert parse_backend_filter("flash2,,natten", ["flash2", "natten"]) == ["flash2", "natten"]

    def test_invalid_ban_backends_warns(self):
        """Test that invalid backends in ban-list only issue warnings (not errors)."""
        default = ["flash2", "natten", "cudnn"]

        # Invalid ban backends should just warn, not error (they may not be available on this GPU)
        result = parse_backend_filter("-flash3", default)
        assert result == default  # Nothing removed since flash3 wasn't in the list

        result = parse_backend_filter("-flash2,-invalid_backend", default)
        assert result == ["natten", "cudnn"]  # flash2 removed, invalid_backend ignored with warning

    def test_error_mixing_bans_and_allows(self):
        """Test that mixing bans and allows raises an error."""
        default = ["flash2", "natten", "cudnn"]
        # This should raise ValueError about mixing ban-list and allow-list
        with pytest.raises(ValueError, match="Cannot mix ban-list"):
            parse_backend_filter("-flash2,natten", default)

    def test_error_invalid_allow_backends(self):
        """Test that invalid backends in allow-list raise an error."""
        default = ["flash2", "natten", "cudnn"]
        # This should raise ValueError about invalid backend in allow-list
        with pytest.raises(ValueError, match=r"Invalid backend\(s\) in allow-list: \['flash3'\]"):
            parse_backend_filter("flash3", default)

    def test_opt_in_backends(self):
        """Opt-in backends validate as filter names but are only included when allow-listed."""
        default = ["flash2", "natten", "cudnn"]
        opt_in = ("sdpa",)

        # No filter: defaults unchanged; opt-in backends are never added.
        assert parse_backend_filter(None, default, opt_in_backends=opt_in) == default
        assert parse_backend_filter("", default, opt_in_backends=opt_in) == default

        # Allow-list: opt-in names are valid and sort after the defaults.
        assert parse_backend_filter("sdpa", default, opt_in_backends=opt_in) == ["sdpa"]
        assert parse_backend_filter("cudnn,sdpa", default, opt_in_backends=opt_in) == ["cudnn", "sdpa"]

        # Ban-list: banning an opt-in name is a silent no-op (no warning, defaults kept).
        with patch("cosmos_framework.model.attention.support.environment.log") as mock_log:
            assert parse_backend_filter("-sdpa", default, opt_in_backends=opt_in) == default
        mock_log.warning.assert_not_called()

        # Banning a default still removes it; the opt-in backend is not added.
        assert parse_backend_filter("-cudnn", default, opt_in_backends=opt_in) == ["flash2", "natten"]

        # Without opt_in_backends the name is still invalid in an allow-list.
        with pytest.raises(ValueError, match=r"Invalid backend\(s\) in allow-list: \['sdpa'\]"):
            parse_backend_filter("sdpa", default)

    def test_unavailable_backends(self):
        """Known unavailable backends validate but never enter the filtered list."""
        filter_kwargs = {"opt_in_backends": ("sdpa",), "unavailable_backends": ("cudnn",)}

        assert parse_backend_filter("cudnn", [], **filter_kwargs) == []
        assert parse_backend_filter("cudnn,sdpa", [], **filter_kwargs) == ["sdpa"]
        with pytest.raises(ValueError, match=r"Invalid backend\(s\) in allow-list: \['typo'\]"):
            parse_backend_filter("cudnn,typo", [], **filter_kwargs)

        with patch("cosmos_framework.model.attention.support.environment.log") as mock_log:
            assert parse_backend_filter("-cudnn", [], **filter_kwargs) == []
        mock_log.warning.assert_not_called()

    def test_error_case_sensitivity_allow(self):
        """Test that backend names are case-sensitive in allow-list."""
        default = ["flash2", "natten"]
        # Matching on the rejected name pins the case-sensitivity behavior: if the
        # allow-list were ever lower-cased, "Flash2" would resolve to a valid backend
        # and no error would be raised at all.
        with pytest.raises(ValueError, match=r"Invalid backend\(s\) in allow-list: \['Flash2'\]"):
            parse_backend_filter("Flash2", default)

    @pytest.mark.CPU
    def test_is_torch_exporting_detects_legacy_onnx_export(self):
        with patch("torch.onnx.is_in_onnx_export", return_value=True):
            assert is_torch_exporting()

    @pytest.mark.CPU
    def test_is_torch_exporting_flag_true(self):
        with patch.object(torch.compiler, "_is_exporting_flag", True):
            assert is_torch_exporting()

    @pytest.mark.CPU
    def test_is_torch_exporting_flag_takes_precedence(self):
        with (
            patch.object(torch.compiler, "_is_exporting_flag", False),
            patch.object(torch.compiler, "is_exporting", return_value=True),
        ):
            assert not is_torch_exporting()

    @pytest.mark.CPU
    def test_is_torch_exporting_falls_back_without_flag(self):
        with patch.dict(torch.compiler.__dict__):
            del torch.compiler.__dict__["_is_exporting_flag"]
            with patch.object(torch.compiler, "is_exporting", return_value=True):
                assert is_torch_exporting()


@pytest.mark.L0
class TestFilterAPIs(unittest.TestCase):
    """Test the filter_*_backends functions."""

    def setUp(self):
        """Save and clear environment variables before each test."""
        self.saved_env = {}
        for var in ["COSMOS_ATTN_BACKENDS", "COSMOS_ATTN_BACKENDS_MULTIDIM", "COSMOS_ATTN_BACKENDS_MERGE"]:
            self.saved_env[var] = os.environ.get(var)
            if var in os.environ:
                del os.environ[var]

    def tearDown(self):
        """Restore environment variables after each test."""
        for var, value in self.saved_env.items():
            if value is not None:
                os.environ[var] = value
            elif var in os.environ:
                del os.environ[var]

    def test_attention_backends_no_env_var(self):
        """Test filter_attention_backends with no env var returns defaults."""
        default = ["flash2", "natten"]
        result = filter_attention_backends(default)
        assert result == default

    def test_attention_backends_ban_list(self):
        """Test filter_attention_backends with ban-list."""
        os.environ["COSMOS_ATTN_BACKENDS"] = "-flash2"
        default = ["flash2", "natten", "cudnn"]
        result = filter_attention_backends(default)
        assert result == ["natten", "cudnn"]

    def test_attention_backends_allow_list(self):
        """Test filter_attention_backends with allow-list."""
        os.environ["COSMOS_ATTN_BACKENDS"] = "natten"
        default = ["flash2", "natten", "cudnn"]
        result = filter_attention_backends(default)
        assert result == ["natten"]

    def test_multi_dim_backends_no_env_var(self):
        """Test filter_multi_dim_attention_backends with no env var."""
        default = ["natten"]
        result = filter_multi_dim_attention_backends(default)
        assert result == default

    def test_multi_dim_backends_ban_list(self):
        """Test filter_multi_dim_attention_backends with ban-list."""
        os.environ["COSMOS_ATTN_BACKENDS_MULTIDIM"] = "-natten"
        default = ["natten"]
        result = filter_multi_dim_attention_backends(default)
        assert result == []

    def test_merge_backends_no_env_var(self):
        """Test filter_attention_merge_backends with no env var."""
        default = ["natten"]
        result = filter_attention_merge_backends(default)
        assert result == default

    def test_merge_backends_ban_list(self):
        """Test filter_attention_merge_backends with ban-list."""
        os.environ["COSMOS_ATTN_BACKENDS_MERGE"] = "-natten"
        default = ["natten"]
        result = filter_attention_merge_backends(default)
        assert result == []

    def test_multiple_env_vars_independent(self):
        """Test that different filter functions use independent env vars."""
        os.environ["COSMOS_ATTN_BACKENDS"] = "-flash2"
        os.environ["COSMOS_ATTN_BACKENDS_MULTIDIM"] = "natten"

        default_sdpa = ["flash2", "natten"]
        default_multidim = ["natten"]

        result_sdpa = filter_attention_backends(default_sdpa)
        result_multidim = filter_multi_dim_attention_backends(default_multidim)

        assert result_sdpa == ["natten"]
        assert result_multidim == ["natten"]


@pytest.mark.L0
class TestBackendListIntegration(unittest.TestCase):
    """Integration tests for backend list functions with environment variables."""

    def setUp(self):
        """Save and clear environment variables before each test."""
        self.saved_env = {}
        for var in ["COSMOS_ATTN_BACKENDS", "COSMOS_ATTN_BACKENDS_MULTIDIM", "COSMOS_ATTN_BACKENDS_MERGE"]:
            self.saved_env[var] = os.environ.get(var)
            if var in os.environ:
                del os.environ[var]

    def tearDown(self):
        """Restore environment variables after each test."""
        for var, value in self.saved_env.items():
            if value is not None:
                os.environ[var] = value
            elif var in os.environ:
                del os.environ[var]

    def test_sdpa_backend_filtering(self):
        """Test that get_backend_list respects backend filtering."""
        from cosmos_framework.model.attention.backends import get_backend_list

        # Test without env var (should return defaults based on arch)
        backends = get_backend_list(90)  # H100
        assert "flash3" in backends or "flash2" in backends or "natten" in backends

        # Test with ban-list
        os.environ["COSMOS_ATTN_BACKENDS"] = "-flash3,-flash2"
        backends = get_backend_list(90)
        assert "flash3" not in backends
        assert "flash2" not in backends

    def test_multidim_backend_filtering(self):
        """Test that get_multi_dim_backend_list respects backend filtering."""
        from cosmos_framework.model.attention.backends import get_multi_dim_backend_list

        # Test without env var
        backends = get_multi_dim_backend_list(90)
        assert backends == ["natten"]

        # Test with ban-list
        os.environ["COSMOS_ATTN_BACKENDS_MULTIDIM"] = "-natten"
        backends = get_multi_dim_backend_list(90)
        assert backends == []


@pytest.mark.L0
class TestBackendListOrdering(unittest.TestCase):
    """Pin the per-arch default backend ordering in get_backend_list.

    Ordering encodes rollout priority and known relative performance, so a silent reorder is a
    regression. These tests lock the exact list (with no env-var filtering) for
    each architecture branch, including the SM11x/12x block and its ordering
    difference vs SM100/103.
    """

    def setUp(self):
        """Save and clear backend env vars so defaults are exercised unmodified."""
        self.saved_env = {}
        for var in ["COSMOS_ATTN_BACKENDS", "COSMOS_ATTN_BACKENDS_MULTIDIM", "COSMOS_ATTN_BACKENDS_MERGE"]:
            self.saved_env[var] = os.environ.get(var)
            if var in os.environ:
                del os.environ[var]

    def tearDown(self):
        """Restore environment variables after each test."""
        for var, value in self.saved_env.items():
            if value is not None:
                os.environ[var] = value
            elif var in os.environ:
                del os.environ[var]

    def test_default_ordering_per_arch(self):
        """Exact default ordering for every get_backend_list branch."""
        from cosmos_framework.model.attention.backends import get_backend_list

        # Below minimum supported arch -> empty.
        assert get_backend_list(74) == []

        # 75 <= arch < 80 -> NATTEN only.
        assert get_backend_list(75) == ["natten"]
        assert get_backend_list(79) == ["natten"]

        # Generic Ampere/Ada (>=80, not a special-cased arch) -> flash2 leads.
        assert get_backend_list(80) == ["flash2", "cudnn", "natten"]
        assert get_backend_list(89) == ["flash2", "cudnn", "natten"]

        # H100/H200 (SM90) -> flash3 leads, followed by flash4.
        assert get_backend_list(90) == ["flash3", "flash4", "cudnn", "natten", "flash2"]

        # SM100/103 -> cudnn leads, then natten, flash4, flash2 (flash4 trails natten during rollout).
        for arch in (100, 103):
            assert get_backend_list(arch) == ["cudnn", "natten", "flash4", "flash2"], arch

        # SM110/120/121 -> cudnn, flash2, natten (flash2 ahead of natten).
        for arch in (110, 120, 121):
            assert get_backend_list(arch) == ["cudnn", "flash2", "natten"], arch

    def test_sm11x_12x_vs_sm100_ordering_difference(self):
        """Guard the specific flash2/natten ordering difference between blocks.

        SM100/103 place flash2 *after* natten; SM110/120/121 place flash2
        *before* natten. Assert the relative order explicitly so a future edit to
        either block that accidentally unifies them is caught.
        """
        from cosmos_framework.model.attention.backends import get_backend_list

        sm100 = get_backend_list(100)
        assert sm100.index("natten") < sm100.index("flash2")

        sm120 = get_backend_list(120)
        assert sm120.index("flash2") < sm120.index("natten")


if __name__ == "__main__":
    unittest.main()
