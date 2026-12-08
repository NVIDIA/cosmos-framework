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

"""Tests for inference module.

Verifies that:
1. Tokenizer class can be instantiated
2. Tokenizer properties are correctly exposed
3. Tokenizer methods work with mock networks
"""

import math  # noqa: I001
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from cosmos_framework.configs.core.lazy import LazyConfig

pytestmark = [pytest.mark.L1]


class MockSparseTensor:
    """Mock SparseTensor for testing."""

    def __init__(self, feats, coords=None):
        self.feats = feats
        self.coords = coords if coords is not None else torch.zeros(feats.shape[0], 4, dtype=torch.int)
        self._shape = (feats.shape[0],)

    @property
    def shape(self):
        return self._shape

    def replace(self, new_feats):
        return MockSparseTensor(new_feats, self.coords)

    def has_cls_token(self):
        return False


class MockQuantizer(nn.Module):
    """Mock quantizer for testing."""

    def __init__(self, codebook_size=65536, dim=32):
        super().__init__()
        self.codebook_size = codebook_size
        self.embedding = nn.Embedding(codebook_size, dim)

    def forward(self, x):
        # Return quantized, indices, commit_loss
        indices = torch.randint(0, self.codebook_size, (x.shape[0],))
        quantized = self.embedding(indices)
        return quantized, indices, torch.tensor(0.0)

    def get_codes_from_indices(self, indices):
        return self.embedding(indices)


class MockNetwork(nn.Module):
    """Mock network for testing Tokenizer."""

    def __init__(self, latent_dim=32, use_quantizer=True):
        super().__init__()
        self.encoder_layer = nn.Linear(768, latent_dim * 2)
        self.decoder_layer = nn.Linear(latent_dim, 768)
        self.latent_channels = latent_dim
        self.patch_size = (1, 16, 16)
        self.out_channels = self.patch_size[0] * self.patch_size[1] * self.patch_size[2] * 3
        self.use_quantizer = use_quantizer
        self.quantizer_codebook_size = 65536
        self.quantizer_feature_dim = latent_dim
        self.encoder_model_channels = 1152
        self.last_compute_image_feat = None

        if use_quantizer:
            self.quantizer = MockQuantizer(65536, latent_dim)

    def encode(self, x, normalize=True, compute_image_feat=True):
        del normalize
        self.last_compute_image_feat = compute_image_feat
        feats = self.encoder_layer(x.feats)
        z = MockSparseTensor(feats, x.coords)
        image_feat = feats[:, : self.latent_channels] if compute_image_feat else None
        return z, image_feat, x

    def decode(self, latent, training=False, discrete_decoder=False):
        del latent, training, discrete_decoder
        if not hasattr(self, "decoded_sample"):
            raise RuntimeError("Mock decode sample not configured")
        return SimpleNamespace(sample=self.decoded_sample)


class DecodeOnlyQuantizerNetwork(nn.Module):
    """Network stub that records the latent passed into decode."""

    def __init__(self, quantizer: nn.Module, latent_dim: int, *, use_dual_latent: bool = False) -> None:
        super().__init__()
        self.patch_size: tuple[int, int, int] = (1, 1, 1)
        self.out_channels: int = 3
        self.use_quantizer: bool = True
        self.use_dual_latent: bool = use_dual_latent
        self.quantizer_feature_dim: int = latent_dim
        self.quantizer: nn.Module = quantizer
        self.decoded_latent_feats: torch.Tensor | None = None
        self.used_discrete_decoder: bool | None = None
        if use_dual_latent:
            self.discrete_decoder = nn.Identity()

    def decode(
        self,
        latent: Any,
        training: bool = False,
        discrete_decoder: bool = False,
    ) -> SimpleNamespace:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        assert training is False
        self.used_discrete_decoder = discrete_decoder
        self.decoded_latent_feats = latent.feats  # [N,C]
        rec_feats = torch.ones(latent.coords.shape[0], 3, device=latent.feats.device)  # [N,3]
        rec = SparseTensor(feats=rec_feats, coords=latent.coords)  # [N,3]
        return SimpleNamespace(sample=rec)


class _TinyResidualQuantizer(nn.Module):
    """Small stateful RQ used to exercise checkpoint-depth validation."""

    def __init__(self, depth: int) -> None:
        super().__init__()
        self.codebooks = nn.ModuleList([nn.Linear(1, 1, bias=False) for _ in range(depth)])


class _TinyRQTrainerModel(nn.Module):
    """Trainer-shaped model whose RQ keys live below ``network``."""

    def __init__(self, depth: int) -> None:
        super().__init__()
        self.network = nn.Module()
        self.network.quantizer = _TinyResidualQuantizer(depth)


class TestTokenizerClass:
    """Test Tokenizer class."""

    def test_tokenizer_init(self):
        """Test Tokenizer initialization."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork()
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        assert tokenizer.network is network
        assert tokenizer.device == "cpu"
        assert tokenizer.dtype == torch.float32

    def test_tokenizer_properties(self):
        """Test Tokenizer property accessors."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(latent_dim=64, use_quantizer=True)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        assert tokenizer.patch_size == (1, 16, 16)
        assert tokenizer.latent_channels == 64
        assert tokenizer.use_quantizer is True
        assert tokenizer.get_codebook_size() == 65536
        assert tokenizer.get_feature_dim() == 1152

    def test_tokenizer_without_quantizer(self):
        """Test Tokenizer without quantizer."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(use_quantizer=False)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        assert tokenizer.use_quantizer is False

        # Should raise error when trying to tokenize
        with pytest.raises(RuntimeError, match="Quantizer not enabled"):
            images = torch.randn(2, 3, 64, 64)
            tokenizer.tokenize(images)

    def test_tokenizer_from_model(self):
        """Test Tokenizer from TokenizerModel-like object."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        # Create a model-like object with network attribute
        class MockModel:
            def __init__(self):
                self.network = MockNetwork()

        model = MockModel()
        tokenizer = Tokenizer(model, device="cpu", dtype=torch.float32)

        assert tokenizer.network is model.network

    def test_tokenizer_dtype_conversion(self):
        """Test Tokenizer dtype conversion."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork()
        Tokenizer(network, device="cpu", dtype=torch.float32)

        # Check network is in eval mode
        assert not network.training


class TestLoadTokenizer:
    """Test load_tokenizer function."""

    def test_load_tokenizer_missing_file(self, tmp_path):
        """Test load_tokenizer with missing checkpoint."""
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        fake_path = tmp_path / "nonexistent.pt"

        with pytest.raises(FileNotFoundError):
            load_tokenizer(fake_path)

    def test_load_tokenizer_without_config_raises_informative_error(self, tmp_path):
        """Tokenizer loading should fail fast when the architecture config is missing."""
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        checkpoint_path = tmp_path / "checkpoint.pt"
        torch.save({"model": {"network.encoder.weight": torch.randn(2, 2)}}, checkpoint_path)

        with pytest.raises(ValueError, match="Pass config_path explicitly"):
            load_tokenizer(checkpoint_path, device="cpu")

    def test_load_tokenizer_rejects_suspiciously_incomplete_checkpoint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Tokenizer loading should not silently return mostly random weights."""
        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = nn.Linear(2, 2)

        checkpoint_path = tmp_path / "checkpoint.pt"
        config_path = tmp_path / "config.py"
        config_path.write_text("# fake config for monkeypatched LazyConfig.load\n", encoding="utf-8")
        torch.save({"model": {"wrong_prefix.weight": torch.ones(2, 2)}}, checkpoint_path)

        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyModel())

        with pytest.raises(ValueError, match="suspiciously incomplete"):
            load_tokenizer(checkpoint_path, config_path=config_path, device="cpu", dtype=torch.float32)

    def test_load_tokenizer_auto_detects_config_yaml(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Tokenizer loading should support config.yaml saved by training artifacts."""
        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = nn.Linear(2, 2)

        model = _TinyModel()
        checkpoint_path = tmp_path / "checkpoint.pt"
        config_path = tmp_path / "config.yaml"
        config_path.write_text("model: tiny\n", encoding="utf-8")
        torch.save({"model": model.state_dict()}, checkpoint_path)

        loaded_config_paths: list[str] = []

        def _fake_load(path: str) -> SimpleNamespace:
            loaded_config_paths.append(path)
            return SimpleNamespace(model="tiny")

        monkeypatch.setattr(LazyConfig, "load", staticmethod(_fake_load))
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyModel())

        tokenizer = load_tokenizer(checkpoint_path, device="cpu", dtype=torch.float32)

        assert tokenizer.network.training is False
        assert loaded_config_paths == [str(config_path)]

    def test_load_tokenizer_instantiates_only_network_from_training_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Inference loading should not construct training-only loss and metric stacks."""
        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        checkpoint_path = tmp_path / "checkpoint.pt"
        config_path = tmp_path / "config.py"
        config_path.write_text("# fake config for monkeypatched LazyConfig.load\n", encoding="utf-8")
        expected_weight = torch.full((2, 2), 7.0)  # [2,2]
        expected_bias = torch.full((2,), 3.0)  # [2]
        torch.save(
            {
                "model": {
                    "network.weight": expected_weight,
                    "network.bias": expected_bias,
                }
            },
            checkpoint_path,
        )

        training_model_config = SimpleNamespace(
            config=SimpleNamespace(
                network="network_config",
                loss="loss_config",
                metric="metric_config",
            )
        )
        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model=training_model_config)),
        )
        instantiated_configs: list[str] = []

        def _fake_instantiate(config: str) -> nn.Module:
            instantiated_configs.append(config)
            if config != "network_config":
                raise AssertionError(f"Unexpected training-only instantiation: {config}")
            return nn.Linear(2, 2)

        monkeypatch.setattr(lazy_config, "instantiate", _fake_instantiate)

        tokenizer = load_tokenizer(
            checkpoint_path,
            config_path=config_path,
            device="cpu",
            dtype=torch.float32,
        )

        assert instantiated_configs == ["network_config"]
        torch.testing.assert_close(tokenizer.network.weight, expected_weight)
        torch.testing.assert_close(tokenizer.network.bias, expected_bias)

    def test_load_tokenizer_reads_trainer_dcp_model_component(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The public loader should read a trainer iteration's raw model component."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        class _TinyModel(nn.Module):
            def __init__(self, weight: float) -> None:
                super().__init__()
                self.network = nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.network.weight.fill_(weight)

        saved_model = _TinyModel(7.0)
        iteration_dir = tmp_path / "checkpoints" / "iter_000000100"
        save(saved_model.state_dict(), checkpoint_id=str(iteration_dir / "model"), no_dist=True)
        config_path = tmp_path / "config.yaml"
        config_path.write_text("model: tiny\n", encoding="utf-8")
        loaded_config_paths: list[str] = []

        def _fake_load(path: str) -> SimpleNamespace:
            loaded_config_paths.append(path)
            return SimpleNamespace(model="tiny")

        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(_fake_load),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyModel(0.0))

        tokenizer = load_tokenizer(
            iteration_dir,
            device="cpu",
            dtype=torch.float32,
        )
        component_tokenizer = load_tokenizer(
            iteration_dir / "model",
            device="cpu",
            dtype=torch.float32,
        )

        expected_weight = torch.full((1, 1), 7.0)  # [1,1]
        torch.testing.assert_close(tokenizer.network.weight, expected_weight)
        torch.testing.assert_close(component_tokenizer.network.weight, expected_weight)
        assert loaded_config_paths == [str(config_path), str(config_path)]

    def test_load_tokenizer_rejects_historical_legacy_rq_depth_mismatch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An archived one-stage config must not silently truncate a four-stage RQ checkpoint."""
        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        checkpoint_path = tmp_path / "historical_rq.pt"
        config_path = tmp_path / "config.yaml"
        config_path.write_text("model: historical_rq\n", encoding="utf-8")
        torch.save({"model": _TinyRQTrainerModel(depth=4).state_dict()}, checkpoint_path)
        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="historical_rq")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyRQTrainerModel(depth=1))

        with pytest.raises(ValueError, match=r"instantiated model has 1 stage\(s\), but the checkpoint contains 4"):
            load_tokenizer(
                checkpoint_path,
                config_path=config_path,
                device="cpu",
                dtype=torch.float32,
            )

    def test_load_tokenizer_rejects_historical_dcp_rq_depth_mismatch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """DCP metadata must expose extra historical RQ stages before partial loading."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        iteration_dir = tmp_path / "checkpoints" / "iter_000000100"
        save(
            _TinyRQTrainerModel(depth=4).state_dict(),
            checkpoint_id=str(iteration_dir / "model"),
            no_dist=True,
        )
        config_path = tmp_path / "config.yaml"
        config_path.write_text("model: historical_rq\n", encoding="utf-8")
        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="historical_rq")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyRQTrainerModel(depth=1))

        with pytest.raises(ValueError, match=r"instantiated model has 1 stage\(s\), but the checkpoint contains 4"):
            load_tokenizer(
                iteration_dir,
                config_path=config_path,
                device="cpu",
                dtype=torch.float32,
            )

    def test_load_tokenizer_routes_remote_legacy_credentials(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Remote legacy checkpoints should receive the caller's credential path."""
        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import visual as tokenizer_lib

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = nn.Linear(1, 1, bias=False)

        config_path = tmp_path / "config.py"
        config_path.write_text("# fake config for monkeypatched LazyConfig.load\n", encoding="utf-8")
        model = _TinyModel()
        calls: list[tuple[str, str | None]] = []

        def _fake_load_torch_checkpoint(
            checkpoint_path: str,
            *,
            map_location: object,
            s3_credential: str | None,
        ) -> dict[str, dict[str, torch.Tensor]]:
            del map_location
            calls.append((checkpoint_path, s3_credential))
            return {"model": model.state_dict()}

        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyModel())
        monkeypatch.setattr(tokenizer_lib, "load_torch_checkpoint", _fake_load_torch_checkpoint)

        tokenizer_lib.load_tokenizer(
            "s3://bucket/checkpoint.pt",
            config_path=config_path,
            device="cpu",
            dtype=torch.float32,
            s3_credential="credentials/test.secret",
        )

        assert calls == [("s3://bucket/checkpoint.pt", "credentials/test.secret")]

    def test_load_tokenizer_strict_mode_rejects_one_missing_tensor(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A half-matched checkpoint should still fail under the default strict policy."""
        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = nn.Linear(2, 2)

        checkpoint_path = tmp_path / "checkpoint.pt"
        config_path = tmp_path / "config.py"
        config_path.write_text("# fake config for monkeypatched LazyConfig.load\n", encoding="utf-8")
        torch.save({"model": {"network.weight": torch.ones(2, 2)}}, checkpoint_path)

        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyModel())

        with pytest.raises(ValueError, match="missing 1 model tensor keys"):
            load_tokenizer(
                checkpoint_path,
                config_path=config_path,
                device="cpu",
                dtype=torch.float32,
            )

    def test_remote_trainer_dcp_path_normalization(self) -> None:
        """Remote trainer iteration URIs should target the model component exactly once."""
        from cosmos_framework.checkpoint.uniae.checkpoint_io import normalize_dcp_model_checkpoint_path

        iteration_uri = "s3://bucket/run/checkpoints/iter_000000100"

        assert normalize_dcp_model_checkpoint_path(iteration_uri) == f"{iteration_uri}/model"
        assert normalize_dcp_model_checkpoint_path(f"{iteration_uri}/model") == f"{iteration_uri}/model"

    def test_load_tokenizer_allows_partial_dcp_only_when_not_strict(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """DCP metadata should let intentional partial loads bypass missing-key templates."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        from cosmos_framework.inference.pipelines.tokenizer import load_tokenizer

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = nn.Linear(2, 2)
                with torch.no_grad():
                    self.network.bias.fill_(3.0)  # [2]

        iteration_dir = tmp_path / "checkpoints" / "iter_000000100"
        saved_weight = torch.full((2, 2), 5.0)  # [2,2]
        save({"network.weight": saved_weight}, checkpoint_id=str(iteration_dir / "model"), no_dist=True)
        config_path = tmp_path / "config.py"
        config_path.write_text("# fake config for monkeypatched LazyConfig.load\n", encoding="utf-8")
        monkeypatch.setattr(
            LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyModel())

        with pytest.raises(ValueError, match="missing 1 model keys"):
            load_tokenizer(
                iteration_dir,
                config_path=config_path,
                device="cpu",
                dtype=torch.float32,
            )

        tokenizer = load_tokenizer(
            iteration_dir,
            config_path=config_path,
            device="cpu",
            dtype=torch.float32,
            strict_checkpoint=False,
        )

        torch.testing.assert_close(tokenizer.network.weight, saved_weight)
        expected_bias = torch.full((2,), 3.0)  # [2]
        torch.testing.assert_close(tokenizer.network.bias, expected_bias)

    def test_dcp_loader_strips_explicit_trainer_model_prefix(self, tmp_path: Path) -> None:
        """A bare VFM autoencoder should load `network.*` tensors from trainer DCP."""
        from torch.distributed.checkpoint import save  # noqa: I001

        from cosmos_framework.checkpoint.uniae.checkpoint_io import (
            DCP_MODEL_LOAD_INFO_KEY,
            DCPModelLoadInfo,
            load_dcp_model_checkpoint,
        )

        saved_weight = torch.full((1, 1), 13.0)  # [1,1]
        checkpoint_dir = tmp_path / "checkpoints" / "iter_000000100" / "model"
        save(
            {
                "network.weight": saved_weight,
                "network.unknown_visual.weight": torch.ones(1),  # [1]
                "validation_metric.lpips.weight": torch.ones(1),  # [1]
            },
            checkpoint_id=str(checkpoint_dir),
            no_dist=True,
        )
        bare_autoencoder = nn.Linear(1, 1, bias=False)

        checkpoint = load_dcp_model_checkpoint(
            bare_autoencoder,
            checkpoint_dir,
            checkpoint_key_prefix="network.",
        )

        assert set(checkpoint["model"]) == {"weight"}
        torch.testing.assert_close(checkpoint["model"]["weight"], saved_weight)
        load_info = checkpoint[DCP_MODEL_LOAD_INFO_KEY]
        assert isinstance(load_info, DCPModelLoadInfo)
        assert load_info.loaded_model_keys == frozenset({"weight"})
        assert load_info.missing_model_keys == frozenset()
        assert load_info.unexpected_checkpoint_keys == frozenset(
            {"network.unknown_visual.weight", "validation_metric.lpips.weight"}
        )

    def test_dcp_loader_routes_remote_reader_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Remote DCP should normalize the model URI and configure its object-store reader."""
        import torch.distributed.checkpoint as dcp  # noqa: I001

        import cosmos_framework.checkpoint.storage.s3_filesystem as s3_filesystem
        from cosmos_framework.checkpoint.uniae.checkpoint_io import load_dcp_model_checkpoint

        reader_calls: list[tuple[str, str]] = []

        class _FakeS3StorageReader:
            def __init__(
                self,
                credential_path: str,
                path: str,
            ) -> None:
                reader_calls.append((credential_path, path))

            def read_metadata(self) -> SimpleNamespace:
                return SimpleNamespace(state_dict_metadata={"weight": object()})

        def _fake_dcp_load(
            state_dict: dict[str, torch.Tensor],
            *,
            storage_reader: object,
            no_dist: bool,
        ) -> None:
            del storage_reader
            assert no_dist is True
            assert state_dict["weight"].device.type == "cpu"
            state_dict["weight"] = torch.full((1, 1), 17.0)  # [1,1]

        monkeypatch.setattr(s3_filesystem, "S3StorageReader", _FakeS3StorageReader)
        monkeypatch.setattr(dcp, "load", _fake_dcp_load)

        class _CountingLinear(nn.Linear):
            def __init__(self) -> None:
                super().__init__(1, 1, bias=False, device="meta")
                self.state_dict_calls = 0

            def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.state_dict_calls += 1
                return super().state_dict(*args, **kwargs)

        model = _CountingLinear()

        checkpoint = load_dcp_model_checkpoint(
            model,
            "s3://bucket/run/iter_000000100",
            s3_credential="credentials/gcp.secret",
        )

        assert reader_calls == [("credentials/gcp.secret", "s3://bucket/run/iter_000000100/model")]
        assert model.state_dict_calls == 1
        torch.testing.assert_close(checkpoint["model"]["weight"], torch.full((1, 1), 17.0))


class TestTokenizerMethods:
    """Test Tokenizer encoding/decoding methods."""

    def test_bfloat16_inference_preserves_fp32_rq_codebook_and_indices(self) -> None:
        """Inference dtype conversion must not round residual-VQ checkpoint state."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )

        class _RQNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone: nn.Linear = nn.Linear(2, 2, bias=False)
                self.quantizer: RQBottleneck = RQBottleneck(
                    latent_shape=(1, 1, 2),
                    code_shape=(1, 1, 1),
                    n_embed=4,
                    restart_unused_codes=False,
                    distance_chunk_size=2,
                )
                self.use_quantizer: bool = True

        network = _RQNetwork()
        codebook = network.quantizer.codebooks[0]
        with torch.no_grad():
            codebook.weight[:4].copy_(
                torch.tensor(
                    [
                        [1.0001, -1.0001],
                        [0.3333, -0.3333],
                        [-0.7777, 0.7777],
                        [0.1251, -0.1251],
                    ],
                    dtype=torch.float32,
                )  # [K,E]
            )
        saved_codebook = codebook.weight.detach().clone()  # [K+1,E]
        inputs = torch.tensor(
            [[1.0, -1.0], [0.3125, -0.3125], [-0.75, 0.75]],
            dtype=torch.bfloat16,
        )  # [N,E]
        expected_indices = codebook.find_nearest_embedding(inputs)  # [N]

        tokenizer = Tokenizer(network, device="cpu", dtype=torch.bfloat16)
        actual_indices = tokenizer.network.quantizer.codebooks[0].find_nearest_embedding(inputs)  # [N]

        assert tokenizer.network.backbone.weight.dtype == torch.bfloat16
        assert tokenizer.network.quantizer.codebooks[0].weight.dtype == torch.float32
        torch.testing.assert_close(
            tokenizer.network.quantizer.codebooks[0].weight,
            saved_codebook,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(actual_indices, expected_indices)

    def test_encode_only_requests_image_features_when_needed(self):
        """Test Tokenizer.encode skips encoder head work unless features are requested."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(use_quantizer=False)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)
        images = torch.randn(2, 3, 64, 64)

        result = tokenizer.encode(images, return_features=False)

        assert network.last_compute_image_feat is False
        assert "image_feat" not in result

        result = tokenizer.encode(images, return_features=True)

        assert network.last_compute_image_feat is True
        assert "image_feat" in result

    def test_encode_accepts_documented_channel_first_video(self) -> None:
        """Tokenizer.encode should accept documented channel-first video input."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(use_quantizer=False)
        network.patch_size = (4, 16, 16)
        network.encoder_layer = nn.Identity()
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)
        video_channel_last = torch.randn(1, 8, 16, 16, 3)  # [B,T,H,W,C]
        video_channel_first = video_channel_last.permute(0, 4, 1, 2, 3).contiguous()  # [B,C,T,H,W]

        channel_last_result = tokenizer.encode(video_channel_last)
        channel_first_result = tokenizer.encode(video_channel_first)

        torch.testing.assert_close(
            channel_first_result["latent"].feats,
            channel_last_result["latent"].feats,
        )
        torch.testing.assert_close(
            channel_first_result["latent"].coords,
            channel_last_result["latent"].coords,
        )

    def test_pt4_image_encode_decode_round_trip_restores_one_frame(self) -> None:
        """Pt=4 tokenizers should pad image inputs and restore their one-frame extent."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        class _RoundTripNetwork(MockNetwork):
            def encode(
                self,
                x: Any,
                normalize: bool = True,
                compute_image_feat: bool = True,
            ) -> tuple[Any, torch.Tensor | None, Any]:
                del normalize
                self.last_compute_image_feat = compute_image_feat
                return x, None, x

        network = _RoundTripNetwork(use_quantizer=False)
        network.patch_size = (4, 16, 16)
        network.out_channels = math.prod(network.patch_size) * 3
        decoded_source = torch.arange(4 * 16 * 16 * 3, dtype=torch.float32).reshape(1, 4, 16, 16, 3)  # [B,T,H,W,C]
        network.decoded_sample = model_utils.batch_tensor_to_sparse(decoded_source, network.patch_size)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)
        image = torch.randn(1, 3, 16, 16)  # [B,C,H,W]

        encoded = tokenizer.encode(image)

        packed_image = encoded["latent"].feats.reshape(1, 4, 16, 16, 3)  # [B,Pt,H,W,C]
        expected_first_frame = image.permute(0, 2, 3, 1)  # [B,H,W,C]
        expected_padding = torch.zeros_like(packed_image[:, 1:])  # [B,Pt-1,H,W,C]
        torch.testing.assert_close(packed_image[:, 0], expected_first_frame)
        torch.testing.assert_close(packed_image[:, 1:], expected_padding)
        assert encoded["original_temporal_length"] == 1

        decoded = tokenizer.decode(encoded)  # [B,T0,C,H,W]
        decoded_from_bare_latent = tokenizer.decode(encoded["latent"])  # [B,Pt,C,H,W]

        expected = decoded_source[:, :1].permute(0, 1, 4, 2, 3).contiguous()  # [B,1,C,H,W]
        assert decoded.shape == (1, 1, 3, 16, 16)
        torch.testing.assert_close(decoded, expected)
        assert decoded_from_bare_latent.shape == (1, 4, 3, 16, 16)

    def test_encode_rejects_ambiguous_image_layout(self) -> None:
        """Tokenizer.encode should fail fast when both channel axes look valid."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(use_quantizer=False)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)
        ambiguous_image = torch.randn(1, 3, 16, 3)  # [B,?,H,?]

        with pytest.raises(ValueError, match="Ambiguous 4D image layout"):
            tokenizer.encode(ambiguous_image)

    def test_detokenize_requires_coords(self):
        """Test that detokenize requires coords."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(use_quantizer=True)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        indices = torch.randint(0, 1000, (10,))

        with pytest.raises(ValueError, match="coords required"):
            tokenizer.detokenize(indices)

    def test_detokenize_uses_real_fsq_lookup(self) -> None:
        """Tokenizer.detokenize should use the real FSQ index lookup API."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import FSQ

        network = DecodeOnlyQuantizerNetwork(FSQ(levels=[2, 2], dim=2), latent_dim=2)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        indices = torch.tensor([0, 1], dtype=torch.long)  # [N]
        coords = torch.tensor(
            [[0, 0, 0, 0, 0], [0, 0, 0, 1, 0]],
            dtype=torch.int32,
        )  # [N,D]

        _ = tokenizer.detokenize(indices, coords)

        expected = network.quantizer.indices_to_codes(indices)  # [N,C]
        assert network.decoded_latent_feats is not None
        torch.testing.assert_close(network.decoded_latent_feats, expected)

    def test_detokenize_uses_real_lfq_lookup(self) -> None:
        """Tokenizer.detokenize should decode LFQ indices with the real LFQ API."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.lfq import LFQ

        network = DecodeOnlyQuantizerNetwork(LFQ(dim=4, codebook_size=16, num_codebooks=1), latent_dim=4)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        indices = torch.tensor([0, 3], dtype=torch.long)  # [N]
        coords = torch.tensor(
            [[0, 0, 0, 0, 0], [0, 0, 0, 1, 0]],
            dtype=torch.int32,
        )  # [N,D]

        _ = tokenizer.detokenize(indices, coords)

        expected = network.quantizer.decode(indices.unsqueeze(-1))  # [N,C]
        assert network.decoded_latent_feats is not None
        torch.testing.assert_close(network.decoded_latent_feats, expected)

    def test_detokenize_uses_real_rq_lookup(self) -> None:
        """Tokenizer.detokenize should decode RQ indices with the real RQ API."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )

        quantizer = RQBottleneck(
            latent_shape=(1, 1, 4),
            code_shape=(1, 1, 2),
            n_embed=8,
            shared_codebook=True,
        )
        network = DecodeOnlyQuantizerNetwork(quantizer, latent_dim=4)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        indices = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)  # [N,Dq]
        coords = torch.tensor(
            [[0, 0, 0, 0, 0], [0, 0, 0, 1, 0]],
            dtype=torch.int32,
        )  # [N,D]

        _ = tokenizer.detokenize(indices, coords)

        expected = network.quantizer.get_codes_from_indices(indices)  # [N,C]
        assert network.decoded_latent_feats is not None
        torch.testing.assert_close(network.decoded_latent_feats, expected)

    def test_decode_requires_sparse_tensor(self):
        """Test that decode requires SparseTensor, not raw tensor."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork()
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        raw_tensor = torch.randn(10, 32)

        with pytest.raises(ValueError, match='Pass encoded\\["latent"\\]'):
            tokenizer.decode(raw_tensor)

    def test_decode_discrete_quantizes_posterior_mode_before_dual_decoder(self) -> None:
        """Discrete decode should never feed an unquantized continuous posterior to its decoder."""
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        class _OffsetQuantizer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_feats: torch.Tensor | None = None

            def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                self.input_feats = feats.detach().clone()  # [N,C]
                indices = torch.zeros(feats.shape[0], dtype=torch.long, device=feats.device)  # [N]
                return feats + 10.0, indices, feats.new_zeros(())  # [N,C], [N], []

        quantizer = _OffsetQuantizer()
        network = DecodeOnlyQuantizerNetwork(quantizer, latent_dim=2, use_dual_latent=True)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)
        posterior_mean = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # [N,C]
        posterior_logvar = torch.zeros_like(posterior_mean)  # [N,C]
        latent = SparseTensor(
            feats=torch.cat([posterior_mean, posterior_logvar], dim=1),  # [N,2C]
            coords=torch.tensor(
                [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
                dtype=torch.int32,
            ),  # [N,D]
        )

        _ = tokenizer.decode(latent, use_discrete=True)

        assert quantizer.input_feats is not None
        assert network.decoded_latent_feats is not None
        torch.testing.assert_close(quantizer.input_feats, posterior_mean)
        torch.testing.assert_close(network.decoded_latent_feats, posterior_mean + 10.0)
        assert network.used_discrete_decoder is True

    def test_decode_uses_batched_fast_path(self, monkeypatch: pytest.MonkeyPatch):
        """Tokenizer.decode should use the dense fast path for uniform sparse outputs."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        network = MockNetwork(latent_dim=2, use_quantizer=False)
        network.patch_size = (1, 2, 2)
        network.decoded_sample = model_utils.batch_tensor_to_sparse(
            torch.randn(1, 3, 4, 4),
            network.patch_size,
        )
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        latent = SparseTensor(
            feats=torch.randn(4, 4),
            coords=torch.tensor(
                [[0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 1, 1, 0]],
                dtype=torch.int32,
            ),
        )

        def _fail_sparse_to_img_list(*args, **kwargs):
            del args, kwargs
            raise AssertionError("Tokenizer.decode should not fall back to sparse_to_img_list")

        monkeypatch.setattr(model_utils, "sparse_to_img_list", _fail_sparse_to_img_list)

        decoded = tokenizer.decode(latent)
        expected = model_utils.sparse_to_batched_tensor(network.decoded_sample, network.patch_size)

        assert expected is not None
        assert torch.allclose(decoded, expected)

    def test_decode_preserves_all_batch_items(self) -> None:
        """Tokenizer.decode should not silently drop all samples except batch item 0."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        network = MockNetwork(latent_dim=2, use_quantizer=False)
        network.patch_size = (1, 2, 2)
        decoded_source = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)  # [B,C,H,W]
        network.decoded_sample = model_utils.batch_tensor_to_sparse(decoded_source, network.patch_size)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        latent = SparseTensor(
            feats=torch.randn(8, 4),  # [N,C]
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                    [0, 0, 1, 0, 0],
                    [0, 0, 1, 1, 0],
                    [1, 0, 0, 0, 0],
                    [1, 0, 0, 1, 0],
                    [1, 0, 1, 0, 0],
                    [1, 0, 1, 1, 0],
                ],
                dtype=torch.int32,
            ),  # [N,D]
        )

        decoded = tokenizer.decode(latent)
        expected = model_utils.sparse_to_batched_tensor(network.decoded_sample, network.patch_size)

        assert expected is not None
        assert decoded.shape == (2, 1, 3, 4, 4)
        torch.testing.assert_close(decoded, expected)

    def test_sparse_reconstruction_to_tensor_raises_when_sparse_conversion_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Degenerate sparse reconstructions should fail explicitly instead of returning SparseTensor."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(latent_dim=2, use_quantizer=False)
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)
        rec_feats = torch.empty(0, 4)  # [N,C]
        rec_coords = torch.empty(0, 5, dtype=torch.int32)  # [N,D]
        rec = MockSparseTensor(rec_feats, rec_coords)

        monkeypatch.setattr(model_utils, "sparse_to_batched_tensor", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(model_utils, "sparse_to_img_list", lambda *_args, **_kwargs: [])

        with pytest.raises(ValueError, match="Unable to convert sparse reconstruction"):
            tokenizer._sparse_reconstruction_to_tensor(rec)

    def test_decode_uses_network_output_channels_for_non_rgb_dense_fast_path(self) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        network = MockNetwork(latent_dim=2, use_quantizer=False)
        network.patch_size = (1, 2, 2)
        network.out_channels = 8
        network.decoded_sample = model_utils.batch_tensor_to_sparse(
            torch.randn(1, 4, 4, 2),
            network.patch_size,
        )
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

        latent = SparseTensor(
            feats=torch.randn(4, 4),
            coords=torch.tensor(
                [[0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 1, 1, 0]],
                dtype=torch.int32,
            ),
        )

        decoded = tokenizer.decode(latent)
        expected = model_utils.sparse_to_batched_tensor(network.decoded_sample, network.patch_size, channels=2)

        assert expected is not None
        assert decoded.shape == (1, 1, 2, 4, 4)
        assert torch.allclose(decoded, expected)

    def test_sparse_reconstruction_fallback_uses_decoded_channel_count(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Tokenizer.decode fallback should support non-RGB sparse reconstructions."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

        network = MockNetwork(latent_dim=2, use_quantizer=False)
        network.patch_size = (1, 2, 2)
        network.out_channels = 8
        tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)
        rec_feats = torch.randn(2, 8)  # [N,C]
        rec_coords = torch.tensor([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.int32)  # [N,D]
        rec = MockSparseTensor(rec_feats, rec_coords)

        monkeypatch.setattr(model_utils, "sparse_to_batched_tensor", lambda *_args, **_kwargs: None)

        def _fake_sparse_to_img_list(_rec, _patch_size, *, channels: int = 3, **_kwargs):
            assert channels == 2
            return [
                torch.zeros(1, channels, 2, 2),  # [T,C,H,W]
                torch.ones(1, channels, 2, 2),  # [T,C,H,W]
            ]

        monkeypatch.setattr(model_utils, "sparse_to_img_list", _fake_sparse_to_img_list)

        decoded = tokenizer._sparse_reconstruction_to_tensor(rec)

        assert decoded.shape == (2, 1, 2, 2, 2)
        assert torch.all(decoded[0] == 0)
        assert torch.all(decoded[1] == 1)
