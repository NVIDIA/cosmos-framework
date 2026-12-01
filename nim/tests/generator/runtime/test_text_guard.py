# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Batched Qwen3Guard: one request classifies every caption and answers per text."""

import json
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytriton")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator.runtime import pipeline
from cosmos3_serving.generator.runtime.component import Offloadable
from cosmos3_serving.generator.runtime.guardrails import text


def guard_with(blocklisted=()):
    guard = object.__new__(text.TextGuard)
    guard.offload = False
    guard.blocklist = SimpleNamespace(is_safe=lambda value: (value not in blocklisted, None))
    return guard


def decisions(inputs, unsafe):
    return np.array([b"blocked" if value.decode() in unsafe else b"allowed" for value in inputs], dtype=np.bytes_)


@pytest.mark.parametrize(
    "texts,blocklisted,unsafe,expected,classified",
    [
        (["a", "b", "c"], (), (), None, ["a", "b", "c"]),
        (["a", "b", "c"], (), ("b",), "qwen3guard", ["a", "b", "c"]),
        # Sequential checking stops at the blocklisted text: later texts are not sent.
        (["a", "b", "c"], ("b",), (), "blocklist", ["a"]),
        (["a", "b", "c"], ("c",), ("a",), "qwen3guard", ["a", "b"]),
        (["a"], ("a",), (), "blocklist", []),
    ],
)
def test_texts_are_classified_in_one_request(monkeypatch, texts, blocklisted, unsafe, expected, classified):
    calls = []

    def infer_sample(*, input_text):
        calls.append([value.decode() for value in input_text])
        return {"output_text": decisions(input_text, unsafe)}

    monkeypatch.setattr(text.Qwen3GuardFilter, "infer_sample", classmethod(lambda cls, **kw: infer_sample(**kw)))
    assert guard_with(blocklisted).check(texts) == expected
    assert calls == ([classified] if classified else [])


@pytest.mark.parametrize("outputs", [[b"maybe"], [], [b"allowed", b"allowed"]])
def test_invalid_batch_decisions_raise(monkeypatch, outputs):
    monkeypatch.setattr(
        text.Qwen3GuardFilter,
        "infer_sample",
        classmethod(lambda cls, **kw: {"output_text": np.array(outputs, dtype=np.bytes_)}),
    )
    with pytest.raises(RuntimeError, match="invalid policy decisions"):
        guard_with().check(["a"])


def test_only_multiview_batches_qwen3guard(monkeypatch):
    built = []
    for name in ("build_omni", "Cosmos3OmniDiffusion"):
        monkeypatch.setattr(pipeline, name, lambda *args, **kwargs: object())
    monkeypatch.setattr(pipeline, "TextGuard", lambda *args, **kwargs: built.append(kwargs))
    monkeypatch.setattr(pipeline, "VideoGuard", lambda *args, **kwargs: None)
    for variant in ("nano", "multiview"):
        root = object.__new__(pipeline.Cosmos3)
        root.config = GeneratorConfig(core={"model_variant": variant}).resolve()
        root.diffusion_replicas = []
        root._start([0])
    assert [kwargs["max_num_seqs"] for kwargs in built] == [1, 16]


@pytest.mark.parametrize("max_num_seqs,expected", [(None, 1), (16, 16)])
def test_max_num_seqs_reaches_the_engine(monkeypatch, tmp_path, max_num_seqs, expected):
    (tmp_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128})
    )
    captured = {}
    monkeypatch.setattr(text, "_VllmProcess", lambda device, llm_kwargs, **_: captured.update(llm_kwargs))
    monkeypatch.setattr(text.AutoTokenizer, "from_pretrained", lambda *_a, **_k: None)
    monkeypatch.setattr(text.torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=2**36))
    monkeypatch.setattr(text, "_free_memory", lambda *_a: 0)
    monkeypatch.setitem(text.DEVICE_LOCKS, torch.device("cuda:0"), threading.Lock())

    kwargs = {} if max_num_seqs is None else {"max_num_seqs": max_num_seqs}
    text.Qwen3GuardFilter(tmp_path, max_input_tokens=100, enforce_eager=True, **kwargs)

    assert captured["max_num_seqs"] == expected


def qwen_guard(monkeypatch=None):
    guard = object.__new__(text.Qwen3GuardFilter)
    Offloadable.__init__(guard)
    guard.tokenizer = SimpleNamespace(apply_chat_template=lambda messages, tokenize: f"<{messages[0]['content']}>")
    guard.calls = []

    def call(method, prompts):
        guard.calls.append((method, prompts))
        return ["Safety: Unsafe" if prompt == "<bad>" else "Safety: Safe" for prompt in prompts]

    guard._llm = SimpleNamespace(call=call)
    return guard


def decisions_of(response):
    [outputs] = response
    return [value.decode() for value in outputs["output_text"]]


def test_qwen3guard_returns_one_decision_per_text():
    guard = qwen_guard()
    response = guard([{"input_text": np.array([b"ok", b"bad"], dtype=np.bytes_)}])
    assert decisions_of(response) == ["allowed", "blocked"]
    assert guard.calls == [("generate_batch", ["<ok>", "<bad>"])]


@pytest.mark.parametrize("k", range(5))
def test_qwen3guard_reports_the_unsafe_text_at_its_own_index(k):
    response = qwen_guard()([{"input_text": np.array([b"bad" if i == k else b"ok" for i in range(5)], dtype=np.bytes_)}])
    assert decisions_of(response) == ["blocked" if i == k else "allowed" for i in range(5)]


def test_qwen3guard_accepts_pytriton_warmup_input():
    from pytriton.model_config.common import ModelWarmup, WarmupInput, generate_warmup_requests

    # The same warmup config bind_instances declares; PyTriton adds a batch axis.
    warmup = ModelWarmup(
        name="warmup",
        batch_size=1,
        inputs={"input_text": WarmupInput(dtype=np.bytes_, shape=(1,), zero_data=True)},
        count=1,
    )
    [data] = generate_warmup_requests([warmup], [], [])
    assert data["input_text"].shape == (1, 1)
    guard = qwen_guard()
    assert decisions_of(guard([data])) == ["allowed"]
    assert guard.calls == [("generate_batch", ["<>"])]


def test_qwen3guard_blocks_on_an_unsafe_text_anywhere_in_the_batch(monkeypatch):
    guard = qwen_guard()
    monkeypatch.setattr(
        text.Qwen3GuardFilter,
        "infer_sample",
        classmethod(lambda cls, input_text: guard([{"input_text": input_text}])[0]),
    )
    for bad_index in (0, 2, 4):
        assert guard_with().check(["bad" if i == bad_index else "ok" for i in range(5)]) == "qwen3guard"
    assert guard_with().check(["ok"] * 5) is None


def test_qwen3guard_triton_inputs_accept_any_number_of_texts():
    class Triton:
        def bind(self, **kwargs):
            self.kwargs = kwargs

    triton = Triton()
    text.Qwen3GuardFilter.bind_instances(triton, [qwen_guard()], enable_warmup=False)
    assert triton.kwargs["model_name"] == "Qwen3GuardFilter"
    assert {t.name: t.shape for t in triton.kwargs["inputs"] + triton.kwargs["outputs"]} == {
        "input_text": (-1,),
        "output_text": (-1,),
    }


def test_worker_generate_batch_returns_every_text(monkeypatch):
    class Engine:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompts, sampling_params, use_tqdm):
            assert sampling_params == "static"
            return [SimpleNamespace(outputs=[SimpleNamespace(text=f"out-{p}")]) for p in prompts]

    # The engine is the expensive external boundary.
    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = Engine, lambda **_: "static"
    monkeypatch.setitem(sys.modules, "vllm", vllm)

    class Conn:
        def __init__(self, messages):
            self.messages = list(messages)
            self.sent = []

        def recv(self):
            return self.messages.pop(0)

        def send(self, value):
            self.sent.append(value)

        def close(self):
            pass

    conn = Conn([("generate_batch", (["x", "y"],), {}), None])
    text._vllm_worker("0", {}, {}, {}, conn)
    assert conn.sent == [None, ["out-x", "out-y"]]


def test_nltk_copies_are_owner_only(tmp_path):
    # Shared caches are often chmod -R a+rwX; NLTK refuses group/world-writable data.
    source = tmp_path / "checkpoint" / "nltk_data"
    (source / "corpora").mkdir(parents=True)
    (source / "corpora" / "wordnet.zip").write_bytes(b"wordnet")
    (source / "tokenizers" / "punkt_tab" / "english").mkdir(parents=True)
    (source / "tokenizers" / "punkt_tab" / "english" / "rules.tab").write_text("rules")
    for path in [source, *source.rglob("*")]:
        path.chmod(0o777 if path.is_dir() else 0o666)

    destination = text._copy_nltk_data(source.parent, tmp_path / "private" / "nltk_data")

    for path in [destination, *destination.rglob("*")]:
        mode = path.stat().st_mode & 0o777
        assert mode == (0o700 if path.is_dir() else 0o600), (path, oct(mode))


def test_guard_kv_cache_is_sized_for_one_full_sequence(monkeypatch, tmp_path):
    """Qwen3Guard gets an explicit KV cache instead of a profiled share of the GPU.

    vLLM derives the KV budget from gpu_memory_utilization by subtracting
    device-wide memory growth during profiling, which other processes on the
    GPU could push below zero.
    """
    (tmp_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128})
    )
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 1024)
    captured = {}
    monkeypatch.setattr(
        text, "_VllmProcess", lambda device, llm_kwargs, **kwargs: captured.update(llm_kwargs=llm_kwargs, **kwargs)
    )
    monkeypatch.setattr(text.AutoTokenizer, "from_pretrained", lambda *_a, **_k: None)
    monkeypatch.setattr(text.torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=2**36))
    monkeypatch.setattr(text, "_free_memory", lambda *_a: 0)
    monkeypatch.setitem(text.DEVICE_LOCKS, torch.device("cuda:0"), threading.Lock())

    text.Qwen3GuardFilter(tmp_path, max_input_tokens=8192, enforce_eager=True)

    llm_kwargs = captured["llm_kwargs"]
    one_sequence_bytes = 2 * 28 * 8 * 128 * 2 * llm_kwargs["max_model_len"]
    assert llm_kwargs["kv_cache_memory_bytes"] > one_sequence_bytes
    assert llm_kwargs["gpu_memory_utilization"] * 2**36 == pytest.approx(
        llm_kwargs["kv_cache_memory_bytes"] + 1024
    )
    # vLLM-Omni's plugin must not load into the guard's engine.
    assert captured["worker_env"] == {"VLLM_PLUGINS": ""}


def test_batched_qwen3guard_maps_mixed_labels_by_position():
    guard = qwen_guard()
    verdicts = {"<b>": "Safety: Unsafe", "<d>": "Safety: Unsafe", "<c>": "Safety: Controversial"}
    guard._llm = SimpleNamespace(call=lambda _method, prompts: [verdicts.get(p, "Safety: Safe") for p in prompts])
    response = guard([{"input_text": np.array([b"a", b"b", b"c", b"d", b"e"], dtype=np.bytes_)}])
    assert decisions_of(response) == ["allowed", "blocked", "allowed", "blocked", "allowed"]


def linked_nltk_tree(tmp_path):
    """A checkpoint whose NLTK data are symlinks into a blob store, plus an unneeded language."""
    source_root = tmp_path / "checkpoint" / "nltk_data"
    blobs = tmp_path / "blobs"
    english = blobs / "punkt_tab" / "english"
    english.mkdir(parents=True)
    (english / "abbrev_types.txt").write_bytes(b"mr\ndr\n")
    (blobs / "wordnet.zip").write_bytes(b"wordnet-archive")
    (blobs / "punkt_tab" / "french").mkdir()
    (blobs / "punkt_tab" / "french" / "abbrev_types.txt").write_text("mme\n")
    punkt = source_root / "tokenizers" / "punkt_tab"
    punkt.mkdir(parents=True)
    (punkt / "english").symlink_to(english, target_is_directory=True)
    (punkt / "french").symlink_to(blobs / "punkt_tab" / "french", target_is_directory=True)
    (source_root / "corpora").mkdir()
    (source_root / "corpora" / "wordnet.zip").symlink_to(blobs / "wordnet.zip")
    return source_root.parent


def test_nltk_data_dereferences_only_runtime_resources(tmp_path):
    destination = text._copy_nltk_data(linked_nltk_tree(tmp_path), tmp_path / "private" / "nltk_data")
    assert (destination / "corpora/wordnet.zip").read_bytes() == b"wordnet-archive"
    assert (destination / "tokenizers/punkt_tab/english/abbrev_types.txt").read_bytes() == b"mr\ndr\n"
    assert not (destination / "tokenizers/punkt_tab/french").exists()
    assert not any(path.is_symlink() for path in destination.rglob("*"))


def test_nltk_data_requires_complete_resources(tmp_path):
    checkpoint = linked_nltk_tree(tmp_path)
    (checkpoint / "nltk_data/corpora/wordnet.zip").unlink()
    with pytest.raises(FileNotFoundError, match="wordnet.zip"):
        text._copy_nltk_data(checkpoint, tmp_path / "private" / "nltk_data")
