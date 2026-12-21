# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prompt guardrails: a keyword blocklist and the Qwen3Guard safety classifier."""

import atexit
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import string
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import nltk
import numpy as np
import torch
from better_profanity import profanity
from pytriton.decorators import sample
from pytriton.model_config import ModelConfig, Tensor
from pytriton.model_config.common import ModelWarmup, WarmupInput
from transformers import AutoTokenizer

from ....configs.generator import GuardrailConfig
from ..component import DEVICE_LOCKS, Offloadable, TritonModel

logger = logging.getLogger(__name__)

_CENSOR = "*"
# Fuzzy-match words of at least this many characters, allowing this many differing letters.
_PARTIAL_MATCH_MIN_CHARS = 6
_PARTIAL_MATCH_LETTERS = 0.4
_NLTK_RESOURCES = (Path("corpora/wordnet.zip"), Path("tokenizers/punkt_tab/english"))


class TextGuard:
    """Blocks prompts with the keyword blocklist, then with Qwen3Guard."""

    def __init__(self, checkpoint_path: Path, config: GuardrailConfig, *, offload: bool, max_num_seqs: int = 1):
        checkpoints = checkpoint_path / "checkpoints"
        self.blocklist = Blocklist(checkpoints / "blocklist_filter/nvidia/Cosmos-Guardrail1/blocklist")
        self.model = Qwen3GuardFilter(
            checkpoints / "qwen_guard_filter",
            max_input_tokens=config.qwen3guard_max_input_tokens,
            enforce_eager=bool(config.qwen3guard_enforce_eager),
            max_num_seqs=max_num_seqs,
        )
        self.offload = offload
        if offload:
            self.model.sleep()

    def bind(self, triton, *, enable_warmup: bool) -> None:
        Qwen3GuardFilter.bind_instances(triton, [self.model], enable_warmup=enable_warmup)

    def check(self, texts: list[str]) -> str | None:
        """The guardrail that blocks the first unsafe text, if any; an offloaded model goes back to sleep in the background.

        The texts before the first blocklist match go to Qwen3Guard in one request.
        """
        if self.offload:
            # Triton's warmup request may already have woken the model.
            self.model.ensure_awake()
        try:
            pending = []
            blocklisted = False
            for text in texts:
                if not text.strip():
                    continue
                if not self.blocklist.is_safe(text)[0]:
                    blocklisted = True
                    break
                pending.append(text)
            if pending and Qwen3GuardFilter.is_blocked(pending):
                return "qwen3guard"
            return "blocklist" if blocklisted else None
        finally:
            if self.offload:
                self.model.start_sleep()

    def await_sleep(self) -> None:
        if self.offload:
            self.model.await_sleep()


class Blocklist:
    """Profanity, exact-match, and fuzzy keyword checks over the guardrail word lists."""

    def __init__(self, checkpoint_path: Path):
        self._nltk_data = tempfile.TemporaryDirectory(prefix="cosmos3-nltk-data-")
        nltk.data.path.insert(0, str(_copy_nltk_data(checkpoint_path, Path(self._nltk_data.name) / "nltk_data")))
        self._lemmatizer = nltk.WordNetLemmatizer()

        blocklist_words = _read_keyword_list(checkpoint_path / "custom")
        whitelist_words = _read_keyword_list(checkpoint_path / "whitelist")
        self._exact_match_words = _read_keyword_list(checkpoint_path / "exact_match")
        self._whitelist = set(whitelist_words)
        profanity.load_censor_words(custom_words=blocklist_words, whitelist_words=whitelist_words)

    def is_safe(self, text: str) -> tuple[bool, str]:
        if not text:
            return False, "Input is empty"
        text = re.sub(r"[^\x00-\x7F]+", " ", text)
        reason = (
            self._censor(text)
            or self._censor(" ".join(self._lemmatizer.lemmatize(token) for token in nltk.word_tokenize(text)))
            or self._check_word_blocklist(text)
        )
        return (False, reason) if reason else (True, "Input is safe")

    def _censor(self, text: str) -> str:
        censored = profanity.censor(text, censor_char=_CENSOR)
        # Restore whitelisted words that fuzzy matching censored.
        out_words = censored.split()
        for index, token in enumerate(text.split()):
            if token.strip(string.punctuation).lower() in self._whitelist:
                out_words[index] = token
        censored = " ".join(out_words)
        return f"Prompt blocked by profanity filter: {censored}" if _CENSOR in censored else ""

    def _check_word_blocklist(self, text: str) -> str:
        normalized = re.sub(r"\s+", " ", text).strip().lower()
        words = {}
        for word in self._exact_match_words:
            words.setdefault(re.sub(r"\s+", " ", word).strip().lower(), word)
        for normalized_word, word in words.items():
            if re.search(r"\b" + re.escape(normalized_word) + r"\b", normalized):
                return f"Prompt blocked by exact match: '{word}'"
        for normalized_word in words:
            if len(normalized_word) >= _PARTIAL_MATCH_MIN_CHARS and _partial_match(normalized, normalized_word):
                return f"Prompt blocked by partial match: '{normalized_word}'"
        return ""


def _partial_match(normalized_prompt: str, normalized_word: str) -> bool:
    """Whether any run of prompt words is nearly the word (all but a fraction of a letter matches)."""
    prompt_words = normalized_prompt.split()
    word_len = len(normalized_word.split())
    min_ratio = (len(normalized_word) - _PARTIAL_MATCH_LETTERS) / len(normalized_word)
    matcher = SequenceMatcher(None)
    matcher.set_seq2(normalized_word)
    for start in range(len(prompt_words) - word_len + 1):
        matcher.set_seq1(" ".join(prompt_words[start : start + word_len]))
        # The quick ratios are cheap upper bounds of ratio().
        if all(ratio() >= min_ratio for ratio in (matcher.real_quick_ratio, matcher.quick_ratio, matcher.ratio)):
            return True
    return False


def _read_keyword_list(folder: Path) -> list[str]:
    words: list[str] = []
    if not folder.is_dir():
        return words
    for path in folder.iterdir():
        if path.is_file():
            try:
                words.extend(line.strip() for line in path.read_text().split("\n") if line.strip())
            except Exception:
                pass
    return words


def _copy_nltk_data(checkpoint_path: Path, destination: Path) -> Path:
    """Copy the NLTK resources out of the checkpoint as regular files.

    NLTK 3.10 refuses corpus files whose resolved target is outside its data
    root, and model caches commonly materialize artifacts as symlinks into a blob
    store, so use private copies rather than weakening NLTK's path checks. The
    copies are owner-only because NLTK also refuses group- or world-writable
    files, and shared caches are often made writable with ``chmod -R a+rwX``.
    """
    source_root = checkpoint_path / "nltk_data"
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    for relative_path in _NLTK_RESOURCES:
        source = source_root / relative_path
        target = destination / relative_path
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, symlinks=False)
        elif source.is_file():
            shutil.copy2(source, target, follow_symlinks=True)
        else:
            raise FileNotFoundError(f"Required NLTK resource is missing: {source}")
    if linked := next((path for path in destination.rglob("*") if path.is_symlink()), None):
        raise RuntimeError(f"NLTK data materialization retained a symlink: {linked}")
    # Do not inherit cache modes: copy2 and copytree keep them.
    destination.chmod(0o700)
    for path in destination.rglob("*"):
        path.chmod(0o700 if path.is_dir() else 0o600)
    return destination


# Extra KV tokens on top of max_model_len: covers vLLM's reserved null block for
# any attention block size up to this many tokens.
_KV_SPARE_TOKENS = 1024


class Qwen3GuardFilter(TritonModel, Offloadable):
    """Classifies prompts as blocked or allowed with Qwen3Guard on vLLM.

    Served through Triton so that concurrent pipeline replicas share one engine.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        max_input_tokens: int,
        enforce_eager: bool,
        max_num_seqs: int = 1,
        device: str = "cuda:0",
    ):
        Offloadable.__init__(self)
        device = torch.device(device)
        max_model_len = _clamp_to_context(checkpoint_path, max_input_tokens) + 128
        # Size the KV cache exactly instead of from gpu_memory_utilization: vLLM
        # derives the latter from device-wide memory growth while profiling, which
        # the diffusion pipeline sharing the GPU could push negative.
        kv_cache_bytes = _kv_cache_bytes(checkpoint_path, max_model_len)
        weights_bytes = sum(path.stat().st_size for path in checkpoint_path.glob("*.safetensors"))
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        llm_kwargs = dict(
            model=str(checkpoint_path),
            kv_cache_memory_bytes=kv_cache_bytes,
            # With kv_cache_memory_bytes set, vLLM only uses this to check that the
            # weights and KV cache fit in free memory at startup.
            gpu_memory_utilization=(weights_bytes + kv_cache_bytes) / total_bytes,
            max_model_len=max_model_len,
            enable_sleep_mode=True,
            # A single-request classifier gains little from CUDA graphs.
            enforce_eager=enforce_eager,
            # Several sequences let one request classify several texts at once.
            max_num_seqs=max_num_seqs,
        )
        free_before = _free_memory(
            f"Starting Qwen3Guard (KV cache {kv_cache_bytes / 1024**3:.2f} GiB, "
            f"weights {weights_bytes / 1024**3:.2f} GiB)",
            device,
        )
        with DEVICE_LOCKS[device]:
            self._llm = _VllmProcess(
                device,
                llm_kwargs,
                sampling_kwargs={"temperature": 0.0},
                # An empty allow-list loads no vLLM plugins, notably not vLLM-Omni's.
                worker_env={"VLLM_PLUGINS": ""},
            )
        free_after = _free_memory("Qwen3Guard started", device)
        logger.info("Qwen3Guard startup took %.2f GiB of device memory", (free_before - free_after) / 1024**3)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

    @sample
    def __call__(self, input_text):
        self.ensure_awake()
        # Warmup adds a batch axis to the (N,) text array.
        prompts = [
            self.tokenizer.apply_chat_template([{"role": "user", "content": text.decode("utf-8")}], tokenize=False)
            for text in np.ravel(input_text)
        ]
        verdicts = [
            re.search(r"Safety: (Safe|Unsafe|Controversial)", output)
            for output in self._llm.call("generate_batch", prompts)
        ]
        # A rejection is data, not an exception: PyTriton logs every model
        # exception as a warning with a traceback.
        decisions = [b"blocked" if verdict and verdict.group(1) == "Unsafe" else b"allowed" for verdict in verdicts]
        return {"output_text": np.array(decisions, dtype=np.bytes_)}

    @classmethod
    def bind_instances(cls, triton, instances, *, enable_warmup: bool):
        warmup = ModelWarmup(
            name="warmup",
            batch_size=1,
            inputs={"input_text": WarmupInput(dtype=np.bytes_, shape=(1,), zero_data=True)},
            count=1,
        )
        return super().bind_instances(
            triton,
            instances,
            inputs=[Tensor(name="input_text", dtype=np.bytes_, shape=(-1,))],
            outputs=[Tensor(name="output_text", dtype=np.bytes_, shape=(-1,))],
            config=ModelConfig(batching=False, model_warmup=[warmup] if enable_warmup else []),
        )

    @classmethod
    def is_blocked(cls, texts: list[str]) -> bool:
        """Whether any of ``texts`` is blocked, classified in one request through the Triton-served model."""
        result = cls.infer_sample(input_text=np.array([text.encode("utf-8") for text in texts], dtype=np.bytes_))
        decisions = list(result["output_text"])
        if len(decisions) != len(texts) or not set(decisions) <= {b"blocked", b"allowed"}:
            raise RuntimeError(f"Qwen3Guard returned invalid policy decisions: {decisions!r}")
        return b"blocked" in decisions

    def _sleep(self) -> None:
        self._llm.call("sleep", level=1)

    def _wake_up(self) -> None:
        self._llm.call("wake_up")


def _clamp_to_context(checkpoint_path: Path, requested: int) -> int:
    """Limit the input budget to the checkpoint's context length."""
    try:
        limit = json.loads((checkpoint_path / "config.json").read_text(encoding="utf-8")).get(
            "max_position_embeddings"
        )
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Cannot read the Qwen3Guard context length: %s", exc)
        return requested
    if not isinstance(limit, int) or limit <= 0 or requested <= limit:
        return requested
    logger.warning("Clamping Qwen3Guard tokens from %d to %d.", requested, limit)
    return limit


def _kv_cache_bytes(checkpoint_path: Path, max_model_len: int) -> int:
    """KV cache for one bf16 sequence of ``max_model_len`` tokens."""
    config = json.loads((checkpoint_path / "config.json").read_text())
    bytes_per_token = 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"] * 2
    return bytes_per_token * (max_model_len + _KV_SPARE_TOKENS)


def _free_memory(message: str, device: torch.device) -> int:
    free, total = torch.cuda.mem_get_info(device)
    logger.info("%s: device %s free %.2f of %.2f GiB", message, device, free / 1024**3, total / 1024**3)
    return free


class _VllmProcess:
    """A vLLM ``LLM`` in a spawned process that sees only one GPU, called over a pipe.

    A separate process isolates the engine's device selection from the runtime.
    """

    def __init__(
        self,
        device: torch.device,
        llm_kwargs: dict,
        sampling_kwargs: dict,
        worker_env: dict[str, str],
        init_timeout: float = 1800.0,
        exit_timeout: float = 5.0,
    ):
        self._exit_timeout = exit_timeout
        self._stopped = False
        context = mp.get_context("spawn")  # CUDA cannot be used after fork.
        self._conn, child_conn = context.Pipe()
        # Not a daemon: vLLM starts its own processes.
        self._process = context.Process(
            target=_vllm_worker,
            args=(str(device.index), llm_kwargs, sampling_kwargs, worker_env, child_conn),
        )
        # "spawn" imports the main module before running the target, so settings
        # read at import time must already be in the environment.
        saved = {key: os.environ.get(key) for key in worker_env}
        os.environ.update(worker_env)
        try:
            self._process.start()
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        child_conn.close()

        if not self._conn.poll(timeout=init_timeout):
            raise TimeoutError(f"vLLM initialization timed out after {init_timeout} seconds")
        if (error := self._conn.recv()) is not None:
            raise error
        # Join the worker at exit; an unjoined non-daemon child blocks interpreter shutdown.
        atexit.register(self.stop)

    def call(self, method: str, *args, **kwargs):
        self._conn.send((method, args, kwargs))
        result = self._conn.recv()
        if isinstance(result, Exception):
            raise result
        return result

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self._conn.send(None)
        except Exception:
            logger.warning("Failed to signal the vLLM process to stop.")
        self._process.join(timeout=self._exit_timeout)
        if self._process.is_alive():
            self._process.terminate()
        self._conn.close()


def _vllm_worker(cuda_visible_devices, llm_kwargs, sampling_kwargs, worker_env, conn) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    os.environ.update(worker_env)
    try:
        # Import here so the environment above applies before vLLM loads plugins or CUDA.
        from vllm import LLM, SamplingParams

        llm = LLM(**llm_kwargs)
        sampling_params = SamplingParams(**sampling_kwargs)
        conn.send(None)
    except Exception as exc:
        logger.exception("Failed to start vLLM.")
        conn.send(exc)
        raise

    while True:
        try:
            request = conn.recv()
        except EOFError:
            break
        if request is None:
            break
        method, args, kwargs = request
        try:
            if method == "generate_batch":
                # Responses hold unpicklable runtime state; return only the texts.
                outputs = llm.generate(list(args[0]), sampling_params=sampling_params, use_tqdm=False)
                result = [output.outputs[0].text for output in outputs]
            else:
                result = getattr(llm, method)(*args, **kwargs)
            conn.send(result)
        except Exception as exc:
            logger.exception("vLLM %s failed.", method)
            conn.send(exc)
    conn.close()
