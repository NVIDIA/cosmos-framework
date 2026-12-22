# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Standalone proxy configuration; no trainer or model initialization at import."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cosmos_framework.posttrain.config.speculative import effective_speculative_method
from cosmos_framework.posttrain.roles.rollout.serving import suffix_first
from cosmos_framework.posttrain.roles.rollout.serving.families import DEFAULT_FAMILY, SingleTurn, load_family
from cosmos_framework.posttrain.roles.rollout.serving.sampling import DEFAULT_SAMPLING, service_temperatures
from cosmos_framework.posttrain.roles.rollout.serving.suffix_first.preflight import require_suffix_first_speculation
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

# The proxy's default listening ports: the range OCI admits from Lepton's sandboxes (TCP 60000-60100, measured
# 2026-11-23; no other port reached). It lies inside Linux's default ephemeral range (32768-60999), so a port an
# outgoing connection holds may be busy; the proxy skips it.
PROXY_PORTS = range(60000, 60101)
WEIGHT_UPDATE_MODES = ("session_drain", "retract")
REGISTRY_IMAGE = re.compile(r"[a-z0-9][a-z0-9.:-]*/[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}")


def validate_serving_output_directory(root: Path) -> None:
    if not root.is_absolute() or any(root.is_relative_to(p) for p in ("/tmp", "/dev")):
        raise ValueError("serving.output_dir must be an absolute persistent work directory")


@dataclass(frozen=True)
class ServingConfig:
    model: str
    revision: str
    router_url: str
    output_dir: str
    admin_token_file: str
    backend_token_file: str | None = None
    tokenizer_path: str | None = None
    host: str = "0.0.0.0"
    # None: the proxy binds a free port of ``PROXY_PORTS`` at each launch, and its URL names that port.
    port: int | None = None
    max_model_len: int = 65536
    max_tokens: int = 32768
    request_timeout: float = 900.0
    # How long the proxy waits for each engine to confirm it aborted a failed or abandoned generation.
    abort_timeout: float = 30.0
    # One render attempt's limit. A timed-out render moves the session to the next engine and is sent there
    # once more, so two attempts must fit in one request's limit.
    render_timeout: float = 300.0
    # Sampling defaults of every request; its ``temperature`` is the training sessions' (serving/sampling.py).
    sampling: JsonObject = field(default_factory=lambda: dict(DEFAULT_SAMPLING))
    # What ``evaluation`` sessions sample with over ``sampling``; its ``temperature`` is theirs, the training one when
    # unset. None: ``sampling`` alone.
    evaluation_sampling: JsonObject | None = None
    # The engines: each session renders on one of them, assigned round-robin; generation goes through the router.
    worker_urls: tuple[str, ...] = ()
    tensor_parallel_size: int = 1
    # The served model's chat format (``families``): parsers, template, TITO boundary.
    model_family: str = DEFAULT_FAMILY
    # Training serving starts with admission closed: no session opens before the first committed weights.
    weight_updates: bool = False
    # How a weight publication treats live sessions (``WEIGHT_UPDATE_MODES``). ``session_drain``: it waits until no
    # session can generate. ``retract``: training sessions live through it; vLLM retracts their running requests
    # (``/pause?mode=keep&clear_cache=true``), which continue under the new weights, and calls that arrive meanwhile
    # wait at the closed admission. Needs ``weight_updates`` and engines that never sleep (disaggregated placement).
    weight_update_mode: str = "session_drain"
    # Retract: the longest a publication may keep admission closed, from the moment it holds calls; past it every
    # held and in-flight call of the publication fails with reason ``publication_timeout``.
    publication_timeout: float = 180.0
    # Retract: a client stream silent this long while weights publish receives an SSE comment.
    keepalive_interval: float = 15.0
    # Retract: how often a held call and each worker's publication watcher read the shared admission.
    admission_poll_interval: float = 0.05
    # One control call: an engine's dev-route RPC, the router membership check, a peer worker's session census.
    control_timeout: float = 120.0
    # One engine weight load or finish, which runs vLLM's ``load_weights`` and layerwise reload synchronously.
    update_timeout: float = 900.0
    # Request and record each generation's routed experts (routing replay); set from runtime.return_routed_experts.
    routed_experts: bool = False
    # The engines run a speculative draft with its own weights, which a level-2 sleep discards and the next weights
    # wake reloads (``EngineControl.wake_up``); set from the runtime's ``--speculative-config``.
    speculative_draft: bool = False
    # The proxy URLs the service hands out (controller, agents and their network allowlist) name this interface's
    # IPv4 address, read on the proxy's node at every launch before any engine starts. A node without the interface,
    # or without an IPv4 address on it, fails the launch; the hostname is never a fallback.
    advertise_interface: str = "eth0"
    # Each router connection carries one active generation stream. The SingleTurn launcher
    # derives this limit from the aggregate vLLM sequence budget unless explicitly configured.
    router_max_connections: int = 100
    sampler_top_k: int = 0
    trust_remote_code: bool = False
    # Private inline draws receive the first token, each interval of tokens, and the terminal.
    # request_timeout applies to the gap between these upstream records.
    single_turn_stream_interval: int = 16
    # The origin an HTTP ingress exposes the proxy at (it may terminate TLS on another port than the listener's): the
    # proxy URL sandboxes are handed instead of the interface address, which the controller keeps for its session
    # management and trajectory hand-over (``ServiceHandle.internal_url``).
    advertise_url: str | None = None
    # The proxy runs as ``processes`` worker processes behind ``forwarder_processes`` forwarders, each owning its
    # share of the sessions (``forwarder``, ``sharding``). The launcher derives ``processes`` from the run's
    # concurrent sessions, ``sessions_per_process`` per process (``proxy_processes``), and writes it at every launch.
    sessions_per_process: int = 64
    processes: int = 1
    forwarder_processes: int = 1
    # Per-engine vLLM sequence budget used by SingleTurn dynamic load balancing (``SharedEngineLoad``).
    engine_max_num_seqs: int | None = None
    # Opt back into pinning each rollout replica to its own engine instead of dynamic SharedEngineLoad balancing.
    static_replica_placement: bool = False
    # A request whose own max_tokens passes the context left after its prompt generates that remainder instead
    # of failing with vLLM's context-length error, as verl's rollout server does. A prompt that fills the context
    # still fails.
    clamp_output_budget: bool = False
    # TITO matches an assistant turn that called tools by its call ids alone, whatever text, arguments or reasoning
    # the client echoes with them (``tito._visible``), as LEGO-RL's proxy does for Claude Code, which re-serializes
    # the turns it sends back. Off, every turn matches by its visible content and reasoning.
    tool_turns_by_call_id: bool = False

    def __post_init__(self) -> None:
        for key in ("model", "revision", "router_url", "admin_token_file"):
            if not getattr(self, key):
                raise ValueError(f"serving.{key} must be nonempty")
        validate_serving_output_directory(Path(self.output_dir))
        if (self.port is not None and not 0 < self.port < 65536) or not 0 < self.max_tokens < self.max_model_len:
            raise ValueError("serving port or context/output budget is invalid")
        if self.request_timeout <= 0:
            raise ValueError("serving.request_timeout must be positive")
        for key in ("abort_timeout", "control_timeout", "update_timeout", "admission_poll_interval"):
            if getattr(self, key) <= 0:
                raise ValueError(f"serving.{key} must be positive")
        if self.weight_update_mode not in WEIGHT_UPDATE_MODES:
            raise ValueError(f"serving.weight_update_mode must be one of {WEIGHT_UPDATE_MODES}")
        if self.weight_update_mode == "retract":
            # Only retract holds and pauses calls through a publication; the other modes never read these settings.
            if not self.weight_updates:
                raise ValueError("serving.weight_update_mode=retract requires weight updates")
            if not 0 < self.publication_timeout < self.request_timeout:
                raise ValueError("serving.publication_timeout must be positive and below serving.request_timeout")
            if not 0 < self.keepalive_interval < self.publication_timeout:
                raise ValueError("serving.keepalive_interval must be positive and below serving.publication_timeout")
        if type(self.router_max_connections) is not int or self.router_max_connections < 1:
            raise ValueError("serving.router_max_connections must be a positive integer")
        if type(self.single_turn_stream_interval) is not int or self.single_turn_stream_interval < 1:
            raise ValueError("serving.single_turn_stream_interval must be a positive integer")
        if type(self.sampler_top_k) is not int or self.sampler_top_k < 0:
            raise ValueError("sampler_top_k must be a nonnegative integer")
        if not 0 < 2 * self.render_timeout <= self.request_timeout:
            raise ValueError("serving.render_timeout must be positive and at most half of serving.request_timeout")
        if not self.worker_urls or not all(isinstance(url, str) and url for url in self.worker_urls):
            raise ValueError("serving.worker_urls must name at least one engine URL")
        if not isinstance(self.weight_updates, bool):
            raise ValueError("serving.weight_updates must be a bool")
        if not isinstance(self.routed_experts, bool):
            raise ValueError("serving.routed_experts must be a bool")
        name = self.advertise_interface
        # Linux interface names hold at most 15 bytes (IFNAMSIZ with its NUL); the kernel would truncate a longer one.
        if type(name) is not str or not name or "\0" in name or len(name.encode()) > 15:
            raise ValueError(
                f"serving.advertise_interface must name a network interface (1-15 bytes, no NUL), got {name!r}"
            )
        if self.advertise_url is not None:
            if not isinstance(self.advertise_url, str) or any(c.isspace() for c in self.advertise_url):
                raise ValueError("serving.advertise_url must be an HTTP(S) origin without whitespace")
            try:
                address = urlsplit(self.advertise_url)
                port = address.port
            except ValueError as error:
                raise ValueError("serving.advertise_url has an invalid host or port") from error
            if (
                address.scheme not in {"http", "https"}
                or not address.hostname
                or address.username is not None
                or address.password is not None
                or address.path
                or "?" in self.advertise_url
                or "#" in self.advertise_url
                or address.netloc.endswith(":")
                or port == 0
            ):
                raise ValueError(
                    "serving.advertise_url must be an HTTP(S) origin without credentials, path, query or fragment"
                )
        for key in ("sessions_per_process", "processes", "forwarder_processes"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"serving.{key} must be a positive integer")
        if self.engine_max_num_seqs is not None and (
            type(self.engine_max_num_seqs) is not int or self.engine_max_num_seqs < 1
        ):
            raise ValueError("serving.engine_max_num_seqs must be a positive integer")
        for key in ("clamp_output_budget", "tool_turns_by_call_id", "static_replica_placement"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"serving.{key} must be a bool")
        if not isinstance(self.sampling, dict):
            raise ValueError("serving.sampling must be an object")
        if self.evaluation_sampling is not None and (
            not isinstance(self.evaluation_sampling, dict) or not self.evaluation_sampling
        ):
            raise ValueError("serving.evaluation_sampling must be a non-empty object or null")
        # Resolved once: every session of the service samples at its purpose's temperature.
        object.__setattr__(self, "_temperatures", service_temperatures(self.sampling, self.evaluation_sampling))
        json.dumps(self.sampling, allow_nan=False)
        json.dumps(self.evaluation_sampling, allow_nan=False)
        load_family(self.model_family)

    @property
    def training_temperature(self) -> float:
        """What ``training`` sessions sample at: ``sampling.temperature``, ``DEFAULT_TEMPERATURE`` when unset."""
        return self._temperatures[0]

    @property
    def evaluation_temperature(self) -> float:
        """What ``evaluation`` sessions sample at: ``evaluation_sampling.temperature``, the training one when unset."""
        return self._temperatures[1]

    @classmethod
    def load(cls, path: str | Path) -> ServingConfig:
        payload = json.loads(Path(path).read_text())
        if not isinstance(payload, dict):
            raise ValueError("serving configuration must be an object")
        unknown = set(payload) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown serving configuration keys: {sorted(unknown)}")
        if "worker_urls" in payload:
            payload["worker_urls"] = tuple(payload["worker_urls"])
        return cls(**payload)


def proxy_processes(proxy: JsonObject, sessions: int) -> int:
    """The proxy worker processes a service needs to hold ``sessions`` concurrent sessions, ``sessions_per_process``
    each (the service's ``proxy`` section). The launcher writes it as ``processes`` at every launch."""
    per_process = proxy.get("sessions_per_process", ServingConfig.sessions_per_process)
    if type(per_process) is not int or per_process < 1:
        raise ValueError("serving.sessions_per_process must be a positive integer")
    return -(-sessions // per_process)


def single_turn_frontend_sizing(
    proxy: JsonObject,
    *,
    replicas: int,
    total_concurrent: int,
    cores: int,
) -> tuple[int, int]:
    """Choose balanced ``(processes, forwarder_processes)`` for a single-turn serving node.

    Keeps small/single-engine launches on one direct listener while scaling both proxy workers and
    ``SO_REUSEPORT`` forwarders for multi-node bursts without starving co-resident vLLM/Ray/policy
    processes on node 0. Explicit ``processes`` / ``forwarder_processes`` in ``proxy`` take precedence.
    """
    explicit_workers = proxy.get("processes")
    explicit_forwarders = proxy.get("forwarder_processes")
    if explicit_workers is not None and (type(explicit_workers) is not int or explicit_workers < 1):
        raise ValueError("serving.processes must be a positive integer")
    if explicit_forwarders is not None and (type(explicit_forwarders) is not int or explicit_forwarders < 1):
        raise ValueError("serving.forwarder_processes must be a positive integer")
    if explicit_workers is not None:
        workers = explicit_workers
        if explicit_forwarders is not None:
            return workers, explicit_forwarders
        if workers == 1:
            return 1, 1
        max_fwd = max(1, min(16, cores - workers, max(1, cores // 12)))
        return workers, min(max_fwd, max(1, -(-total_concurrent // 1024)))
    if (replicas <= 1 and total_concurrent <= 512) or cores < 8:
        return 1, 1 if explicit_forwarders is None else explicit_forwarders
    # Leave roughly 75% of node-0 cores for vLLM workers, Ray, and co-located policy ranks.
    frontend_budget = max(2, min(48, cores // 4))
    if explicit_forwarders is not None:
        forwarders = explicit_forwarders
    else:
        forwarders = min(16, max(1, -(-total_concurrent // 1024)), max(1, cores // 12), max(1, frontend_budget // 3))
    worker_cap = max(1, frontend_budget - forwarders)
    workers = min(32, max(1, replicas), max(1, -(-total_concurrent // 512)), worker_cap)
    if workers == 1 and explicit_forwarders is None:
        forwarders = 1
    return workers, forwarders


_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def validate_runtime_image(image: str) -> None:
    """Accept a shared image file or the immutable digest of an already launched training container."""
    if (
        re.fullmatch(r"[a-z0-9][a-z0-9.:-]*/[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}", image) is None
        and not Path(image).is_file()
    ):
        raise ValueError("runtime.image must be an existing image file or a registry reference pinned by SHA-256")


def runtime_arguments(name: str, value: Any) -> tuple[str, ...]:
    """``runtime.<name>`` (passthrough command-line arguments) as a tuple of nonempty strings.

    Raises:
        ValueError: ``value`` is not a list, or holds an item that is not a nonempty string.
    """
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"runtime.{name} must be a list of arguments")
    bad = [item for item in value if not isinstance(item, str) or not item]
    if bad:
        raise ValueError(f"runtime.{name} holds {bad!r}; each argument is a nonempty string")
    return tuple(value)


def _option_name(argument: str) -> str:
    """The option name vLLM's parser reads from ``argument`` ("" for a value): in a long option, underscores
    become dashes up to the first dot (vLLM 0.30.0 ``FlexibleArgumentParser``)."""
    if not argument.startswith("-"):
        return ""
    name = argument.partition("=")[0]
    if not name.startswith("--"):
        return name
    head, dot, tail = name[2:].partition(".")
    return "--" + head.replace("_", "-") + dot + tail


_SPECULATIVE_FLAGS = frozenset({"-sc", "--spec-method", "--spec-model", "--spec-tokens"})


def _sets_speculation(name: str) -> bool:
    return name in _SPECULATIVE_FLAGS or name.startswith("--speculative")


def speculative_config_argument(arguments: tuple[str, ...] | list[str]) -> dict | None:
    """The speculative config the engine receives from ``arguments``, or None without one.

    Accepts ``--speculative-config`` JSON objects in vLLM's spellings (``--speculative_config``, ``-sc``,
    ``=value``); like vLLM's parser, the last one wins. Refuses the forms vLLM merges into that object
    (dotted keys, ``--spec-*``), so the method read here is the engine's.
    """
    config = None
    for index, argument in enumerate(arguments):
        name = _option_name(argument)
        if not _sets_speculation(name):
            continue
        if name not in ("--speculative-config", "-sc"):
            raise ValueError(
                f"engine argument {argument!r}: pass speculative decoding settings as one --speculative-config JSON object"
            )
        if "=" in argument:
            value = argument.partition("=")[2]
        elif index + 1 < len(arguments):
            value = arguments[index + 1]
        else:
            raise ValueError(f"engine argument {argument!r} needs a JSON object")
        try:
            config = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"engine argument {argument!r} needs a JSON object, got {value!r}") from error
        if not isinstance(config, dict):
            raise ValueError(f"engine argument {argument!r} needs a JSON object, got {value!r}")
    return config


def speculative_method(arguments: tuple[str, ...] | list[str]) -> str | None:
    """The method the engine runs for the speculative config it receives (`speculative_config_argument`),
    inferred from the draft as vLLM infers it when the config omits ``method`` (`effective_speculative_method`)."""
    return effective_speculative_method(speculative_config_argument(arguments) or {})


@dataclass(frozen=True)
class RuntimeConfig:
    image: str
    model_path: str
    replicas: int = 1
    tensor_parallel_size: int = 1
    # Total TP spans this many whole nodes. One keeps the engine node-local. Either layout can share sleeping GPUs.
    nodes_per_replica: int = field(default=1, kw_only=True)
    router_port: int = 18100
    engine_port: int = 18101
    gpu_memory_utilization: float = 0.85
    startup_timeout: float = 1200.0
    max_images_per_prompt: int = 16
    # Single-turn recipes can use the offline vLLM scheduler default for the allocated GPU.
    max_num_seqs: int | None = 4
    # Each engine keeps the raw bytes of recently read processed media objects up to this many bytes.
    processed_media_cache_bytes: int = 1 << 30
    # vLLM's multimodal processor cache per engine (``--mm-processor-cache-gb``, GiB); 0 disables it. Agent turns
    # (``/v1/chat/completions/render``) and single-turn prepared prompts (``prepared_prompt.py``) render with
    # ``skip_mm_cache=True``. In vLLM 0.30 that bypasses only the IPC sender cache, whose hits would drop the tensors a
    # render must return: those renders use a separate processor-only LRU of this size (``renderers/base.py``). An agent
    # session that sends the same media again to its renderer therefore reuses the processed item. A single-turn
    # prompt renders once per (prompt, engine), so it has nothing to reuse. Keyword-only, so callers that pass the
    # fields below by position keep their bindings.
    mm_processor_cache_gb: float = field(default=0.0, kw_only=True)
    # Receive training weights through vLLM's native packed-IPC update (dev routes, a WEIGHT edge).
    weight_updates: bool = False
    # vLLM sleep level for a shared card (1 keeps weights in host memory, 2 discards them); None: no sleep.
    sleep_level: int | None = None
    # vLLM's weight loader, auto|dummy. dummy skips the checkpoint read: the engines start with random weights,
    # which serve nothing, since admission stays closed until the first committed publication rewrites every
    # live parameter (``AgentRolloutRole`` checks that coverage). The path still supplies the config, tokenizer
    # and processor. Requires ``weight_updates``.
    load_format: str = "auto"
    # Engines return the routed experts of every generation (--enable-return-routed-experts) and the proxy records
    # them in the trajectory's routing part: the record rl.routing_replay='rollout' trains a sparse-MoE policy on.
    return_routed_experts: bool = False
    # Return the colocated producer's IPC staging after each stream, before training resumes.
    release_weight_staging: bool = False
    # Passed through as written: arguments appended to each vLLM engine's command, variables added to its
    # environment, and arguments appended to vllm-router's command. What the service sets itself is refused
    # before any process starts (``processes.extend_arguments``, ``processes.extend_environment``).
    engine_arguments: tuple[str, ...] = ()
    engine_environment: dict[str, str] = field(default_factory=dict)
    router_arguments: tuple[str, ...] = ()
    engine_metrics: bool = False
    # Suffix-first drafting on DSpark engines (``serving.suffix_first``); needs ``weight_updates``, whose worker
    # extension installs it.
    suffix_first_speculation: bool = False

    def __post_init__(self) -> None:
        if type(self.engine_metrics) is not bool:
            raise ValueError("runtime.engine_metrics must be a bool")
        runtime_topology(vars(self))
        if not 0 < self.gpu_memory_utilization < 1 or self.startup_timeout <= 0:
            raise ValueError("runtime memory/startup budgets are invalid")
        if self.max_num_seqs is not None and (type(self.max_num_seqs) is not int or self.max_num_seqs < 1):
            raise ValueError("runtime.max_num_seqs must be a positive integer")
        if type(self.max_images_per_prompt) is not int or self.max_images_per_prompt < 1:
            raise ValueError("runtime.max_images_per_prompt must be a positive integer")
        if type(self.processed_media_cache_bytes) is not int or self.processed_media_cache_bytes < 1:
            raise ValueError("runtime.processed_media_cache_bytes must be a positive integer")
        if isinstance(self.mm_processor_cache_gb, bool) or not isinstance(self.mm_processor_cache_gb, (int, float)):
            raise ValueError("runtime.mm_processor_cache_gb must be a number of GiB")
        if not 0 <= self.mm_processor_cache_gb < float("inf"):
            raise ValueError("runtime.mm_processor_cache_gb must be finite and >= 0")
        if not isinstance(self.return_routed_experts, bool):
            raise ValueError("runtime.return_routed_experts must be a bool")
        if self.load_format not in ("auto", "dummy"):
            raise ValueError(f"runtime.load_format must be auto|dummy, got {self.load_format!r}")
        if self.load_format == "dummy" and not self.weight_updates:
            raise ValueError(
                "runtime.load_format dummy requires runtime.weight_updates: nothing else replaces the random weights"
            )
        for name in ("engine_arguments", "router_arguments"):
            object.__setattr__(self, name, runtime_arguments(name, getattr(self, name)))
        if self.return_routed_experts and any(
            arg.startswith("-") and arg.split("=", 1)[0].replace("_", "-") == "--kv-offloading-size"
            for arg in self.engine_arguments
        ):
            raise ValueError(
                "runtime.engine_arguments cannot set --kv-offloading-size when runtime.return_routed_experts is True; "
                "configure RoutedExpertsOffloadingConnector with kv_connector_extra_config.cpu_bytes_to_use via "
                "--kv-transfer-config instead"
            )
        if not isinstance(self.engine_environment, dict):
            raise ValueError("runtime.engine_environment must map variable names to values")
        bad = [
            key
            for key, value in self.engine_environment.items()
            if not isinstance(key, str) or not _VARIABLE.fullmatch(key) or not isinstance(value, str)
        ]
        if bad:
            raise ValueError(f"runtime.engine_environment {bad!r}: names must be variable names, values strings")
        # Refuses a speculative argument whose method the service could not read as the engine does.
        speculative_config_argument(self.engine_arguments)
        if type(self.suffix_first_speculation) is not bool:
            raise ValueError("runtime.suffix_first_speculation must be a bool")
        if suffix_first.ENVIRONMENT in self.engine_environment:
            raise ValueError(
                f"runtime.engine_environment sets {suffix_first.ENVIRONMENT}; use runtime.suffix_first_speculation"
            )
        if self.suffix_first_speculation and not self.weight_updates:
            raise ValueError("runtime.suffix_first_speculation requires runtime.weight_updates (its worker extension)")
        if self.suffix_first_speculation:
            require_suffix_first_speculation(
                speculative_config_argument(self.engine_arguments),
                self.max_num_seqs,
                setting="runtime.suffix_first_speculation",
                source="the engines' --speculative-config",
                seqs_field="runtime.max_num_seqs",
            )
        validate_runtime_image(self.image)
        if not Path(self.model_path).is_dir():
            raise ValueError("runtime.model_path must exist before launch")


def require_static_tp(arguments: tuple[str, ...]) -> None:
    """The sharded publication plan is fixed for the lifetime of an unquantized TP engine."""
    # vLLM accepts unambiguous long-option prefixes, underscore spellings and attached values like -qfp8.
    forbidden = (
        "--enable-sleep-mode",
        "--no-enable-sleep-mode",
        "--enable-expert-parallel",
        "--enable-eplb",
        "--enable-elastic-ep",
        "--pipeline-parallel-size",
        "--quantization",
        "--quantization-config",
        "--config",
    )
    for arg in runtime_arguments("engine_arguments", arguments):
        flag = _option_name(arg).partition(".")[0]
        if (
            flag in {"-ep", "-pp"}
            or flag.startswith("-q")
            or (flag.startswith("--") and any(option.startswith(flag) for option in forbidden))
        ):
            raise ValueError(f"static TP does not support runtime.engine_arguments option {arg!r}")


def runtime_topology(runtime: Mapping[str, Any]) -> tuple[int, int, int]:
    """Validate the engine mesh without needing the container's image or model mounts on the submit host."""
    replicas = runtime.get("replicas", RuntimeConfig.replicas)
    tp = runtime.get("tensor_parallel_size", RuntimeConfig.tensor_parallel_size)
    nodes = runtime.get("nodes_per_replica", RuntimeConfig.nodes_per_replica)
    if type(replicas) is not int or replicas < 1:
        raise ValueError(f"runtime.replicas must be a positive integer, got {replicas!r}")
    if type(tp) is not int or tp < 1:
        raise ValueError(f"runtime.tensor_parallel_size must be a positive integer, got {tp!r}")
    if type(nodes) is not int or nodes < 1 or tp % nodes:
        raise ValueError(
            f"runtime.nodes_per_replica={nodes!r} must be a positive integer dividing tensor_parallel_size={tp}"
        )
    weight_updates = runtime.get("weight_updates", RuntimeConfig.weight_updates)
    sleep_level = runtime.get("sleep_level")
    release_staging = runtime.get("release_weight_staging", RuntimeConfig.release_weight_staging)
    if type(weight_updates) is not bool:
        raise ValueError("runtime.weight_updates must be a bool")
    if sleep_level is not None and (type(sleep_level) is not int or sleep_level not in (1, 2) or not weight_updates):
        raise ValueError("runtime.sleep_level must be 1 or 2 and requires runtime.weight_updates")
    if type(release_staging) is not bool:
        raise ValueError("runtime.release_weight_staging must be a bool")
    if release_staging and sleep_level is None:
        raise ValueError("runtime.release_weight_staging requires sleeping weight-updated engines")
    if nodes > 1:
        require_static_tp(runtime.get("engine_arguments", ()))
    return replicas, tp, nodes


def agent_serving_topology(
    runtime: Mapping[str, Any], proxy: Mapping[str, Any], *, weight_updates: bool
) -> tuple[int, int, int]:
    """Return (replicas, total TP, nodes per replica) for the launcher's and controller's agent service."""
    replicas, tp, nodes = runtime_topology(runtime)
    if nodes > 1:
        if runtime.get("weight_updates", RuntimeConfig.weight_updates) is not weight_updates:
            raise ValueError(f"multi-node TP requires runtime.weight_updates={weight_updates} for this agent entry")
        if proxy.get("weight_update_mode", ServingConfig.weight_update_mode) != "session_drain":
            raise ValueError("multi-node TP requires proxy.weight_update_mode='session_drain'")
        if load_family(proxy.get("model_family", DEFAULT_FAMILY)) is SingleTurn:
            raise ValueError("a multi-node agent service cannot use the single-turn family")
    return replicas, tp, nodes


@dataclass(frozen=True)
class ServiceHandle:
    # The proxy as sandboxes reach it, handed to agents for their model calls.
    proxy_url: str
    admin_token_file: str
    model: str
    ready_file: str
    # The proxy's listener on the cluster network, for session management and trajectory hand-over: ``proxy_url``
    # unless ``advertise_url`` names an ingress origin, which they then stay off.
    internal_url: str = ""
    max_num_seqs: int | None = None
    request_timeout: float = 900.0

    def __post_init__(self) -> None:
        if not self.internal_url:
            object.__setattr__(self, "internal_url", self.proxy_url)


@dataclass(frozen=True)
class ServiceReadiness:
    """One launch's readiness record with the connection and its resolved scheduler capacity."""

    launch_id: str
    connection: ServiceHandle
