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

"""Internal Sentry error reporting for ``scripts.train``.

This module is excluded from the public cosmos-framework release (see
``packages/cosmos-framework-release/mapping_config.toml``): it carries the
internal Cosmos DSN and reports to it by default.
"""

from __future__ import annotations

import json
import os
import re
import socket
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from sentry_sdk import Scope

    from cosmos_framework.configs.base.config import Config

DEFAULT_SENTRY_DSN = "https://cef5b3dddea81e0ca974211ad7b459b1@o4508326935068672.ingest.us.sentry.io/4511830944907264"
CLOSE_TIMEOUT_SECONDS = 2.0
# Failing ranks claim report slots through the job's c10d store, so a failure that hits
# every rank of a large job sends one event instead of world_size events.
DEFAULT_MAX_FAILURE_REPORTS = 1
_REPORT_SLOT_KEY = "imaginaire/sentry/failure_reports"
_REPORT_SLOT_TIMEOUT = timedelta(seconds=5)

_URL_QUERY_RE = re.compile(r"(\b[a-z][a-z0-9+.-]*://[^\s?#'\"]+)\?[^\s#'\"]*", re.IGNORECASE)
_USER_PATH_RE = re.compile(r"/(users|home)/[^/\s'\"]+")
_TRAINING_SCOPE: ContextVar[Scope | None] = ContextVar("sentry_training_scope", default=None)


def set_training_metadata(config: Config) -> None:
    """Enrich only this training session without initializing CUDA or changing other clients."""
    scope = _TRAINING_SCOPE.get()
    if scope is None:
        return
    try:
        import torch

        recipe = getattr(getattr(config, "data_setting", None), "recipe_name", None) or getattr(
            config.dataloader_train, "recipe_name", None
        )
        for name, value in {
            "experiment": config.job.name,
            "recipe": recipe,
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda or "none",
        }.items():
            if isinstance(value, str) and value:
                scope.set_tag(name, value)
        if torch.cuda.is_initialized():
            scope.set_tag("gpu_model", torch.cuda.get_device_name())
    except Exception:
        log.debug("Could not collect Sentry training metadata", rank0_only=False)


def scrub_text(text: str) -> str:
    """Drop URL query strings (presigned signatures, tokens) and user names in paths."""
    return _USER_PATH_RE.sub(r"/\1/<user>", _URL_QUERY_RE.sub(r"\1?<redacted>", text))


def _scrub_event(event: dict[str, Any], hint: dict[str, Any]) -> dict[str, Any]:
    for exception in (event.get("exception") or {}).get("values") or []:
        if isinstance(exception.get("value"), str):
            exception["value"] = scrub_text(exception["value"])
        for frame in (exception.get("stacktrace") or {}).get("frames") or []:
            for key in ("abs_path", "filename"):
                if isinstance(frame.get(key), str):
                    frame[key] = scrub_text(frame[key])
    logentry = event.get("logentry")
    if isinstance(logentry, dict):
        for key in ("message", "formatted"):
            if isinstance(logentry.get(key), str):
                logentry[key] = scrub_text(logentry[key])
    return event


def _claim_report_slot(max_reports: int) -> bool:
    """Return whether this rank is among the first ``max_reports`` failing ranks of the job."""
    try:
        import torch.distributed as dist
        from torch.distributed.distributed_c10d import _get_default_store
    except ImportError:
        return True
    if not (dist.is_available() and dist.is_initialized()):
        return True
    try:
        store = _get_default_store()
        previous_timeout = store.timeout
        store.set_timeout(_REPORT_SLOT_TIMEOUT)
        try:
            return store.add(_REPORT_SLOT_KEY, 1) <= max_reports
        finally:
            store.set_timeout(previous_timeout)
    except Exception:
        # Without the store (e.g. its host rank already exited), only rank 0 reports.
        return dist.get_rank() == 0


@contextmanager
def sentry_training_session() -> Iterator[None]:
    """Report the first training failures of a job without replacing exceptions or other SDK clients."""
    dsn = os.environ.get("SENTRY_DSN", DEFAULT_SENTRY_DSN)
    if not dsn:
        yield
        return

    try:
        import sentry_sdk
    except ModuleNotFoundError as error:
        if error.name != "sentry_sdk":
            raise
        sentry_sdk = None
    # Yield outside the except blocks so setup errors never become a training exception's __context__.
    if sentry_sdk is None:
        yield
        return

    from sentry_sdk.scope import use_isolation_scope, use_scope
    from sentry_sdk.utils import event_from_exception

    try:
        traces_sample_rate = float(os.environ.get("SENTRY_TRACES_SAMPLE_RATE", "0"))
        max_reports = int(os.environ.get("SENTRY_MAX_FAILURE_REPORTS", DEFAULT_MAX_FAILURE_REPORTS))
        client = sentry_sdk.Client(
            dsn=dsn,
            default_integrations=False,
            auto_enabling_integrations=False,
            traces_sample_rate=traces_sample_rate,
            environment=os.environ.get("SENTRY_ENVIRONMENT", "training"),
            # An explicit empty release keeps the SDK from running `git rev-parse` on every rank.
            release=os.environ.get("SENTRY_RELEASE", ""),
            send_default_pii=False,
            send_client_reports=False,
            include_local_variables=False,
            include_source_context=False,
            max_breadcrumbs=0,
            before_send=_scrub_event,
        )
    except Exception as error:
        log.warning(f"Sentry reporting disabled: invalid configuration ({error!r})", rank0_only=False)
        client = None
    if client is None:
        yield
        return

    tags = {
        "cluster": os.environ.get("SLURM_CLUSTER_NAME", "unknown"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME", "unknown"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION", "unknown"),
        "rank": os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")),
        "local_rank": os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")),
        "world_size": os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
        "hostname": socket.gethostname(),
        "pid": str(os.getpid()),
        "validation_run": os.environ.get("SENTRY_TEST_RUN_ID", ""),
        "fault_case": os.environ.get("SENTRY_TEST_CASE", "training"),
    }
    try:
        git_sha = Path("git_commit.txt").read_text(encoding="utf-8").strip()
        if git_sha:
            tags["git_sha"] = git_sha
    except (OSError, UnicodeError):
        pass
    # Error reporting uses a private scope so code running under training that calls the
    # top-level sentry_sdk API keeps reaching its own client. Tracing (opt-in, for validation)
    # needs the client on the active scopes so spans and events join the i4.training trace.
    scope = sentry_sdk.Scope(client=client)
    for name, value in tags.items():
        scope.set_tag(name, value)
    event_id: str | None = None
    trace_id: str | None = None
    tracing = traces_sample_rate > 0
    scope_token = _TRAINING_SCOPE.set(scope)
    try:
        with ExitStack() as stack:
            if tracing:
                stack.enter_context(use_isolation_scope(scope))
                stack.enter_context(use_scope(sentry_sdk.Scope()))
                trace_id = stack.enter_context(sentry_sdk.start_transaction(name="i4.training", op="training")).trace_id
            try:
                yield
            except Exception as error:
                if _claim_report_slot(max_reports):
                    if tracing:
                        event_id = sentry_sdk.capture_exception(error)
                    else:
                        event, hint = event_from_exception(error, client_options=client.options)
                        event_id = client.capture_event(event, hint=hint, scope=scope)
                raise
    finally:
        _TRAINING_SCOPE.reset(scope_token)
        try:
            client.close(timeout=CLOSE_TIMEOUT_SECONDS)
        except Exception:
            log.warning("Sentry transport cleanup failed; preserving the training outcome", rank0_only=False)
        if event_id is not None or trace_id is not None:
            log.info(
                "SENTRY_TRAINING_RESULT "
                + json.dumps({"event_id": event_id, "trace_id": trace_id, **tags}, sort_keys=True),
                rank0_only=False,
            )
