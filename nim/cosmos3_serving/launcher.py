# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
import shlex
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Self

from .commands import (
    Command,
    DynamoFrontendCommand,
    DynamoWorkerStartupCommand,
    GeneratorCommand,
    VllmStartupCommand,
)
from .configs import GeneratorConfig, ReasonerConfig
from .plugins.reasoner import ReasonerEndpointPlugin

logger = logging.getLogger(__name__)


class _ProcessExited(RuntimeError):
    def __init__(self, command: Command, returncode: int):
        self.returncode = returncode
        super().__init__(f"Exited with status {returncode}: {shlex.join(command.executable)}")


@dataclass
class Sidecar:
    """A background service, or a one-time command that must finish successfully."""

    command: Command
    before_main: bool = False
    wait_for_completion: bool = False


@dataclass
class Launcher:
    """A supervised main command with ordered background or one-time sidecars."""

    main: Command
    sidecars: list[Sidecar] = field(default_factory=list)

    def add_sidecar(
        self, command: Command, *, before_main: bool = False, wait_for_completion: bool = False
    ) -> Self:
        """Supervise ``command`` with the main command, after any sidecars added before; returns this launcher.

        Sidecars start after the main command unless ``before_main``. With
        ``wait_for_completion``, a sidecar is a one-time command that must exit
        successfully before the next command starts.
        """
        self.sidecars.append(Sidecar(command, before_main, wait_for_completion))
        return self

    def format_plan(self) -> str:
        """Render launch order as readable shell commands with lifecycle labels."""
        blocks = []
        for index, (phase, command, wait) in enumerate(self._steps(), start=1):
            role = "main" if phase == "main" else f"{phase.replace('_', ' ')} sidecar"
            behavior = "wait for successful completion" if wait else "supervised background"
            blocks.append(f"# {index}. {role} — {behavior}\n{command!r}" + ("" if wait else " &"))
        return "\n\n".join(blocks)

    def launch(self, poll_interval_secs: float = 1.0) -> None:
        """Start in plan order, waiting for one-time sidecars before continuing."""
        logger.info("Launch plan:\n%s", self.format_plan())
        background = []
        try:
            for phase, command, wait in self._steps():
                command.launch()
                if wait:
                    logger.info(
                        "Waiting for %s sidecar to finish: %s",
                        phase,
                        shlex.join(command.executable),
                    )
                    while True:
                        # A service may fail while this sidecar is still running.
                        self._check_background(background)
                        if (code := command.poll()) is not None:
                            if code != 0:
                                raise _ProcessExited(command, code)
                            logger.info(
                                "Sidecar completed successfully: %s",
                                shlex.join(command.executable),
                            )
                            break
                        time.sleep(poll_interval_secs)
                else:
                    background.append(command)
        except BaseException:
            self.terminate()
            raise

    def run(self, poll_interval_secs: float = 1.0) -> int:
        """Launch and supervise services; return the first service exit or sidecar failure.

        Successful one-time sidecars are excluded from ongoing supervision.
        A background service exit stops the whole launcher, even during startup.
        SIGTERM stops the launcher and its processes.
        """
        previous_handler = signal.signal(
            signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum)
        )
        try:
            self.launch(poll_interval_secs=poll_interval_secs)
            background = [command for _, command, wait in self._steps() if not wait]
            while True:
                self._check_background(background)
                time.sleep(poll_interval_secs)
        except _ProcessExited as exc:
            logger.log(logging.ERROR if exc.returncode else logging.INFO, "%s", exc)
            return exc.returncode
        finally:
            self.terminate()
            signal.signal(signal.SIGTERM, previous_handler)

    def terminate(self) -> None:
        """Terminate in reverse launch order; commands that are not running are skipped."""
        for _, command, _ in reversed(self._steps()):
            command.terminate()

    def _steps(self) -> list[tuple[str, Command, bool]]:
        return [
            *(
                ("before_main", sidecar.command, sidecar.wait_for_completion)
                for sidecar in self.sidecars
                if sidecar.before_main
            ),
            ("main", self.main, False),
            *(
                ("after_main", sidecar.command, sidecar.wait_for_completion)
                for sidecar in self.sidecars
                if not sidecar.before_main
            ),
        ]

    @staticmethod
    def _check_background(commands: list[Command]) -> None:
        for command in commands:
            if (code := command.poll()) is not None:
                raise _ProcessExited(command, code)


def build_launcher(
    config: ReasonerConfig | GeneratorConfig,
    *,
    frontend_host: str = "0.0.0.0",
    frontend_port: int | None = None,
    generator_api: bool = True,
    reasoner_endpoint_plugin: str = ReasonerEndpointPlugin.name,
) -> Launcher:
    """The serving processes for ``config``, with the HTTP frontend on the API port by default.

    For the Reasoner, the frontend is `vllm serve` or, in Dynamo mode, the Dynamo
    frontend; override its address to put a proxy in front. For the Generator, the
    Triton runtime is the main process and the HTTP API a sidecar. Extend the
    result with ``add_sidecar`` before running. Set ``generator_api=False`` when
    adding an API sidecar that installs the shared Generator routes itself.
    """
    if isinstance(config, GeneratorConfig):
        launcher = Launcher(GeneratorCommand.from_config(config))
        if generator_api:
            launcher.add_sidecar(GeneratorCommand.from_config(config, GeneratorCommand.API))
        return launcher
    port = config.server.http_api_port if frontend_port is None else frontend_port
    if config.dynamo.worker:
        frontend = DynamoFrontendCommand.from_config(config, host=frontend_host, port=port)
        return Launcher(DynamoWorkerStartupCommand.from_config(config)).add_sidecar(
            frontend, before_main=True
        )
    return Launcher(VllmStartupCommand.from_config(
        config, host=frontend_host, port=port, endpoint_plugin=reasoner_endpoint_plugin
    ))
