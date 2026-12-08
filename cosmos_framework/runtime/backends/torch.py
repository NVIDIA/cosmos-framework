"""The existing MoT compiler process settings, applied by runtime startup."""

import torch


def configure_torch_compiler() -> None:
    # Torch optimization settings
    torch._dynamo.config.cache_size_limit = 512
    torch._dynamo.config.accumulated_cache_size_limit = 4096
