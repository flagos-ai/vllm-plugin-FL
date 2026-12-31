"""T-Head PPU worker helpers."""

from __future__ import annotations

from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

#: Requested headroom, in GiB, kept out of the KV-cache budget for graph capture.
DEFAULT_HEADROOM_GB = 4.0
#: Upper bound as a fraction of one card, so small cards are not starved.
DEVICE_BUDGET_FRACTION = 0.3


def cudagraph_memory_headroom(vllm_config) -> int:
    """Bytes to reserve from the KV-cache budget for graph capture.

    The T-Head V2 runner skips ``profile_cudagraph_memory`` because the
    temporary capture faults on PPU (#883), so the KV cache would otherwise
    take the whole ``gpu_memory_utilization`` budget and leave no room for the
    later graph capture (#751). Reserve a fixed headroom capped by a fraction
    of the device memory until the profiling capture is safe to re-enable.
    """
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if getattr(compilation_config, "cudagraph_mode", CUDAGraphMode.NONE) == (
        CUDAGraphMode.NONE
    ):
        return 0

    requested = int(DEFAULT_HEADROOM_GB * 1024**3)
    device_budget_cap = int(
        current_platform.get_device_total_memory() * DEVICE_BUDGET_FRACTION
    )
    headroom = min(requested, device_budget_cap)
    logger.info(
        "T-Head: reserving %.1f GiB of the KV cache budget for graph capture "
        "(requested %.1f GiB, device budget cap %.1f GiB).",
        headroom / 1024**3,
        requested / 1024**3,
        device_budget_cap / 1024**3,
    )
    return headroom
