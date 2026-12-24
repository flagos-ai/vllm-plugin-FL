"""Order FlagGems replay tuning after pending work on the caller stream."""

import logging
from functools import wraps

import torch

logger = logging.getLogger(__name__)


def patch_flaggems_autotune():
    try:
        from flag_gems.utils.libentry import LibTuner
    except ImportError:
        logger.debug("FlagGems LibTuner unavailable, skipping replay guard")
        return False

    original = getattr(LibTuner, "_bench", None)
    if original is None or getattr(original, "_fl_stream_guard", False):
        return False

    @wraps(original)
    def ordered_bench(self, *args, **kwargs):
        protocol = getattr(self, "benchmark_protocol", None)
        if getattr(protocol, "implementation", None) in (
            "triton_hip_graph_replay_v1",
            "triton_cuda_graph_replay_v1",
        ):
            # Triton warms up on a new stream before its first synchronization.
            torch.cuda.current_stream().synchronize()
        return original(self, *args, **kwargs)

    ordered_bench._fl_stream_guard = True
    LibTuner._bench = ordered_bench
    logger.info("Enabled stream ordering for FlagGems replay autotuning")
    return True
