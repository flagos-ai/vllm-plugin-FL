# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Align prefill opportunities for the two V4.1 expert replicas."""

from vllm.platforms import current_platform
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .config import uses_node_experts


class DeepseekV41AsyncScheduler(AsyncScheduler):
    """Keep the native asynchronous lifecycle, including speculative placeholders."""

    def __init__(self, vllm_config, *args, **kwargs):
        if not (
            getattr(current_platform, "vendor_name", None) == "metax"
            and vllm_config.scheduler_config.async_scheduling
            and uses_node_experts(vllm_config)
        ):
            raise ValueError(
                "The V4.1 replica scheduler requires asynchronous MetaX DP2/TP8"
            )
        super().__init__(vllm_config, *args, **kwargs)
        if not hasattr(self, "prefill_capacity_bound"):
            raise RuntimeError("The scheduler lacks native prefill capacity tracking")

    def schedule(self, throttle_prefills: bool = False):
        # Both DP cores derive throttle_prefills from the same wave step. A
        # backlog on just one core must not let it resume a chunk early. A
        # prefill-only batch still runs immediately, including after idle.
        if (
            throttle_prefills
            and self.scheduler_config.prefill_schedule_interval == 3
            and self.prefill_capacity_bound
            and any(not req.is_prefill_chunk for req in self.running)
        ):
            # The native scheduler only refreshes its capacity flag on a
            # release step. Preserve its last observation on deferred steps.
            self.prefill_capacity_bound = False
            try:
                return super().schedule(throttle_prefills=True)
            finally:
                self.prefill_capacity_bound = True
        return super().schedule(throttle_prefills=throttle_prefills)
