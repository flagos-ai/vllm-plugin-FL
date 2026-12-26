# Copyright (c) 2026 BAAI. All rights reserved.

from collections.abc import Mapping


def patch_minicpmo_audio_budget() -> bool:
    """Include audio in vLLM's MiniCPM-O encoder token budget."""
    from vllm.model_executor.models.minicpmo import MiniCPMOProcessingInfo

    # Upstream inherits MiniCPM-V's image/video-only estimate, so audio-only
    # requests receive a zero encoder cache. Preserve a native override (or
    # this patch on repeated registration) when one is already present.
    if "get_mm_max_tokens_per_item" in MiniCPMOProcessingInfo.__dict__:
        return False

    inherited = MiniCPMOProcessingInfo.get_mm_max_tokens_per_item

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        # vLLM 0.36 keeps the chunk sizing API but dropped the aggregate
        # accessor. Read both dimensions from the checkpoint processor.
        get_total = getattr(self, "get_max_audio_tokens", None)
        audio_tokens = (
            get_total()
            if get_total is not None
            else self.get_max_audio_tokens_per_chunk()
            * self.get_max_audio_chunks_with_most_features()
        )
        return {**inherited(self, seq_len, mm_counts), "audio": audio_tokens}

    MiniCPMOProcessingInfo.get_mm_max_tokens_per_item = get_mm_max_tokens_per_item
    return True
