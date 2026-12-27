# Copyright (c) 2026 BAAI. All rights reserved.
"""Exercise EVAS grammar row routing on CPU."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.structured_output import (
    _apply_grammar_bitmask_lpu,
)


def test_grammar_rows_follow_request_order_and_skip_trimmed_logits():
    worker = SimpleNamespace(mask_stride=2)
    batch = SimpleNamespace(
        req_ids=["a", "b", "c"], cu_num_logits=torch.tensor([0, 1, 2, 4])
    )
    logits = torch.zeros((4, 3))
    masks = np.array([[1], [4], [2], [0]], dtype=np.int32)
    _apply_grammar_bitmask_lpu(worker, logits, batch, ["c", "a"], masks)
    assert torch.isfinite(logits).tolist() == [
        [False, True, False],
        [True, True, True],
        [True, False, False],
        [False, False, True],
    ]
    assert torch.isneginf(logits[~torch.isfinite(logits)]).all()
    with pytest.raises(AssertionError):
        _apply_grammar_bitmask_lpu(worker, logits, batch, ["a"], masks)
