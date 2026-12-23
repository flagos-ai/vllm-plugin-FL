"""Exercise TorchAda's compiled MUSA operator path."""

import pytest
import torch

from tests.utils.device_utils import get_backend


@pytest.mark.gpu
@pytest.mark.skipif(get_backend() != "musa", reason="Requires the MUSA runtime")
def test_torchada_log_uses_compiled_musa_kernel(monkeypatch, capfd):
    from torchada._cpp_ops import load_cpp_ops

    assert load_cpp_ops() is not None
    monkeypatch.setenv("TORCHADA_DEBUG_CPP_OPS", "1")
    values = torch.tensor([1.0, 2.0, 4.0])
    actual = values.to("musa").log().cpu()
    torch.testing.assert_close(actual, values.log())
    assert "[torchada] log called" in capfd.readouterr().out
