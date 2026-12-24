# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
from types import SimpleNamespace

import pytest
import torch

NAMES = (
    "q",
    "k",
    "g",
    "beta",
    "A",
    "Aqk",
    "scale",
    "cu_seqlens",
    "chunk_indices",
    "T",
    "H",
    "K",
    "BT",
    "BC",
    "BK",
    "IS_VARLEN",
)


class TensorMetadata:
    is_cuda = True
    device = "cuda:0"

    def __init__(self, shape, dtype):
        self.shape, self.dtype = shape, dtype

    def is_contiguous(self):
        return True


def cfg(tp=8, model="glm5_next_text"):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model, hidden_size=4096)
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=1
        ),
    )


def inputs(t=4000):
    return dict(
        q=TensorMetadata((1, t, 8, 128), torch.bfloat16),
        k=TensorMetadata((1, t, 8, 128), torch.bfloat16),
        g=TensorMetadata((1, t, 8, 128), torch.float32),
        beta=TensorMetadata((1, t, 8), torch.float32),
        A=TensorMetadata((1, t, 8, 64), torch.float32),
        Aqk=TensorMetadata((1, t, 8, 64), torch.float32),
        scale=0.1,
        cu_seqlens=object(),
        chunk_indices=object(),
        T=t,
        H=8,
        K=128,
        BT=64,
        BC=16,
        BK=128,
    )


@pytest.fixture
def state(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax import kernel_tuning as kt

    calls = []

    class Raw:
        arg_names = list(NAMES)
        device_caches = {}
        fail = False

        def __getitem__(self, grid):
            def run(*args, **kwargs):
                calls.append(("fixed", grid, args, kwargs))
                if self.fail:
                    raise RuntimeError("kernel execution failed")
                return "fixed"

            return run

    raw = Raw()

    class Original:
        fn = raw

        def __getitem__(self, grid):
            def run(*args, **kwargs):
                calls.append(("native", grid, args, kwargs))
                return "native"

            return run

    original = Original()
    module = SimpleNamespace(
        chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra=original
    )
    choice = dict(min_rows=1536, max_rows=4096, num_warps=8, num_stages=1)
    monkeypatch.setattr(kt, "JITFunction", Raw)
    monkeypatch.setattr(
        kt,
        "torch",
        SimpleNamespace(
            Tensor=TensorMetadata,
            bfloat16=torch.bfloat16,
            float32=torch.float32,
            cuda=SimpleNamespace(get_device_name=lambda: "MetaX C550"),
        ),
    )
    monkeypatch.setattr(
        kt, "importlib", SimpleNamespace(import_module=lambda _: module)
    )
    monkeypatch.setattr(
        kt,
        "get_effective_config",
        lambda: {"kernel_launch_configs": {"kda_intra": choice}},
    )
    return kt, module, original, raw, choice, calls


def test_scope_and_idempotence(state):
    kt, module, original, raw, choice, calls = state
    assert not kt.configure_kda_intra(cfg(tp=4))
    assert not kt.configure_kda_intra(cfg(model="other"))
    assert module.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra is original
    assert kt.configure_kda_intra(cfg())
    selected = module.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra
    assert kt.configure_kda_intra(cfg())
    assert module.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra is selected
    assert selected[(63, 4, 8)](**inputs()) == "fixed"
    assert calls[-1][3]["num_warps"] == 8 and calls[-1][3]["num_stages"] == 1
    assert calls[-1][3]["IS_VARLEN"] is True


@pytest.mark.parametrize("rows", [1, 1024, 1535, 4097])
def test_unsupported_rows_keep_native(state, rows):
    kt, module, original, raw, choice, calls = state
    kt.configure_kda_intra(cfg())
    assert (
        module.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra[(1, 4, 8)](
            **inputs(rows)
        )
        == "native"
    )


def test_dtype_shape_and_explicit_options_keep_native(state):
    kt, module, original, raw, choice, calls = state
    kt.configure_kda_intra(cfg())
    selected = module.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra
    for change in [dict(H=16), dict(BK=256), dict(num_warps=4), dict(IS_VARLEN=False)]:
        assert selected[(63, 4, 8)](**(inputs() | change)) == "native"
    bad = inputs()
    bad["q"].dtype = torch.float32
    assert selected[(63, 4, 8)](**bad) == "native"


def test_launch_error_is_not_retried(state):
    kt, module, original, raw, choice, calls = state
    kt.configure_kda_intra(cfg())
    raw.fail = True
    with pytest.raises(RuntimeError, match="kernel execution failed"):
        module.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra[(63, 4, 8)](
            **inputs()
        )
    assert len(calls) == 1 and calls[0][0] == "fixed"


def test_abi_cache_and_reconfiguration_are_rejected_before_mutation(state):
    kt, module, original, raw, choice, calls = state
    raw.arg_names = list(NAMES[:-1])
    with pytest.raises(RuntimeError, match="contract is incompatible"):
        kt.configure_kda_intra(cfg())
    assert module.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra is original
    raw.arg_names = list(NAMES)
    raw.device_caches = {0: object()}
    with pytest.raises(RuntimeError, match="before the first launch"):
        kt.configure_kda_intra(cfg())
    raw.device_caches = {}
    kt.configure_kda_intra(cfg())
    choice["num_warps"] = 4
    with pytest.raises(RuntimeError, match="before the first launch"):
        kt.configure_kda_intra(cfg())
