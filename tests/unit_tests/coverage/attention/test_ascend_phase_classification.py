# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the Ascend attention phase classification helpers.

``vllm_fl/dispatch/backends/vendor/ascend/impl/attention.py``'s phase
machinery — ``classify_ascend_attention_state``,
``get_ascend_v2_attention_state``, ``pad_ascend_v2_decode_metadata``,
``get_ascend_dummy_attention_state`` and the
``using_paged_attention`` routing predicate — is pure logic over plain
lists/tensors. The module is loaded via ``spec_from_file_location``
under a stubbed vllm graph (its NPU kernel imports are never reached):

* the five-state classification matrix (no-cache prefill, decode,
  MTP spec-decode, non-MTP spec→chunked-prefill restoration,
  chunked vs cached prefill);
* V2's device-exact classification with padded zero-query rows (they
  must not flip a uniform decode into cached prefill) and clamped
  computed-token bounds;
* decode-metadata padding: one safe query per padded row with the
  trailing-empty-requests contract and its ValueError;
* dummy-state selection incl. the warmup mixed-batch rejection;
* the paged-attention routing policy (spec-decode disabled, fallback
  head size, cudagraph mode gate, pa_shape_list membership and its
  TypeError for non-integer lists).
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Generic, TypeVar

import pytest
import torch

# The module under test hard-requires torch_npu at import time (its
# availability gate raises ImportError). The helpers tested are pure
# logic, but they only load where the Ascend stack exists — the ascend
# CI containers. Everywhere else the file skips cleanly.
pytest.importorskip("torch_npu")

_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the stub install and restore exactly."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


class _Common:
    """Minimal CommonAttentionMetadata stand-in with the fields used."""

    def __init__(self, num_reqs, num_actual_tokens, query_start_loc_cpu):
        self.num_reqs = num_reqs
        self.num_actual_tokens = num_actual_tokens
        self.query_start_loc_cpu = query_start_loc_cpu

    def unpadded(self, num_actual_tokens, num_actual_reqs):
        return SimpleNamespace(
            num_reqs=num_actual_reqs,
            num_actual_tokens=num_actual_tokens,
            query_start_loc_cpu=self.query_start_loc_cpu[: num_actual_reqs + 1],
        )


@pytest.fixture(scope="module")
def ascend():
    """Load the real ascend attention module under a stubbed vllm graph."""
    modules = {}

    class _CUDAGraphMode:
        FULL = "full"
        FULL_DECODE_ONLY = "full_decode_only"
        PIECEWISE = "piecewise"

    _leaf(
        modules,
        "vllm.config",
        VllmConfig=type("VllmConfig", (), {}),
        CUDAGraphMode=_CUDAGraphMode,
        get_current_vllm_config=lambda: None,
        get_current_vllm_config_or_none=lambda: None,
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )
    _leaf(
        modules,
        "vllm.v1.attention.backends.utils",
        CommonAttentionMetadata=_Common,
    )

    class _AttentionMetadataBuilder(Generic[TypeVar("_T")]):
        pass

    backend_mod = _leaf(modules, "vllm.v1.attention.backend")
    backend_mod.AttentionBackend = type("AttentionBackend", (), {})
    backend_mod.AttentionImpl = Generic
    backend_mod.AttentionLayer = type("AttentionLayer", (), {})
    backend_mod.AttentionType = SimpleNamespace(
        DECODER="decoder",
        ENCODER="encoder",
        ENCODER_ONLY="encoder_only",
        ENCODER_DECODER="encoder_decoder",
    )
    backend_mod.AttentionMetadataBuilder = _AttentionMetadataBuilder
    backend_mod.AttentionCGSupport = type("AttentionCGSupport", (), {})
    backend_mod.CommonAttentionMetadata = _Common
    registry = _leaf(modules, "vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = SimpleNamespace(
        CUSTOM="CUSTOM", FLASH_ATTN="FLASH_ATTN"
    )
    registry.register_backend = lambda *a, **k: lambda cls: cls
    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())
    _leaf(modules, "vllm.utils.math_utils", cdiv=lambda a, b: -(-a // b))
    _leaf(
        modules,
        "vllm.utils.torch_utils",
        get_dtype_size=lambda d: torch.empty((), dtype=d).element_size(),
    )
    _leaf(
        modules,
        "vllm.forward_context",
        get_forward_context=lambda: SimpleNamespace(
            static_graph_context=SimpleNamespace(cudagraph_mode=_CUDAGraphMode.FULL)
        ),
        is_forward_context_available=lambda: False,
        set_forward_context=lambda *a, **k: None,
    )
    _leaf(modules, "vllm.v1.kv_cache_layout", KVCacheLayout=SimpleNamespace())
    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        AttentionSpec=type("AttentionSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
    )

    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        import importlib.util

        source = (
            Path(__file__).resolve().parents[4]
            / "vllm_fl/dispatch/backends/vendor/ascend/impl/attention.py"
        )
        # Pre-register the package __init__ as empty: attention.py's
        # relative `.attention_mask` import resolves through the package,
        # whose real body would re-import `.attention` mid-execution (the
        # class is not defined yet). An empty package breaks that cycle.
        pkg_name = "vllm_fl.dispatch.backends.vendor.ascend.impl"
        if pkg_name not in saved:
            pkg = ModuleType(pkg_name)
            pkg.__path__ = [str(source.parent)]
            sys.modules[pkg_name] = pkg

        fq = "vllm_fl.dispatch.backends.vendor.ascend.impl.attention"
        spec = importlib.util.spec_from_file_location(fq, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[fq] = module
        # The package __init__ (pulled by the relative .attention_mask import)
        # imports .attention under this same name; registering it first keeps
        # that a re-entrant hit on the same in-progress module.
        try:
            spec.loader.exec_module(module)
            return module
        finally:
            pass  # module stays registered for the tests' lifetime
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

        # Defuse cross-file leak chains: pop every spec-less vllm/vllm_fl
        # entry (a fabricated ModuleType stub never carries __spec__), so
        # the import system reloads the real site-packages modules for
        # later files. Entries with a __spec__ are real and stay.
        for name in [
            n for n in list(sys.modules) if n.split(".")[0] in ("vllm", "vllm_fl")
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is None:
                sys.modules.pop(name, None)


class TestClassifyAscendAttentionState:
    """The five-state phase matrix."""

    def classify(self, ascend, computed, scheduled, valid, chunked=True, spec=None):
        return ascend.classify_ascend_attention_state(
            computed, scheduled, valid, chunked, spec
        ).name

    def test_all_no_computed_is_prefill_no_cache(self, ascend):
        got = self.classify(ascend, [0, 0], [5, 3], [5, 3])
        assert got == "PrefillNoCache"

    def test_uniform_single_token_decode(self, ascend):
        got = self.classify(ascend, [4, 2], [1, 1], [1, 1], spec=None)
        assert got == "DecodeOnly"

    def test_mtp_single_token_is_spec_decoding(self, ascend):
        got = self.classify(ascend, [4, 2], [1, 1], [1, 1], spec="mtp")
        assert got == "SpecDecoding"

    def test_non_mtp_valid_one_token_restored_to_chunked(self, ascend):
        """rc1's stored/common phase for non-MTP spec is ChunkedPrefill."""
        got = self.classify(ascend, [4], [3], [1], spec="eagle")
        assert got == "ChunkedPrefill"

    def test_mtp_valid_one_token_is_spec_decoding(self, ascend):
        got = self.classify(ascend, [4], [3], [1], spec="mtp")
        assert got == "SpecDecoding"

    def test_chunked_prefill_enabled(self, ascend):
        got = self.classify(ascend, [4], [3], [3], chunked=True)
        assert got == "ChunkedPrefill"

    def test_chunked_disabled_is_prefill_cache_hit(self, ascend):
        got = self.classify(ascend, [4], [3], [3], chunked=False)
        assert got == "PrefillCacheHit"


class TestGetAscendV2AttentionState:
    """V2's device-exact classification incl. padded zero-query rows."""

    def _common(self, qsl):
        return _Common(
            num_reqs=len(qsl) - 1,
            num_actual_tokens=int(qsl[-1]),
            query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int64),
        )

    def test_uniform_decode(self, ascend):
        common = self._common([0, 1, 1, 1])
        seq_lens = torch.tensor([9, 5, 7, 0], dtype=torch.int64)
        state = ascend.get_ascend_v2_attention_state(
            common, seq_lens, enable_chunked_prefill=True, speculative_method=None
        )
        assert state.name == "DecodeOnly"

    def test_padded_zero_query_rows_ignored(self, ascend):
        """A trailing zero-query row must not flip decode into prefill."""
        common = self._common([0, 1, 1, 0])  # 3 reqs, last padded
        # seq_lens for [active, active, padded] = computed+1 each.
        seq_lens = torch.tensor([9, 5, 0], dtype=torch.int64)
        state = ascend.get_ascend_v2_attention_state(
            common, seq_lens, enable_chunked_prefill=True, speculative_method=None
        )
        assert state.name == "DecodeOnly"

    def test_computed_clamped_at_zero(self, ascend):
        """seq_len < query_len (async update lag) clamps to 0 → no-cache."""
        common = self._common([0, 4])
        seq_lens = torch.tensor([2], dtype=torch.int64)  # behind by 2
        state = ascend.get_ascend_v2_attention_state(
            common, seq_lens, enable_chunked_prefill=True, speculative_method=None
        )
        # computed = clamp(2-4)=0 → all zero → PrefillNoCache
        assert state.name == "PrefillNoCache"


class TestPadAscendV2DecodeMetadata:
    """Decode-metadata padding for fixed-size graphs."""

    def test_no_padding_needed(self, ascend):
        common = _Common(2, 2, torch.tensor([0, 1, 2]))
        qsl = torch.tensor([0, 1, 2])
        seq = torch.tensor([7, 8])
        got_qsl, got_seq = ascend.pad_ascend_v2_decode_metadata(common, qsl, seq)
        assert got_qsl is qsl
        assert got_seq is seq

    def test_pads_one_query_per_row(self, ascend):
        common = _Common(3, 2, None)  # 3 reqs, only 2 tokens scheduled
        qsl = torch.tensor([0, 1, 2, 2])
        seq = torch.tensor([9, 5, 7])
        got_qsl, got_seq = ascend.pad_ascend_v2_decode_metadata(common, qsl, seq)
        assert got_qsl.tolist() == [0, 1, 2, 3]
        assert got_seq.tolist() == [9, 5, 1]

    def test_non_trailing_empties_rejected(self, ascend):
        common = _Common(3, 2, None)
        qsl = torch.tensor([0, 1, 0, 2])  # gap in the middle
        seq = torch.tensor([9, 5, 7])
        with pytest.raises(ValueError, match="trailing empty requests"):
            ascend.pad_ascend_v2_decode_metadata(common, qsl, seq)

    def test_mixed_lengths_rejected(self, ascend):
        common = _Common(3, 3, None)
        qsl = torch.tensor([0, 2, 3, 3])  # first row has 2 queries
        seq = torch.tensor([9, 5, 7])
        with pytest.raises(ValueError, match="trailing empty requests"):
            ascend.pad_ascend_v2_decode_metadata(common, qsl, seq)


class TestGetAscendDummyAttentionState:
    """Dummy phases for capture/warmup."""

    def test_default_is_decode_only(self, ascend):
        assert ascend.get_ascend_dummy_attention_state().name == "DecodeOnly"

    def test_mtp_with_mla_is_spec_decoding(self, ascend):
        got = ascend.get_ascend_dummy_attention_state(
            speculative_method="mtp", use_mla=True
        )
        assert got.name == "SpecDecoding"

    def test_mtp_without_mla_is_chunked_prefill(self, ascend):
        got = ascend.get_ascend_dummy_attention_state(
            speculative_method="mtp", use_mla=False
        )
        assert got.name == "ChunkedPrefill"

    def test_mixed_batch_rejected(self, ascend):
        with pytest.raises(NotImplementedError, match="create_mixed_batch"):
            ascend.get_ascend_dummy_attention_state(create_mixed_batch=True)


class TestUsingPagedAttention:
    """The PA routing predicate."""

    def _config(self, spec=None, mode="full_decode_only", pa_shapes=(512, 1024)):
        return SimpleNamespace(
            speculative_config=spec,
            compilation_config=SimpleNamespace(cudagraph_mode=mode),
            additional_config={"pa_shape_list": list(pa_shapes)},
        )

    def test_speculative_disables_pa(self, ascend):
        assert ascend.using_paged_attention(512, self._config(spec="mtp")) is False

    def test_fallback_head_size_forces_pa(self, ascend):
        cfg = self._config(mode="full")  # mode gate would fail
        assert ascend.using_paged_attention(1, cfg, head_size=576) is True

    def test_cudagraph_mode_gate(self, ascend):
        cfg = self._config(mode="full")
        assert ascend.using_paged_attention(512, cfg) is False

    def test_shape_list_membership(self, ascend):
        cfg = self._config()
        assert ascend.using_paged_attention(512, cfg) is True
        assert ascend.using_paged_attention(2048, cfg) is False

    @pytest.mark.parametrize("bad", [None, ["512"], [True], "512"])
    def test_non_integer_shape_list_rejected(self, ascend, bad):
        cfg = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode="full_decode_only"),
            additional_config={"pa_shape_list": bad},
        )
        with pytest.raises(TypeError, match="pa_shape_list must contain integers"):
            ascend.using_paged_attention(512, cfg)

    def test_missing_additional_config(self, ascend):
        cfg = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode="full_decode_only"),
            additional_config=None,
        )
        assert ascend.using_paged_attention(512, cfg) is False
