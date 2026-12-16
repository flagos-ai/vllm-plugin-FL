# Copyright (c) 2026 BAAI. All rights reserved.
"""Spec-decode drafter dispatch, KL budget guard, and encoder-timing paths.

``propose_draft_token_ids`` is a wide dispatch chain over the speculative
method; every branch is driven with a recording drafter double so the
argument forwarding, the hidden-state selection math, and the shared
count-copy side effects can be asserted against an independent oracle
(the branch contract restated from the docstring). The Kunlunxin
private-pool budget guard is likewise driven with a synthetic platform
memory probe, and the encoder-timing context manager with a monotonic
clock double.
"""

import gc
from importlib import import_module
from types import MethodType, SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

model_runner_module = import_module("vllm_fl.worker.model_runner")
ModelRunnerFL = model_runner_module.ModelRunnerFL


def _recording_drafter(base_cls, result=None):
    """A recording drafter double SUBCLASSING the real proposer class.

    propose_draft_token_ids guards every branch with isinstance checks
    against the production proposer classes, so the double must be a real
    subclass; the propose machinery itself is replaced by the recorder.
    """

    class _RecordingDrafter(base_cls):
        def propose(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return self.result

    drafter = object.__new__(_RecordingDrafter)
    drafter.calls = []
    drafter.result = result if result is not None else [[7, 8]]
    drafter._last_draft_probs = None  # take_last_draft_probs probe on the base
    return drafter


class _RecordingDrafter:
    """A drafter double that records the propose invocation."""

    def __init__(self, result=None, **extra):
        self.calls = []
        self.result = result if result is not None else [[7, 8]]
        for name, value in extra.items():
            setattr(self, name, value)

    def propose(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def _spec_config(method, **overrides):
    """A SpeculativeConfig-shaped namespace selecting exactly one branch."""
    config = SimpleNamespace(
        method=method,
        uses_draft_model=lambda: False,
        use_ngram_gpu=lambda: False,
        uses_extract_hidden_states=lambda: False,
        use_eagle=lambda: False,
        use_dflash=lambda: False,
        disable_padded_drafter_batch=False,
        num_speculative_tokens=2,
        draft_model_config=None,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def _propose_runner(spec_config, drafter, **overrides):
    """A ModelRunnerFL-shaped namespace for propose_draft_token_ids."""
    runner = SimpleNamespace(
        speculative_config=spec_config,
        drafter=drafter,
        _draft_probs=None,
        _draft_prob_req_ids=None,
        _copy_valid_sampled_token_count=lambda nxt, counts: None,
        input_batch=SimpleNamespace(
            num_tokens_no_spec="nts",
            token_ids_cpu="tokens",
            num_reqs=2,
            prev_sampled_token_ids=None,
            req_ids=["r1", "r2"],
        ),
        token_ids_gpu_tensor="gpu-tokens",
        num_tokens_no_spec_gpu="nts-gpu",
        discard_request_mask=SimpleNamespace(gpu="mask"),
        requests={},
        use_aux_hidden_state_outputs=False,
        use_async_spec_decode=False,
        get_model=lambda: SimpleNamespace(),
        _get_positions=lambda n: f"pos-{n}",
        input_ids=SimpleNamespace(gpu=torch.arange(12)),
        supports_mm_inputs=False,
        device=torch.device("cpu"),
        _gather_mm_embeddings=lambda sched, shift_computed_tokens=0: "mm-embeds",
        # The real bound _copy_valid_sampled_token_count early-returns on a
        # None event, keeping the dispatch tests free of stream machinery.
        valid_sampled_token_count_event=None,
    )
    # Bind the class methods the dispatch chain routes through.
    for name in ("propose_draft_token_ids", "_copy_valid_sampled_token_count"):
        setattr(runner, name, MethodType(getattr(ModelRunnerFL, name), runner))
    for key, value in overrides.items():
        setattr(runner, key, value)
    return runner


def _sched(total=6, num_to_schedule=2, **extra):
    sched = SimpleNamespace(
        total_num_scheduled_tokens=total,
        num_spec_tokens_to_schedule=num_to_schedule,
        num_scheduled_tokens={},
    )
    for key, value in extra.items():
        setattr(sched, key, value)
    return sched


def _common_attn_metadata():
    return SimpleNamespace(common=True)


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# propose_draft_token_ids: method dispatch
# ---------------------------------------------------------------------------


class TestProposeNgram:
    def test_ngram_forwards_batch_state(self, monkeypatch):
        # The real NgramProposer module needs numba; provide a stub with the
        # class the isinstance guard checks before it runs.
        import sys as _sys
        from types import ModuleType

        class _NgramProposerStub:
            pass

        fake = ModuleType("vllm.v1.spec_decode.ngram_proposer")
        fake.NgramProposer = _NgramProposerStub
        monkeypatch.setitem(_sys.modules, "vllm.v1.spec_decode.ngram_proposer", fake)
        drafter = _recording_drafter(_NgramProposerStub)
        runner = _propose_runner(_spec_config("ngram"), drafter)
        result = runner.propose_draft_token_ids(
            _sched(),
            [[1, 2]],
            "sampling",
            "hidden",
            "sample-hidden",
            None,
            None,
            _common_attn_metadata(),
            {"s": 1},
        )
        assert result == drafter.result
        args, kwargs = drafter.calls[0]
        # Positional forwarding: (num_to_schedule, sampled, nts, tokens)
        assert args[0] == 2
        assert args[1] == [[1, 2]]
        assert args[2] == "nts"
        assert args[3] == "tokens"
        assert kwargs == {"slot_mappings": {"s": 1}}
        # Probability cache cleared at entry.
        assert runner._draft_probs is None


class TestProposeCustomClass:
    def test_custom_class_skips_gpu_buffers(self):
        drafter = _RecordingDrafter()
        runner = _propose_runner(_spec_config("custom_class"), drafter)
        result = runner.propose_draft_token_ids(
            _sched(), [[3]], "s", "h", "sh", None, None, _common_attn_metadata(), None
        )
        assert result == drafter.result
        args, kwargs = drafter.calls[0]
        assert args[:3] == ([[3]], "nts", "tokens")
        assert kwargs == {"slot_mappings": None}


class TestProposeNgramGpu:
    def test_ngram_gpu_pipeline(self):
        counts = torch.tensor([2, 1], dtype=torch.int32)
        next_tokens = torch.tensor([5, 6])
        copied = []

        from vllm.v1.spec_decode.ngram_proposer_gpu import NgramProposerGPU

        class _Drafter(NgramProposerGPU):
            def update_token_ids_ngram(self, sampled, batch, *rest):
                self.calls.append(("update", sampled, batch, rest))
                return next_tokens, counts, "valid-ids"

            def propose(self, *args):
                self.calls.append(("propose", args))
                return "drafts", "num-valid"

        drafter = object.__new__(_Drafter)
        drafter.calls = []
        runner = _propose_runner(
            _spec_config("ngram_gpu", use_ngram_gpu=lambda: True), drafter
        )
        runner._copy_valid_sampled_token_count = lambda nxt, cnt: copied.append(
            (nxt, cnt)
        )
        runner._num_valid_draft_tokens_cpu = "cpu-buf"
        runner._num_valid_draft_tokens_copy_stream = "stream"
        runner._num_valid_draft_tokens_event = "event"
        runner._num_valid_draft_tokens = None
        copied_calls = []
        model_runner_module.copy_num_valid_draft_tokens = (
            lambda cpu, stream, event, val, n: copied_calls.append((cpu, val, n))
        )
        result = runner.propose_draft_token_ids(
            _sched(),
            torch.zeros(2, 2),
            "s",
            "h",
            "sh",
            None,
            None,
            _common_attn_metadata(),
            None,
        )
        assert result == "drafts"
        assert runner._num_valid_draft_tokens == "num-valid"
        # The count copy ran with the runner's buffers.
        assert copied_calls == [("cpu-buf", "num-valid", 2)]
        # update_token_ids_ngram received the batch buffers.
        update = drafter.calls[0]
        assert update[2] is runner.input_batch


class TestProposeSuffix:
    def test_suffix_forwards(self):
        from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer

        drafter = _recording_drafter(SuffixDecodingProposer)
        runner = _propose_runner(_spec_config("suffix"), drafter)
        result = runner.propose_draft_token_ids(
            _sched(), [[1]], "s", "h", "sh", None, None, _common_attn_metadata(), "s"
        )
        assert result == drafter.result
        args, kwargs = drafter.calls[0]
        assert args[0] == 2
        assert args[1] is runner.input_batch
        assert args[2] == [[1]]
        assert kwargs == {"slot_mappings": "s"}


class TestProposeMedusa:
    def test_medusa_matching_rows_use_hidden_states(self):
        """sample_hidden_states rows already match sampled ids: used as-is."""
        from vllm.v1.spec_decode.medusa import MedusaProposer

        drafter = _recording_drafter(MedusaProposer)
        runner = _propose_runner(_spec_config("medusa"), drafter)
        # Two sampled requests: two rows match, so hidden states pass as-is.
        hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        runner.propose_draft_token_ids(
            _sched(),
            [[1, 2], [3, 4]],
            "s",
            "h",
            hidden,
            None,
            None,
            _common_attn_metadata(),
            None,
        )
        args, kwargs = drafter.calls[0]
        # target_hidden_states is forwarded as the keyword argument.
        assert torch.equal(kwargs["target_hidden_states"], hidden)

    def test_medusa_indexing_selects_last_draft_row(self, monkeypatch):
        """Mismatched rows index the last draft token per request."""
        from vllm.v1.spec_decode.medusa import MedusaProposer

        drafter = _recording_drafter(MedusaProposer)
        runner = _propose_runner(_spec_config("medusa"), drafter)
        hidden = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        metadata = SimpleNamespace(num_draft_tokens=[2, 1])
        # async_tensor_h2d would need a device runtime; a passthrough keeps
        # the index math observable on CPU.
        monkeypatch.setattr(
            model_runner_module, "async_tensor_h2d", lambda idx, device=None: idx
        )
        runner.propose_draft_token_ids(
            _sched(),
            [[1, 2], [3]],
            "s",
            "h",
            hidden,
            None,
            metadata,
            _common_attn_metadata(),
            None,
        )
        args, kwargs = drafter.calls[0]
        selected = kwargs["target_hidden_states"]
        # Independent oracle: for num_draft [2,1], indices are
        # offset + len(tokens) - 1 -> [0+2-1, 3+1-1] = [1, 3].
        assert torch.equal(selected, hidden[[1, 3]])


class TestProposeExtractHiddenStates:
    def test_missing_aux_states_raise(self):
        from vllm.v1.spec_decode.extract_hidden_states import (
            ExtractHiddenStatesProposer,
        )

        drafter = object.__new__(ExtractHiddenStatesProposer)
        runner = _propose_runner(
            _spec_config(
                "extract_hidden_states", uses_extract_hidden_states=lambda: True
            ),
            drafter,
        )
        runner.use_aux_hidden_state_outputs = False
        with pytest.raises(ValueError, match="aux_hidden_states are required"):
            runner.propose_draft_token_ids(
                _sched(),
                torch.zeros(2),
                "s",
                "h",
                "sh",
                None,
                None,
                _common_attn_metadata(),
                None,
            )

    def test_aux_states_sliced_and_forwarded(self):
        from vllm.v1.spec_decode.extract_hidden_states import (
            ExtractHiddenStatesProposer,
        )

        counts = torch.tensor([1, 1], dtype=torch.int32)
        next_tokens = torch.tensor([9])

        class _Drafter(ExtractHiddenStatesProposer):
            def propose(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return self.result

            def prepare_next_token_ids_padded(self, sampled, requests, batch, mask):
                return next_tokens, counts

        drafter = object.__new__(_Drafter)
        drafter.calls = []
        drafter.result = [[5]]
        runner = _propose_runner(
            _spec_config(
                "extract_hidden_states", uses_extract_hidden_states=lambda: True
            ),
            drafter,
        )
        runner.use_aux_hidden_state_outputs = True
        aux = [torch.arange(8, dtype=torch.float32).reshape(4, 2)]
        copied = []
        runner._copy_valid_sampled_token_count = lambda n, c: copied.append((n, c))
        runner.requests = {"r1": object()}
        result = runner.propose_draft_token_ids(
            _sched(),
            torch.zeros(2),
            "s",
            "h",
            "sh",
            aux,
            None,
            _common_attn_metadata(),
            None,
        )
        assert result == drafter.result
        kwargs = drafter.calls[0][1]
        # The aux states were sliced to the scheduled token count.
        assert torch.equal(kwargs["target_hidden_states"][0], aux[0][:6])
        assert copied == [(next_tokens, counts)]


class TestProposeEagleFamily:
    def _eagle_config(self, **overrides):
        return _spec_config("eagle", use_eagle=lambda: True, **overrides)

    @staticmethod
    def _eagle_drafter(**methods):
        from vllm.v1.spec_decode.eagle import EagleProposer

        class _Drafter(EagleProposer):
            def propose(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return self.result

        # Proposers require (vllm_config, device) constructors; the recorder
        # only needs the recording state, so bypass __init__ entirely.
        drafter = object.__new__(_Drafter)
        drafter.calls = []
        drafter.result = [[1]]
        drafter._last_draft_probs = None  # take_last_draft_probs probe

        def _default_padded(self, sampled, requests, batch, mask):
            return "next-ids", torch.zeros(1, dtype=torch.int32)

        drafter.prepare_next_token_ids_padded = MethodType(
            methods.pop("prepare_next_token_ids_padded", _default_padded), drafter
        )
        for name, fn in methods.items():
            setattr(drafter, name, MethodType(fn, drafter))
        return drafter

    def test_padded_batch_prepare_and_copy(self):
        counts = torch.tensor([2], dtype=torch.int32)
        prep_mask = []

        def _prepare_padded(self, sampled, requests, batch, mask):
            prep_mask.append(mask)
            return "next-ids", counts

        drafter = self._eagle_drafter(prepare_next_token_ids_padded=_prepare_padded)
        runner = _propose_runner(self._eagle_config(), drafter)
        copied = []
        runner._copy_valid_sampled_token_count = lambda n, c: copied.append((n, c))
        runner.propose_draft_token_ids(
            _sched(),
            torch.zeros(2, 3),
            "s",
            "h",
            "sh",
            None,
            None,
            _common_attn_metadata(),
            None,
        )
        assert prep_mask == ["mask"]
        assert copied == [("next-ids", counts)]

    def test_unpadded_batch_prepare_cpu(self):
        cpu_prep = []

        def _prepare_cpu(self, sampled, requests, batch, scheduled):
            cpu_prep.append((sampled, scheduled))
            return "next-ids"

        drafter = self._eagle_drafter(prepare_next_token_ids_cpu=_prepare_cpu)
        runner = _propose_runner(
            self._eagle_config(disable_padded_drafter_batch=True), drafter
        )
        runner.propose_draft_token_ids(
            _sched(num_scheduled_tokens={"r1": 3}),
            [[1, 2]],
            "s",
            "h",
            "sh",
            None,
            None,
            _common_attn_metadata(),
            None,
        )
        assert cpu_prep == [([[1, 2]], {"r1": 3})]

    def test_mtp_hidden_state_override(self):
        """get_mtp_target_hidden_states overrides the fed hidden states."""
        drafter = self._eagle_drafter()
        alt_hidden = torch.full((6, 4), 2.0)
        runner = _propose_runner(self._eagle_config(), drafter)
        runner.get_model = lambda: SimpleNamespace(
            get_mtp_target_hidden_states=lambda: alt_hidden
        )
        runner.propose_draft_token_ids(
            _sched(),
            torch.zeros(2, 3),
            "s",
            "h",
            "sh",
            None,
            None,
            _common_attn_metadata(),
            None,
        )
        # The proposer received the MTP residual instead of raw hidden states.
        assert torch.equal(drafter.calls[0][1]["target_hidden_states"], alt_hidden[:6])

    def test_no_metadata_slices_target_states(self):
        drafter = self._eagle_drafter()
        runner = _propose_runner(self._eagle_config(), drafter)
        hidden = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        runner.propose_draft_token_ids(
            _sched(total=6),
            torch.zeros(2, 3),
            "s",
            hidden,
            "sh",
            None,
            None,
            _common_attn_metadata(),
            None,
        )
        # Without spec metadata the whole scheduled prefix is fed.
        assert torch.equal(drafter.calls[0][1]["target_hidden_states"], hidden[:6])

    def test_aux_outputs_concatenated(self):
        drafter = self._eagle_drafter()
        runner = _propose_runner(self._eagle_config(), drafter)
        runner.use_aux_hidden_state_outputs = True
        aux = [
            torch.arange(12, dtype=torch.float32).reshape(6, 2),
            torch.arange(12, dtype=torch.float32).reshape(6, 2) + 100,
        ]
        runner.propose_draft_token_ids(
            _sched(total=6),
            torch.zeros(2, 3),
            "s",
            "h",
            "sh",
            aux,
            None,
            _common_attn_metadata(),
            None,
        )
        sent = drafter.calls[0][1]["target_hidden_states"]
        # Independent oracle: aux layers concatenated along the last dim.
        assert torch.equal(sent, torch.cat([aux[0][:6], aux[1][:6]], dim=-1))


# ---------------------------------------------------------------------------
# _copy_valid_sampled_token_count / _get_valid_sampled_token_count
# ---------------------------------------------------------------------------


class TestValidSampledTokenCountCopy:
    def _runner(self):
        class _Stream:
            def __init__(self):
                self.waited = []

            def wait_stream(self, other):
                self.waited.append(other)

        class _Event:
            def __init__(self):
                self.records = 0
                self.synchronized = 0

            def record(self):
                self.records += 1

            def synchronize(self):
                self.synchronized += 1

        stream = _Stream()
        event = _Event()
        counts_cpu = torch.zeros(4, dtype=torch.int32)
        runner = SimpleNamespace(
            valid_sampled_token_count_event=event,
            valid_sampled_token_count_copy_stream=stream,
            valid_sampled_token_count_cpu=counts_cpu,
            use_async_spec_decode=False,
            input_batch=SimpleNamespace(prev_sampled_token_ids=None),
        )
        runner._copy_valid_sampled_token_count = MethodType(
            ModelRunnerFL._copy_valid_sampled_token_count, runner
        )
        runner._get_valid_sampled_token_count = MethodType(
            ModelRunnerFL._get_valid_sampled_token_count, runner
        )
        return runner, stream, event, counts_cpu

    def test_none_event_early_returns(self):
        runner = SimpleNamespace(
            valid_sampled_token_count_event=None,
        )
        bound = MethodType(ModelRunnerFL._copy_valid_sampled_token_count, runner)
        # No attribute besides the event is touched; must not raise.
        bound(torch.zeros(1), torch.zeros(1))

    def test_copy_records_event_and_stashes(self, monkeypatch):
        runner, stream, event, counts_cpu = self._runner()
        monkeypatch.setattr(
            model_runner_module,
            "current_platform",
            SimpleNamespace(
                torch_device_fn=SimpleNamespace(
                    current_stream=lambda: "default-stream",
                    stream=lambda s: _NullCtx(),
                )
            ),
        )
        runner.use_async_spec_decode = True
        counts = torch.tensor([3, 1], dtype=torch.int32)
        next_ids = torch.tensor([4, 5])
        runner._copy_valid_sampled_token_count(next_ids, counts)
        # The CPU buffer received the counts.
        assert counts_cpu[:2].tolist() == [3, 1]
        assert event.records == 1
        # Async mode stashes the GPU tensor for _prepare_inputs.
        assert runner.valid_sampled_token_count_gpu is counts
        # prev_sampled_token_ids holds the next ids unsqueezed.
        assert torch.equal(
            runner.input_batch.prev_sampled_token_ids, next_ids.unsqueeze(1)
        )

    def test_get_waits_event_then_reads(self):
        runner, stream, event, counts_cpu = self._runner()
        counts_cpu[:] = torch.tensor([2, 2, 0, 0], dtype=torch.int32)
        runner.input_batch.prev_sampled_token_ids = torch.zeros(2, 1)
        result = runner._get_valid_sampled_token_count()
        assert event.synchronized == 1
        assert result == [2, 2]

    def test_get_without_state_returns_empty(self):
        runner, _, _, _ = self._runner()
        runner.valid_sampled_token_count_event = None
        assert runner._get_valid_sampled_token_count() == []


# ---------------------------------------------------------------------------
# Kunlunxin private-pool budget guard
# ---------------------------------------------------------------------------


class TestKlBudgetGuard:
    def _runner(self):
        runner = SimpleNamespace(
            _kl_budget=0,
            _kl_stop=False,
            _kl_used=0,
            _kl_captured={},
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[1, 2, 4, 8],
                max_cudagraph_capture_size=8,
            ),
        )
        for name in ("_kl_filter_descs", "_kl_note", "_kl_over_budget", "_kl_apply"):
            setattr(runner, name, MethodType(getattr(ModelRunnerFL, name), runner))
        return runner

    def test_budget_derived_from_mem_info(self, monkeypatch):
        runner = self._runner()
        monkeypatch.setattr(
            model_runner_module,
            "current_platform",
            SimpleNamespace(
                torch_device_fn=SimpleNamespace(
                    mem_get_info=lambda: (8 << 30, 32 << 30)
                )
            ),
        )
        descs = ["d1", "d2"]
        assert runner._kl_filter_descs(descs) is descs
        # Independent oracle: min(32 * 0.30, 8 * 0.75) = 6 GiB.
        assert runner._kl_budget == 6 << 30

    def test_stop_flag_empties_descs(self):
        runner = self._runner()
        runner._kl_budget = 1
        runner._kl_stop = True
        assert runner._kl_filter_descs(["d"]) == []

    def test_over_budget_sets_stop(self):
        runner = self._runner()
        runner._kl_used = 10
        runner._kl_budget = 8
        assert runner._kl_over_budget() is True
        assert runner._kl_stop is True

    def test_note_accumulates_usage(self):
        runner = self._runner()
        mode = SimpleNamespace(name="PIECEWISE")
        runner._kl_note(mode, 4, sample=5)
        runner._kl_note(mode, 8, sample=-3)  # clamped to zero
        # Usage accumulates the clamped contributions: 5 + 0.
        assert runner._kl_used == 5
        assert runner._kl_captured[("PIECEWISE", 4)] == 5
        assert runner._kl_captured[("PIECEWISE", 8)] == 0

    def test_apply_trims_partial_sizes(self):
        """Capture sizes beyond captured descriptors are trimmed."""
        runner = self._runner()
        runner._kl_budget = 1
        runner._kl_stop = True
        runner._kl_used = 40 << 30

        class _Desc:
            def __init__(self, tokens):
                self.num_tokens = tokens

        mode = SimpleNamespace(name="PIECEWISE")
        descs = [
            (mode, [_Desc(1), _Desc(2), _Desc(4)]),
        ]
        # Only size 1 captured before the budget ran out.
        runner._kl_captured = {("PIECEWISE", 1): 16}
        runner._kl_apply(descs)
        cc = runner.compilation_config
        assert cc.cudagraph_capture_sizes == [1]
        assert cc.max_cudagraph_capture_size == 1

    def test_apply_noop_when_not_stopped(self):
        runner = self._runner()
        runner._kl_stop = False
        cc_before = list(runner.compilation_config.cudagraph_capture_sizes)
        runner._kl_apply([("m", [SimpleNamespace(num_tokens=1)])])
        assert runner.compilation_config.cudagraph_capture_sizes == cc_before

    def test_apply_keeps_first_size_when_none_captured(self):
        runner = self._runner()
        runner._kl_budget = 1
        runner._kl_stop = True
        runner._kl_used = 1 << 30
        mode = SimpleNamespace(name="FULL")
        descs = [(mode, [SimpleNamespace(num_tokens=s) for s in (2, 4)])]
        runner._kl_apply(descs)
        assert runner.compilation_config.cudagraph_capture_sizes == [2]


# ---------------------------------------------------------------------------
# Eagle3 aux layer extraction
# ---------------------------------------------------------------------------


class TestEagle3AuxLayers:
    def _runner(self, hf_config):
        runner = SimpleNamespace(
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=hf_config)
            )
        )
        runner._get_eagle3_aux_layers_from_config = MethodType(
            ModelRunnerFL._get_eagle3_aux_layers_from_config, runner
        )
        return runner

    def test_no_spec_config_returns_none(self):
        runner = SimpleNamespace(speculative_config=None)
        bound = MethodType(ModelRunnerFL._get_eagle3_aux_layers_from_config, runner)
        assert bound() is None

    def test_no_draft_model_returns_none(self):
        runner = SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=None)
        )
        bound = MethodType(ModelRunnerFL._get_eagle3_aux_layers_from_config, runner)
        assert bound() is None

    def test_direct_layer_ids_win(self):
        runner = self._runner(
            SimpleNamespace(
                eagle_aux_hidden_state_layer_ids=[3, 7, 11],
                dflash_config={"target_layer_ids": [0]},
            )
        )
        assert runner._get_eagle3_aux_layers_from_config() == (3, 7, 11)

    def test_dflash_ids_shifted_by_one(self):
        """DFlash target layer ids gain +1 in Eagle3 semantics."""
        runner = self._runner(
            SimpleNamespace(
                eagle_aux_hidden_state_layer_ids=None,
                dflash_config={"target_layer_ids": [0, 4]},
            )
        )
        assert runner._get_eagle3_aux_layers_from_config() == (1, 5)

    def test_eagle_config_ids(self):
        runner = self._runner(
            SimpleNamespace(
                eagle_aux_hidden_state_layer_ids=None,
                dflash_config=None,
                eagle_config={"eagle_aux_hidden_state_layer_ids": [2, 5]},
            )
        )
        assert runner._get_eagle3_aux_layers_from_config() == (2, 5)

    def test_empty_and_non_list_return_none(self):
        runner = self._runner(
            SimpleNamespace(
                eagle_aux_hidden_state_layer_ids=[],
                dflash_config="not-a-dict",
                eagle_config=None,
            )
        )
        assert runner._get_eagle3_aux_layers_from_config() is None


# ---------------------------------------------------------------------------
# Encoder timing stats
# ---------------------------------------------------------------------------


class TestEncoderTimingStats:
    def _runner(self):
        import threading

        runner = SimpleNamespace(
            _encoder_timing_lock=threading.Lock(),
            encoder_timing_registry={},
        )
        for name in ("get_encoder_timing_stats", "timed_encoder_operation"):
            setattr(runner, name, MethodType(getattr(ModelRunnerFL, name), runner))
        return runner

    def test_timed_operation_accumulates(self, monkeypatch):
        """The context manager accumulates per-request encoder time."""
        runner = self._runner()
        syncs = []
        monkeypatch.setattr(
            model_runner_module.torch.accelerator,
            "synchronize",
            lambda: syncs.append(1),
        )
        counter = {"v": 0.0}

        def fake_perf():
            counter["v"] += 0.5
            return counter["v"]

        monkeypatch.setattr(model_runner_module.time, "perf_counter", fake_perf)
        refs = [("r1", "a"), ("r2", "b"), ("r1", "c")]
        with runner.timed_encoder_operation(True, refs, 0, 2):
            pass
        registry = runner.encoder_timing_registry
        assert set(registry) == {"r1", "r2"}
        # Elapsed 0.5 (one fake tick) split over 2 requests in r1's group.
        assert registry["r1"].num_encoder_calls == 1
        assert registry["r2"].num_encoder_calls == 1
        assert registry["r1"].encoder_forward_secs == pytest.approx(0.25)

    def test_not_timed_yields_plain(self):
        runner = self._runner()
        with runner.timed_encoder_operation(False, [("r1", "x")], 0, 1):
            pass
        assert runner.encoder_timing_registry == {}

    def test_stats_returned_and_cleared(self):
        runner = self._runner()

        class _Stats:
            def __init__(self):
                self.encoder_forward_secs = 1.5
                self.num_encoder_calls = 3

            def to_dict(self):
                return {"forward": 1.5, "calls": 3}

        runner.encoder_timing_registry["r1"] = _Stats()
        stats = runner.get_encoder_timing_stats()
        assert stats == {"r1": {"forward": 1.5, "calls": 3}}
        assert runner.encoder_timing_registry == {}

    def test_empty_registry_returns_empty(self):
        runner = self._runner()
        assert runner.get_encoder_timing_stats() == {}


# ---------------------------------------------------------------------------
# _freeze_gc
# ---------------------------------------------------------------------------


class TestFreezeGc:
    def test_gc_disabled_and_restored(self, monkeypatch):
        """VLLM_ENABLE_CUDAGRAPH_GC unset freezes and disables gc."""
        monkeypatch.delenv("VLLM_ENABLE_CUDAGRAPH_GC", raising=False)
        was_enabled = gc.isenabled()
        try:
            with ModelRunnerFL._freeze_gc():
                # gc disabled while capturing.
                assert not gc.isenabled()
            # Restored to the prior state on exit.
            assert gc.isenabled() == was_enabled
        finally:
            if was_enabled and not gc.isenabled():
                gc.enable()

    def test_explicit_env_keeps_gc_running(self, monkeypatch):
        """VLLM_ENABLE_CUDAGRAPH_GC=1 leaves the collector running."""
        monkeypatch.setenv("VLLM_ENABLE_CUDAGRAPH_GC", "1")
        with ModelRunnerFL._freeze_gc():
            assert gc.isenabled()


# ---------------------------------------------------------------------------
# _to_list pinned-copy path
# ---------------------------------------------------------------------------


class TestToList:
    def test_pinned_copy_records_event(self):
        class _Event:
            def __init__(self):
                self.records = 0
                self.syncs = 0

            def record(self):
                self.records += 1

            def synchronize(self):
                self.syncs += 1

        event = _Event()
        pinned = torch.zeros((4, 1), dtype=torch.int64)
        runner = SimpleNamespace(
            sampled_token_ids_pinned_cpu=pinned,
            transfer_event=event,
        )
        bound = MethodType(ModelRunnerFL._to_list, runner)
        sampled = torch.tensor([[9], [8]], dtype=torch.int64)
        result = bound(sampled)
        assert result == [[9], [8]]
        assert event.records == 1
        assert event.syncs == 1
        assert pinned[:2].tolist() == [[9], [8]]
