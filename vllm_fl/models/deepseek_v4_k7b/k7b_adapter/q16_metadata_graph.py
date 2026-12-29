# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Fixed DeepSeek V4 q16 metadata graph. The complete original builders are captured."""

from contextlib import contextmanager
from dataclasses import fields, is_dataclass

import torch


def q16_model_has_full_entry(model, desc, standard, breakable):
    if type(model) is standard:
        entry = model.concrete_cudagraph_entries.get(desc)
        return entry is not None and entry.cudagraph is not None
    if type(model) is breakable:
        entry = model.entries.get(desc)
        capture = None if entry is None else entry.capture
        return (
            capture is not None
            and capture.num_graphs == 1
            and capture.num_eager_breaks == 0
        )
    return False


def check_rows(runner):
    # Only called in startup probes / first live equality check. These checks
    # may synchronize and must stay out of the measured replay loop.
    expected = torch.arange(17, dtype=runner.query_start_loc.cpu.dtype)
    query_cpu = runner.query_start_loc.cpu[:17]
    if not torch.equal(query_cpu, expected):
        raise ValueError("Q16 metadata requires one genuine token per request")
    actual_query = runner.query_start_loc.gpu[:17].cpu()
    cpu_lens = runner.optimistic_seq_lens_cpu[:16]
    device_lens = runner.seq_lens[:16].cpu()
    positions = runner.positions[:16].cpu()
    if (
        not torch.equal(actual_query, query_cpu)
        or not torch.equal(device_lens, cpu_lens)
        or not torch.equal(positions, cpu_lens.to(positions.dtype) - 1)
    ):
        raise ValueError(
            "Q16 query starts, positions or seq_lens differ from live CPU rows"
        )


def _unique_metadata(layers):
    return list({id(value): value for value in layers.values()}.values())


def _flatten(value, path, tensors, scalars):
    if torch.is_tensor(value):
        tensors[path] = value
    elif is_dataclass(value):
        for field in fields(value):
            _flatten(getattr(value, field.name), path + (field.name,), tensors, scalars)
    elif isinstance(value, dict):
        for key, item in value.items():
            _flatten(item, path + (key,), tensors, scalars)
    elif isinstance(value, list | tuple):
        for idx, item in enumerate(value):
            _flatten(item, path + (idx,), tensors, scalars)
    elif value is None or isinstance(value, int | float | str | bool):
        scalars[path] = value
    elif hasattr(value, "__dict__"):
        for key, item in vars(value).items():
            _flatten(item, path + (key,), tensors, scalars)
    else:
        raise TypeError(f"Cannot compare metadata leaf {path!r}: {type(value)}")


def snapshot(layers):
    tensors, scalars = {}, {}
    keys = {}
    for name, metadata in layers.items():
        first = keys.setdefault(id(metadata), name)
        scalars[(name, "group")] = first
        if first == name:
            _flatten(metadata, (name,), tensors, scalars)
    return {k: v.clone() for k, v in tensors.items()}, scalars


def assert_equivalent(graph_state, native_state):
    saved, scalars = graph_state
    actual, actual_scalars = native_state
    if scalars != actual_scalars or saved.keys() != actual.keys():
        raise ValueError("Metadata structure, layer grouping, or host scalars differ")
    for name, value in saved.items():
        other = actual[name]
        if (
            value.shape != other.shape
            or value.dtype != other.dtype
            or not torch.equal(value, other)
        ):
            raise ValueError(f"Q16 metadata mismatch in {name!r}")
    return len(saved)


def _input_tensors(runner, slots):
    values = [
        runner.query_start_loc.gpu[:17],
        runner.seq_lens[:16],
        runner.positions[:16],
    ]
    for gid in sorted(slots):
        table = runner.input_batch.block_table[gid]
        values.extend((table.get_device_tensor(16), slots[gid]))
    return values


def _storage_key(tensors):
    return tuple((x.data_ptr(), x.shape, x.stride(), x.dtype) for x in tensors)


def native(runner, slots):
    return runner._build_attention_metadata(
        num_tokens=16,
        num_reqs=16,
        max_query_len=1,
        num_tokens_padded=16,
        num_reqs_padded=16,
        slot_mappings=slots,
    )


@contextmanager
def _saved(tensors):
    copies = [t.clone() for t in tensors]
    try:
        yield copies
    finally:
        for dest, src in zip(tensors, copies):
            dest.copy_(src)


class Q16MetadataGraph:
    def __init__(self, runner, slots):
        self.graph = torch.cuda.CUDAGraph()
        self.layout = _storage_key(_input_tensors(runner, slots))
        self.tested_real_batch = False
        # This method is called only by the final startup dummy batch under
        # vLLM graph_capture(), on its dedicated nondefault CUDA stream. The
        # model wrapper starts its own separate capture AFTER this method.
        native(runner, slots)
        with torch.cuda.graph(
            self.graph,
            stream=torch.cuda.current_stream(),
            capture_error_mode="thread_local",
        ):
            self.layers, draft = native(runner, slots)
        assert draft is None
        self.max_len_fields = [
            m for m in _unique_metadata(self.layers) if hasattr(m, "max_seq_len")
        ]

    def replay(self, runner):
        self.graph.replay()
        maximum = int(runner.optimistic_seq_lens_cpu.numpy()[:16].max())
        for field in self.max_len_fields:
            field.max_seq_len = maximum
        return self.layers, None

    def compatible(self, runner, slots):
        return self.layout == _storage_key(_input_tensors(runner, slots))

    def check(self, runner, slots, return_layers=False):
        # Graph first on a changed input. Save its values BEFORE running the
        # native oracle. Restore all inputs, as native builders may clamp a
        # shared block table in place. Compare the visible input mutations too.
        check_rows(runner)
        inputs = _input_tensors(runner, slots)
        with _saved(inputs):
            result = snapshot(self.replay(runner)[0])
            after = [t.clone() for t in inputs]
        layers, draft = native(runner, slots)
        assert draft is None
        count = assert_equivalent(result, snapshot(layers))
        if any(
            not torch.equal(expected, actual) for expected, actual in zip(after, inputs)
        ):
            raise ValueError("Q16 metadata graph changed a source tensor differently")
        return (count, layers) if return_layers else count

    def check_startup(self, runner, slots):
        inputs = _input_tensors(runner, slots)
        cpu_lens = runner.optimistic_seq_lens_cpu[:16]
        # Positions and physical block ids are synthetic here. The metadata
        # computation dereferences the tables, but does not read model KV.
        # No forward uses the synthetic metadata or block ids.
        with _saved(inputs + [cpu_lens]):
            for turn in (0, 1):
                lengths = [
                    1,
                    3,
                    4,
                    5,
                    63,
                    64,
                    65,
                    127,
                    128,
                    129,
                    255,
                    256,
                    257,
                    511,
                    1023,
                    1024,
                ]
                lengths = [
                    min(runner.max_model_len, lengths[(i + turn * 7) % 16] + turn)
                    for i in range(16)
                ]
                cpu_lens.copy_(torch.tensor(lengths, dtype=cpu_lens.dtype))
                inputs[1].copy_(cpu_lens)
                inputs[2].copy_(cpu_lens - 1)
                for group in range((len(inputs) - 3) // 2):
                    table, mapping = inputs[3 + 2 * group : 5 + 2 * group]
                    numbers = torch.arange(table.numel(), device=table.device).reshape(
                        table.shape
                    )
                    table.copy_((numbers * 17 + 31 * turn + group) % 139)
                    ids = torch.arange(16, device=table.device) + 41 * turn
                    mapping.copy_(torch.where(ids.remainder(7) == 0, -1, ids + group))
                count = self.check(runner, slots)
        return count
