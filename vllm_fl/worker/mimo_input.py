# SPDX-License-Identifier: Apache-2.0
"""Graph-external scheduling contracts for the isolated 0.24 MiMo worker."""
import torch


def query_prefix(counts, dst, scan, *, total):
    # Exact host sum verified by the caller. No GPU scalar extraction or zero-stride copy.
    if type(total) is not int or not counts.numel() <= total <= 16384:
        raise ValueError("scheduled token count out of range")
    n = counts.numel()
    if (counts.ndim != 1 or dst.ndim != 1 or not 0 < n < dst.numel()
            or counts.dtype != torch.int32 or dst.dtype != torch.int32
            or counts.device != dst.device or not counts.is_contiguous()
            or not dst.is_contiguous() or (counts.data_ptr() < dst.data_ptr()+dst.numel()*dst.element_size()
            and dst.data_ptr() < counts.data_ptr()+counts.numel()*counts.element_size())):
        raise ValueError("invalid query offset buffers")
    dst[0].zero_()
    out = dst[1:n+1]
    scanned = scan(counts, dim=0, dtype=torch.int32, out=out)
    if scanned.data_ptr() != out.data_ptr():
        raise RuntimeError("cumsum did not return the caller's buffer")
    if dst.numel() > n+1:
        dst[n+1:].fill_(total)


def use_new_inputs(runner, scheduled, n, total, limit, enable):
    # Do not impose any new behavior on speculative, embedding or M-RoPE inputs.
    return (enable and 0 < n <= 64 and n <= total <= limit
            and runner.device.type == "cuda" and not runner.use_async_spec_decode
            and not runner.enable_prompt_embeds and not runner.uses_mrope
            and not runner.uses_xdrope_dim and not scheduled.scheduled_spec_decode_tokens
            and not torch.cuda.is_current_stream_capturing())


def combine_inputs(runner, n, total, starts, offsets, combine, *, staged=False):
    state = getattr(runner, "_mimo_saved_sample", None)
    runner._mimo_saved_sample = None
    prev = runner.input_batch.prev_sampled_token_ids
    mapping = runner.prev_positions.np[:n]
    if prev is None:
        if not staged:
            runner.input_ids.copy_to_gpu(total)
        combine(runner.input_ids.gpu,None,None,starts,offsets[:n])
        return offsets[:n]
    if (prev.ndim != 2 or prev.shape[1] != 1 or prev.device != starts.device or
            prev.dtype not in (torch.int32, torch.int64) or prev.stride(0) <= 0 or
            int(mapping.min()) < -1 or int(mapping.max()) >= prev.shape[0]):
        raise ValueError("unexpected previous-token storage or stale request")
    if not staged and int((mapping >= 0).sum()) < total:
        runner.input_ids.copy_to_gpu(total)
    if state is not None and state[0] is prev:
        _, owner, rows, valid, accepted, rejected = state
        if _stream(prev) != owner:
            raise RuntimeError("mismatched previous sampler stream")
        # Keep CPU scheduling and RNG ownership in the framework. Only the
        # async GPU input restoration uses the unfiltered row map.
        keys = runner.input_batch.req_ids[:n]
        if len(keys) == n and all(int(i) == valid.get(key, -1) for i, key in zip(mapping, keys)):
            dense = torch.tensor([rows.get(key,-1) for key in keys],
                                 dtype=torch.int64,device=prev.device)
            combine(runner.input_ids.gpu, dense, prev, starts, offsets[:n], accepted, rejected)
            return offsets[:n]
    runner.prev_positions.copy_to_gpu(n)
    combine(runner.input_ids.gpu, runner.prev_positions.gpu[:n], prev, starts, offsets[:n])
    return offsets[:n]


def _stream(x):
    if x.device.type == "cpu":
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("sampler handoff during capture")
    return torch.cuda.current_stream(x.device).cuda_stream


def bind_previous_thresholds(runner, n, limits, scheduled):
    # Skip post-preemption recomputes until input and model counts agree.
    b = runner.input_batch
    keys = tuple(b.req_ids[:n])
    if (not 0 < n <= 64 or len(set(keys)) != n or len(keys) != n or
            runner.seq_lens.dtype != torch.int32 or runner.seq_lens.ndim != 1 or
            len(runner.seq_lens)<n or not runner.seq_lens.is_contiguous() or
            len(limits)!=n or len(runner._mimo_adapter)<n+1):
        return None
    seq = runner.optimistic_seq_lens_cpu[:n].numpy()
    prompt = [int(x) for x in b.num_prompt_tokens[:n]]
    if any((int(s)<p)!=(int(s)<int(t)) or p<0 for s,p,t in zip(seq,prompt,limits)):
        return None
    if len(prompt)!=n:
        return None
    valid = {key:i for i,key in enumerate(keys) if int(seq[i])>=prompt[i]}
    return (scheduled,keys,valid,prompt,_stream(runner.seq_lens))


def publish_previous_counts(runner, scheduled, samples, pending, count_fn):
    ref, keys, valid, prompt, stream = pending
    n = len(keys)
    if (scheduled is not ref or keys!=tuple(runner.input_batch.req_ids[:n]) or
            samples.shape!=(n,1) or samples.dtype not in (torch.int32,torch.int64) or
            samples.device!=runner.seq_lens.device or stream!=_stream(samples) or
            runner.speculative_config is not None or not runner.use_async_scheduling):
        return None
    # Installed 0.24 public API, one sampled token per row, zero draft tokens.
    device=samples.device
    sentinel=runner._mimo_adapter[:n+1]
    if isinstance(prompt, torch.Tensor):
        if (prompt.shape != (n,) or prompt.dtype != torch.int32
                or not prompt.is_contiguous() or prompt.device != device):
            raise RuntimeError("invalid resident sample limits")
        limits = prompt
    else:
        limits = torch.tensor(prompt, dtype=torch.int32, device=device)
    accepted,rejected=count_fn(
        torch.ones(n,device=device,dtype=torch.int32), runner.seq_lens[:n], sentinel,
        sentinel[:n], limits)
    return (samples,stream,{key:i for i,key in enumerate(keys)},valid,accepted,rejected)


def last_offsets(runner, starts):
    # Real indices for sampled-token restoration and the final logits gather.
    import flag_gems
    if not hasattr(runner, "_last_offset_one"):
        if 'sub.Tensor' not in flag_gems.all_registered_keys():
            raise RuntimeError("missing FlagGems sub.Tensor")
        runner._last_offset_one = torch.ones(1, device=starts.device, dtype=torch.int32)
    if (starts.dtype != torch.int32 or starts.ndim != 1 or not starts.is_contiguous()
            or not 2 <= starts.numel() <= 65 or not starts.is_cuda
            or starts.device != runner._last_offset_one.device):
        raise ValueError("invalid query offsets")
    x = starts[1:]
    return torch.ops.aten.sub.Tensor(x, runner._last_offset_one)
