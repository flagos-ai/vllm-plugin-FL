# SPDX-License-Identifier: Apache-2.0
"""Compact immutable row history on a single current stream. Intended for A's normal non-speculative path only."""
import numpy as np
import torch


def validate_host_edits(cap, width, edits, size):
    """One contiguous span per active row. Never read device data on the host."""
    if not 1 <= cap <= 64 or not 1 <= width <= 66560:
        raise ValueError("invalid row capacity")
    seen = set()
    consumed = 0
    for row, start, base, length in edits:
        if (not 0 <= row < cap or row in seen or start < 0 or length <= 0
                or start + length > width or base != consumed):
            raise ValueError("duplicate, overlapping or out-of-range edit")
        seen.add(row)
        consumed += length
    if consumed != size:
        raise ValueError("payload mismatch")

def resolve_rows():
    from types import SimpleNamespace
    from vllm_fl.dispatch import resolve_op
    return SimpleNamespace(
        publish=resolve_op("mimo_publish"),
        gather=resolve_op("mimo_gather"),
        read_tokens=resolve_op("mimo_read_tokens"),
        validate_host_edits=validate_host_edits,
    )


def contiguous_delta(previous, current):
    # Group contiguous changes into one enclosing span. Transmit complete active rows on reuse.
    if previous is None:
        return 0,len(current)
    n=min(len(previous),len(current))
    different=np.flatnonzero(previous[:n]!=current[:n])
    lo=int(different[0]) if len(different) else n
    hi=len(current) if len(current)>n else int(different[-1])+1 if len(different) else n
    return lo,hi


class ResidentRows:
    def __init__(self,cap,widths,device,backend,field_types=None):
        if not 1 <= cap <= 64 or any(not 1 <= w <= 66560 for w in widths):
            raise ValueError("row capacity")
        self.cap=cap
        self.backend=backend
        self.widths=tuple(widths)
        self.device=torch.device(device)
        self.slot={}
        self.rows=[{} for _ in widths]
        self.version=0
        self.owner=self.stream()
        self.types = tuple([np.dtype(np.int32)] * len(widths) if field_types is None
                           else [np.dtype(t) for t in field_types])
        kinds = {np.dtype(np.int32): torch.int32, np.dtype(np.int64): torch.int64,
                 np.dtype(np.float32): torch.float32}
        if len(self.types) != len(widths) or any(t not in kinds for t in self.types):
            raise ValueError("unsupported state field")
        self.values=[torch.empty((cap,w),dtype=kinds[t],device=self.device)
                     for w,t in zip(widths,self.types)]
        self.invalid=False

    def stream(self):
        if self.device.type=='cpu':return 0
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('no mutable CPU staging during graph capture')
        return torch.cuda.current_stream(self.device).cuda_stream

    def publish(self,ids,fields):
        if self.invalid or self.stream()!=self.owner:raise RuntimeError('owner stream or state mismatch')
        if (not 0<len(ids)<=self.cap or len(set(ids))!=len(ids) or len(fields)!=len(self.values)
                or any(len(data)!=len(ids) for data in fields)):raise ValueError('invalid active batch')
        keep={k:self.slot[k] for k in ids if k in self.slot}
        available=iter(sorted(set(range(self.cap))-set(keep.values())))
        for req in ids:
            if req not in keep:keep[req]=next(available)
        fresh=[]; plans=[]
        for i,(width,data) in enumerate(zip(self.widths,fields)):
            edits=[];rows={};parts=[];n=0
            for key,row in zip(ids,data):
                if (row.ndim!=1 or row.dtype!=self.types[i] or len(row)>width
                        or not row.flags.c_contiguous):raise ValueError('incompatible metadata')
                old=self.rows[i].get(key)
                # Preserve signed zero and NaN payloads.
                if row.dtype==np.float32:
                    lo,hi=contiguous_delta(None if old is None else old.view(np.int32),row.view(np.int32))
                else:
                    lo,hi=contiguous_delta(old,row)
                if hi>lo:
                    parts.append(row[lo:hi])
                    edits.append([keep[key],lo,n,hi-lo]);n+=hi-lo
                # Never retain a view into the mutable FL input batch.
                rows[key]=row.copy()
            self.backend.validate_host_edits(self.cap,width,edits,n)
            fresh.append(rows)
            plans.append((edits,parts))
        slots=torch.tensor([keep[k]for k in ids],dtype=torch.int32,device=self.device)
        self.invalid=True
        for buffer,(edits,parts) in zip(self.values,plans):
            if not edits:continue
            info=torch.tensor(edits,dtype=torch.int32,device=self.device)
            payload=torch.from_numpy(np.concatenate(parts)).to(self.device)
            self.backend.publish(buffer,info,payload)
        self.slot,self.rows=keep,fresh
        self.version+=1
        self.invalid=False
        return slots

    def pages(self,ids,groups):
        if len(groups)!=len(self.values):raise ValueError('KV group count')
        for t,w in zip(groups,self.widths):
            if (t.gpu.ndim!=2 or t.gpu.shape[0]<self.cap or t.gpu.shape[1]!=w or t.gpu.device!=self.device or t.gpu.dtype!=torch.int32
                    or not t.gpu.is_contiguous() or tuple(t.np.shape)!=tuple(t.gpu.shape)):
                raise ValueError('invalid live page table')
        slots=self.publish(ids,[g.np[:len(ids)]for g in groups])
        self.invalid=True
        for src,g in zip(self.values,groups):self.backend.gather(src,slots,g.gpu)
        self.invalid=False

    def prompt(self,ids,table,computed,cumulative,dst):
        # Authoritative host prefix is rechecked on every step, including a
        # request ID reused after preemption. No lookahead without a consumer.
        n=len(ids);width,=self.widths
        if (not n or len(computed)!=n or len(cumulative)!=n or cumulative.dtype!=np.int32 or
                computed.dtype!=np.int32 or table.ndim!=2 or table.shape[1]!=width or
                table.shape[0]<n or dst.dtype!=torch.int32 or dst.device!=self.device or
                dst.ndim!=1 or not dst.is_contiguous()):raise ValueError('invalid input')
        cu=np.r_[np.int32(0),cumulative]
        count=np.diff(cu.astype(np.int64))
        stop=computed.astype(np.int64)+count
        if (computed<0).any() or (stop>width).any() or (count<=0).any() or int(cu[-1])>dst.numel():
            raise ValueError('out of bounds')
        # Copy only the live interval from the same CPU input as index_select.
        # An inactive or previously occupied slot is never read beyond that interval.
        slots=self.publish(ids,[[table[i,int(computed[i]):int(end)] for i,end in enumerate(stop)]])
        start=torch.from_numpy(cu).to(self.device)
        prev=torch.zeros(n,dtype=torch.int32,device=self.device)
        self.invalid=True
        self.backend.read_tokens(self.values[0],slots,start,prev,dst)
        self.invalid=False


def maybe_commit(runner, n, opt_in):
    if not opt_in:return False
    batch=runner.input_batch
    groups=batch.block_table.block_tables
    layout=[g.block_table for g in groups]
    if len(layout)!=6 or n>64 or not n:return False
    if not hasattr(runner,'_resident_mimo_blocks'):
        mimo_rows = resolve_rows()
        runner._resident_mimo_blocks=ResidentRows(min(64,runner.max_num_reqs),[t.gpu.shape[1]for t in layout],runner.device,mimo_rows)
    runner._resident_mimo_blocks.pages(batch.req_ids[:n],layout)
    return True


def maybe_prepare(runner, n, cu, opt_in):
    # Replacement of host index_select + upload for all-prompt steps only.
    b=runner.input_batch
    if not opt_in or not 0<n<=64 or runner.enable_prompt_embeds:return False
    hist=b.num_computed_tokens_cpu[:n]
    if hist.dtype!=np.int32 or b.token_ids_cpu.dtype!=np.int32:return False
    # NumPy cumsum(int32, dtype=None) uses an int64 accumulator. Keep the
    # upstream result untouched. Validate the complete range before narrowing
    # only the prompt-reader's private index vector.
    if cu.ndim!=1 or len(cu)!=n or cu.dtype not in (np.int32,np.int64):return False
    if not (0<int(cu[0])<=int(cu[-1])<=min(16384,runner.input_ids.gpu.numel())):return False
    if not np.all(cu[1:]>cu[:-1]):return False
    cu=cu.astype(np.int32,copy=False)
    # Bound every source. Only process scheduled prompt rows plus single-token
    # decode placeholders. The latter still use the original sampler restoration.
    cnt=np.diff(np.r_[np.int64(0),cu])
    if hist.shape!=(n,) or b.token_ids_cpu.ndim!=2 or b.token_ids_cpu.shape[0]<n:return False
    stop=hist.astype(np.int64)+cnt
    limits=np.asarray(b.num_prompt_tokens[:n])
    if (limits.shape!=(n,) or (hist<0).any() or (limits<0).any() or
            (limits>b.token_ids_cpu.shape[1]).any() or (stop>b.token_ids_cpu.shape[1]).any()):return False
    prompt=stop<=limits
    if not prompt.any():return False
    if not np.all(prompt | ((hist>=limits)&(cnt==1))):return False
    if not prompt.all() and b.prev_sampled_token_ids is None:return False
    if not hasattr(runner,'_resident_mimo_prompt'):
        mimo_rows = resolve_rows()
        runner._resident_mimo_prompt=ResidentRows(min(64,runner.max_num_reqs),[b.token_ids_cpu.shape[1]],runner.device,mimo_rows)
    runner._resident_mimo_prompt.prompt(b.req_ids[:n],b.token_ids_cpu,hist,cu,runner.input_ids.gpu)
    return True


def publish_lengths(runner, pending, n, totals):
    """Non-speculative, graph-external. Replace two transfers with resident fields."""
    if pending is None:
        return None
    sched, keys, valid, prompts, owner = pending
    b = runner.input_batch
    history = b.num_computed_tokens_cpu[:n]
    result = runner.num_computed_tokens[:n]
    if (len(keys) != n or tuple(b.req_ids[:n]) != keys or not 0 < n <= 64
            or result.shape != (n,) or not result.is_contiguous()
            or result.dtype != torch.int32 or result.device != runner.seq_lens.device
            or not result.is_cuda or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream(result.device).cuda_stream != owner):
        return None
    if any(a.dtype != np.int32 or a.shape != (n,) or not a.flags.c_contiguous
           for a in (totals, history)):
        return None
    if (np.any(history < 0) or np.any(history > totals) or np.any(totals > 66560)
            or any(t < p for t, p in zip(totals, prompts))):
        return None
    # bind_previous_thresholds already checked that the two predicates agree
    # on current seq_lens. Recomputes with extra history use the old path.
    if not hasattr(runner, '_resident_mimo_lengths'):
        mimo_rows = resolve_rows()
        runner._resident_mimo_lengths = ResidentRows(
            min(64, runner.max_num_reqs), [1, 1], result.device, mimo_rows)
    state = runner._resident_mimo_lengths
    if state.device != result.device or state.owner != owner or state.invalid:
        raise RuntimeError("stale scheduling metadata")
    device_limits = torch.empty_like(result)
    slots = state.publish(keys, [history.reshape(n, 1), totals.reshape(n, 1)])
    # Never fall back after a device write. Consumers see tensors on this stream.
    state.backend.gather(state.values[0], slots, result.view(n, 1))
    state.backend.gather(state.values[1], slots, device_limits.view(n, 1))
    return sched, keys, valid, device_limits, owner
