# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 BAAI.
"""HY4 V1 PP2 sampled-token feedback across scheduler microbatches."""

from collections import deque
from dataclasses import dataclass, replace
from functools import wraps


@dataclass(eq=False)
class SampleBatch:
    tokens: object
    ready: object = None
    host_tokens: object = None
    host_ready: object = None


@dataclass
class SampleRow:
    batch: SampleBatch
    index: int
    state: object
    position: int


def repair_cached_history(owner, output, pending):
    """V1 rejoins take [-num_output_tokens:] even when the scheduler still owes a token.

    Extend the host snapshot by its uncommitted placeholder, so that taking its
    tail cannot copy a prompt token into the output history. The actual input
    for that position is supplied from the worker's saved device row.
    """
    cached = output.scheduled_cached_reqs
    histories = None
    for i, req_id in enumerate(cached.req_ids):
        known = cached.all_token_ids.get(req_id)
        if known is None:
            continue
        state = owner.requests[req_id]
        end = state.num_prompt_tokens + cached.num_output_tokens[i]
        if end <= len(known):
            continue
        row = pending.get(req_id)
        if (
            end != len(known) + 1
            or row is None
            or row.state is not state
            or row.position != end - 1
        ):
            raise RuntimeError(f"unaccounted async output history for {req_id}")
        if histories is None:
            histories = dict(cached.all_token_ids)
        histories[req_id] = [*known, -1]
    if histories is None:
        return output
    return replace(
        output, scheduled_cached_reqs=replace(cached, all_token_ids=histories)
    )


class PipelineFeedback:
    def __init__(self, owner, torch, device_api, pp):
        if (
            pp.world_size != 2
            or not owner.use_async_scheduling
            or owner.broadcast_pp_output
            or owner.speculative_config is not None
        ):
            raise ValueError(
                "HY4 PP feedback requires async FL V1 PP2, internal sampling and no drafter"
            )
        self.torch = torch
        self.device_api = device_api
        self.pp = pp
        self.group = pp.make_sibling_device_group(group_desc="hy4_pp_sampled")
        self.stream = device_api.Stream(device=owner.device)
        # Slots are owned by outstanding requests. A quota, empty scheduler step
        # or pre-emption can leave a row waiting longer than pp_size iterations.
        self.pending = {}
        self.sent_batch = None
        self.wire_ids = ()
        self.deferred = DeferredFeedback(owner, self)

    def invalidate(self, output):
        self.wire_ids = tuple(output.num_scheduled_tokens)
        for req_id in output.finished_req_ids:
            self.pending.pop(req_id, None)
        for req_id in output.preempted_req_ids or ():
            self.pending.pop(req_id, None)
        for req_id in output.scheduled_cached_reqs.resumed_req_ids:
            self.pending.pop(req_id, None)
        for request in output.scheduled_new_reqs:
            self.pending.pop(request.req_id, None)

    def _wire_order(self, batch):
        # Scheduler order is shared even if the persistent batch gets reordered.
        if len(self.wire_ids) != batch.num_reqs:
            raise RuntimeError("scheduler and runner disagree on PP batch size")
        return [(batch.req_id_to_index[req_id], req_id) for req_id in self.wire_ids]

    def _store_rows(self, owner, sample_batch, wire_order, sending):
        batch = owner.input_batch
        for wire_row, (local_row, req_id) in enumerate(wire_order):
            if owner.discard_request_mask.np[local_row]:
                continue
            if req_id in self.pending:
                raise RuntimeError(
                    f"sample overwritten before consumption for {req_id}"
                )
            state = owner.requests[req_id]
            position = int(batch.num_tokens_no_spec[local_row])
            self.pending[req_id] = SampleRow(
                sample_batch, local_row if sending else wire_row, state, position
            )
            if not sending:
                # Commit the host-side placeholder before the batch can change.
                state.output_token_ids.append(-1)
                batch.is_token_ids[local_row, position] = True
                batch.num_tokens_no_spec[local_row] = position + 1

    def _empty_packet(self, owner):
        return SampleBatch(
            self.torch.empty(
                (owner.input_batch.num_reqs, 1),
                dtype=self.torch.int32,
                device=owner.device,
            )
        )

    def _broadcast(self, tokens):
        self.torch.distributed.broadcast(
            tokens, src=self.pp.last_rank, group=self.group
        )

    def _receive(self, packet):
        self._broadcast(packet.tokens)
        packet.ready = self.device_api.Event()
        packet.ready.record(self.stream)

    def transfer(self, owner, sampled=None):
        batch = owner.input_batch
        if owner._is_all_reqs_chunked_prefill():
            return
        sending = self.pp.is_last_rank
        if sending != (sampled is not None):
            raise RuntimeError("unexpected PP sample transfer direction")
        count = batch.num_reqs
        wire_order = self._wire_order(batch)
        main = self.device_api.current_stream(owner.device)
        with self.device_api.stream(self.stream):
            if sending:
                if sampled.shape != (count, 1):
                    raise RuntimeError(f"unexpected sample shape {sampled.shape}")
                self.stream.wait_stream(main)
                payload = sampled.to(dtype=self.torch.int32).contiguous()
                if any(i != row for i, (row, _) in enumerate(wire_order)):
                    indices = self.torch.tensor(
                        [i for i, _ in wire_order],
                        dtype=self.torch.int64,
                        pin_memory=owner.pin_memory,
                    ).to(owner.device, non_blocking=True)
                    payload = payload.index_select(0, indices)
                # The original sample was allocated on main. It may be read on
                # the side stream even when conversion/reordering creates a copy.
                sampled.record_stream(self.stream)
                self._broadcast(payload)
                packet = SampleBatch(sampled)
                self.sent_batch = packet
            else:
                packet = self._empty_packet(owner)
                self._receive(packet)
        self._store_rows(owner, packet, wire_order, sending)

    def activate(self, owner, output):
        batch = owner.input_batch
        batch.prev_req_id_to_index = {}
        batch.prev_sampled_token_ids = None
        # Native last-rank history references only the most recent microbatch.
        # Restore the matching per-request history below if a processor uses it.
        batch.sampled_token_ids_cpu = None
        batch.async_copy_ready_event = None
        groups = {}
        for local_row, req_id in enumerate(batch.req_ids):
            saved = self.pending.get(req_id)
            if saved is None:
                continue
            state = owner.requests[req_id]
            if saved.state is not state:
                raise RuntimeError(f"sample generation mismatch for {req_id}")
            start = int(batch.num_computed_tokens_cpu[local_row])
            if start != saved.position or output.num_scheduled_tokens[req_id] != 1:
                raise RuntimeError(
                    f"unexpected sample position for {req_id}: {start}, expected {saved.position}"
                )
            del self.pending[req_id]
            groups.setdefault(saved.batch, []).append((req_id, local_row, saved))

        if not groups:
            return
        main = self.device_api.current_stream(owner.device)
        offset = 0
        samples = []
        for source, rows in groups.items():
            if not self.pp.is_last_rank:
                if source.ready is None:
                    raise RuntimeError("sampled-token receive was not posted")
                main.wait_event(source.ready)
                source.tokens.record_stream(main)
            samples.append(source.tokens)
            for req_id, local_row, saved in rows:
                batch.prev_req_id_to_index[req_id] = offset + saved.index
            offset += source.tokens.shape[0]
            if self.pp.is_last_rank and batch.sampling_metadata.output_token_ids:
                self.restore_host_tokens(batch, source, rows)
        batch.prev_sampled_token_ids = (
            samples[0] if len(samples) == 1 else self.torch.cat(samples)
        )

    @staticmethod
    def restore_host_tokens(batch, source, rows):
        # Async V1's sampler may need host history for penalties or bad words.
        waiting = []
        for _, local_row, saved in rows:
            history = batch.sampling_metadata.output_token_ids[local_row]
            index = saved.position - saved.state.num_prompt_tokens
            if history[index] == -1:
                waiting.append((history, index, saved.index))
        if waiting:
            source.host_ready.synchronize()
            values = source.host_tokens.tolist()
            for history, index, sample_index in waiting:
                history[index] = values[sample_index][0]


class DeferredFeedback:
    def __init__(self, owner, feedback):
        self.owner = owner
        self.feedback = feedback
        self.serving = False
        self.matched_once = False
        self.packets = deque()
        self.seen_decode_sizes = set()

    def receive(self):
        f = self.feedback
        owner = self.owner
        if owner._is_all_reqs_chunked_prefill():
            return
        if not self.serving or not self.matched_once:
            f.transfer(owner)
            self.prime()
            return

        # Capture T's layout and update the host placeholder now, before FL can
        # remove/reorder the persistent rows. The physical packet outlives them.
        wire_order = f._wire_order(owner.input_batch)
        with f.device_api.stream(f.stream):
            packet = f._empty_packet(owner)
        self.packets.append(packet)
        f._store_rows(owner, packet, wire_order, sending=False)

    def prime(self):
        # Finish the first real matching collective at both ends before any
        # skew. new_group() alone need not initialize the MCCL communicator.
        if self.serving and not self.matched_once:
            self.feedback.stream.synchronize()
            self.matched_once = True

    def post(self, after_forward=False):
        if not self.packets:
            return
        f = self.feedback
        main = f.device_api.current_stream(self.owner.device)
        with f.device_api.stream(f.stream):
            if after_forward:
                f.stream.wait_stream(main)
            while self.packets:
                f._receive(self.packets[0])
                self.packets.popleft()

    def drain(self):
        self.post()
        self.feedback.stream.synchronize()

    def before_consume(self, request_ids):
        # Even a direct/early consume must initiate all matching earlier
        # broadcasts before the main-stream event wait.
        if self.packets:
            unposted = set(self.packets)
            for req_id in request_ids:
                row = self.feedback.pending.get(req_id)
                if row is not None and row.batch in unposted:
                    self.post()
                    break

    def execute(self, original, output, *args, **kwargs):
        count = len(output.num_scheduled_tokens)
        uniform_decode = (
            count > 0
            and output.total_num_scheduled_tokens == count
            and not output.scheduled_new_reqs
            and not output.scheduled_cached_reqs.resumed_req_ids
        )
        # Empty steps have no sample RPC. Prefills, replay, and the first use
        # of a decode shape can enter cold kernels or device-sync paths.
        if not uniform_decode or count not in self.seen_decode_sizes:
            self.post()
        result = original(self.owner, output, *args, **kwargs)
        if uniform_decode and self.serving:
            self.seen_decode_sizes.add(count)
        # This is inside WorkerFL.execute_model, before the synchronous
        # activation metadata handoff to PP1. Posting from sample_tokens(T+1)
        # instead can form a host rendezvous cycle with a blocked sender(T).
        self.post(after_forward=True)
        return result


def flush_feedback(worker):
    """Drain both stages before a caller synchronously waits for a sample."""
    runner = getattr(worker, "model_runner", None)
    feedback = getattr(runner, "_compact915_feedback", None)
    if feedback is not None:
        feedback.deferred.drain()


def feedback_patches(
    model_runner_cls, worker_cls, enabled, torch, device_api, get_pp_group
):
    """Build the worker-side hooks as one atomic patch registry transaction."""
    from vllm_fl.activation import PendingPatch

    def patch(owner, replacement, expected_params=()):
        name = replacement.__name__
        return PendingPatch(
            target=f"{owner.__module__}.{owner.__qualname__}.{name}",
            owner=owner,
            attr=name,
            replacement=replacement,
            fingerprint="hy4-compact915-pp-v024",
            pristine=getattr(owner, name),
            expected_params=expected_params,
        )

    initialize = model_runner_cls.__init__
    update = model_runner_cls._update_states
    prepare = model_runner_cls._prepare_inputs
    execute = model_runner_cls.execute_model
    sample = model_runner_cls.sample_tokens
    broadcast = model_runner_cls._pp_broadcast_prev_sampled_token_ids
    receive = model_runner_cls._pp_receive_prev_sampled_token_ids_to_input_batch
    close = model_runner_cls.shutdown
    warmup = worker_cls.compile_or_warm_up_model

    @wraps(initialize)
    def init_with_feedback(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        if enabled(self.vllm_config):
            self._compact915_feedback = PipelineFeedback(
                self, torch, device_api, get_pp_group()
            )

    @wraps(update)
    def update_with_feedback(self, scheduler_output):
        feedback = getattr(self, "_compact915_feedback", None)
        if feedback is not None:
            feedback.invalidate(scheduler_output)
            scheduler_output = repair_cached_history(
                self, scheduler_output, feedback.pending
            )
        return update(self, scheduler_output)

    @wraps(prepare)
    def prepare_with_feedback(self, scheduler_output, num_scheduled_tokens):
        feedback = getattr(self, "_compact915_feedback", None)
        if feedback is not None:
            feedback.deferred.before_consume(scheduler_output.num_scheduled_tokens)
            feedback.activate(self, scheduler_output)
        return prepare(self, scheduler_output, num_scheduled_tokens)

    @wraps(execute)
    def execute_with_feedback(self, scheduler_output, *args, **kwargs):
        feedback = getattr(self, "_compact915_feedback", None)
        if feedback is None or feedback.pp.is_last_rank:
            return execute(self, scheduler_output, *args, **kwargs)
        return feedback.deferred.execute(execute, scheduler_output, *args, **kwargs)

    @wraps(sample)
    def sample_with_feedback(self, *args, **kwargs):
        result = sample(self, *args, **kwargs)
        feedback = getattr(self, "_compact915_feedback", None)
        if feedback is not None and feedback.sent_batch is not None:
            feedback.sent_batch.host_tokens = result.sampled_token_ids_cpu
            feedback.sent_batch.host_ready = result.async_copy_ready_event
            feedback.sent_batch = None
        return result

    @wraps(broadcast)
    def broadcast_with_feedback(self, sampled_token_ids):
        feedback = getattr(self, "_compact915_feedback", None)
        if feedback is None:
            return broadcast(self, sampled_token_ids)
        feedback.transfer(self, sampled_token_ids)
        if (
            not feedback.deferred.matched_once
            and not self._is_all_reqs_chunked_prefill()
        ):
            feedback.deferred.prime()

    @wraps(receive)
    def receive_with_feedback(self):
        feedback = getattr(self, "_compact915_feedback", None)
        if feedback is None:
            return receive(self)
        feedback.deferred.receive()

    @wraps(warmup)
    def warmup_with_feedback(self, *args, **kwargs):
        feedback = getattr(self.model_runner, "_compact915_feedback", None)
        if feedback is None:
            return warmup(self, *args, **kwargs)
        deferred = feedback.deferred
        deferred.drain()
        deferred.serving = deferred.matched_once = False
        deferred.seen_decode_sizes.clear()
        result = warmup(self, *args, **kwargs)
        deferred.serving = self.profiler_config.profiler is None
        return result

    @wraps(close)
    def close_with_feedback(self):
        feedback = getattr(self, "_compact915_feedback", None)
        try:
            if feedback is not None:
                del self._compact915_feedback
                feedback.deferred.drain()
                feedback.pending.clear()
                feedback.torch.distributed.destroy_process_group(feedback.group)
        finally:
            close(self)

    return (
        patch(model_runner_cls, init_with_feedback, ("self", "vllm_config")),
        patch(model_runner_cls, update_with_feedback, ("self", "scheduler_output")),
        patch(model_runner_cls, prepare_with_feedback, ("self", "scheduler_output")),
        patch(model_runner_cls, execute_with_feedback, ("self", "scheduler_output")),
        patch(model_runner_cls, sample_with_feedback, ("self", "grammar_output")),
        patch(model_runner_cls, broadcast_with_feedback, ("self", "sampled_token_ids")),
        patch(model_runner_cls, receive_with_feedback, ("self",)),
        patch(model_runner_cls, close_with_feedback, ("self",)),
        patch(worker_cls, warmup_with_feedback, ("self",)),
    )
