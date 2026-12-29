# SPDX-License-Identifier: Apache-2.0
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.executor.multiproc_executor import FutureWrapper
from vllm.v1.request import RequestStatus

from vllm_fl.activation import temporary_patches
from vllm_fl.patches.hy4_compact915 import _engine_patches, flush_feedback
from vllm_fl.patches.hy4_compact915_feedback import PipelineFeedback
from vllm_fl.patches.hy4_compact915_scheduler import Compact915Scheduler


class _Request:
    def __init__(self, request_id, computed=4, generated=1):
        self.request_id = request_id
        self.num_prompt_tokens = 4
        self.num_computed_tokens = computed
        self.num_output_tokens = generated
        self.all_token_ids = [5] * 4 + [7] * generated
        self.num_tokens = self.num_tokens_with_spec = len(self.all_token_ids)
        self.num_output_placeholders = self.next_decode_eligible_step = 0
        self.spec_token_ids = []
        self.max_tokens = 128
        self.is_prefill_chunk = computed < self.num_prompt_tokens
        self.has_encoder_inputs = self.use_structured_output = False
        self.prefill_stats = None
        self.status = RequestStatus.RUNNING


def _scheduler(requests):
    scheduler = Compact915Scheduler.__new__(Compact915Scheduler)
    blocks = SimpleNamespace(get_block_ids=lambda **_: ([1],))
    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=lambda _: blocks,
        allocate_slots=lambda *args, **kwargs: blocks,
        new_step_starts=lambda: None,
        get_num_common_prefix_blocks=lambda _: [0],
        get_computed_blocks=lambda _: (blocks, 0),
        empty_kv_cache_blocks=blocks,
    )
    scheduler.kv_cache_config = SimpleNamespace(kv_cache_groups=[0])
    scheduler.encoder_cache_manager = SimpleNamespace(get_freed_mm_hashes=list)
    scheduler.scheduler_config = SimpleNamespace(
        long_prefill_token_threshold=0,
        enable_chunked_prefill=True,
        async_scheduling=True,
    )
    scheduler.max_num_scheduled_tokens = 1024
    scheduler.max_num_running_reqs = 64
    scheduler.max_model_len = 8192
    scheduler.running = list(requests)
    scheduler.requests = {request.request_id: request for request in requests}
    scheduler.prev_step_scheduled_req_ids = set()
    scheduler.finished_req_ids = set()
    scheduler._inflight_prefills = set()
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.waiting = create_request_queue(scheduler.policy)
    scheduler.skipped_waiting = create_request_queue(scheduler.policy)
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler.pp_size = 2
    scheduler.current_step = 0
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.use_pp = True
    scheduler.use_v2_model_runner = False
    scheduler.connector = scheduler.ec_connector = scheduler.lora_config = None
    scheduler.dynamic_sd_lookup = None
    scheduler.num_spec_tokens = scheduler.num_lookahead_tokens = 0
    scheduler.max_num_encoder_input_tokens = 0
    scheduler.defer_block_free = scheduler.enable_return_routed_experts = False
    scheduler.needs_kv_cache_zeroing = scheduler.has_mamba_layers = False
    scheduler.need_mamba_block_aligned_split = scheduler.log_stats = False
    scheduler.is_encoder_decoder = scheduler.use_eagle = False
    scheduler.scheduler_reserve_full_isl = False
    return scheduler


def test_compact915_scheduler_alternates_37_decodes():
    scheduler = _scheduler([_Request(str(i)) for i in range(37)])
    first, second, third, fourth = [scheduler.schedule() for _ in range(4)]
    first_ids, second_ids = (
        set(first.num_scheduled_tokens),
        set(second.num_scheduled_tokens),
    )
    assert (len(first_ids), len(second_ids)) == (19, 18)
    assert first_ids.isdisjoint(second_ids)
    assert set(third.num_scheduled_tokens) == first_ids
    assert set(fourth.num_scheduled_tokens) == second_ids
    assert set(third.scheduled_cached_reqs.all_token_ids) == first_ids
    assert not third.scheduled_cached_reqs.resumed_req_ids


def test_compact915_scheduler_waits_for_preempted_history():
    scheduler = _scheduler([])
    victim = _Request("victim", computed=0)
    victim.status = RequestStatus.PREEMPTED
    victim.num_output_placeholders = 1
    scheduler.requests[victim.request_id] = victim
    scheduler.waiting.add_request(victim)

    assert not scheduler.schedule().num_scheduled_tokens
    assert scheduler.skipped_waiting.peek_request() is victim

    victim.all_token_ids.append(11)
    victim.num_tokens = victim.num_tokens_with_spec = len(victim.all_token_ids)
    victim.num_output_tokens += 1
    victim.num_output_placeholders = 0
    scheduler_output = scheduler.schedule()
    assert scheduler_output.num_scheduled_tokens == {"victim": 6}
    assert scheduler_output.scheduled_cached_reqs.resumed_req_ids == {"victim"}
    assert scheduler_output.scheduled_cached_reqs.all_token_ids["victim"][-1] == 11


class _Executor:
    def __init__(self, vllm_config):
        self.events = []
        self.gate = None
        self.futures_queue = deque()
        self.is_failed = False
        self.rpc_broadcast_mq = object()

    def collective_rpc(
        self,
        method,
        timeout=None,
        args=(),
        kwargs=None,
        non_block=False,
        unique_reply_rank=None,
        kv_output_aggregator=None,
    ):
        self.events.append(method)
        if method in ("execute_model", flush_feedback) and self.gate is not None:
            self.gate[0] = True
            self.gate = None
        gate = [method != "sample_tokens"]
        if not gate[0]:
            self.gate = gate

        def reply():
            assert gate[0], "the sender is blocked awaiting its receive"
            return method

        future = FutureWrapper(self.futures_queue, reply)
        return future if non_block else future.result()

    def shutdown(self):
        self.events.append("shutdown")


class _Config:
    def __init__(self, opt_in):
        self.opt_in = opt_in
        self.parallel_config = SimpleNamespace(pipeline_parallel_size=2)
        self.scheduler_config = SimpleNamespace(
            scheduler_cls=None, async_scheduling=True
        )

    @property
    def max_concurrent_batches(self):
        return 2


def test_compact915_executor_only_flushes_latest_sample_and_shutdown():
    patches = _engine_patches(
        _Config, _Executor, FutureWrapper, Compact915Scheduler, lambda cfg: cfg.opt_in
    )
    with temporary_patches(patches):
        active, inactive = _Config(True), _Config(False)
        executor, other = _Executor(active), _Executor(inactive)
        assert active.max_concurrent_batches == 3
        assert active.scheduler_config.scheduler_cls is Compact915Scheduler
        assert inactive.max_concurrent_batches == 2
        assert inactive.scheduler_config.scheduler_cls is None
        other.collective_rpc("execute_model")
        assert other.events == ["execute_model"]

        first = executor.collective_rpc("sample_tokens", non_block=True)
        executor.collective_rpc("execute_model", non_block=True)
        latest = executor.collective_rpc("sample_tokens", non_block=True)
        assert first.result() == "sample_tokens"
        assert executor.events == ["sample_tokens", "execute_model", "sample_tokens"]
        assert latest.result() == "sample_tokens"
        assert executor.events[-1] is flush_feedback

        executor.collective_rpc("sample_tokens", non_block=True)
        executor.shutdown()
        assert executor.events[-3:] == ["sample_tokens", flush_feedback, "shutdown"]
        assert not executor.futures_queue


def test_compact915_deferred_receive_posts_invalidated_packet_in_fifo_order():
    api = Mock()
    api.stream.side_effect = lambda _: nullcontext()
    torch = Mock()
    torch.empty.side_effect = lambda shape, **_: Mock(shape=shape)
    pp = Mock(world_size=2, is_last_rank=False, last_rank=8)
    owner = SimpleNamespace(
        use_async_scheduling=True,
        broadcast_pp_output=False,
        speculative_config=None,
        device="cpu",
        requests={},
        _is_all_reqs_chunked_prefill=lambda: False,
    )
    feedback = PipelineFeedback(owner, torch, api, pp)
    feedback.deferred.serving = feedback.deferred.matched_once = True

    def set_batch(req_ids):
        owner.requests.update(
            (req_id, SimpleNamespace(output_token_ids=[]))
            for req_id in req_ids
            if req_id not in owner.requests
        )
        owner.input_batch = SimpleNamespace(
            req_ids=req_ids,
            num_reqs=len(req_ids),
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            num_tokens_no_spec=[2] * len(req_ids),
            num_computed_tokens_cpu=[2] * len(req_ids),
            is_token_ids={},
        )
        owner.discard_request_mask = SimpleNamespace(np=[False] * len(req_ids))

    for req_ids in (["b", "a"], ["c"]):
        set_batch(req_ids)
        feedback.wire_ids = tuple(sorted(req_ids))
        feedback.deferred.receive()
    assert [feedback.pending[req_id].index for req_id in ("a", "b")] == [0, 1]
    assert all(state.output_token_ids == [-1] for state in owner.requests.values())
    assert not torch.distributed.broadcast.called

    old, current = feedback.deferred.packets
    feedback.invalidate(
        SimpleNamespace(
            num_scheduled_tokens={"c": 1},
            finished_req_ids={"a"},
            preempted_req_ids={"b"},
            scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
            scheduled_new_reqs=[],
        )
    )
    feedback.deferred.before_consume(["c"])
    assert set(feedback.pending) == {"c"}
    assert [call.args[0] for call in torch.distributed.broadcast.call_args_list] == [
        old.tokens,
        current.tokens,
    ]
    assert not feedback.deferred.packets

    set_batch(["c"])
    feedback.activate(owner, SimpleNamespace(num_scheduled_tokens={"c": 1}))
    assert owner.input_batch.prev_req_id_to_index == {"c": 0}
    assert owner.input_batch.prev_sampled_token_ids is current.tokens
    api.current_stream.return_value.wait_event.assert_called_once_with(current.ready)
    assert not feedback.pending

    set_batch(["latest"])
    feedback.wire_ids = ("latest",)
    feedback.deferred.receive()
    feedback.deferred.seen_decode_sizes.add(1)
    events = []
    torch.distributed.broadcast.side_effect = lambda *a, **kw: events.append("receive")
    api.Stream.return_value.wait_stream.side_effect = lambda _: events.append("fence")

    def forward(_owner, _output):
        events.append("forward")
        return object()

    output = SimpleNamespace(
        num_scheduled_tokens={"next": 1},
        total_num_scheduled_tokens=1,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    feedback.deferred.execute(forward, output)
    # WorkerFL sends activation metadata only after its model runner returns.
    assert events == ["forward", "fence", "receive"]
