# SPDX-License-Identifier: Apache-2.0
"""Scope the C550 QKV group to one worker thread and one compile invocation."""
from functools import wraps
import threading, contextlib
lock = threading.RLock()

def signature(g):
    if len(g) != 5:
        return False
    if any((len(x.group[1]) != 2 or x.group[1][1] != 1 or x.is_reduction() or x.is_template() for x in g)):
        return False
    if len({str(x.group[0]) for x in g}) != 1:
        return False
    pairs = [(x.group[1][0], {d.name for d in x.read_writes.reads}) for x in g]
    plain = [(size, r) for size, r in pairs if len(r) == 1]
    rot = [(size, r) for size, r in pairs if len(r) == 3]
    if len(plain) != 3 or len(rot) != 2:
        return False
    key = plain[0][1]
    if any((r != key for _, r in plain)) or rot[0][1] != rot[1][1] or (not key < rot[0][1]):
        return False
    for small, big in [rot, rot[::-1]]:
        unit = small[0]
        if big[0] == 8 * unit and sum((a == unit * 2 for a, _ in plain)) == 2 and (sum((a == unit * 16 for a, _ in plain)) == 1):
            return True
    return False

def candidate_graph(gm):
    nodes = list(gm.graph.nodes)

    def exactly(n):
        name = str(n.target)
        return 'split' in name and len(n.args) > 1 and isinstance(n.args[1], (tuple, list)) and (list(n.args[1]) == [1536, 192, 128])
    return sum((exactly(n) for n in nodes)) == 1 and any(('index_select' in str(n.target) for n in nodes)) and (sum(('cat' in str(n.target) for n in nodes)) >= 4) and any(('mul' in str(n.target) and any((type(a) is float and a == 0.707 for a in n.args)) for n in nodes))

@contextlib.contextmanager
def narrowed(gm, config, cls=None):
    if not config.get('combo_kernels'):
        yield config
        return
    ok = candidate_graph(gm)
    if not ok:
        yield dict(config, combo_kernels=False, benchmark_combo_kernel=False, combo_kernels_autotune=1)
        return
    if cls is None:
        from torch._inductor.scheduler import ForeachKernelSchedulerNode as cls
    with lock:
        old = vars(cls)['group_algorithm_for_combo_kernels']
        get = cls.group_algorithm_for_combo_kernels
        tid = threading.get_ident()

        def only(scheduler):
            groups = get(scheduler)
            if threading.get_ident() != tid:
                return groups
            accepted = []
            for items in groups:
                g = cls.combinable_nodes(list(items))
                if signature(g):
                    accepted.append(g)
            if len(accepted) != 1:
                accepted = []
            return accepted
        try:
            cls.set_group_algorithm_for_combo_kernels(only)
            if cls.group_algorithm_for_combo_kernels is not only:
                raise RuntimeError('incompatible Inductor combo hook')
            with one_lane():
                yield dict(config)
        finally:
            if cls.group_algorithm_for_combo_kernels is only or vars(cls).get('group_algorithm_for_combo_kernels') is old:
                setattr(cls, 'group_algorithm_for_combo_kernels', old)

@contextlib.contextmanager
def one_lane():
    from torch._inductor.codegen.triton_combo_kernel import ComboKernel
    old = ComboKernel.codegen_kernel
    tid = threading.get_ident()

    def codegen(self, *a, **kw):
        if threading.get_ident() != tid or len(self.sub_kernels) != 5:
            return old(self, *a, **kw)
        if self.enable_autotune or self.num_warps != 8:
            raise RuntimeError('unexpected combo configuration')
        prior = self.block_size_1d
        try:
            self.block_size_1d = 512
            src = old(self, *a, **kw)
            if 'XBLOCK: tl.constexpr = 512' not in src:
                raise RuntimeError('unexpected block size')
            return src
        finally:
            self.block_size_1d = prior
    try:
        ComboKernel.codegen_kernel = codegen
        yield
    finally:
        if ComboKernel.codegen_kernel is codegen:
            ComboKernel.codegen_kernel = old

def _wrap(original, owner):

    @wraps(original)
    def compile(self, graph, example_inputs, compiler_config, compile_range, key=None):
        if threading.get_ident() != owner or not compiler_config:
            return original(self, graph, example_inputs, compiler_config, compile_range, key)
        with narrowed(graph, compiler_config) as config:
            return original(self, graph, example_inputs, config, compile_range, key)
    return compile

@contextlib.contextmanager
def compilation_scope(adapters=None):
    if adapters is None:
        from vllm.compilation.compiler_interface import InductorAdaptor, InductorStandaloneAdaptor
        adapters = (InductorAdaptor, InductorStandaloneAdaptor)
    with lock, contextlib.ExitStack() as stack:

        def restore(cls, orig, wrapped):
            if vars(cls).get('compile') is wrapped:
                cls.compile = orig
        for cls in adapters:
            orig = vars(cls)['compile']
            wrapper = _wrap(orig, threading.get_ident())
            stack.callback(restore, cls, orig, wrapper)
            cls.compile = wrapper
        yield
