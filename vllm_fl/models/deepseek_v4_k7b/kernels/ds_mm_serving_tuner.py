# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Select measured C550 FlagGems GEMM configurations without benchmarking requests,
plus direct CompiledKernel.run fastpaths for general_mm_nt and splitk_mm_two_step (v2)."""

import json
import logging
from collections import defaultdict
from functools import lru_cache, partial
from importlib import import_module
from pathlib import Path

import torch
import triton

LOG = logging.getLogger("dsv4.flagos.serving_mm")


def _profile(data):
    profiles = {}
    for name, rows in data.items():
        domains = defaultdict(list)
        for row in rows:
            m, *domain = row["key"]
            domains[tuple(domain)].append((m, row["config"]))
        profiles[name] = domains
    return profiles


def _select(domains, tuner, _bench, configs, args, kwargs):
    arguments = dict(zip(tuner.arg_names, args))
    arguments.update(kwargs)
    m, *domain = tuner.get_key(arguments)
    candidates = [(config, config.all_kwargs()) for config in configs]
    for size, measured in sorted(
        domains.get(tuple(domain), ()), key=lambda row: abs(row[0] - m)
    ):
        for config, options in candidates:
            if all(
                key in options and options[key] == value
                for key, value in measured.items()
            ):
                return config, {}
    return candidates[0][0], {}


def _install_mm_fastpaths(backend):
    """Wrap general_mm_nt and splitk_mm_two_step with direct CompiledKernel.run caches
    preserving the exact FlagGems mm_kernel_nt / mm_kernel_splitk_partial / mm_kernel_splitk_reduce
    compiled binaries and configs."""
    if getattr(backend, "_dsv4_mm_fast", False):
        return

    # Memoize pure (M, N, K) hardware-query dispatch predicates (avoids ~95 us/call get_sm_count/get_l2_cache_size)
    for fn_name in (
        "splitk_mm_scenario",
        "_select_two_step_split_k",
        "_generic_two_step_split_k",
        "_prefer_dense_nt_over_generic_splitk",
        "_max_general_mm_programs",
        "_gemv_k_parallel_scenario",
    ):
        fn = getattr(backend, fn_name, None)
        if fn is not None:
            setattr(backend, fn_name, lru_cache(maxsize=2048)(fn))

    _get_stream = triton.runtime.driver.active.get_current_stream
    _rt_knobs = triton.knobs.runtime
    _cur_dev = torch.cuda.current_device

    # 1. Direct CompiledKernel.run cache for general_mm_nt
    orig_nt = backend.general_mm_nt
    nt_lib = backend.mm_kernel_nt
    nt_dmask = nt_lib.divisibility - 1
    nt_cache = {}
    # Verify exact parameter order of mm_kernel_nt
    nt_params = list(nt_lib.signature.parameters.keys())
    nt_expected = [
        "A",
        "B",
        "C",
        "M",
        "N",
        "K",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "GROUP_M",
        "EVEN_M",
        "EVEN_N",
        "EVEN_K",
    ]
    if nt_params == nt_expected:

        def fast_general_mm_nt(a, b, c, M, N, K):
            dev_idx = a.device.index
            if _cur_dev() == dev_idx:
                fkey = (
                    dev_idx,
                    M,
                    N,
                    K,
                    a.dtype,
                    b.dtype,
                    c.dtype,
                    (a.data_ptr() & nt_dmask) == 0,
                    (b.data_ptr() & nt_dmask) == 0,
                    (c.data_ptr() & nt_dmask) == 0,
                )
                entry = nt_cache.get(fkey)
                if entry is not None:
                    run_fn, fn_handle, pmeta, gx, bm, bn, bk, em, en, ek = entry
                    run_fn(
                        gx,
                        1,
                        1,
                        _get_stream(dev_idx),
                        fn_handle,
                        pmeta,
                        None,
                        _rt_knobs.launch_enter_hook,
                        _rt_knobs.launch_exit_hook,
                        a,
                        b,
                        c,
                        M,
                        N,
                        K,
                        bm,
                        bn,
                        bk,
                        8,
                        em,
                        en,
                        ek,
                    )
                    return c
                dev_cache = nt_lib.kernel_cache[dev_idx]
                before = set(dev_cache.keys())
                res = orig_nt(a, b, c, M, N, K)
                new_keys = [k for k in dev_cache if k not in before]
                cached = dev_cache[new_keys[-1]] if len(new_keys) == 1 else None
                if cached is None:
                    # Already present in LibEntry cache (e.g. same M/N/K alignment class)
                    spec_args, dns_args, const_args = [], [], []
                    # Match LibEntry key order: A,B,C,M,N,K are 0..5, GROUP_M=8 is 9
                    arg_by_pos = {0: a, 1: b, 2: c, 3: M, 4: N, 5: K, 9: 8}
                    for i, v in arg_by_pos.items():
                        if i in nt_lib.specialize_indices:
                            spec_args.append(v)
                        elif i in nt_lib.do_not_specialize_indices:
                            dns_args.append(v)
                        else:
                            const_args.append(v)
                    if getattr(nt_lib, "_has_flagtune_tuner", False):
                        const_args.append(
                            (
                                "flagtune_dtypes",
                                str(a.dtype),
                                str(b.dtype),
                                str(c.dtype),
                            )
                        )
                    cached = dev_cache.get(nt_lib.key(spec_args, dns_args, const_args))
                if cached is not None and not cached[4]:
                    compiled, constexprs = cached[0], cached[1]
                    bm = constexprs.get("BLOCK_M")
                    bn = constexprs.get("BLOCK_N")
                    bk = constexprs.get("BLOCK_K")
                    em = constexprs.get("EVEN_M")
                    en = constexprs.get("EVEN_N")
                    ek = constexprs.get("EVEN_K")
                    if (
                        bm is not None
                        and bn is not None
                        and bk is not None
                        and hasattr(compiled, "run")
                    ):
                        compiled._init_handles()
                        gx = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)
                        nt_cache[fkey] = (
                            compiled.run,
                            compiled.function,
                            compiled.packed_metadata,
                            gx,
                            bm,
                            bn,
                            bk,
                            em,
                            en,
                            ek,
                        )
                return res
            return orig_nt(a, b, c, M, N, K)

        backend.general_mm_nt = fast_general_mm_nt

    # 2. Direct CompiledKernel.run cache for splitk_mm_two_step (partial + reduce)
    orig_splitk = backend._launch_splitk_mm_two_step
    sk_lib = backend.mm_kernel_splitk_partial
    red_jit = backend.mm_kernel_splitk_reduce
    sk_dmask = sk_lib.divisibility - 1
    sk_cache = {}
    red_cache = {}
    sk_params = list(sk_lib.signature.parameters.keys())
    sk_expected = [
        "A",
        "B",
        "P",
        "M",
        "N",
        "K",
        "stride_am",
        "stride_ak",
        "stride_bk",
        "stride_bn",
        "SPLIT_K",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
    ]
    if sk_params == sk_expected:

        def fast_launch_splitk(a, b, c, M, N, K, split_k):
            dev_idx = a.device.index
            if _cur_dev() == dev_idx:
                sa0, sa1 = a.stride(0), a.stride(1)
                sb0, sb1 = b.stride(0), b.stride(1)
                sc0, sc1 = c.stride(0), c.stride(1)
                partials = torch.empty(
                    (split_k, M, N), device=a.device, dtype=torch.float32
                )
                pkey = (
                    dev_idx,
                    M,
                    N,
                    K,
                    split_k,
                    a.dtype,
                    b.dtype,
                    sa0,
                    sa1,
                    sb0,
                    sb1,
                    (a.data_ptr() & sk_dmask) == 0,
                    (b.data_ptr() & sk_dmask) == 0,
                    (partials.data_ptr() & sk_dmask) == 0,
                )
                pentry = sk_cache.get(pkey)
                if pentry is not None:
                    prun, pfn, pmeta, pgx, bm, bn, bk = pentry
                    stream = _get_stream(dev_idx)
                    prun(
                        pgx,
                        split_k,
                        1,
                        stream,
                        pfn,
                        pmeta,
                        None,
                        _rt_knobs.launch_enter_hook,
                        _rt_knobs.launch_exit_hook,
                        a,
                        b,
                        partials,
                        M,
                        N,
                        K,
                        sa0,
                        sa1,
                        sb0,
                        sb1,
                        split_k,
                        bm,
                        bn,
                        bk,
                    )
                    n_elems = M * N
                    small_out = n_elems <= 256
                    rblk = 64 if small_out else 256
                    rw = 1 if small_out else 4
                    rgx = (n_elems + rblk - 1) // rblk
                    rkey = (
                        dev_idx,
                        c.dtype,
                        split_k,
                        rblk,
                        (partials.data_ptr() & 15) == 0,
                        (c.data_ptr() & 15) == 0,
                        M == 1,
                        (M & 15) == 0,
                        N == 1,
                        (N & 15) == 0,
                        sc0 == 1,
                        (sc0 & 15) == 0,
                        sc1 == 1,
                        (sc1 & 15) == 0,
                    )
                    rentry = red_cache.get(rkey)
                    if rentry is not None:
                        rrun, rfn, rmeta = rentry
                        rrun(
                            rgx,
                            1,
                            1,
                            stream,
                            rfn,
                            rmeta,
                            None,
                            _rt_knobs.launch_enter_hook,
                            _rt_knobs.launch_exit_hook,
                            partials,
                            c,
                            M,
                            N,
                            sc0,
                            sc1,
                            split_k,
                            rblk,
                        )
                    else:
                        rck = red_jit[(rgx,)](
                            partials, c, M, N, sc0, sc1, split_k, rblk, num_warps=rw
                        )
                        if rck is not None and hasattr(rck, "run"):
                            rck._init_handles()
                            red_cache[rkey] = (
                                rck.run,
                                rck.function,
                                rck.packed_metadata,
                            )
                    return c

                dev_cache = sk_lib.kernel_cache[dev_idx]
                before = set(dev_cache.keys())
                res = orig_splitk(a, b, c, M, N, K, split_k)
                new_keys = [k for k in dev_cache if k not in before]
                cached = dev_cache[new_keys[-1]] if len(new_keys) == 1 else None
                if cached is None and dev_cache:
                    # Try matching existing LibEntry key via exact LibEntry.run signature
                    arg_by_pos = {
                        0: a,
                        1: b,
                        2: partials,
                        3: M,
                        4: N,
                        5: K,
                        6: sa0,
                        7: sa1,
                        8: sb0,
                        9: sb1,
                        10: split_k,
                    }
                    spec_args, dns_args, const_args = [], [], []
                    for i, v in arg_by_pos.items():
                        if i in sk_lib.specialize_indices:
                            spec_args.append(v)
                        elif i in sk_lib.do_not_specialize_indices:
                            dns_args.append(v)
                        else:
                            const_args.append(v)
                    if getattr(sk_lib, "_has_flagtune_tuner", False):
                        const_args.append(
                            (
                                "flagtune_dtypes",
                                str(a.dtype),
                                str(b.dtype),
                                "torch.float32",
                            )
                        )
                    cached = dev_cache.get(sk_lib.key(spec_args, dns_args, const_args))
                if cached is not None and not cached[4]:
                    compiled, constexprs = cached[0], cached[1]
                    bm = constexprs.get("BLOCK_M")
                    bn = constexprs.get("BLOCK_N")
                    bk = constexprs.get("BLOCK_K")
                    if (
                        bm is not None
                        and bn is not None
                        and bk is not None
                        and hasattr(compiled, "run")
                    ):
                        compiled._init_handles()
                        pgx = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)
                        sk_cache[pkey] = (
                            compiled.run,
                            compiled.function,
                            compiled.packed_metadata,
                            pgx,
                            bm,
                            bn,
                            bk,
                        )
                return res
            return orig_splitk(a, b, c, M, N, K, split_k)

        backend._launch_splitk_mm_two_step = fast_launch_splitk
        backend._dsv4_nt_cache = nt_cache
        backend._dsv4_sk_cache = sk_cache

    backend._dsv4_mm_fast = True


def install():
    import flag_gems
    from flag_gems.utils.libentry import LibTuner

    path = Path(__file__).with_name("ds_mm_c550_configs.json")
    data = json.loads(path.read_text())
    explicit = import_module("flag_gems.runtime.backend._metax.ops.mm")
    physical_source = Path(explicit.__file__).resolve()
    names = {explicit.__name__, flag_gems.mm.__module__, flag_gems.mm_out.__module__}
    backends = [import_module(name) for name in sorted(names)]
    for backend in backends:
        if Path(backend.__file__).resolve() != physical_source:
            raise RuntimeError(f"Unexpected MetaX GEMM source for {backend.__name__}")
    for name, domains in _profile(data["kernels"]).items():
        instances = {
            id(getattr(backend, name).fn): getattr(backend, name).fn
            for backend in backends
        }
        for tuner in instances.values():
            if (
                not isinstance(tuner, LibTuner)
                or not tuner.keys
                or tuner.keys[0] != "M"
            ):
                raise RuntimeError(f"Unsupported FlagGems GEMM tuner for {name}")
            tuner.policy = partial(_select, domains, tuner)
    for backend in backends:
        _install_mm_fastpaths(backend)
    LOG.warning(
        "DSV4 installed direct CompiledKernel.run fastpaths for MetaX GEMM backends: %s",
        [b.__name__ for b in backends],
    )
    return tuple(backend.__name__ for backend in backends)
