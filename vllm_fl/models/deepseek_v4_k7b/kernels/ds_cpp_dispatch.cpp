// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
// Pure C++ TORCH_LIBRARY_IMPL(aten, CUDA, m) Triton kernel dispatcher for DSv4-Pro C550 (E11).
// Eliminates Python/GIL/boxing/mcPointerGetAttribute overhead on eager ATen ops while
// launching the exact same FlagGems/FlagTree compiled GPU binaries via mcModuleLaunchKernel.

#include <torch/extension.h>
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/ops/copy_ops.h>
#include <ATen/ops/sub_ops.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/core/DispatchKeySet.h>
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv4_cpp {

static constexpr int64_t kInt32Max = 2147483647LL;
static constexpr int64_t kFlatCopyBlock = 4096;
static constexpr int64_t kFlatCopyMaxElems = kInt32Max - kFlatCopyBlock;
static constexpr int64_t kMaxTile = 2048;
static constexpr int64_t kMaxCtas = 65536;
static constexpr int kMaxOps = 40;
static constexpr int kMaxArgs = 20;

enum OpId : uint8_t {
    OP_COPY_FLAT = 0,
    OP_COPY_GEN = 1,
    OP_COPY_BOOL = 2,
    OP_COPY_NARROW = 3,
    OP_FILL_SCALAR = 4,
    OP_FILL_TENSOR = 5,
    OP_ADD_TT = 6,
    OP_ADD_TS = 7,
    OP_SUB_TT = 8,
    OP_SUB_TS = 9,
    OP_CLAMP_MINMAX = 10,
    OP_CLAMP_MIN = 11,
    OP_CLAMP_MAX = 12,
    OP_FLOORDIV_TT = 13,
    OP_FLOORDIV_TS = 14,
    OP_GE_TT = 15,
    OP_GE_TS = 16,
    OP_LT_TT = 17,
    OP_LT_TS = 18,
    OP_TRUEDIV_TT = 19,
    OP_TRUEDIV_TS = 20,
    OP_REMAINDER_TT = 21,
    OP_REMAINDER_TS = 22,
    OP_WHERE_TTT = 23,
    OP_BITWISE_AND_TT = 24,
    OP_BITWISE_AND_TS = 25,
    OP_BITWISE_NOT = 26,
    OP_MASKED_FILL = 27,
    OP_INDEX_1D = 28,
    OP_INDEX_SEL_2D = 29,
    OP_INDEX_SEL_1D = 30,
};

enum ArgSrc : uint8_t {
    ARG_TENSOR_0 = 0,
    ARG_TENSOR_1 = 1,
    ARG_TENSOR_2 = 2,
    ARG_OUT_0 = 3,
    ARG_SCALAR_0 = 4,
    ARG_SCALAR_1 = 5,
    ARG_NUMEL = 6,
    ARG_TILES_PER_CTA = 7,
    ARG_TILE_SIZE = 8,
    ARG_CONST_I64 = 9,
    ARG_DIM0 = 10,
    ARG_DIM1 = 11,
    ARG_STRIDE0 = 12,
    ARG_STRIDE1 = 13,
};

enum TritonTy : uint8_t {
    TY_PTR = 0,
    TY_I8 = 1,
    TY_I16 = 2,
    TY_I32 = 3,
    TY_I64 = 4,
    TY_U8 = 5,
    TY_U16 = 6,
    TY_U32 = 7,
    TY_U64 = 8,
    TY_FP16 = 9,
    TY_BF16 = 10,
    TY_FP32 = 11,
    TY_FP64 = 12,
};

struct ArgDesc {
    uint8_t src;
    uint8_t ty;
    int64_t const_val;
};

struct LaunchPlan {
    mcFunction_t func = nullptr;
    int32_t num_warps = 4;
    int32_t shared_mem = 0;
    int8_t out_dtype = -1;
    uint8_t n_args = 0;
    uint16_t extra_b0 = 0;
    uint16_t extra_b1 = 0;
    ArgDesc args[kMaxArgs];
};

struct PlanKey {
    uint64_t k0;
    uint64_t k1;
    bool operator==(const PlanKey& o) const noexcept { return k0 == o.k0 && k1 == o.k1; }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const noexcept {
        uint64_t h = k.k0 * 0x9e3779b97f4a7c15ULL;
        h ^= k.k1 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct ScalarVal {
    uint8_t kind = 0;   // 0=none, 1=bool, 2=i32, 3=i64, 4=u64, 5=float, 7=unsupported
    uint8_t flags = 0;  // bit0: eq0, bit1: eq1, bit2: div16 (for bool: 1=false, 2=true)
    int64_t iv = 0;
    double dv = 0.0;
};

struct ScalarTensorKey {
    int8_t dev;
    int8_t dtype;
    uint8_t kind;
    uint64_t bits;
    bool operator==(const ScalarTensorKey& o) const noexcept {
        return dev == o.dev && dtype == o.dtype && kind == o.kind && bits == o.bits;
    }
};

struct ScalarTensorKeyHash {
    size_t operator()(const ScalarTensorKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint8_t>(k.dev)) << 16) |
                     (static_cast<uint64_t>(static_cast<uint8_t>(k.dtype)) << 8) |
                     static_cast<uint64_t>(k.kind);
        h ^= k.bits * 0x9e3779b97f4a7c15ULL;
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

// Global state
static std::mutex g_plan_mu;
static std::unordered_map<PlanKey, LaunchPlan, PlanKeyHash> g_plans;
static std::array<std::atomic<uint8_t>, kMaxOps> g_bptr;

static std::mutex g_scalar_mu;
static std::unordered_map<ScalarTensorKey, at::Tensor, ScalarTensorKeyHash> g_scalar_cache;

static std::atomic<uint64_t> g_hits{0};
static std::atomic<uint64_t> g_misses{0};

// Python callback handle (set once during dsv4_candidate.install())
static PyObject* g_py_handler = nullptr;

static const c10::DispatchKeySet kCopyFallbackKeyset(c10::DispatchKey::CompositeExplicitAutograd);

static inline bool is_real_fast_dtype(c10::ScalarType dt) noexcept {
    switch (dt) {
        case c10::ScalarType::Half:
        case c10::ScalarType::BFloat16:
        case c10::ScalarType::Float:
        case c10::ScalarType::Double:
        case c10::ScalarType::Char:
        case c10::ScalarType::Byte:
        case c10::ScalarType::Short:
        case c10::ScalarType::Int:
        case c10::ScalarType::Long:
        case c10::ScalarType::Bool:
            return true;
        default:
            return false;
    }
}

static inline bool is_narrow_int(c10::ScalarType dt) noexcept {
    return dt == c10::ScalarType::Char || dt == c10::ScalarType::Byte || dt == c10::ScalarType::Short;
}

static inline bool is_clean_tensor(const at::Tensor& t) noexcept {
    return t.layout() == c10::Layout::Strided &&
           !t.is_neg() &&
           !t.is_conj() &&
           !t.key_set().has(c10::DispatchKey::ZeroTensor);
}

static inline ScalarVal extract_scalar(const at::Scalar& s) noexcept {
    ScalarVal sv;
    if (s.isBoolean()) {
        bool b = s.toBool();
        sv.kind = 1;
        sv.iv = b ? 1 : 0;
        sv.dv = b ? 1.0 : 0.0;
        sv.flags = b ? 2 : 1;
    } else if (s.isIntegral(false)) {
        int64_t v = s.toLong();
        sv.iv = v;
        sv.dv = static_cast<double>(v);
        sv.kind = (v >= -2147483648LL && v <= 2147483647LL) ? 2 : 3;
        sv.flags = static_cast<uint8_t>((v == 0 ? 1 : 0) | (v == 1 ? 2 : 0) | ((v & 15) == 0 ? 4 : 0));
    } else if (s.isFloatingPoint()) {
        sv.kind = 5;
        sv.dv = s.toDouble();
        sv.flags = 0;
    } else {
        sv.kind = 7;
    }
    return sv;
}

static inline ScalarVal extract_cpu_0d_scalar(const at::Tensor& t) noexcept {
    ScalarVal sv;
    auto dt = t.scalar_type();
    if (dt == c10::ScalarType::Bool) {
        bool b = t.item<bool>();
        sv.kind = 1;
        sv.iv = b ? 1 : 0;
        sv.dv = b ? 1.0 : 0.0;
        sv.flags = b ? 2 : 1;
    } else if (c10::isIntegralType(dt, /*includeBool=*/false)) {
        int64_t v = t.item<int64_t>();
        sv.iv = v;
        sv.dv = static_cast<double>(v);
        sv.kind = (v >= -2147483648LL && v <= 2147483647LL) ? 2 : 3;
        sv.flags = static_cast<uint8_t>((v == 0 ? 1 : 0) | (v == 1 ? 2 : 0) | ((v & 15) == 0 ? 4 : 0));
    } else if (c10::isFloatingType(dt)) {
        sv.kind = 5;
        sv.dv = t.item<double>();
        sv.flags = 0;
    } else {
        sv.kind = 7;
    }
    return sv;
}

static inline int64_t next_pow2_i64(int64_t n) noexcept {
    if (n <= 1) return 1;
    uint64_t v = static_cast<uint64_t>(n - 1);
    return static_cast<int64_t>(1ULL << (64 - __builtin_clzll(v)));
}

static inline uint8_t log2_pow2(int64_t v) noexcept {
    return static_cast<uint8_t>(__builtin_ctzll(static_cast<uint64_t>(v)));
}

static inline PlanKey make_rank1_key(
    uint8_t op_id,
    int8_t dev_idx,
    uint8_t bptr,
    int8_t dt0,
    int8_t dt1,
    int8_t dt2,
    int8_t out_dt,
    uint8_t stride_pat,
    uint8_t align_bits,
    uint8_t tile_log2,
    uint8_t one_tile,
    uint8_t n_eq1,
    uint8_t n_div16,
    uint8_t tpc_div16,
    const ScalarVal& s0,
    const ScalarVal& s1
) noexcept {
    uint64_t k0 = 0;
    k0 |= (static_cast<uint64_t>(op_id & 0x3F));
    k0 |= (static_cast<uint64_t>(dev_idx & 0x0F) << 6);
    k0 |= (static_cast<uint64_t>(bptr & 0x01) << 10);
    k0 |= (static_cast<uint64_t>(static_cast<uint8_t>(dt0) & 0x1F) << 11);
    k0 |= (static_cast<uint64_t>(static_cast<uint8_t>(dt1) & 0x1F) << 16);
    k0 |= (static_cast<uint64_t>(static_cast<uint8_t>(dt2) & 0x1F) << 21);
    k0 |= (static_cast<uint64_t>(static_cast<uint8_t>(out_dt) & 0x1F) << 26);
    k0 |= (static_cast<uint64_t>(stride_pat & 0x07) << 31);
    k0 |= (static_cast<uint64_t>(align_bits & 0x0F) << 34);
    k0 |= (static_cast<uint64_t>(tile_log2 & 0x0F) << 38);
    k0 |= (static_cast<uint64_t>(one_tile & 0x01) << 42);
    k0 |= (static_cast<uint64_t>(n_eq1 & 0x01) << 43);
    k0 |= (static_cast<uint64_t>(n_div16 & 0x01) << 44);
    k0 |= (static_cast<uint64_t>(tpc_div16 & 0x01) << 45);

    uint64_t k1 = 0;
    k1 |= (static_cast<uint64_t>(s0.kind & 0x07));
    k1 |= (static_cast<uint64_t>(s0.flags & 0x07) << 3);
    k1 |= (static_cast<uint64_t>(s1.kind & 0x07) << 6);
    k1 |= (static_cast<uint64_t>(s1.flags & 0x07) << 9);
    return PlanKey{k0, k1};
}

static inline bool lookup_plan(const PlanKey& key, LaunchPlan& out_plan) {
    std::lock_guard<std::mutex> lk(g_plan_mu);
    auto it = g_plans.find(key);
    if (it == g_plans.end()) return false;
    out_plan = it->second;
    return true;
}

static inline uint64_t pack_scalar_bits(const ScalarVal& sv, uint8_t ty) noexcept {
    uint64_t bits = 0;
    double dv = (sv.kind == 5) ? sv.dv : static_cast<double>(sv.iv);
    switch (ty) {
        case TY_I8: { int8_t v = static_cast<int8_t>(sv.iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_I16: { int16_t v = static_cast<int16_t>(sv.iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_I32: { int32_t v = static_cast<int32_t>(sv.iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_I64: { int64_t v = sv.iv; std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_U8: { uint8_t v = static_cast<uint8_t>(sv.iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_U16: { uint16_t v = static_cast<uint16_t>(sv.iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_U32: { uint32_t v = static_cast<uint32_t>(sv.iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_U64: { uint64_t v = static_cast<uint64_t>(sv.iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_FP16: {
            c10::Half h(static_cast<float>(dv));
            uint16_t v = h.x;
            std::memcpy(&bits, &v, sizeof(v));
            break;
        }
        case TY_BF16: {
            float f = static_cast<float>(dv);
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            uint16_t v = static_cast<uint16_t>(u >> 16);
            std::memcpy(&bits, &v, sizeof(v));
            break;
        }
        case TY_FP32: {
            float f = static_cast<float>(dv);
            std::memcpy(&bits, &f, sizeof(f));
            break;
        }
        case TY_FP64: {
            std::memcpy(&bits, &dv, sizeof(dv));
            break;
        }
        default:
            break;
    }
    return bits;
}

static inline uint64_t pack_int_bits(int64_t iv, uint8_t ty) noexcept {
    uint64_t bits = 0;
    switch (ty) {
        case TY_I8: { int8_t v = static_cast<int8_t>(iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_I16: { int16_t v = static_cast<int16_t>(iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_I32: { int32_t v = static_cast<int32_t>(iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_I64: { std::memcpy(&bits, &iv, sizeof(iv)); break; }
        case TY_U8: { uint8_t v = static_cast<uint8_t>(iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_U16: { uint16_t v = static_cast<uint16_t>(iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_U32: { uint32_t v = static_cast<uint32_t>(iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        case TY_U64: { uint64_t v = static_cast<uint64_t>(iv); std::memcpy(&bits, &v, sizeof(v)); break; }
        default: { std::memcpy(&bits, &iv, sizeof(iv)); break; }
    }
    return bits;
}

static inline void exec_plan(
    const LaunchPlan& plan,
    int8_t dev_idx,
    int32_t gx, int32_t gy, int32_t gz,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t pout,
    const ScalarVal& s0, const ScalarVal& s1,
    int64_t numel, int64_t tiles_per_cta, int64_t tile_size,
    int64_t dim0 = 0, int64_t dim1 = 0, int64_t st0 = 0, int64_t st1 = 0
) {
    if (gx <= 0 || gy <= 0 || gz <= 0) return;

    uint64_t storage[kMaxArgs + 2];
    void* params[kMaxArgs + 2];

    const int n = plan.n_args;
    for (int i = 0; i < n; ++i) {
        const ArgDesc& d = plan.args[i];
        switch (d.src) {
            case ARG_TENSOR_0: storage[i] = p0; break;
            case ARG_TENSOR_1: storage[i] = p1; break;
            case ARG_TENSOR_2: storage[i] = p2; break;
            case ARG_OUT_0:    storage[i] = pout; break;
            case ARG_SCALAR_0: storage[i] = pack_scalar_bits(s0, d.ty); break;
            case ARG_SCALAR_1: storage[i] = pack_scalar_bits(s1, d.ty); break;
            case ARG_NUMEL:    storage[i] = pack_int_bits(numel, d.ty); break;
            case ARG_TILES_PER_CTA: storage[i] = pack_int_bits(tiles_per_cta, d.ty); break;
            case ARG_TILE_SIZE:     storage[i] = pack_int_bits(tile_size, d.ty); break;
            case ARG_CONST_I64:     storage[i] = pack_int_bits(d.const_val, d.ty); break;
            case ARG_DIM0:     storage[i] = pack_int_bits(dim0, d.ty); break;
            case ARG_DIM1:     storage[i] = pack_int_bits(dim1, d.ty); break;
            case ARG_STRIDE0:  storage[i] = pack_int_bits(st0, d.ty); break;
            case ARG_STRIDE1:  storage[i] = pack_int_bits(st1, d.ty); break;
            default: storage[i] = 0; break;
        }
        params[i] = &storage[i];
    }
    storage[n] = 0;      // global_scratch
    storage[n + 1] = 0;  // profile_scratch
    params[n] = &storage[n];
    params[n + 1] = &storage[n + 1];

    mcStream_t stream = reinterpret_cast<mcStream_t>(
        c10::cuda::getCurrentCUDAStream(dev_idx).stream()
    );
    mcError_t err;
    if (c10::cuda::current_device() != dev_idx) {
        c10::cuda::CUDAGuard guard(dev_idx);
        err = mcModuleLaunchKernel(
            plan.func, gx, gy, gz, 64 * plan.num_warps, 1, 1,
            plan.shared_mem, stream, params, nullptr
        );
    } else {
        err = mcModuleLaunchKernel(
            plan.func, gx, gy, gz, 64 * plan.num_warps, 1, 1,
            plan.shared_mem, stream, params, nullptr
        );
    }
    if (err != mcSuccess) {
        TORCH_CHECK(false, "ds_cpp_dispatch mcModuleLaunchKernel failed: ", mcGetErrorString(err));
    }
    g_hits.fetch_add(1, std::memory_order_relaxed);
}

// =========================================================================
// Python fallback helpers (only invoked on cold cache miss or complex shapes)
// =========================================================================

static inline py::object wrap_tensor(const at::Tensor& t) {
    return py::reinterpret_steal<py::object>(THPVariable_Wrap(t));
}

static inline py::object wrap_opt_tensor(const std::optional<at::Tensor>& t) {
    if (!t.has_value()) return py::none();
    return wrap_tensor(*t);
}

static inline py::object wrap_scalar(const at::Scalar& s) {
    if (s.isBoolean()) return py::bool_(s.toBool());
    if (s.isIntegral(false)) return py::int_(s.toLong());
    if (s.isFloatingPoint()) return py::float_(s.toDouble());
    if (s.isComplex()) {
        auto c = s.toComplexDouble();
        return py::reinterpret_steal<py::object>(PyComplex_FromDoubles(c.real(), c.imag()));
    }
    return py::none();
}

static inline py::object wrap_opt_scalar(const std::optional<at::Scalar>& s) {
    if (!s.has_value()) return py::none();
    return wrap_scalar(*s);
}

static inline py::object wrap_key(const PlanKey& k) {
    return py::make_tuple(py::int_(k.k0), py::int_(k.k1));
}

static at::Tensor call_py_tensor(const char* method, py::tuple args) {
    g_misses.fetch_add(1, std::memory_order_relaxed);
    TORCH_CHECK(g_py_handler != nullptr, "ds_cpp_dispatch Python handler not initialized");
    py::object handler = py::reinterpret_borrow<py::object>(g_py_handler);
    py::object fn = handler.attr(method);
    py::object res = fn(*args);
    TORCH_CHECK(THPVariable_Check(res.ptr()), "ds_cpp_dispatch Python handler must return Tensor for ", method);
    return THPVariable_Unpack(res.ptr());
}

// =========================================================================
// Op 1: aten::copy_
// =========================================================================

static at::Tensor& copy__cuda(at::Tensor& self, const at::Tensor& src, bool non_blocking) {
    // Fast C++ H2D / D2H / cross-device bypass (ZERO GIL, ZERO Python!)
    if (!self.is_cuda() || !src.is_cuda() || self.device() != src.device()) {
        return at::_ops::copy_::redispatch(kCopyFallbackKeyset, self, src, non_blocking);
    }

    auto dst_dt = self.scalar_type();
    auto src_dt = src.scalar_type();
    if (is_real_fast_dtype(dst_dt) && is_real_fast_dtype(src_dt) &&
        self.sizes() == src.sizes() &&
        is_clean_tensor(self) && is_clean_tensor(src)) {
        int64_t numel = self.numel();
        if (numel == 0) return self;

        if (self.is_contiguous() && src.is_contiguous() && numel <= kFlatCopyMaxElems) {
            if (self.is_alias_of(src)) {
                if (self.storage_offset() == src.storage_offset() && dst_dt == src_dt) {
                    return self;
                }
                int64_t d_start = self.storage_offset() * static_cast<int64_t>(self.element_size());
                int64_t d_end = d_start + numel * static_cast<int64_t>(self.element_size());
                int64_t s_start = src.storage_offset() * static_cast<int64_t>(src.element_size());
                int64_t s_end = s_start + numel * static_cast<int64_t>(src.element_size());
                if (!(d_end <= s_start || s_end <= d_start)) {
                    // Overlapping contiguous aliased copy -> native redispatch in C++!
                    return at::_ops::copy_::redispatch(kCopyFallbackKeyset, self, src, non_blocking);
                }
            }

            int8_t dev_idx = static_cast<int8_t>(self.get_device());
            uint64_t p_src = reinterpret_cast<uint64_t>(src.data_ptr());
            uint64_t p_dst = reinterpret_cast<uint64_t>(self.data_ptr());
            uint8_t a_src = ((p_src & 15) == 0) ? 1 : 0;
            uint8_t a_dst = ((p_dst & 15) == 0) ? 1 : 0;

            if (dst_dt == src_dt) {
                uint8_t need_mask = ((numel % kFlatCopyBlock) != 0) ? 1 : 0;
                uint64_t k0 = static_cast<uint64_t>(OP_COPY_FLAT)
                    | (static_cast<uint64_t>(dev_idx & 0x0F) << 6)
                    | (static_cast<uint64_t>(static_cast<uint8_t>(dst_dt) & 0x1F) << 11)
                    | (static_cast<uint64_t>(a_src) << 34)
                    | (static_cast<uint64_t>(a_dst) << 35)
                    | (static_cast<uint64_t>(numel == 1 ? 1 : 0) << 43)
                    | (static_cast<uint64_t>((numel & 15) == 0 ? 1 : 0) << 44)
                    | (static_cast<uint64_t>(need_mask) << 46);
                PlanKey key{k0, 0};
                LaunchPlan plan;
                if (lookup_plan(key, plan)) {
                    int32_t gx = static_cast<int32_t>((numel + kFlatCopyBlock - 1) / kFlatCopyBlock);
                    ScalarVal none_s;
                    exec_plan(plan, dev_idx, gx, 1, 1, p_src, 0, 0, p_dst, none_s, none_s, numel, 0, 0);
                    return self;
                }
                py::gil_scoped_acquire gil;
                call_py_tensor("on_copy_flat_miss", py::make_tuple(
                    wrap_tensor(self), wrap_tensor(src), py::bool_(non_blocking),
                    wrap_key(key), py::int_(numel)
                ));
                return self;
            } else {
                // Cross-dtype contiguous D2D (e.g. int32 <-> int64 in aten::to/_to_copy!)
                uint8_t op_id = (dst_dt == c10::ScalarType::Bool) ? OP_COPY_BOOL
                    : (c10::isFloatingType(src_dt) && is_narrow_int(dst_dt)) ? OP_COPY_NARROW
                    : OP_COPY_GEN;
                int64_t tile_size = (numel >= kMaxTile) ? kMaxTile : next_pow2_i64(numel);
                int64_t num_tiles = (numel + tile_size - 1) / tile_size;
                int64_t num_ctas = (num_tiles > kMaxCtas) ? kMaxCtas : num_tiles;
                int64_t tiles_per_cta = (num_tiles + num_ctas - 1) / num_ctas;
                uint8_t bptr = g_bptr[op_id].load(std::memory_order_relaxed);
                ScalarVal none_s;
                PlanKey key = make_rank1_key(
                    op_id, dev_idx, bptr,
                    static_cast<int8_t>(src_dt), 31, 31, static_cast<int8_t>(dst_dt),
                    1, static_cast<uint8_t>(a_src | (a_dst << 3)),
                    log2_pow2(tile_size), (tiles_per_cta == 1) ? 1 : 0,
                    (numel == 1) ? 1 : 0, ((numel & 15) == 0) ? 1 : 0, ((tiles_per_cta & 15) == 0) ? 1 : 0,
                    none_s, none_s
                );
                LaunchPlan plan;
                if (lookup_plan(key, plan)) {
                    exec_plan(plan, dev_idx, static_cast<int32_t>(num_ctas), 1, 1,
                              p_src, 0, 0, p_dst, none_s, none_s, numel, tiles_per_cta, tile_size);
                    return self;
                }
                py::gil_scoped_acquire gil;
                call_py_tensor("on_copy_cast_miss", py::make_tuple(
                    wrap_tensor(self), wrap_tensor(src), py::bool_(non_blocking),
                    py::int_(op_id), wrap_key(key)
                ));
                return self;
            }
        }
    }

    py::gil_scoped_acquire gil;
    call_py_tensor("on_copy_fallback", py::make_tuple(
        wrap_tensor(self), wrap_tensor(src), py::bool_(non_blocking)
    ));
    return self;
}

// =========================================================================
// Generic Rank-1 PointwiseDynamic Executor (handles 14+ op families!)
// =========================================================================

// Helper for 1-tensor (+ 0..2 scalar) rank-1 ops (in-place or out-of-place)
static bool try_rank1_1t(
    uint8_t op_id,
    const at::Tensor& t0,
    bool inplace,
    const ScalarVal& s0,
    const ScalarVal& s1,
    PlanKey& out_key,
    bool& key_valid,
    at::Tensor& out_res
) {
    key_valid = false;
    auto dt0 = t0.scalar_type();
    if (!t0.is_cuda() || !is_real_fast_dtype(dt0) || t0.dim() == 0 ||
        !t0.is_contiguous() || !is_clean_tensor(t0) || s0.kind == 7 || s1.kind == 7) {
        return false;
    }
    int64_t numel = t0.numel();
    if (numel > kInt32Max) return false;
    if (numel == 0 && inplace) {
        out_res = t0;
        return true;
    }
    if (numel == 0) return false;

    int8_t dev_idx = static_cast<int8_t>(t0.get_device());
    uint64_t p0 = reinterpret_cast<uint64_t>(t0.data_ptr());
    uint8_t a0 = ((p0 & 15) == 0) ? 1 : 0;
    uint8_t a_out = inplace ? a0 : 1;  // newly allocated CUDA tensor is >=256B aligned
    int64_t tile_size = (numel >= kMaxTile) ? kMaxTile : next_pow2_i64(numel);
    int64_t num_tiles = (numel + tile_size - 1) / tile_size;
    int64_t num_ctas = (num_tiles > kMaxCtas) ? kMaxCtas : num_tiles;
    int64_t tiles_per_cta = (num_tiles + num_ctas - 1) / num_ctas;
    uint8_t bptr = g_bptr[op_id].load(std::memory_order_relaxed);
    int8_t out_dt_key = inplace ? static_cast<int8_t>(dt0) : 31;

    out_key = make_rank1_key(
        op_id, dev_idx, bptr,
        static_cast<int8_t>(dt0), 31, 31, out_dt_key,
        1, static_cast<uint8_t>(a0 | (a_out << 3)),
        log2_pow2(tile_size), (tiles_per_cta == 1) ? 1 : 0,
        (numel == 1) ? 1 : 0, ((numel & 15) == 0) ? 1 : 0, ((tiles_per_cta & 15) == 0) ? 1 : 0,
        s0, s1
    );
    key_valid = true;

    LaunchPlan plan;
    if (!lookup_plan(out_key, plan)) return false;

    at::Tensor out;
    if (inplace) {
        out = t0;
    } else {
        out = at::empty(t0.sizes(), t0.options().dtype(static_cast<c10::ScalarType>(plan.out_dtype)));
        if ((reinterpret_cast<uint64_t>(out.data_ptr()) & 15) != 0) return false;
    }
    exec_plan(plan, dev_idx, static_cast<int32_t>(num_ctas), 1, 1,
              p0, 0, 0, reinterpret_cast<uint64_t>(out.data_ptr()),
              s0, s1, numel, tiles_per_cta, tile_size);
    out_res = std::move(out);
    return true;
}

// Helper for 2-tensor (+ 0..1 scalar) rank-1 ops (supports same-shape contiguous OR 0-D t1 broadcast!)
static bool try_rank1_2t(
    uint8_t op_id,
    const at::Tensor& t0,
    const at::Tensor& t1,
    const at::Tensor* opt_out,  // nullptr => allocate; &t0 => inplace; other => explicit out
    const ScalarVal& s0,
    PlanKey& out_key,
    bool& key_valid,
    uint8_t& out_stride_pat,
    at::Tensor& out_res
) {
    key_valid = false;
    auto dt0 = t0.scalar_type();
    auto dt1 = t1.scalar_type();
    if (!t0.is_cuda() || !t1.is_cuda() || t0.device() != t1.device() ||
        !is_real_fast_dtype(dt0) || !is_real_fast_dtype(dt1) ||
        t0.dim() == 0 || !t0.is_contiguous() ||
        !is_clean_tensor(t0) || !is_clean_tensor(t1) || s0.kind == 7) {
        return false;
    }
    uint8_t stride_pat = 0;
    if (t1.sizes() == t0.sizes()) {
        if (!t1.is_contiguous()) return false;
        stride_pat = 3;  // (1, 1) -> bits 0 and 1 set
    } else if (t1.dim() == 0) {
        stride_pat = 1;  // (1, 0) -> bit 0 set, bit 1 clear
    } else {
        return false;
    }
    out_stride_pat = stride_pat;

    int64_t numel = t0.numel();
    if (numel > kInt32Max) return false;
    if (opt_out != nullptr) {
        if (opt_out != &t0) {
            if (!opt_out->is_cuda() || opt_out->device() != t0.device() ||
                opt_out->sizes() != t0.sizes() || !opt_out->is_contiguous() ||
                !is_real_fast_dtype(opt_out->scalar_type()) || !is_clean_tensor(*opt_out)) {
                return false;
            }
        }
        if (numel == 0) {
            out_res = *opt_out;
            return true;
        }
    } else if (numel == 0) {
        return false;
    }

    int8_t dev_idx = static_cast<int8_t>(t0.get_device());
    uint64_t p0 = reinterpret_cast<uint64_t>(t0.data_ptr());
    uint64_t p1 = reinterpret_cast<uint64_t>(t1.data_ptr());
    uint8_t a0 = ((p0 & 15) == 0) ? 1 : 0;
    uint8_t a1 = ((p1 & 15) == 0) ? 1 : 0;
    uint8_t a_out = (opt_out == nullptr) ? 1 : (((reinterpret_cast<uint64_t>(opt_out->data_ptr()) & 15) == 0) ? 1 : 0);
    int8_t out_dt_key = (opt_out == nullptr) ? 31 : static_cast<int8_t>(opt_out->scalar_type());

    int64_t tile_size = (numel >= kMaxTile) ? kMaxTile : next_pow2_i64(numel);
    int64_t num_tiles = (numel + tile_size - 1) / tile_size;
    int64_t num_ctas = (num_tiles > kMaxCtas) ? kMaxCtas : num_tiles;
    int64_t tiles_per_cta = (num_tiles + num_ctas - 1) / num_ctas;
    uint8_t bptr = g_bptr[op_id].load(std::memory_order_relaxed);
    ScalarVal none_s;

    out_key = make_rank1_key(
        op_id, dev_idx, bptr,
        static_cast<int8_t>(dt0), static_cast<int8_t>(dt1), 31, out_dt_key,
        stride_pat, static_cast<uint8_t>(a0 | (a1 << 1) | (a_out << 3)),
        log2_pow2(tile_size), (tiles_per_cta == 1) ? 1 : 0,
        (numel == 1) ? 1 : 0, ((numel & 15) == 0) ? 1 : 0, ((tiles_per_cta & 15) == 0) ? 1 : 0,
        s0, none_s
    );
    key_valid = true;

    LaunchPlan plan;
    if (!lookup_plan(out_key, plan)) return false;

    at::Tensor out;
    if (opt_out != nullptr) {
        out = *opt_out;
    } else {
        out = at::empty(t0.sizes(), t0.options().dtype(static_cast<c10::ScalarType>(plan.out_dtype)));
        if ((reinterpret_cast<uint64_t>(out.data_ptr()) & 15) != 0) return false;
    }
    exec_plan(plan, dev_idx, static_cast<int32_t>(num_ctas), 1, 1,
              p0, p1, 0, reinterpret_cast<uint64_t>(out.data_ptr()),
              s0, none_s, numel, tiles_per_cta, tile_size);
    out_res = std::move(out);
    return true;
}

// Helper for 3-tensor rank-1 ops (where_inner: cond, a, b; supports 0-D broadcast for a or b!)
static bool try_rank1_3t(
    uint8_t op_id,
    const at::Tensor& t0,
    const at::Tensor& t1,
    const at::Tensor& t2,
    const at::Tensor* opt_out,
    PlanKey& out_key,
    bool& key_valid,
    uint8_t& out_stride_pat,
    at::Tensor& out_res
) {
    key_valid = false;
    auto dt0 = t0.scalar_type();
    auto dt1 = t1.scalar_type();
    auto dt2 = t2.scalar_type();
    if (!t0.is_cuda() || !t1.is_cuda() || !t2.is_cuda() ||
        t0.device() != t1.device() || t0.device() != t2.device() ||
        !is_real_fast_dtype(dt0) || !is_real_fast_dtype(dt1) || !is_real_fast_dtype(dt2) ||
        t0.dim() == 0 || !t0.is_contiguous() ||
        !is_clean_tensor(t0) || !is_clean_tensor(t1) || !is_clean_tensor(t2)) {
        return false;
    }
    uint8_t stride_pat = 1;
    if (t1.sizes() == t0.sizes()) {
        if (!t1.is_contiguous()) return false;
        stride_pat |= 2;
    } else if (t1.dim() != 0) {
        return false;
    }
    if (t2.sizes() == t0.sizes()) {
        if (!t2.is_contiguous()) return false;
        stride_pat |= 4;
    } else if (t2.dim() != 0) {
        return false;
    }
    out_stride_pat = stride_pat;

    int64_t numel = t0.numel();
    if (numel > kInt32Max || numel == 0) return false;
    if (opt_out != nullptr) {
        if (!opt_out->is_cuda() || opt_out->device() != t0.device() ||
            opt_out->sizes() != t0.sizes() || !opt_out->is_contiguous() ||
            !is_real_fast_dtype(opt_out->scalar_type()) || !is_clean_tensor(*opt_out)) {
            return false;
        }
    }

    int8_t dev_idx = static_cast<int8_t>(t0.get_device());
    uint64_t p0 = reinterpret_cast<uint64_t>(t0.data_ptr());
    uint64_t p1 = reinterpret_cast<uint64_t>(t1.data_ptr());
    uint64_t p2 = reinterpret_cast<uint64_t>(t2.data_ptr());
    uint8_t a0 = ((p0 & 15) == 0) ? 1 : 0;
    uint8_t a1 = ((p1 & 15) == 0) ? 1 : 0;
    uint8_t a2 = ((p2 & 15) == 0) ? 1 : 0;
    uint8_t a_out = (opt_out == nullptr) ? 1 : (((reinterpret_cast<uint64_t>(opt_out->data_ptr()) & 15) == 0) ? 1 : 0);
    int8_t out_dt_key = (opt_out == nullptr) ? 31 : static_cast<int8_t>(opt_out->scalar_type());

    int64_t tile_size = (numel >= kMaxTile) ? kMaxTile : next_pow2_i64(numel);
    int64_t num_tiles = (numel + tile_size - 1) / tile_size;
    int64_t num_ctas = (num_tiles > kMaxCtas) ? kMaxCtas : num_tiles;
    int64_t tiles_per_cta = (num_tiles + num_ctas - 1) / num_ctas;
    uint8_t bptr = g_bptr[op_id].load(std::memory_order_relaxed);
    ScalarVal none_s;

    out_key = make_rank1_key(
        op_id, dev_idx, bptr,
        static_cast<int8_t>(dt0), static_cast<int8_t>(dt1), static_cast<int8_t>(dt2), out_dt_key,
        stride_pat, static_cast<uint8_t>(a0 | (a1 << 1) | (a2 << 2) | (a_out << 3)),
        log2_pow2(tile_size), (tiles_per_cta == 1) ? 1 : 0,
        (numel == 1) ? 1 : 0, ((numel & 15) == 0) ? 1 : 0, ((tiles_per_cta & 15) == 0) ? 1 : 0,
        none_s, none_s
    );
    key_valid = true;

    LaunchPlan plan;
    if (!lookup_plan(out_key, plan)) return false;

    at::Tensor out;
    if (opt_out != nullptr) {
        out = *opt_out;
    } else {
        out = at::empty(t0.sizes(), t0.options().dtype(static_cast<c10::ScalarType>(plan.out_dtype)));
        if ((reinterpret_cast<uint64_t>(out.data_ptr()) & 15) != 0) return false;
    }
    exec_plan(plan, dev_idx, static_cast<int32_t>(num_ctas), 1, 1,
              p0, p1, p2, reinterpret_cast<uint64_t>(out.data_ptr()),
              none_s, none_s, numel, tiles_per_cta, tile_size);
    out_res = std::move(out);
    return true;
}

// =========================================================================
// Op 2: aten::fill_.Scalar & aten::fill_.Tensor
// =========================================================================

static at::Tensor& fill__scalar_cuda(at::Tensor& self, const at::Scalar& value) {
    ScalarVal s0 = extract_scalar(value);
    ScalarVal none_s;
    PlanKey key;
    bool valid = false;
    at::Tensor out;
    if (try_rank1_1t(OP_FILL_SCALAR, self, true, s0, none_s, key, valid, out)) {
        return self;
    }
    py::gil_scoped_acquire gil;
    call_py_tensor("on_fill_scalar_miss", py::make_tuple(
        wrap_tensor(self), wrap_scalar(value), valid ? wrap_key(key) : py::none()
    ));
    return self;
}

static at::Tensor& fill__tensor_cuda(at::Tensor& self, const at::Tensor& value) {
    if (!value.is_cuda() && value.dim() == 0 && is_real_fast_dtype(value.scalar_type())) {
        ScalarVal s0 = extract_cpu_0d_scalar(value);
        ScalarVal none_s;
        PlanKey key;
        bool valid = false;
        at::Tensor out;
        if (try_rank1_1t(OP_FILL_SCALAR, self, true, s0, none_s, key, valid, out)) {
            return self;
        }
        py::gil_scoped_acquire gil;
        py::object py_val = (s0.kind == 1) ? py::object(py::bool_(s0.iv != 0))
            : (s0.kind == 5) ? py::object(py::float_(s0.dv))
            : py::object(py::int_(s0.iv));
        call_py_tensor("on_fill_scalar_miss", py::make_tuple(
            wrap_tensor(self), py_val, valid ? wrap_key(key) : py::none()
        ));
        return self;
    }
    if (value.is_cuda() && value.dim() == 0) {
        ScalarVal none_s;
        PlanKey key;
        bool valid = false;
        uint8_t sp = 0;
        at::Tensor out;
        if (try_rank1_2t(OP_FILL_TENSOR, self, value, &self, none_s, key, valid, sp, out)) {
            return self;
        }
        py::gil_scoped_acquire gil;
        call_py_tensor("on_fill_tensor_miss", py::make_tuple(
            wrap_tensor(self), wrap_tensor(value), valid ? wrap_key(key) : py::none()
        ));
        return self;
    }
    py::gil_scoped_acquire gil;
    call_py_tensor("on_fill_tensor_miss", py::make_tuple(
        wrap_tensor(self), wrap_tensor(value), py::none()
    ));
    return self;
}

// =========================================================================
// Op 3: aten::add.Tensor, aten::sub.Tensor, aten::sub.out
// =========================================================================

static inline bool cpu_scalar_promotes_same(c10::ScalarType a_dt, c10::ScalarType b_dt) noexcept {
    if (a_dt == b_dt) return true;
    if (c10::isIntegralType(a_dt, false) && c10::isIntegralType(b_dt, false)) return true;
    if (c10::isFloatingType(a_dt) && c10::isFloatingType(b_dt)) return true;
    if (c10::isFloatingType(a_dt) && c10::isIntegralType(b_dt, false)) return true;
    return false;
}

static at::Tensor add_tensor_cuda(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    ScalarVal sa = extract_scalar(alpha);
    PlanKey key;
    bool valid = false;
    uint8_t sp = 0;
    at::Tensor out;
    if (!other.is_cuda() && other.dim() == 0 && is_real_fast_dtype(other.scalar_type()) &&
        cpu_scalar_promotes_same(self.scalar_type(), other.scalar_type())) {
        ScalarVal sb = extract_cpu_0d_scalar(other);
        if (try_rank1_1t(OP_ADD_TS, self, false, sb, sa, key, valid, out)) {
            return out;
        }
        py::gil_scoped_acquire gil;
        py::object py_b = (sb.kind == 1) ? py::object(py::bool_(sb.iv != 0))
            : (sb.kind == 5) ? py::object(py::float_(sb.dv))
            : py::object(py::int_(sb.iv));
        return call_py_tensor("on_add_ts_miss", py::make_tuple(
            wrap_tensor(self), py_b, wrap_scalar(alpha), valid ? wrap_key(key) : py::none()
        ));
    }
    if (try_rank1_2t(OP_ADD_TT, self, other, nullptr, sa, key, valid, sp, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_add_tt_miss", py::make_tuple(
        wrap_tensor(self), wrap_tensor(other), wrap_scalar(alpha),
        valid ? wrap_key(key) : py::none(), py::int_(sp)
    ));
}

static at::Tensor sub_tensor_cuda(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    ScalarVal sa = extract_scalar(alpha);
    PlanKey key;
    bool valid = false;
    uint8_t sp = 0;
    at::Tensor out;
    if (!other.is_cuda() && other.dim() == 0 && is_real_fast_dtype(other.scalar_type()) &&
        cpu_scalar_promotes_same(self.scalar_type(), other.scalar_type())) {
        ScalarVal sb = extract_cpu_0d_scalar(other);
        if (try_rank1_1t(OP_SUB_TS, self, false, sb, sa, key, valid, out)) {
            return out;
        }
        py::gil_scoped_acquire gil;
        py::object py_b = (sb.kind == 1) ? py::object(py::bool_(sb.iv != 0))
            : (sb.kind == 5) ? py::object(py::float_(sb.dv))
            : py::object(py::int_(sb.iv));
        return call_py_tensor("on_sub_ts_miss", py::make_tuple(
            wrap_tensor(self), py_b, wrap_scalar(alpha), valid ? wrap_key(key) : py::none()
        ));
    }
    if (try_rank1_2t(OP_SUB_TT, self, other, nullptr, sa, key, valid, sp, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_sub_tt_miss", py::make_tuple(
        wrap_tensor(self), wrap_tensor(other), wrap_scalar(alpha),
        valid ? wrap_key(key) : py::none(), py::int_(sp)
    ));
}

static inline bool partial_overlap(uint64_t a, uint64_t b, uint64_t bytes) noexcept {
    uint64_t diff = (a > b) ? (a - b) : (b - a);
    return diff > 0 && diff < bytes;
}

static at::Tensor& sub_out_backend_select(
    c10::DispatchKeySet ks,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Scalar& alpha,
    at::Tensor& out
) {
    if (a.is_cuda() && b.is_cuda() && out.is_cuda() &&
        a.device() == b.device() && a.device() == out.device() &&
        a.scalar_type() == c10::ScalarType::Int &&
        b.scalar_type() == c10::ScalarType::Int &&
        out.scalar_type() == c10::ScalarType::Int &&
        alpha.isIntegral(false) &&
        a.sizes() == b.sizes() && a.sizes() == out.sizes() &&
        a.is_contiguous() && b.is_contiguous() && out.is_contiguous() &&
        is_clean_tensor(a) && is_clean_tensor(b) && is_clean_tensor(out)) {
        int64_t av = alpha.toLong();
        if (av >= -2147483648LL && av <= 2147483647LL) {
            int64_t numel = out.numel();
            if (numel == 0) return out;
            uint64_t bytes = static_cast<uint64_t>(numel) * 4ULL;
            uint64_t pd = reinterpret_cast<uint64_t>(out.data_ptr());
            uint64_t pa = reinterpret_cast<uint64_t>(a.data_ptr());
            uint64_t pb = reinterpret_cast<uint64_t>(b.data_ptr());
            if (!partial_overlap(pd, pa, bytes) && !partial_overlap(pd, pb, bytes)) {
                ScalarVal sa = extract_scalar(alpha);
                PlanKey key;
                bool valid = false;
                uint8_t sp = 0;
                at::Tensor res;
                if (try_rank1_2t(OP_SUB_TT, a, b, &out, sa, key, valid, sp, res)) {
                    return out;
                }
                py::gil_scoped_acquire gil;
                call_py_tensor("on_sub_out_miss", py::make_tuple(
                    wrap_tensor(a), wrap_tensor(b), wrap_scalar(alpha), wrap_tensor(out),
                    valid ? wrap_key(key) : py::none(), py::int_(sp)
                ));
                return out;
            }
        }
    }
    return at::_ops::sub_out::redispatch(
        ks.remove(c10::DispatchKey::BackendSelect), a, b, alpha, out
    );
}

// =========================================================================
// Op 4: aten::clamp, aten::clamp_, aten::clamp.Tensor, aten::clamp_.Tensor
// =========================================================================

static at::Tensor clamp_impl(
    const at::Tensor& self,
    const std::optional<at::Scalar>& min_s,
    const std::optional<at::Scalar>& max_s,
    bool inplace
) {
    bool has_min = min_s.has_value();
    bool has_max = max_s.has_value();
    if (has_min || has_max) {
        uint8_t op_id = (has_min && has_max) ? OP_CLAMP_MINMAX : (has_min ? OP_CLAMP_MIN : OP_CLAMP_MAX);
        ScalarVal s0 = has_min ? extract_scalar(*min_s) : extract_scalar(*max_s);
        ScalarVal s1 = (has_min && has_max) ? extract_scalar(*max_s) : ScalarVal{};
        PlanKey key;
        bool valid = false;
        at::Tensor out;
        if (try_rank1_1t(op_id, self, inplace, s0, s1, key, valid, out)) {
            return out;
        }
        py::gil_scoped_acquire gil;
        return call_py_tensor("on_clamp_miss", py::make_tuple(
            wrap_tensor(self), wrap_opt_scalar(min_s), wrap_opt_scalar(max_s),
            py::bool_(inplace), py::int_(op_id), valid ? wrap_key(key) : py::none()
        ));
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_clamp_miss", py::make_tuple(
        wrap_tensor(self), py::none(), py::none(), py::bool_(inplace), py::int_(0), py::none()
    ));
}

static at::Tensor clamp_cuda(const at::Tensor& self, const std::optional<at::Scalar>& min_s, const std::optional<at::Scalar>& max_s) {
    return clamp_impl(self, min_s, max_s, false);
}

static at::Tensor& clamp__cuda(at::Tensor& self, const std::optional<at::Scalar>& min_s, const std::optional<at::Scalar>& max_s) {
    clamp_impl(self, min_s, max_s, true);
    return self;
}

static at::Tensor clamp_tensor_cuda(const at::Tensor& self, const std::optional<at::Tensor>& min_t, const std::optional<at::Tensor>& max_t) {
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_clamp_tensor_fallback", py::make_tuple(
        wrap_tensor(self), wrap_opt_tensor(min_t), wrap_opt_tensor(max_t), py::bool_(false)
    ));
}

static at::Tensor& clamp__tensor_cuda(at::Tensor& self, const std::optional<at::Tensor>& min_t, const std::optional<at::Tensor>& max_t) {
    py::gil_scoped_acquire gil;
    call_py_tensor("on_clamp_tensor_fallback", py::make_tuple(
        wrap_tensor(self), wrap_opt_tensor(min_t), wrap_opt_tensor(max_t), py::bool_(true)
    ));
    return self;
}

// =========================================================================
// Op 5: aten::floor_divide, aten::floor_divide.Scalar
// =========================================================================

static at::Tensor floor_divide_scalar_cuda(const at::Tensor& self, const at::Scalar& other) {
    ScalarVal s0 = extract_scalar(other);
    ScalarVal none_s;
    PlanKey key;
    bool valid = false;
    at::Tensor out;
    if (try_rank1_1t(OP_FLOORDIV_TS, self, false, s0, none_s, key, valid, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_binary_ts_miss", py::make_tuple(
        py::int_(static_cast<int>(OP_FLOORDIV_TS)), wrap_tensor(self), wrap_scalar(other),
        py::bool_(false), valid ? wrap_key(key) : py::none()
    ));
}

static at::Tensor floor_divide_tensor_cuda(const at::Tensor& self, const at::Tensor& other) {
    PlanKey key;
    bool valid = false;
    uint8_t sp = 0;
    at::Tensor out;
    if (!other.is_cuda() && other.dim() == 0 && is_real_fast_dtype(other.scalar_type()) &&
        cpu_scalar_promotes_same(self.scalar_type(), other.scalar_type())) {
        ScalarVal s0 = extract_cpu_0d_scalar(other);
        ScalarVal none_s;
        if (try_rank1_1t(OP_FLOORDIV_TS, self, false, s0, none_s, key, valid, out)) {
            return out;
        }
        py::gil_scoped_acquire gil;
        py::object py_b = (s0.kind == 1) ? py::object(py::bool_(s0.iv != 0))
            : (s0.kind == 5) ? py::object(py::float_(s0.dv))
            : py::object(py::int_(s0.iv));
        return call_py_tensor("on_binary_ts_miss", py::make_tuple(
            py::int_(static_cast<int>(OP_FLOORDIV_TS)), wrap_tensor(self), py_b,
            py::bool_(false), valid ? wrap_key(key) : py::none()
        ));
    }
    ScalarVal none_s;
    if (try_rank1_2t(OP_FLOORDIV_TT, self, other, nullptr, none_s, key, valid, sp, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_binary_tt_miss", py::make_tuple(
        py::int_(static_cast<int>(OP_FLOORDIV_TT)), wrap_tensor(self), wrap_tensor(other),
        py::bool_(false), valid ? wrap_key(key) : py::none(), py::int_(sp)
    ));
}

// =========================================================================
// Op 6: aten::ge, aten::lt, aten::div_, aten::remainder, aten::bitwise_and, aten::bitwise_not
// =========================================================================

static at::Tensor generic_binary_ts(uint8_t op_id, const at::Tensor& self, const at::Scalar& other, bool inplace) {
    ScalarVal s0 = extract_scalar(other);
    ScalarVal none_s;
    PlanKey key;
    bool valid = false;
    at::Tensor out;
    if (try_rank1_1t(op_id, self, inplace, s0, none_s, key, valid, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_binary_ts_miss", py::make_tuple(
        py::int_(op_id), wrap_tensor(self), wrap_scalar(other),
        py::bool_(inplace), valid ? wrap_key(key) : py::none()
    ));
}

static at::Tensor generic_binary_tt(uint8_t op_id_tt, uint8_t op_id_ts, const at::Tensor& self, const at::Tensor& other, bool inplace) {
    PlanKey key;
    bool valid = false;
    uint8_t sp = 0;
    at::Tensor out;
    if (op_id_ts != 255 && !other.is_cuda() && other.dim() == 0 && is_real_fast_dtype(other.scalar_type()) &&
        cpu_scalar_promotes_same(self.scalar_type(), other.scalar_type())) {
        ScalarVal s0 = extract_cpu_0d_scalar(other);
        ScalarVal none_s;
        if (try_rank1_1t(op_id_ts, self, inplace, s0, none_s, key, valid, out)) {
            return out;
        }
        py::gil_scoped_acquire gil;
        py::object py_b = (s0.kind == 1) ? py::object(py::bool_(s0.iv != 0))
            : (s0.kind == 5) ? py::object(py::float_(s0.dv))
            : py::object(py::int_(s0.iv));
        return call_py_tensor("on_binary_ts_miss", py::make_tuple(
            py::int_(op_id_ts), wrap_tensor(self), py_b,
            py::bool_(inplace), valid ? wrap_key(key) : py::none()
        ));
    }
    ScalarVal none_s;
    if (try_rank1_2t(op_id_tt, self, other, inplace ? &self : nullptr, none_s, key, valid, sp, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_binary_tt_miss", py::make_tuple(
        py::int_(op_id_tt), wrap_tensor(self), wrap_tensor(other),
        py::bool_(inplace), valid ? wrap_key(key) : py::none(), py::int_(sp)
    ));
}

static at::Tensor ge_scalar_cuda(const at::Tensor& self, const at::Scalar& other) {
    return generic_binary_ts(OP_GE_TS, self, other, false);
}
static at::Tensor ge_tensor_cuda(const at::Tensor& self, const at::Tensor& other) {
    return generic_binary_tt(OP_GE_TT, OP_GE_TS, self, other, false);
}
static at::Tensor lt_scalar_cuda(const at::Tensor& self, const at::Scalar& other) {
    return generic_binary_ts(OP_LT_TS, self, other, false);
}
static at::Tensor lt_tensor_cuda(const at::Tensor& self, const at::Tensor& other) {
    return generic_binary_tt(OP_LT_TT, OP_LT_TS, self, other, false);
}
static at::Tensor& div__scalar_cuda(at::Tensor& self, const at::Scalar& other) {
    generic_binary_ts(OP_TRUEDIV_TS, self, other, true);
    return self;
}
static at::Tensor& div__tensor_cuda(at::Tensor& self, const at::Tensor& other) {
    generic_binary_tt(OP_TRUEDIV_TT, OP_TRUEDIV_TS, self, other, true);
    return self;
}
static at::Tensor& div__scalar_mode_cuda(at::Tensor& self, const at::Scalar& other, std::optional<c10::string_view> mode) {
    py::gil_scoped_acquire gil;
    call_py_tensor("on_div_mode_fallback", py::make_tuple(
        wrap_tensor(self), wrap_scalar(other),
        mode.has_value() ? py::object(py::str(mode->data(), mode->size())) : py::none(),
        py::bool_(true)
    ));
    return self;
}
static at::Tensor& div__tensor_mode_cuda(at::Tensor& self, const at::Tensor& other, std::optional<c10::string_view> mode) {
    py::gil_scoped_acquire gil;
    call_py_tensor("on_div_mode_fallback", py::make_tuple(
        wrap_tensor(self), wrap_tensor(other),
        mode.has_value() ? py::object(py::str(mode->data(), mode->size())) : py::none(),
        py::bool_(false)
    ));
    return self;
}
static at::Tensor remainder_scalar_cuda(const at::Tensor& self, const at::Scalar& other) {
    return generic_binary_ts(OP_REMAINDER_TS, self, other, false);
}
static at::Tensor remainder_tensor_cuda(const at::Tensor& self, const at::Tensor& other) {
    return generic_binary_tt(OP_REMAINDER_TT, OP_REMAINDER_TS, self, other, false);
}
static at::Tensor remainder_scalar_tensor_cuda(const at::Scalar& self, const at::Tensor& other) {
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_remainder_st_fallback", py::make_tuple(wrap_scalar(self), wrap_tensor(other)));
}
static at::Tensor bitwise_and_scalar_cuda(const at::Tensor& self, const at::Scalar& other) {
    return generic_binary_ts(OP_BITWISE_AND_TS, self, other, false);
}
static at::Tensor bitwise_and_tensor_cuda(const at::Tensor& self, const at::Tensor& other) {
    return generic_binary_tt(OP_BITWISE_AND_TT, OP_BITWISE_AND_TS, self, other, false);
}
static at::Tensor bitwise_and_scalar_tensor_cuda(const at::Scalar& self, const at::Tensor& other) {
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_bitwise_and_st_fallback", py::make_tuple(wrap_scalar(self), wrap_tensor(other)));
}
static at::Tensor bitwise_not_cuda(const at::Tensor& self) {
    ScalarVal none_s;
    PlanKey key;
    bool valid = false;
    at::Tensor out;
    if (try_rank1_1t(OP_BITWISE_NOT, self, false, none_s, none_s, key, valid, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_bitwise_not_miss", py::make_tuple(
        wrap_tensor(self), valid ? wrap_key(key) : py::none()
    ));
}

// =========================================================================
// Op 7: aten::masked_fill_.Scalar & aten::masked_fill_.Tensor
// =========================================================================

static at::Tensor& masked_fill__scalar_cuda(at::Tensor& self, const at::Tensor& mask, const at::Scalar& value) {
    ScalarVal sv = extract_scalar(value);
    PlanKey key;
    bool valid = false;
    uint8_t sp = 0;
    at::Tensor out;
    if (mask.scalar_type() == c10::ScalarType::Bool && mask.sizes() == self.sizes() &&
        try_rank1_2t(OP_MASKED_FILL, self, mask, &self, sv, key, valid, sp, out)) {
        return self;
    }
    py::gil_scoped_acquire gil;
    call_py_tensor("on_masked_fill_miss", py::make_tuple(
        wrap_tensor(self), wrap_tensor(mask), wrap_scalar(value),
        valid ? wrap_key(key) : py::none(), py::int_(sp)
    ));
    return self;
}

static at::Tensor& masked_fill__tensor_cuda(at::Tensor& self, const at::Tensor& mask, const at::Tensor& value) {
    if (!value.is_cuda() && value.dim() == 0 && is_real_fast_dtype(value.scalar_type())) {
        ScalarVal sv = extract_cpu_0d_scalar(value);
        PlanKey key;
        bool valid = false;
        uint8_t sp = 0;
        at::Tensor out;
        if (mask.scalar_type() == c10::ScalarType::Bool && mask.sizes() == self.sizes() &&
            try_rank1_2t(OP_MASKED_FILL, self, mask, &self, sv, key, valid, sp, out)) {
            return self;
        }
    }
    py::gil_scoped_acquire gil;
    call_py_tensor("on_masked_fill_tensor_fallback", py::make_tuple(
        wrap_tensor(self), wrap_tensor(mask), wrap_tensor(value)
    ));
    return self;
}

// =========================================================================
// Op 8: aten::where (self, self_out, ScalarSelf, ScalarOther)
// =========================================================================

static bool get_cached_cuda_scalar(const at::Scalar& s, c10::ScalarType dt, int8_t dev_idx, at::Tensor& out) {
    ScalarVal sv = extract_scalar(s);
    if (sv.kind == 7) return false;
    uint64_t bits = 0;
    if (sv.kind == 5) {
        std::memcpy(&bits, &sv.dv, sizeof(double));
    } else {
        bits = static_cast<uint64_t>(sv.iv);
    }
    ScalarTensorKey sk{dev_idx, static_cast<int8_t>(dt), sv.kind, bits};
    {
        std::lock_guard<std::mutex> lk(g_scalar_mu);
        auto it = g_scalar_cache.find(sk);
        if (it != g_scalar_cache.end()) {
            out = it->second;
            return true;
        }
    }
    // Check if stream is capturing before allocating persistent cached tensor
    mcStream_t stream = reinterpret_cast<mcStream_t>(c10::cuda::getCurrentCUDAStream(dev_idx).stream());
    mcStreamCaptureStatus cap = mcStreamCaptureStatusNone;
    if (mcStreamIsCapturing(stream, &cap) == mcSuccess && cap != mcStreamCaptureStatusNone) {
        return false;
    }
    auto opts = at::TensorOptions().dtype(dt).device(c10::Device(c10::kCUDA, dev_idx));
    at::Tensor t = at::scalar_tensor(s, opts);
    {
        std::lock_guard<std::mutex> lk(g_scalar_mu);
        if (g_scalar_cache.size() < 256) {
            g_scalar_cache.emplace(sk, t);
        }
    }
    out = std::move(t);
    return true;
}

static at::Tensor where_self_cuda(const at::Tensor& cond, const at::Tensor& self, const at::Tensor& other) {
    PlanKey key;
    bool valid = false;
    uint8_t sp = 0;
    at::Tensor out;
    if (cond.scalar_type() == c10::ScalarType::Bool && self.scalar_type() == other.scalar_type() &&
        try_rank1_3t(OP_WHERE_TTT, cond, self, other, nullptr, key, valid, sp, out)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_where_miss", py::make_tuple(
        wrap_tensor(cond), wrap_tensor(self), wrap_tensor(other), py::none(),
        valid ? wrap_key(key) : py::none(), py::int_(sp)
    ));
}

static at::Tensor& where_self_out_cuda(const at::Tensor& cond, const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
    PlanKey key;
    bool valid = false;
    uint8_t sp = 0;
    at::Tensor res;
    if (cond.scalar_type() == c10::ScalarType::Bool && self.scalar_type() == other.scalar_type() &&
        try_rank1_3t(OP_WHERE_TTT, cond, self, other, &out, key, valid, sp, res)) {
        return out;
    }
    py::gil_scoped_acquire gil;
    call_py_tensor("on_where_miss", py::make_tuple(
        wrap_tensor(cond), wrap_tensor(self), wrap_tensor(other), wrap_tensor(out),
        valid ? wrap_key(key) : py::none(), py::int_(sp)
    ));
    return out;
}

static at::Tensor where_scalar_other_cuda(const at::Tensor& cond, const at::Tensor& self, const at::Scalar& other) {
    if (cond.is_cuda() && self.is_cuda() && cond.device() == self.device() &&
        cond.scalar_type() == c10::ScalarType::Bool &&
        (c10::isFloatingType(self.scalar_type()) || (other.isIntegral(false) && c10::isIntegralType(self.scalar_type(), false)))) {
        at::Tensor b_t;
        if (get_cached_cuda_scalar(other, self.scalar_type(), static_cast<int8_t>(self.get_device()), b_t)) {
            return where_self_cuda(cond, self, b_t);
        }
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_where_scalar_other_fallback", py::make_tuple(
        wrap_tensor(cond), wrap_tensor(self), wrap_scalar(other)
    ));
}

static at::Tensor where_scalar_self_cuda(const at::Tensor& cond, const at::Scalar& self, const at::Tensor& other) {
    if (cond.is_cuda() && other.is_cuda() && cond.device() == other.device() &&
        cond.scalar_type() == c10::ScalarType::Bool &&
        (c10::isFloatingType(other.scalar_type()) || (self.isIntegral(false) && c10::isIntegralType(other.scalar_type(), false)))) {
        at::Tensor a_t;
        if (get_cached_cuda_scalar(self, other.scalar_type(), static_cast<int8_t>(other.get_device()), a_t)) {
            return where_self_cuda(cond, a_t, other);
        }
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_where_scalar_self_fallback", py::make_tuple(
        wrap_tensor(cond), wrap_scalar(self), wrap_tensor(other)
    ));
}

// =========================================================================
// Op 9: aten::index.Tensor (1D fastpath -> _index_jit_function!)
// =========================================================================

static at::Tensor index_tensor_cuda(const at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices) {
    if (self.is_cuda() && self.dim() == 1 && indices.size() == 1 && is_clean_tensor(self)) {
        const auto& opt_idx = indices.get(0);
        if (opt_idx.has_value()) {
            const at::Tensor& idx = *opt_idx;
            auto idt = idx.scalar_type();
            if (idx.is_cuda() && idx.device() == self.device() && idx.dim() == 1 &&
                (idt == c10::ScalarType::Long || idt == c10::ScalarType::Int) &&
                is_clean_tensor(idx)) {
                int64_t in_s0 = self.size(0);
                int64_t m = idx.size(0);
                if (in_s0 == 0 || m == 0) {
                    return at::empty({m}, self.options());
                }
                int64_t in_st0 = self.stride(0);
                int64_t idx_st0 = idx.stride(0);
                int8_t dev_idx = static_cast<int8_t>(self.get_device());
                at::Tensor out = at::empty({m}, self.options());

                uint64_t p_in = reinterpret_cast<uint64_t>(self.data_ptr());
                uint64_t p_idx = reinterpret_cast<uint64_t>(idx.data_ptr());
                uint64_t p_out = reinterpret_cast<uint64_t>(out.data_ptr());

                uint64_t k0 = static_cast<uint64_t>(OP_INDEX_1D)
                    | (static_cast<uint64_t>(dev_idx & 0x0F) << 6)
                    | (static_cast<uint64_t>(static_cast<uint8_t>(self.scalar_type()) & 0x1F) << 11)
                    | (static_cast<uint64_t>(static_cast<uint8_t>(idt) & 0x1F) << 16)
                    | (static_cast<uint64_t>((p_in & 15) == 0 ? 1 : 0) << 34)
                    | (static_cast<uint64_t>((p_idx & 15) == 0 ? 1 : 0) << 35)
                    | (static_cast<uint64_t>((p_out & 15) == 0 ? 1 : 0) << 36);
                uint64_t k1 = 0
                    | (static_cast<uint64_t>(in_s0 == 1 ? 1 : 0) << 0)
                    | (static_cast<uint64_t>((in_s0 & 15) == 0 ? 1 : 0) << 1)
                    | (static_cast<uint64_t>(m == 1 ? 1 : 0) << 2)
                    | (static_cast<uint64_t>((m & 15) == 0 ? 1 : 0) << 3)
                    | (static_cast<uint64_t>(in_st0 == 1 ? 1 : 0) << 4)
                    | (static_cast<uint64_t>((in_st0 & 15) == 0 ? 1 : 0) << 5)
                    | (static_cast<uint64_t>(idx_st0 == 1 ? 1 : 0) << 6)
                    | (static_cast<uint64_t>((idx_st0 & 15) == 0 ? 1 : 0) << 7);
                PlanKey key{k0, k1};
                LaunchPlan plan;
                if (lookup_plan(key, plan)) {
                    int32_t b0 = static_cast<int32_t>(plan.extra_b0);
                    int32_t gx = static_cast<int32_t>((m + b0 - 1) / b0);
                    ScalarVal none_s;
                    exec_plan(plan, dev_idx, gx, 1, 1, p_in, p_idx, 0, p_out,
                              none_s, none_s, m, 0, 0, in_s0, m, in_st0, idx_st0);
                    return out;
                }
                py::gil_scoped_acquire gil;
                return call_py_tensor("on_index_1d_miss", py::make_tuple(
                    wrap_tensor(self), wrap_tensor(idx), wrap_tensor(out), wrap_key(key)
                ));
            }
        }
    }
    py::gil_scoped_acquire gil;
    py::list py_idx;
    for (size_t i = 0; i < indices.size(); ++i) {
        py_idx.append(wrap_opt_tensor(indices.get(i)));
    }
    return call_py_tensor("on_index_fallback", py::make_tuple(wrap_tensor(self), py_idx));
}

// =========================================================================
// Op 10: aten::index_select (1D & 2D dim=0 fastpath!)
// =========================================================================

static at::Tensor index_select_cuda(const at::Tensor& self, int64_t dim, const at::Tensor& index) {
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    if (self.is_cuda() && index.is_cuda() && self.device() == index.device() &&
        dim == 0 && (ndim == 1 || ndim == 2) &&
        index.dim() <= 1 && is_clean_tensor(self) && is_clean_tensor(index) &&
        self.is_contiguous() && index.is_contiguous()) {
        int64_t index_len = index.numel();
        int8_t dev_idx = static_cast<int8_t>(self.get_device());
        if (index_len == 0) {
            if (ndim == 2) return at::empty({0, self.size(1)}, self.options());
            return at::empty({0}, self.options());
        }
        if (ndim == 2) {
            int64_t N = self.size(0);
            int64_t M = self.size(1);
            int64_t block = std::min<int64_t>(next_pow2_i64(M), 4096);
            at::Tensor out = at::empty({index_len, M}, self.options());
            uint64_t p_in = reinterpret_cast<uint64_t>(self.data_ptr());
            uint64_t p_out = reinterpret_cast<uint64_t>(out.data_ptr());
            uint64_t p_idx = reinterpret_cast<uint64_t>(index.data_ptr());
            uint64_t k0 = static_cast<uint64_t>(OP_INDEX_SEL_2D)
                | (static_cast<uint64_t>(dev_idx & 0x0F) << 6)
                | (static_cast<uint64_t>(static_cast<uint8_t>(self.scalar_type()) & 0x1F) << 11)
                | (static_cast<uint64_t>(static_cast<uint8_t>(index.scalar_type()) & 0x1F) << 16)
                | (static_cast<uint64_t>((p_in & 15) == 0 ? 1 : 0) << 34)
                | (static_cast<uint64_t>((p_out & 15) == 0 ? 1 : 0) << 35)
                | (static_cast<uint64_t>((p_idx & 15) == 0 ? 1 : 0) << 36)
                | (static_cast<uint64_t>(log2_pow2(block) & 0x0F) << 38);
            uint64_t k1 = 0
                | (static_cast<uint64_t>(M == 1 ? 1 : 0) << 0)
                | (static_cast<uint64_t>((M & 15) == 0 ? 1 : 0) << 1)
                | (static_cast<uint64_t>(N == 1 ? 1 : 0) << 2)
                | (static_cast<uint64_t>((N & 15) == 0 ? 1 : 0) << 3);
            PlanKey key{k0, k1};
            LaunchPlan plan;
            if (lookup_plan(key, plan)) {
                ScalarVal none_s;
                exec_plan(plan, dev_idx, static_cast<int32_t>(index_len), 1, 1,
                          p_in, p_idx, 0, p_out, none_s, none_s, index_len, 0, 0, M, N, 0, 0);
                return out;
            }
            py::gil_scoped_acquire gil;
            return call_py_tensor("on_index_sel_2d_miss", py::make_tuple(
                wrap_tensor(self), wrap_tensor(index), wrap_tensor(out),
                py::int_(block), wrap_key(key)
            ));
        } else {
            int64_t N = self.size(0);
            int64_t bn = std::min<int64_t>(std::max<int64_t>(32, next_pow2_i64(index_len)), 512);
            int32_t gy = static_cast<int32_t>((index_len + bn - 1) / bn);
            at::Tensor out = at::empty({index_len}, self.options());
            uint64_t p_in = reinterpret_cast<uint64_t>(self.data_ptr());
            uint64_t p_out = reinterpret_cast<uint64_t>(out.data_ptr());
            uint64_t p_idx = reinterpret_cast<uint64_t>(index.data_ptr());
            uint64_t k0 = static_cast<uint64_t>(OP_INDEX_SEL_1D)
                | (static_cast<uint64_t>(dev_idx & 0x0F) << 6)
                | (static_cast<uint64_t>(static_cast<uint8_t>(self.scalar_type()) & 0x1F) << 11)
                | (static_cast<uint64_t>(static_cast<uint8_t>(index.scalar_type()) & 0x1F) << 16)
                | (static_cast<uint64_t>((p_in & 15) == 0 ? 1 : 0) << 34)
                | (static_cast<uint64_t>((p_out & 15) == 0 ? 1 : 0) << 35)
                | (static_cast<uint64_t>((p_idx & 15) == 0 ? 1 : 0) << 36)
                | (static_cast<uint64_t>(log2_pow2(bn) & 0x0F) << 38);
            uint64_t k1 = 0
                | (static_cast<uint64_t>(N == 1 ? 1 : 0) << 0)
                | (static_cast<uint64_t>((N & 15) == 0 ? 1 : 0) << 1)
                | (static_cast<uint64_t>(index_len == 1 ? 1 : 0) << 2)
                | (static_cast<uint64_t>((index_len & 15) == 0 ? 1 : 0) << 3);
            PlanKey key{k0, k1};
            LaunchPlan plan;
            if (lookup_plan(key, plan)) {
                ScalarVal none_s;
                exec_plan(plan, dev_idx, 1, gy, 1,
                          p_in, p_idx, 0, p_out, none_s, none_s, index_len, 0, 0, 1, N, 0, 0);
                return out;
            }
            py::gil_scoped_acquire gil;
            return call_py_tensor("on_index_sel_1d_miss", py::make_tuple(
                wrap_tensor(self), wrap_tensor(index), wrap_tensor(out),
                py::int_(bn), wrap_key(key)
            ));
        }
    }
    py::gil_scoped_acquire gil;
    return call_py_tensor("on_index_sel_fallback", py::make_tuple(
        wrap_tensor(self), py::int_(dim), wrap_tensor(index)
    ));
}

// =========================================================================
// Python Management API
// =========================================================================

static void set_handler(py::object handler) {
    Py_XDECREF(g_py_handler);
    g_py_handler = handler.inc_ref().ptr();
}

static void set_bptr(int op_id, int val) {
    if (op_id >= 0 && op_id < kMaxOps) {
        g_bptr[op_id].store(val ? 1 : 0, std::memory_order_relaxed);
    }
}

static void register_plan(
    uint64_t k0, uint64_t k1,
    uint64_t func_ptr,
    int32_t num_warps,
    int32_t shared_mem,
    int8_t out_dtype,
    uint16_t extra_b0,
    uint16_t extra_b1,
    const std::vector<std::tuple<uint8_t, uint8_t, int64_t>>& arg_descs
) {
    TORCH_CHECK(arg_descs.size() <= kMaxArgs, "Too many kernel args: ", arg_descs.size());
    LaunchPlan plan;
    plan.func = reinterpret_cast<mcFunction_t>(func_ptr);
    plan.num_warps = num_warps;
    plan.shared_mem = shared_mem;
    plan.out_dtype = out_dtype;
    plan.n_args = static_cast<uint8_t>(arg_descs.size());
    plan.extra_b0 = extra_b0;
    plan.extra_b1 = extra_b1;
    for (size_t i = 0; i < arg_descs.size(); ++i) {
        plan.args[i] = ArgDesc{
            std::get<0>(arg_descs[i]),
            std::get<1>(arg_descs[i]),
            std::get<2>(arg_descs[i])
        };
    }
    std::lock_guard<std::mutex> lk(g_plan_mu);
    g_plans[PlanKey{k0, k1}] = plan;
}

static void clear_caches() {
    {
        std::lock_guard<std::mutex> lk(g_plan_mu);
        g_plans.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_scalar_mu);
        g_scalar_cache.clear();
    }
    Py_XDECREF(g_py_handler);
    g_py_handler = nullptr;
}

static py::dict get_stats() {
    py::dict d;
    d["hits"] = g_hits.load(std::memory_order_relaxed);
    d["misses"] = g_misses.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_plan_mu);
        d["plans"] = g_plans.size();
    }
    {
        std::lock_guard<std::mutex> lk(g_scalar_mu);
        d["scalars"] = g_scalar_cache.size();
    }
    return d;
}

static int tensor_dtype_id(const at::Tensor& t) {
    return static_cast<int>(static_cast<int8_t>(t.scalar_type()));
}

static void init_defaults() {
    for (int i = 0; i < kMaxOps; ++i) {
        g_bptr[i].store(1, std::memory_order_relaxed);
    }
}

}  // namespace dsv4_cpp

TORCH_LIBRARY_IMPL(aten, CUDA, m) {
    m.impl("copy_", dsv4_cpp::copy__cuda);
    m.impl("fill_.Scalar", dsv4_cpp::fill__scalar_cuda);
    m.impl("fill_.Tensor", dsv4_cpp::fill__tensor_cuda);
    m.impl("add.Tensor", dsv4_cpp::add_tensor_cuda);
    m.impl("sub.Tensor", dsv4_cpp::sub_tensor_cuda);
    m.impl("clamp", dsv4_cpp::clamp_cuda);
    m.impl("clamp_", dsv4_cpp::clamp__cuda);
    m.impl("clamp.Tensor", dsv4_cpp::clamp_tensor_cuda);
    m.impl("clamp_.Tensor", dsv4_cpp::clamp__tensor_cuda);
    m.impl("floor_divide", dsv4_cpp::floor_divide_tensor_cuda);
    m.impl("floor_divide.Scalar", dsv4_cpp::floor_divide_scalar_cuda);
    m.impl("ge.Scalar", dsv4_cpp::ge_scalar_cuda);
    m.impl("ge.Tensor", dsv4_cpp::ge_tensor_cuda);
    m.impl("lt.Scalar", dsv4_cpp::lt_scalar_cuda);
    m.impl("lt.Tensor", dsv4_cpp::lt_tensor_cuda);
    m.impl("div_.Scalar", dsv4_cpp::div__scalar_cuda);
    m.impl("div_.Tensor", dsv4_cpp::div__tensor_cuda);
    m.impl("div_.Scalar_mode", dsv4_cpp::div__scalar_mode_cuda);
    m.impl("div_.Tensor_mode", dsv4_cpp::div__tensor_mode_cuda);
    m.impl("remainder.Scalar", dsv4_cpp::remainder_scalar_cuda);
    m.impl("remainder.Tensor", dsv4_cpp::remainder_tensor_cuda);
    m.impl("remainder.Scalar_Tensor", dsv4_cpp::remainder_scalar_tensor_cuda);
    m.impl("bitwise_and.Scalar", dsv4_cpp::bitwise_and_scalar_cuda);
    m.impl("bitwise_and.Tensor", dsv4_cpp::bitwise_and_tensor_cuda);
    m.impl("bitwise_and.Scalar_Tensor", dsv4_cpp::bitwise_and_scalar_tensor_cuda);
    m.impl("bitwise_not", dsv4_cpp::bitwise_not_cuda);
    m.impl("masked_fill_.Scalar", dsv4_cpp::masked_fill__scalar_cuda);
    m.impl("masked_fill_.Tensor", dsv4_cpp::masked_fill__tensor_cuda);
    m.impl("where.self", dsv4_cpp::where_self_cuda);
    m.impl("where.self_out", dsv4_cpp::where_self_out_cuda);
    m.impl("where.ScalarSelf", dsv4_cpp::where_scalar_self_cuda);
    m.impl("where.ScalarOther", dsv4_cpp::where_scalar_other_cuda);
    m.impl("index.Tensor", dsv4_cpp::index_tensor_cuda);
    m.impl("index_select", dsv4_cpp::index_select_cuda);
}

TORCH_LIBRARY_IMPL(aten, BackendSelect, m) {
    m.impl("sub.out", dsv4_cpp::sub_out_backend_select);
}

PYBIND11_MODULE(ds_cpp_dispatch, m) {
    dsv4_cpp::init_defaults();
    m.def("set_handler", &dsv4_cpp::set_handler);
    m.def("set_bptr", &dsv4_cpp::set_bptr);
    m.def("register_plan", &dsv4_cpp::register_plan);
    m.def("clear_caches", &dsv4_cpp::clear_caches);
    m.def("get_stats", &dsv4_cpp::get_stats);
    m.def("tensor_dtype_id", &dsv4_cpp::tensor_dtype_id);
}
