# SPDX-License-Identifier: Apache-2.0
"""MiMo Omni C550 adapters. Installation is transactional and owned by one worker."""
import contextvars
import math
import os
import types
from contextlib import ExitStack
from functools import wraps
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

def bind(stack, obj, key, value):
    before = vars(obj)
    inherited = key not in before
    prior = before.get(key)

    def release():
        if vars(obj).get(key) is not value:
            return
        if inherited:
            delattr(obj, key)
        else:
            setattr(obj, key, prior)
    stack.callback(release)
    setattr(obj, key, value)

def _check(q, k, v, w):
    if w != 64 or q.ndim != 3 or k.ndim != 3 or (v.ndim != 3) or (not q.shape[0]) or (not k.shape[1]) or q.shape[1] % k.shape[1] or (k.shape[1] != v.shape[1]) or (k.shape[0] != v.shape[0]) or (k.shape[0] != q.shape[0]) or (q.shape[-1] != k.shape[-1]) or (q.dtype != k.dtype) or (q.dtype != v.dtype) or (not q.device == k.device == v.device):
        raise ValueError('unsupported MiMo ViT head or sequence layout')

def local(q, k, v, w, scale):
    _check(q, k, v, w)
    n, h, _ = q.shape
    p = h // k.shape[1]

    def expand(z):
        return z.repeat_interleave(p, dim=1).transpose(0, 1).unsqueeze(0)
    keys, values = (expand(k), expand(v))
    idx = torch.arange(n, dtype=torch.long, device=q.device)
    blocks = []
    for base in range(0, n, 16):
        stop = min(n, base + 16)
        start = max(0, stop - 16)
        support = (idx[start:stop, None] - idx[None, :]).abs() <= w
        res = F.scaled_dot_product_attention(q[start:stop].transpose(0, 1).unsqueeze(0), keys, values, attn_mask=support, dropout_p=0.0, is_causal=False, scale=scale)
        blocks.append(res.squeeze(0).transpose(0, 1)[base - start:])
    return torch.cat(blocks, dim=0)

def separate(q, k, v, offsets, w, scale):
    if not offsets or offsets[0] != 0 or offsets[-1] != q.shape[0] or any((x >= y for x, y in zip(offsets, offsets[1:]))):
        raise ValueError('invalid cumulative sequence lengths')
    outputs = []
    for left, right in zip(offsets, offsets[1:]):
        parts = (q[left:right], k[left:right], v[left:right])
        segment = local(*parts, w, scale)
        outputs.append(segment)
    return torch.cat(outputs, dim=0)

def bounds(offsets, total, maximum):
    if not offsets or offsets[0] != 0 or offsets[-1] != total or (len(offsets) < 2):
        raise ValueError('audio packing endpoints')
    spans = list(zip(offsets, offsets[1:]))
    if any((u >= v for u, v in spans)) or max((v - u for u, v in spans)) != maximum:
        raise ValueError('audio packed lengths')
    return spans

def mask(n, first, stop, left, right, causal, device):
    import torch
    if left < -1 or right < -1:
        raise ValueError('window')
    if left < 0 and right < 0 and (not causal):
        return None
    i = torch.arange(first, stop, dtype=torch.long, device=device).view(-1, 1)
    j = torch.arange(n, dtype=torch.long, device=device).view(1, -1)
    keep = (i >= 0) & (j >= 0)
    if left >= 0:
        keep = keep & (j >= i - left)
    if right >= 0:
        keep = keep & (j <= i + right)
    if causal:
        keep = keep & (i >= j)
    return keep

def packed(q, k, v, cu, maxlen, causal, window, chunk=256, *, bmm=None):
    import torch
    if bmm is None:
        bmm = torch.bmm
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 3 or (not q.dtype == k.dtype == v.dtype) or (cu.ndim != 1) or (cu.dtype != torch.int32):
        raise ValueError('unexpected audio QKV')
    spans = bounds(cu.tolist(), q.size(0), maxlen)
    left, right = map(int, window)
    result = torch.empty_like(q)
    alpha = 1 / math.sqrt(q.size(-1))
    for a, b in spans:
        n = b - a
        Q, K, V = [t[a:b].transpose(0, 1).float().contiguous() for t in (q, k, v)]
        for i in range(0, n, chunk):
            e = min(i + chunk, n)
            m = mask(n, i, e, left, right, causal, q.device)
            weights = bmm(Q[:, i:e], K.transpose(1, 2)) * alpha
            if m is not None:
                weights = weights.masked_fill(~m[None, :, :], float('-inf'))
            y = bmm(torch.ops.aten._safe_softmax.default(weights, -1, None), V)
            result[a + i:a + e].copy_(y.transpose(0, 1))
    return result

class LocalSmallK(TorchDispatchMode):

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func not in (torch.ops.aten.bmm.default, torch.ops.aten.bmm.out):
            return func(*args, **kw)
        a, b = args[:2]
        if a.ndim != 3 or b.ndim != 3 or a.size(0) != b.size(0) or (a.size(-1) != b.size(1)) or (a.size(-1) not in range(1, 16)):
            return func(*args, **kw)
        if a.dtype != b.dtype or a.device != b.device or a.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError('unsupported small audio bmm')
        if set(kw) - {'out'}:
            raise RuntimeError('unexpected small audio bmm keywords')
        B, M, K = a.shape
        N = b.size(-1)
        if min(B, M, N) < 1:
            raise ValueError('empty audio bmm')
        if K == 1:
            y = a * b
        else:
            az = a.new_zeros((B, max(32, M), 16))
            bz = b.new_zeros((B, 16, max(32, N)))
            az[:, :M, :K].copy_(a)
            bz[:, :K, :N].copy_(b)
            y = torch.bmm(az, bz)[:, :M, :N].contiguous()
        if 'out' in kw:
            z = kw['out']
            if z.dtype != y.dtype or z.device != y.device or z.shape != y.shape:
                raise RuntimeError('invalid bmm output')
            z.copy_(y)
            return z
        return y

def bind_rotary(local, qwen, stack):
    rotary = local.rotary_emb

    @torch.no_grad()
    @qwen.dynamic_rope_update
    def outer(self, x, position_ids):
        inv = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        pos = position_ids[:, None, :].float()
        typ = x.device.type if isinstance(x.device.type, str) and x.device.type != 'mps' else 'cpu'
        with qwen.maybe_autocast(device_type=typ, enabled=False):
            freq = (inv * pos).transpose(1, 2)
            emb = torch.cat((freq, freq), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return (cos.to(dtype=x.dtype), sin.to(dtype=x.dtype))
    bind(stack, rotary, 'forward', types.MethodType(outer, rotary))

def expand_keys(q, k, v, mask, causal):
    n = q.shape[-2]
    if not (1 <= n < 16 and q.shape == k.shape == v.shape and (q.size(-1) >= 16)):
        raise RuntimeError('unexpected local audio geometry')
    if mask is None:
        i = torch.arange(n, dtype=torch.long, device=q.device)
        mask = (i[:, None] >= i[None, :] if causal else torch.ones((n, n), device=q.device, dtype=torch.bool))[None, None]
    if mask.size(-1) != n or mask.size(-2) not in (1, n):
        raise RuntimeError('audio local mask dimensions')

    def padded(x):
        full = x.new_zeros((*x.shape[:-2], 16, x.size(-1)))
        full[..., :n, :].copy_(x.contiguous())
        return full
    full = mask.new_full((*mask.shape[:-1], 16), False if mask.dtype == torch.bool else float('-inf'))
    full[..., :n].copy_(mask.contiguous())
    return (padded(k), padded(v), full)

def bind_sdpa(local, qwen, stack):

    class Scoped:

        def get_interface(self, name, default):
            base = qwen.ALL_ATTENTION_FUNCTIONS.get_interface(name, default)
            if name != 'sdpa':
                raise RuntimeError('unexpected Qwen2 backend ' + str(name))

            def call(module, q, k, v, attention_mask, **kw):
                if k.size(-2) >= 16:
                    return base(module, q, k, v, attention_mask, **kw)
                if module.num_key_value_groups != 1 or kw.get('dropout', 0) != 0:
                    raise RuntimeError('unexpected GQA/dropout')
                causal = kw.get('is_causal')
                if causal is None:
                    causal = getattr(module, 'is_causal', True)
                causal = bool(q.size(-2) > 1 and attention_mask is None and causal)
                kk, vv, attn = expand_keys(q, k, v, attention_mask, causal)
                kw['is_causal'] = False
                out, weights = base(module, q.contiguous(), kk, vv, attn, **kw)
                return (out, weights)
            return call
    base = qwen.Qwen2Attention.forward
    if 'ALL_ATTENTION_FUNCTIONS' not in base.__code__.co_names:
        raise RuntimeError('Qwen2 interface changed')
    wrapped = types.FunctionType(base.__code__, dict(base.__globals__, ALL_ATTENTION_FUNCTIONS=Scoped()), base.__name__, base.__defaults__, base.__closure__)
    wrapped.__kwdefaults__ = base.__kwdefaults__
    layers = [i for i in local.modules() if type(i) is qwen.Qwen2Attention]
    if not layers:
        raise RuntimeError('no local attention modules')
    for layer in layers:
        bind(stack, layer, 'forward', types.MethodType(wrapped, layer))
    return len(layers)

def rows(fn, q, k, v, scale, enable_gqa, block=512):
    import torch
    if q.ndim != 4 or q.shape[1] <= block:
        return fn(q, k, v, scale=scale, enable_gqa=enable_gqa)
    return torch.cat([fn(part, k, v, scale=scale, enable_gqa=enable_gqa) for part in q.split(block, dim=1)], dim=1)

def _vision(tower, stack, native):
    from vllm.v1.attention.ops import vit_attn_wrappers as lib
    fn = lib.apply_sdpa
    if fn.__module__ != lib.__name__ or getattr(fn, '_mimo_owned', False):
        raise RuntimeError('unexpected ViT backend')
    forward = tower.forward
    tag = contextvars.ContextVar('mimo_vision', default=False)

    @wraps(fn)
    def split(q, k, v, scale=None, enable_gqa=False):
        if tag.get() and q.ndim == 4 and (q.shape[1] > 4096):
            return rows(fn, q, k, v, scale, enable_gqa)
        return fn(q, k, v, scale=scale, enable_gqa=enable_gqa)

    @wraps(forward)
    def limited(*args, **kwargs):
        token = tag.set(True)
        try:
            return forward(*args, **kwargs)
        finally:
            tag.reset(token)
    split._mimo_owned = True
    bind(stack, lib, 'apply_sdpa', split)
    bind(stack, tower, 'forward', limited)
    if native:
        return
    if len(tower.blocks) != 28 or list(tower.fullatt_block_indexes) != [0, 9, 18, 27]:
        raise RuntimeError('unexpected vision tower')

    def apply(module):

        def window(q, k, v, cu_seqlens, max_seqlen):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('unexpected ViT capture')
            return separate(q, k, v, cu_seqlens.tolist(), module.visual_token_window_size, module.scale)
        return window
    for i, block in enumerate(tower.blocks):
        if i in tower.fullatt_block_indexes:
            continue
        a = block.attn
        if type(a).__name__ != 'MiMoVisionAttention' or a.visual_token_window_size != 64 or '_forward_window_attn' in vars(a):
            raise RuntimeError('unexpected local ViT block')
        bind(stack, a, '_forward_window_attn', apply(a))

def _audio(model, stack, native):
    from vllm.model_executor.models import mimo_audio as mod
    from transformers.models.qwen2 import modeling_qwen2 as qwen
    tower, = [m for m in model.modules() if type(m).__name__ == 'MimoAudioEncoder']
    x = tower.input_local_transformer
    if type(x) is not qwen.Qwen2Model or type(x.rotary_emb) is not qwen.Qwen2RotaryEmbedding:
        raise RuntimeError('unexpected audio transformer')
    bind_rotary(x, qwen, stack)
    bind_sdpa(x, qwen, stack)
    original = x.forward

    @wraps(original)
    def guarded(*a, **kw):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('unexpected audio capture')
        with LocalSmallK():
            return original(*a, **kw)
    bind(stack, x, 'forward', guarded)
    if native:
        return

    from vllm_fl.dispatch import resolve_op

    audio_bmm = resolve_op("mimo_audio_bmm")
    if not callable(audio_bmm):
        raise RuntimeError("missing FP32 audio BMM provider")

    def forward(self, hidden_states, cu_seqlens, max_seqlen, rope_position_embeddings=None):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('unexpected audio capture')
        n = hidden_states.size(0)
        q, k, v = [proj(hidden_states).view(n, self.num_heads, self.head_dim) for proj in (self.q_proj, self.k_proj, self.v_proj)]
        if rope_position_embeddings is not None:
            q, k = mod.apply_rotary_pos_emb(q, k, *rope_position_embeddings)
        y = packed(q, k, v, cu_seqlens, max_seqlen, self.causal, self.window_size, bmm=audio_bmm)
        return self.out_proj(y.reshape(n, self.embed_dim))
    modules = [m for m in model.modules() if type(m) is mod.AudioEncoderAttention]
    if not modules or any(('forward' in vars(m) for m in modules)):
        raise RuntimeError('unexpected audio modules')
    for m in modules:
        bind(stack, m, 'forward', types.MethodType(forward, m))

def _safe_softmax():
    if '_safe_softmax' not in os.getenv('VLLM_FL_FLAGOS_BLACKLIST','').split(','):
        raise RuntimeError('unsafe ViT registration')
    width = 32768
    sample = torch.zeros((3, width), device='cuda', dtype=torch.float32)
    sample[1, -1] = 80
    sample[2, 4096] = 80
    z = torch.ops.aten._safe_softmax.default(sample, -1, None)
    ok = bool(torch.isfinite(z).all().item() and torch.equal(z[0], torch.full_like(z[0], 1.0 / width)) and (float(z[1, -1]) == 1.0) and (float(z[2, 4096]) == 1.0) and torch.equal(z.sum(-1), torch.ones_like(z[:, 0])))
    if not ok:
        raise RuntimeError('invalid long safe_softmax')

def install(model, owner):
    from vllm import vllm_flash_attn as fa
    if getattr(owner, 'omni_model', None) is model:
        return
    if getattr(owner, 'omni_model', None) is not None:
        raise RuntimeError('worker already bound')
    native = callable(fa.flash_attn_varlen_func)
    if not native and (fa.flash_attn_varlen_func is not None or fa.FA2_AVAILABLE or fa.FA3_AVAILABLE):
        raise RuntimeError('ambiguous FA capability')
    tower, = [m for m in model.modules() if type(m).__name__ == 'MiMoVisionTransformer']
    _safe_softmax()
    with ExitStack() as stack:
        _vision(tower, stack, native)
        _audio(model, stack, native)
        bind(stack, owner, 'omni_model', model)
        owner.exit.callback(stack.pop_all().close)
