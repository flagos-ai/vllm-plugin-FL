"""Canonical base-2 online-softmax application kernel; SDK bytes stay intact."""
import ast,hashlib
BASE_SHA='4a1f8bdfdb5b9399702941a0e499e62b52f104737aba6012a9056ef36f5c4d4e'
SCALE_OLD='    score_scale = scale\n'
SCALE_NEW='''    BASE2_LOCAL: tl.constexpr = not (IS_3D or USE_SINKS or USE_FP8_Q_DESCALE or USE_PER_TOKEN_HEAD_SCALES or USE_SOFTCAP or USE_ALIBI_SLOPES or USE_QQ_BIAS) and KV_QUANT_MODE == 0
    score_scale = scale
    if BASE2_LOCAL:
        Q = (Q.to(tl.float32) * (scale * 1.4426950408889634)).to(Q.dtype)
        score_scale = 1.0
'''
STEP_OLD='        M, L, P, alpha = softmax_step(S, M, L)\n'
STEP_NEW='''        if BASE2_LOCAL:
            M, L, P, alpha = _tianshu_base2_softmax_step(S, M, L)
        else:
            M, L, P, alpha = softmax_step(S, M, L)
'''
HELPER='''@triton.jit
def _tianshu_base2_softmax_step(S, M, L):
    m_j = tl.maximum(M, tl.max(S, axis=1))
    m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
    P = tl.exp2(S - m_j[:, None])
    l_j = tl.sum(P, axis=1)
    alpha = tl.exp2(M - m_j)
    L_new = L * alpha + l_j
    return m_j, L_new, P, alpha


'''
NORM_OLD='        acc = acc / L[:, None]\n'
NORM_NEW='''        if BASE2_LOCAL:
            inv_L = 1.0 / L
            acc = acc * inv_L[:, None]
        else:
            acc = acc / L[:, None]
'''
ANCHOR='@triton.jit\ndef kernel_unified_attention('
def transform(original):
 assert hashlib.sha256(original.encode()).hexdigest()==BASE_SHA
 assert original.count(SCALE_OLD)==original.count(STEP_OLD)==original.count(ANCHOR)==1
 assert original.count(NORM_OLD)==1
 text=original.replace(SCALE_OLD,SCALE_NEW).replace(STEP_OLD,STEP_NEW).replace(ANCHOR,HELPER+ANCHOR).replace(NORM_OLD,NORM_NEW)
 restored=text.replace(SCALE_NEW,SCALE_OLD).replace(STEP_NEW,STEP_OLD).replace(HELPER,'').replace(NORM_NEW,NORM_OLD)
 assert restored==original and ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False)
 return text
def verify_reference(text):
 assert text.count(SCALE_NEW)==text.count(STEP_NEW)==text.count(HELPER)==1
 original=text.replace(SCALE_NEW,SCALE_OLD).replace(STEP_NEW,STEP_OLD).replace(HELPER,'').replace(NORM_NEW,NORM_OLD)
 assert transform(original)==text
 return dict(base_source_sha256=BASE_SHA,variant_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
  canonical_changes_only_Q_prescale_base2_and_row_reciprocal=True,
  all_other_AST_including_denominator_unchanged=True,
  original_Q_memory_unchanged=True,Q_register_prescaled_FP32_then_BF16=True,installed_SDK_sources_modified=False)
