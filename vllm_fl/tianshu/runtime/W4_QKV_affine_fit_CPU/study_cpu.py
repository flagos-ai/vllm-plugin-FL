# SPDX-License-Identifier: Apache-2.0
import csv,importlib.util,json,sys
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
EXP=BASE.parent
ROOT=Path('/dev/shm/W4_QKV_affine_fit_CPU')
spec=importlib.util.spec_from_file_location('_affine_fit_original_component',EXP/'W4_attention64/common.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)

def fitted(words):
    w=c.f32(words).reshape(2560,16,128)
    original_q,original_s,original_z,_=c.quant(words,'affine')
    q=original_q.T.reshape(2560,16,128).copy()
    s=original_s.T.copy();z=original_z.T.copy()
    def errors(q,s,z):
        reconstructed=c.f32(c.bf16(q.astype(np.float32)*c.f32(s)[...,None]+c.f32(z)[...,None]))
        return np.sum((reconstructed.astype(np.float64)-w)**2,axis=2)
    best_q=q.copy();best_s=s.copy();best_z=z.copy()
    best_error=errors(q,s,z);initial=best_error.copy();history=[]
    wf=w.astype(np.float64);sw=wf.sum(2)
    for iteration in range(6):
        qf=q.astype(np.float64);sq=qf.sum(2)
        denominator=(qf*qf).sum(2)-sq*sq/128
        covariance=(qf*wf).sum(2)-sq*sw/128
        proposed=np.where(denominator>1e-12,covariance/np.maximum(denominator,1e-12),c.f32(s))
        proposed=np.maximum(proposed,1e-8)
        s=c.bf16(proposed.astype(np.float32))
        z=c.bf16(((sw-proposed*sq)/128).astype(np.float32))
        q=np.clip(np.rint((w-c.f32(z)[...,None])/c.f32(s)[...,None]),0,15).astype(np.uint8)
        error=errors(q,s,z);better=error<best_error
        best_q[better]=q[better];best_s[better]=s[better];best_z[better]=z[better];best_error[better]=error[better]
        history.append(dict(iteration=iteration+1,improved_groups=int(better.sum()),total_MSE=float(best_error.sum())))
    assert np.all(best_error<=initial) and np.isfinite(best_error).all()
    packed=c.pack(best_q.reshape(2560,2048).T.copy())
    assert np.array_equal(c.unpack(packed),best_q.reshape(2560,2048).T)
    return packed,best_s.T.copy(),best_z.T.copy(),float(initial.sum()),float(best_error.sum()),history

pass
pass
