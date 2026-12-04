"""Explicit 64-lane blocked layouts, preserving the original Iluvatar MMA and SSA."""
from _tianshu_release_resources import read_contract as _release_read
import hashlib,inspect,json,re
from pathlib import Path
VARIANTS={'identity':((1,2),(2,32),(1,2),(1,64))}
for kt in ((1,64),(2,32),(4,16)):
    for vt in ((1,64),(2,32),(4,16)):
        if kt==(2,32) and vt==(1,64):continue
        VARIANTS['K'+str(kt[0])+'_QV'+str(vt[0])]=((1,2),kt,(1,2),vt)
VARIANTS.update(K_vec1=((1,1),(2,32),(1,2),(1,64)),
                K_vec4=((1,4),(2,32),(1,2),(1,64)),
                QV_vec1=((1,2),(2,32),(1,1),(1,64)),
                QV_vec4=((1,2),(2,32),(1,4),(1,64)))
def sha(data):return hashlib.sha256(data.encode() if isinstance(data,str) else data).hexdigest()
def transform(text,variant):
    assert variant in VARIANTS
    assert 'ttg.threads-per-warp" = 64' in text and 'ttg.num-warps" = 1' in text
    lines=text.splitlines(keepends=True)
    pair=[x for x in lines if ('tt.load' in x or 'ttg.async_copy_global_to_local' in x) and 'tensor<16x64x!tt.ptr<i16>' in x]
    value=[x for x in lines if ('tt.load' in x or 'ttg.async_copy_global_to_local' in x) and 'tensor<16x128x!tt.ptr<bf16>' in x]
    query=[x for x in lines if 'tt.load' in x and 'tensor<8x128x!tt.ptr<bf16>' in x]
    assert 1<=len(pair)<=5 and len(pair)==len(value) and len(query)==1
    def alias(line):return re.search(r', (#[a-zA-Z0-9_]+)>',line).group(1)
    ka,va=alias(pair[0]),alias(value[0]);assert va==alias(query[0]) and ka!=va
    assert all(alias(line)==ka for line in pair)
    assert all(alias(line)==va for line in value)
    assert all(('tt.load' in line or 'ttg.async_copy_global_to_local' in line) for line in pair+value)
    edits=[]
    for name,spt,tpw,expected_spt,expected_tpw in (
        (ka,*VARIANTS[variant][:2],(1,2),(2,32)),
        (va,*VARIANTS[variant][2:],(1,2),(1,64))):
        old=next(x for x in lines if x.startswith(name+' = #ttg.blocked<'))
        assert 'warpsPerCTA = [1, 1]' in old and 'order = [1, 0]' in old and 'isSme = false' in old
        def f(v):return '['+', '.join(map(str,v))+']'
        before='sizePerThread = '+f(expected_spt)+', threadsPerWarp = '+f(expected_tpw)
        after='sizePerThread = '+f(spt)+', threadsPerWarp = '+f(tpw)
        assert old.count(before)==1 and tpw[0]*tpw[1]==64
        new=old.replace(before,after);text=text.replace(old,new,1);edits.append((old,new))
    original=''.join(lines)
    assert original[original.index('module '):]==text[text.index('module '):]
    assert [x for x in original.splitlines() if '#ttg.iluvatar_mma<' in x]==[x for x in text.splitlines() if '#ttg.iluvatar_mma<' in x]
    restored=text
    for old,new in reversed(edits):restored=restored.replace(new,old,1)
    assert restored==original
    if variant=='identity':assert text==original
    return text,dict(variant=variant,before_sha256=sha(original),after_sha256=sha(text),
        exact_body_and_MMA_unchanged=True,exact_reverse=True,
        global_load_counts=dict(K=len(pair),V=len(value),Q=len(query)),
        K_async_loads=sum('ttg.async_copy_global_to_local' in line for line in pair),
        edits=[dict(before=a.strip(),after=b.strip()) for a,b in edits])
class Explicit:
    def __init__(self,native,variant,root):
        self.native=native;self.variant=variant;self.root=Path(root)
        self.cache={};self.last={};self.fn=native.fn
    def __getitem__(self,grid):
        def run(*args,**kwargs):
            import triton
            from triton.compiler.compiler import make_backend
            assert not args and kwargs['IS_3D'] and kwargs['num_seqs']==64
            assert kwargs['BLOCK_M']==8 and kwargs['BLOCK_Q']==1 and kwargs['TILE_SIZE']==16
            native=self.native[grid](**kwargs) if not self.cache else None
            # Cache key includes every specialized tensor/scalar ABI by native JIT.
            # Always warmup (no launch) after the first compile, including during capture.
            if native is None:native=self.native.warmup(**kwargs,grid=grid)
            key=native.hash
            if key not in self.cache:
                import torch
                assert not torch.cuda.is_current_stream_capturing()
                self.root.mkdir(parents=True,exist_ok=True)
                text,proof=transform(native.asm['ttgir'],self.variant)
                path=self.root/(key+'.ttgir');path.write_text(text)
                options=vars(make_backend(native.metadata.target).parse_options(native.metadata._asdict()))
                compiled=triton.compile(str(path),target=native.metadata.target,options=options)
                original_signature=dict(native.src.signature);original_constants=dict(native.src.constants)
                # The IR contains the exact original function signature/body. Retain the
                # original named-argument/constexpr launcher ABI, not an invented compact ABI.
                compiled.src=native.src
                compiled._init_handles()
                assert compiled.src.signature==original_signature and compiled.src.constants==original_constants
                self.cache[key]=compiled
                proof.update(native_hash=native.hash,native_binary_sha256=sha(native.kernel),
                    compiled_hash=compiled.hash,compiled_binary_sha256=sha(compiled.kernel),
                    original_AST_launcher_ABI_retained=True,regs=compiled.n_regs,spills=compiled.n_spills,
                    shared=compiled.metadata.shared,path=str(path))
                (self.root/(key+'.json')).write_text(json.dumps(proof,indent=2)+'\n')
            compiled=self.cache[key]
            bound=self.native.signature.bind(**{k:v for k,v in kwargs.items() if k in self.native.signature.parameters})
            bound.apply_defaults()
            dims=tuple(grid)+(1,)*(3-len(grid))
            compiled[dims](*bound.arguments.values())
            self.last=_release_read(self.root / (key + '.json'))
            return compiled
        return run
