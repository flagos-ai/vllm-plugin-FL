"""CoreX driver graph parameter updates; no trace-state or counters edited."""
import ctypes as C
from collections import Counter
LIBRARY='/usr/local/corex-4.5.0/lib64/libcuda.so'
class KernelParams(C.Structure):
 _fields_=[('func',C.c_void_p),('gridDimX',C.c_uint),('gridDimY',C.c_uint),('gridDimZ',C.c_uint),
  ('blockDimX',C.c_uint),('blockDimY',C.c_uint),('blockDimZ',C.c_uint),('sharedMemBytes',C.c_uint),
  ('kernelParams',C.POINTER(C.c_void_p)),('extra',C.POINTER(C.c_void_p))]
class Driver:
 def __init__(self):
  self.lib=C.CDLL(LIBRARY);self._argument_storage=[]
  specs={'cuGraphGetNodes':[C.c_void_p,C.POINTER(C.c_void_p),C.POINTER(C.c_size_t)],
   'cuGraphGetEdges':[C.c_void_p,C.POINTER(C.c_void_p),C.POINTER(C.c_void_p),C.POINTER(C.c_size_t)],
   'cuGraphNodeGetType':[C.c_void_p,C.POINTER(C.c_int)],
   'cuGraphKernelNodeGetParams':[C.c_void_p,C.POINTER(KernelParams)],
   'cuFuncGetParamInfo':[C.c_void_p,C.c_size_t,C.POINTER(C.c_size_t),C.POINTER(C.c_size_t)],
   'cuGraphKernelNodeSetParams':[C.c_void_p,C.POINTER(KernelParams)],
   'cuGraphExecKernelNodeSetParams':[C.c_void_p,C.c_void_p,C.POINTER(KernelParams)]}
  for name,args in specs.items():
   fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=C.c_int
 def call(self,name,*args):
  result=getattr(self.lib,name)(*args)
  if result!=0:raise RuntimeError((name,result))
 def nodes(self,graph):
  n=C.c_size_t();self.call('cuGraphGetNodes',graph,None,C.byref(n))
  arr=(C.c_void_p*n.value)();self.call('cuGraphGetNodes',graph,arr,C.byref(n));return list(arr)[:n.value]
 def edges(self,graph):
  n=C.c_size_t();self.call('cuGraphGetEdges',graph,None,None,C.byref(n))
  a=(C.c_void_p*n.value)();b=(C.c_void_p*n.value)();self.call('cuGraphGetEdges',graph,a,b,C.byref(n))
  return sorted(zip(list(a)[:n.value],list(b)[:n.value]))
 def node_type(self,node):
  t=C.c_int();self.call('cuGraphNodeGetType',node,C.byref(t));return t.value
 def params(self,node):
  p=KernelParams();self.call('cuGraphKernelNodeGetParams',node,C.byref(p));return p
 def snapshot(self,graph):
  result={}
  for node in self.nodes(graph):
   kind=self.node_type(node);item=dict(type=kind)
   if kind==0:
    p=self.params(node);item.update(func=p.func,grid=[p.gridDimX,p.gridDimY,p.gridDimZ],block=[p.blockDimX,p.blockDimY,p.blockDimZ],shared=p.sharedMemBytes)
   result[node]=item
  return result
 @staticmethod
 def schema(compiled):
  src=compiled.src;names=list(src.fn.arg_names);signature=src.signature;constants=src.constants
  def const(name,index):
   return name in constants or (index,) in constants or index in constants
  result=[]
  for i,name in enumerate(names):
   ty=signature.get(name,signature.get(i))
   if ty is not None and ty!='constexpr' and not const(name,i):result.append((name,str(ty)))
  assert result
  return result
 def parameter_info(self,compiled):
  compiled._init_handles();result=[]
  for index in range(128):
   offset=C.c_size_t();size=C.c_size_t()
   error=self.lib.cuFuncGetParamInfo(int(compiled.function),index,C.byref(offset),C.byref(size))
   if error==1:
    assert result;return result
   if error!=0:raise RuntimeError(('cuFuncGetParamInfo',index,error))
   assert 0<size.value<=256
   result.append(dict(index=index,offset=offset.value,size=size.value))
  raise AssertionError('Kernel parameter count exceeds128')
 @staticmethod
 def argument_bytes(params,info):
  assert bool(params.kernelParams) and not bool(params.extra)
  return [dict(**r,bytes=C.string_at(params.kernelParams[r['index']],r['size']).hex()) for r in info]
 def replace(self,node,old,new,grid,expected_block=None):
  old._init_handles();new._init_handles();p=self.params(node)
  assert p.func==int(old.function)
  old_schema=self.schema(old);new_schema=self.schema(new);assert old_schema==new_schema,(old_schema,new_schema)
  old_info=self.parameter_info(old);new_info=self.parameter_info(new);assert old_info==new_info,(old_info,new_info)
  before=self.argument_bytes(p,old_info)
  assert old.metadata.target.warp_size==new.metadata.target.warp_size==64
  assert [p.blockDimX,p.blockDimY,p.blockDimZ]==[64*old.metadata.num_warps,1,1]
  assert p.sharedMemBytes==old.metadata.shared
  update=KernelParams.from_buffer_copy(bytes(p))
  update.func=int(new.function);update.gridDimX,update.gridDimY,update.gridDimZ=tuple(grid)+(1,)*(3-len(grid))
  update.blockDimX,update.blockDimY,update.blockDimZ=64*new.metadata.num_warps,1,1
  update.sharedMemBytes=new.metadata.shared
  # CoreX GetParams returns driver-owned argument arrays. Preserve all physical
  # ABI arguments, including Triton implicit global/profile scratch pointers.
  buffers=[C.create_string_buffer(bytes.fromhex(r['bytes']),r['size']) for r in before]
  array=(C.c_void_p*len(buffers))(*[C.cast(b,C.c_void_p).value for b in buffers])
  update.kernelParams=C.cast(array,C.POINTER(C.c_void_p));update.extra=C.POINTER(C.c_void_p)()
  self._argument_storage.append((buffers,array))
  self.call('cuGraphKernelNodeSetParams',node,C.byref(update))
  after=self.params(node)
  assert after.func==int(new.function) and (after.gridDimX,after.gridDimY,after.gridDimZ)==(update.gridDimX,update.gridDimY,update.gridDimZ)
  assert (after.blockDimX,after.blockDimY,after.blockDimZ)==(update.blockDimX,update.blockDimY,update.blockDimZ) and after.sharedMemBytes==update.sharedMemBytes
  assert self.argument_bytes(after,old_info)==before
  return dict(node=node,old_function=int(old.function),new_function=int(new.function),grid=[after.gridDimX,after.gridDimY,after.gridDimZ],
   block=[after.blockDimX,after.blockDimY,after.blockDimZ],shared=after.sharedMemBytes,original_argument_schema=old_schema,physical_parameter_info=old_info,implicit_parameter_count=len(old_info)-len(old_schema),all_physical_argument_bytes=before,argument_bytes_identical=True)
