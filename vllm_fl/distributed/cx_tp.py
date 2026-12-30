"""MiMo C550 TP8 communicator. No collective retry."""
import logging
def _receipt(fmt,*args):
    # Record only the first successful submission per operation/capture state.
    logging.getLogger(__name__).debug(fmt, *args)

import torch
from vllm_fl.distributed.communicator import CommunicatorFL

from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

class StrictTP(CommunicatorFL, CudaCommunicator):
    # FlagCX owns transport and stream capture. CUDA CA and PyNccl are not used.
    ca_comm = qr_comm = fi_ar_comm = pynccl_comm = symm_mem_comm = None
    use_custom_allreduce = use_torch_symm_mem = use_flashinfer_allreduce = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = set()
        if self.world_size > 1:
            c = self._ready()
            _receipt("CX group initialized rank=%d size=%d facade=%s",
                self.rank_in_group,self.world_size,type(c.flagcx).__module__)

    def _ready(self):
        c = self.pyflagcx_comm
        if c is None or c.disabled or not c.available or getattr(c,"comm",None) is None:
            raise RuntimeError("FlagCX unavailable; no fallback allowed in this candidate")
        return c

    def _record(self, name, x):
        # Only first successful host submission per operation and capture state.
        # This is not evidence of replay. Use the actual paired device trace.
        key = name, torch.cuda.is_current_stream_capturing()
        if key not in self.seen:
            self.seen.add(key)
            _receipt("CX submitted %s rank=%d capture=%s dtype=%s n=%d",
                name,self.rank_in_group,key[1],x.dtype,x.numel())

    def all_reduce(self, input_):
        if self.world_size == 1:
            return input_
        c = self._ready()
        if input_.device != c.device or input_.numel() == 0:
            raise ValueError("invalid reduce buffer")
        out = c.all_reduce(input_.contiguous())
        if out is None or out.shape != input_.shape or out.dtype != input_.dtype or out.device != input_.device:
            raise RuntimeError("FlagCX returned invalid reduce output")
        self._record("all_reduce",input_)
        return out

    def all_gather(self, input_, dim=-1):
        if self.world_size == 1:
            return input_
        c = self._ready()
        shape = tuple(input_.shape)
        if not -len(shape) <= dim < len(shape) or input_.device != c.device or not input_.numel():
            raise ValueError("invalid gather axis or buffer")
        dim %= len(shape)
        src = input_.contiguous()
        dst = torch.empty((self.world_size*shape[0],)+shape[1:],dtype=src.dtype,device=src.device)
        c.all_gather(dst,src)
        self._record("all_gather",src)
        return dst.reshape((self.world_size,)+shape).movedim(0,dim).reshape(
            shape[:dim]+(self.world_size*shape[dim],)+shape[dim+1:])
