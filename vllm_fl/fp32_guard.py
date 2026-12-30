# SPDX-License-Identifier: Apache-2.0
"""Allocate the original FP32 bias before FusedMoE retains its reference."""
import hashlib
import re
import threading
from contextlib import contextmanager
from functools import wraps
import torch

_GUARD = threading.RLock()
_DIGESTS = {'model.layers.1.mlp.gate.e_score_correction_bias': '0d5cde5ee97785f2379b4234eff4b7a46fdc824864b62671c50b084bd97943c7',
 'model.layers.2.mlp.gate.e_score_correction_bias': 'eee96b94a5daa405363a03576cdf57ce4b90c6db0cfca02e52fd6aee0872335f',
 'model.layers.3.mlp.gate.e_score_correction_bias': 'e2e9f06a621de7643bccefa02eb579456d64c4700172cec597bd644ac62588ad',
 'model.layers.4.mlp.gate.e_score_correction_bias': '7685c5ed1fdce4a41a68c415347512604cff1ce4b732a8063b76a0b2d3023fbe',
 'model.layers.5.mlp.gate.e_score_correction_bias': '6ccdac20924ad57f986741837ffccefe0b0584a316b3c02557cbcd45ab11fe13',
 'model.layers.6.mlp.gate.e_score_correction_bias': '9d653f9719da0ded59e22b398395b804530008e8b342410fb6c773a918b6a67a',
 'model.layers.7.mlp.gate.e_score_correction_bias': '3bf53e257f76076e0b4c9c068b13fa8e7947f9802cd886ca311e3812f71f2bf2',
 'model.layers.8.mlp.gate.e_score_correction_bias': '125ed9e7d5307032a7996b3a7ede760e4ea27cebb2a12df2048549da800d8af4',
 'model.layers.9.mlp.gate.e_score_correction_bias': 'a31b2fa3a4d01c410bf92b758b519432bbd00e20a2d57a17f77e70819809596c',
 'model.layers.10.mlp.gate.e_score_correction_bias': '4197c7a29d7ea9461aa9ea1d0515b8198ec3b3a6d01f8ec516ead8baad6ba004',
 'model.layers.11.mlp.gate.e_score_correction_bias': 'f195d29450d150352d12bf595396158e83bbdf9413425952f059588099547d75',
 'model.layers.12.mlp.gate.e_score_correction_bias': 'd543fc7f4d40a91417500cfc3712dd203a4455d150e1ca342c298632e1e3636e',
 'model.layers.13.mlp.gate.e_score_correction_bias': '75243b581c3dcd257d5d8fe21e1ed224aa46944d2b562b1f8802a12456a0de07',
 'model.layers.14.mlp.gate.e_score_correction_bias': '24e6e28b467c245e3b45da33a4af28f77bc6051647062a596fe137e39fe0d6f8',
 'model.layers.15.mlp.gate.e_score_correction_bias': '3c939e4a731e8c287e38a7531499907581f1f3d7b5c22a75ba08725dc804c033',
 'model.layers.16.mlp.gate.e_score_correction_bias': '81ad256018d8f5d0144ca6eeb5a9ee4c698f23e51cfe2cba852f0b4628cd766b',
 'model.layers.17.mlp.gate.e_score_correction_bias': '1ef3f3cd733335e1947fa4c746183c4fb2d5154ba523cecfa0b0b9ea3d165b5c',
 'model.layers.18.mlp.gate.e_score_correction_bias': '76f2a69839c7a0bd4e7238ac5196765b68daca6ff5eb2f57a1eb6cbe439cd24c',
 'model.layers.19.mlp.gate.e_score_correction_bias': 'f37b7d47a12a68f6723d28188919663b729dfd6b46ad42753e1518cf6e4ea5ac',
 'model.layers.20.mlp.gate.e_score_correction_bias': '003160a5164d700d3df442745e06940ff1797b7496dbe15f3e1469eb43d1003a',
 'model.layers.21.mlp.gate.e_score_correction_bias': 'f7b8656fdc8bcab0484c740601a00b27c3d14de1c196761348e05e450dd0cc8a',
 'model.layers.22.mlp.gate.e_score_correction_bias': '52a635d866068deb7b2a2b09fab3137ea763282d8f8a5db8a2a75ad1dd6921dd',
 'model.layers.23.mlp.gate.e_score_correction_bias': 'dc6bf7304be2123dea554b9fcf386e290bf094d3ffa702f7cde11a98b85b296d',
 'model.layers.24.mlp.gate.e_score_correction_bias': '2e9ae90b76a9b64f9b6d475227c0c0ba3dddac842a69b3c2edfd3dae56c80ba0',
 'model.layers.25.mlp.gate.e_score_correction_bias': 'f5386100a4e24aafddc131260274ee23c7cc64142dde433fc4c29f8fe613d9de',
 'model.layers.26.mlp.gate.e_score_correction_bias': '2392033301ee4f2501ce1664474ea844a5b349d6671d2bb18d4663ed496f9869',
 'model.layers.27.mlp.gate.e_score_correction_bias': 'ccc02a04dce8c393b197703ba5b290b6b50abb3cfd6c51e118ab2673e7662bcb',
 'model.layers.28.mlp.gate.e_score_correction_bias': '1dc4096120f7907057ec8d2f799b856b74dc00689f438261ab13e6f489a89278',
 'model.layers.29.mlp.gate.e_score_correction_bias': '50863e20f916569379963e0b20f67dfcfa9f9b2feb2e51137aab9a5b3d1e5385',
 'model.layers.30.mlp.gate.e_score_correction_bias': 'ff1e3f29954232df86d72a59c3c87d42c7ddeaa5b2d7640ae68fb84afd9004b4',
 'model.layers.31.mlp.gate.e_score_correction_bias': '37b8b1dffd2e899947c2ec5052d3e53c6af6a5dbf49b4a099681678e14cc2bda',
 'model.layers.32.mlp.gate.e_score_correction_bias': '043886f3c0c0223e7933fd0fe8f8e8fd1fec24e1d057eb9853d7dd311935f911',
 'model.layers.33.mlp.gate.e_score_correction_bias': '5b5aa6674d716666ac586dc4c825639d06d5d2b15fbf6e869481c1f3cff183f2',
 'model.layers.34.mlp.gate.e_score_correction_bias': '979ccd10dc9b76128c9bc58bb1a8a974b53b86b062117c7fc246e384b695d360',
 'model.layers.35.mlp.gate.e_score_correction_bias': '896f7be0e09de7635b568e7d41dec6639463926d84b6451564ed37417989d9aa',
 'model.layers.36.mlp.gate.e_score_correction_bias': '03215169c5af9f7ed362a27bdb1d7133992a8b9b58e1006f84da103f5b06b065',
 'model.layers.37.mlp.gate.e_score_correction_bias': '9658a8ad25bb30a6c2a72b58d7f6ea3133242988ab052f2ca61295b068682942',
 'model.layers.38.mlp.gate.e_score_correction_bias': '9ff2bc2fba0be431e8423a280888c327aa72194f471105f9f89b3aee518820f6',
 'model.layers.39.mlp.gate.e_score_correction_bias': '782b0f0dd483622915f4c0435ce4f05a26d508dff96f0b173e693d6da4e672d2',
 'model.layers.40.mlp.gate.e_score_correction_bias': '6cd0a0a0f7a73923113bfecad193591525f3f3dc718bdac40437ca5c470f468c',
 'model.layers.41.mlp.gate.e_score_correction_bias': '84ba8196c34e0ff28d30d6d98638d5c4b5826b2bc7ce74e009c52d7e4b07177b',
 'model.layers.42.mlp.gate.e_score_correction_bias': '521145367e5cd161adfe4ca4437854bc3e7ea43b93fc1fcd4599d01f5ae55c4d',
 'model.layers.43.mlp.gate.e_score_correction_bias': 'aec987415ff17d25a69fc41eb60f6ee8578a013353c2ce17618423df4ada94e7',
 'model.layers.44.mlp.gate.e_score_correction_bias': '0f6eac4af79cceecb9e041913def8cc5601985a95392a35c7dd7de682ddd31e9',
 'model.layers.45.mlp.gate.e_score_correction_bias': '88be9bcb575102fa47dda53e59e58d8b24dbcb2cabac916a69b78c1830b0a903',
 'model.layers.46.mlp.gate.e_score_correction_bias': '14e7ecfa232a5a34bd695fe10e6ee5bbf39d9e4496eff4703796698cba97e181',
 'model.layers.47.mlp.gate.e_score_correction_bias': 'df28e469655c7c8d771749acc3459163b96db4c48e4fe0ff59fd3e0e6af4429e'}

def attach(param,prefix,loaded):
    match=re.search(r"(?:^|[.])layers[.](\d+)[.]mlp$",prefix)
    if not match or tuple(param.shape)!=(256,) or param.dtype!=torch.float32:
        raise ValueError(("unexpected MoE gate",prefix))
    key="model.layers."+match[1]+".mlp.gate.e_score_correction_bias"
    def check(t):
        if t.shape!=(256,) or t.dtype!=torch.float32 or hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()!=_DIGESTS[key]:
            raise ValueError("FP32 mismatch "+key)
    def load(dst,src):
        check(src)
        if dst.dtype!=torch.float32 or dst.shape!=src.shape:raise ValueError(key)
        with torch.no_grad():dst.copy_(src)
        check(dst)
        loaded.add(key)
    if hasattr(param,"weight_loader"):raise RuntimeError("loader already set")
    param.weight_loader=load

@contextmanager
def loading():
    from vllm.model_executor.models.mimo_v2 import MiMoV2MoE
    from torch.nn.modules.module import register_module_parameter_registration_hook
    with _GUARD:
        owner = threading.get_ident()
        original = MiMoV2MoE.__init__
        loaded = set()
        @wraps(original)
        def init(self, vllm_config, prefix="", is_nextn=False):
            if threading.get_ident()!=owner or is_nextn:
                return original(self,vllm_config,prefix,is_nextn)
            def parameter(module,name,value):
                if (threading.get_ident()==owner and name=="e_score_correction_bias"
                        and module is getattr(self,"gate",None)):
                    bias=torch.nn.Parameter(value.new_empty(value.shape,dtype=torch.float32),
                                             requires_grad=value.requires_grad)
                    attach(bias,prefix,loaded)
                    return bias
                return None
            with register_module_parameter_registration_hook(parameter):
                original(self,vllm_config,prefix,is_nextn)
            if self.gate.e_score_correction_bias.dtype!=torch.float32:
                raise RuntimeError("gate was downcast")
        try:
            MiMoV2MoE.__init__=init
            yield
            if loaded!=set(_DIGESTS):raise RuntimeError("incomplete FP32 checkpoint")
        finally:
            if MiMoV2MoE.__init__ is init:MiMoV2MoE.__init__=original
