# SPDX-License-Identifier: Apache-2.0
"""Opt-in vLLM MediaConnector for the private C550 MiMo default-modality service."""
import io
from pathlib import Path

from vllm import envs
from vllm.multimodal.media import MEDIA_CONNECTOR_REGISTRY, MediaConnector
from vllm.multimodal.media.audio import AudioMediaIO


class MiMoAudioIO(AudioMediaIO):
    def load_bytes(self, data):
        import torch
        import torchaudio
        import math
        # Preserve duration protection, including unknown duration streams.
        limit = envs.VLLM_MAX_AUDIO_DECODE_DURATION_S
        info = torchaudio.info(io.BytesIO(data), backend="ffmpeg")
        if info.sample_rate <= 0 or info.num_channels <= 0:
            raise ValueError("Invalid stream parameters")
        size = -1 if limit is None else math.floor(info.sample_rate * limit)
        if size >= 0 and info.num_frames > size:
            raise ValueError("Audio exceeds VLLM_MAX_AUDIO_DECODE_DURATION_S")
        x, sr = torchaudio.load(io.BytesIO(data), backend="ffmpeg",
                                num_frames=size+1 if size >= 0 else -1)
        if (sr != info.sample_rate or x.ndim != 2 or not x.numel()
                or (size >= 0 and x.size(-1) > size) or not torch.isfinite(x).all()):
            raise ValueError("Audio stream invalid or too long")
        if x.size(0) == 1:
            x = x[0]
        else:
            x = x.mean(dim=0)
        # The installed parser defaults to PyAV for non-native rates.
        # Delegate to the resampler already used by MiMoOmniProcessor.
        if sr != 24000:
            x = torchaudio.functional.resample(x, sr, 24000)
        return x.contiguous().numpy(), 24000

    def load_file(self, filepath):
        # Only invoked after inherited local-media access checks.
        return self.load_bytes(Path(filepath).read_bytes())


@MEDIA_CONNECTOR_REGISTRY.register("mimo_fl_av")
class MiMoMediaConnector(MediaConnector):
    def fetch_audio(self, audio_url):
        return self.load_from_url(audio_url, MiMoAudioIO(**self.media_io_kwargs.get("audio", {})),
                                  fetch_timeout=envs.VLLM_AUDIO_FETCH_TIMEOUT)

    async def fetch_audio_async(self, audio_url):
        return await self.load_from_url_async(audio_url, MiMoAudioIO(**self.media_io_kwargs.get("audio", {})),
                                              fetch_timeout=envs.VLLM_AUDIO_FETCH_TIMEOUT)
