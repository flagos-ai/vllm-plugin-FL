# Copyright (c) 2026 BAAI. All rights reserved.
"""MiMo-V2.6 reference towers with the vLLM MiMo decoder."""

import math
from copy import deepcopy
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.initialization import no_init_weights

from vllm.config import VllmConfig
from vllm.model_executor.models.mimo_v2_omni import (
    MiMoV2OmniDummyInputsBuilder,
    MiMoV2OmniForCausalLM,
    MiMoV2OmniMultiModalProcessor,
    MiMoV2OmniProcessingInfo,
)
from vllm.model_executor.models.utils import StageMissingLayer, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import VideoProcessorItems
from vllm.multimodal.processing import BaseMultiModalProcessor
from vllm.transformers_utils.processors.mimo_v2_omni import VideoAudioInput

from vllm_fl.models.mimo_v2 import MiMoV2ForCausalLM


def _build_towers(model, *, vision: bool, audio: bool) -> tuple[nn.Module, nn.Module]:
    visual = nn.Identity()
    encoder = nn.Identity()
    if not (vision or audio):
        return visual, encoder

    # The checkpoint factory also constructs a language model. Suppress its
    # decoder and vocabulary, and omit inactive towers before allocating weights.
    cfg = deepcopy(model.hf_config)
    cfg.num_hidden_layers = 0
    cfg.hybrid_layer_pattern = []
    cfg.vocab_size = 1
    if not vision:
        cfg.vision_config = None
    if not audio:
        cfg.audio_config = None
    with torch.device("cpu"), no_init_weights():
        ref = AutoModelForCausalLM.from_config(
            cfg, trust_remote_code=model.trust_remote_code, dtype=model.dtype
        )
        if audio:
            tokenizer_dir = Path(model.model) / "audio_tokenizer"
            ref.load_audio_tokenizer(
                str(tokenizer_dir), device="cpu", dtype=model.dtype
            )

    if vision:
        visual = ref.visual
        # Match vLLM's weight-only RMSNorm and bias-free merger projections.
        merger = visual.merger
        merger.ln_q = nn.RMSNorm(
            merger.ln_q.normalized_shape, eps=1e-6, device="cpu", dtype=model.dtype
        )
        for layer in (merger.mlp[0], merger.mlp[2]):
            layer.bias = None
    if audio:
        encoder = ref.audio_encoder
        # The local transformer exclusively receives speech embeddings.
        encoder.input_local_transformer.embed_tokens = None
        encoder.speech_embeddings = ref.speech_embeddings
        encoder.tokenizer = ref.audio_tokenizer.encoder
        with safe_open(tokenizer_dir / "model.safetensors", framework="pt") as f:
            missing = {"encoder." + k for k in encoder.tokenizer.state_dict()} - set(
                f.keys()
            )
            if missing:
                raise ValueError(f"Missing audio tokenizer weights: {sorted(missing)}")
    return visual, encoder


def _is_reference_checkpoint(cfg):
    return (
        getattr(cfg, "model_type", None) == "mimo_v2"
        and getattr(cfg, "attention_projection_layout", None) == "split"
        and getattr(cfg, "head_dim", None) == 192
        and getattr(cfg, "v_head_dim", None) == 128
        and getattr(cfg, "add_swa_attention_sink_bias", False)
        and getattr(cfg, "audio_config", None) is not None
        and (getattr(cfg, "auto_map", None) or {}).get("AutoModelForCausalLM")
        == "modeling_mimo_v2.MiMoV2ForCausalLM"
    )


class _VideoWithAudio(VideoProcessorItems):
    def get_processor_data(self):
        # Keep both streams together through hashing, cache misses and scheduling.
        return {"video_audio": self.get_all()}


class _ProcessingInfo(MiMoV2OmniProcessingInfo):
    def parse_mm_data(self, mm_data, *, validate=True):
        items = super().parse_mm_data(mm_data, validate=validate)
        videos = items.get("video")
        if not isinstance(videos, VideoProcessorItems) or not videos.metadata:
            return items
        if not any(meta and "audio" in meta for meta in videos.metadata):
            return items
        if not _is_reference_checkpoint(self.get_hf_config()):
            return items
        if len(videos) != 1 or "audio" in items:
            raise ValueError("Expected one video with its own audio track")
        self.validate_num_items("audio", 1)
        items["video"] = _VideoWithAudio([(videos[0], videos.metadata[0])])
        return items


def _paired_clip(frames, metadata, processor):
    fps = metadata.get("fps")
    if not isinstance(fps, (float, int)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("A paired video requires a positive frame rate")
    frames = torch.as_tensor(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 2:
        raise ValueError("Expected at least two RGB frames in THWC layout")
    track = metadata["audio"]
    if not isinstance(track, tuple) or len(track) != 2:
        raise ValueError("Expected an audio (waveform, sample_rate) pair")
    samples, rate = track
    wave = torch.as_tensor(samples)
    if (
        wave.ndim != 1
        or not wave.is_floating_point()
        or not torch.isfinite(wave).all()
        or rate != processor.audio_sampling_rate
    ):
        raise ValueError("Expected mono floating-point audio at the model sample rate")
    duration = len(frames) / fps
    if abs(len(wave) - duration * rate) > 1:
        raise ValueError("Audio and video durations must match")
    if processor.video_audio_interleave_length not in (0, -1):
        raise ValueError("Only uniform audio/video groups are supported")
    # MiMo clips the last segment to the actual mel token count. Include
    # the final partial token, which a floor at the video end would omit.
    token_seconds = processor.audio_group_size / processor.audio_input_id_per_second
    stride = processor.temporal_patch_size * processor.temporal_compression_ratio
    if fps * token_seconds > stride:
        raise ValueError(
            "Sample fewer frames to keep at least one audio token per grid"
        )
    return VideoAudioInput(
        video=(
            frames.permute(0, 3, 1, 2),
            torch.arange(len(frames), dtype=torch.float32) / fps,
        ),
        audio=(wave.float(), rate),
        end_time=duration + token_seconds,
    )


class _Processor(MiMoV2OmniMultiModalProcessor):
    def _get_hf_mm_inputs(self, mm_items, hf_kwargs):
        if not isinstance(mm_items.get("video"), _VideoWithAudio):
            return super()._get_hf_mm_inputs(mm_items, hf_kwargs)
        inputs = BaseMultiModalProcessor._get_hf_mm_inputs(self, mm_items, hf_kwargs)
        processor = self.info.get_hf_processor(**hf_kwargs).mimo_processor
        inputs.hf_data["video_audio"] = [
            _paired_clip(frames, meta, processor)
            for frames, meta in inputs.hf_data["video_audio"]
        ]
        return inputs

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        if "va_audio_features" in hf_inputs:
            fields["va_audio_features"] = MultiModalFieldConfig.batched("video")
        return fields


@MULTIMODAL_REGISTRY.register_processor(
    _Processor, info=_ProcessingInfo, dummy_inputs=MiMoV2OmniDummyInputsBuilder
)
class MiMoV26OmniForCausalLM(MiMoV2OmniForCausalLM):
    """Replicate the checkpoint's reference encoders on each TP rank."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        model = vllm_config.model_config
        cfg = model.hf_config
        self._reference = _is_reference_checkpoint(cfg)
        if not self._reference:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        nn.Module.__init__(self)
        self.config = model.hf_config
        if (
            not model.trust_remote_code
            or model.dtype != torch.bfloat16
            or model.quantization
        ):
            raise ValueError("MiMo-V2.6 Omni requires a trusted BF16 checkpoint")
        mm = model.get_multimodal_config()
        vision = any(mm.get_limit_per_prompt(kind) for kind in ("image", "video"))
        audio = bool(mm.get_limit_per_prompt("audio"))
        visual, encoder = _build_towers(model, vision=vision, audio=audio)
        # vLLM replaces disabled children with StageMissingLayer, so its
        # checkpoint loader skips the corresponding prefixes on every rank.
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = visual
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_encoder = encoder
        with self._mark_language_model(vllm_config):
            self.language_model = MiMoV2ForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        device = next(self.language_model.parameters()).device
        self.visual.to(device)
        self.audio_encoder.to(device)
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _vision_items(self, data, modality, pixels):
        grid = data[modality + "_grid_thw"].cpu()
        if data["type"] == modality + "_embeds":
            features = data[data["type"]].to(self.visual.dtype)
        else:
            features = self.visual(data[pixels], grid_thw=grid)
        sizes = (grid.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        return features.split(sizes)

    def _process_image_input(self, image_input):
        if not self._reference:
            return super()._process_image_input(image_input)
        return self._vision_items(image_input, "image", "pixel_values")

    def _process_video_input(self, video_input):
        if not self._reference:
            return super()._process_video_input(video_input)
        return self._vision_items(video_input, "video", "pixel_values_videos")

    def _process_audio_input(self, audio_input):
        if not self._reference:
            return super()._process_audio_input(audio_input)
        encoder = self.audio_encoder
        return tuple(
            encoder.get_audio_feature(
                [mel.float()], encoder.speech_embeddings, encoder.tokenizer
            )
            for mel in audio_input["audio_features"]
        )

    def embed_multimodal(self, **kwargs):
        if not self._reference:
            return super().embed_multimodal(**kwargs)
        if kwargs.get("va_audio_features") is None:
            counts = kwargs.get("video_audio_n_segs")
            if counts is not None and counts.any():
                raise ValueError("Missing audio features for paired video")
            return super().embed_multimodal(**kwargs)
        mels = kwargs.pop("va_audio_features")
        counts = kwargs.pop("video_audio_n_segs", None)
        lengths = kwargs.pop("video_audio_seg_lens", None)
        grid = kwargs.get("video_grid_thw")
        if (
            counts is None
            or lengths is None
            or grid is None
            or len(mels) != len(grid)
            or grid.ndim != 2
            or grid.shape[-1] != 3
            or counts.shape != (len(grid),)
            or lengths.ndim != 2
            or len(lengths) != len(grid)
        ):
            raise ValueError("Missing paired audio/video segment metadata")
        groups = []
        for (t, _, _), count, row in zip(
            grid.tolist(), counts.tolist(), lengths.tolist(), strict=True
        ):
            if (
                t < 1
                or count < 1
                or count > len(row)
                or t % count
                or min(row[:count]) < 1
            ):
                raise ValueError("Invalid paired audio/video segment boundaries")
            groups.append(row[:count])
        # The scheduler caches one tensor per video, including all audio
        # segments in the same order as the upstream prompt replacements.
        videos = super().embed_multimodal(**kwargs)
        tracks = self._process_audio_input({"audio_features": mels})
        outputs = []
        for video, audio, sizes in zip(videos, tracks, groups, strict=True):
            if len(audio) != sum(sizes):
                raise ValueError(
                    "Audio encoder output does not match video placeholders"
                )
            pairs = zip(video.chunk(len(sizes)), audio.split(sizes), strict=True)
            outputs.append(torch.cat([part for pair in pairs for part in pair]))
        return tuple(outputs)

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        if not self._reference or isinstance(self.audio_encoder, StageMissingLayer):
            return loaded
        # The independent tokenizer checkpoint was loaded during construction.
        loaded.update(
            "audio_encoder.tokenizer." + name
            for name, _ in self.audio_encoder.tokenizer.named_parameters()
        )
        return loaded
