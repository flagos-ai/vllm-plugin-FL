# Copyright (c) 2026 BAAI. All rights reserved.
"""Contracts at the MiMo Omni processor-to-encoder boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_fl.models.mimo_v2_omni import MiMoV26OmniForCausalLM


@pytest.fixture
def model():
    instance = MiMoV26OmniForCausalLM.__new__(MiMoV26OmniForCausalLM)
    torch.nn.Module.__init__(instance)
    instance._reference = True
    return instance


@pytest.mark.parametrize("modality", ["image", "video"])
def test_grid_order_and_split(model, modality):
    features = torch.arange(12).reshape(3, 4).bfloat16()
    model.visual = Mock(spatial_merge_size=2, return_value=features)
    grid = torch.tensor([[1, 2, 2], [2, 2, 2]])
    pixels = torch.zeros(12, 8)
    key = "pixel_values" if modality == "image" else "pixel_values_videos"
    items = model.embed_multimodal(**{key: pixels, modality + "_grid_thw": grid})
    model.visual.assert_called_once_with(pixels, grid_thw=grid)
    assert len(items) == 2
    torch.testing.assert_close(items[0], features[:1])
    torch.testing.assert_close(items[1], features[1:])


def test_audio_preserves_item_boundaries(model):
    expected = [torch.ones(2, 4), torch.zeros(3, 4)]
    encode = Mock(side_effect=expected)
    model.audio_encoder = SimpleNamespace(
        get_audio_feature=encode, speech_embeddings=object(), tokenizer=object()
    )
    mels = [torch.ones(25, 128), torch.zeros(40, 128)]
    items = model.embed_multimodal(audio_features=mels)
    assert len(items) == encode.call_count == 2
    for i, call in enumerate(encode.call_args_list):
        assert call.args[0][0] is mels[i]
        assert call.args[1] is model.audio_encoder.speech_embeddings
        assert call.args[2] is model.audio_encoder.tokenizer
        assert items[i] is expected[i]


def test_reject_incomplete_pair_before_encoding(model):
    with pytest.raises(ValueError, match="segment metadata"):
        model.embed_multimodal(va_audio_features=[torch.ones(20, 128)])


def test_encoder_error_propagates_once(model):
    model.visual = Mock(side_effect=RuntimeError("vision failed"))
    with pytest.raises(RuntimeError, match="vision failed"):
        model.embed_multimodal(
            pixel_values=torch.zeros(4, 8),
            image_grid_thw=torch.tensor([[1, 2, 2]]),
        )
    model.visual.assert_called_once()


def test_other_checkpoint_uses_upstream(monkeypatch):
    from vllm.model_executor.models.mimo_v2_omni import MiMoV2OmniForCausalLM

    init = Mock(return_value=None)
    monkeypatch.setattr(MiMoV2OmniForCausalLM, "__init__", init)
    cfg = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace()))
    MiMoV26OmniForCausalLM(vllm_config=cfg, prefix="base")
    init.assert_called_once_with(vllm_config=cfg, prefix="base")


def test_untrusted_model_rejected_before_tower_construction():
    hf = SimpleNamespace(
        model_type="mimo_v2",
        attention_projection_layout="split",
        head_dim=192,
        v_head_dim=128,
        add_swa_attention_sink_bias=True,
        audio_config={},
        auto_map={"AutoModelForCausalLM": "modeling_mimo_v2.MiMoV2ForCausalLM"},
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf, trust_remote_code=False)
    )
    with pytest.raises(ValueError, match="trusted BF16"):
        MiMoV26OmniForCausalLM(vllm_config=cfg)


@pytest.mark.parametrize(
    "vision,audio", [(True, False), (False, True), (False, False), (True, True)]
)
def test_only_requested_towers_are_constructed(monkeypatch, tmp_path, vision, audio):
    from safetensors.torch import save_file

    from vllm_fl.models import mimo_v2_omni as omni

    hf = SimpleNamespace(
        vision_config={"depth": 28}, audio_config={"channels": 20}, num_hidden_layers=48
    )
    model = SimpleNamespace(
        hf_config=hf, trust_remote_code=True, dtype=torch.bfloat16, model=tmp_path
    )
    ref = SimpleNamespace(load_audio_tokenizer=Mock())
    if vision:
        ref.visual = torch.nn.Module()
        ref.visual.merger = SimpleNamespace(
            ln_q=torch.nn.LayerNorm(4),
            mlp=[torch.nn.Linear(4, 4), None, torch.nn.Linear(4, 4)],
        )
    if audio:
        ref.audio_encoder = torch.nn.Module()
        ref.audio_encoder.input_local_transformer = torch.nn.Module()
        ref.speech_embeddings = torch.nn.ModuleList()
        ref.audio_tokenizer = SimpleNamespace(encoder=torch.nn.Linear(4, 4, bias=False))
        path = tmp_path / "audio_tokenizer"
        path.mkdir()
        save_file({"encoder.weight": torch.ones(4, 4)}, path / "model.safetensors")
    factory = Mock(return_value=ref)
    monkeypatch.setattr(omni.AutoModelForCausalLM, "from_config", factory)
    visual, encoder = omni._build_towers(model, vision=vision, audio=audio)
    assert isinstance(visual, torch.nn.Identity) == (not vision)
    if vision:
        merger = visual.merger
        assert isinstance(merger.ln_q, torch.nn.RMSNorm)
        assert merger.ln_q.normalized_shape == (4,)
        assert merger.ln_q.eps == 1e-6
        assert merger.ln_q.weight.dtype == model.dtype
        assert merger.mlp[0].bias is None
        assert merger.mlp[2].bias is None
    assert isinstance(encoder, torch.nn.Identity) == (not audio)
    assert ref.load_audio_tokenizer.call_count == int(audio)
    if vision or audio:
        cfg = factory.call_args.args[0]
        assert (cfg.vision_config is not None) == vision
        assert (cfg.audio_config is not None) == audio
        assert cfg.num_hidden_layers == 0
    else:
        factory.assert_not_called()
    assert hf.num_hidden_layers == 48
    assert hf.vision_config and hf.audio_config


def test_weight_loader_ignores_disabled_audio(model):
    from vllm.model_executor.models.utils import StageMissingLayer

    model.visual = torch.nn.Linear(2, 2, bias=False)
    model.audio_encoder = StageMissingLayer("audio_tower", torch.nn.Identity())
    expected = torch.eye(2)
    loaded = model.load_weights(
        [
            ("audio_encoder.projection.weight", torch.zeros(2, 2)),
            ("speech_embeddings.0.weight", torch.zeros(3, 2)),
            ("visual.weight", expected),
        ]
    )
    assert loaded == {"visual.weight"}
    torch.testing.assert_close(model.visual.weight, expected)


def test_interleaved_video_is_one_scheduler_item(model):
    model.visual = Mock(spatial_merge_size=2, return_value=torch.tensor([[1.0], [2.0]]))
    model.audio_encoder = SimpleNamespace(
        get_audio_feature=Mock(return_value=torch.tensor([[3.0], [4.0], [5.0]])),
        speech_embeddings=object(),
        tokenizer=object(),
    )
    items = model.embed_multimodal(
        pixel_values_videos=torch.zeros(8, 8),
        video_grid_thw=torch.tensor([[2, 2, 2]]),
        va_audio_features=[torch.ones(20, 128)],
        video_audio_n_segs=torch.tensor([2]),
        video_audio_seg_lens=torch.tensor([[1, 2]]),
    )
    assert len(items) == 1
    torch.testing.assert_close(
        items[0].flatten(), torch.tensor([1.0, 3.0, 2.0, 4.0, 5.0])
    )


@pytest.mark.parametrize("fps,samples", [(0, 48000), (float("nan"), 48000), (2, 300)])
def test_invalid_track_timing(fps, samples):
    from vllm_fl.models.mimo_v2_omni import _paired_clip

    meta = {"fps": fps, "audio": (torch.zeros(samples), 24000)}
    with pytest.raises(ValueError, match="frame rate|durations"):
        _paired_clip(
            torch.zeros(4, 8, 8, 3), meta, SimpleNamespace(audio_sampling_rate=24000)
        )


def test_track_participates_in_video_hash():
    from vllm.multimodal.hasher import MultiModalHasher

    from vllm_fl.models.mimo_v2_omni import _VideoWithAudio

    frames = torch.zeros(8, 8, 8, 3, dtype=torch.uint8)

    def key(value):
        metadata = {"fps": 2.0, "audio": (torch.full((96000,), value), 24000)}
        item = _VideoWithAudio([(frames, metadata)])
        return MultiModalHasher.hash_kwargs("blake3", video=item.get_item_for_hash(0))

    assert key(0.0) == key(0.0)
    assert key(0.0) != key(0.5)


@pytest.mark.parametrize(
    "count,lengths", [(0, []), (2, [2]), (2, [0, 1]), (3, [1, 1, 1])]
)
def test_invalid_groups_fail_before_visual_encoding(model, count, lengths):
    model.visual = Mock()
    with pytest.raises(ValueError, match="segment boundaries"):
        model.embed_multimodal(
            video_grid_thw=torch.tensor([[2, 2, 2]]),
            va_audio_features=[torch.ones(20, 128)],
            video_audio_n_segs=torch.tensor([count]),
            video_audio_seg_lens=torch.tensor([lengths]),
        )
    model.visual.assert_not_called()


@pytest.mark.parametrize("grouping,expected", [(0, [6, 6, 6, 8]), (-1, [26])])
def test_last_audio_token_is_kept(grouping, expected):
    from vllm.transformers_utils.processors.mimo_v2_omni import Content, MiMoVLProcessor

    from vllm_fl.models.mimo_v2_omni import _paired_clip

    tokenizer = Mock()
    tokenizer.encode.return_value = [1]
    processor = MiMoVLProcessor(
        tokenizer=tokenizer,
        video_audio_interleave_length=grouping,
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_min_pixels=4096,
        image_max_pixels=4096,
        video_min_pixels=4096,
        video_max_pixels=4096,
        video_total_max_pixels=16384,
        fps=2,
        audio_group_size=4,
        audio_input_id_per_second=25,
        video_token_id=2,
        audio_token_id=3,
        vision_start_token_id=4,
        vision_end_token_id=5,
        audio_start_token_id=6,
        audio_end_token_id=7,
        video_start_token_id=8,
        video_end_token_id=9,
        pad_token_id=0,
    )
    frames = torch.zeros(8, 64, 64, 3, dtype=torch.uint8)
    metadata = {"fps": 2, "audio": (torch.zeros(96000), 24000)}
    clip = _paired_clip(frames, metadata, processor)
    result = processor.process([Content(type="video_audio", content=clip)])
    assert result.video_audio_seg_lens == expected
    assert (result.input_ids == 3).sum().item() == 26


def test_missing_track_is_not_silently_dropped(model):
    with pytest.raises(ValueError, match="Missing audio features"):
        model.embed_multimodal(video_audio_n_segs=torch.tensor([2]))
