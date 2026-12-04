import torch


def supports_minicpm5(vllm_config, model_config=None):
    model = model_config or getattr(vllm_config, "model_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    hf_config = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
    geometry = (
        getattr(hf_config, "num_hidden_layers", None),
        getattr(hf_config, "hidden_size", None),
        getattr(hf_config, "intermediate_size", None),
        getattr(hf_config, "num_attention_heads", None),
        getattr(hf_config, "num_key_value_heads", None),
        getattr(hf_config, "head_dim", None),
        getattr(hf_config, "vocab_size", None),
    )
    return (
        geometry == (42, 2048, 6144, 16, 2, 128, 130560)
        and "LlamaForCausalLM" in (getattr(hf_config, "architectures", None) or ())
        and model.dtype == torch.bfloat16
        and not model.quantization
        and parallel is not None
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and getattr(vllm_config, "speculative_config", None) is None
    )
