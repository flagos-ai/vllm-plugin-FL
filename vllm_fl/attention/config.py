"""FL attention aliases for vLLM's CUSTOM backend."""

import argparse

from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .registry import ALIASES, PROVIDERS
from vllm_fl.utils import is_oot_enabled

logger = init_logger("vllm." + __name__)


class _BackendOption(argparse.Action):
    def __init__(self, original):
        super().__init__(original.option_strings, original.dest)
        vars(self).update(vars(original))

    def __call__(self, parser, namespace, values, option_string=None):
        if self.dest == "attention_backend":
            name = values.lower() if isinstance(values, str) else None
            name = ALIASES.get(name, name)
            if name and name.partition("_v")[0] in PROVIDERS and name not in PROVIDERS:
                raise argparse.ArgumentError(
                    self, f"Unsupported FL attention version: {values}"
                )
            if name not in PROVIDERS:
                if getattr(namespace, "_fl_provider", False):
                    raise argparse.ArgumentError(self, "Conflicting attention backends")
                namespace.attention_backend = values
                return
            namespace._fl_provider = name
            namespace.attention_backend = "CUSTOM"
            values = namespace.additional_config
        elif not getattr(namespace, "_fl_provider", False):
            namespace.additional_config = values
            return
        options = {"backend": namespace._fl_provider}
        if (
            not isinstance(values, dict)
            or values.get("fl_attention", options) != options
        ):
            raise argparse.ArgumentError(self, "Conflicting FL attention configuration")
        namespace.additional_config = dict(values, fl_attention=options)


def update_attention_parser(parser):
    """Keep vLLM's option converters and accept either order of the two flags."""
    if parser is None:
        return
    actions = parser._option_string_actions
    if "--attention-backend" not in actions or "--additional-config" not in actions:
        return
    for name in ("--attention-backend", "--additional-config"):
        if not isinstance(actions[name], _BackendOption):
            if name == "--attention-backend":
                help_text = actions[name].help or ""
                actions[name].help = (
                    help_text + f" FL also accepts {', '.join((*PROVIDERS, *ALIASES))}."
                )
            actions[name] = _BackendOption(actions[name])


def provider_name(config):
    attention = getattr(config, "attention_config", None)
    if getattr(attention, "backend", None) != AttentionBackendEnum.CUSTOM:
        return None
    extra = getattr(config, "additional_config", None)
    options = extra.get("fl_attention") if isinstance(extra, dict) else None
    name = options.get("backend") if isinstance(options, dict) else None
    if not isinstance(name, str) or name not in PROVIDERS:
        return None
    if not is_oot_enabled():
        logger.warning_once(
            "Skipping %s because FL OOT is disabled, using the dispatched attention backend",
            name,
        )
        return None
    return name


def full_graph_requested(config):
    return (
        config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL
        and config.speculative_config is None
        and config.parallel_config.decode_context_parallel_size == 1
        and config.parallel_config.prefill_context_parallel_size == 1
        and not config.parallel_config.enable_dbo
    )
