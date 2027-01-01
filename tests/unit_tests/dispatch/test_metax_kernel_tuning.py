# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def tuning(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax import kernel_tuning as module

    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "launched"

    kda = SimpleNamespace(run=original)
    tables = {}
    moe = SimpleNamespace(
        get_embedded_moe_configs=lambda: (tables, {}),
        _get_device_name=SimpleNamespace(cache_clear=lambda: None),
    )
    modules = {
        "vllm.models.glm5next.nvidia.ops.third_party.kda.fused_recurrent": SimpleNamespace(
            fused_recurrent_gated_delta_rule_fwd_kernel=kda
        ),
        "flaggems_vllm.ops.fused_moe": moe,
    }
    config = {
        "kda_recurrent": {
            64: {"BV": 64, "num_warps": 4, "num_stages": 1, "query_lengths": [1, 2]}
        },
        "moe": {"key": "288,256,int8_w8a8,0,0", "tokens": {128: {"BLOCK_SIZE_M": 16}}},
    }
    monkeypatch.setattr(
        module, "get_effective_config", lambda: {"kernel_launch_configs": config}
    )
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=modules.__getitem__)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MetaX C550")
    return SimpleNamespace(
        module=module,
        kda=kda,
        tables=tables,
        config=config,
        calls=calls,
        original=original,
        modules=modules,
    )


def test_selected_kda_grid_and_moe_stage_configs(tuning):
    tuning.module.configure_kernel_tuning()
    args = dict(
        N=64,
        T=128,
        H=8,
        HV=8,
        K=128,
        V=128,
        BK=128,
        IS_KDA=True,
        COMPUTE_GATE=True,
        q=SimpleNamespace(dtype=torch.bfloat16),
        BV=8,
        num_warps=1,
        num_stages=3,
        grid=(512, 16, 1),
    )
    assert tuning.kda.run(**args) == "launched"
    selected = tuning.calls[-1][1]
    assert (
        selected["BV"],
        selected["num_warps"],
        selected["num_stages"],
        selected["grid"],
    ) == (64, 4, 1, (512, 2, 1))
    assert args["BV"] == 8
    stages = tuning.tables["MetaX_C550"]["288,256,int8_w8a8,0,0"][128]
    stages["gemm1"]["BLOCK_SIZE_M"] = 32
    assert stages["gemm2"]["BLOCK_SIZE_M"] == 16


def test_wy_native_tuner_selection_is_idempotent(tuning):
    tuner = SimpleNamespace(configs=[object()], cache={})
    tuning.modules["vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"] = (
        SimpleNamespace(recompute_w_u_fwd_kernel=SimpleNamespace(fn=tuner))
    )
    tuning.config["kda_wy"] = {"num_warps": 4, "num_stages": 1}
    tuning.module.configure_kernel_tuning()
    chosen = tuner.configs
    assert len(chosen) == 1
    assert (chosen[0].num_warps, chosen[0].num_stages) == (4, 1)
    tuning.module.configure_kernel_tuning()
    assert tuner.configs is chosen


def test_wy_late_selection_is_rejected(tuning):
    tuner = SimpleNamespace(configs=[object()], cache={"already-launched": object()})
    tuning.modules["vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"] = (
        SimpleNamespace(recompute_w_u_fwd_kernel=SimpleNamespace(fn=tuner))
    )
    tuning.config["kda_wy"] = {"num_warps": 4, "num_stages": 1}
    original = tuner.configs
    with pytest.raises(RuntimeError, match="before its first launch"):
        tuning.module.configure_kernel_tuning()
    assert tuner.configs is original


@pytest.mark.parametrize("choice", [None, {}])
def test_wy_unconfigured_keeps_native_candidates(tuning, choice):
    original = [object()]
    tuner = SimpleNamespace(configs=original, cache={})
    tuning.modules["vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"] = (
        SimpleNamespace(recompute_w_u_fwd_kernel=SimpleNamespace(fn=tuner))
    )
    tuning.config["kda_wy"] = choice
    tuning.module.configure_kernel_tuning()
    assert tuner.configs is original
    assert not hasattr(tuner, "_fl_metax_wy_config")


def test_wy_non_c550_keeps_native_candidates(tuning, monkeypatch):
    original = [object()]
    tuner = SimpleNamespace(configs=original, cache={})
    tuning.modules["vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"] = (
        SimpleNamespace(recompute_w_u_fwd_kernel=SimpleNamespace(fn=tuner))
    )
    tuning.config["kda_wy"] = {"num_warps": 4, "num_stages": 1}
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "other device")
    tuning.module.configure_kernel_tuning()
    assert tuner.configs is original
    assert not hasattr(tuner, "_fl_metax_wy_config")


def test_wy_unqualified_parameters_are_rejected(tuning):
    tuning.config["kda_wy"] = {"num_warps": 4, "num_stages": 4}
    with pytest.raises(ValueError, match="validated four-warp single-stage"):
        tuning.module.configure_kernel_tuning()
    assert tuning.kda.run is tuning.original
    assert tuning.tables == {}


def test_wy_selection_rolls_back(tuning):
    original = [object()]
    tuner = SimpleNamespace(configs=original, cache={})
    tuning.modules["vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"] = (
        SimpleNamespace(recompute_w_u_fwd_kernel=SimpleNamespace(fn=tuner))
    )
    tuning.config["kda_wy"] = {"num_warps": 4, "num_stages": 1}
    del tuning.modules["flaggems_vllm.ops.fused_moe"]
    with pytest.raises(KeyError):
        tuning.module.configure_kernel_tuning()
    assert tuner.configs is original
    assert not hasattr(tuner, "_fl_metax_wy_config")


def test_rejection_insert_uses_one_warp_without_changing_arguments(tuning):
    kernel = SimpleNamespace(run=tuning.original)
    tuning.modules["vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils"] = (
        SimpleNamespace(_insert_resampled_kernel=kernel)
    )
    tuning.config["rejection_insert"] = {"num_warps": 1}
    tuning.module.configure_kernel_tuning()
    first = kernel.run
    token = object()
    kwargs = dict(num_warps=4, PADDED_RESAMPLE_NUM_BLOCKS=256, grid=(64,))
    assert kernel.run(token, **kwargs) == "launched"
    assert tuning.calls[-1] == (
        (token,),
        dict(num_warps=1, PADDED_RESAMPLE_NUM_BLOCKS=256, grid=(64,)),
    )
    assert kwargs["num_warps"] == 4
    tuning.module.configure_kernel_tuning()
    assert kernel.run is first


def test_rejection_insert_rolls_back_on_later_registration_failure(tuning):
    kernel = SimpleNamespace(run=tuning.original)
    tuning.modules["vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils"] = (
        SimpleNamespace(_insert_resampled_kernel=kernel)
    )
    tuning.config["rejection_insert"] = {"num_warps": 1}
    del tuning.modules["flaggems_vllm.ops.fused_moe"]
    with pytest.raises(KeyError):
        tuning.module.configure_kernel_tuning()
    assert kernel.run is tuning.original


@pytest.mark.parametrize(
    "change",
    [
        {"IS_KDA": False},
        {"T": 192},
        {"N": 63},
        {"BK": 64, "grid": (512, 16, 2)},
        {"q": SimpleNamespace(dtype=torch.float32)},
    ],
)
def test_unqualified_kda_inputs_use_original_launch(tuning, change):
    tuning.module.configure_kernel_tuning()
    args = dict(
        N=64,
        T=128,
        H=8,
        HV=8,
        K=128,
        V=128,
        BK=128,
        IS_KDA=True,
        COMPUTE_GATE=True,
        q=SimpleNamespace(dtype=torch.bfloat16),
        BV=8,
        grid=(512, 16, 1),
    )
    args.update(change)
    tuning.kda.run(**args)
    assert tuning.calls[-1][1] == args


def test_positional_kernel_arguments_keep_original_launch(tuning):
    tuning.module.configure_kernel_tuning()
    query = SimpleNamespace(dtype=torch.bfloat16)
    kwargs = dict(
        N=64,
        T=128,
        H=8,
        HV=8,
        K=128,
        V=128,
        BK=128,
        IS_KDA=True,
        COMPUTE_GATE=True,
        BV=8,
        grid=(512, 16, 1),
    )
    tuning.kda.run(query, **kwargs)
    assert tuning.calls[-1] == ((query,), kwargs)


def test_installation_failure_rolls_back_kernel_parameters(tuning):
    del tuning.modules["flaggems_vllm.ops.fused_moe"]
    with pytest.raises(KeyError):
        tuning.module.configure_kernel_tuning()
    assert tuning.kda.run is tuning.original


def test_invalid_moe_entry_leaves_no_device_table(tuning):
    tuning.config["moe"]["tokens"][128] = None
    with pytest.raises(ValueError, match="must be dictionaries"):
        tuning.module.configure_kernel_tuning()
    assert tuning.tables == {}
    assert tuning.kda.run is tuning.original


def test_moe_stage_entries_keep_independent_launches(tuning):
    first = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_K": 256, "SWAP_AB": True}
    second = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_K": 128}
    tuning.config["moe"]["tokens"][128] = {"gemm1": first, "gemm2": second}
    tuning.module.configure_kernel_tuning()
    stages = tuning.tables["MetaX_C550"]["288,256,int8_w8a8,0,0"][128]
    assert stages == {"gemm1": first, "gemm2": second}
    stages["gemm1"]["BLOCK_SIZE_K"] = 512
    assert first["BLOCK_SIZE_K"] == 256
    assert stages["gemm2"]["BLOCK_SIZE_K"] == 128


@pytest.mark.parametrize(
    "entry",
    [
        {"gemm1": {"BLOCK_SIZE_M": 16}},
        {"gemm1": {}, "gemm2": {}},
        {"gemm1": {"BLOCK_SIZE_M": 16}, "gemm2": {"BLOCK_SIZE_M": 32}},
        {"gemm1": {"BLOCK_SIZE_M": 16}, "gemm2": None},
    ],
)
def test_invalid_moe_stages_roll_back_before_table_install(tuning, entry):
    tuning.config["moe"]["tokens"][128] = entry
    with pytest.raises(ValueError, match="MoE stage"):
        tuning.module.configure_kernel_tuning()
    assert tuning.tables == {}
    assert tuning.kda.run is tuning.original


def test_moe_non_c550_keeps_library_scheduling(tuning, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "other device")
    tuning.module.configure_kernel_tuning()
    assert tuning.tables == {}
