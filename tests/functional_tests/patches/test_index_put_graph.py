import pytest
import torch

from vllm_fl.patches.index_put import _masked_scalar_fill, patch_flaggems_index_put

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton GPU"),
]


@pytest.fixture(scope="module", autouse=True)
def registered_ops():
    gems = pytest.importorskip("flag_gems")
    with pytest.MonkeyPatch.context() as patch:
        for name in ("_FULL_CONFIG", "FULL_CONFIG_BY_FUNC", "current_work_registrar"):
            patch.setattr(gems, name, getattr(gems, name))
        patch_flaggems_index_put()
        names = ["index_put_", "_index_put_impl_"]
        lib = torch.library.Library("aten", "IMPL")
        try:
            gems.only_enable(lib=lib, include=names)
            assert set(names) <= set(gems.all_registered_keys())
            yield
        finally:
            lib._destroy()


def test_blacklist():
    from unittest.mock import Mock

    import flag_gems

    library = Mock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            flag_gems, "current_work_registrar", flag_gems.current_work_registrar
        )
        flag_gems.enable(lib=library, unused=["index_put_"])
    ops = {call.args[0]: call.args[1] for call in library.impl.call_args_list}
    assert "index_put_" not in ops
    assert (
        ops["_index_put_impl_"]
        is flag_gems.FULL_CONFIG_BY_FUNC["_index_put_impl_"][0][1]
    )


index_put_ = torch.ops.aten.index_put_.default
_index_put_impl_ = torch.ops.aten._index_put_impl_.default


@pytest.mark.parametrize("op", [index_put_, _index_put_impl_])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("shape", [(4,), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_masked_graph(op, device, shape, dtype):
    data = torch.ones(4, 2, 8, 8, device="cuda", dtype=dtype)
    mask = torch.zeros(shape, device=data.device, dtype=torch.bool)
    value = torch.tensor(0, device=device, dtype=data.dtype)
    assert op(data, [mask], value) is data
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(data, [mask], value)
    for count in (1, 0, 4):
        mask[:count] = True
        data.fill_(1)
        graph.replay()
        torch.testing.assert_close(
            data,
            (~mask)
            .reshape(*shape, *([1] * (4 - len(shape))))
            .expand_as(data)
            .to(data.dtype),
        )
        mask.zero_()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_respect_helper_opt_out(monkeypatch, device):
    from importlib import import_module

    def disabled(*args, **kwargs):
        pytest.fail("An unregistered FlagGems helper was called directly")

    monkeypatch.setattr(
        import_module("flag_gems.ops.masked_fill"), "masked_fill_", disabled
    )
    monkeypatch.setattr(
        import_module("flag_gems.ops.where"), "where_self_out", disabled
    )
    data = torch.ones(2, 4, device="cuda")
    mask = torch.tensor([True, False], device="cuda")
    value = torch.tensor(0.0, device=device)
    index_put_(data, [mask], value)
    torch.testing.assert_close(data.cpu(), torch.tensor([[0.0] * 4, [1.0] * 4]))


def test_masked_fallback():
    data = torch.ones(4, 2, device="cuda")
    mask = data[:, 0].bool()
    scalar = data.new_zeros(())
    assert not _masked_scalar_fill(data, [mask], scalar, True)
    assert not _masked_scalar_fill(data, [mask], data, False)
    assert not _masked_scalar_fill(data, [mask[:2]], scalar, False)
    assert not _masked_scalar_fill(data, [None, mask], scalar, False)
    assert not _masked_scalar_fill(data, [mask.long()], scalar, False)


def test_masked_device_scalar_replay():
    data = torch.zeros(6, 2, device="cuda")
    mask = torch.zeros(6, dtype=torch.bool, device=data.device)
    value = data.new_zeros(())
    index_put_(data, [mask], value)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index_put_(data, [mask], value)
    for scalar in (3.5, -1.25):
        value.fill_(scalar)
        mask[::2] = True
        graph.replay()
        torch.testing.assert_close(data[::2], torch.full_like(data[::2], scalar))
        torch.testing.assert_close(data[1::2], torch.zeros_like(data[1::2]))
