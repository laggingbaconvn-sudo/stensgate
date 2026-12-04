"""Comprehensive tests for stensgate core (wrap/load, feed, take, push_back, toolkit)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file as safetensors_save_file

import stensgate
from stensgate import (
    GateAutoBlockedWarning,
    GateLoadFailedError,
    GatePushBackForbiddenError,
    GatePushBackMismatchError,
    GateTakeInvalidError,
    GateTakeUnexpectedError,
    force_range,
    remove_nan,
    replace,
    stats,
)


class TraceBlock(nn.Module):
    """Simple deterministic block that increments execution counter and adds bias."""

    def __init__(self, dim: int, add_val: float = 1.0, return_tuple: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(dim))
        self.register_buffer("add_val", torch.tensor(add_val, dtype=torch.float32))
        self.return_tuple = return_tuple
        self.calls = 0

    def forward(self, x: torch.Tensor, scale: float = 1.0):
        self.calls += 1
        y = (self.proj(x) + self.add_val) * scale
        if self.return_tuple:
            return y, None
        return y


class ToyNet(nn.Module):
    """Multi-layer toy network recording per-layer execution counts."""

    def __init__(self, num_layers: int = 5, dim: int = 4, return_tuple: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TraceBlock(dim, add_val=float(i + 1), return_tuple=return_tuple) for i in range(num_layers)]
        )
        self.head = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(dim))

    def reset_calls(self) -> None:
        for layer in self.layers:
            layer.calls = 0

    def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        h = x
        for layer in self.layers:
            out = layer(h, scale=scale)
            h = out[0] if isinstance(out, tuple) else out
        return self.head(h)


def _save_model_safetensors(model: nn.Module, path: Path, metadata: dict[str, str] | None = None) -> Path:
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(tensors, str(path), metadata=metadata or {"arch": "toynet"})
    return path


def test_load_safetensors_and_metadata(tmp_path: Path) -> None:
    ref = ToyNet(num_layers=4, dim=4)
    with torch.no_grad():
        ref.head.weight.fill_(2.0)
    sf_path = _save_model_safetensors(ref, tmp_path / "toy.safetensors", {"version": "1.0"})

    target = ToyNet(num_layers=4, dim=4)
    gate = stensgate.load(target, str(sf_path))
    assert gate.metadata == {"version": "1.0"}
    assert gate.num_layers == 4
    assert torch.allclose(target.head.weight, torch.full((4, 4), 2.0))


def test_load_failures_raise_prefix(tmp_path: Path) -> None:
    model = ToyNet()
    with pytest.raises(GateLoadFailedError, match=r"^Gate\.load failed:"):
        stensgate.load(model, str(tmp_path / "missing.safetensors"))

    bad_net = nn.Linear(4, 4)
    with pytest.raises(GateLoadFailedError, match=r"^Gate\.load failed:"):
        stensgate.wrap(bad_net)


def test_watch_mode_default_raw_list_and_full_pass() -> None:
    model = ToyNet(num_layers=4, dim=4)
    gate = stensgate.wrap(model)
    x_in = torch.zeros(1, 4)

    model.reset_calls()
    gate.feed(x_in)
    # Default mode="watch", default format="raw" -> list
    captured = gate.take(2)
    assert isinstance(captured, list)
    # Entering layer 2 = output after layer 0 (+1) and layer 1 (+2) -> [3, 3, 3, 3]
    assert captured == [3.0, 3.0, 3.0, 3.0]
    # Watch lets all 4 layers finish normally
    assert [l.calls for l in model.layers] == [1, 1, 1, 1]
    assert torch.allclose(gate.last_output, torch.full((1, 4), 10.0))


def test_block_mode_stops_downstream_layers() -> None:
    model = ToyNet(num_layers=5, dim=4)
    gate = stensgate.wrap(model)
    gate.feed(torch.zeros(1, 4))

    model.reset_calls()
    vec = gate.take(2, "b", "vec", 4)
    assert isinstance(vec, torch.Tensor)
    assert tuple(vec.shape) == (4,)
    assert torch.allclose(vec, torch.full((4,), 3.0))
    # Only layers 0 and 1 ran; layers 2, 3, 4 blocked!
    assert [l.calls for l in model.layers] == [1, 1, 0, 0, 0]
    assert gate.last_output is None


def test_format_vec_and_nd_tensor_padding_and_errors() -> None:
    model = ToyNet(num_layers=3, dim=4)
    gate = stensgate.wrap(model)
    gate.feed(torch.ones(1, 4))

    # Zero-pad 4 -> 8 for 1D vec
    v8 = gate.take(1, "w", "vector", 8)
    assert tuple(v8.shape) == (8,)
    assert torch.allclose(v8, torch.tensor([2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0]))

    # Rectangular 2D (3, 3) = 9 elements -> zero-padded from 4 elements
    t2d = gate.take(1, "w", "tensor", 3, 3)
    assert tuple(t2d.shape) == (3, 3)
    assert torch.allclose(t2d[0], torch.tensor([2.0, 2.0, 2.0]))
    assert torch.allclose(t2d[1], torch.tensor([2.0, 0.0, 0.0]))
    assert torch.allclose(t2d[2], torch.tensor([0.0, 0.0, 0.0]))

    # Arbitrary 3D (2, 2, 2)
    t3d = gate.take(1, "w", "tensor", 2, 2, 2)
    assert tuple(t3d.shape) == (2, 2, 2)

    # Pool='mean' downsamples cleanly
    v2 = gate.take(1, "w", "vec", 2, pool="mean")
    assert tuple(v2.shape) == (2,)
    assert torch.allclose(v2, torch.tensor([2.0, 2.0]))

    # pad=False triggers Gate.take unexpected when elements < target
    with pytest.raises(GateTakeUnexpectedError, match=r"^Gate\.take unexpected:"):
        gate.take(1, "w", "vec", 8, pad=False)

    # Missing dims triggers Gate.take unexpected
    with pytest.raises(GateTakeUnexpectedError, match=r"^Gate\.take unexpected:"):
        gate.take(1, "w", "vec")
    with pytest.raises(GateTakeUnexpectedError, match=r"^Gate\.take unexpected:"):
        gate.take(1, "w", "tensor")
    with pytest.raises(GateTakeUnexpectedError, match=r"^Gate\.take unexpected:"):
        gate.take(1, "w", "vec", 4, 4)


def test_take_with_path_first_signature(tmp_path: Path) -> None:
    model = ToyNet(num_layers=3, dim=4)
    sf_path = _save_model_safetensors(model, tmp_path / "m.safetensors")

    fresh = ToyNet(num_layers=3, dim=4)
    gate = stensgate.wrap(fresh)
    gate.feed(torch.zeros(1, 4))

    # Path-first with omitted mode/format -> defaults to watch & raw list
    res_raw = gate.take(str(sf_path), 1)
    assert res_raw == [1.0, 1.0, 1.0, 1.0]

    # Path-first with mode, format, *dims
    res_vec = gate.take(str(sf_path), 1, "b", "vec", 6)
    assert tuple(res_vec.shape) == (6,)


def test_take_invalid_states() -> None:
    model = ToyNet(num_layers=3, dim=4)
    gate = stensgate.wrap(model)

    with pytest.raises(GateTakeInvalidError, match=r"^Gate\.take invalid:"):
        gate.take(0)

    gate.feed(torch.zeros(1, 4))
    with pytest.raises(GateTakeInvalidError, match=r"^Gate\.take invalid:"):
        gate.take(99)
    with pytest.raises(GateTakeInvalidError, match=r"^Gate\.take invalid:"):
        gate.take(0, mode="invalid_mode")


def test_edit_push_back_skips_prior_layers_and_preserves_kwargs() -> None:
    model = ToyNet(num_layers=5, dim=4, return_tuple=True)
    gate = stensgate.wrap(model)
    gate.feed(torch.zeros(1, 4), scale=2.0)

    model.reset_calls()
    x = gate.take(3, "e", "tensor", 1, 4)
    # take stopped before layer 3
    assert [l.calls for l in model.layers] == [1, 1, 1, 0, 0]

    model.reset_calls()
    edited = torch.full_like(x, 100.0)
    out = gate.push_back(edited, target_layer=3)
    # Layers 0, 1, 2 were fast-skipped; only layers 3 and 4 executed!
    assert [l.calls for l in model.layers] == [0, 0, 0, 1, 1]
    # L3: (100 + 4) * 2 = 208; L4: (208 + 5) * 2 = 426
    assert torch.allclose(out, torch.full((1, 4), 426.0))


def test_push_back_three_safety_levels() -> None:
    model = ToyNet(num_layers=3, dim=4)
    gate = stensgate.wrap(model)
    gate.feed(torch.zeros(1, 4))

    # Forbidden outside edit mode
    gate.take(1, mode="watch")
    with pytest.raises(GatePushBackForbiddenError, match=r"^Gate\.push_back forbidden:"):
        gate.push_back(torch.zeros(1, 4))

    # Level 1 (Default): catches NaN, Inf, shape, dtype
    gate.take(1, mode="edit")
    with pytest.raises(GatePushBackMismatchError, match=r"^Gate\.push_back mismatch:.*NaN"):
        gate.push_back(torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]))

    with pytest.raises(GatePushBackMismatchError, match=r"^Gate\.push_back mismatch:.*shape"):
        gate.push_back(torch.zeros(4))

    with pytest.raises(GatePushBackMismatchError, match=r"^Gate\.push_back mismatch:.*dtype"):
        gate.push_back(torch.zeros(1, 4, dtype=torch.float64))

    # Level 2 (skipcheck=True): skips NaN/shape, STILL enforces dtype!
    with pytest.raises(GatePushBackMismatchError, match=r"^Gate\.push_back mismatch:.*dtype"):
        gate.push_back(torch.zeros(4, dtype=torch.float64), skipcheck=True)

    # skipcheck=True allows NaN if dtype matches float32
    out_nan = gate.push_back(torch.tensor([[float("nan"), 1.0, 1.0, 1.0]]), skipcheck=True)
    assert math.isnan(float(out_nan[0, 0]))

    # Level 3 (I_know_what_I_am_doing=True): skips ALL checks (even list conversion / shape)
    gate.feed(torch.zeros(1, 4))
    gate.take(1, mode="edit")
    out_yolo = gate.push_back([[10.0, 10.0, 10.0, 10.0]], I_know_what_I_am_doing=True)
    assert torch.allclose(out_yolo, torch.full((1, 4), 15.0))


def test_edit_context_multilayer_and_auto_block_on_forgotten_push() -> None:
    model = ToyNet(num_layers=5, dim=4)
    gate = stensgate.wrap(model)
    gate.feed(torch.zeros(1, 4))

    # Forgotten push_back inside with gate.edit(...) -> auto-blocks!
    with pytest.warns(GateAutoBlockedWarning, match=r"^Gate\.edit auto-blocked:"):
        with gate.edit(layer=2) as ctx:
            _ = ctx.pull(2, "tensor", 1, 4)
    assert ctx.auto_blocked is True
    assert gate.auto_blocked is True

    # Multi-layer edit: pull layer 1 -> push -> pull layer 3 -> push -> run!
    gate.feed(torch.zeros(1, 4))
    model.reset_calls()
    with gate.edit(layers=[1, 3]) as ctx:
        x1 = ctx.pull(1, "tensor", 1, 4)
        ctx.push_back(x1 + 10.0, layer=1)
        x3 = ctx.pull(3, "tensor", 1, 4)
        # Verify layer 1 edit propagated through layers 1 (+2) and 2 (+3): (1+10)+2+3 = 16
        assert torch.allclose(x3, torch.full((1, 4), 16.0))
        out = ctx.push_back(x3 + 100.0, layer=3)

    # Final: 116 + layer 3 (+4) + layer 4 (+5) = 125
    assert torch.allclose(out, torch.full((1, 4), 125.0))


def test_toolkit_functions_tensor_and_list() -> None:
    t = torch.tensor([[float("nan"), -5.0, float("inf"), 10.0]])
    # remove_nan: both (default), nan-only, inf-only, custom replacement value
    cleaned = remove_nan(t, val=0.0)
    assert torch.allclose(cleaned, torch.tensor([[0.0, -5.0, 0.0, 10.0]]))

    nan_only = remove_nan(t, val=9.0, change="nan")
    assert float(nan_only[0, 0]) == 9.0 and math.isinf(float(nan_only[0, 2]))

    inf_only = remove_nan(t, val=-9.0, change="inf")
    assert math.isnan(float(inf_only[0, 0])) and float(inf_only[0, 2]) == -9.0

    # force_range: auto clamps [l, r] regardless of argument order; max/min map out-of-range
    clamped = force_range(cleaned, 2.0, -1.0)
    assert torch.allclose(clamped, torch.tensor([[0.0, -1.0, 0.0, 2.0]]))
    assert torch.allclose(force_range(cleaned, -1.0, 2.0, mode="max"), torch.tensor([[0.0, 2.0, 0.0, 2.0]]))
    assert torch.allclose(force_range(cleaned, 2.0, -1.0, mode="min"), torch.tensor([[0.0, -1.0, 0.0, -1.0]]))

    # replace: default new_val=0, index/slice, callable condition, explicit value, NaN
    r_idx = replace(clamped, (0, 1))
    assert float(r_idx[0, 1]) == 0.0
    r_cond = replace(clamped, lambda v: v <= 0.0, -9.0)
    assert torch.allclose(r_cond, torch.tensor([[-9.0, -9.0, -9.0, 2.0]]))
    r_val = replace(clamped, 0, 7.0, by="value")
    assert torch.allclose(r_val, torch.tensor([[7.0, -1.0, 7.0, 2.0]]))
    r_nan = replace(t, float("nan"), 3.0)
    assert float(r_nan[0, 0]) == 3.0 and math.isinf(float(r_nan[0, 2]))

    # stats on Tensor (with and without condition)
    s_t = stats(t)
    assert s_t.shape == (1, 4)
    assert s_t.nan_count == 1
    assert s_t.inf_count == 1
    assert s_t.min == -5.0 and s_t.max == 10.0
    assert s_t.count is None and s_t.idx is None

    s_cond = stats(cleaned, lambda v: v == 0.0)
    assert s_cond.count == 2
    assert s_cond.idx == [(0, 0), (0, 2)]

    s_nan = stats(t, float("nan"))
    assert s_nan.count == 1 and s_nan.idx == [(0, 0)]

    # List equivalents (including remove_nan change modes, force_range min/max, stats condition)
    raw_list = [float("nan"), -2.0, float("inf"), 4.0]
    cleaned_list = remove_nan(raw_list, val=1.0)
    assert cleaned_list == [1.0, -2.0, 1.0, 4.0]
    nan_list = remove_nan(raw_list, val=-1.0, change="nan")
    assert nan_list[0] == -1.0 and math.isinf(nan_list[2])
    inf_list = remove_nan(raw_list, val=7.0, change="inf")
    assert math.isnan(inf_list[0]) and inf_list[2] == 7.0

    assert force_range(cleaned_list, 3.0, 0.0) == [1.0, 0.0, 1.0, 3.0]
    assert force_range(cleaned_list, 3.0, 0.0, mode="max") == [1.0, 3.0, 1.0, 3.0]
    assert force_range(cleaned_list, 0.0, 3.0, mode="min") == [1.0, 0.0, 1.0, 0.0]
    assert replace(cleaned_list, 1) == [1.0, 0, 1.0, 4.0]

    s_l = stats(raw_list, lambda v: isinstance(v, float) and v > 0 and not math.isinf(v))
    assert s_l.nan_count == 1 and s_l.inf_count == 1 and s_l.min == -2.0 and s_l.max == 4.0
    assert s_l.count == 1 and s_l.idx == [3]

    # 2D list stats condition coords
    s_l2d = stats([[0.0, 5.0], [5.0, 1.0]], 5.0)
    assert s_l2d.count == 2 and s_l2d.idx == [(0, 1), (1, 0)]


class MiniTransformer(nn.Module):
    """Embedding + Transformer blocks + head to verify int64 input_ids & fp16 behavior."""

    def __init__(self, vocab: int = 32, dim: int = 8, num_layers: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([TraceBlock(dim, add_val=0.5) for _ in range(num_layers)])
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def test_transformer_fp16_cpu_and_pool_mean() -> None:
    model = MiniTransformer(vocab=16, dim=8, num_layers=4).to(torch.float16)
    gate = stensgate.wrap(model)
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    gate.feed(ids)

    # pool="mean" on CPU float16 tensor (shape 1x3x8 = 24 -> 6)
    pooled = gate.take(2, "w", "vec", 6, pool="mean")
    assert pooled.dtype == torch.float16
    assert tuple(pooled.shape) == (6,)

    # Edit on fp16 transformer
    x2 = gate.take(2, "e", "tensor", 1, 3, 8)
    assert x2.dtype == torch.float16
    out = gate.push_back(remove_nan(x2), target_layer=2)
    assert out.dtype == torch.float16
    assert tuple(out.shape) == (1, 3, 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_fp16_safetensors_roundtrip(tmp_path: Path) -> None:
    ref = MiniTransformer(vocab=16, dim=8, num_layers=3).to(device="cuda", dtype=torch.float16)
    sf_path = _save_model_safetensors(ref, tmp_path / "cuda_fp16.safetensors")

    target = MiniTransformer(vocab=16, dim=8, num_layers=3).to(device="cuda", dtype=torch.float16)
    gate = stensgate.load(target, str(sf_path), device="cuda")
    ids = torch.tensor([[2, 4]], dtype=torch.long, device="cuda")
    gate.feed(ids)

    x = gate.take(1, "e", "tensor", 1, 2, 8)
    assert x.device.type == "cuda" and x.dtype == torch.float16
    out = gate.push_back(force_range(x, -1.0, 1.0), target_layer=1)
    assert out.device.type == "cuda" and out.dtype == torch.float16


def test_imperative_forgotten_push_back_warns_and_safetensors_mismatch(tmp_path: Path) -> None:
    m1 = ToyNet(num_layers=3, dim=4)
    sf_path = _save_model_safetensors(m1, tmp_path / "net3.safetensors")

    m4 = ToyNet(num_layers=4, dim=4)
    with pytest.raises(GateLoadFailedError, match=r"^Gate\.load failed:"):
        stensgate.load(m4, str(sf_path), strict=True)

    gate = stensgate.wrap(m1)
    gate.feed(torch.zeros(1, 4))
    _ = gate.take(1, "edit")
    with pytest.warns(GateAutoBlockedWarning, match=r"^Gate\.edit auto-blocked:"):
        _ = gate.take(2, "watch")
    assert gate.auto_blocked is True


def test_single_pass_edit_pass_and_multilayer_and_auto_block() -> None:
    model = ToyNet(num_layers=5, dim=4, return_tuple=True)
    gate = stensgate.wrap(model)
    gate.feed(torch.zeros(1, 4), scale=2.0)

    # Single-pass on layer 3 (runs each layer strictly ONCE!)
    model.reset_calls()
    out = gate.edit_pass(3, lambda x: x * 0.0 + 100.0)
    assert [l.calls for l in model.layers] == [1, 1, 1, 1, 1]
    assert torch.allclose(out, torch.full((1, 4), 426.0))

    # Multi-layer single-pass: layer 1 (+10) -> propagates to layer 3 (+100)
    model.reset_calls()
    out_multi = gate.edit_pass({1: lambda x: x + 10.0, 3: lambda x: x + 100.0})
    assert [l.calls for l in model.layers] == [1, 1, 1, 1, 1]
    # L0: 1 -> +10=11 -> L1:13 -> L2:16 -> +100=116 -> L3:120 -> L4:125 (scale=2 applied each layer)
    # Wait with scale=2.0:
    # L0: (0+1)*2=2 -> +10=12 -> L1:(12+2)*2=28 -> L2:(28+3)*2=62 -> +100=162 -> L3:(162+4)*2=332 -> L4:(332+5)*2=674
    assert torch.allclose(out_multi, torch.full((1, 4), 674.0))

    # Returning None with skipcheck=False auto-blocks downstream layers!
    model.reset_calls()
    with pytest.warns(GateAutoBlockedWarning, match=r"^Gate\.edit auto-blocked:"):
        out_blk = gate.edit_pass(2, lambda _x: None)
    assert out_blk is None
    assert gate.auto_blocked is True
    assert [l.calls for l in model.layers] == [1, 1, 0, 0, 0]

    # Safety level check in single-pass: NaN rejected unless skipcheck/yolo
    with pytest.raises(GatePushBackMismatchError, match=r"^Gate\.push_back mismatch:"):
        gate.edit_pass(2, lambda x: x.masked_fill(torch.ones_like(x, dtype=torch.bool), float("nan")))


