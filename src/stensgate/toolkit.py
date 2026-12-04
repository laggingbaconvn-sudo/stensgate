"""Built-in v1 tensor/list surgery toolkit (PEP8 snake_case), latency-optimized."""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import isinf, isnan, sqrt
from typing import Any, Callable, Union

import torch

DataLike = Union[torch.Tensor, list[Any]]


@dataclass(frozen=True)
class TensorStats:
    """Health summary returned by stats()."""

    shape: tuple[int, ...]
    numel: int
    dtype: str
    min: float | None
    max: float | None
    mean: float | None
    std: float | None
    nan_count: int
    inf_count: int
    count: int | None = None
    idx: list[Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "numel": self.numel,
            "dtype": self.dtype,
            "min": self.min,
            "max": self.max,
            "mean": self.mean,
            "std": self.std,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "count": self.count,
            "idx": self.idx,
        }

    def __str__(self) -> str:
        base = (
            f"TensorStats(shape={self.shape}, numel={self.numel}, dtype={self.dtype}, "
            f"min={self.min}, max={self.max}, mean={self.mean}, std={self.std}, "
            f"nan={self.nan_count}, inf={self.inf_count}"
        )
        if self.count is not None:
            base += f", count={self.count}, idx_len={len(self.idx) if self.idx is not None else 0}"
        return base + ")"


def _infer_list_shape(data: Any) -> tuple[int, ...]:
    if not isinstance(data, list):
        return ()
    if not data:
        return (0,)
    return (len(data),) + _infer_list_shape(data[0])


def _map_nested_list(data: Any, fn: Callable[[Any], Any]) -> Any:
    if isinstance(data, list):
        return [_map_nested_list(item, fn) for item in data]
    return fn(data)


def _flatten_list(data: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, list):
                out.extend(_flatten_list(item))
            else:
                out.append(item)
    else:
        out.append(data)
    return out


def remove_nan(
    data: DataLike,
    val: float | int = 0.0,
    change: str = "both",
) -> DataLike:
    """Replace NaN and/or Inf values with val.

    change:
      - 'both' (default): replace both NaN and +/-Inf
      - 'nan': replace only NaN
      - 'inf': replace only +/-Inf
    """
    target = change if change in {"both", "nan", "inf"} else change.strip().lower()
    if target not in {"both", "nan", "inf"}:
        raise ValueError(f"remove_nan 'change' must be 'both', 'nan', or 'inf', got {change!r}")

    if isinstance(data, torch.Tensor):
        if not data.is_floating_point() and not data.is_complex():
            return data.clone()
        fval = float(val)
        if target == "both":
            return torch.nan_to_num(data, nan=fval, posinf=fval, neginf=fval)
        if target == "nan":
            return data.masked_fill(torch.isnan(data), val)
        return data.masked_fill(torch.isinf(data), val)

    if isinstance(data, list):
        try:
            if target == "both":
                return [val if (isnan(x) or isinf(x)) else x for x in data]
            if target == "nan":
                return [val if isnan(x) else x for x in data]
            return [val if isinf(x) else x for x in data]
        except TypeError:
            if target == "both":
                return _map_nested_list(
                    data,
                    lambda x: val if isinstance(x, float) and (isnan(x) or isinf(x)) else x,
                )
            if target == "nan":
                return _map_nested_list(
                    data, lambda x: val if isinstance(x, float) and isnan(x) else x
                )
            return _map_nested_list(
                data, lambda x: val if isinstance(x, float) and isinf(x) else x
            )

    raise TypeError(f"remove_nan expects torch.Tensor or list, got {type(data).__name__}")


def force_range(
    data: DataLike,
    l: float | int,
    r: float | int,
    mode: str = "auto",
) -> DataLike:
    """Force values into [min(l, r), max(l, r)].

    mode:
      - 'auto' (default): < lo -> lo, > hi -> hi
      - 'max': any value outside [lo, hi] (< lo or > hi) -> hi
      - 'min': any value outside [lo, hi] (< lo or > hi) -> lo
    """
    m = mode if mode in {"auto", "min", "max"} else mode.strip().lower()
    if m not in {"auto", "min", "max"}:
        raise ValueError(f"force_range mode must be 'auto', 'min', or 'max', got {mode!r}")

    lo, hi = (l, r) if l <= r else (r, l)

    if isinstance(data, torch.Tensor):
        if m == "auto":
            return torch.clamp(data, min=lo, max=hi)
        fill_val = hi if m == "max" else lo
        return data.masked_fill((data < lo) | (data > hi), fill_val)

    if isinstance(data, list):
        try:
            if m == "auto":
                return [lo if v < lo else (hi if v > hi else v) for v in data]
            fill_val = hi if m == "max" else lo
            return [fill_val if (v < lo or v > hi) else v for v in data]
        except TypeError:
            if m == "auto":
                return _map_nested_list(data, lambda v: lo if v < lo else (hi if v > hi else v))
            fill_val = hi if m == "max" else lo
            return _map_nested_list(data, lambda v: fill_val if (v < lo or v > hi) else v)

    raise TypeError(f"force_range expects torch.Tensor or list, got {type(data).__name__}")


def _set_nested_list_index(
    data: list[Any], idx: int | slice | tuple[Any, ...], new_val: Any
) -> None:
    if isinstance(idx, tuple):
        if len(idx) == 1:
            _set_nested_list_index(data, idx[0], new_val)
            return
        head, tail = idx[0], idx[1:]
        if isinstance(head, slice):
            for sub in data[head]:
                _set_nested_list_index(sub, tail, new_val)
        else:
            _set_nested_list_index(data[head], tail, new_val)
        return

    if isinstance(idx, slice):
        for i in range(*idx.indices(len(data))):
            data[i] = new_val
    else:
        data[idx] = new_val


def _clone_nested_list(data: Any) -> Any:
    if isinstance(data, list):
        return [_clone_nested_list(item) for item in data]
    return data


def replace(
    data: DataLike,
    target: Any,
    new_val: float | int = 0,
    *,
    by: str = "auto",
) -> DataLike:
    """Replace elements by index/slice coordinate or by value/predicate condition (default new_val=0)."""
    mode = by if by in {"auto", "index", "value"} else by.strip().lower()
    if mode not in {"auto", "index", "value"}:
        raise ValueError(f"replace 'by' must be 'auto', 'index', or 'value', got {by!r}")

    if mode == "auto":
        mode = (
            "index"
            if isinstance(target, (slice, tuple, int)) and not isinstance(target, bool)
            else "value"
        )

    if isinstance(data, torch.Tensor):
        if mode == "index":
            out = data.clone()
            out[target] = new_val
            return out
        # Use masked_fill directly (single async kernel, no clone() + index_put_ sync).
        if callable(target):
            mask = target(data)
            if not isinstance(mask, torch.Tensor):
                mask = torch.as_tensor(mask, dtype=torch.bool, device=data.device)
            elif mask.dtype != torch.bool:
                mask = mask.to(torch.bool)
            return data.masked_fill(mask, new_val)
        if isinstance(target, torch.Tensor) and target.dtype == torch.bool:
            return data.masked_fill(target, new_val)
        if isinstance(target, float) and isnan(target):
            return data.masked_fill(torch.isnan(data), new_val)
        return data.masked_fill(data == target, new_val)

    if isinstance(data, list):
        if mode == "index":
            out = data.copy() if not (data and isinstance(data[0], list)) else _clone_nested_list(data)
            _set_nested_list_index(out, target, new_val)
            return out
        has_nested = bool(data) and any(isinstance(x, list) for x in data)
        if callable(target):
            if not has_nested:
                return [new_val if target(v) else v for v in data]
            return _map_nested_list(data, lambda v: new_val if target(v) else v)
        if isinstance(target, float) and isnan(target):
            if not has_nested:
                try:
                    return [new_val if isnan(v) else v for v in data]
                except TypeError:
                    pass
            return _map_nested_list(
                data, lambda v: new_val if isinstance(v, float) and isnan(v) else v
            )
        if not has_nested:
            return [new_val if v == target else v for v in data]
        return _map_nested_list(data, lambda v: new_val if v == target else v)

    raise TypeError(f"replace expects torch.Tensor or list, got {type(data).__name__}")


def _collect_list_coords(
    data: Any,
    matcher: Callable[[Any], bool],
    prefix: tuple[int, ...] = (),
    out: list[Any] | None = None,
) -> list[Any]:
    if out is None:
        out = []
    if isinstance(data, list):
        for i, item in enumerate(data):
            _collect_list_coords(item, matcher, prefix + (i,), out)
    else:
        coord = prefix[0] if len(prefix) == 1 else prefix
        if matcher(data):
            out.append(coord)
    return out


def stats(
    data: DataLike,
    condition: Any = None,
    *,
    print_summary: bool = False,
) -> TensorStats:
    """Compute tensor/list health summary plus optional condition count and coordinates."""
    cond_count: int | None = None
    cond_idx: list[Any] | None = None

    if isinstance(data, torch.Tensor):
        t = data.detach()
        shape = tuple(t.shape)
        numel = t.numel()
        dtype_str = str(t.dtype)

        if numel == 0:
            nan_count = 0
            inf_count = 0
            min_v = max_v = mean_v = std_v = None
        elif t.is_floating_point() or t.is_complex():
            # Fast clean path avoids separate isnan/isinf reductions & nonzero finite extraction.
            if not t.is_complex() and bool(torch.isfinite(t).all().item()):
                nan_count = 0
                inf_count = 0
                f32 = t.reshape(-1) if t.dtype == torch.float32 else t.reshape(-1).to(torch.float32)
            else:
                nan_t = torch.isnan(t).sum()
                inf_t = torch.isinf(t).sum()
                nan_count, inf_count = (int(v) for v in torch.stack([nan_t, inf_t]).tolist())
                finite = t.abs()[torch.isfinite(t)] if t.is_complex() else t[torch.isfinite(t)]
                f32 = finite if finite.dtype == torch.float32 else finite.to(torch.float32)

            if f32.numel() == 0:
                min_v = max_v = mean_v = std_v = None
            elif f32.numel() == 1:
                v0 = float(f32[0].item())
                min_v = max_v = mean_v = v0
                std_v = 0.0
            else:
                min_t, max_t = torch.aminmax(f32)
                var_t, mean_t = torch.var_mean(f32, unbiased=False)
                # Single batched device->host transfer for all 4 summary scalars.
                min_v, max_v, mean_v, var_v = torch.stack([min_t, max_t, mean_t, var_t]).tolist()
                std_v = sqrt(max(0.0, var_v))
        else:
            nan_count = 0
            inf_count = 0
            f32 = t.reshape(-1).to(torch.float32)
            min_t, max_t = torch.aminmax(f32)
            var_t, mean_t = torch.var_mean(f32, unbiased=False)
            min_v, max_v, mean_v, var_v = torch.stack([min_t, max_t, mean_t, var_t]).tolist()
            std_v = sqrt(max(0.0, var_v)) if numel > 1 else 0.0

        if condition is not None:
            if callable(condition):
                cond_mask = condition(t)
                if not isinstance(cond_mask, torch.Tensor):
                    cond_mask = torch.as_tensor(cond_mask, dtype=torch.bool, device=t.device)
                elif cond_mask.dtype != torch.bool:
                    cond_mask = cond_mask.to(torch.bool)
            elif isinstance(condition, torch.Tensor) and condition.dtype == torch.bool:
                cond_mask = condition
            elif isinstance(condition, float) and isnan(condition):
                cond_mask = (
                    torch.isnan(t)
                    if (t.is_floating_point() or t.is_complex())
                    else torch.zeros_like(t, dtype=torch.bool)
                )
            else:
                cond_mask = t == condition

            coords = torch.nonzero(cond_mask, as_tuple=False)
            cond_count = int(coords.shape[0])
            if t.ndim <= 1:
                cond_idx = coords.reshape(-1).tolist()
            else:
                cond_idx = list(map(tuple, coords.tolist()))

        summary = TensorStats(
            shape=shape,
            numel=numel,
            dtype=dtype_str,
            min=min_v,
            max=max_v,
            mean=mean_v,
            std=std_v,
            nan_count=nan_count,
            inf_count=inf_count,
            count=cond_count,
            idx=cond_idx,
        )
    elif isinstance(data, list):
        has_nested = bool(data) and any(isinstance(x, list) for x in data)
        shape = (len(data),) if not has_nested else _infer_list_shape(data)
        flat = data if not has_nested else _flatten_list(data)
        numel = len(flat)

        finite: list[float] = []
        nan_count = 0
        inf_count = 0
        try:
            for v in flat:
                if isnan(v):
                    nan_count += 1
                elif isinf(v):
                    inf_count += 1
                else:
                    finite.append(float(v))
        except TypeError:
            finite = []
            nan_count = 0
            inf_count = 0
            for v in flat:
                if isinstance(v, float):
                    if isnan(v):
                        nan_count += 1
                    elif isinf(v):
                        inf_count += 1
                    else:
                        finite.append(v)
                else:
                    finite.append(float(v))

        if not finite:
            min_v = max_v = mean_v = std_v = None
        else:
            n_fin = len(finite)
            min_v = min(finite)
            max_v = max(finite)
            mean_v = sum(finite) / n_fin
            std_v = sqrt(sum((v - mean_v) ** 2 for v in finite) / n_fin)

        if condition is not None:
            if not has_nested:
                if callable(condition):
                    cond_idx = [i for i, v in enumerate(flat) if condition(v)]
                elif isinstance(condition, float) and isnan(condition):
                    cond_idx = [i for i, v in enumerate(flat) if isinstance(v, float) and isnan(v)]
                else:
                    cond_idx = [i for i, v in enumerate(flat) if v == condition]
            else:
                if callable(condition):
                    matcher = condition
                elif isinstance(condition, float) and isnan(condition):
                    matcher = lambda v: isinstance(v, float) and isnan(v)
                else:
                    matcher = lambda v: v == condition
                cond_idx = _collect_list_coords(data, matcher)
            cond_count = len(cond_idx)

        summary = TensorStats(
            shape=shape,
            numel=numel,
            dtype="list",
            min=min_v,
            max=max_v,
            mean=mean_v,
            std=std_v,
            nan_count=nan_count,
            inf_count=inf_count,
            count=cond_count,
            idx=cond_idx,
        )
    else:
        raise TypeError(f"stats expects torch.Tensor or list, got {type(data).__name__}")

    if print_summary:
        print(summary)
    return summary
