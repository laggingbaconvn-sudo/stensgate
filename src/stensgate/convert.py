"""Format normalization utilities for Gate.take (raw, vec/vector, tensor)."""

from __future__ import annotations

import math
from typing import Any

import torch

from .exceptions import GateTakeUnexpectedError

_VALID_FORMATS = {"raw", "list", "vec", "vector", "tensor"}


def normalize_format_name(fmt: str | None) -> str:
    """Canonicalize format aliases to 'raw', 'vec', or 'tensor'."""
    if fmt is None:
        return "raw"
    key = fmt.strip().lower()
    if key not in _VALID_FORMATS:
        raise GateTakeUnexpectedError(
            f"unsupported format '{fmt}'; expected raw/list, vec/vector, or tensor"
        )
    if key in {"raw", "list"}:
        return "raw"
    if key in {"vec", "vector"}:
        return "vec"
    return "tensor"


def _validate_dims(fmt: str, dims: tuple[int, ...]) -> tuple[int, ...]:
    """Validate target dimensions for the requested output format."""
    for idx, dim in enumerate(dims):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise GateTakeUnexpectedError(
                f"dimension at position {idx} must be a positive int, got {dim!r}"
            )

    if fmt == "vec":
        if len(dims) == 0:
            raise GateTakeUnexpectedError(
                "format='vec' requires 1 dimension (x) at the end of take()"
            )
        if len(dims) > 1:
            raise GateTakeUnexpectedError(
                f"format='vec' accepts only 1 dimension (x), got {len(dims)} dims {dims}; "
                "use format='tensor' for multi-dimensional shapes"
            )
    elif fmt == "tensor" and len(dims) == 0:
        raise GateTakeUnexpectedError(
            "format='tensor' requires at least 1 dimension (*dims) at the end of take()"
        )
    return dims


def _fit_flat_tensor(
    flat: torch.Tensor,
    target_numel: int,
    *,
    pad: bool,
    pool: str,
    fmt: str,
    dims: tuple[int, ...],
) -> torch.Tensor:
    """Resize a 1D tensor to target_numel by truncating/pooling or zero-padding."""
    current = flat.numel()
    if current == target_numel:
        return flat

    if current < target_numel:
        if not pad:
            raise GateTakeUnexpectedError(
                f"expected at least {target_numel} elements for {fmt}{dims}, got {current}"
            )
        pad_tensor = torch.zeros(target_numel - current, dtype=flat.dtype, device=flat.device)
        return torch.cat([flat, pad_tensor], dim=0)

    # current > target_numel
    if pool == "mean":
        if flat.is_floating_point():
            pooled = torch.nn.functional.adaptive_avg_pool1d(
                flat.view(1, 1, -1), target_numel
            ).view(-1)
            return pooled.to(dtype=flat.dtype)
        # Integer tensors fall back to chunked float mean rounded back to dtype.
        pooled = torch.nn.functional.adaptive_avg_pool1d(
            flat.to(torch.float32).view(1, 1, -1), target_numel
        ).view(-1)
        return pooled.to(dtype=flat.dtype)

    if pool == "truncate":
        return flat[:target_numel]

    raise GateTakeUnexpectedError(f"unsupported pool mode '{pool}'; expected 'truncate' or 'mean'")


def convert_output(
    tensor: torch.Tensor,
    fmt: str | None = None,
    dims: tuple[int, ...] = (),
    *,
    pad: bool = True,
    pool: str = "truncate",
) -> list[Any] | torch.Tensor:
    """Convert an intercepted layer tensor into raw list, 1D vec, or N-D tensor."""
    canonical = normalize_format_name(fmt)
    validated_dims = _validate_dims(canonical, dims)
    flat = tensor.detach().reshape(-1)

    if canonical == "raw":
        if validated_dims:
            target_numel = math.prod(validated_dims)
            flat = _fit_flat_tensor(
                flat,
                target_numel,
                pad=pad,
                pool=pool,
                fmt="raw",
                dims=validated_dims,
            )
        return flat.tolist()

    target_numel = math.prod(validated_dims)
    fitted = _fit_flat_tensor(
        flat,
        target_numel,
        pad=pad,
        pool=pool,
        fmt=canonical,
        dims=validated_dims,
    )
    if canonical == "vec":
        return fitted
    return fitted.reshape(*validated_dims)
