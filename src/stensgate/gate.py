"""Core Gate runtime: wrap/load safetensors models, feed, take (w/b/e), and push_back."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file

from .convert import convert_output
from .exceptions import (
    GateAutoBlockedWarning,
    GateLoadFailedError,
    GatePushBackForbiddenError,
    GatePushBackMismatchError,
    GateTakeInvalidError,
)

_UNSET = object()

_COMMON_LAYER_ATTRS = (
    "layers",
    "blocks",
    "h",
    "model.layers",
    "encoder.layers",
    "decoder.layers",
    "transformer.h",
)


class _GateStopSignal(Exception):
    """Internal control-flow exception raised by block or edit pre-hooks."""

    def __init__(self, layer_idx: int) -> None:
        self.layer_idx = layer_idx
        super().__init__()


@dataclass
class _CapturedActivation:
    layer_idx: int
    extra_args: tuple[Any, ...]
    kwargs: dict[str, Any]
    original_shape: tuple[int, ...]
    original_dtype: torch.dtype
    original_device: torch.device


@dataclass
class _CommittedEdit:
    tensor: torch.Tensor
    extra_args: tuple[Any, ...]
    kwargs: dict[str, Any]


def _normalize_mode(mode: str) -> str:
    if not isinstance(mode, str):
        raise GateTakeInvalidError(f"mode must be a string, got {type(mode).__name__}")
    key = mode.strip().lower()
    mapping = {
        "w": "watch",
        "watch": "watch",
        "b": "block",
        "block": "block",
        "e": "edit",
        "edit": "edit",
    }
    if key not in mapping:
        raise GateTakeInvalidError(
            f"unknown mode '{mode}'; expected 'w'/'watch', 'b'/'block', or 'e'/'edit'"
        )
    return mapping[key]


def _resolve_attr(obj: Any, dotted_path: str) -> Any:
    cur = obj
    for part in dotted_path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _discover_layers(
    model: nn.Module,
    layers: Sequence[nn.Module] | None = None,
    layers_attr: str | None = None,
) -> list[nn.Module]:
    if layers is not None:
        layer_list = list(layers)
        if not layer_list:
            raise GateLoadFailedError("provided layers sequence is empty")
        return layer_list

    if layers_attr is not None:
        resolved = _resolve_attr(model, layers_attr)
        if resolved is None or not isinstance(resolved, (nn.ModuleList, nn.Sequential, list, tuple)):
            raise GateLoadFailedError(
                f"layers_attr='{layers_attr}' did not resolve to a layer sequence on {type(model).__name__}"
            )
        layer_list = list(resolved)
        if not layer_list:
            raise GateLoadFailedError(f"layers_attr='{layers_attr}' resolved to an empty sequence")
        return layer_list

    if isinstance(model, (nn.Sequential, nn.ModuleList)):
        layer_list = list(model)
        if layer_list:
            return layer_list

    for candidate in _COMMON_LAYER_ATTRS:
        resolved = _resolve_attr(model, candidate)
        if isinstance(resolved, (nn.ModuleList, nn.Sequential)) and len(resolved) > 0:
            return list(resolved)

    best: list[nn.Module] = []
    for _, mod in model.named_modules():
        if isinstance(mod, (nn.ModuleList, nn.Sequential)) and len(mod) > len(best):
            best = list(mod)
    if best:
        return best

    raise GateLoadFailedError(
        f"could not auto-detect sequential layers on {type(model).__name__}; "
        "pass layers=[...] or layers_attr=..."
    )


def _infer_model_device(model: nn.Module) -> str:
    for param in model.parameters():
        return str(param.device)
    for buf in model.buffers():
        return str(buf.device)
    return "cpu"


def load_safetensors_into(
    model: nn.Module,
    safetensors_path: str,
    *,
    strict: bool = True,
    device: str | None = None,
) -> dict[str, str]:
    """Load safetensors weights into an nn.Module and return file metadata."""
    if not os.path.isfile(safetensors_path):
        raise GateLoadFailedError(f"safetensors file not found: '{safetensors_path}'")

    target_device = device or _infer_model_device(model)
    try:
        with safe_open(safetensors_path, framework="pt", device=target_device) as handle:
            metadata = dict(handle.metadata() or {})
        state_dict = safetensors_load_file(safetensors_path, device=target_device)
        incompatible = model.load_state_dict(state_dict, strict=strict)
    except Exception as exc:
        raise GateLoadFailedError(str(exc)) from exc

    if strict and (incompatible.missing_keys or incompatible.unexpected_keys):
        raise GateLoadFailedError(
            f"state_dict mismatch: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return metadata


class EditContext:
    """Sandbox context manager opened by gate.edit(...)."""

    def __init__(
        self,
        gate: Gate,
        target_layers: list[int],
        *,
        skipcheck: bool = False,
        I_know_what_I_am_doing: bool = False,
    ) -> None:
        self._gate = gate
        self.target_layers = sorted(set(target_layers))
        self.skipcheck = skipcheck
        self.I_know_what_I_am_doing = I_know_what_I_am_doing
        self._pulled_layers: set[int] = set()
        self._pushed_layers: set[int] = set()
        self._auto_blocked = False
        self._last_output: Any = None

    @property
    def auto_blocked(self) -> bool:
        return self._auto_blocked

    @property
    def output(self) -> Any:
        return self._last_output

    def __enter__(self) -> EditContext:
        for layer_idx in self.target_layers:
            self._gate._validate_layer_index(layer_idx, caller="take")
        return self

    def pull(
        self,
        layer: int,
        fmt: str | None = None,
        *dims: int,
        pad: bool = True,
        pool: str = "truncate",
    ) -> Any:
        """Pull tensor entering the target layer inside the edit sandbox."""
        if layer not in self.target_layers:
            raise GateTakeInvalidError(
                f"layer {layer} is not in edit sandbox layers {self.target_layers}"
            )
        self._pulled_layers.add(layer)
        return self._gate.take(layer, "edit", fmt, *dims, pad=pad, pool=pool)

    def push_back(
        self,
        tensor: Any,
        layer: int | None = None,
        *,
        skipcheck: bool | None = None,
        I_know_what_I_am_doing: bool | None = None,
        run_forward: bool | None = None,
    ) -> Any:
        """Commit edited tensor back into target layer.

        When editing multiple layers, intermediate pushes commit immediately without
        running downstream layers until the final layer or explicit run().
        """
        resolved_layer = layer
        if resolved_layer is None:
            pending = sorted(self._pulled_layers - self._pushed_layers)
            if len(pending) == 1:
                resolved_layer = pending[0]
            elif len(self.target_layers) == 1:
                resolved_layer = self.target_layers[0]
            else:
                raise GatePushBackForbiddenError(
                    "multi-layer edit requires specifying layer=... in push_back()"
                )

        if resolved_layer not in self.target_layers:
            raise GatePushBackForbiddenError(
                f"layer {resolved_layer} is not part of this edit sandbox {self.target_layers}"
            )

        effective_skipcheck = self.skipcheck if skipcheck is None else skipcheck
        effective_yolo = (
            self.I_know_what_I_am_doing
            if I_know_what_I_am_doing is None
            else I_know_what_I_am_doing
        )

        # In multi-layer edit, wait until the last target layer before executing full tail,
        # unless caller explicitly asks run_forward=True.
        is_last = resolved_layer == self.target_layers[-1]
        should_run = is_last if run_forward is None else run_forward

        result = self._gate.push_back(
            tensor,
            target_layer=resolved_layer,
            skipcheck=effective_skipcheck,
            I_know_what_I_am_doing=effective_yolo,
            _commit_only=not should_run,
        )
        self._pushed_layers.add(resolved_layer)
        if should_run:
            self._last_output = result
        return result

    def run(self) -> Any:
        """Execute the remaining forward pass using committed edits in this context."""
        if not self._pushed_layers:
            if not self.skipcheck:
                self._auto_blocked = True
                warnings.warn(
                    f"Gate.edit auto-blocked: push_back not called for layers {self.target_layers}",
                    GateAutoBlockedWarning,
                    stacklevel=2,
                )
                self._gate._clear_edit_state()
                return None
        self._last_output = self._gate._resume_from_committed_edits()
        return self._last_output

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None:
            return False

        unpushed = [l for l in self._pulled_layers if l not in self._pushed_layers]
        if unpushed and not self.skipcheck:
            self._auto_blocked = True
            self._gate._auto_blocked = True
            warnings.warn(
                f"Gate.edit auto-blocked: push_back was not called at layer(s) {unpushed}",
                GateAutoBlockedWarning,
                stacklevel=2,
            )
            self._gate._clear_edit_state()
        return False


class Gate:
    """Tensor-level middleware wrapping a PyTorch nn.Module backed by safetensors."""

    def __init__(
        self,
        model: nn.Module,
        safetensors_path: str | None = None,
        *,
        strict: bool = True,
        layers: Sequence[nn.Module] | None = None,
        layers_attr: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.safetensors_path = safetensors_path
        self.metadata: dict[str, str] = {}

        if safetensors_path is not None:
            self.metadata = load_safetensors_into(
                self.model, safetensors_path, strict=strict, device=device
            )

        self.layers: list[nn.Module] = _discover_layers(
            self.model, layers=layers, layers_attr=layers_attr
        )

        self._feed_args: tuple[Any, ...] | None = None
        self._feed_kwargs: dict[str, Any] = {}
        self._active_edit: _CapturedActivation | None = None
        self._committed_edits: dict[int, _CommittedEdit] = {}
        self._layer_return_specs: dict[int, tuple[bool, int]] = {}
        self._cached_specs_count: int = 0
        self._last_mode: str | None = None
        self._last_output: Any = None
        self._auto_blocked: bool = False

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def auto_blocked(self) -> bool:
        return self._auto_blocked

    @property
    def last_output(self) -> Any:
        return self._last_output

    def _validate_layer_index(self, layer_idx: int, *, caller: str) -> None:
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise GateTakeInvalidError(f"layer must be an int, got {layer_idx!r}")
        if layer_idx < 0 or layer_idx >= len(self.layers):
            msg = f"layer {layer_idx} out of range (model has {len(self.layers)} layers)"
            if caller == "push_back":
                raise GatePushBackForbiddenError(msg)
            raise GateTakeInvalidError(msg)

    def feed(self, *args: Any, **kwargs: Any) -> Gate:
        """Bind input tensors/kwargs for subsequent take() and push_back() calls."""
        if not args and not kwargs:
            raise GateTakeInvalidError("feed() requires at least one input tensor or keyword argument")
        self._feed_args = args
        self._feed_kwargs = kwargs
        self._active_edit = None
        self._committed_edits.clear()
        self._last_mode = None
        self._last_output = None
        self._auto_blocked = False
        return self

    def edit(
        self,
        layer: int | None = None,
        *,
        layers: Iterable[int] | None = None,
        skipcheck: bool = False,
        I_know_what_I_am_doing: bool = False,
    ) -> EditContext:
        """Open a safe-by-default edit sandbox for one or multiple layers."""
        targets: list[int] = []
        if layer is not None:
            targets.append(layer)
        if layers is not None:
            targets.extend(layers)
        if not targets:
            raise GateTakeInvalidError("edit() requires layer=... or layers=[...]")
        return EditContext(
            self,
            targets,
            skipcheck=skipcheck,
            I_know_what_I_am_doing=I_know_what_I_am_doing,
        )

    def _clear_edit_state(self) -> None:
        self._active_edit = None
        self._last_mode = "block"

    def _run_with_capture(
        self,
        target_layer: int,
        mode: str,
        fmt: str | None,
        dims: tuple[int, ...],
        *,
        pad: bool,
        pool: str,
    ) -> tuple[Any, _CapturedActivation | None, Any]:
        """Run forward pass, converting directly inside the hook to avoid extra tensor copies."""
        assert self._feed_args is not None
        converted_holder: list[Any] = []
        captured_meta: list[_CapturedActivation] = []
        handles: list[Any] = []
        patched_forwards: list[tuple[nn.Module, Any]] = []

        # Determine earliest prior committed edit strictly before target_layer to fast-skip earlier blocks.
        prior_layers = [idx for idx in self._committed_edits if idx < target_layer]
        resume_from = max(prior_layers) if prior_layers else 0
        need_specs = self._cached_specs_count < target_layer

        def _make_spec_hook(idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                if isinstance(out, tuple):
                    self._layer_return_specs[idx] = (True, len(out))
                else:
                    self._layer_return_specs[idx] = (False, 1)

            return _hook

        def _make_inject_hook(idx: int):
            edit = self._committed_edits[idx]

            def _pre_hook(_mod: nn.Module, _args: tuple[Any, ...], _kwargs: dict[str, Any]):
                return (edit.tensor, *edit.extra_args), dict(edit.kwargs)

            return _pre_hook

        def _target_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            if not args or not isinstance(args[0], torch.Tensor):
                raise GateTakeInvalidError(
                    f"layer {target_layer} did not receive a Tensor as its primary input"
                )
            t = args[0]
            # Convert in-place inside hook from t.detach() without cloning the whole intermediate tensor.
            converted_holder.append(
                convert_output(t.detach(), fmt, dims, pad=pad, pool=pool)
            )
            if mode == "edit":
                captured_meta.append(
                    _CapturedActivation(
                        layer_idx=target_layer,
                        extra_args=tuple(args[1:]),
                        kwargs=dict(kwargs),
                        original_shape=tuple(t.shape),
                        original_dtype=t.dtype,
                        original_device=t.device,
                    )
                )
            if mode in {"block", "edit"}:
                raise _GateStopSignal(target_layer)
            return None

        try:
            for idx in range(resume_from):
                mod = self.layers[idx]
                orig_fwd = mod.forward
                patched_forwards.append((mod, orig_fwd))
                is_tuple, tuple_len = self._layer_return_specs.get(idx, (False, 1))
                mod.forward = _make_stub_forward(is_tuple, tuple_len)  # type: ignore[method-assign]

            if resume_from in self._committed_edits:
                handles.append(
                    self.layers[resume_from].register_forward_pre_hook(
                        _make_inject_hook(resume_from), with_kwargs=True
                    )
                )

            if need_specs:
                start_spec = max(resume_from, self._cached_specs_count)
                for idx in range(start_spec, target_layer):
                    handles.append(self.layers[idx].register_forward_hook(_make_spec_hook(idx)))

            handles.append(
                self.layers[target_layer].register_forward_pre_hook(
                    _target_pre_hook, with_kwargs=True
                )
            )

            full_output: Any = None
            try:
                full_output = self.model(*self._feed_args, **self._feed_kwargs)
            except _GateStopSignal:
                full_output = None
            if need_specs:
                self._cached_specs_count = max(self._cached_specs_count, target_layer)
        finally:
            for handle in handles:
                handle.remove()
            for mod, orig_fwd in patched_forwards:
                mod.forward = orig_fwd  # type: ignore[method-assign]

        if not converted_holder:
            raise GateTakeInvalidError(
                f"layer {target_layer} was never executed during forward pass"
            )
        meta = captured_meta[0] if captured_meta else None
        return converted_holder[0], meta, full_output

    def take(
        self,
        layer: int | str,
        mode: Any = _UNSET,
        format: Any = _UNSET,
        *dims: int,
        pad: bool = True,
        pool: str = "truncate",
    ) -> list[Any] | torch.Tensor:
        """Intercept the tensor entering `layer` (output of `layer - 1`).

        Signature order places `*dims` at the end so 1D vectors (`64`) and N-D tensors
        (`8, 64` or `2, 8, 64`) can be specified naturally.
        """
        # Support optional signature style: gate.take("weights.safetensors", 5, "e", ...)
        if isinstance(layer, str):
            if self.safetensors_path is None or os.path.abspath(layer) != os.path.abspath(
                self.safetensors_path
            ):
                self.metadata = load_safetensors_into(self.model, layer)
                self.safetensors_path = layer
            if mode is _UNSET or isinstance(mode, str) or isinstance(mode, bool) or not isinstance(mode, int):
                raise GateTakeInvalidError(
                    "when passing safetensors path first, the second argument must be layer index (int)"
                )
            actual_layer: int = mode
            actual_mode: str = "watch" if format is _UNSET else format
            if dims:
                if dims[0] is None or isinstance(dims[0], str):
                    actual_fmt: str | None = dims[0]
                    actual_dims: tuple[int, ...] = dims[1:]
                else:
                    actual_fmt = None
                    actual_dims = dims
            else:
                actual_fmt = None
                actual_dims = ()
            layer = actual_layer
            resolved_mode: str = actual_mode
            resolved_format: str | None = actual_fmt
            dims = actual_dims
        else:
            resolved_mode = "watch" if mode is _UNSET else mode
            resolved_format = None if format is _UNSET else format

        # If a previous edit layer was left dangling without push_back, auto-block it safely.
        if self._active_edit is not None and self._last_mode == "edit":
            self._auto_blocked = True
            warnings.warn(
                f"Gate.edit auto-blocked: push_back was not called for layer {self._active_edit.layer_idx}",
                GateAutoBlockedWarning,
                stacklevel=2,
            )
            self._active_edit = None

        if self._feed_args is None:
            raise GateTakeInvalidError("no active input; call gate.feed(...) before gate.take(...)")

        self._validate_layer_index(layer, caller="take")
        canonical_mode = _normalize_mode(resolved_mode)

        converted, cap, full_output = self._run_with_capture(
            layer,
            canonical_mode,
            resolved_format,
            dims,
            pad=pad,
            pool=pool,
        )
        self._last_mode = canonical_mode
        if canonical_mode == "watch":
            self._active_edit = None
            self._last_output = full_output
        elif canonical_mode == "block":
            self._active_edit = None
            self._last_output = None
        else:  # edit
            self._active_edit = cap
            self._last_output = None

        return converted

    def _validate_pushed_tensor(
        self,
        pushed: Any,
        cap: _CapturedActivation,
        *,
        skipcheck: bool,
        I_know_what_I_am_doing: bool,
    ) -> torch.Tensor:
        if I_know_what_I_am_doing:
            if isinstance(pushed, torch.Tensor):
                return pushed
            return torch.as_tensor(pushed, dtype=cap.original_dtype, device=cap.original_device)

        if not isinstance(pushed, torch.Tensor):
            raise GatePushBackMismatchError(
                f"expected torch.Tensor with dtype {cap.original_dtype}, got {type(pushed).__name__}"
            )

        # Even with skipcheck=True, dtype check ALWAYS runs (only I_know_what_I_am_doing skips it).
        if pushed.dtype != cap.original_dtype:
            raise GatePushBackMismatchError(
                f"dtype mismatch: expected {cap.original_dtype}, got {pushed.dtype}"
            )

        if skipcheck:
            return pushed

        # Full integrity checks (shape + device + NaN/Inf) when skipcheck=False & yolo=False.
        if tuple(pushed.shape) != cap.original_shape:
            raise GatePushBackMismatchError(
                f"shape mismatch: expected {cap.original_shape}, got {tuple(pushed.shape)}"
            )

        if pushed.is_floating_point() or pushed.is_complex():
            # Single CPU-GPU sync instead of separate NaN and Inf reductions.
            if not bool(torch.isfinite(pushed).all().item()):
                raise GatePushBackMismatchError(
                    "numerical integrity failed: tensor contains NaN or Inf values"
                )

        if pushed.device != cap.original_device:
            return pushed.to(cap.original_device)
        return pushed

    def _resume_from_committed_edits(self) -> Any:
        assert self._feed_args is not None
        if not self._committed_edits:
            return self.model(*self._feed_args, **self._feed_kwargs)

        start_idx = max(self._committed_edits)
        handles: list[Any] = []
        patched_forwards: list[tuple[nn.Module, Any]] = []

        def _make_inject_hook(edit: _CommittedEdit):
            def _pre_hook(_mod: nn.Module, _args: tuple[Any, ...], _kwargs: dict[str, Any]):
                return (edit.tensor, *edit.extra_args), dict(edit.kwargs)

            return _pre_hook

        try:
            for idx in range(start_idx):
                mod = self.layers[idx]
                orig_fwd = mod.forward
                patched_forwards.append((mod, orig_fwd))
                is_tuple, tuple_len = self._layer_return_specs.get(idx, (False, 1))
                mod.forward = _make_stub_forward(is_tuple, tuple_len)  # type: ignore[method-assign]

            handles.append(
                self.layers[start_idx].register_forward_pre_hook(
                    _make_inject_hook(self._committed_edits[start_idx]), with_kwargs=True
                )
            )

            return self.model(*self._feed_args, **self._feed_kwargs)
        finally:
            for handle in handles:
                handle.remove()
            for mod, orig_fwd in patched_forwards:
                mod.forward = orig_fwd  # type: ignore[method-assign]

    def push_back(
        self,
        tensor: Any,
        target_layer: int | None = None,
        *,
        skipcheck: bool = False,
        I_know_what_I_am_doing: bool = False,
        _commit_only: bool = False,
    ) -> Any:
        """Validate and inject modified tensor at target_layer, then resume downstream layers."""
        if self._last_mode != "edit" or self._active_edit is None:
            raise GatePushBackForbiddenError(
                f"current mode is '{self._last_mode or 'none'}'; push_back only works after take(..., mode='edit')"
            )

        cap = self._active_edit
        if target_layer is not None:
            self._validate_layer_index(target_layer, caller="push_back")
            if target_layer != cap.layer_idx:
                raise GatePushBackForbiddenError(
                    f"target_layer={target_layer} does not match active edit layer {cap.layer_idx}"
                )

        validated = self._validate_pushed_tensor(
            tensor,
            cap,
            skipcheck=skipcheck,
            I_know_what_I_am_doing=I_know_what_I_am_doing,
        )

        self._committed_edits[cap.layer_idx] = _CommittedEdit(
            tensor=validated,
            extra_args=cap.extra_args,
            kwargs=cap.kwargs,
        )
        self._active_edit = None

        if _commit_only:
            return None

        out = self._resume_from_committed_edits()
        self._last_output = out
        return out

    def edit_pass(
        self,
        layer: int | dict[int, Any],
        fn: Any | None = None,
        format: str | None = "tensor",
        *dims: int,
        pad: bool = True,
        pool: str = "truncate",
        skipcheck: bool = False,
        I_know_what_I_am_doing: bool = False,
    ) -> Any:
        """Single-pass intercept -> user edit -> direct push_back into layer n without re-running model().

        Supports either:
          - Single layer: gate.edit_pass(6, fn, "tensor", 1, 128, 512)
          - Multi-layer:  gate.edit_pass({3: fn3, 7: fn7}, format="tensor", ...)
        If `fn` returns None and `skipcheck=False`, auto-blocks downstream layers immediately.
        """
        if self._feed_args is None:
            raise GateTakeInvalidError("no active input; call gate.feed(...) before gate.edit_pass(...)")

        if isinstance(layer, dict):
            layer_fns: dict[int, Any] = layer
            if not layer_fns:
                raise GateTakeInvalidError("edit_pass layer mapping cannot be empty")
        else:
            if fn is None or not callable(fn):
                raise GateTakeInvalidError("edit_pass requires a callable fn(x) for the target layer")
            layer_fns = {layer: fn}

        for idx, cb in layer_fns.items():
            self._validate_layer_index(idx, caller="take")
            if not callable(cb):
                raise GateTakeInvalidError(f"callback for layer {idx} must be callable")

        handles: list[Any] = []
        self._active_edit = None
        self._last_mode = "edit"
        self._auto_blocked = False

        def _make_edit_hook(idx: int, cb: Any):
            def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
                if not args or not isinstance(args[0], torch.Tensor):
                    raise GateTakeInvalidError(
                        f"layer {idx} did not receive a Tensor as its primary input"
                    )
                t = args[0]
                if format == "tensor" and not dims:
                    converted: Any = t.detach()
                else:
                    converted = convert_output(t.detach(), format, dims, pad=pad, pool=pool)
                edited = cb(converted)
                if edited is None:
                    if not skipcheck:
                        self._auto_blocked = True
                        self._last_mode = "block"
                        warnings.warn(
                            f"Gate.edit auto-blocked: callback returned None at layer {idx}",
                            GateAutoBlockedWarning,
                            stacklevel=2,
                        )
                        raise _GateStopSignal(idx)
                    return None

                cap = _CapturedActivation(
                    layer_idx=idx,
                    extra_args=tuple(args[1:]),
                    kwargs=dict(kwargs),
                    original_shape=tuple(t.shape),
                    original_dtype=t.dtype,
                    original_device=t.device,
                )
                validated = self._validate_pushed_tensor(
                    edited,
                    cap,
                    skipcheck=skipcheck,
                    I_know_what_I_am_doing=I_know_what_I_am_doing,
                )
                return (validated, *args[1:]), kwargs

            return _pre_hook

        try:
            for idx, cb in layer_fns.items():
                handles.append(
                    self.layers[idx].register_forward_pre_hook(
                        _make_edit_hook(idx, cb), with_kwargs=True
                    )
                )
            try:
                out = self.model(*self._feed_args, **self._feed_kwargs)
            except _GateStopSignal:
                out = None
        finally:
            for handle in handles:
                handle.remove()

        self._last_output = out
        return out


def _make_stub_forward(is_tuple: bool, tuple_len: int):
    def _stub(*args: Any, **kwargs: Any) -> Any:
        x = args[0] if args else None
        if not is_tuple:
            return x
        return (x,) + (None,) * max(0, tuple_len - 1)

    return _stub


def wrap(
    model: nn.Module,
    safetensors_path: str | None = None,
    *,
    strict: bool = True,
    layers: Sequence[nn.Module] | None = None,
    layers_attr: str | None = None,
    device: str | None = None,
) -> Gate:
    """Wrap a PyTorch model (optionally loading weights from .safetensors) with a stensgate Gate."""
    return Gate(
        model,
        safetensors_path=safetensors_path,
        strict=strict,
        layers=layers,
        layers_attr=layers_attr,
        device=device,
    )


def load(
    model: nn.Module,
    safetensors_path: str,
    *,
    strict: bool = True,
    layers: Sequence[nn.Module] | None = None,
    layers_attr: str | None = None,
    device: str | None = None,
) -> Gate:
    """Alias for wrap() when a safetensors weight file is required."""
    return wrap(
        model,
        safetensors_path=safetensors_path,
        strict=strict,
        layers=layers,
        layers_attr=layers_attr,
        device=device,
    )
