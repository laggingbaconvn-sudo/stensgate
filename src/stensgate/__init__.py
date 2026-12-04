"""stensgate: tensor-level middleware gate for PyTorch models backed by safetensors."""

from .exceptions import (
    GateAutoBlockedWarning,
    GateLoadFailedError,
    GatePushBackForbiddenError,
    GatePushBackMismatchError,
    GateTakeInvalidError,
    GateTakeUnexpectedError,
    StensgateError,
)
from .gate import EditContext, Gate, load, load_safetensors_into, wrap
from .toolkit import TensorStats, force_range, remove_nan, replace, stats

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Gate",
    "EditContext",
    "TensorStats",
    "wrap",
    "load",
    "load_safetensors_into",
    "remove_nan",
    "force_range",
    "replace",
    "stats",
    "StensgateError",
    "GateLoadFailedError",
    "GateTakeUnexpectedError",
    "GateTakeInvalidError",
    "GatePushBackForbiddenError",
    "GatePushBackMismatchError",
    "GateAutoBlockedWarning",
]
