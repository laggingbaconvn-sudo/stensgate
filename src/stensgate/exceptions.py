"""Custom exceptions and warnings for stensgate."""


class StensgateError(Exception):
    """Base exception for all stensgate errors."""


class GateLoadFailedError(StensgateError):
    """Raised when loading a model or safetensors weights fails."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Gate.load failed: {message}")


class GateTakeUnexpectedError(StensgateError):
    """Raised when shape, element count, or format dimensions in Gate.take are invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Gate.take unexpected: {message}")


class GateTakeInvalidError(StensgateError):
    """Raised when Gate.take is called in an invalid state or with an invalid layer/mode."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Gate.take invalid: {message}")


class GatePushBackForbiddenError(StensgateError):
    """Raised when Gate.push_back is called outside edit mode."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Gate.push_back forbidden: {message}")


class GatePushBackMismatchError(StensgateError):
    """Raised when pushed tensor violates dtype, shape, or numerical integrity checks."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Gate.push_back mismatch: {message}")


class GateAutoBlockedWarning(UserWarning):
    """Issued when an active edit layer falls back to block because push_back was skipped."""
