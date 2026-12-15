"""Typed exceptions for Cozy Creator's HTTP/SSE API."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .types import JsonValue, RunReason, RunRecord


class CozyError(Exception):
    """Base exception for all Cozy SDK errors and Calcifer HTTP refusals."""

    def __init__(
        self,
        message: str,
        *,
        kind: str | None = None,
        code: str | None = None,
        status: int | None = None,
        remedy: str | None = None,
        next_commands: list[str] | None = None,
        cause: str | None = None,
        retry_after_s: int | None = None,
        metadata: JsonValue = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind
        self.code = code
        self.status = status
        self.remedy = remedy
        self.next = list(next_commands) if next_commands else []
        self.cause = cause
        self.retry_after_s = retry_after_s
        self.metadata = metadata

    def __str__(self) -> str:
        prefix = f"[{self.code}] " if self.code else ""
        suffix = f" ({self.remedy})" if self.remedy else ""
        return f"{prefix}{self.message}{suffix}"


class CozyAuthError(CozyError):
    """Raised when Calcifer refuses credentials or rejects access (401/403)."""


class CozyUnavailableError(CozyError):
    """Raised when Calcifer is unreachable, not running, stopping, or at capacity."""


class CozyRunFailedError(CozyError):
    """Raised when a run settles in a failed (or canceled) terminal state."""

    def __init__(
        self,
        message: str,
        *,
        run: RunRecord,
        reason: RunReason | None = None,
    ) -> None:
        super().__init__(
            message,
            kind="run_failed",
            code=reason.code if reason is not None else "run_failed",
            remedy=reason.remedy if reason is not None else None,
        )
        self.run = run
        self.reason = reason
        self.traceback: str | None = reason.traceback if reason is not None else None


class CozyRunCanceledError(CozyRunFailedError):
    """Raised when a run settles in the canceled state."""

    def __init__(self, message: str, *, run: RunRecord, reason: RunReason | None = None) -> None:
        super().__init__(message, run=run, reason=reason)
        self.kind = "run_canceled"
        if self.code == "run_failed":
            self.code = "run_canceled"


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _int_or_none(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def error_from_response(status: int, body: bytes, fallback_message: str) -> CozyError:
    """Build a typed CozyError from a Calcifer HTTP error response."""
    kind: str | None = None
    code: str | None = None
    message = fallback_message
    remedy: str | None = None
    next_commands: list[str] = []
    cause: str | None = None
    retry_after_s: int | None = None
    metadata: JsonValue = None

    if body:
        try:
            decoded: object = json.loads(body.decode("utf-8", errors="replace"))
        except ValueError:
            decoded = None
        if isinstance(decoded, dict):
            err_obj = decoded.get("error")
            payload: object = err_obj if isinstance(err_obj, dict) else decoded
            if isinstance(payload, dict):
                kind = _str_or_none(payload.get("kind"))
                code = _str_or_none(payload.get("code"))
                msg = _str_or_none(payload.get("message"))
                if msg is not None:
                    message = msg
                remedy = _str_or_none(payload.get("remedy"))
                next_commands = _str_list(payload.get("next"))
                cause = _str_or_none(payload.get("cause"))
                retry_after_s = _int_or_none(payload.get("retry_after_s"))
                raw_meta = payload.get("metadata")
                if raw_meta is not None:
                    metadata = raw_meta

    if status in (401, 403) or kind in ("credential", "forbidden"):
        return CozyAuthError(
            message,
            kind=kind,
            code=code,
            status=status,
            remedy=remedy,
            next_commands=next_commands,
            cause=cause,
            retry_after_s=retry_after_s,
            metadata=metadata,
        )
    if status in (429, 502, 503, 504) or kind in ("unavailable", "capacity"):
        return CozyUnavailableError(
            message,
            kind=kind,
            code=code,
            status=status,
            remedy=remedy,
            next_commands=next_commands,
            cause=cause,
            retry_after_s=retry_after_s,
            metadata=metadata,
        )
    return CozyError(
        message,
        kind=kind,
        code=code,
        status=status,
        remedy=remedy,
        next_commands=next_commands,
        cause=cause,
        retry_after_s=retry_after_s,
        metadata=metadata,
    )
