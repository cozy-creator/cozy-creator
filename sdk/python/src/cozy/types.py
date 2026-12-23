"""Typed data models, target normalization, and ArtifactRef helpers for the Cozy SDK."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Literal, TypeAlias

from .errors import CozyError

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FENCE_RE = re.compile(r"^```(?:json|JSON)?\s*\n(.*?)\n```\s*$", re.DOTALL)


def _as_str(value: object, default: str = "") -> str:
    return value if isinstance(value, str) else default


def _as_opt_str(value: object) -> str | None:
    return value if isinstance(value, str) and value != "" else None


def _as_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    return value if isinstance(value, int) else default


def _as_opt_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def _as_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _as_opt_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _as_bool(value: object, default: bool = False) -> bool:
    return value if isinstance(value, bool) else default


def _as_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _as_dict(value: object) -> JsonObject:
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if isinstance(k, str)}


@dataclass(frozen=True)
class ParsedTarget:
    """Parsed canonical Cozy package target (`[org/]package/function[@release]`)."""

    org: str | None
    package: str
    function: str | None
    release: str | None
    canonical: str


def _is_passthrough_target(raw: str) -> bool:
    if raw.startswith(("./", "../", "/", "~", "https://", "git+https://")):
        return True
    if raw in (".", "..", "~"):
        return True
    if raw.endswith(".wasm") or ".wasm/" in raw:
        return True
    return False


def parse_target(raw: str) -> ParsedTarget:
    """Parse and validate a canonical Cozy target.

    Canonical syntax (Owner decision 2026-12-15):
    - Third-party: `org/package-name/function[@release]`
    - First-party (silent org): `package-name/function[@release]` (or `_/package-name/function[@release]`)
    """
    text = raw.strip()
    if not text:
        raise CozyError(
            "Target cannot be empty.",
            kind="usage",
            code="target_malformed",
            remedy="Pass `[org/]package/function[@release]` (for example `qwen-image-2/image`).",
        )
    if _is_passthrough_target(text):
        return ParsedTarget(org=None, package=text, function=None, release=None, canonical=text)

    if "@" in text:
        path_part, release_part = text.split("@", 1)
        release: str | None = release_part.strip()
        if not release or not _SEGMENT_RE.match(release):
            raise CozyError(
                f"{raw!r} has an invalid release qualifier.",
                kind="usage",
                code="target_malformed",
            )
        if release.lower() == "latest":
            release = None
    else:
        path_part = text
        release = None

    parts = path_part.split("/")
    if len(parts) > 3 or any(not p or not _SEGMENT_RE.match(p) for p in parts):
        raise CozyError(
            f"{raw!r} is not `[org/]package[/function][@release]`.",
            kind="usage",
            code="target_malformed",
            remedy="Use `package/function` for first-party packages or `org/package/function` for third-party packages.",
        )

    org: str | None = None
    package: str
    function: str | None = None

    if len(parts) == 1:
        package = parts[0].lower()
    elif len(parts) == 2:
        if parts[0] == "_":
            package = parts[1].lower()
        else:
            package = parts[0].lower()
            function = parts[1]
    else:
        if parts[0] == "_":
            package = parts[1].lower()
            function = parts[2]
        else:
            org = parts[0].lower()
            package = parts[1].lower()
            function = parts[2]

    if org is not None:
        base = f"{org}/{package}/{function}" if function is not None else f"{org}/{package}"
    else:
        base = f"{package}/{function}" if function is not None else package

    canonical = f"{base}@{release}" if release is not None else base
    return ParsedTarget(
        org=org,
        package=package,
        function=function,
        release=release,
        canonical=canonical,
    )


def normalize_target(target: str) -> str:
    """Normalize a Cozy target to canonical `[org/]package[/function][@release]` form."""
    return parse_target(target).canonical


@dataclass(frozen=True)
class ArtifactRef:
    """Detached reference to an output artifact that can be chained across runs with zero round-trips.

    Wire representations:
    - `artifact:sha256:<hex>` (content-addressed remote artifact)
    - `run:<run_id>/<output>` or `run:<run_id>/<output>/<index>` (run-scoped output reference)
    - `attempt:<req>/<kind>/<idx>` (attempt-scoped artifact reference)
    - `sha256:<hex>` (uploaded file digest)
    """

    ref: str
    run_id: str | None = None
    output: str | None = None
    index: int = 0
    sha256: str | None = None
    run_ref: str | None = None
    lease_id: str | None = None
    lease_expires_at_ms: int | None = None
    media_type: str | None = None
    machine: str | None = None
    url: str | None = None
    length: int | None = None
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None

    @classmethod
    def from_sha256(
        cls,
        digest: str,
        *,
        run_id: str | None = None,
        output: str | None = None,
        index: int = 0,
        run_ref: str | None = None,
        lease_id: str | None = None,
        lease_expires_at_ms: int | None = None,
        media_type: str | None = None,
        machine: str | None = None,
        url: str | None = None,
        length: int | None = None,
        width: int | None = None,
        height: int | None = None,
        duration_ms: int | None = None,
    ) -> ArtifactRef:
        clean = digest.strip()
        if clean.startswith("artifact:"):
            ref = clean
            sha = clean.removeprefix("artifact:")
        elif clean.startswith("sha256:"):
            ref = f"artifact:{clean}"
            sha = clean
        else:
            ref = f"artifact:sha256:{clean}"
            sha = f"sha256:{clean}"
        return cls(
            ref=ref,
            run_id=run_id,
            output=output,
            index=index,
            sha256=sha,
            run_ref=run_ref,
            lease_id=lease_id,
            lease_expires_at_ms=lease_expires_at_ms,
            media_type=media_type,
            machine=machine,
            url=url,
            length=length,
            width=width,
            height=height,
            duration_ms=duration_ms,
        )

    @classmethod
    def from_run(
        cls,
        run_id: str,
        output: str,
        *,
        index: int = 0,
        sha256: str | None = None,
        lease_id: str | None = None,
        lease_expires_at_ms: int | None = None,
        media_type: str | None = None,
        machine: str | None = None,
        url: str | None = None,
        length: int | None = None,
        width: int | None = None,
        height: int | None = None,
        duration_ms: int | None = None,
    ) -> ArtifactRef:
        ref = f"run:{run_id}/{output}" if index == 0 else f"run:{run_id}/{output}/{index}"
        return cls(
            ref=ref,
            run_id=run_id,
            output=output,
            index=index,
            sha256=sha256,
            run_ref=ref,
            lease_id=lease_id,
            lease_expires_at_ms=lease_expires_at_ms,
            media_type=media_type,
            machine=machine,
            url=url,
            length=length,
            width=width,
            height=height,
            duration_ms=duration_ms,
        )

    @classmethod
    def parse(cls, raw: str) -> ArtifactRef:
        text = raw.strip()
        if text.startswith("artifact:sha256:"):
            return cls(ref=text, sha256=text.removeprefix("artifact:"))
        if text.startswith("sha256:"):
            return cls(ref=text, sha256=text)
        if text.startswith("attempt:") and len(text) > len("attempt:"):
            return cls(ref=text)
        if text.startswith("run:"):
            rest = text.removeprefix("run:")
            parts = rest.split("/")
            if len(parts) == 2 and parts[0] and parts[1]:
                return cls(ref=text, run_id=parts[0], output=parts[1], index=0, run_ref=text)
            if len(parts) == 3 and parts[0] and parts[1] and parts[2].isdigit():
                return cls(
                    ref=text,
                    run_id=parts[0],
                    output=parts[1],
                    index=int(parts[2]),
                    run_ref=text,
                )
        raise CozyError(
            f"Invalid artifact reference: {raw!r}.",
            kind="usage",
            code="artifact_ref_invalid",
            remedy="Use `artifact:sha256:<hex>`, `run:<run_id>/<output>`, `attempt:<id>/<kind>/<idx>`, or `sha256:<hex>`.",
        )

    def to_wire(self) -> str:
        return self.ref

    def __str__(self) -> str:
        return self.ref


DownloadFn: TypeAlias = Callable[[str, str, int, Path | None], bytes]
ArtifactReleaseFn: TypeAlias = Callable[[ArtifactRef], None]


class ScopedArtifact:
    """RAII context-manager handle (`with` / `async with`) to a Cozy artifact.

    Host-owned lifecycle invariant (`cr-405` / Codex #28):
    Exiting a `with` / `async with` block is a best-effort early-release optimization
    that frees remote worker leases immediately unless `.persist()` or `.take_handle()`
    was called. The Cozy host (Engine / Calcifer) always owns final cleanup on crashes,
    cancellations, timeouts, or traps.
    """

    def __init__(
        self,
        ref: ArtifactRef,
        *,
        download_fn: DownloadFn | None = None,
        release_fn: ArtifactReleaseFn | None = None,
    ) -> None:
        self._ref = ref
        self._download_fn = download_fn
        self._release_fn = release_fn
        self._persisted = False
        self._disposed = False

    @property
    def ref(self) -> ArtifactRef:
        return self._ref

    @property
    def id(self) -> str:
        return self._ref.ref

    @property
    def media_type(self) -> str | None:
        return self._ref.media_type

    @property
    def run_id(self) -> str | None:
        return self._ref.run_id

    @property
    def output(self) -> str | None:
        return self._ref.output

    @property
    def index(self) -> int:
        return self._ref.index

    @property
    def sha256(self) -> str | None:
        return self._ref.sha256

    @property
    def lease_id(self) -> str | None:
        return self._ref.lease_id

    @property
    def machine(self) -> str | None:
        return self._ref.machine

    @property
    def url(self) -> str | None:
        return self._ref.url

    @property
    def is_persisted(self) -> bool:
        return self._persisted

    @property
    def is_disposed(self) -> bool:
        return self._disposed

    def persist(self) -> ScopedArtifact:
        """Mark this artifact persisted so exiting the context manager does NOT release it early."""
        self._persisted = True
        return self

    def take_handle(self) -> ArtifactRef:
        """Detach and return the underlying `ArtifactRef` without triggering early release."""
        self._persisted = True
        return self._ref

    def to_wire(self) -> str:
        return self._ref.to_wire()

    def __str__(self) -> str:
        return self._ref.ref

    def __repr__(self) -> str:
        return f"ScopedArtifact(id={self._ref.ref!r}, persisted={self._persisted!r})"

    def download(self, dest: str | Path | None = None) -> bytes:
        """Download this artifact's bytes (optionally saving directly to `dest`)."""
        if self._download_fn is None or self._ref.run_id is None or self._ref.output is None:
            raise CozyError(
                "ScopedArtifact is not attached to a downloadable run output.",
                kind="usage",
                code="client_detached",
            )
        target_path = Path(dest) if dest is not None else None
        return self._download_fn(self._ref.run_id, self._ref.output, self._ref.index, target_path)

    def close(self) -> None:
        """Best-effort early release if not persisted (idempotent; never raises)."""
        if self._disposed:
            return
        self._disposed = True
        if self._persisted or self._release_fn is None:
            return
        try:
            self._release_fn(self._ref)
        except Exception:
            # Early-release optimization only; host owns final cleanup.
            pass

    def __enter__(self) -> ScopedArtifact:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> ScopedArtifact:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        await asyncio.to_thread(self.close)


@dataclass(frozen=True)
class CallSpec:
    """Specification for one tool call in `CozyClient.call_batch`."""

    target: str
    inputs: Mapping[str, object] | None = None
    memo_key: str | None = None


@dataclass(frozen=True)
class HolderInfo:
    """Parsed `calcifer.lock.holder` record (`$XDG_RUNTIME_DIR/cozy/`, `~/.cozy/run/`, or legacy `~/.cozy/calcifer/`)."""

    address: str
    token: str = field(repr=False)
    pid: int = 0
    version: str = ""
    started_at_ms: int = 0

    @property
    def base_url(self) -> str:
        addr = self.address.strip()
        if addr.startswith(("http://", "https://")):
            return addr.rstrip("/")
        return f"http://{addr}".rstrip("/")


@dataclass(frozen=True)
class ProjectInfo:
    """One project summary from `GET /v1/projects`."""

    id: str
    name: str
    path: str = ""
    code: str = ""
    key: str = ""
    busy: bool = False
    used_at_ms: int = 0

    @classmethod
    def from_wire(cls, data: JsonObject) -> ProjectInfo:
        return cls(
            id=_as_str(data.get("id")),
            name=_as_str(data.get("name")),
            path=_as_str(data.get("path")),
            code=_as_str(data.get("code")),
            key=_as_str(data.get("key")),
            busy=_as_bool(data.get("busy")),
            used_at_ms=_as_int(data.get("used_at_ms")),
        )


@dataclass(frozen=True)
class UploadedFile:
    """Answer from `PUT /v1/files/sha256:<hex>`."""

    digest: str
    length: int
    media_type: str


@dataclass(frozen=True)
class RunNote:
    """Informational note or warning returned when submitting a run."""

    level: str
    message: str


@dataclass(frozen=True)
class RunReason:
    """Why a run or call failed or was canceled."""

    code: str
    message: str
    remedy: str | None = None
    traceback: str | None = None

    @classmethod
    def from_wire(cls, data: JsonObject) -> RunReason:
        return cls(
            code=_as_str(data.get("code"), "run_failed"),
            message=_as_str(data.get("message"), "Run failed"),
            remedy=_as_opt_str(data.get("remedy")),
            traceback=_as_opt_str(data.get("traceback")),
        )


@dataclass(frozen=True)
class Progress:
    """Live progress snapshot from `run.progress` / `run.arriving`."""

    stage: str
    fraction: float | None = None
    stage_fraction: float | None = None
    done_fraction: float | None = None
    completed: int = 0
    total: int = 0
    unit: str = ""
    bytes_done: int = 0
    bytes_total: int = 0
    eta_s: int | None = None

    @classmethod
    def from_wire(cls, data: JsonObject) -> Progress:
        return cls(
            stage=_as_str(data.get("stage")),
            fraction=_as_opt_float(data.get("fraction")),
            stage_fraction=_as_opt_float(data.get("stage_fraction")),
            done_fraction=_as_opt_float(data.get("done_fraction")),
            completed=_as_int(data.get("completed")),
            total=_as_int(data.get("total")),
            unit=_as_str(data.get("unit")),
            bytes_done=_as_int(data.get("bytes_done")),
            bytes_total=_as_int(data.get("bytes_total")),
            eta_s=_as_opt_int(data.get("eta_s")),
        )


@dataclass(frozen=True)
class OutputItem:
    """One output item produced by a run."""

    id: str
    name: str
    index: int
    rev: int
    length: int
    media_type: str
    status: str
    label: str = ""
    sha256: str | None = None
    url: str | None = None
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    export_error: str | None = None
    artifact: str | None = None
    run_ref: str | None = None
    lease_id: str | None = None
    lease_expires_at_ms: int | None = None

    @classmethod
    def from_wire(cls, data: JsonObject) -> OutputItem:
        return cls(
            id=_as_str(data.get("id")),
            name=_as_str(data.get("name")),
            index=_as_int(data.get("index")),
            rev=_as_int(data.get("rev")),
            length=_as_int(data.get("length")),
            media_type=_as_str(data.get("media_type")),
            status=_as_str(data.get("status"), "unknown"),
            label=_as_str(data.get("label")),
            sha256=_as_opt_str(data.get("sha256")),
            url=_as_opt_str(data.get("url")),
            width=_as_opt_int(data.get("width")),
            height=_as_opt_int(data.get("height")),
            duration_ms=_as_opt_int(data.get("duration_ms")),
            export_error=_as_opt_str(data.get("export_error")),
            artifact=_as_opt_str(data.get("artifact")),
            run_ref=_as_opt_str(data.get("run_ref")),
            lease_id=_as_opt_str(data.get("lease_id")),
            lease_expires_at_ms=_as_opt_int(data.get("lease_expires_at_ms")),
        )

    def to_artifact_ref(self, run_id: str, machine: str | None = None) -> ArtifactRef:
        if self.artifact is not None:
            sha = (
                self.sha256
                if self.sha256 is not None
                else (
                    self.artifact.removeprefix("artifact:")
                    if self.artifact.startswith("artifact:")
                    else None
                )
            )
            return ArtifactRef(
                ref=self.artifact,
                run_id=run_id,
                output=self.name,
                index=self.index,
                sha256=sha,
                run_ref=self.run_ref,
                lease_id=self.lease_id,
                lease_expires_at_ms=self.lease_expires_at_ms,
                media_type=self.media_type or None,
                machine=machine,
                url=self.url,
                length=self.length,
                width=self.width,
                height=self.height,
                duration_ms=self.duration_ms,
            )
        if self.sha256 is not None:
            return ArtifactRef.from_sha256(
                self.sha256,
                run_id=run_id,
                output=self.name,
                index=self.index,
                run_ref=self.run_ref,
                lease_id=self.lease_id,
                lease_expires_at_ms=self.lease_expires_at_ms,
                media_type=self.media_type or None,
                machine=machine,
                url=self.url,
                length=self.length,
                width=self.width,
                height=self.height,
                duration_ms=self.duration_ms,
            )
        if self.run_ref is not None:
            return ArtifactRef(
                ref=self.run_ref,
                run_id=run_id,
                output=self.name,
                index=self.index,
                run_ref=self.run_ref,
                lease_id=self.lease_id,
                lease_expires_at_ms=self.lease_expires_at_ms,
                media_type=self.media_type or None,
                machine=machine,
                url=self.url,
                length=self.length,
                width=self.width,
                height=self.height,
                duration_ms=self.duration_ms,
            )
        return ArtifactRef.from_run(
            run_id,
            self.name,
            index=self.index,
            lease_id=self.lease_id,
            lease_expires_at_ms=self.lease_expires_at_ms,
            media_type=self.media_type or None,
            machine=machine,
            url=self.url,
            length=self.length,
            width=self.width,
            height=self.height,
            duration_ms=self.duration_ms,
        )


@dataclass(frozen=True)
class RunRecord:
    """Snapshot of a Calcifer run (`api::calcifer::Run`)."""

    id: str
    status: str
    target: str
    kind: str = "call"
    number: int = 0
    name: str = ""
    hub: str = ""
    machine: str | None = None
    project: str | None = None
    project_id: str | None = None
    cancel_requested: bool = False
    machine_state: str | None = None
    reason: RunReason | None = None
    output: tuple[OutputItem, ...] = ()
    result: JsonValue = None
    execution_ms: int | None = None
    gpu: str | None = None
    progress: Progress | None = None
    waiting: str | None = None
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> RunRecord:
        raw_reason = data.get("reason")
        reason = RunReason.from_wire(_as_dict(raw_reason)) if isinstance(raw_reason, dict) else None
        raw_progress = data.get("progress")
        progress = Progress.from_wire(_as_dict(raw_progress)) if isinstance(raw_progress, dict) else None
        raw_outputs = data.get("output")
        outputs: list[OutputItem] = []
        if isinstance(raw_outputs, list):
            for entry in raw_outputs:
                if isinstance(entry, dict):
                    outputs.append(OutputItem.from_wire(_as_dict(entry)))
        return cls(
            id=_as_str(data.get("id")),
            status=_as_str(data.get("status"), "unknown"),
            target=_as_str(data.get("target")),
            kind=_as_str(data.get("kind"), "call"),
            number=_as_int(data.get("number")),
            name=_as_str(data.get("name")),
            hub=_as_str(data.get("hub")),
            machine=_as_opt_str(data.get("machine")),
            project=_as_opt_str(data.get("project")),
            project_id=_as_opt_str(data.get("project_id")),
            cancel_requested=_as_bool(data.get("cancel_requested")),
            machine_state=_as_opt_str(data.get("machine_state")),
            reason=reason,
            output=tuple(outputs),
            result=data.get("result"),
            execution_ms=_as_opt_int(data.get("execution_ms")),
            gpu=_as_opt_str(data.get("gpu")),
            progress=progress,
            waiting=_as_opt_str(data.get("waiting")),
            raw=dict(data),
        )


@dataclass(frozen=True)
class RunEvent:
    """One event received on a run's SSE stream (`GET /v1/runs/{id}/events`)."""

    type: str
    sequence_number: int | None = None
    run: RunRecord | None = None
    item: OutputItem | None = None
    output_index: int | None = None
    item_id: str | None = None
    delta: str | None = None
    attempt: int | None = None
    """Which attempt at the run says `delta`: a later one starts every item's words over."""
    byte_offset: int | None = None
    """Where `delta` begins in its item's words, in UTF-8 bytes."""
    progress: Progress | None = None
    reason: str | None = None
    level: str | None = None
    text: str | None = None
    raw: JsonObject = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.type in ("run.completed", "run.failed", "run.canceled")

    @classmethod
    def from_wire(cls, data: JsonObject) -> RunEvent:
        raw_run = data.get("run")
        run = RunRecord.from_wire(_as_dict(raw_run)) if isinstance(raw_run, dict) else None
        raw_item = data.get("item")
        item = OutputItem.from_wire(_as_dict(raw_item)) if isinstance(raw_item, dict) else None
        raw_progress = data.get("progress")
        progress = Progress.from_wire(_as_dict(raw_progress)) if isinstance(raw_progress, dict) else None
        return cls(
            type=_as_str(data.get("type"), "unknown"),
            sequence_number=_as_opt_int(data.get("sequence_number")),
            run=run,
            item=item,
            output_index=_as_opt_int(data.get("output_index")),
            item_id=_as_opt_str(data.get("item_id")),
            delta=_as_opt_str(data.get("delta")),
            attempt=_as_opt_int(data.get("attempt")),
            byte_offset=_as_opt_int(data.get("byte_offset")),
            progress=progress,
            reason=_as_opt_str(data.get("reason")),
            level=_as_opt_str(data.get("level")),
            text=_as_opt_str(data.get("text")),
            raw=dict(data),
        )


def parse_json_payload(raw_text: str) -> JsonValue:
    """Parse JSON from an LLM text response, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    fence = _FENCE_RE.match(cleaned)
    if fence is not None:
        cleaned = fence.group(1).strip()
    try:
        parsed: JsonValue = json.loads(cleaned)
        return parsed
    except ValueError as exc:
        raise CozyError(
            f"Run returned invalid JSON output: {exc}",
            kind="validation",
            code="invalid_json_output",
        ) from exc


def _answer(result: JsonValue) -> str | None:
    """The words a result answers with: a language model's first text, else those of a field that usually holds them."""
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return None
    texts = result.get("texts")
    fields = (result.get(key) for key in ("text", "response", "output", "content", "answer"))
    candidates = (*(texts[:1] if isinstance(texts, list) else ()), *fields)
    return next((words for words in candidates if isinstance(words, str)), None)


def extract_text_result(result: JsonValue, streamed_text: str = "") -> str | None:
    """Extract the primary text response from a settled run."""
    answer = _answer(result)
    return answer if answer is not None else streamed_text or None


def extract_structured_json(
    result: JsonValue,
    streamed_text: str = "",
    schema: JsonObject | None = None,
) -> JsonValue:
    """Extract and parse a structured JSON output from a run result."""
    if isinstance(result, dict):
        if "json" in result and result["json"] is not None:
            raw_json = result["json"]
            if isinstance(raw_json, str) and not isinstance(result.get("texts"), list):
                return parse_json_payload(raw_json)
            return raw_json
        if schema is not None:
            props = schema.get("properties")
            if isinstance(props, dict) and any(k in result for k in props):
                return result
    answer = _answer(result)
    if answer is not None:
        return parse_json_payload(answer)
    if isinstance(result, (dict, list)):
        return result
    if streamed_text:
        return parse_json_payload(streamed_text)
    if schema is not None:
        raise CozyError(
            "Run completed without structured JSON output.",
            kind="validation",
            code="invalid_json_output",
        )
    return None


@dataclass
class RunResult:
    """Ergonomic RAII context-manager wrapper returned by `CozyClient.run(...)`."""

    run: RunRecord
    notes: tuple[RunNote, ...] = ()
    replay: bool = False
    preparing: bool = False
    streamed_text: str = ""
    schema: JsonObject | None = None
    _parsed_json: JsonValue = None
    _has_parsed_json: bool = False
    _download_fn: DownloadFn | None = field(default=None, repr=False, compare=False)
    _release_fn: ArtifactReleaseFn | None = field(default=None, repr=False, compare=False)
    _scoped_cache: tuple[ScopedArtifact, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def id(self) -> str:
        return self.run.id

    @property
    def status(self) -> str:
        return self.run.status

    @property
    def target(self) -> str:
        return self.run.target

    @property
    def result(self) -> JsonValue:
        return self.run.result

    @property
    def text(self) -> str | None:
        return extract_text_result(self.run.result, self.streamed_text)

    @property
    def json(self) -> JsonValue:
        if self._has_parsed_json:
            return self._parsed_json
        return extract_structured_json(self.run.result, self.streamed_text, self.schema)

    @property
    def outputs(self) -> tuple[OutputItem, ...]:
        return self.run.output

    @property
    def artifacts(self) -> tuple[ScopedArtifact, ...]:
        if self._scoped_cache is None:
            self._scoped_cache = tuple(
                ScopedArtifact(
                    item.to_artifact_ref(self.run.id, self.run.machine),
                    download_fn=self._download_fn,
                    release_fn=self._release_fn,
                )
                for item in self.run.output
            )
        return self._scoped_cache

    @property
    def artifact(self) -> ScopedArtifact:
        arts = self.artifacts
        if not arts:
            raise CozyError(
                f"Run {self.run.id!r} produced no output artifacts.",
                kind="not_found",
                code="output_not_found",
            )
        return arts[0]

    def output(self, name: str, *, index: int = 0) -> ScopedArtifact:
        for art in self.artifacts:
            if art.output == name and art.index == index:
                return art
        raise CozyError(
            f"Run {self.run.id!r} has no output {name!r} at index {index}.",
            kind="not_found",
            code="output_not_found",
        )

    def download(self, name: str | None = None, dest: str | Path | None = None, *, index: int = 0) -> bytes:
        """Download an output's bytes from Calcifer (optionally saving to `dest`)."""
        if self._download_fn is None:
            raise CozyError(
                "RunResult is not attached to a CozyClient.",
                kind="usage",
                code="client_detached",
            )
        output_name = name
        if output_name is None:
            if not self.run.output:
                raise CozyError(
                    f"Run {self.run.id!r} has no outputs to download.",
                    kind="not_found",
                    code="output_not_found",
                )
            output_name = self.run.output[0].name
            index = self.run.output[0].index
        target_path = Path(dest) if dest is not None else None
        return self._download_fn(self.run.id, output_name, index, target_path)

    def close(self) -> None:
        """Release all un-persisted `ScopedArtifact` handles produced by this run."""
        for art in self.artifacts:
            art.close()

    def __enter__(self) -> RunResult:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> RunResult:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        await asyncio.to_thread(self.close)


@dataclass(frozen=True)
class RewriteResult:
    """Result from `POST /v1/prompts/rewrite` or `POST /v1/projects/{id}/rewrite`."""

    prompt: str
    negative_prompt: str | None = None
    profile: str | None = None
    profile_label: str | None = None
    model_key: str | None = None
    supports_negative: bool = False
    warnings: tuple[str, ...] = ()
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> RewriteResult:
        prompt = _as_str(data.get("prompt")) or _as_str(data.get("text"))
        return cls(
            prompt=prompt,
            negative_prompt=_as_opt_str(data.get("negative_prompt")),
            profile=_as_opt_str(data.get("profile")),
            profile_label=_as_opt_str(data.get("profile_label")),
            model_key=_as_opt_str(data.get("model_key")),
            supports_negative=_as_bool(data.get("supports_negative")),
            warnings=tuple(_as_str_list(data.get("warnings"))),
            raw=dict(data),
        )


@dataclass(frozen=True)
class RouteLora:
    """One LoRA recommended by `POST /v1/prompts/route`."""

    model: str
    strength: float | None = None
    triggers: tuple[str, ...] = ()
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> RouteLora:
        return cls(
            model=_as_str(data.get("model")) or _as_str(data.get("ref")),
            strength=_as_opt_float(data.get("strength")),
            triggers=tuple(_as_str_list(data.get("triggers"))),
            raw=dict(data),
        )


@dataclass(frozen=True)
class RouteResult:
    """Result from `POST /v1/prompts/route`."""

    model: str
    tool: str
    model_key: str
    positive_prompt: str
    negative_prompt: str | None = None
    checkpoint: str | None = None
    loras: tuple[RouteLora, ...] = ()
    params: JsonObject = field(default_factory=dict)
    rationale: str | None = None
    router_model: str | None = None
    warnings: tuple[str, ...] = ()
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> RouteResult:
        raw_loras = data.get("loras")
        loras: list[RouteLora] = []
        if isinstance(raw_loras, list):
            for entry in raw_loras:
                if isinstance(entry, dict):
                    loras.append(RouteLora.from_wire(_as_dict(entry)))
        return cls(
            model=_as_str(data.get("model")),
            tool=_as_str(data.get("tool")),
            model_key=_as_str(data.get("model_key")),
            positive_prompt=_as_str(data.get("positive_prompt")),
            negative_prompt=_as_opt_str(data.get("negative_prompt")),
            checkpoint=_as_opt_str(data.get("checkpoint")),
            loras=tuple(loras),
            params=_as_dict(data.get("params")),
            rationale=_as_opt_str(data.get("rationale")),
            router_model=_as_opt_str(data.get("router_model")),
            warnings=tuple(_as_str_list(data.get("warnings"))),
            raw=dict(data),
        )


@dataclass(frozen=True)
class LineagePrompting:
    """Prompting rules for one official lineage guide."""

    dialect: str
    rules: str
    supports_negative_prompt: bool
    default_negative_prompt: str | None = None
    avoid: tuple[str, ...] = ()
    json_schema_hint: str | None = None

    @classmethod
    def from_wire(cls, data: JsonObject) -> LineagePrompting:
        return cls(
            dialect=_as_str(data.get("dialect")),
            rules=_as_str(data.get("rules")),
            supports_negative_prompt=_as_bool(data.get("supports_negative_prompt")),
            default_negative_prompt=_as_opt_str(data.get("default_negative_prompt")),
            avoid=tuple(_as_str_list(data.get("avoid"))),
            json_schema_hint=_as_opt_str(data.get("json_schema_hint")),
        )


@dataclass(frozen=True)
class LineageRecommended:
    """Recommended inference defaults for one official lineage guide."""

    cfg: float | None = None
    steps: int | None = None
    megapixels: float | None = None
    aspect_ratios: tuple[str, ...] = ()

    @classmethod
    def from_wire(cls, data: JsonObject) -> LineageRecommended:
        return cls(
            cfg=_as_opt_float(data.get("cfg")),
            steps=_as_opt_int(data.get("steps")),
            megapixels=_as_opt_float(data.get("megapixels")),
            aspect_ratios=tuple(_as_str_list(data.get("aspect_ratios"))),
        )


@dataclass(frozen=True)
class LineageGuide:
    """One official Cozy lineage prompt guide (`cozy.lineage.guides/1`)."""

    lineage: str
    family: str
    summary: str
    capabilities: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()
    prompting: LineagePrompting = field(default_factory=lambda: LineagePrompting("", "", False))
    recommended: LineageRecommended = field(default_factory=LineageRecommended)
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> LineageGuide:
        return cls(
            lineage=_as_str(data.get("lineage")),
            family=_as_str(data.get("family")),
            summary=_as_str(data.get("summary")),
            capabilities=tuple(_as_str_list(data.get("capabilities"))),
            styles=tuple(_as_str_list(data.get("styles"))),
            prompting=LineagePrompting.from_wire(_as_dict(data.get("prompting"))),
            recommended=LineageRecommended.from_wire(_as_dict(data.get("recommended"))),
            raw=dict(data),
        )


@dataclass(frozen=True)
class GuideRegistry:
    """Response from `GET /v1/guides`."""

    schema: str
    version: int
    guides: tuple[LineageGuide, ...]
    raw: JsonObject = field(default_factory=dict)

    @property
    def guide(self) -> LineageGuide | None:
        return self.guides[0] if self.guides else None

    @classmethod
    def from_wire(cls, data: JsonObject) -> GuideRegistry:
        raw_guides = data.get("guides")
        guides: list[LineageGuide] = []
        if isinstance(raw_guides, list):
            for entry in raw_guides:
                if isinstance(entry, dict):
                    guides.append(LineageGuide.from_wire(_as_dict(entry)))
        return cls(
            schema=_as_str(data.get("schema")),
            version=_as_int(data.get("version")),
            guides=tuple(guides),
            raw=dict(data),
        )


@dataclass(frozen=True)
class DiscoverModel:
    """One model or LoRA entry returned by `GET /v1/discover`."""

    org: str
    name: str
    model: str
    kind: str
    family: str = ""
    lineage: str = ""
    summary: str = ""
    capabilities: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    strength: float | None = None
    score: float | None = None
    private: bool = False
    created_at: str = ""
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> DiscoverModel:
        return cls(
            org=_as_str(data.get("org")),
            name=_as_str(data.get("name")),
            model=_as_str(data.get("model")),
            kind=_as_str(data.get("kind")),
            family=_as_str(data.get("family")),
            lineage=_as_str(data.get("lineage")),
            summary=_as_str(data.get("summary")),
            capabilities=tuple(_as_str_list(data.get("capabilities"))),
            styles=tuple(_as_str_list(data.get("styles"))),
            tags=tuple(_as_str_list(data.get("tags"))),
            triggers=tuple(_as_str_list(data.get("triggers"))),
            strength=_as_opt_float(data.get("strength")),
            score=_as_opt_float(data.get("score")),
            private=_as_bool(data.get("private")),
            created_at=_as_str(data.get("created_at")),
            raw=dict(data),
        )


@dataclass(frozen=True)
class DiscoverResult:
    """Response from `GET /v1/discover`."""

    models: tuple[DiscoverModel, ...]
    total: int
    limit: int
    query: str = ""
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> DiscoverResult:
        raw_models = data.get("models")
        models: list[DiscoverModel] = []
        if isinstance(raw_models, list):
            for entry in raw_models:
                if isinstance(entry, dict):
                    models.append(DiscoverModel.from_wire(_as_dict(entry)))
        return cls(
            models=tuple(models),
            total=_as_int(data.get("total")),
            limit=_as_int(data.get("limit")),
            query=_as_str(data.get("query")),
            raw=dict(data),
        )


@dataclass(frozen=True)
class PrefetchResult:
    """Response to `PUT /v1/upcoming` (`api::calcifer::Prefetched`)."""

    machine: str
    queued: tuple[str, ...] = ()
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> PrefetchResult:
        return cls(
            machine=_as_str(data.get("machine")),
            queued=tuple(_as_str_list(data.get("queued"))),
            raw=dict(data),
        )


WorkflowStatus: TypeAlias = Literal["running", "succeeded", "failed", "canceled", "unknown"]


def _as_workflow_status(value: object) -> WorkflowStatus:
    if value == "running":
        return "running"
    if value == "succeeded":
        return "succeeded"
    if value == "failed":
        return "failed"
    if value == "canceled":
        return "canceled"
    return "unknown"


@dataclass(frozen=True)
class WorkflowOutput:
    """One named output emitted by a detached `.wasm` workflow."""

    name: str
    artifact_ref: str

    @classmethod
    def from_wire(cls, data: JsonObject) -> WorkflowOutput:
        return cls(
            name=_as_str(data.get("name")),
            artifact_ref=_as_str(data.get("artifact_ref")),
        )


@dataclass(frozen=True)
class WorkflowState:
    """Snapshot of a detached `.wasm` workflow (`POST`/`GET`/`DELETE /v1/workflows[/{id}]`)."""

    id: str
    status: WorkflowStatus
    wasm_sha256: str
    started_at_ms: int
    name: str = ""
    finished_at_ms: int | None = None
    result: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    outputs: tuple[WorkflowOutput, ...] = ()
    child_runs: tuple[str, ...] = ()
    fuel_consumed: int = 0
    machine: str | None = None
    raw: JsonObject = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in ("succeeded", "failed", "canceled")

    @classmethod
    def from_wire(cls, data: JsonObject) -> WorkflowState:
        raw_outputs = data.get("outputs")
        outputs: list[WorkflowOutput] = []
        if isinstance(raw_outputs, list):
            for entry in raw_outputs:
                if isinstance(entry, dict):
                    outputs.append(WorkflowOutput.from_wire(_as_dict(entry)))
        return cls(
            id=_as_str(data.get("id")),
            name=_as_str(data.get("name")),
            status=_as_workflow_status(data.get("status")),
            wasm_sha256=_as_str(data.get("wasm_sha256")),
            started_at_ms=_as_int(data.get("started_at_ms")),
            finished_at_ms=_as_opt_int(data.get("finished_at_ms")),
            result=_as_opt_str(data.get("result")),
            error_code=_as_opt_str(data.get("error_code")),
            error_message=_as_opt_str(data.get("error_message")),
            outputs=tuple(outputs),
            child_runs=tuple(_as_str_list(data.get("child_runs"))),
            fuel_consumed=_as_int(data.get("fuel_consumed")),
            machine=_as_opt_str(data.get("machine")),
            raw=dict(data),
        )


@dataclass(frozen=True)
class WorkflowEvent:
    """One RAM-only SSE event from `GET /v1/workflows/{id}` (`Accept: text/event-stream`)."""

    seq: int
    at_ms: int
    event: str
    state: WorkflowState | None = None
    level: str | None = None
    message: str | None = None
    stage: str | None = None
    fraction: float | None = None
    detail: str | None = None
    target: str | None = None
    run_id: str | None = None
    status: str | None = None
    name: str | None = None
    artifact_ref: str | None = None
    raw: JsonObject = field(default_factory=dict)

    @classmethod
    def from_wire(cls, data: JsonObject) -> WorkflowEvent:
        raw_state = data.get("state")
        state = WorkflowState.from_wire(_as_dict(raw_state)) if isinstance(raw_state, dict) else None
        return cls(
            seq=_as_int(data.get("seq")),
            at_ms=_as_int(data.get("at_ms")),
            event=_as_str(data.get("event"), "unknown"),
            state=state,
            level=_as_opt_str(data.get("level")),
            message=_as_opt_str(data.get("message")),
            stage=_as_opt_str(data.get("stage")),
            fraction=_as_opt_float(data.get("fraction")),
            detail=_as_opt_str(data.get("detail")),
            target=_as_opt_str(data.get("target")),
            run_id=_as_opt_str(data.get("run_id")),
            status=_as_opt_str(data.get("status")),
            name=_as_opt_str(data.get("name")),
            artifact_ref=_as_opt_str(data.get("artifact_ref")),
            raw=dict(data),
        )
