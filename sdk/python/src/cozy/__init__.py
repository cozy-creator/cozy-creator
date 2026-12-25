"""Zero-dependency pure-Python workflow SDK for Cozy Creator (`cr-405`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

from . import models
from .client import (
    CozyClient,
    EventCallback,
    InputValue,
    RewriteDeltaCallback,
    default_holder_path,
    discover_connection,
    read_holder,
)
from .errors import (
    CozyAuthError,
    CozyError,
    CozyRunCanceledError,
    CozyRunFailedError,
    CozyUnavailableError,
)
from .models import (
    ALL_TARGETS,
    MODEL_SPECS,
    CozyModels,
    MediaInput,
    ModelOutputKind,
    ModelRuntimeKind,
    ModelSpecMeta,
    ModelTarget,
    PromptInput,
    PromptObject,
    PromptReference,
    create_models,
)
from .sse import SseFrame, iter_sse_frames
from .types import (
    ArtifactRef,
    ArtifactReleaseFn,
    CallSpec,
    DiscoverModel,
    DiscoverResult,
    GuideRegistry,
    HolderInfo,
    JsonObject,
    JsonScalar,
    JsonValue,
    LineageGuide,
    LineagePrompting,
    LineageRecommended,
    LocalCodeRef,
    OutputItem,
    ParsedTarget,
    PrefetchResult,
    Progress,
    ProjectInfo,
    RewriteResult,
    RouteLora,
    RouteResult,
    RunEvent,
    RunNote,
    RunReason,
    RunRecord,
    RunResult,
    ScopedArtifact,
    UploadedFile,
    normalize_target,
    parse_target,
)

__version__ = "0.30.0"

_DEFAULT_CLIENT: CozyClient | None = None
_T = TypeVar("_T")
_J = TypeVar("_J", bound=JsonValue)


def configure(
    *,
    base_url: str | None = None,
    token: str | None = None,
    holder_path: str | Path | None = None,
    project: str | None = None,
    project_dir: str | Path | None = None,
    timeout: float | None = None,
    stream_timeout: float = 30.0,
) -> CozyClient:
    """Configure and return the module-level default `CozyClient`."""
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = CozyClient(
        base_url=base_url,
        token=token,
        holder_path=holder_path,
        project=project,
        project_dir=project_dir,
        timeout=timeout,
        stream_timeout=stream_timeout,
    )
    return _DEFAULT_CLIENT


def reset_default_client() -> None:
    """Clear any cached module-level default `CozyClient`."""
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = None


def default_client() -> CozyClient:
    """Return the cached default `CozyClient`, creating it lazily via auto-discovery."""
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = CozyClient()
    return _DEFAULT_CLIENT


def run(
    target: str,
    inputs: Mapping[str, object] | None = None,
    *,
    project: str | None = None,
    on: str | Sequence[str] | None = None,
    hub: str | None = None,
    schema: JsonObject | None = None,
    loras: Sequence[str] | None = None,
    gpus: int | None = None,
    lane: str | None = None,
    warm: str | None = None,
    idempotency_key: str | None = None,
    wait: bool = True,
    on_event: EventCallback | None = None,
    timeout: float | None = None,
    **kwargs: InputValue,
) -> RunResult:
    """Run a Cozy package function using the default `CozyClient`."""
    return default_client().run(
        target,
        inputs,
        project=project,
        on=on,
        hub=hub,
        schema=schema,
        loras=loras,
        gpus=gpus,
        lane=lane,
        warm=warm,
        idempotency_key=idempotency_key,
        wait=wait,
        on_event=on_event,
        timeout=timeout,
        **kwargs,
    )


def join_all(
    tasks: Sequence[Callable[[], _T]],
    *,
    max_concurrency: int = 8,
) -> list[_T]:
    """Run callables concurrently in a bounded thread pool using the default `CozyClient`."""
    return default_client().join_all(tasks, max_concurrency=max_concurrency)


def call_batch(
    specs: Sequence[CallSpec],
    *,
    project: str | None = None,
    on: str | Sequence[str] | None = None,
    max_concurrency: int = 8,
) -> list[RunResult]:
    """Execute a bounded batch of `CallSpec`s in parallel using the default `CozyClient`."""
    return default_client().call_batch(
        specs,
        project=project,
        on=on,
        max_concurrency=max_concurrency,
    )


def memo(key: str, compute: Callable[[], _J]) -> _J:
    """Memoize a JSON-returning computation under `key` using the default `CozyClient`."""
    return default_client().memo(key, compute)


def ask_json(
    prompt: str,
    *,
    images: Sequence[MediaInput] | None = None,
    model: str = "qwen3.5/ask",
    system: str | None = None,
    schema: JsonObject | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    project: str | None = None,
    on: str | Sequence[str] | None = None,
    timeout: float | None = None,
) -> JsonValue:
    """Ask a local Cozy LLM/VLM model a question and return parsed JSON."""
    return default_client().ask_json(
        prompt,
        images=images,
        model=model,
        system=system,
        schema=schema,
        max_tokens=max_tokens,
        temperature=temperature,
        project=project,
        on=on,
        timeout=timeout,
    )


def run_wasm(
    wasm: str | Path | bytes,
    inputs: Mapping[str, object] | None = None,
    *,
    entrypoint: str = "run",
    name: str | None = None,
    project: str | None = None,
    on: str | Sequence[str] | None = None,
    hub: str | None = None,
    idempotency_key: str | None = None,
    wait: bool = True,
    on_event: EventCallback | None = None,
    timeout: float | None = None,
    **kwargs: InputValue,
) -> RunResult:
    """Upload a compiled `cozy:package@0.3.0` `.wasm` module and execute it on `/v1/runs`."""
    return default_client().run_wasm(
        wasm,
        inputs,
        entrypoint=entrypoint,
        name=name,
        project=project,
        on=on,
        hub=hub,
        idempotency_key=idempotency_key,
        wait=wait,
        on_event=on_event,
        timeout=timeout,
        **kwargs,
    )


def rewrite(
    prompt: str,
    *,
    tool: str | None = None,
    model: str | None = None,
    mode: str | None = None,
    aspect_ratio: str | None = None,
    project: str | None = None,
    model_tags: Sequence[str] | None = None,
    field: str | None = None,
    include_images: bool | None = None,
    supports_negative: bool | None = None,
    on_delta: RewriteDeltaCallback | None = None,
) -> RewriteResult:
    """Rewrite a prompt using the default `CozyClient`."""
    return default_client().rewrite(
        prompt,
        tool=tool,
        model=model,
        mode=mode,
        aspect_ratio=aspect_ratio,
        project=project,
        model_tags=model_tags,
        field=field,
        include_images=include_images,
        supports_negative=supports_negative,
        on_delta=on_delta,
    )


def route(
    prompt: str,
    *,
    kind: str | None = None,
    capability: str | None = None,
    style: str | None = None,
    model: str | None = "auto",
    project: str | None = None,
    hub: str | None = None,
    max_vram_gb: int | None = None,
    params: Mapping[str, JsonValue] | None = None,
    references: Sequence[Mapping[str, JsonValue]] | None = None,
    refresh_catalog: bool = False,
    timeout: float | None = None,
) -> RouteResult:
    """Auto-route a prompt using the default `CozyClient`."""
    return default_client().route(
        prompt,
        kind=kind,
        capability=capability,
        style=style,
        model=model,
        project=project,
        hub=hub,
        max_vram_gb=max_vram_gb,
        params=params,
        references=references,
        refresh_catalog=refresh_catalog,
        timeout=timeout,
    )


def guide(
    lineage: str | None = None,
    *,
    family: str | None = None,
) -> GuideRegistry:
    """Fetch official lineage prompt guides through Calcifer using the default `CozyClient`."""
    return default_client().guide(lineage, family=family)


def discover(
    q: str | None = None,
    *,
    capability: str | None = None,
    style: str | None = None,
    kind: str | None = None,
    lineage: str | None = None,
    nsfw: str | None = None,
    limit: int | None = None,
) -> DiscoverResult:
    """Discover models and LoRAs through Calcifer using the default `CozyClient`."""
    return default_client().discover(
        q,
        capability=capability,
        style=style,
        kind=kind,
        lineage=lineage,
        nsfw=nsfw,
        limit=limit,
    )


def prefetch(
    models_list: Sequence[str],
    *,
    on: str | None = None,
    machine: str | None = None,
    hub: str | None = None,
    lane: str | None = None,
) -> PrefetchResult:
    """Prefetch upcoming models or functions using the default `CozyClient`."""
    return default_client().prefetch(models_list, on=on, machine=machine, hub=hub, lane=lane)


__all__ = [
    "ALL_TARGETS",
    "ArtifactRef",
    "ArtifactReleaseFn",
    "CallSpec",
    "CozyAuthError",
    "CozyClient",
    "CozyError",
    "CozyModels",
    "CozyRunCanceledError",
    "CozyRunFailedError",
    "CozyUnavailableError",
    "DiscoverModel",
    "DiscoverResult",
    "EventCallback",
    "GuideRegistry",
    "HolderInfo",
    "InputValue",
    "JsonObject",
    "JsonScalar",
    "JsonValue",
    "LineageGuide",
    "LineagePrompting",
    "LineageRecommended",
    "LocalCodeRef",
    "MODEL_SPECS",
    "MediaInput",
    "ModelOutputKind",
    "ModelRuntimeKind",
    "ModelSpecMeta",
    "ModelTarget",
    "OutputItem",
    "ParsedTarget",
    "PrefetchResult",
    "Progress",
    "ProjectInfo",
    "PromptInput",
    "PromptObject",
    "PromptReference",
    "RewriteDeltaCallback",
    "RewriteResult",
    "RouteLora",
    "RouteResult",
    "RunEvent",
    "RunNote",
    "RunReason",
    "RunRecord",
    "RunResult",
    "ScopedArtifact",
    "SseFrame",
    "UploadedFile",
    "__version__",
    "ask_json",
    "call_batch",
    "configure",
    "create_models",
    "default_client",
    "default_holder_path",
    "discover",
    "discover_connection",
    "guide",
    "iter_sse_frames",
    "join_all",
    "memo",
    "models",
    "normalize_target",
    "parse_target",
    "prefetch",
    "read_holder",
    "reset_default_client",
    "rewrite",
    "route",
    "run",
    "run_wasm",
]
