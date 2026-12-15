"""Zero-dependency pure-Python workflow SDK for Cozy Creator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from .client import (
    DEFAULT_HUB_URL,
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
from .sse import SseFrame, iter_sse_frames
from .types import (
    ArtifactRef,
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
    OutputItem,
    ParsedTarget,
    PrefetchResult,
    Progress,
    ProjectInfo,
    ReleaseResult,
    ReleasedLease,
    RewriteResult,
    RouteLora,
    RouteResult,
    RoutingResult,
    RoutingScore,
    RunEvent,
    RunNote,
    RunReason,
    RunRecord,
    RunResult,
    UploadedFile,
    normalize_target,
    parse_target,
)

__version__ = "0.29.0"

_DEFAULT_CLIENT: CozyClient | None = None


def configure(
    *,
    base_url: str | None = None,
    token: str | None = None,
    holder_path: str | Path | None = None,
    hub_url: str | None = None,
    project: str | None = None,
    project_dir: str | Path | None = None,
    timeout: float = 30.0,
    stream_timeout: float = 3600.0,
) -> CozyClient:
    """Configure and return the module-level default `CozyClient`."""
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = CozyClient(
        base_url=base_url,
        token=token,
        holder_path=holder_path,
        hub_url=hub_url,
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
    inputs: Mapping[str, InputValue] | None = None,
    *,
    project: str | None = None,
    on: str | Sequence[str] | None = None,
    hub: str | None = None,
    stays: bool | Sequence[str] = False,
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
        stays=stays,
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
    )


def guide(
    lineage: str | None = None,
    *,
    family: str | None = None,
) -> GuideRegistry:
    """Fetch official lineage prompt guides from TensorHub using the default `CozyClient`."""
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
    """Discover models and LoRAs on TensorHub using the default `CozyClient`."""
    return default_client().discover(
        q,
        capability=capability,
        style=style,
        kind=kind,
        lineage=lineage,
        nsfw=nsfw,
        limit=limit,
    )


def routing(
    *,
    capability: str | None = None,
    style: str | None = None,
    max_vram_gb: int | None = None,
    limit: int | None = None,
) -> RoutingResult:
    """Fetch benchmark routing scores from TensorHub using the default `CozyClient`."""
    return default_client().routing(
        capability=capability,
        style=style,
        max_vram_gb=max_vram_gb,
        limit=limit,
    )


def release(
    ref: ArtifactRef | str,
    *,
    machine: str | None = None,
    project: str | None = None,
) -> ReleaseResult:
    """Release a remote artifact lease using the default `CozyClient`."""
    return default_client().release(ref, machine=machine, project=project)


def prefetch(
    models: Sequence[str],
    *,
    on: str | None = None,
    machine: str | None = None,
    hub: str | None = None,
    lane: str | None = None,
) -> PrefetchResult:
    """Prefetch upcoming models or functions using the default `CozyClient`."""
    return default_client().prefetch(models, on=on, machine=machine, hub=hub, lane=lane)


__all__ = [
    "ArtifactRef",
    "CozyAuthError",
    "CozyClient",
    "CozyError",
    "CozyRunCanceledError",
    "CozyRunFailedError",
    "CozyUnavailableError",
    "DEFAULT_HUB_URL",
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
    "OutputItem",
    "ParsedTarget",
    "PrefetchResult",
    "Progress",
    "ProjectInfo",
    "ReleaseResult",
    "ReleasedLease",
    "RewriteDeltaCallback",
    "RewriteResult",
    "RouteLora",
    "RouteResult",
    "RoutingResult",
    "RoutingScore",
    "RunEvent",
    "RunNote",
    "RunReason",
    "RunRecord",
    "RunResult",
    "SseFrame",
    "UploadedFile",
    "__version__",
    "configure",
    "default_client",
    "default_holder_path",
    "discover",
    "discover_connection",
    "guide",
    "iter_sse_frames",
    "normalize_target",
    "parse_target",
    "prefetch",
    "read_holder",
    "release",
    "reset_default_client",
    "rewrite",
    "route",
    "routing",
    "run",
]
