"""Pure-stdlib HTTP/SSE client for Cozy Creator's Calcifer local API and TensorHub discovery API."""

from __future__ import annotations

import hashlib
import http.client
import json
import mimetypes
import os
import re
import socket
import ssl
import sys
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

from .errors import (
    CozyAuthError,
    CozyError,
    CozyRunCanceledError,
    CozyRunFailedError,
    CozyUnavailableError,
    error_from_response,
)
from .sse import iter_sse_frames
from .types import (
    ArtifactRef,
    DiscoverResult,
    GuideRegistry,
    HolderInfo,
    JsonObject,
    JsonValue,
    OutputItem,
    PrefetchResult,
    ProjectInfo,
    ReleaseResult,
    RewriteResult,
    RouteResult,
    RoutingResult,
    RunEvent,
    RunNote,
    RunRecord,
    RunResult,
    UploadedFile,
    extract_structured_json,
    normalize_target,
)

InputValue: TypeAlias = (
    JsonValue
    | ArtifactRef
    | Path
    | os.PathLike[str]
    | Sequence["InputValue"]
    | Mapping[str, "InputValue"]
)

EventCallback: TypeAlias = Callable[[RunEvent], None]
RewriteDeltaCallback: TypeAlias = Callable[[JsonObject], None]

DEFAULT_HUB_URL = "https://tensorhub.com"
MAX_PREPARE_RETRIES = 5
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _validate_http_url(raw: str, *, allow_implicit_http: bool = False) -> urllib.parse.SplitResult:
    text = raw.strip()
    if not text:
        raise CozyError(
            "URL cannot be empty.",
            kind="usage",
            code="invalid_url",
        )
    if allow_implicit_http and not _SCHEME_RE.match(text):
        text = f"http://{text}"
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise CozyError(
            f"Invalid HTTP(S) URL: {raw!r}. Only http:// and https:// URLs are allowed.",
            kind="usage",
            code="invalid_url",
        )
    return parsed


def default_holder_path() -> Path:
    """Return the active path to Calcifer's `calcifer.lock.holder` file.

    Probe order:
    1. `$XDG_RUNTIME_DIR/cozy/calcifer.lock.holder` (on Linux when `COZY_HOME` is unset)
    2. `<home>/run/calcifer.lock.holder`
    3. Legacy `<home>/calcifer/calcifer.lock.holder`
    """
    cozy_home = os.environ.get("COZY_HOME", "").strip()
    candidates: list[Path] = []
    if cozy_home:
        base = Path(cozy_home).expanduser()
        candidates.extend([
            base / "run" / "calcifer.lock.holder",
            base / "calcifer" / "calcifer.lock.holder",
        ])
    else:
        xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        if sys.platform.startswith("linux") and xdg_runtime and Path(xdg_runtime).is_absolute():
            candidates.append(Path(xdg_runtime) / "cozy" / "calcifer.lock.holder")
        base = Path.home() / ".cozy"
        candidates.extend([
            base / "run" / "calcifer.lock.holder",
            base / "calcifer" / "calcifer.lock.holder",
        ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def read_holder(path: Path | None = None) -> HolderInfo:
    """Read and parse Calcifer's `calcifer.lock.holder` JSON record."""
    holder_path = path if path is not None else default_holder_path()
    try:
        raw = holder_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise CozyUnavailableError(
            f"Calcifer is not running (no lock holder at {holder_path}).",
            kind="unavailable",
            code="calcifer_not_running",
            remedy="Start Cozy / Calcifer or set COZY_API_URL.",
        ) from exc
    except OSError as exc:
        raise CozyUnavailableError(
            f"Cannot read Calcifer lock holder at {holder_path}: {exc}",
            kind="unavailable",
            code="calcifer_holder_unreadable",
        ) from exc

    try:
        data: object = json.loads(raw)
    except ValueError as exc:
        raise CozyUnavailableError(
            f"Calcifer lock holder at {holder_path} is not valid JSON: {exc}",
            kind="unavailable",
            code="calcifer_holder_invalid",
        ) from exc

    if not isinstance(data, dict):
        raise CozyUnavailableError(
            f"Calcifer lock holder at {holder_path} must be a JSON object.",
            kind="unavailable",
            code="calcifer_holder_invalid",
        )

    address = data.get("address")
    token = data.get("token")
    pid = data.get("pid", 0)
    version = data.get("version", "")
    started_at_ms = data.get("started_at_ms", 0)
    if not isinstance(address, str) or not address.strip():
        raise CozyUnavailableError(
            f"Calcifer lock holder at {holder_path} is missing `address`.",
            kind="unavailable",
            code="calcifer_holder_invalid",
        )
    if not isinstance(token, str):
        token = ""
    return HolderInfo(
        address=address.strip(),
        token=token,
        pid=pid if isinstance(pid, int) and not isinstance(pid, bool) else 0,
        version=version if isinstance(version, str) else "",
        started_at_ms=(
            started_at_ms
            if isinstance(started_at_ms, int) and not isinstance(started_at_ms, bool)
            else 0
        ),
    )


def discover_connection(
    *,
    base_url: str | None = None,
    token: str | None = None,
    holder_path: Path | None = None,
) -> tuple[str, str | None]:
    """Resolve `(base_url, bearer_token)` from explicit args, env vars, or `calcifer.lock.holder`."""
    resolved_url = base_url.strip() if base_url is not None else ""
    if not resolved_url:
        resolved_url = os.environ.get("COZY_API_URL", "").strip()

    resolved_token: str | None = token if token is not None else os.environ.get("COZY_API_TOKEN")
    if resolved_token is not None:
        resolved_token = resolved_token.strip() or None

    if resolved_url:
        _validate_http_url(resolved_url, allow_implicit_http=False)
        return resolved_url.rstrip("/"), resolved_token

    holder = read_holder(holder_path)
    parsed = _validate_http_url(holder.address, allow_implicit_http=True)
    normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
    return normalized, resolved_token if resolved_token is not None else (holder.token or None)


def _encode_segment(segment: str) -> str:
    return urllib.parse.quote(segment, safe="")


def _as_json_object(value: object, context: str) -> JsonObject:
    if not isinstance(value, dict):
        raise CozyError(
            f"Expected JSON object from {context}, got {type(value).__name__}.",
            kind="internal",
            code="invalid_response",
        )
    return {k: v for k, v in value.items() if isinstance(k, str)}


def _merge_outputs(
    existing: tuple[OutputItem, ...],
    updated: OutputItem,
) -> tuple[OutputItem, ...]:
    items = list(existing)
    for idx, current in enumerate(items):
        if current.id == updated.id or (
            current.name == updated.name and current.index == updated.index
        ):
            items[idx] = updated
            return tuple(items)
    items.append(updated)
    return tuple(items)


def _with_outputs(run: RunRecord, outputs: tuple[OutputItem, ...]) -> RunRecord:
    return RunRecord(
        id=run.id,
        status=run.status,
        target=run.target,
        kind=run.kind,
        number=run.number,
        name=run.name,
        hub=run.hub,
        machine=run.machine,
        project=run.project,
        project_id=run.project_id,
        cancel_requested=run.cancel_requested,
        machine_state=run.machine_state,
        reason=run.reason,
        output=outputs,
        result=run.result,
        execution_ms=run.execution_ms,
        gpu=run.gpu,
        progress=run.progress,
        waiting=run.waiting,
        raw=run.raw,
    )


def _is_maintenance_target(target: str) -> bool:
    return target.startswith("cozy/")


class _Endpoint:
    """Parsed HTTP/HTTPS endpoint configuration."""

    def __init__(self, url: str) -> None:
        parsed = _validate_http_url(url, allow_implicit_http=False)
        assert parsed.hostname is not None
        self.url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.ssl_context = ssl.create_default_context() if parsed.scheme == "https" else None

    def open_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=timeout,
                context=self.ssl_context,
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def full_path(self, path: str, query: Mapping[str, str] | None = None) -> str:
        full = f"{self.base_path}{path}" if self.base_path else path
        if query:
            qs = urllib.parse.urlencode(query)
            if qs:
                return f"{full}?{qs}"
        return full


class CozyClient:
    """Zero-dependency HTTP/SSE client for Cozy Creator's local Calcifer API and TensorHub."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        holder_path: str | Path | None = None,
        hub_url: str | None = None,
        project: str | None = None,
        project_dir: str | Path | None = None,
        timeout: float = 30.0,
        stream_timeout: float = 3600.0,
        process_name: str | None = None,
    ) -> None:
        resolved_holder = Path(holder_path) if holder_path is not None else None
        resolved_url, resolved_token = discover_connection(
            base_url=base_url,
            token=token,
            holder_path=resolved_holder,
        )
        self._calcifer = _Endpoint(resolved_url)
        self.base_url = self._calcifer.url
        self._token = resolved_token

        raw_hub = (
            hub_url.strip()
            if hub_url is not None and hub_url.strip()
            else os.environ.get("COZY_HUB_URL", "").strip() or DEFAULT_HUB_URL
        )
        self._hub = _Endpoint(raw_hub)
        self.hub_url = self._hub.url

        self._default_project: str | None = (
            project.strip() if project is not None and project.strip() else None
        ) or (os.environ.get("COZY_PROJECT", "").strip() or None)
        self._project_dir: Path | None = (
            Path(project_dir).expanduser().resolve() if project_dir is not None else None
        )
        self._resolved_project_cache: str | None = None
        self.timeout = timeout
        self.stream_timeout = stream_timeout
        self._process_header = process_name or f"cozy-sdk-python/{os.getpid()}"

    def __enter__(self) -> CozyClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """No-op hook for context-manager parity."""

    def _headers(
        self,
        *,
        send_auth: bool,
        accept: str = "application/json",
        content_type: str | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        headers: dict[str, str] = {
            "Accept": accept,
            "Cozy-Process": self._process_header,
        }
        if send_auth and self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        if content_type is not None:
            headers["Content-Type"] = content_type
        if extra:
            for key, value in extra.items():
                headers[key] = value
        return headers

    def _request_raw_on(
        self,
        endpoint: _Endpoint,
        method: str,
        path: str,
        *,
        send_auth: bool,
        query: Mapping[str, str] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
        accept: str = "application/json",
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        effective_timeout = self.timeout if timeout is None else timeout
        headers = self._headers(
            send_auth=send_auth,
            accept=accept,
            content_type=content_type,
            extra=extra_headers,
        )
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn = endpoint.open_connection(effective_timeout)
        try:
            conn.request(method, endpoint.full_path(path, query), body=body, headers=headers)
            resp = conn.getresponse()
            raw_body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            status = resp.status
            reason = resp.reason
        except (OSError, http.client.HTTPException, socket.timeout) as exc:
            raise CozyUnavailableError(
                f"Could not reach API at {endpoint.url}: {exc}",
                kind="unavailable",
                code="calcifer_unreachable" if send_auth else "hub_unreachable",
                remedy=(
                    "Check that Calcifer is running or verify COZY_API_URL."
                    if send_auth
                    else "Check network connectivity or verify COZY_HUB_URL."
                ),
            ) from exc
        finally:
            conn.close()

        if status >= 400:
            raise error_from_response(status, raw_body, f"{method} {path} failed: HTTP {status} {reason}")
        return status, resp_headers, raw_body

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
        accept: str = "application/json",
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        return self._request_raw_on(
            self._calcifer,
            method,
            path,
            send_auth=True,
            query=query,
            body=body,
            content_type=content_type,
            accept=accept,
            extra_headers=extra_headers,
            timeout=timeout,
        )

    def _request_json_on(
        self,
        endpoint: _Endpoint,
        method: str,
        path: str,
        *,
        send_auth: bool,
        query: Mapping[str, str] | None = None,
        payload: JsonValue | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> JsonObject:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        content_type = "application/json" if body is not None else None
        _status, _headers, raw = self._request_raw_on(
            endpoint,
            method,
            path,
            send_auth=send_auth,
            query=query,
            body=body,
            content_type=content_type,
            extra_headers=extra_headers,
            timeout=timeout,
        )
        if not raw:
            return {}
        try:
            decoded: object = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise CozyError(
                f"{method} {path} returned non-JSON body: {exc}",
                kind="internal",
                code="invalid_response",
            ) from exc
        return _as_json_object(decoded, f"{method} {path}")

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        payload: JsonValue | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> JsonObject:
        return self._request_json_on(
            self._calcifer,
            method,
            path,
            send_auth=True,
            query=query,
            payload=payload,
            extra_headers=extra_headers,
            timeout=timeout,
        )

    def _request_hub_json(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> JsonObject:
        # Never send the local Calcifer bearer token to TensorHub.
        return self._request_json_on(
            self._hub,
            method,
            path,
            send_auth=False,
            query=query,
            timeout=timeout,
        )

    def _open_stream(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
        accept: str = "text/event-stream",
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        effective_timeout = self.stream_timeout if timeout is None else timeout
        headers = self._headers(
            send_auth=True,
            accept=accept,
            content_type=content_type,
            extra=extra_headers,
        )
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn = self._calcifer.open_connection(effective_timeout)
        try:
            conn.request(method, self._calcifer.full_path(path, query), body=body, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException, socket.timeout) as exc:
            conn.close()
            raise CozyUnavailableError(
                f"Could not open stream {method} {path} at {self.base_url}: {exc}",
                kind="unavailable",
                code="calcifer_unreachable",
            ) from exc

        if resp.status >= 400:
            raw_body = resp.read()
            status = resp.status
            reason = resp.reason
            conn.close()
            raise error_from_response(status, raw_body, f"{method} {path} failed: HTTP {status} {reason}")
        return conn, resp

    def status(self) -> JsonObject:
        """Query `GET /v1/status` to inspect the live Calcifer daemon."""
        return self._request_json("GET", "/v1/status")

    def list_projects(self, *, limit: int | None = None) -> tuple[ProjectInfo, ...]:
        """List known Calcifer projects (`GET /v1/projects`, most recently used first)."""
        query = {"limit": str(limit)} if limit is not None and limit > 0 else None
        data = self._request_json("GET", "/v1/projects", query=query)
        raw_projects = data.get("projects")
        projects: list[ProjectInfo] = []
        if isinstance(raw_projects, list):
            for entry in raw_projects:
                if isinstance(entry, dict):
                    projects.append(ProjectInfo.from_wire(_as_json_object(entry, "GET /v1/projects")))
        return tuple(projects)

    def ensure_project(
        self,
        path: str | Path,
        *,
        unencrypted: bool = True,
        passphrase: str | None = None,
    ) -> str:
        """Ensure a project exists at absolute `path` via `POST /v1/projects`, returning its project id/path."""
        resolved = str(Path(path).expanduser().resolve())
        payload: JsonObject = {"path": resolved, "unencrypted": unencrypted}
        if passphrase is not None:
            payload["passphrase"] = passphrase
        try:
            created = self._request_json("POST", "/v1/projects", payload=payload)
        except CozyError as exc:
            if exc.code == "project_exists":
                return resolved
            raise
        project_id = created.get("id")
        return project_id if isinstance(project_id, str) and project_id else resolved

    def _resolve_project(self, project: str | None, *, auto_discover: bool = True) -> str | None:
        if project is not None and project.strip():
            return project.strip()
        if self._default_project is not None:
            return self._default_project
        if self._resolved_project_cache is not None:
            return self._resolved_project_cache
        if self._project_dir is not None:
            resolved = self.ensure_project(self._project_dir)
            self._resolved_project_cache = resolved
            return resolved
        if auto_discover:
            projects = self.list_projects(limit=1)
            if projects and projects[0].id:
                self._resolved_project_cache = projects[0].id
                return projects[0].id
        return None

    def upload_file(
        self,
        source: str | Path | os.PathLike[str] | bytes,
        *,
        project: str | None = None,
        media_type: str | None = None,
    ) -> UploadedFile:
        """Upload a local file or byte buffer by SHA-256 content address (`PUT /v1/files/sha256:<hex>`)."""
        effective_project = self._resolve_project(project, auto_discover=False)
        if isinstance(source, bytes):
            data = source
            guessed_type = media_type or "application/octet-stream"
        else:
            file_path = Path(source)
            try:
                data = file_path.read_bytes()
            except OSError as exc:
                raise CozyError(
                    f"Cannot read input file {file_path}: {exc}",
                    kind="validation",
                    code="input_unreadable",
                ) from exc
            guessed, _enc = mimetypes.guess_type(str(file_path))
            guessed_type = media_type or guessed or "application/octet-stream"

        digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        if effective_project:
            path = f"/v1/project-files/{_encode_segment(digest)}"
            query: dict[str, str] | None = {"project": effective_project}
        else:
            path = f"/v1/files/{_encode_segment(digest)}"
            query = None

        _status, _headers, raw = self._request_raw(
            "PUT",
            path,
            query=query,
            body=data,
            content_type=guessed_type,
        )
        if raw:
            decoded: object = None
            try:
                decoded = json.loads(raw.decode("utf-8"))
            except ValueError:
                decoded = None
            if isinstance(decoded, dict):
                resp_digest = decoded.get("digest")
                resp_len = decoded.get("length")
                resp_media = decoded.get("media_type")
                return UploadedFile(
                    digest=resp_digest if isinstance(resp_digest, str) else digest,
                    length=(
                        resp_len
                        if isinstance(resp_len, int) and not isinstance(resp_len, bool)
                        else len(data)
                    ),
                    media_type=resp_media if isinstance(resp_media, str) else guessed_type,
                )
        return UploadedFile(digest=digest, length=len(data), media_type=guessed_type)

    def _prepare_value(self, value: InputValue, *, project: str | None) -> JsonValue:
        if isinstance(value, ArtifactRef):
            return value.to_wire()
        if isinstance(value, (Path, os.PathLike)):
            uploaded = self.upload_file(value, project=project)
            return uploaded.digest
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, Mapping):
            prepared_dict: JsonObject = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise CozyError(
                        f"Input mapping keys must be strings, got {type(k).__name__}.",
                        kind="usage",
                        code="input_invalid",
                    )
                prepared_dict[k] = self._prepare_value(v, project=project)
            return prepared_dict
        if isinstance(value, Sequence):
            return [self._prepare_value(item, project=project) for item in value]
        raise CozyError(
            f"Unsupported input value type: {type(value).__name__}.",
            kind="usage",
            code="input_invalid",
        )

    def _run_download(
        self,
        run_id: str,
        name: str,
        index: int,
        dest: Path | None,
        *,
        project: str | None,
    ) -> bytes:
        data = self.download_output(run_id, name, project=project, index=index)
        if dest is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        return data

    def _parse_notes(self, raw_notes: object) -> list[RunNote]:
        notes: list[RunNote] = []
        if isinstance(raw_notes, list):
            for entry in raw_notes:
                if isinstance(entry, dict):
                    lvl = entry.get("level")
                    msg = entry.get("message")
                    notes.append(
                        RunNote(
                            level=lvl if isinstance(lvl, str) else "info",
                            message=msg if isinstance(msg, str) else "",
                        )
                    )
        return notes

    def run(
        self,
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
        """Submit a Cozy package function run and optionally stream SSE until completion.

        Regular function runs execute inside a Cozy project (`POST /v1/projects/{id}/runs/submit`);
        if no `project` is passed, the client resolves `$COZY_PROJECT`, `project_dir`, or the most
        recent project from `GET /v1/projects`. Non-project `warm` / maintenance runs use `POST /v1/runs`.
        Handles `Submitted.preparing` automatically by following each prepare run and re-submitting
        under the exact same `Idempotency-Key`.
        """
        canonical_target = normalize_target(target)
        needs_project = warm is None and not _is_maintenance_target(canonical_target)
        effective_project = self._resolve_project(project, auto_discover=needs_project)
        if needs_project and effective_project is None:
            raise CozyError(
                "Running a package function requires a Cozy project.",
                kind="usage",
                code="project_required",
                remedy="Pass `project=...`, set COZY_PROJECT, configure `project_dir`, or create a project with `cozy new`.",
            )

        merged_inputs: dict[str, InputValue] = {}
        if inputs is not None:
            for k, v in inputs.items():
                merged_inputs[k] = v
        for k, v in kwargs.items():
            merged_inputs[k] = v

        prepared_input: JsonObject = {}
        for k, v in merged_inputs.items():
            prepared_input[k] = self._prepare_value(v, project=effective_project)

        if schema is not None:
            prepared_input["schema"] = dict(schema)

        body: JsonObject = {"target": canonical_target}
        if prepared_input:
            body["input"] = prepared_input
        if on is not None:
            if isinstance(on, str):
                body["on"] = [on]
            else:
                on_list: list[JsonValue] = list(on)
                body["on"] = on_list
        if hub:
            body["hub"] = hub
        if loras:
            lora_list: list[JsonValue] = list(loras)
            body["loras"] = lora_list
        if gpus is not None:
            body["gpus"] = gpus
        if lane is not None:
            body["lane"] = lane
        if warm is not None:
            body["warm"] = warm
        if isinstance(stays, bool):
            if stays:
                body["stays"] = True
        elif len(list(stays)) > 0:
            body["stays"] = True

        key = idempotency_key or str(uuid.uuid4())
        submit_path = (
            f"/v1/projects/{_encode_segment(effective_project)}/runs/submit"
            if effective_project
            else "/v1/runs"
        )

        def download_helper(run_id: str, out_name: str, idx: int, dest: Path | None) -> bytes:
            return self._run_download(run_id, out_name, idx, dest, project=effective_project)

        accumulated_notes: list[RunNote] = []
        prepares = 0

        while True:
            submitted = self._request_json(
                "POST",
                submit_path,
                payload=body,
                extra_headers={"Idempotency-Key": key},
            )
            raw_run = submitted.get("run")
            run_record = RunRecord.from_wire(_as_json_object(raw_run, f"POST {submit_path}"))
            replay = bool(submitted.get("replay", False))
            preparing = bool(submitted.get("preparing", False))
            accumulated_notes.extend(self._parse_notes(submitted.get("notes")))

            if preparing and wait:
                prepares += 1
                if prepares > MAX_PREPARE_RETRIES:
                    raise CozyError(
                        f"Exceeded maximum prepare retries ({MAX_PREPARE_RETRIES}) for {canonical_target!r}.",
                        kind="internal",
                        code="prepare_loop_exceeded",
                    )
                if run_record.status not in ("completed", "failed", "canceled"):
                    prep_final, _prep_text = self._follow_run(
                        run_record,
                        project=effective_project,
                        on_event=on_event,
                        timeout=timeout,
                    )
                else:
                    prep_final = run_record
                if prep_final.status == "failed":
                    msg = (
                        prep_final.reason.message
                        if prep_final.reason
                        else f"Prepare run {prep_final.id} failed."
                    )
                    raise CozyRunFailedError(msg, run=prep_final, reason=prep_final.reason)
                if prep_final.status == "canceled":
                    msg = (
                        prep_final.reason.message
                        if prep_final.reason
                        else f"Prepare run {prep_final.id} was canceled."
                    )
                    raise CozyRunCanceledError(msg, run=prep_final, reason=prep_final.reason)
                continue

            notes = tuple(accumulated_notes)
            if not wait or run_record.status in ("completed", "failed", "canceled"):
                if run_record.status == "failed":
                    msg = (
                        run_record.reason.message
                        if run_record.reason
                        else f"Run {run_record.id} failed."
                    )
                    raise CozyRunFailedError(msg, run=run_record, reason=run_record.reason)
                if run_record.status == "canceled":
                    msg = (
                        run_record.reason.message
                        if run_record.reason
                        else f"Run {run_record.id} was canceled."
                    )
                    raise CozyRunCanceledError(msg, run=run_record, reason=run_record.reason)
                parsed_json: JsonValue = None
                has_parsed = False
                if schema is not None and run_record.status == "completed":
                    parsed_json = extract_structured_json(run_record.result, "", schema)
                    has_parsed = True
                return RunResult(
                    run=run_record,
                    notes=notes,
                    replay=replay,
                    preparing=preparing,
                    schema=schema,
                    _parsed_json=parsed_json,
                    _has_parsed_json=has_parsed,
                    _download_fn=download_helper,
                )

            final_run, streamed_text = self._follow_run(
                run_record,
                project=effective_project,
                on_event=on_event,
                timeout=timeout,
            )
            if final_run.status == "failed":
                msg = final_run.reason.message if final_run.reason else f"Run {final_run.id} failed."
                raise CozyRunFailedError(msg, run=final_run, reason=final_run.reason)
            if final_run.status == "canceled":
                msg = (
                    final_run.reason.message
                    if final_run.reason
                    else f"Run {final_run.id} was canceled."
                )
                raise CozyRunCanceledError(msg, run=final_run, reason=final_run.reason)

            parsed_json_final: JsonValue = None
            has_parsed_final = False
            if schema is not None:
                parsed_json_final = extract_structured_json(final_run.result, streamed_text, schema)
                has_parsed_final = True

            return RunResult(
                run=final_run,
                notes=notes,
                replay=replay,
                preparing=False,
                streamed_text=streamed_text,
                schema=schema,
                _parsed_json=parsed_json_final,
                _has_parsed_json=has_parsed_final,
                _download_fn=download_helper,
            )

    def stream_run_events(
        self,
        run_id: str,
        *,
        project: str | None = None,
        starting_after: int = 0,
        timeout: float | None = None,
    ) -> Iterator[RunEvent]:
        """Stream decoded `RunEvent` items from `GET /v1/projects/{id}/runs/{run}/events` (or `/v1/runs/{id}/events`)."""
        effective_project = self._resolve_project(project, auto_discover=False)
        path = (
            f"/v1/projects/{_encode_segment(effective_project)}/runs/{_encode_segment(run_id)}/events"
            if effective_project
            else f"/v1/runs/{_encode_segment(run_id)}/events"
        )
        query: dict[str, str] | None = (
            {"starting_after": str(starting_after)} if starting_after > 0 else None
        )
        extra_headers: dict[str, str] | None = (
            {"Last-Event-ID": str(starting_after)} if starting_after > 0 else None
        )
        conn, resp = self._open_stream(
            "GET",
            path,
            query=query,
            extra_headers=extra_headers,
            timeout=timeout,
        )
        try:
            for frame in iter_sse_frames(resp):
                if not frame.data:
                    continue
                decoded: object = None
                try:
                    decoded = json.loads(frame.data)
                except ValueError as exc:
                    raise CozyError(
                        f"Malformed SSE event JSON on {path}: {exc}",
                        kind="internal",
                        code="invalid_sse_event",
                    ) from exc
                if not isinstance(decoded, dict):
                    continue
                yield RunEvent.from_wire(_as_json_object(decoded, path))
        finally:
            conn.close()

    def _follow_run(
        self,
        initial: RunRecord,
        *,
        project: str | None,
        on_event: EventCallback | None,
        timeout: float | None,
    ) -> tuple[RunRecord, str]:
        current = initial
        outputs = initial.output
        text_chunks: list[str] = []
        last_seq = 0
        terminal_seen = False
        max_reconnects = 3
        reconnects = 0

        while True:
            stream = self.stream_run_events(
                current.id,
                project=project,
                starting_after=last_seq,
                timeout=timeout,
            )
            stream_interrupted = False
            while True:
                try:
                    event = next(stream)
                except StopIteration:
                    break
                except CozyAuthError:
                    raise
                except (CozyUnavailableError, OSError, http.client.HTTPException):
                    if terminal_seen or reconnects >= max_reconnects:
                        raise
                    reconnects += 1
                    time.sleep(0.05 * reconnects)
                    stream_interrupted = True
                    break

                if event.sequence_number is not None and event.sequence_number > last_seq:
                    last_seq = event.sequence_number
                if event.run is not None:
                    merged = event.run
                    if not merged.output and outputs:
                        merged = _with_outputs(merged, outputs)
                    else:
                        outputs = merged.output
                    current = merged
                if event.item is not None:
                    outputs = _merge_outputs(outputs, event.item)
                    current = _with_outputs(current, outputs)
                if event.type == "output_text.delta" and event.delta is not None:
                    text_chunks.append(event.delta)
                if on_event is not None:
                    on_event(event)
                if event.is_terminal:
                    terminal_seen = True

            if stream_interrupted:
                continue

            if terminal_seen or current.status in ("completed", "failed", "canceled"):
                return current, "".join(text_chunks)

            reconnects += 1
            if reconnects > max_reconnects:
                polled = self.get_run(current.id, project=project)
                if polled.status in ("completed", "failed", "canceled"):
                    return polled, "".join(text_chunks)
                raise CozyUnavailableError(
                    f"Event stream for run {current.id!r} closed before reaching a terminal state.",
                    kind="unavailable",
                    code="stream_ended_early",
                )
            time.sleep(0.05 * reconnects)

    def get_run(
        self,
        run_id: str,
        *,
        project: str | None = None,
        detail: str | None = None,
    ) -> RunRecord:
        """Fetch a run record (`GET /v1/projects/{id}/runs/{run}` or `GET /v1/runs/{id}`)."""
        effective_project = self._resolve_project(project, auto_discover=False)
        path = (
            f"/v1/projects/{_encode_segment(effective_project)}/runs/{_encode_segment(run_id)}"
            if effective_project
            else f"/v1/runs/{_encode_segment(run_id)}"
        )
        query = {"detail": detail} if detail else None
        data = self._request_json("GET", path, query=query)
        return RunRecord.from_wire(data)

    def cancel_run(self, run_id: str, *, project: str | None = None) -> RunRecord:
        """Request cancellation of a run (`POST /v1/projects/{id}/runs/{run}/cancel` or `/v1/runs/{id}/cancel`)."""
        effective_project = self._resolve_project(project, auto_discover=False)
        path = (
            f"/v1/projects/{_encode_segment(effective_project)}/runs/{_encode_segment(run_id)}/cancel"
            if effective_project
            else f"/v1/runs/{_encode_segment(run_id)}/cancel"
        )
        data = self._request_json("POST", path)
        return RunRecord.from_wire(data)

    def download_output(
        self,
        run_id: str,
        name: str,
        *,
        project: str | None = None,
        index: int = 0,
    ) -> bytes:
        """Download a landed output's raw bytes (`GET /v1/projects/{id}/runs/{run}/outputs/{name}`)."""
        effective_project = self._resolve_project(project, auto_discover=False)
        path = (
            f"/v1/projects/{_encode_segment(effective_project)}/runs/{_encode_segment(run_id)}"
            f"/outputs/{_encode_segment(name)}"
            if effective_project
            else f"/v1/runs/{_encode_segment(run_id)}/outputs/{_encode_segment(name)}"
        )
        query = {"index": str(index)} if index > 0 else None
        _status, _headers, raw = self._request_raw(
            "GET",
            path,
            query=query,
            accept="*/*",
        )
        return raw

    def rewrite(
        self,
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
        """Rewrite a draft prompt via Calcifer's `POST /v1/projects/{id}/rewrite` SSE endpoint."""
        effective_project = self._resolve_project(project, auto_discover=True)
        if effective_project is None:
            raise CozyError(
                "Prompt rewriting requires a Cozy project.",
                kind="usage",
                code="project_required",
                remedy="Pass `project=...`, set COZY_PROJECT, configure `project_dir`, or create a project with `cozy new`.",
            )

        payload: JsonObject = {"prompt": prompt}
        if tool is not None:
            payload["tool"] = normalize_target(tool)
        if model is not None:
            payload["model"] = model
        if mode is not None:
            payload["mode"] = mode
        if aspect_ratio is not None:
            payload["aspect_ratio"] = aspect_ratio
        if model_tags:
            tags_val: list[JsonValue] = list(model_tags)
            payload["model_tags"] = tags_val
        if field is not None:
            payload["field"] = field
        if include_images is not None:
            payload["include_images"] = include_images
        if supports_negative is not None:
            payload["supports_negative"] = supports_negative

        path = f"/v1/projects/{_encode_segment(effective_project)}/rewrite"
        body = json.dumps(payload).encode("utf-8")
        conn, resp = self._open_stream(
            "POST",
            path,
            body=body,
            content_type="application/json",
            accept="text/event-stream, application/json",
            timeout=self.stream_timeout,
        )
        try:
            content_type = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" in content_type:
                pos_parts: list[str] = []
                neg_parts: list[str] = []
                done_payload: JsonObject | None = None
                for frame in iter_sse_frames(resp):
                    if not frame.data:
                        continue
                    decoded: object = None
                    try:
                        decoded = json.loads(frame.data)
                    except ValueError as exc:
                        raise CozyError(
                            f"Malformed SSE event JSON on {path}: {exc}",
                            kind="internal",
                            code="invalid_sse_event",
                        ) from exc
                    data = _as_json_object(decoded, f"POST {path}")
                    if frame.event == "error":
                        code = data.get("code")
                        msg = data.get("message")
                        raise CozyError(
                            msg if isinstance(msg, str) else "Prompt rewrite failed.",
                            kind="internal",
                            code=code if isinstance(code, str) else "rewrite_failed",
                        )
                    if frame.event == "done":
                        done_payload = data
                    else:
                        delta = data.get("delta")
                        if isinstance(delta, str):
                            pos_parts.append(delta)
                        neg_delta = data.get("negative_delta")
                        if isinstance(neg_delta, str):
                            neg_parts.append(neg_delta)
                        if on_delta is not None:
                            on_delta(data)
                if done_payload is not None:
                    return RewriteResult.from_wire(done_payload)
                return RewriteResult(
                    prompt="".join(pos_parts),
                    negative_prompt="".join(neg_parts) or None,
                )

            raw = resp.read()
            decoded_json: object = None
            try:
                decoded_json = json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError as exc:
                raise CozyError(
                    f"POST {path} returned non-JSON body: {exc}",
                    kind="internal",
                    code="invalid_response",
                ) from exc
            return RewriteResult.from_wire(_as_json_object(decoded_json, f"POST {path}"))
        finally:
            conn.close()

    def route(
        self,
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
        """Auto-route a prompt to the best model, checkpoint, LoRAs, and parameters (`POST /v1/prompts/route`)."""
        effective_project = self._resolve_project(project, auto_discover=False)
        payload: JsonObject = {"prompt": prompt}
        if kind is not None:
            payload["kind"] = kind
        if capability is not None:
            payload["capability"] = capability
        if style is not None:
            payload["style"] = style
        if model is not None:
            payload["model"] = model
        if effective_project is not None:
            payload["project"] = effective_project
        if hub is not None:
            payload["hub"] = hub
        if max_vram_gb is not None:
            payload["max_vram_gb"] = max_vram_gb
        if params:
            payload["params"] = dict(params)
        if references:
            payload["references"] = [dict(r) for r in references]
        if refresh_catalog:
            payload["refresh_catalog"] = True
        data = self._request_json("POST", "/v1/prompts/route", payload=payload)
        return RouteResult.from_wire(data)

    def guide(
        self,
        lineage: str | None = None,
        *,
        family: str | None = None,
    ) -> GuideRegistry:
        """Fetch official Cozy lineage prompt guides from TensorHub (`GET {hub_url}/v1/guides`)."""
        query: dict[str, str] = {}
        if lineage is not None and lineage.strip():
            query["lineage"] = lineage.strip()
        if family is not None and family.strip():
            query["family"] = family.strip()
        data = self._request_hub_json("GET", "/v1/guides", query=query or None)
        return GuideRegistry.from_wire(data)

    def discover(
        self,
        q: str | None = None,
        *,
        capability: str | None = None,
        style: str | None = None,
        kind: str | None = None,
        lineage: str | None = None,
        nsfw: str | None = None,
        limit: int | None = None,
    ) -> DiscoverResult:
        """Search models and LoRAs on TensorHub (`GET {hub_url}/v1/discover`)."""
        query: dict[str, str] = {}
        if q is not None and q.strip():
            query["q"] = q.strip()
        if capability is not None and capability.strip():
            query["capability"] = capability.strip()
        if style is not None and style.strip():
            query["style"] = style.strip()
        if kind is not None and kind.strip():
            query["kind"] = kind.strip()
        if lineage is not None and lineage.strip():
            query["lineage"] = lineage.strip()
        if nsfw is not None and nsfw.strip():
            query["nsfw"] = nsfw.strip()
        if limit is not None and limit > 0:
            query["limit"] = str(limit)
        data = self._request_hub_json("GET", "/v1/discover", query=query or None)
        return DiscoverResult.from_wire(data)

    def routing(
        self,
        *,
        capability: str | None = None,
        style: str | None = None,
        max_vram_gb: int | None = None,
        limit: int | None = None,
    ) -> RoutingResult:
        """Fetch benchmark-driven routing rankings from TensorHub (`GET {hub_url}/v1/routing`)."""
        query: dict[str, str] = {}
        if capability is not None and capability.strip():
            query["capability"] = capability.strip()
        if style is not None and style.strip():
            query["style"] = style.strip()
        if max_vram_gb is not None and max_vram_gb > 0:
            query["max_vram_gb"] = str(max_vram_gb)
        if limit is not None and limit > 0:
            query["limit"] = str(limit)
        data = self._request_hub_json("GET", "/v1/routing", query=query or None)
        return RoutingResult.from_wire(data)

    def release(
        self,
        ref: ArtifactRef | str,
        *,
        machine: str | None = None,
        project: str | None = None,
    ) -> ReleaseResult:
        """Release a remote artifact lease early (`POST /v1/artifacts/release`).

        Accepts a lease ID (`lease-...`), `artifact:sha256:<hex>`, `run:<id>/<output>`,
        `sha256:<hex>`, or an `ArtifactRef`.
        """
        if isinstance(ref, ArtifactRef):
            wire = ref.lease_id or ref.to_wire()
            inferred_machine = ref.machine
        else:
            wire = ref.strip()
            inferred_machine = None
        if not wire:
            raise CozyError(
                "Release reference cannot be empty.",
                kind="usage",
                code="artifact_ref_invalid",
            )
        effective_machine = machine if machine is not None else inferred_machine
        effective_project = self._resolve_project(project, auto_discover=False)
        payload: JsonObject = {"reference": wire}
        if effective_machine:
            payload["machine"] = effective_machine
        if effective_project:
            payload["project"] = effective_project

        data = self._request_json("POST", "/v1/artifacts/release", payload=payload)
        return ReleaseResult.from_wire(wire, data)

    def prefetch(
        self,
        models: Sequence[str],
        *,
        on: str | None = None,
        machine: str | None = None,
        hub: str | None = None,
        lane: str | None = None,
    ) -> PrefetchResult:
        """Request a machine to prefetch upcoming models or functions (`PUT /v1/upcoming`)."""
        normalized: list[JsonValue] = [normalize_target(item) for item in models]
        payload: JsonObject = {"models": normalized}
        effective_on = on if on is not None else machine
        if effective_on:
            payload["on"] = effective_on
        if hub:
            payload["hub"] = hub
        if lane:
            payload["lane"] = lane
        data = self._request_json("PUT", "/v1/upcoming", payload=payload)
        return PrefetchResult.from_wire(data)
