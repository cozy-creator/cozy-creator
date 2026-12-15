"""Pure-stdlib incremental Server-Sent Events (SSE) parser."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol


class LineReadable(Protocol):
    """Any binary stream exposing readline() (such as http.client.HTTPResponse)."""

    def readline(self, limit: int = -1, /) -> bytes: ...


@dataclass(frozen=True)
class SseFrame:
    """One decoded Server-Sent Events frame."""

    event: str | None
    data: str
    id: str | None = None
    retry: int | None = None


def iter_sse_frames(stream: LineReadable) -> Iterator[SseFrame]:
    """Yield SSE frames incrementally as they arrive on `stream`.

    Implements the WHATWG Server-Sent Events wire grammar:
    - Blank lines dispatch the buffered event if any `data:` line was seen.
    - Comment lines starting with `:` (such as `: keepalive`) are ignored.
    - Multi-line `data:` fields are joined with `\\n`.
    - Handles LF, CRLF, and trailing EOF frames cleanly.
    """
    event_name: str | None = None
    data_lines: list[str] = []
    event_id: str | None = None
    retry_ms: int | None = None

    while True:
        raw_line = stream.readline()
        if not raw_line:
            if data_lines:
                yield SseFrame(
                    event=event_name,
                    data="\n".join(data_lines),
                    id=event_id,
                    retry=retry_ms,
                )
            return

        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data_lines:
                yield SseFrame(
                    event=event_name,
                    data="\n".join(data_lines),
                    id=event_id,
                    retry=retry_ms,
                )
            event_name = None
            data_lines = []
            event_id = None
            retry_ms = None
            continue

        if line.startswith(":"):
            continue

        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""

        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
        elif field == "id":
            if "\0" not in value:
                event_id = value
        elif field == "retry":
            if value.isdigit():
                retry_ms = int(value)
