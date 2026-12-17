/**
 * Zero-dependency incremental Server-Sent Events (SSE) parser over ReadableStream<Uint8Array>.
 */

export interface SseFrame {
  event?: string;
  data: string;
  id?: string;
  retry?: number;
}

function flushFrame(
  eventName: string | undefined,
  dataLines: string[],
  eventId: string | undefined,
  retryMs: number | undefined,
): SseFrame | undefined {
  if (dataLines.length === 0) {
    return undefined;
  }
  const frame: SseFrame = { data: dataLines.join("\n") };
  if (eventName !== undefined) {
    frame.event = eventName;
  }
  if (eventId !== undefined) {
    frame.id = eventId;
  }
  if (retryMs !== undefined) {
    frame.retry = retryMs;
  }
  return frame;
}

export async function* parseSseStream(
  stream: ReadableStream<Uint8Array>,
  options?: { onBytes?: () => void },
): AsyncGenerator<SseFrame, void, void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");

  let buffer = "";
  let eventName: string | undefined;
  let dataLines: string[] = [];
  let eventId: string | undefined;
  let retryMs: number | undefined;

  const processLine = (rawLine: string): SseFrame | undefined => {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (line.length === 0) {
      const frame = flushFrame(eventName, dataLines, eventId, retryMs);
      eventName = undefined;
      dataLines = [];
      eventId = undefined;
      retryMs = undefined;
      return frame;
    }
    if (line.startsWith(":")) {
      return undefined;
    }
    const colon = line.indexOf(":");
    let field: string;
    let value: string;
    if (colon >= 0) {
      field = line.slice(0, colon);
      value = line.slice(colon + 1);
      if (value.startsWith(" ")) {
        value = value.slice(1);
      }
    } else {
      field = line;
      value = "";
    }

    if (field === "event") {
      eventName = value;
    } else if (field === "data") {
      dataLines.push(value);
    } else if (field === "id") {
      if (!value.includes("\0")) {
        eventId = value;
      }
    } else if (field === "retry") {
      if (/^\d+$/.test(value)) {
        retryMs = Number.parseInt(value, 10);
      }
    }
    return undefined;
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      options?.onBytes?.();
      buffer += decoder.decode(value, { stream: true });
      let newlineIdx = buffer.indexOf("\n");
      while (newlineIdx >= 0) {
        const line = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        const frame = processLine(line);
        if (frame !== undefined) {
          yield frame;
        }
        newlineIdx = buffer.indexOf("\n");
      }
    }
    buffer += decoder.decode();
    if (buffer.length > 0) {
      const frame = processLine(buffer);
      if (frame !== undefined) {
        yield frame;
      }
    }
    const trailing = flushFrame(eventName, dataLines, eventId, retryMs);
    if (trailing !== undefined) {
      yield trailing;
    }
  } finally {
    reader.releaseLock();
  }
}
