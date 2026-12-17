/**
 * Shared zero-dependency streaming upload protocol (cl-1361, cl-1362).
 *
 * Works over any `ByteSource` (`size` + `slice(start, end)`), which both a browser `File`
 * and a Node `FileHandle` implement without buffering the whole file in memory.
 * Kept strictly free of WebUI / React / Outbox state.
 */

export interface ByteSource {
  readonly size: number;
  slice(start: number, end: number): Promise<Uint8Array>;
}

export interface HeldRow {
  digest?: unknown;
  ranges?: unknown;
}

export interface HeldResponse {
  held?: unknown;
}

/** Computes half-open byte ranges missing from `held` across `[0, size)`. */
export function missingRanges(held: readonly [number, number][], size: number): [number, number][] {
  const missing: [number, number][] = [];
  let at = 0;
  for (const [start, end] of [...held].sort((a, b) => a[0] - b[0])) {
    if (start > at) {
      missing.push([at, Math.min(start, size)]);
    }
    at = Math.max(at, end);
  }
  if (at < size) {
    missing.push([at, size]);
  }
  return missing;
}

/** Parses Calcifer's `POST /v1/{project-}files/held` response into a `digest -> ranges` map. */
export function parseHeldMap(raw: unknown): Map<string, [number, number][]> {
  const map = new Map<string, [number, number][]>();
  if (!raw || typeof raw !== "object") {
    return map;
  }
  const rows = (raw as HeldResponse).held;
  if (!Array.isArray(rows)) {
    return map;
  }
  for (const row of rows) {
    if (!row || typeof row !== "object") {
      continue;
    }
    const { digest, ranges } = row as HeldRow;
    if (typeof digest !== "string" || !Array.isArray(ranges)) {
      continue;
    }
    const clean: [number, number][] = [];
    for (const pair of ranges) {
      if (
        Array.isArray(pair) &&
        pair.length >= 2 &&
        typeof pair[0] === "number" &&
        typeof pair[1] === "number" &&
        Number.isSafeInteger(pair[0]) &&
        Number.isSafeInteger(pair[1]) &&
        pair[0] >= 0 &&
        pair[1] > pair[0]
      ) {
        clean.push([pair[0], pair[1]]);
      }
    }
    map.set(digest, clean);
  }
  return map;
}

export function parseHeldRanges(raw: unknown, digest: string): [number, number][] {
  return parseHeldMap(raw).get(digest) ?? [];
}

export interface UploadRangesOptions {
  source: ByteSource;
  partBytes: number;
  signal?: AbortSignal;
  /** Initial held ranges if already fetched in a batch `POST /v1/project-files/held` call. */
  initialHeld?: [number, number][];
  /** Queries the server for currently held ranges of this digest. */
  held: () => Promise<[number, number][]>;
  /**
   * Uploads one part `[offset, offset + chunk.byteLength)` of `total` bytes.
   * Returns `true` when the server confirms the whole file is held (`201`).
   */
  put: (chunk: Uint8Array, offset: number, total: number) => Promise<boolean>;
  onProgress?: (fraction: number) => void;
}

/**
 * Resumably uploads every byte range of `source` that Calcifer does not yet hold.
 * Never buffers more than `partBytes` in memory at once.
 */
export async function uploadRanges(options: UploadRangesOptions): Promise<void> {
  const { source, partBytes, signal, held, put, onProgress } = options;
  if (signal?.aborted) {
    throw signal.reason ?? new DOMException("Upload aborted", "AbortError");
  }
  const total = source.size;
  if (total === 0) {
    await put(new Uint8Array(0), 0, 0);
    onProgress?.(1);
    return;
  }

  let initial = options.initialHeld;
  for (let pass = 0; pass < 3; pass += 1) {
    if (signal?.aborted) {
      throw signal.reason ?? new DOMException("Upload aborted", "AbortError");
    }
    const ranges = initial !== undefined ? initial : await held();
    initial = undefined;
    const missing = missingRanges(ranges, total);
    if (missing.length === 0) {
      onProgress?.(1);
      return;
    }
    let sent = total - missing.reduce((sum, [from, to]) => sum + (to - from), 0);
    onProgress?.(sent / total);
    for (const [from, to] of missing) {
      for (let at = from; at < to; at += partBytes) {
        if (signal?.aborted) {
          throw signal.reason ?? new DOMException("Upload aborted", "AbortError");
        }
        const end = Math.min(to, at + partBytes);
        const chunk = await source.slice(at, end);
        const whole = await put(chunk, at, total);
        sent += end - at;
        onProgress?.(sent / total);
        if (whole) {
          return;
        }
      }
    }
  }
  throw new Error("The upload finished, but Cozy doesn't have the whole file. Try again.");
}
