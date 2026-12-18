/**
 * Runtime-agnostic helpers (env, filesystem, SHA-256) with zero external @types dependencies.
 * Works natively in Node.js >= 20, Bun, Deno, and browsers/Workers (with graceful fallback).
 */

import type { ByteSource } from "./upload.ts";

interface ProcessLike {
  env?: Record<string, string | undefined>;
  pid?: number;
  platform?: string;
  kill?(pid: number, signal?: number | string): boolean;
  geteuid?(): number;
}

interface FileHandleLike {
  stat(): Promise<{ size: number }>;
  read(buffer: Uint8Array, offset: number, length: number, position: number | null): Promise<{ bytesRead: number }>;
  write(buffer: Uint8Array, offset?: number, length?: number, position?: number | null): Promise<{ bytesWritten: number }>;
  close(): Promise<void>;
}

interface FsPromisesLike {
  access(path: string): Promise<void>;
  readFile(path: string, encoding: "utf8"): Promise<string>;
  readFile(path: string): Promise<Uint8Array>;
  writeFile(path: string, data: Uint8Array): Promise<void>;
  open(path: string, flags: string): Promise<FileHandleLike>;
  mkdir(path: string, options?: { recursive?: boolean }): Promise<string | undefined>;
}

interface CryptoLike {
  createHash(algorithm: string): {
    update(data: Uint8Array): unknown;
    digest(encoding: "hex"): string;
  };
}

interface ChildProcessLike {
  execFile(
    file: string,
    args: string[],
    options: { timeout?: number },
    callback: (error: Error | null, stdout: string, stderr: string) => void,
  ): void;
}

interface OsLike {
  homedir(): string;
}

interface PathLike {
  isAbsolute(path: string): boolean;
  resolve(...parts: string[]): string;
  join(...parts: string[]): string;
  dirname(path: string): string;
  extname(path: string): string;
}

function getProcess(): ProcessLike | undefined {
  const g = globalThis as { process?: ProcessLike };
  return g.process;
}

export function getEnv(name: string): string | undefined {
  const value = getProcess()?.env?.[name];
  if (typeof value !== "string") {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

export function getProcessTag(): string {
  const pid = getProcess()?.pid;
  return typeof pid === "number" ? `cozy-sdk-ts/${pid}` : "cozy-sdk-ts";
}

async function importBuiltin<T>(specifier: string): Promise<T | undefined> {
  try {
    const mod = (await import(specifier)) as T;
    return mod;
  } catch {
    return undefined;
  }
}

export async function defaultHolderPath(): Promise<string | undefined> {
  const pathMod = await importBuiltin<PathLike>("node:path");
  const osMod = await importBuiltin<OsLike>("node:os");
  if (!pathMod || !osMod) {
    return undefined;
  }
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  const cozyHome = getEnv("COZY_HOME");
  const candidates: string[] = [];
  if (cozyHome) {
    candidates.push(pathMod.join(cozyHome, "run", "calcifer.lock.holder"));
  } else {
    const xdgRuntime = getEnv("XDG_RUNTIME_DIR");
    if (getProcess()?.platform === "linux" && xdgRuntime && pathMod.isAbsolute(xdgRuntime)) {
      candidates.push(pathMod.join(xdgRuntime, "cozy", "calcifer.lock.holder"));
    }
    const base = pathMod.join(osMod.homedir(), ".cozy");
    candidates.push(pathMod.join(base, "run", "calcifer.lock.holder"));
  }
  if (fsMod) {
    for (const candidate of candidates) {
      try {
        await fsMod.access(candidate);
        return candidate;
      } catch {
        // try next candidate
      }
    }
  }
  return candidates[0];
}

/**
 * Returns this process's OS account identity matching Calcifer's `/v1/status` `os_user`
 * (decimal euid on Unix, SID string on Windows), or `undefined` if unavailable.
 */
export async function currentOsUser(): Promise<string | undefined> {
  const proc = getProcess();
  if (typeof proc?.geteuid === "function") {
    return String(proc.geteuid());
  }
  if (proc?.platform === "win32") {
    const cp = await importBuiltin<ChildProcessLike>("node:child_process");
    if (!cp) {
      return undefined;
    }
    return new Promise((resolve) => {
      cp.execFile("whoami", ["/user", "/fo", "csv", "/nh"], { timeout: 5000 }, (err, stdout) => {
        if (err || typeof stdout !== "string") {
          resolve(undefined);
          return;
        }
        const line = stdout.trim().split(/\r?\n/)[0]?.trim() ?? "";
        const match = /"[^"]*","([^"]+)"/.exec(line);
        const sid = match?.[1]?.trim();
        resolve(sid && sid.startsWith("S-1-") ? sid : undefined);
      });
    });
  }
  return undefined;
}

export async function readTextFile(filePath: string): Promise<string> {
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  if (!fsMod) {
    throw new Error("Local filesystem access is unavailable in this runtime.");
  }
  return fsMod.readFile(filePath, "utf8");
}

export async function readBinaryFile(filePath: string): Promise<Uint8Array> {
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  if (!fsMod) {
    throw new Error("Local filesystem access is unavailable in this runtime.");
  }
  const bytes = await fsMod.readFile(filePath);
  return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

export async function writeBinaryFile(filePath: string, data: Uint8Array): Promise<void> {
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  const pathMod = await importBuiltin<PathLike>("node:path");
  if (!fsMod || !pathMod) {
    throw new Error("Local filesystem access is unavailable in this runtime.");
  }
  await fsMod.mkdir(pathMod.dirname(filePath), { recursive: true });
  await fsMod.writeFile(filePath, data);
}

export async function resolveLocalPath(rawPath: string): Promise<string> {
  const pathMod = await importBuiltin<PathLike>("node:path");
  const osMod = await importBuiltin<OsLike>("node:os");
  if (!pathMod) {
    return rawPath;
  }
  let expanded = rawPath;
  if (osMod && (expanded === "~" || expanded.startsWith("~/") || expanded.startsWith("~\\"))) {
    expanded = pathMod.join(osMod.homedir(), expanded.slice(1));
  }
  return pathMod.resolve(expanded);
}

export function isProcessAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) {
    return false;
  }
  const proc = getProcess();
  if (!proc?.kill) {
    return false;
  }
  try {
    proc.kill(pid, 0);
    return true;
  } catch (err) {
    const code = (err as { code?: string } | null)?.code;
    // EPERM means the process exists even though we cannot signal it.
    return code === "EPERM";
  }
}

export async function startCalciferViaCozy(): Promise<boolean> {
  const cp = await importBuiltin<ChildProcessLike>("node:child_process");
  if (!cp) {
    return false;
  }
  const candidates: string[] = ["cozy"];
  const pathMod = await importBuiltin<PathLike>("node:path");
  const osMod = await importBuiltin<OsLike>("node:os");
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  if (pathMod && osMod && fsMod) {
    const cozyHome = getEnv("COZY_HOME");
    const base = cozyHome ? cozyHome : pathMod.join(osMod.homedir(), ".cozy");
    const exeName = getProcess()?.platform === "win32" ? "cozy.exe" : "cozy";
    try {
      const recorded = (await fsMod.readFile(pathMod.join(base, "installed"), "utf8")).trim();
      if (recorded.length > 0 && !candidates.includes(recorded)) {
        candidates.push(recorded);
      }
    } catch {
      // ignore missing installed record
    }
    const binPath = pathMod.join(base, "bin", exeName);
    if (!candidates.includes(binPath)) {
      try {
        await fsMod.access(binPath);
        candidates.push(binPath);
      } catch {
        // ignore missing fallback binary
      }
    }
  }

  for (const binary of candidates) {
    const outcome = await new Promise<"ok" | "enoent" | "failed">((resolve) => {
      try {
        cp.execFile(binary, ["config", "list", "--json", "--yes"], { timeout: 60_000 }, (err) => {
          if (err === null) {
            resolve("ok");
            return;
          }
          const code = (err as unknown as { code?: string }).code;
          resolve(code === "ENOENT" ? "enoent" : "failed");
        });
      } catch (err) {
        const code = (err as unknown as { code?: string } | null)?.code;
        resolve(code === "ENOENT" ? "enoent" : "failed");
      }
    });
    if (outcome === "ok") {
      return true;
    }
    if (outcome === "failed") {
      return false;
    }
  }
  return false;
}

export async function openByteSource(
  filePath: string,
): Promise<{ source: ByteSource; close: () => Promise<void> }> {
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  if (!fsMod) {
    throw new Error("Local filesystem access is unavailable in this runtime.");
  }
  const fh = await fsMod.open(filePath, "r");
  try {
    const { size } = await fh.stat();
    const source: ByteSource = {
      size,
      async slice(start: number, end: number): Promise<Uint8Array> {
        const len = Math.max(0, Math.min(end, size) - start);
        const buf = new Uint8Array(len);
        let filled = 0;
        while (filled < len) {
          const { bytesRead } = await fh.read(buf, filled, len - filled, start + filled);
          if (bytesRead <= 0) {
            break;
          }
          filled += bytesRead;
        }
        return filled === len ? buf : buf.subarray(0, filled);
      },
    };
    return { source, close: () => fh.close() };
  } catch (err) {
    await fh.close().catch(() => {});
    throw err;
  }
}

export async function sha256StreamFile(
  filePath: string,
  chunkBytes = 4 * 1024 * 1024,
): Promise<{ digest: string; size: number }> {
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  const cryptoMod = await importBuiltin<CryptoLike>("node:crypto");
  if (!fsMod) {
    throw new Error("Local filesystem access is unavailable in this runtime.");
  }
  if (!cryptoMod) {
    const bytes = await readBinaryFile(filePath);
    return { digest: `sha256:${await sha256Hex(bytes)}`, size: bytes.byteLength };
  }
  const fh = await fsMod.open(filePath, "r");
  try {
    const { size } = await fh.stat();
    const hash = cryptoMod.createHash("sha256");
    const buf = new Uint8Array(Math.min(chunkBytes, Math.max(size, 1)));
    let pos = 0;
    while (pos < size) {
      const toRead = Math.min(buf.byteLength, size - pos);
      const { bytesRead } = await fh.read(buf, 0, toRead, pos);
      if (bytesRead <= 0) {
        break;
      }
      hash.update(bytesRead === buf.byteLength ? buf : buf.subarray(0, bytesRead));
      pos += bytesRead;
    }
    return { digest: `sha256:${hash.digest("hex")}`, size };
  } finally {
    await fh.close();
  }
}

export async function openFileWriter(
  filePath: string,
): Promise<{ write: (chunk: Uint8Array) => Promise<void>; close: () => Promise<void> }> {
  const fsMod = await importBuiltin<FsPromisesLike>("node:fs/promises");
  const pathMod = await importBuiltin<PathLike>("node:path");
  if (!fsMod || !pathMod) {
    throw new Error("Local filesystem access is unavailable in this runtime.");
  }
  await fsMod.mkdir(pathMod.dirname(filePath), { recursive: true });
  const fh = await fsMod.open(filePath, "w");
  let offset = 0;
  return {
    async write(chunk: Uint8Array) {
      let written = 0;
      while (written < chunk.byteLength) {
        const { bytesWritten } = await fh.write(
          chunk,
          written,
          chunk.byteLength - written,
          offset,
        );
        if (bytesWritten <= 0) {
          throw new Error(`Short write while saving ${filePath}`);
        }
        written += bytesWritten;
        offset += bytesWritten;
      }
    },
    close: () => fh.close(),
  };
}

export function guessMediaType(filePath: string): string {
  const lower = filePath.toLowerCase();
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
  if (lower.endsWith(".webp")) return "image/webp";
  if (lower.endsWith(".gif")) return "image/gif";
  if (lower.endsWith(".avif")) return "image/avif";
  if (lower.endsWith(".mp4")) return "video/mp4";
  if (lower.endsWith(".webm")) return "video/webm";
  if (lower.endsWith(".wav")) return "audio/wav";
  if (lower.endsWith(".mp3")) return "audio/mpeg";
  if (lower.endsWith(".flac")) return "audio/flac";
  if (lower.endsWith(".ogg")) return "audio/ogg";
  if (lower.endsWith(".json")) return "application/json";
  if (lower.endsWith(".txt")) return "text/plain";
  return "application/octet-stream";
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest("SHA-256", copy);
  const view = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < view.length; i += 1) {
    hex += view[i].toString(16).padStart(2, "0");
  }
  return hex;
}

export function randomUuid(): string {
  return crypto.randomUUID();
}
