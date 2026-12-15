/**
 * Runtime-agnostic helpers (env, filesystem, SHA-256) with zero external @types dependencies.
 * Works natively in Node.js >= 20, Bun, Deno, and browsers/Workers (with graceful fallback).
 */

interface ProcessLike {
  env?: Record<string, string | undefined>;
  pid?: number;
  platform?: string;
}

interface FsPromisesLike {
  access(path: string): Promise<void>;
  readFile(path: string, encoding: "utf8"): Promise<string>;
  readFile(path: string): Promise<Uint8Array>;
  writeFile(path: string, data: Uint8Array): Promise<void>;
  mkdir(path: string, options?: { recursive?: boolean }): Promise<string | undefined>;
}

interface OsLike {
  homedir(): string;
}

interface PathLike {
  isAbsolute(path: string): boolean;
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
    candidates.push(
      pathMod.join(cozyHome, "run", "calcifer.lock.holder"),
      pathMod.join(cozyHome, "calcifer", "calcifer.lock.holder"),
    );
  } else {
    const xdgRuntime = getEnv("XDG_RUNTIME_DIR");
    if (getProcess()?.platform === "linux" && xdgRuntime && pathMod.isAbsolute(xdgRuntime)) {
      candidates.push(pathMod.join(xdgRuntime, "cozy", "calcifer.lock.holder"));
    }
    const base = pathMod.join(osMod.homedir(), ".cozy");
    candidates.push(
      pathMod.join(base, "run", "calcifer.lock.holder"),
      pathMod.join(base, "calcifer", "calcifer.lock.holder"),
    );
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
