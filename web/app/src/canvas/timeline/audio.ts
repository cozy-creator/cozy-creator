// Shared volume and mute state for Focus video players (both VideoPlayback and timeline Preview).
import { signal } from "../../ui/signal"

export const VOLUME_STORAGE_KEY = "cozy.video.volume"
export const MUTED_STORAGE_KEY = "cozy.video.muted"

function clampVolume(value: number): number {
  if (!Number.isFinite(value)) return value < 0 ? 0 : 1
  return Math.max(0, Math.min(1, value))
}

function readStoredVolume(): number {
  try {
    const raw = globalThis.localStorage?.getItem(VOLUME_STORAGE_KEY)
    if (raw === null || raw === undefined || raw.trim() === "") return 1
    const parsed = Number(raw)
    if (!Number.isFinite(parsed)) return 1
    return Math.max(0, Math.min(1, parsed))
  } catch {
    return 1
  }
}

function readStoredMuted(): boolean {
  try {
    return globalThis.localStorage?.getItem(MUTED_STORAGE_KEY) === "true"
  } catch {
    return false
  }
}

function writeStorage(key: string, value: string): void {
  try {
    globalThis.localStorage?.setItem(key, value)
  } catch {
    // Ignore storage quota / private-browsing / SSR errors.
  }
}

const initialVolume = readStoredVolume()
let lastNonZeroVolume = initialVolume > 0 ? initialVolume : 1

export const playerVolume = signal(initialVolume)
export const playerMuted = signal(readStoredMuted())

/** Sets the shared player volume (clamped to [0, 1]), persisting it and syncing mute state. */
export function setPlayerVolume(next: number): void {
  if (Number.isNaN(next)) return
  const clamped = clampVolume(next)
  if (clamped > 0) {
    lastNonZeroVolume = clamped
    playerVolume.set(clamped)
    playerMuted.set(false)
    writeStorage(VOLUME_STORAGE_KEY, String(clamped))
    writeStorage(MUTED_STORAGE_KEY, "false")
  } else {
    playerVolume.set(0)
    playerMuted.set(true)
    writeStorage(VOLUME_STORAGE_KEY, "0")
    writeStorage(MUTED_STORAGE_KEY, "true")
  }
}

/** Toggles mute; unmuting from 0 restores the last non-zero volume (or 1). */
export function togglePlayerMute(): void {
  const currentlyMuted = playerMuted.get() || playerVolume.get() === 0
  if (currentlyMuted) {
    if (playerVolume.get() === 0) {
      const restored = lastNonZeroVolume > 0 ? lastNonZeroVolume : 1
      playerVolume.set(restored)
      writeStorage(VOLUME_STORAGE_KEY, String(restored))
    }
    playerMuted.set(false)
    writeStorage(MUTED_STORAGE_KEY, "false")
  } else {
    const current = playerVolume.get()
    if (current > 0) lastNonZeroVolume = current
    playerMuted.set(true)
    writeStorage(MUTED_STORAGE_KEY, "true")
  }
}

/** Applies the shared player volume and mute state to a media element. */
export function applyPlayerAudio(el: HTMLMediaElement): void {
  const volume = clampVolume(playerVolume.get())
  el.volume = volume
  el.muted = playerMuted.get() || volume === 0
}

/** Applies shared player audio to `el` immediately and keeps it in sync until the returned cleanup is called. */
export function bindPlayerAudio(el: HTMLMediaElement): () => void {
  const sync = () => applyPlayerAudio(el)
  sync()
  const offVolume = playerVolume.subscribe(sync)
  const offMuted = playerMuted.subscribe(sync)
  return () => {
    offVolume()
    offMuted()
  }
}
