import type { Asset, Upscale, VersionPrefix } from "../api/calcifer"
import { nameKey } from "./names"
import { stripRolePrefix } from "./ranges"

// How a text says one version, the same rule as `version_of` (`crates/calcifer/src/project/graph.rs`): `<abr>` moves with the box, and `<abr.2>` is that version for good.

/** What a box calls itself in its own text. */
export const SELF = "self"

/** `abr.2`, `edit:abr.2`, or `first-frame:abr.2` as the name it's a version of, and that number. */
export function versionOf(mention: string): { name: string; number: number } | null {
  const found = /^(.+)\.(\d+)$/.exec(stripRolePrefix(mention))
  return found ? { name: found[1], number: Number(found[2]) } : null
}

/** What `<self>` is told. */
export const NO_BARE_SELF = "<self> on its own would change with every render. Write <self.1> to start from version 1."

export const isSelf = (mention: string) => nameKey(stripRolePrefix(mention)) === SELF

/** The succeeded versions a box has: a file with none yet would be its first. Failed attempts are excluded. */
export function numbersOf(asset: Asset | undefined): number[] {
  const held = (asset?.prefixes ?? []).filter((version) => !version.failure).map((version) => version.number)
  return held.length || !asset?.sha256 ? held : [1]
}

/** The upscale that stands for a take, once its file is here. */
export const pickedUpscale = (take: VersionPrefix | undefined) => take?.upscales?.find((upscale) => upscale.picked && upscale.main && !upscale.main.absent)

/** What a take plays and downloads. */
export const playsOf = (take: VersionPrefix | undefined) => pickedUpscale(take)?.main ?? take?.main

/** `2K · 1`: a size and which run of it. */
export const upscaleName = (upscale: Upscale) => `${upscale.size || "Upscale"} · ${upscale.nth}`

/** The version `number` of a box, as its row holds it. */
export const versionIn = (asset: Asset | undefined, number: number): VersionPrefix | undefined => asset?.prefixes?.find((held) => held.number === number)

/** What a mention of a version of `name` says in `asset`'s text. */
export const mentionFrom = (asset: string, name: string, number: number) => `${nameKey(asset) === nameKey(name) ? SELF : name}.${number}`
