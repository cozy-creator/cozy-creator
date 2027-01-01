import type { SceneMoment, SceneShot } from "../../api/calcifer"

/** How long a line under the picture stays, in seconds. */
const STAYS = 4
/** `SceneShot.moments` a second. */
const A_SECOND = 4

export const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`

export function momentAt(shot: SceneShot, t: number): SceneMoment | undefined {
  return shot.moments[Math.min(shot.moments.length - 1, Math.round(t * A_SECOND))]
}

/** What's just happening, as a line under the picture. */
export function storyAt(shot: SceneShot, t: number): string | undefined {
  return shot.does.filter(([from]) => from <= t && t < from + STAYS).at(-1)?.[1]
}

/** What of a place the plan shows: a room whole, and outdoors where somebody or something is in this shot, at least six metres. */
export function groundOf(shot: SceneShot): { left: number; bottom: number; width: number; depth: number } {
  if (shot.room) return { left: -shot.room[0] / 2, bottom: -shot.room[1] / 2, width: shot.room[0], depth: shot.room[1] }
  const points = [...shot.things.flatMap(({ at, size }) => [-0.5, 0.5].map((k) => [at[0] + k * size[0], at[1] + k * size[1]])), ...shot.moments.flatMap(({ people, camera }) => [...people.map((person) => person.at), ...(camera ? [camera[0]] : [])])]
  const [left, right] = [Math.min(0, ...points.map((p) => p[0])) - 1, Math.max(0, ...points.map((p) => p[0])) + 1]
  const [bottom, top] = [Math.min(0, ...points.map((p) => p[1])) - 1, Math.max(0, ...points.map((p) => p[1])) + 1]
  const [width, depth] = [Math.max(6, right - left), Math.max(6, top - bottom)]
  return { left: (left + right - width) / 2, bottom: (bottom + top - depth) / 2, width, depth }
}
