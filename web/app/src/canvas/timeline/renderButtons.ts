// What the timeline's Render buttons say before anything is paid. Calcifer says what a render makes (`will_make`); nothing here works it out.
import type { ShotFilm, WillMake } from "../../api/calcifer"
import { playingFilmForShot, shotById, shotDisplayLabel, shotNameKey, type VideoPlanV2 } from "./videoPlan"

export interface RenderButton {
  readonly label: string
  readonly title: string
  /** Why it can't be asked now. */
  readonly refused?: string
  /** The shots the person is told of: Calcifer refuses a render that would make another one. */
  readonly makes?: string[]
}

/** The shots `ids`, as a person reads them. */
const namesOf = (plan: VideoPlanV2, ids: readonly string[]) => ids.map((id) => shotDisplayLabel(shotById(plan, id) ?? { id, frames: 1, prompt: "" }))
const listed = (names: readonly string[]) => (names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`)

/** "Render video". One that isn't made shot by shot has no `will`. */
export function videoButton(plan: VideoPlanV2, will: WillMake | null | undefined): RenderButton {
  const label = "Render video"
  if (!will) {
    const refused = plan.shots.some((shot) => !shot.prompt.trim()) ? "Add a script before rendering." : undefined
    return { label, title: refused ?? "Render the video", refused }
  }
  const { shots: makes, refused } = will.video
  if (refused) return { label, title: refused, refused, makes }
  if (!makes.length) return { label: "Assemble video", title: "Every shot has its film. This puts them together and renders none.", makes }
  const names = namesOf(plan, makes)
  return { label: `${label} (${names.length} ${names.length === 1 ? "shot" : "shots"})`, title: `Renders ${listed(names)}, then puts the video together.`, makes }
}

/** "Render shot". `readers`: the shots that read its frames, at first or second hand. */
export function shotButton(plan: VideoPlanV2, shotId: string, will: WillMake | null | undefined, films: readonly ShotFilm[] | undefined, readers: readonly string[]): RenderButton {
  const shot = shotById(plan, shotId)
  const label = playingFilmForShot(films, shotId) ? "Regenerate shot" : "Render shot"
  if (!will) {
    const refused = shot?.prompt.trim() ? undefined : "Add a script before rendering this shot."
    return { label, title: refused ?? "Render the video", refused }
  }
  const found = Object.entries(will.shots).find(([id]) => shotNameKey(id) === shotNameKey(shotId))?.[1]
  if (!found) {
    // A loop stops them all, and only the whole says so.
    const why = will.video.refused ?? "Saving the shot…"
    return { label, title: why, refused: why }
  }
  const { shots: makes, refused } = found
  if (refused) return { label, title: refused, refused, makes }
  const own = namesOf(plan, [shotId])[0]!
  const first = namesOf(plan, makes.filter((id) => shotNameKey(id) !== shotNameKey(shotId)))
  const after = namesOf(plan, readers.filter((id) => playingFilmForShot(films, id)))
  const stale = after.length ? ` ${listed(after)} ${after.length === 1 ? "keeps its film" : "keep their films"}, marked as made for earlier words.` : ""
  return {
    label: first.length ? `Render ${makes.length} shots` : label,
    title: first.length ? `${own} needs a picture of ${listed(first)}, so ${first.length === 1 ? "that one is" : "those are"} rendered first.${stale}` : `Renders ${own} only.${stale}`,
    makes,
  }
}
