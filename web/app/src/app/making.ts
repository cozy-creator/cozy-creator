import type { Opened } from "../api/calcifer"
import { signal } from "../ui/signal"

/** The project it comes to: one made, or one that was in the folder already. */
export type Come = Pick<Opened, "id" | "code"> & Partial<Opened>

/** A new project asked for, made in place over the empty canvas (cl-980): by the strip's +, or by a first drop, which waits for it. */
export type Ask = { by: "plus" } | { by: "drop"; resolve(project: Come): void; reject(why: Error): void }

export const asked = signal<Ask | null>(null)

/** The folder as it's typed: the strip shows its name as the new project's tab at once. */
export const newFolder = signal("")

/** A new project asked for by a press; a drop that waits for one goes on waiting for it. */
export const askNew = () => {
  if (asked.get()?.by !== "drop") asked.set({ by: "plus" })
}

/** No new project after all: a drop waiting for one hears so. */
export function giveUp() {
  const ask = asked.get()
  asked.set(null)
  if (ask?.by === "drop") ask.reject(new Error("You canceled the new project, so it wasn't added"))
}
