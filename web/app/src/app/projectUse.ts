import type { KnownProject } from "../api/calcifer"
import { signal, useSignal } from "../ui/signal"

/** When this page opened each project: its use, before the index read next says it. */
const usedHere = signal<ReadonlyMap<string, number>>(new Map())

export function opened(id: string) {
  usedHere.set(new Map(usedHere.get()).set(id, Date.now()))
}

/** Most recently used first (Paul, 11-16), deduplicated by project id so duplicate index entries never trigger React key collisions. */
export function useByUse<T extends Pick<KnownProject, "id" | "used_at_ms">>(rows: T[]): T[] {
  const here = useSignal(usedHere)
  const at = (row: T) => Math.max(row.used_at_ms, here.get(row.id) ?? 0)
  const unique = new Map<string, T>()
  for (const row of rows) {
    const prev = unique.get(row.id)
    if (!prev || at(row) > at(prev)) unique.set(row.id, row)
  }
  return [...unique.values()].sort((a, b) => at(b) - at(a))
}
