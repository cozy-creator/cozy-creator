import type { Viewport } from "../canvas/board/Camera"
import type { ProjectView, ProjectViewPatch } from "../api/calcifer"
import { forgetLastWords } from "../api/outbox"

// Project preferences are durable only in project.db. These maps are this tab's live view.
const privateProjects = new Set<string>()
/** Checked and found unencrypted: unknown is neither. */
const plainProjects = new Set<string>()
const blockedProjects = new Set<string>()
const views = new Map<string, ProjectView>()
export const privateProject = (id: string | null) => id !== null && privateProjects.has(id)
export const plainProject = (id: string) => plainProjects.has(id)
export function forgetProjectView(id: string) {
  blockedProjects.add(id)
  views.delete(id)
}
export function protectProjectView(id: string, encrypted: boolean) {
  if (encrypted) { privateProjects.add(id); plainProjects.delete(id); forgetLastWords(id) }
  else { privateProjects.delete(id); plainProjects.add(id) }
}

/** Called only after a successful, un-aborted read under this project's current viewing lease. */
export function rememberProjectView(id: string, view: ProjectView) {
  blockedProjects.delete(id)
  views.set(id, view)
}

function updateProjectView(id: string, patch: ProjectViewPatch): boolean {
  if (blockedProjects.has(id)) return false
  const view = views.get(id) ?? { viewport: null, selection: [], viewed: [] }
  views.set(id, {
    viewport: patch.viewport ?? view.viewport,
    selection: patch.selection ?? view.selection,
    viewed: patch.viewed ?? view.viewed,
  })
  return true
}

function read<T>(key: string): T | null {
  try {
    return JSON.parse(localStorage.getItem(key) ?? "null")
  } catch {
    return null
  }
}

function write(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // A convenience only.
  }
}

/** Boxes whose line about their clip was closed, by project and id: in this browser for a plain project, for as long as the page is open for one that
 *  is encrypted, or may be. */
const CLIP_LINES_KEY = "cozy.clip-lines-shut"
const MOST_CLIP_LINES = 500
const clipLinesShut = new Set<string>()
export function clipLineShut(project: string, box: string): boolean {
  const key = `${project}/${box}`
  return clipLinesShut.has(key) || (plainProject(project) && Boolean(read<string[]>(CLIP_LINES_KEY)?.includes(key)))
}
export function shutClipLine(project: string, box: string) {
  const key = `${project}/${box}`
  clipLinesShut.add(key)
  if (plainProject(project)) write(CLIP_LINES_KEY, [...(read<string[]>(CLIP_LINES_KEY) ?? []).filter((held) => held !== key), key].slice(-MOST_CLIP_LINES))
}

const TOOLS_KEY = "cozy.tools-shut"
const NSFW_KEY = "cozy.show-nsfw"

/** The global Settings preference starts on; an explicitly saved false remains off. */
export const SHOW_NSFW = true
export const loadShowNsfw = () => read<boolean>(NSFW_KEY) ?? SHOW_NSFW
export const saveShowNsfw = (shown: boolean) => write(NSFW_KEY, shown)

export const loadToolsShut = () => read<boolean>(TOOLS_KEY) === true
export const saveToolsShut = (shut: boolean) => write(TOOLS_KEY, shut)

export const loadViewport = (id: string | null) => id ? views.get(id)?.viewport ?? null : null
export const saveViewport = (id: string, viewport: Viewport) => updateProjectView(id, { viewport })
export const loadSelection = (id: string | null) => id ? views.get(id)?.selection ?? [] : []
export const saveSelection = (id: string, names: string[]) => updateProjectView(id, { selection: [...names] })
/** The takes that cards show in place of the one that stands (`ProjectView`). */
export const loadViewed = (id: string | null) => id ? views.get(id)?.viewed ?? [] : []
export const saveViewed = (id: string, takes: string[]) => updateProjectView(id, { viewed: takes })

