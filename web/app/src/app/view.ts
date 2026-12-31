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
    assistant_shut: patch.assistant_shut ?? view.assistant_shut,
    retaken: patch.retaken ?? view.retaken,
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

const TOOLS_KEY = "cozy.tools-shut"
const ASSETS_KEY = "cozy.timeline-assets"
const CLIPS_KEY = "cozy.timeline-clips"
const TAKES_KEY = "cozy.takes-shut"
const ASSISTANT_KEY = "cozy.assistant-height"
const ASSISTANT_WIDTH = "cozy.assistant-width"
const NSFW_KEY = "cozy.show-nsfw"

/** The global Settings preference starts on; an explicitly saved false remains off. */
export const SHOW_NSFW = true
export const loadShowNsfw = () => read<boolean>(NSFW_KEY) ?? SHOW_NSFW
export const saveShowNsfw = (shown: boolean) => write(NSFW_KEY, shown)

export const loadToolsShut = () => read<boolean>(TOOLS_KEY) === true
export const saveToolsShut = (shut: boolean) => write(TOOLS_KEY, shut)

/** Whether a Timeline shows the project's assets beside it: until they're folded away. */
export const loadAssetsOpen = () => read<boolean>(ASSETS_KEY) !== false
export const saveAssetsOpen = (open: boolean) => write(ASSETS_KEY, open)

/** How high a Timeline's clips are, once somebody has pulled the border over them. */
export const loadClipsHeight = () => read<number>(CLIPS_KEY) ?? undefined
export const saveClipsHeight = (height: number | undefined) => write(CLIPS_KEY, height ?? null)

/** Whether the takes beside a box in Focus are folded away. */
export const loadTakesShut = () => read<boolean>(TAKES_KEY) === true
export const saveTakesShut = (shut: boolean) => write(TAKES_KEY, shut)

/** How a project's assets are listed beside a Timeline, while the tab is open. */
export interface AssetsView {
  order: "newest" | "name" | "canvas"
  noVideos: boolean
  noPictures: boolean
  unused: boolean
  width: number
}
const assetsViews = new Map<string | null, AssetsView>()
export const loadAssetsView = (id: string | null): AssetsView => assetsViews.get(id) ?? { order: "newest", noVideos: false, noPictures: false, unused: false, width: 268 }
export const saveAssetsView = (id: string | null, view: AssetsView) => void assetsViews.set(id, view)

/** How high somebody has pulled the chat: over the canvas, and in Focus, where it's else level with the frame. */
export const loadAssistantHeight = (where: "canvas" | "focus") => read<number>(`${ASSISTANT_KEY}-${where}`) ?? undefined
/** How wide somebody has pulled the chat, in every project. */
export const loadAssistantWidth = () => read<number>(ASSISTANT_WIDTH) ?? undefined
export const saveAssistantWidth = (width: number | undefined) => write(ASSISTANT_WIDTH, width ?? null)
export const saveAssistantHeight = (where: "canvas" | "focus", height: number | undefined) => write(`${ASSISTANT_KEY}-${where}`, height ?? null)

export const loadViewport = (id: string | null) => id ? views.get(id)?.viewport ?? null : null
export const saveViewport = (id: string, viewport: Viewport) => updateProjectView(id, { viewport })
export const loadSelection = (id: string | null) => id ? views.get(id)?.selection ?? [] : []
export const saveSelection = (id: string, names: string[]) => updateProjectView(id, { selection: [...names] })
/** The takes that cards show in place of the one that stands (`ProjectView`). */
export const loadViewed = (id: string | null) => id ? views.get(id)?.viewed ?? [] : []
export const saveViewed = (id: string, takes: string[]) => updateProjectView(id, { viewed: takes })
/** The chat with the assistant is open in a new project, then as it was left there. One from before there was a chat opens without it. */
export const loadAssistantShut = (id: string | null) => Boolean(id && views.has(id) && views.get(id)!.assistant_shut !== false)
export const saveAssistantShut = (id: string, shut: boolean) => updateProjectView(id, { assistant_shut: shut })
/** The assistant's stopped takes that were asked for after all, each with the one it got (`ProjectView`). */
export const loadRetaken = (id: string | null) => new Map(Object.entries((id && views.get(id)?.retaken) || {}))
export const saveRetaken = (id: string, retaken: Record<string, string>) => updateProjectView(id, { retaken })
