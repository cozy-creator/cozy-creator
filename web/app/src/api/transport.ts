export interface Playback {
  stop(): void
}

/** How the page reaches a Calcifer. `sameOrigin` now; `channel` when a page runs with none here. */
export interface Transport {
  /** Reached over a link that names any address, so it may be a fake pod: no secret is entered here (web-ui.md §6). */
  readonly channel: boolean
  fetch(path: string, init?: RequestInit): Promise<Response>
  retireProject(project: string): void
  allowProject(project: string): void
  /** For `<img>`: a URL, or a blob URL. */
  src(path: string): Promise<string>
  /** A video's or a sound's URL for an element's `src`, asking Calcifer for its ranges in pieces (`?pieces=true`, cl-1220): each answer a
   *  megabyte at most, which completes, and the element asks for the next as it needs it. So playing, looping, seeking and pausing hold
   *  none of the six connections a browser opens to Calcifer, and every video in every window plays at once (Paul, 11-18). */
  media(path: string): Promise<HeldMedia>
  /** `path` into `el` (`media`'s URL): resolved once it's `el`'s source, to seek and play, until `stop`. */
  play(path: string, el: HTMLMediaElement): Promise<Playback>
  /** An ordinary browser download of what `path` answers, into the Downloads folder. */
  save(path: string): void
}

/** A file's URL for elements (`Transport.media`). An element shows it by `show`, and shows one holder's at a time: `release` stops every
 *  element still showing this holder's (paused, its `src` gone, its load ended), so none reads it after (cl-1314). */
export interface HeldMedia {
  url: string
  show(element: HTMLMediaElement): void
  release(): void
}

const PROJECT_RETIRED = Symbol("projectRetired")

/** `AbortError` raised when a project view is retired (e.g. locked), distinct from a transient network abort. */
export function projectRetired(): DOMException {
  const error = new DOMException("Project view retired", "AbortError")
  ;(error as DOMException & { [PROJECT_RETIRED]?: true })[PROJECT_RETIRED] = true
  return error
}

/** Whether `error` is a project-retirement abort rather than a transient network/retry cancellation. */
export function isProjectRetired(error: unknown): boolean {
  return error instanceof DOMException && (error as DOMException & { [PROJECT_RETIRED]?: true })[PROJECT_RETIRED] === true
}

/** This tab, as a project's history says who made an edit. */
export const TAB = crypto.randomUUID().slice(0, 4)

/** An answer as Calcifer gives a refusal, made here. */
const refusal = (status: number, kind: string, code: string, message: string) =>
  new Response(JSON.stringify({ error: { kind, code, message } }), { status, headers: { "Content-Type": "application/json" } })

/** This origin's Calcifer. Only a relative API path is ever followed. */
export function sameOrigin(): Transport {
  const resolve = (path: string) => {
    const url = new URL(path, location.origin)
    if (url.origin !== location.origin || !url.pathname.startsWith("/v1/")) throw new Error(`Not an API path: ${path}`)
    return url
  }
  // What can't send a header loads as any of this page's own requests: Calcifer answers its own page (cl-980).
  const direct = (path: string) => {
    const url = resolve(path)
    return url.pathname + url.search
  }
  // Which holder or play each element shows now.
  const playing = new WeakMap<HTMLMediaElement, object>()
  /** `el` shows nothing any more: paused, its source gone and its load ended, so it reads nothing of what it showed. */
  const emptied = (el: HTMLMediaElement) => {
    playing.delete(el)
    el.pause()
    el.removeAttribute("src")
    el.load()
  }
  // A player's URL: Calcifer answers each of its ranges with a megabyte at most (MOST_PER_ANSWER), which completes, and the element asks
  // on from where it ended (cl-1220).
  const pieces = (path: string) => {
    const url = resolve(path)
    url.searchParams.set("pieces", "true")
    return url.pathname + url.search
  }
  const media = async (path: string): Promise<HeldMedia> => {
    // The page's own file (a dropped one) is asked of nobody.
    const own = path.startsWith("blob:")
    if (!own) guard(path)
    const url = own ? path : pieces(path), holder = {}, shown = new Set<HTMLMediaElement>()
    return {
      url,
      show(el) {
        playing.set(el, holder)
        shown.add(el)
        if (el.getAttribute("src") !== url) el.src = url
      },
      release() {
        for (const el of shown) if (playing.get(el) === holder) emptied(el)
        shown.clear()
      },
    }
  }
  const projects = new Map<string, { epoch: number; blocked: boolean; active: AbortController }>()
  const scope = (path: string, method = "GET") => {
    const url = resolve(path), segments = url.pathname.split("/")
    // Vault control, reference lookup, a rename and a delete (cl-1097: neither reads its content) remain available while the project's
    // content is closed.
    const closed = ["vault", "address", "name"].includes(segments[4]) || (method === "DELETE" && segments.length === 4)
    if (segments[2] === "projects" && !closed) return decodeURIComponent(segments[3] ?? "") || null
    return url.searchParams.get("project")
  }
  const guard = (path: string, method?: string) => {
    const id = scope(path, method)
    if (!id) return null
    let state = projects.get(id)
    if (!state) projects.set(id, state = { epoch: 0, blocked: false, active: new AbortController() })
    if (state.blocked) throw projectRetired()
    const epoch = state.epoch
    return { signal: state.active.signal, check: () => { if (state!.blocked || state!.epoch !== epoch) throw projectRetired() } }
  }
  const readOsUser = (status: unknown) => {
    const osUser = (status as { os_user?: unknown } | null)?.os_user
    return typeof osUser === "string" && osUser ? osUser : null
  }
  // The OS account Calcifer runs as, read as the page opens: a passphrase or recovery secret goes only to that account's Calcifer, read
  // again right before it leaves (cl-1066). Another account's process at this address may refuse it, but it would have it by then.
  // Nothing answering throws, as the request itself would.
  const account = async (signal?: AbortSignal | null) => {
    const answer = await fetch(resolve("/v1/status"), { signal, cache: "no-store" })
    const status = answer.ok ? await answer.json().catch(() => null) : null
    return readOsUser(status)
  }
  // Captured once from the page's opening `/v1/status` read (avoiding a duplicate boot request); a secret-carrying request waits for it
  // and fails closed if it never resolved to an account.
  let opened: Promise<string | null> | null = null
  const carriesSecret = (path: string, method = "GET", body?: RequestInit["body"]) => {
    if (body == null) return false
    const { pathname } = resolve(path), segments = pathname.split("/")
    const vaultRoute = (method === "POST" && pathname === "/v1/projects")
      || (segments[2] === "projects" && segments[4] === "vault" && (method === "POST" || method === "PUT"))
    if (typeof body === "string") {
      try {
        const parsed: unknown = JSON.parse(body)
        if (typeof parsed === "object" && parsed !== null) {
          const obj = parsed as Record<string, unknown>
          return typeof obj.passphrase === "string" || typeof obj.recovery_secret === "string"
        }
        return false
      } catch {
        return vaultRoute || /"(passphrase|recovery_secret)"\s*:\s*"/.test(body)
      }
    }
    return vaultRoute
  }
  return {
    channel: false,
    retireProject(project) {
      let state = projects.get(project)
      if (!state) projects.set(project, state = { epoch: 0, blocked: false, active: new AbortController() })
      state.blocked = true; state.epoch++; state.active.abort(projectRetired())
    },
    allowProject(project) {
      const state = projects.get(project)
      if (state?.blocked) { state.blocked = false; state.active = new AbortController() }
    },
    async fetch(path, init = {}) {
      const project = guard(path, init.method)
      const signal = project ? (init.signal ? AbortSignal.any([init.signal, project.signal]) : project.signal) : init.signal
      const url = resolve(path)
      const isInitialStatus = !opened && (init.method ?? "GET").toUpperCase() === "GET" && url.pathname === "/v1/status"
      if (carriesSecret(path, init.method, init.body)) {
        const expected = await (opened ??= Promise.resolve(null))
        const now = expected ? await account(signal) : null
        if (!expected || !now || now !== expected) {
          return refusal(403, "forbidden", "secret_other_account", "The Cozy answering this page runs as another account on this computer, so nothing secret was sent to it.")
        }
      }
      const headers = new Headers(init.headers)
      headers.set("Cozy-Client", `page ${TAB}`)
      let resolveOpened: ((user: string | null) => void) | undefined
      if (isInitialStatus) {
        opened = new Promise<string | null>((resolve) => { resolveOpened = resolve })
      }
      const captured = opened
      let response: Response
      try {
        response = await fetch(url, isInitialStatus ? { ...init, signal, headers, cache: "no-store" } : { ...init, signal, headers })
      } catch (error) {
        if (isInitialStatus) {
          if (opened === captured) opened = null
          resolveOpened?.(null)
        }
        project?.check()
        throw error
      }
      if (isInitialStatus) {
        if (response.ok) {
          void response.clone().json().then(readOsUser).catch(() => null).then((user) => resolveOpened?.(user))
        } else {
          if (opened === captured) opened = null
          resolveOpened?.(null)
        }
      }
      try { project?.check() } catch (error) { void response.body?.cancel(); throw error }
      return response
    },
    src: async (path) => { guard(path); return direct(path) },
    media,
    save(path) {
      void (async () => {
        guard(path)
        const link = document.createElement("a")
        link.href = direct(path)
        link.download = ""
        document.body.append(link)
        link.click()
        link.remove()
      })().catch(() => {})
    },
    async play(path, el) {
      // Stopped, the element lets go of what it shows, unless another play has been put in it since: by this play, not its URL, which
      // two plays of one file share (React's development build mounts an orbit twice).
      // What can't be read, the element says why (not found, can't decode, Calcifer gone).
      const one = await media(path)
      one.show(el)
      return { stop: () => one.release() }
    },
  }
}
