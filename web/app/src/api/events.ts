import type { ProjectEventCursor, ProjectShowRefusal, ProjectShowReply, StreamEvent } from "./calcifer"
import { signal } from "../ui/signal"
import { ApiError, type Client } from "./client"

export type Health =
  | { state: "connecting" }
  | { state: "live" }
  | { state: "reconnecting"; attempt: number }
  | { state: "signed_out" }

/** What a tab shows: a project, its cached cursor (`have`), whether a machine's view, where runs of no project show (installs, updates), and whether machines' GPU
 *  use (cl-1191). */
type Presence = { tab: string; project: string | null; have?: ProjectEventCursor | null; revision: number; machines: boolean; gpus?: boolean }
type Acknowledged = Presence & { stream: string; refusal?: ProjectShowRefusal }
type Waiter = { project: string; done(): void; fail(error: unknown): void }
type Confirmed = { stream: string; key: string; readers: number; reply: ProjectShowReply }

type Shared =
  | { event: StreamEvent }
  | { health: Health; stream: string | null }
  | { ask: true }
  | { shows: Presence }
  | { shown: Acknowledged }
  | { who: true }
  | { saved: { tab: string; project: string } }

/** Three missed comments: the connection is dead, whatever the socket says. */
const SILENT_MS = 45_000
// Vault-aware coordination ABI: older pages cannot invalidate cached Reader grants on lock.
// Keep tab liveness, media/log locks and ordinary storage shared across page generations.
const COORDINATION = "cozy-events-presence-v1"

/** Server-sent events off a `fetch` body, so one parser serves every transport. Return `false` from `onData` to stop reading. */
export async function readEvents(
  body: ReadableStream<Uint8Array<ArrayBuffer>>,
  onData: (data: string, event: string) => boolean | void,
  onBytes?: () => void,
  signal?: AbortSignal,
) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader()
  const onAbort = () => {
    void reader.cancel(signal?.reason).catch(() => {})
  }
  if (signal) {
    if (signal.aborted) {
      onAbort()
      reader.releaseLock()
      throw signal.reason ?? new DOMException("The operation was aborted.", "AbortError")
    }
    signal.addEventListener("abort", onAbort, { once: true })
  }
  let buffer = ""
  let event = ""
  let data: string[] = []
  const flushFrame = (): boolean => {
    const keepGoing = data.length ? onData(data.join("\n"), event) !== false : true
    event = ""
    data = []
    return keepGoing
  }
  const handleLine = (rawLine: string): boolean => {
    const line = rawLine.replace(/\r$/, "")
    if (line === "") return flushFrame()
    if (line.startsWith(":")) return true
    if (line.startsWith("event:")) {
      event = line.slice(6).replace(/^ /, "")
    } else if (line.startsWith("data:")) {
      data.push(line.slice(5).replace(/^ /, ""))
    }
    return true
  }
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (signal?.aborted) {
        throw signal.reason ?? new DOMException("The operation was aborted.", "AbortError")
      }
      if (done) {
        if (buffer.length && !handleLine(buffer)) return
        flushFrame()
        return
      }
      onBytes?.()
      buffer += value
      for (let end = buffer.indexOf("\n"); end >= 0; end = buffer.indexOf("\n")) {
        const line = buffer.slice(0, end)
        buffer = buffer.slice(end + 1)
        if (!handleLine(line)) {
          if (signal?.aborted) {
            throw signal.reason ?? new DOMException("The operation was aborted.", "AbortError")
          }
          void reader.cancel().catch(() => {})
          return
        }
      }
    }
  } finally {
    signal?.removeEventListener("abort", onAbort)
    reader.releaseLock()
  }
}

/**
 * `GET /v1/events`, shared by compatible page protocols: a browser allows six connections to a host. The tab that wins the Web Lock
 * holds it and shares it by `BroadcastChannel`; when that tab goes, the next waiting takes the lock. It tells Calcifer which project
 * each tab shows (`PUT /v1/events/{stream}`), which stays open while one does: each tab says what it shows, and holds a lock of its own
 * for its life, which the holding tab waits on to hear it's gone.
 */
export class EventStream {
  readonly health = signal<Health>({ state: "connecting" })
  private listeners = new Set<(event: StreamEvent) => void>()
  private channel: BroadcastChannel
  private holding = false
  private client: Client
  private tab = crypto.randomUUID()
  /** Once this tab holds its own lock: what it says it shows is said after. */
  private alive: Promise<void>
  /** The project this tab shows. */
  private showing: string | null = null
  /** Per-project cursor this tab's cached copy stands at (cl-1360). Cleared on vault lock. */
  private cursors = new Map<string, ProjectEventCursor>()
  /** This tab shows a machine's view. */
  private machines = false
  /** This tab shows machines' GPU use. */
  private gpus = false
  private revision = 0
  private acknowledged: Acknowledged | null = null
  private waiters = new Set<Waiter>()
  private epoch: string | null = null
  /** The holding tab's: what each tab shows, by tab, the stream's id, and what Calcifer was last told it shows. */
  private shown = new Map<string, Presence>()
  private stream: string | null = null
  private following: AbortController | null = null
  private told: Confirmed | null = null
  private telling = false
  private soon: ReturnType<typeof setTimeout> | undefined
  /** Lock drops server Readers even when the displayed project set later returns to the same IDs. */
  private readers = 0
  /** The holding tab's: each project Calcifer asked to save before it closes (`project.saving`), and the tabs showing it that
   *  haven't said they sent what they typed of it. */
  private saving = new Map<string, Set<string>>()

  constructor(client: Client) {
    this.client = client
    this.channel = new BroadcastChannel(COORDINATION)
    this.channel.onmessage = ({ data }: MessageEvent<Shared>) => {
      if ("event" in data) this.dispatch(data.event)
      else if ("health" in data) this.heardHealth(data.health, data.stream)
      else if ("shows" in data) this.heard(data.shows)
      else if ("shown" in data) this.heardAcknowledgement(data.shown)
      else if ("who" in data) this.announce()
      else if ("saved" in data) this.heardSaved(data.saved)
      else if (this.holding) this.channel.postMessage({ health: this.health.get(), stream: this.stream } satisfies Shared)
    }
    this.alive = new Promise((held) => {
      void navigator.locks.request(`cozy-tab:${this.tab}`, () => {
        held()
        return new Promise<void>(() => {})
      })
    })
  }

  /** Updates this tab's cached cursor for `project` (`null` clears it on lock/retirement, cl-1360). */
  setCursor(project: string, cursor: ProjectEventCursor | null | undefined) {
    if (!cursor) {
      this.cursors.delete(project)
      return
    }
    const prev = this.cursors.get(project)
    if (prev && prev.generation === cursor.generation && prev.sequence >= cursor.sequence) return
    this.cursors.set(project, cursor)
  }

  /** Re-sends `PUT /v1/events/{stream}` with current `have` cursors after a `resync` (cl-1360). */
  resync() {
    this.readers++
    this.told = null
    if (this.showing) {
      this.revision++
      if (this.holding) this.heard(this.presence())
      else this.announce()
    } else if (this.holding) {
      void this.tell()
    }
  }

  /** This tab shows `project`, or none. */
  show(project: string | null) {
    if (project !== this.showing) {
      const before = this.showing
      this.showing = project
      this.revision++
      this.acknowledged = null
      for (const waiter of this.waiters) {
        if (waiter.project === before) waiter.fail(new DOMException("Project is no longer shown", "AbortError"))
      }
    }
    if (this.holding) this.heard(this.presence())
    else this.announce()
  }

  /** This tab sent what it typed of `project`: the holding tab answers Calcifer once every tab showing it has. */
  saved(project: string) {
    const said = { tab: this.tab, project }
    if (this.holding) this.heardSaved(said)
    else void this.alive.then(() => this.channel.postMessage({ saved: said } satisfies Shared))
  }

  private heardSaved({ tab, project }: { tab: string; project: string }) {
    if (!this.holding) return
    this.saving.get(project)?.delete(tab)
    this.answerSaved()
  }

  /** Calcifer told of each project every tab showing it has sent what it typed of; a tab that went sends nothing more. */
  private answerSaved() {
    for (const [project, tabs] of this.saving) {
      for (const tab of tabs) if (!this.shown.has(tab)) tabs.delete(tab)
      if (tabs.size || !this.stream) continue
      this.saving.delete(project)
      void this.client.saved(this.stream, project).catch(() => {})
    }
  }

  /** This tab shows a machine's view, or not: only then does Calcifer send it runs of no project. */
  showMachines(on: boolean) {
    if (on === this.machines) return
    this.machines = on
    if (this.holding) this.heard(this.presence())
    else this.announce()
  }

  /** This tab shows machines' GPU use, or not (cl-1191): only while one does are machines' GPUs read, and their readings sent. */
  showGpus(on: boolean) {
    if (on === this.gpus) return
    this.gpus = on
    if (this.holding) this.heard(this.presence())
    else this.announce()
  }

  /** Await this tab's held acknowledgement (legacy services confirm completion only). Owns no Reader. */
  whenShown(project: string, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted()
    return new Promise((done, fail) => {
      const remove = () => {
        this.waiters.delete(waiter)
        signal.removeEventListener("abort", aborted)
      }
      const waiter: Waiter = {
        project,
        done: () => { remove(); done() },
        fail: (error) => { remove(); fail(error) },
      }
      const aborted = () => waiter.fail(signal.reason)
      this.waiters.add(waiter)
      signal.addEventListener("abort", aborted, { once: true })
      this.releaseWaiters()
    })
  }

  private presence(): Presence {
    return {
      tab: this.tab,
      project: this.showing,
      have: this.showing ? (this.cursors.get(this.showing) ?? null) : null,
      revision: this.revision,
      machines: this.machines,
      gpus: this.gpus,
    }
  }

  private announce() {
    void this.alive.then(() => this.channel.postMessage({ shows: this.presence() } satisfies Shared))
  }

  /** The holding tab hears what `tab` shows, and waits on its lock to hear when it goes. */
  private heard(presence: Presence) {
    if (!this.holding) return
    const { tab } = presence
    if (tab !== this.tab && !this.shown.has(tab)) {
      void navigator.locks.request(`cozy-tab:${tab}`, () => {
        this.shown.delete(tab)
        this.answerSaved()
        void this.tell()
      })
    }
    const before = this.shown.get(tab)
    if (before && before.revision > presence.revision) return
    this.shown.set(tab, presence)
    void this.tell()
  }

  private heardAcknowledgement(acknowledged: Acknowledged) {
    if (acknowledged.tab !== this.tab || acknowledged.revision !== this.revision || acknowledged.project !== this.showing || acknowledged.stream !== this.epoch) return
    this.acknowledged = acknowledged
    this.releaseWaiters()
  }

  private releaseWaiters() {
    const ack = this.acknowledged
    if (!ack || ack.stream !== this.epoch || this.health.get().state !== "live") return
    for (const waiter of this.waiters) {
      if (waiter.project !== ack.project) continue
      if (ack.refusal) waiter.fail(new ApiError(ack.refusal.status, ack.refusal.error))
      else waiter.done()
    }
  }

  private confirm(snapshot: Presence[], confirmed: Confirmed) {
    for (const presence of snapshot) {
      const now = this.shown.get(presence.tab)
      if (!now || now.revision !== presence.revision || now.project !== presence.project) continue
      const project = presence.project
      // The reply says which projects were held.
      const refusal = project && !confirmed.reply.held.includes(project)
        ? confirmed.reply.refused[project] ?? { status: 503, error: { kind: "unavailable" as const, code: "project_not_shown", message: "Cozy couldn't keep this project open", next: [] } }
        : undefined
      const shown: Acknowledged = { ...presence, stream: confirmed.stream, refusal: refusal || undefined }
      this.heardAcknowledgement(shown)
      this.channel.postMessage({ shown } satisfies Shared)
    }
  }

  /** Calcifer told what the tabs show now, a task after it's asked: what the stream has brought by then, its end included, is read first.
   *  Told at once on a stream that had just ended (Calcifer restarting), the next Calcifer, up by then, knew no such stream and answered 404,
   *  which the browser logs (restart, e2e 44073749095). */
  private tell() {
    if (this.soon !== undefined) return
    this.soon = setTimeout(() => {
      this.soon = undefined
      void this.sendShown()
    })
  }

  /** Calcifer told what the tabs show now, one call at a time. */
  private async sendShown() {
    if (this.telling || !this.stream || !this.following || this.following.signal.aborted) return
    const snapshot = [...this.shown.values()]
    const projects = [...new Set(snapshot.flatMap(({ project }) => project === null ? [] : [project]))].sort()
    const have: Record<string, ProjectEventCursor> = {}
    const tabRevs: string[] = []
    for (const project of projects) {
      let lowest: ProjectEventCursor | null = null
      const revs: string[] = []
      for (const one of snapshot) {
        if (one.project !== project) continue
        revs.push(`${one.tab}:${one.revision}`)
        if (!one.have) continue
        if (!lowest) {
          lowest = one.have
        } else if (lowest.generation !== one.have.generation) {
          // Different generations across tabs: prefer the one that isn't the newest so Calcifer
          // sends `{whole: true, cursor}` (which up-to-date tabs ignore cleanly).
          if (one.have.sequence < lowest.sequence) lowest = one.have
        } else if (one.have.sequence < lowest.sequence) {
          lowest = one.have
        }
      }
      if (lowest) have[project] = lowest
      revs.sort()
      tabRevs.push(`${project}[${revs.join(",")}]`)
    }
    const machines = snapshot.some((one) => one.machines)
    const gpus = snapshot.some((one) => one.gpus)
    const haveKey = JSON.stringify(have)
    const key = `${tabRevs.join(";")}|${haveKey}${machines ? " machines" : ""}${gpus ? " gpus" : ""}`
    const stream = this.stream
    const readers = this.readers
    if (this.told?.stream === stream && this.told.key === key && this.told.readers === readers) {
      this.confirm(snapshot, this.told)
      return
    }
    this.telling = true
    try {
      const reply = await this.client.show(stream, projects, machines, gpus, this.following.signal, have)
      if (this.stream === stream && this.readers === readers) {
        this.told = { stream, key, readers, reply }
        this.confirm(snapshot, this.told)
      }
    } catch (error) {
      // The stream's existing reconnect loop owns recovery; a failed show is never an ack.
      if (this.stream === stream && this.readers === readers) this.following?.abort(error)
      return
    } finally {
      this.telling = false
      // A newer hello may have arrived while an older show was pending, even if that old
      // request failed. Reconcile the current stream; its aborted-follow guard prevents retry.
      void this.tell()
    }
  }

  subscribe(listener: (event: StreamEvent) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  start() {
    this.channel.postMessage({ ask: true } satisfies Shared)
    void navigator.locks.request(COORDINATION, () => this.hold())
  }

  private dispatch(event: StreamEvent) {
    if (event.type === "hello" && this.epoch !== event.stream) {
      this.epoch = event.stream
      this.acknowledged = null
      this.saving.clear()
    }
    if (event.type === "project.saving") {
      // Nothing it shows changes: each tab sends what it typed of the project, and says so.
      if (this.holding) {
        this.saving.set(event.id, new Set([...this.shown.values()].filter((shown) => shown.project === event.id).map((shown) => shown.tab)))
        this.answerSaved()
      }
      for (const listener of this.listeners) listener(event)
      return
    }
    if (event.type === "project.vault") {
      this.readers++
      this.told = null
      if (event.state !== "unlocked") {
        // Immediately purge cached cursor on lock/plain transition so we never replay stale state (cl-1066, cl-1360).
        this.cursors.delete(event.id)
      }
      if (this.showing === event.id) {
        this.revision++
        this.acknowledged = null
        if (event.state !== "unlocked") {
          for (const waiter of this.waiters) {
            if (waiter.project === event.id) waiter.fail(new DOMException("Project access changed", "AbortError"))
          }
        }
        this.show(this.showing)
      } else if (this.holding) void this.tell()
    }
    for (const listener of this.listeners) listener(event)
  }

  private heardHealth(health: Health, stream: string | null) {
    if (health.state !== "live" || this.epoch !== stream) {
      this.acknowledged = null
      this.saving.clear()
    }
    this.epoch = health.state === "live" ? stream : null
    this.health.set(health)
    if (health.state === "signed_out") {
      for (const waiter of this.waiters) waiter.fail(new ApiError(403, { kind: "forbidden", code: "not_own_page", message: "Cozy won't open this page" }))
    }
  }

  private say(health: Health) {
    this.heardHealth(health, this.stream)
    this.channel.postMessage({ health, stream: this.stream } satisfies Shared)
  }

  private publish(event: StreamEvent) {
    this.dispatch(event)
    this.channel.postMessage({ event } satisfies Shared)
  }

  /** Holds the lock for as long as this tab lives, unless this computer's Calcifer says it's signed out. */
  private async hold() {
    this.holding = true
    this.shown.set(this.tab, this.presence())
    this.channel.postMessage({ who: true } satisfies Shared)
    let atOnce = false
    for (let attempt = 1; ; attempt++) {
      let live = false
      try {
        live = await this.follow()
      } catch {
        this.say({ state: "signed_out" })
        return
      }
      // After a stream that was live the first try comes at once, but not twice in a row: a Calcifer on its way out can still say hello.
      atOnce = live && !atOnce
      if (live) attempt = atOnce ? 0 : 1
      this.say({ state: "reconnecting", attempt })
      if (attempt) await new Promise((done) => setTimeout(done, Math.min(5000, 250 * 2 ** (attempt - 1))))
    }
  }

  /** One connection, until it ends. Whether it ever said `hello`; throws if signed out. */
  private async follow(): Promise<boolean> {
    const connection = new AbortController()
    this.following = connection
    let silent: ReturnType<typeof setTimeout> | undefined
    const heard = () => {
      clearTimeout(silent)
      silent = setTimeout(() => connection.abort(), SILENT_MS)
    }
    heard()
    let live = false
    try {
      const response = await this.client.events(connection.signal).catch(() => null)
      if (response?.status === 403 && /"(not_own_page|other_user)"/.test(await response.clone().text().catch(() => ""))) throw new Error("not answered")
      if (!response?.ok || !response.body) return false
      await readEvents(
        response.body,
        (data) => {
          const event = parse(data)
          if (!event) return
          if (event.type === "hello") {
            live = true
            // A new stream holds nothing open yet: re-announce every tab's current `have` so Calcifer replays or sends `whole: true`.
            this.stream = event.stream ?? null
            this.told = null
            this.shown.set(this.tab, this.presence())
            this.channel.postMessage({ who: true } satisfies Shared)
            this.say({ state: "live" })
            void this.tell()
          }
          this.publish(event)
        },
        heard,
      ).catch(() => {})
      return live
    } finally {
      this.stream = null
      this.following = null
      this.epoch = null
      this.acknowledged = null
      this.saving.clear()
      clearTimeout(silent)
    }
  }
}

function parse(data: string): StreamEvent | null {
  try {
    const event = JSON.parse(data)
    return typeof event?.type === "string" ? event : null
  } catch {
    return null
  }
}

function lock(name: string, options: LockOptions): Promise<(() => void) | null> {
  return new Promise((resolve, reject) => {
    navigator.locks
      .request(name, options, (held) => {
        if (!held) {
          resolve(null)
          return
        }
        return new Promise<void>((release) => resolve(release))
      })
      .catch(reject)
  })
}

async function ration(names: string[], signal: AbortSignal): Promise<() => void> {
  for (const name of names) {
    const release = await lock(name, { ifAvailable: true })
    if (release) return release
  }
  // All taken: in line for each, keeping whichever comes first.
  const settled = new AbortController()
  const waits = names.map((name) => lock(name, { signal: AbortSignal.any([signal, settled.signal]) }))
  const first = (await Promise.any(waits))!
  settled.abort()
  for (const wait of waits) {
    wait.then((release) => {
      if (release !== first) release?.()
    }, () => {})
  }
  return first
}

/** The one run's log stream, across tabs. */
export const holdLog = (signal: AbortSignal) => ration(["cozy-log"], signal)

/** What chats think, two across tabs. Its own, so an open log and a chat never wait for each other. */
export const holdThinking = (signal: AbortSignal) => ration(["cozy-thinking-1", "cozy-thinking-2"], signal)

