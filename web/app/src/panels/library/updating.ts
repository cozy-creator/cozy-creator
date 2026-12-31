import { useQueryClient } from "@tanstack/react-query"
import { useEffect } from "react"
import type { CozyUpdated, Run } from "../../api/calcifer"
import { ApiError } from "../../api/client"
import { useConnection } from "../../app/Connection"
import { useNavigate } from "react-router-dom"
import { useTo } from "../../app/project"
import { happened } from "../../ui/notes"
import { signal, useSignal } from "../../ui/signal"
import { shown } from "../format"

/** A package this tab installs, which needs a newer Cozy: run `run` updates Cozy to `cozy` and installs it then (cl-978). */
export interface Updating {
  package: string
  cozy: string
  run: string
}

const KEPT = "cozy-updating"
/** How often Calcifer is asked how it stands. It restarts meanwhile, and the page reloads. */
const ASKED_MS = 1500

function kept(): Updating[] {
  try {
    return JSON.parse(sessionStorage.getItem(KEPT) ?? "[]")
  } catch {
    return []
  }
}

/** Kept for this tab, as the new Cozy's page is another. */
export const updating = signal<Updating[]>(kept())

function keep(all: Updating[]) {
  updating.set(all)
  try {
    sessionStorage.setItem(KEPT, JSON.stringify(all))
  } catch {
    // Without a store its end isn't said after the reload.
  }
}

export const updatingWords = (one: Updating) => `Updating Cozy to ${one.cozy}, then installing ${shown(one.package)}.`

/** How each package's last one ended, by package: its row says it for as long as this page lives, as a note goes by itself. */
export const ended = signal<Record<string, string>>({})

const endedAs = (name: string, words: string) => ended.set({ ...ended.get(), [name]: words })

export function follow(one: Updating) {
  endedAs(one.package, "")
  keep([...updating.get().filter((other) => other.run !== one.run), one])
}

/** What the person who pressed Install reads at its end; null: it goes on. */
export function endWords(one: Updating, run: Pick<Run, "status" | "reason" | "result">): string | null {
  const name = shown(one.package)
  if (run.status === "canceled") return `The update was canceled, so ${name} isn't installed. Nothing has changed.`
  if (run.status === "failed") return run.reason?.message ?? `${name} isn't installed.`
  if (run.status !== "completed") return null
  const { to, installed } = run.result as CozyUpdated
  return `Installed ${name}${installed ? ` ${installed.version}` : ""}. Cozy is now ${to}.`
}

/** Says how this tab's installs that wait for Cozy's update ended, on the page that stays: not on one about to reload. */
export function useUpdateEnds() {
  const { client, bridge } = useConnection()
  const queries = useQueryClient()
  const navigate = useNavigate()
  const to = useTo()
  const all = useSignal(updating)
  const reloads = useSignal(bridge.newVersion) !== null
  useEffect(() => {
    if (!all.length || reloads) return
    const over = new AbortController()
    const ask = async () => {
      for (const one of all) {
        let words: string | null
        try {
          words = endWords(one, await client.jobRun(one.run, over.signal))
        } catch (error) {
          if (!(error instanceof ApiError) || error.status !== 404) continue
          words = ""
        }
        if (words === null || over.signal.aborted || bridge.newVersion.get() !== null) continue
        keep(updating.get().filter((other) => other.run !== one.run))
        endedAs(one.package, words)
        if (words) happened({ what: "installed", why: words, at: { name: () => shown(one.package), isOpen: () => /\/packages(\/|$)/.test(location.pathname), open: () => navigate(to("packages")) } })
        for (const key of ["installed-packages", "tools", "tools-browse"]) void queries.invalidateQueries({ queryKey: [key] })
      }
    }
    const timer = setInterval(() => void ask(), ASKED_MS)
    void ask()
    return () => {
      over.abort()
      clearInterval(timer)
    }
  }, [all, reloads, client, bridge, queries, navigate, to])
}
