import type { createBrowserRouter } from "react-router-dom"
import { signal } from "../ui/signal"

type Router = ReturnType<typeof createBrowserRouter>

/** A view this tab has shown: its address and, for a box in Focus, which box that is under whatever name it has by now. */
export interface Step {
  path: string
  box?: string
}

/** So many views back are known. */
const MOST = 60
/** The views before the one that shows, oldest first. Each entry of the browser's history has its own, so a reload knows them too. */
export const trail = signal<readonly Step[]>([])
/** How often the view has changed. Left and gone back to at once, a box is visited anew, though React may never have drawn what was between. */
export const visits = signal(0)
let here: Step = { path: "" }
let back = false

const projectAt = (path: string) => path.match(/^\/p\/([^/]+)/)?.[1]
const kept = (): { trail?: Step[]; box?: string } => window.history.state?.view ?? {}
const keep = () => window.history.replaceState({ ...window.history.state, view: { trail: trail.get(), box: here.box } }, "")

/** Whether the view that shows was gone back or forward to, not opened. */
export const cameBack = () => back
/** The box that shows is `box`. */
export function showsBox(box: string) {
  if (here.box === box) return
  here = { ...here, box }
  keep()
}
/** The box this view was of, whatever it's called by now. */
export const boxHere = () => here.box

export function followTrail(router: Router): Router {
  trail.set(kept().trail ?? [])
  here = { path: router.state.location.pathname, box: kept().box }
  let entry = router.state.location.key
  router.subscribe(({ location: { pathname, key }, historyAction }) => {
    if (key === entry) return
    entry = key
    back = historyAction === "POP"
    if (back) {
      trail.set(kept().trail ?? [])
      here = { path: pathname, box: kept().box }
      visits.set(visits.get() + 1)
      return
    }
    // What stood before a view of another project leads nowhere from here.
    if (projectAt(pathname) !== projectAt(here.path)) trail.set([])
    else if (historyAction === "PUSH") trail.set([...trail.get(), here].slice(-MOST))
    here = { path: pathname, box: here.path === pathname || historyAction === "REPLACE" ? here.box : undefined }
    keep()
    visits.set(visits.get() + 1)
  })
  return router
}

/** The nearest of `steps` in the project at `home` that isn't `path` itself, and how many entries back it is. A box that's gone is passed over:
 *  `called` says what a step's box is called now. None: another project, or nothing. */
export function viewBefore(steps: readonly Step[], path: string, home: string, called: (step: Step) => string | undefined): { by: number; name?: string } | null {
  for (let by = 1; by <= steps.length; by++) {
    const step = steps[steps.length - by]
    if (step.path === path) continue
    if (step.path !== home && !step.path.startsWith(`${home}/`)) return null
    if (!step.path.startsWith(`${home}/nodes/`)) return { by }
    const name = called(step)
    if (name !== undefined) return { by, name }
  }
  return null
}
