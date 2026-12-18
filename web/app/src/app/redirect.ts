import type { createBrowserRouter } from "react-router-dom"

type Router = ReturnType<typeof createBrowserRouter>
type LocationLike = { pathname: string; search: string; hash: string }

const MAX_REDIRECT_CHAIN = 10

/**
 * Allows a chain of distinct programmatic `replace` redirects (e.g. project code canonicalization
 * followed by a named-run redirect), while blocking cycles or runaway chains without user input.
 * A push navigation or trusted user event resets the chain.
 */
const visited = new Set<string>()

for (const type of ["pointerdown", "keydown", "drop", "popstate"]) {
  addEventListener(type, (event) => {
    if (event.isTrusted) visited.clear()
  }, true)
}

function locationKey(loc: LocationLike): string {
  return `${loc.pathname}${loc.search}${loc.hash}`
}

function targetKey(to: unknown, current: LocationLike): string {
  if (typeof to === "string") {
    try {
      const resolved = new URL(to, `${window.location.origin}${current.pathname}`)
      return `${resolved.pathname}${resolved.search}${resolved.hash}`
    } catch {
      return to
    }
  }
  if (to && typeof to === "object") {
    const partial = to as Partial<LocationLike>
    const pathname = partial.pathname ?? current.pathname
    const search = partial.search ?? ""
    const hash = partial.hash ?? ""
    return targetKey(`${pathname}${search}${hash}`, current)
  }
  return String(to)
}

export function guardRedirects(router: Router): Router {
  const go = router.navigate.bind(router) as (to: unknown, options?: { replace?: boolean }) => Promise<void>
  router.navigate = ((to: unknown, options?: { replace?: boolean }) => {
    if (typeof to !== "number") {
      if (!options?.replace) {
        visited.clear()
      } else {
        const current = router.state.location
        const from = locationKey(current)
        const target = targetKey(to, current)
        if (visited.size === 0) visited.add(from)
        if (visited.has(target) || visited.size >= MAX_REDIRECT_CHAIN) {
          console.warn("[redirect] blocked redirect loop or runaway chain:", from, "->", target)
          return Promise.resolve()
        }
        visited.add(target)
      }
    }
    return go(to, options)
  }) as Router["navigate"]
  return router
}
