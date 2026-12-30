import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useDeferredValue, useMemo, useState } from "react"
import { useSearchParams } from "react-router-dom"
import type { BrowsedPackage, InstalledPackage } from "../../api/calcifer"
import { installedPackagesQuery, moreModelsQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { here } from "../../ui/inPlace"
import { useSignal } from "../../ui/signal"
import { Confirm, Failure, Section, useAsk, useDevMode } from "../common"
import { shown } from "../format"
import { LibraryFrame, SeesPublic } from "./Library"
import { ended, follow, updating as cozyUpdating, updatingWords } from "./updating"
import { useOffsetList } from "./usePagedList"

const BROWSE_PAGE = 50

type PackagesTab = "installed" | "browse"

/** What it's called and does; its package, version and functions only for who makes packages. */
function InstalledWords({ pkg, dev }: { pkg: InstalledPackage; dev: boolean }) {
  return (
    <div>
      <div>
        <span className="nm">{pkg.title}</span>
        {dev && <small className="muted"> {[pkg.name, `v${pkg.version}`, pkg.runtime, pkg.sha256?.slice(0, 12)].filter(Boolean).join(" · ")}</small>}
      </div>
      {pkg.summary && <small>{pkg.summary}</small>}
      {dev && pkg.tools.length > 0 && <small className="muted">Functions: {pkg.tools.join(", ")}</small>}
    </div>
  )
}

function InstalledTab() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const ask = useAsk()
  const dev = useDevMode()
  const [typed, setTyped] = useState("")
  const q = useDeferredValue(typed.trim().toLowerCase())
  const { data, error } = useQuery(installedPackagesQuery(client))

  const refresh = () => {
    void queries.invalidateQueries({ queryKey: ["installed-packages"] })
    void queries.invalidateQueries({ queryKey: ["tools"] })
    void queries.invalidateQueries({ queryKey: ["tools-browse"] })
  }

  const filtered = useMemo(() => {
    const all = data?.packages ?? []
    if (!q) return all
    return all.filter((pkg) =>
      `${pkg.name} ${pkg.title} ${pkg.summary} ${pkg.tools.join(" ")}`.toLowerCase().includes(q),
    )
  }, [data, q])

  const wasmPackages = filtered.filter((pkg) => pkg.source === "wasm")
  const builtinPackages = filtered.filter((pkg) => pkg.source === "builtin")

  const uninstall = (pkg: InstalledPackage) =>
    void ask.run(async () => {
      await client.uninstallPackage(pkg.package)
      refresh()
    })

  return (
    <>
      <input
        className="field wide"
        aria-label="Search installed models"
        placeholder="Search installed models"
        spellCheck={false}
        value={typed}
        onChange={(event) => setTyped(event.target.value)}
      />
      <Failure error={error} lead="Couldn't load installed models" />
      <Failure error={ask.error} lead="Couldn't uninstall it" />
      {wasmPackages.length > 0 && (
        <Section title="Installed by you">
          <ul className="rows">
            {wasmPackages.map((pkg) => (
              <li className="toolrow" key={pkg.package}>
                <InstalledWords pkg={pkg} dev={dev} />
                <Confirm
                  label="Uninstall"
                  disabled={ask.busy}
                  says={`Uninstall ${pkg.title} from this computer? Boxes can't use it until you install it again.`}
                  yes="Uninstall"
                  onYes={() => uninstall(pkg)}
                />
              </li>
            ))}
          </ul>
        </Section>
      )}
      {builtinPackages.length > 0 && (
        <Section title="Come with Cozy">
          <ul className="rows">
            {builtinPackages.map((pkg) => (
              <li className="toolrow" key={pkg.package}>
                <InstalledWords pkg={pkg} dev={dev} />
              </li>
            ))}
          </ul>
        </Section>
      )}
      {data && !filtered.length && <p className="muted">No installed model matches “{typed.trim()}”.</p>}
    </>
  )
}

function BrowseInstallTab() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const ask = useAsk()
  const dev = useDevMode()
  const [typed, setTyped] = useState("")
  const q = useDeferredValue(typed.trim())
  const [localPackage, setLocalPackage] = useState("")
  const [localWasmPath, setLocalWasmPath] = useState("")
  const [localInterfacePath, setLocalInterfacePath] = useState("")
  const [localVersion, setLocalVersion] = useState("")
  const { items: browsed, loaded, updating, error, remaining, hasMore, loadingMore, loadMore } = useOffsetList({
    queryKey: ["tools-browse", q],
    pageSize: BROWSE_PAGE,
    fetchPage: (offset, signal) => client.browseTools(q, BROWSE_PAGE, signal, offset),
    itemsOf: (page) => page.packages,
    remainingOf: (page) => page.older,
    keyOf: (pkg) => pkg.package,
    fixedStep: true,
  })

  const refresh = () => {
    void queries.invalidateQueries({ queryKey: ["installed-packages"] })
    void queries.invalidateQueries({ queryKey: ["tools"] })
    void queries.invalidateQueries({ queryKey: ["tools-browse"] })
  }

  // Filter out legacy non-WASM Python packages: only `.wasm` packages are installable.
  const wasmCatalog = useMemo(
    () => browsed.filter((pkg) => pkg.wasm),
    [browsed],
  )

  const waits = useSignal(cozyUpdating)
  const ends = useSignal(ended)
  const installHub = (pkg: BrowsedPackage) =>
    void ask.run(async () => {
      // The newest that this Cozy meets, which may not be the newest there is.
      const installed = await client.installPackage({ package: pkg.package })
      if ("run" in installed) return follow({ package: pkg.package, cozy: installed.cozy, run: installed.run.id })
      if (installed.note) here(`Installed ${installed.version}: ${installed.note}.`)
      refresh()
    })

  const installLocal = (event: React.FormEvent) => {
    event.preventDefault()
    const pkgName = localPackage.trim()
    const wasmPath = localWasmPath.trim()
    if (!pkgName || !wasmPath) return
    void ask.run(async () => {
      await client.installPackage({
        package: pkgName,
        path: wasmPath,
        ...(localInterfacePath.trim() ? { interface_path: localInterfacePath.trim() } : {}),
        ...(localVersion.trim() ? { version: localVersion.trim() } : {}),
      })
      setLocalPackage("")
      setLocalWasmPath("")
      setLocalInterfacePath("")
      setLocalVersion("")
      refresh()
    })
  }

  return (
    <>
      <input
        className="field wide"
        aria-label="Search models to install"
        placeholder="Search models to install"
        spellCheck={false}
        value={typed}
        onChange={(event) => setTyped(event.target.value)}
      />
      <SeesPublic />
      <Failure error={error} lead="Couldn't load the models to install" />
      <Failure error={ask.error} lead="Couldn't install it" />

      {!loaded && !error && <p className="muted">Loading…</p>}
      {wasmCatalog.length > 0 ? (
        <ul className={updating ? "rows is-updating" : "rows"}>
          {wasmCatalog.map((found) => {
            const waiting = waits.find((one) => one.package === found.package)
            const needs = found.needs_cozy && `Needs ${found.needs_cozy}.${found.updates_cozy ? " Installing it updates Cozy first." : ""}`
            return (
            <li className="toolrow" key={found.package}>
              <div>
                <div>
                  <span className="nm">{shown(found.package)}</span>
                  {dev && found.release && <small className="muted"> v{found.release}</small>}
                </div>
                {found.summary && <small>{found.summary}</small>}
                {dev && found.tools.length > 0 && (
                  <small className="muted">Functions: {found.tools.join(", ")}</small>
                )}
                <small className="state" role="status">
                  {waiting ? updatingWords(waiting) : ends[found.package] || needs}
                </small>
              </div>
              {found.builtin || found.installed ? (
                <span className="pill">Installed</span>
              ) : (
                <button
                  type="button"
                  className="tb"
                  disabled={ask.busy || Boolean(waiting)}
                  onClick={() => installHub(found)}
                >
                  Install
                </button>
              )}
            </li>
            )
          })}
        </ul>
      ) : (
        loaded && !updating && !hasMore && (
          <p className="muted">
            {q ? `No model to install matches “${q}”.` : "There are no more models to install right now."}
          </p>
        )
      )}
      {hasMore && (
        <button
          type="button"
          className="tb"
          disabled={loadingMore}
          onClick={loadMore}
        >
          {loadingMore ? "Loading…" : `Show ${remaining} more`}
        </button>
      )}

      {dev && (
        <Section title="Install local .wasm package">
          <form className="stack" onSubmit={installLocal}>
            <input
              className="field wide"
              aria-label="Package name"
              placeholder="Package name (e.g. acme/my-tool)"
              spellCheck={false}
              value={localPackage}
              onChange={(event) => setLocalPackage(event.target.value)}
            />
            <input
              className="field wide"
              aria-label="Path to .wasm module"
              placeholder="Path to module.wasm"
              spellCheck={false}
              value={localWasmPath}
              onChange={(event) => setLocalWasmPath(event.target.value)}
            />
            <input
              className="field wide"
              aria-label="Path to package interface JSON (optional)"
              placeholder="Path to interface.json (optional if next to module.wasm)"
              spellCheck={false}
              value={localInterfacePath}
              onChange={(event) => setLocalInterfacePath(event.target.value)}
            />
            <div className="row center">
              <input
                className="field"
                aria-label="Version (optional)"
                placeholder="Version (default 0.1.0)"
                spellCheck={false}
                value={localVersion}
                onChange={(event) => setLocalVersion(event.target.value)}
              />
              <button
                type="submit"
                className="tb"
                disabled={ask.busy || !localPackage.trim() || !localWasmPath.trim()}
              >
                Install .wasm
              </button>
            </div>
          </form>
        </Section>
      )}
    </>
  )
}

export function Packages() {
  const { client } = useConnection()
  // A package of one's own is installed there too.
  const dev = useDevMode()
  const { data: more } = useQuery(moreModelsQuery(client))
  const [params, setParams] = useSearchParams()
  const tab: PackagesTab = params.get("tab") === "browse" ? "browse" : "installed"
  const selectTab = (next: PackagesTab) => {
    const updated = new URLSearchParams(params)
    if (next === "installed") updated.delete("tab")
    else updated.set("tab", next)
    setParams(updated, { replace: true })
  }

  return (
    <LibraryFrame on="packages">
      <div className="row tabs" role="tablist" aria-label="Package views">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "installed"}
          className={`tab ${tab === "installed" ? "on" : ""}`}
          onClick={() => selectTab("installed")}
        >
          Installed
        </button>
        {(more || dev || tab === "browse") && (
          <button
            type="button"
            role="tab"
            aria-selected={tab === "browse"}
            className={`tab ${tab === "browse" ? "on" : ""}`}
            onClick={() => selectTab("browse")}
          >
            More models
          </button>
        )}
      </div>
      {tab === "installed" ? <InstalledTab /> : <BrowseInstallTab />}
    </LibraryFrame>
  )
}
