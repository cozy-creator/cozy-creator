import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useDeferredValue, useMemo, useRef, useState } from "react"
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom"
import type { BrowsedPackage, InstalledPackage } from "../../api/calcifer"
import { installedPackagesQuery, machinesQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useProjectId, useTo } from "../../app/Shell"
import { say } from "../../ui/notes"
import { useSignal } from "../../ui/signal"
import { Confirm, Failure, Section, useAsk, useDevMode, useSignedIn } from "../common"
import { shown, stamp } from "../format"
import { OnMachine } from "../machines/OnMachine"
import { LibraryFrame } from "./Library"
import { ended, follow, updating as cozyUpdating, updatingWords } from "./updating"
import { useOffsetList } from "./usePagedList"

const BROWSE_PAGE = 50

type PackagesTab = "installed" | "browse"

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
      say(`Uninstalled ${pkg.name}.`)
      refresh()
    })

  return (
    <>
      <input
        className="field wide"
        aria-label={dev ? "Filter installed packages" : "Filter installed tools"}
        placeholder={dev ? "Filter installed packages" : "Filter installed tools"}
        spellCheck={false}
        value={typed}
        onChange={(event) => setTyped(event.target.value)}
      />
      <Failure error={error} lead="Couldn't load installed packages" />
      <Failure error={ask.error} lead="Couldn't uninstall package" />

      <Section title={dev ? `Installed .wasm packages (${wasmPackages.length})` : `Installed tools (${wasmPackages.length})`}>
        {wasmPackages.length > 0 ? (
          <ul className="rows">
            {wasmPackages.map((pkg) => (
              <li className="toolrow" key={pkg.package}>
                <div>
                  <span className="nm">{pkg.title}</span>{" "}
                  <small className="muted">
                    {pkg.name} · v{pkg.version}
                    {pkg.sha256 ? ` · ${pkg.sha256.slice(0, 12)}` : ""}
                  </small>
                  {pkg.summary && <small>{pkg.summary}</small>}
                  {pkg.tools.length > 0 && <small className="muted">Tools: {pkg.tools.join(", ")}</small>}
                </div>
                <Confirm
                  label="Uninstall"
                  disabled={ask.busy}
                  says={`Uninstall ${pkg.name} from this computer? Its tools will be removed from the tool menu.`}
                  yes="Uninstall"
                  onYes={() => uninstall(pkg)}
                />
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">
            {q
              ? dev
                ? `No installed .wasm packages match “${typed.trim()}”.`
                : `No installed tools match “${typed.trim()}”.`
              : dev
                ? "No custom .wasm packages installed yet. Use More models to add packages from TensorHub or a local .wasm file."
                : "No extra models installed yet. Open More models to browse and install them."}
          </p>
        )}
      </Section>

      <Section title={dev ? `Built-in packages (${builtinPackages.length})` : `Built-in tools (${builtinPackages.length})`}>
        {builtinPackages.length > 0 ? (
          <ul className="rows">
            {builtinPackages.map((pkg) => (
              <li className="toolrow" key={pkg.package}>
                <div>
                  <span className="nm">{pkg.title}</span>{" "}
                  <small className="muted">
                    {pkg.name} · v{pkg.version}
                    {pkg.runtime ? ` · ${pkg.runtime}` : ""}
                  </small>
                  {pkg.summary && <small>{pkg.summary}</small>}
                </div>
                <span className="pill">Built-in</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">No built-in {dev ? "packages" : "tools"} match “{typed.trim()}”.</p>
        )}
      </Section>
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
      say(`Installed ${shown(pkg.package)}${installed.note ? ` ${installed.version}: ${installed.note}` : ""}.`)
      refresh()
    })

  const installLocal = (event: React.FormEvent) => {
    event.preventDefault()
    const pkgName = localPackage.trim()
    const wasmPath = localWasmPath.trim()
    if (!pkgName || !wasmPath) return
    void ask.run(async () => {
      const installed = await client.installPackage({
        package: pkgName,
        path: wasmPath,
        ...(localInterfacePath.trim() ? { interface_path: localInterfacePath.trim() } : {}),
        ...(localVersion.trim() ? { version: localVersion.trim() } : {}),
      })
      if ("name" in installed) say(`Installed ${installed.name}.`)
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
        aria-label={dev ? "Search TensorHub .wasm packages" : "Search tools"}
        placeholder={dev ? "Search TensorHub .wasm packages" : "Search tools"}
        spellCheck={false}
        value={typed}
        onChange={(event) => setTyped(event.target.value)}
      />
      <Failure error={error} lead={dev ? "Couldn't browse TensorHub packages" : "Couldn't load available tools"} />
      <Failure error={ask.error} lead={dev ? "Couldn't install package" : "Couldn't install tool"} />

      <Section title={dev ? "TensorHub .wasm packages" : "Available tools"}>
        {wasmCatalog.length > 0 ? (
          <ul className={updating ? "rows is-updating" : "rows"}>
            {wasmCatalog.map((found) => {
              const waiting = waits.find((one) => one.package === found.package)
              const needs = found.needs_cozy && `Needs ${found.needs_cozy}.${found.updates_cozy ? " Installing it updates Cozy first." : ""}`
              return (
              <li className="toolrow" key={found.package}>
                <div>
                  <span className="nm">{shown(found.package)}</span>{" "}
                  {found.release && <small className="muted">v{found.release}</small>}
                  {found.summary && <small>{found.summary}</small>}
                  {found.tools.length > 0 && (
                    <small className="muted">Tools: {found.tools.join(", ")}</small>
                  )}
                  <small className="state" role="status">
                    {waiting ? updatingWords(waiting) : ends[found.package] || needs}
                  </small>
                </div>
                {found.builtin ? (
                  <span className="pill">Built-in</span>
                ) : found.installed ? (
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
          loaded && !updating && (
            <p className="muted">
              {q
                ? dev
                  ? `No .wasm packages on TensorHub match “${q}”.`
                  : `No tools match “${q}”.`
                : dev
                  ? "No .wasm packages published on TensorHub yet. Legacy Python packages are hidden; you can install a local .wasm package below."
                  : "No additional tools are available to install right now."}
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
      </Section>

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
        <button
          type="button"
          role="tab"
          aria-selected={tab === "browse"}
          className={`tab ${tab === "browse" ? "on" : ""}`}
          onClick={() => selectTab("browse")}
        >
          More models
        </button>
      </div>
      {tab === "installed" ? <InstalledTab /> : <BrowseInstallTab />}
    </LibraryFrame>
  )
}

function Remove({ name, onHub }: { name: string; onHub: boolean }) {
  const { client } = useConnection()
  const navigate = useNavigate()
  const to = useTo()
  const ask = useAsk()
  const { data: list } = useQuery(machinesQuery(client))
  const machines = list?.machines.filter((machine) => machine.state !== "ended" && machine.state !== "ending") ?? []
  const [chosen, setChosen] = useState("")
  const on = chosen || machines[0]?.name || ""
  const asked = useRef<{ on: string; key: string } | null>(null)
  if (!machines.length) return null
  const remove = () => {
    if (asked.current?.on !== on) asked.current = { on, key: `remove-${crypto.randomUUID()}` }
    const { key } = asked.current
    void ask.run(async () => {
      const { run } = await client.job("cozy/package_remove", { packages: [name], on: [on] }, key)
      asked.current = null
      navigate(to(`machines/${run.machine ?? on}`))
    })
  }
  return (
    <div className="row center">
      <label className="check">
        From
        <select className="field" aria-label="Machine to remove it from" value={on} onChange={(event) => setChosen(event.target.value)}>
          {machines.map((machine) => (
            <option key={machine.name} value={machine.name}>
              {machine.name}
            </option>
          ))}
        </select>
      </label>
      {onHub ? (
        <button
          type="button"
          className="tb danger"
          disabled={ask.busy || !on}
          title={`Removes every release of ${shown(name)} from ${on}, with its environment. The Hub and other machines keep it, and using it on ${on} installs it again.`}
          onClick={remove}
        >
          Remove
        </button>
      ) : (
        <Confirm
          label="Remove"
          disabled={ask.busy || !on}
          says={`Remove every release of ${shown(name)} from ${on}, with its environment? The Hub hasn't shown it, so this may be the last copy.`}
          yes="Remove"
          onYes={remove}
        />
      )}
      <Failure error={ask.error} lead="Couldn't remove the package" />
    </div>
  )
}

export function PackageDrawer() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const navigate = useNavigate()
  const to = useTo()
  const id = useProjectId()
  const signedIn = useSignedIn()
  const name = useParams().name ?? ""
  const { data, error } = useQuery({ queryKey: ["package", name], queryFn: ({ signal }) => client.package(name, signal) })
  const { data: target } = useQuery({ queryKey: ["target", name], queryFn: ({ signal }) => client.target(name, signal), staleTime: 60_000 })
  const [release, setRelease] = useState("")
  const ask = useAsk()

  const again = () => queries.invalidateQueries({ queryKey: ["package", name] })
  const yank = (version: string, yanked: boolean) =>
    void ask.run(async () => {
      await (yanked ? client.unyank(name, version) : client.yank(name, version))
      await again()
    })

  return (
    <LibraryFrame on="packages" title={shown(name)} back={to("packages")}>
      <Failure error={error} lead={`Couldn't load ${shown(name)}`} />
      <Failure error={ask.error} />
      {target?.summary && <p>{target.summary}</p>}
      {Boolean(target?.functions?.length) && (
        <Section title="Functions">
          <ul className="rows choose">
            {target?.functions?.map((choice) => {
              const runnable = id ? `${to("new")}?target=${encodeURIComponent(`${name}/${choice.function}`)}` : null
              return (
                <li className="heldrow" key={choice.function}>
                  <span className="nm">{choice.function}</span>
                  <small>{choice.description}</small>
                  {runnable && (
                    <Link className="more" to={runnable}>
                      Run
                    </Link>
                  )}
                </li>
              )
            })}
          </ul>
        </Section>
      )}
      <Section title="Install">
        <OnMachine
          body={{ package: name, ...(release ? { release } : {}) }}
          label="Install"
          quote={(body) => client.jobQuote("cozy/package_install", body)}
          ask={(body, key) => client.job("cozy/package_install", body, key)}
          onDone={({ run }) => navigate(to(run.project_id ? `runs/${run.number}` : `machines/${run.machine ?? "local"}`))}
        >
          <select className="field releasepick" aria-label="Release" value={release} onChange={(event) => setRelease(event.target.value)}>
            <option value="">Newest release</option>
            {data?.releases
              .filter((row) => !row.yanked)
              .map((row) => (
                <option key={row.release} value={row.release}>
                  {row.release}
                </option>
              ))}
          </select>
        </OnMachine>
        {/* One of the person's own is known here alone, and was never published. */}
        <Remove name={name} onHub={!error && Boolean(data?.releases.some((row) => row.published))} />
      </Section>
      <Section title="Releases">
        <table className="grid">
          <tbody>
            {data?.releases.map((row) => (
              <tr key={row.release}>
                <td className="nm">{row.release}</td>
                <td>{row.published && stamp(row.published)}</td>
                <td>{row.yanked && <span className="warn">Yanked</span>}</td>
                <td className="end">
                  {signedIn && !row.yanked && (
                    <button
                      type="button"
                      className="tb danger"
                      disabled={ask.busy}
                      title="Machines that have it keep it, and only a request for exactly this version installs it. You can undo this."
                      onClick={() => yank(row.release, false)}
                    >
                      Yank
                    </button>
                  )}
                  {signedIn && row.yanked && (
                    <button type="button" className="tb" disabled={ask.busy} onClick={() => yank(row.release, true)}>
                      Undo yank
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
      {signedIn && data && (
        <Section title="Delete">
          <Confirm
            label={`Delete ${shown(name)}`}
            disabled={ask.busy}
            says={`Delete ${shown(name)} from the Hub, with all ${data.releases.length} of its releases? Anyone can then take its name and versions. This can't be undone. Machines keep the copies they have.`}
            yes="Delete forever"
            onYes={() =>
              void ask.run(async () => {
                await client.deletePackage(name)
                say(`Deleted ${shown(name)}.`)
                void queries.invalidateQueries({ queryKey: ["packages"] })
                navigate(to("packages"))
                queries.removeQueries({ queryKey: ["package", name] })
              })
            }
          />
        </Section>
      )}
    </LibraryFrame>
  )
}
