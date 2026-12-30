import { useQuery } from "@tanstack/react-query"
import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react"
import { useNavigate, useSearchParams } from "react-router-dom"
import { useConnection } from "../../app/Connection"
import { useReloadHold } from "../../app/reload"
import { useProjectId, useTo } from "../../app/Shell"
import { RUNTIME_ENVELOPE_FIELDS, type AskedPrompt, type RunRequest, type Submitted, type Target } from "../../api/calcifer"
import type { TargetInterface, TargetRequest } from "../../types"
import { here } from "../../ui/inPlace"
import { AsWritten, Failure, useRewriterSetting } from "../common"
import { DrawerFrame } from "../Drawer"
import { DropZone, FileRow, useFiles } from "../FileDrop"
import { shown } from "../format"
import { OnMachine } from "../machines/OnMachine"
import { runName } from "../runs/words"
import { hideFiles, revealFiles, typedInput } from "./fields"
import { RunForm, UNREADABLE } from "./RunForm"

/** Local code names a path on this computer: only a terminal can. */
const localCode = (target: string) => /^(\.{0,2}[/\\]|~|[A-Za-z]:[/\\])/.test(target) || /\.py(\/|$)/.test(target)

/** The fields of a run whose prompt was rewritten. */
const typedOf = (asked?: AskedPrompt) => Object.keys(asked?.typed ?? {})

function Picker({ onPick }: { onPick: (target: string) => void }) {
  const { client } = useConnection()
  const [typed, setTyped] = useState("")
  const query = useDeferredValue(typed.trim())
  const { data, error } = useQuery({
    queryKey: ["packages", query, 50],
    queryFn: ({ signal }) => client.packages(query, 50, signal),
    staleTime: 60_000,
  })
  const text = typed.trim()
  return (
    <>
      <form
        className="row"
        onSubmit={(event) => {
          event.preventDefault()
          if (text) onPick(text)
        }}
      >
        <input className="field" autoFocus spellCheck={false} aria-label="Package or function" placeholder="package, or package/function" value={typed} onChange={(event) => setTyped(event.target.value)} />
        <button type="submit" className="tb" disabled={!text}>
          Open
        </button>
      </form>
      <Failure error={error} lead="Couldn't search packages" />
      <ul className="rows choose">
        {data?.packages.map((found) => (
          <li key={found.package}>
            <button type="button" onClick={() => onPick(found.package)}>
              <span className="nm">{shown(found.package)}</span>
              <small>{found.latest_release}</small>
            </button>
          </li>
        ))}
      </ul>
    </>
  )
}

/** Run any function: a form from its interface, or YAML text. `asked`: how the run it's copied from had its prompt. */
function Asking({ target, resolved, id, startInput, asked }: { target: string; resolved: Target; id: string; startInput?: Record<string, unknown>; asked?: AskedPrompt }) {
  const { client } = useConnection()
  const navigate = useNavigate()
  const to = useTo()
  const files = useFiles([], id)
  const iface = resolved.interface as TargetInterface
  const entry = (iface.functions ?? iface.entrypoints)?.find((candidate) => candidate.name === resolved.function)
  const request = resolved.request as TargetRequest | null | undefined
  const fields = useMemo(() => request?.fields ?? [], [request])
  const declared = useMemo(() => new Set(fields.map((field) => field.name)), [fields])
  const [values, setValues] = useState<Record<string, unknown>>(startInput ?? {})
  const [mode, setMode] = useState<"form" | "text">("form")
  const labels = useRef(new Map<string, string>())
  const [text, setText] = useState("")
  const [modelTerms, setModelTerms] = useState<Record<string, string>>({})
  const [loras, setLoras] = useState("")
  const [lane, setLane] = useState("")
  const wasPlain = asked?.rewriter === "off"
  const [plain, setPlain] = useState(wasPlain)
  // One the run named itself: it rewrites with Settings off too, and for a package that has no prompt guide.
  const own = wasPlain ? undefined : asked?.rewriter
  const rewritable = resolved.rewrites || typedOf(asked).length > 0
  const settingsOff = useRewriterSetting() === "off" && rewritable && !own
  const rewriter = plain || settingsOff ? "off" : own
  const [switchNote, setSwitchNote] = useState("")
  const initialValues = useMemo(() => JSON.stringify(startInput ?? {}), [startInput])
  const hasUnsentInput =
    files.moving ||
    files.files.length > 0 ||
    text.trim() !== "" ||
    JSON.stringify(values) !== initialValues ||
    Object.values(modelTerms).some((v) => v.trim() !== "") ||
    loras.trim() !== "" ||
    lane.trim() !== "" ||
    plain !== wasPlain
  useReloadHold(hasUnsentInput)

  // What Run again brought that this release refuses: the person leaves it out. `models` is what it chose, which `input` takes.
  const extra = request?.open ? [] : Object.keys(values).filter((name) => !declared.has(name) && name !== "models" && !RUNTIME_ENVELOPE_FIELDS.includes(name))
  const unreadable = Object.values(values).includes(UNREADABLE)

  const toText = () => {
    setText(hideFiles(JSON.stringify(values, null, 2), labels.current))
    setSwitchNote("")
    setMode("text")
  }
  const toForm = () => {
    try {
      setValues(JSON.parse(revealFiles(text, labels.current) || "{}"))
      setSwitchNote("")
      setMode("form")
    } catch {
      setSwitchNote("Only JSON can go back to the form. Your text stays as it is, and runs as written.")
    }
  }

  const body = useMemo((): RunRequest => {
    const terms = Object.entries(modelTerms)
      .filter(([, ref]) => ref.trim())
      .map(([slot, ref]) => `model.${slot}=${ref.trim()}`)
    const loraList = loras
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean)
    return {
      target,
      project: id,
      ...(mode === "form" ? { input: values } : { input_text: revealFiles(text, labels.current) }),
      ...(terms.length ? { terms } : {}),
      ...(loraList.length ? { loras: loraList } : {}),
      ...(lane.trim() ? { lane: lane.trim() } : {}),
      ...(rewriter ? { rewriter } : {}),
    }
  }, [target, id, mode, values, text, modelTerms, loras, lane, rewriter])

  const done = ({ run, notes, replay }: Submitted) => {
    // One note for one run, whatever it has to say.
    const lines = [replay ? `You already started this: run ${runName(run)}.` : "", ...(notes ?? []).map((note) => note.message)].filter(Boolean)
    if (lines.length) here(lines.join(" "))
    navigate(to(`runs/${run.number}`))
  }

  // In text, a dropped file is named by its label, as a field's value.
  const dropInText = (chosen: File[]) => {
    files.add(chosen, (sent) => {
      if (!sent.digest) return
      const label = hideFiles(sent.digest, labels.current)
      setText((now) => (now.includes(label) ? now : `${now}${now && !now.endsWith("\n") ? "\n" : ""}${sent.name.replace(/\W+/g, "_")}: ${label}\n`))
    })
  }

  return (
    <>
      {resolved.summary && <p className="muted">{resolved.summary}</p>}
      {(entry?.description ?? entry?.summary) && <p className="muted">{entry?.description ?? entry?.summary}</p>}
      <p className="muted">
        {resolved.release_from === "source" ? `Running from source: ${resolved.release}` : `Release ${resolved.release} (${resolved.release_from})`}
      </p>
      <div className="row tabs">
        <button type="button" className={`tab ${mode === "form" ? "on" : ""}`} onClick={() => mode !== "form" && toForm()}>
          Form
        </button>
        <button type="button" className={`tab ${mode === "text" ? "on" : ""}`} onClick={() => mode !== "text" && toText()}>
          YAML
        </button>
      </div>
      {switchNote && <p className="warn">{switchNote}</p>}
      {mode === "form" && (
        <>
          <RunForm fields={fields} values={values} files={files} onChange={(name, value) => setValues((now) => {
            const next = { ...now }
            if (value === undefined) delete next[name]
            else next[name] = value
            return next
          })} />
          {extra.length > 0 && (
            <div className="row center">
              <p className="warn">This release doesn't take {extra.join(", ")}, so it refuses the run.</p>
              <button type="button" className="tb" onClick={() => setValues((now) => Object.fromEntries(Object.entries(now).filter(([name]) => !extra.includes(name))))}>
                Leave out
              </button>
            </div>
          )}
          {unreadable && <p className="warn">A field above isn't valid yet, so this can't run.</p>}
        </>
      )}
      {mode === "text" && (
        <>
          <textarea
            className="field area code"
            spellCheck={false}
            rows={14}
            aria-label="Input as YAML"
            placeholder={"prompt: a lighthouse at dusk\nseed: 7"}
            value={text}
            onChange={(event) => setText(event.target.value)}
          />
          <DropZone multiple onFiles={dropInText}>
            Drop files here, or choose them. Each one goes into the text under its label.
          </DropZone>
          {files.files
            .filter((file) => file.digest && labels.current.has(file.digest))
            .map((file) => (
              <FileRow key={file.id} file={file} label={labels.current.get(file.digest!)} onRemove={() => files.remove(file.id)} />
            ))}
          {files.files
            .filter((file) => !file.digest)
            .map((file) => (
              <FileRow key={file.id} file={file} onRemove={() => files.remove(file.id)} />
            ))}
          {[...labels.current]
            .filter(([digest]) => !files.files.some((file) => file.digest === digest))
            .map(([digest, label]) => (
              <p className="muted" key={digest}>
                <code>{label}</code> is a file from the earlier run.
              </p>
            ))}
        </>
      )}
      {rewritable && <AsWritten checked={rewriter === "off"} fixed={settingsOff} onChange={setPlain} />}
      <details className="sect">
        <summary>Models and precision</summary>
        <div className="stack">
          {entry?.models?.map((slot) => {
            const param = slot.slot ?? slot.path?.split(".models.")[1] ?? slot.path ?? ""
            if (!param) return null
            return (
              <label key={slot.path ?? slot.slot ?? param}>
                {param}
                <input
                  className="field"
                  spellCheck={false}
                  placeholder={slot.default ? shown(slot.default) : "The function's default"}
                  value={modelTerms[param] ?? ""}
                  onChange={(event) => setModelTerms((now) => ({ ...now, [param]: event.target.value }))}
                />
              </label>
            )
          })}
          <label>
            LoRAs
            <textarea className="field area" rows={2} spellCheck={false} placeholder="[slot=]org/lora[,strength], one per line" value={loras} onChange={(event) => setLoras(event.target.value)} />
          </label>
          <label>
            Precision
            <input className="field" spellCheck={false} placeholder="Best for the machine (the Hub picks)" value={lane} onChange={(event) => setLane(event.target.value)} />
          </label>
        </div>
      </details>
      {resolved.contract && (
        <details className="sect">
          <summary>Contract</summary>
          <pre className="yaml">{resolved.contract}</pre>
        </details>
      )}
      <OnMachine
        body={body}
        label="Run"
        disabled={files.moving || unreadable}
        quote={(ask, key) => client.runQuote(ask, key)}
        ask={(ask, key) => client.submit(id, ask, key)}
        onDone={done}
      />
      {files.moving && <p className="muted">Waiting for the files to upload…</p>}
    </>
  )
}

/** A function, from a package, a typed name, Installations, or a run being run again. */
export function NewRun() {
  const { client } = useConnection()
  const id = useProjectId()!
  const to = useTo()
  const [params] = useSearchParams()
  const again = params.get("again")
  const [picked, setPicked] = useState<string | null>(params.get("target"))

  const { data: asked, error: askedError } = useQuery({
    queryKey: ["project-run", id, Number(again), "full", "again"],
    queryFn: ({ signal }) => client.runFull({ project: id, run: Number(again) }, signal),
    enabled: Boolean(id && again),
  })
  const askedTarget = asked?.request?.target
  useEffect(() => {
    if (askedTarget) setPicked(askedTarget)
  }, [askedTarget])

  const local = picked ? localCode(picked) : false
  const { data: resolved, error } = useQuery({
    queryKey: ["target", picked],
    queryFn: ({ signal }) => client.target(picked!, signal),
    enabled: Boolean(picked) && !local,
    staleTime: 60_000,
  })

  // A package of one function is that function.
  const only = resolved && !resolved.function && resolved.functions?.length === 1 ? resolved.functions[0].function : null
  useEffect(() => {
    if (only && resolved) setPicked(`${resolved.package}/${only}`)
  }, [only, resolved])

  const startInput = useMemo(() => {
    if (!asked?.request) return undefined
    return Object.fromEntries(Object.entries(typedInput(asked.request)).filter(([name, value]) => !(name === "seed" && value === undefined)))
  }, [asked])

  const title = picked ? `Run ${shown(picked)}` : "New run"
  return (
    <DrawerFrame title={title} back={picked && !again ? undefined : to("runs")}>
      {picked && !again && (
        <button type="button" className="more topback" onClick={() => setPicked(null)}>
          ← Pick another function
        </button>
      )}
      <Failure error={askedError} lead={`Couldn't load run ${again}`} />
      {again && asked && !asked.request && <p className="warn">Cozy has no record of what run {again} was asked to do.</p>}
      {again && asked?.request && <p className="muted">Copied from run {again}: its input, models and LoRAs. Its precision, GPUs and attention kernel aren't copied.</p>}
      {again && typedOf(asked?.request?.prompt).length > 0 && <p className="muted">The prompt is as it was before its rewrite.</p>}
      {!picked && !again && <Picker onPick={setPicked} />}
      {local && picked && (
        <p className="muted">{picked} is a path on this computer, so it can only run from a terminal.</p>
      )}
      <Failure error={error} lead={`Couldn't load ${picked}`} />
      {resolved && !resolved.function && (resolved.functions?.length ?? 0) > 1 && (
        <ul className="rows choose">
          {resolved.functions?.map((choice) => (
            <li key={choice.function}>
              <button type="button" onClick={() => setPicked(`${resolved.package}/${choice.function}`)}>
                <span className="nm">{choice.function}</span>
                <small>{choice.description}</small>
              </button>
            </li>
          ))}
        </ul>
      )}
      {resolved?.function && picked && (!again || asked) && (
        <Asking key={`${picked}:${again ?? ""}`} target={picked} resolved={resolved} id={id} startInput={startInput} asked={asked?.request?.prompt} />
      )}
    </DrawerFrame>
  )
}
