import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useState } from "react"
import type { Appearance, Settings as SettingsDocument } from "../api/calcifer"
import { appearanceQuery, machinesQuery, toolsQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { here } from "../ui/inPlace"
import { ShowNsfw, useShowNsfw } from "../ui/Tags"
import { THEMES, type Theme, optionOf, themeOf } from "../ui/theme"
import { chatField } from "../canvas/chat"
import { BudgetField } from "../canvas/NoRoom"
import { DrawerFrame } from "./Drawer"
import { Failure, Section, useAsk, useAssistantSetting } from "./common"
import { diskBytes } from "./format"
import "./Settings.css"

/** A theme and its own options, each a row of choices (cl-1097). */
export function AppearanceChoice({ value, onChange, label }: { value: Appearance; onChange: (next: Appearance) => void; label: string }) {
  const now = themeOf(value)
  return (
    <div className="appearance" role="group" aria-label={label}>
      <div className="row choices" role="radiogroup" aria-label="Theme">
        {(Object.keys(THEMES) as Theme[]).map((theme) => (
          <button key={theme} type="button" role="radio" aria-checked={theme === now} className={`tab ${theme === now ? "on" : ""}`}
            onClick={() => theme !== now && onChange({ theme })}>
            {THEMES[theme].label}
          </button>
        ))}
      </div>
      {Object.entries(THEMES[now].options).map(([name, option]) => (
        <div key={name} className="row choices" role="radiogroup" aria-label={option.label}>
          <span className="choices-label">{option.label}</span>
          {option.choices.map(([choice, words]) => {
            const on = optionOf(value, name) === choice
            return (
              <button key={choice} type="button" role="radio" aria-checked={on} className={`tab ${on ? "on" : ""}`}
                onClick={() => !on && onChange({ theme: now, options: { ...value.options, [name]: choice } })}>
                {words}
              </button>
            )
          })}
        </div>
      ))}
    </div>
  )
}

/** Which model the assistant is, in every project: any that holds a conversation. */
function AssistantModel({ settings, onChange }: { settings?: SettingsDocument; onChange: (model: string) => void }) {
  const { client } = useConnection()
  const { data } = useQuery(toolsQuery(client, "", null))
  const models = new Map((data?.tools ?? []).filter(chatField).map((tool) => [tool.id.split("/")[0]!, tool.package_title || tool.label]))
  const now = useAssistantSetting()
  if (!models.size) return null
  return (
    <div className="row choices assistant-model" role="radiogroup" aria-label="Assistant">
      <span className="choices-label">Assistant</span>
      {[...models].map(([model, title]) => (
        <button key={model} type="button" role="radio" aria-checked={model === now} disabled={!settings} className={`tab ${model === now ? "on" : ""}`} onClick={() => model !== now && onChange(model)}>
          {title}
        </button>
      ))}
    </div>
  )
}

const GB = 1e9

/** How much of this computer Cozy's models may take (cl-1762), with what they take now. */
function ModelsBudget({ settings }: { settings?: SettingsDocument }) {
  const { client } = useConnection()
  const queries = useQueryClient()
  const { data } = useQuery(machinesQuery(client))
  const ask = useAsk()
  const [written, setWritten] = useState<string>()
  const status = data?.machines.find((machine) => machine.kind === "local")?.status
  const set = Number(settings?.entries?.find((entry) => entry.key === "machine.models_budget")?.value ?? 0)
  const now = set ? String(set / GB) : ""
  const value = written ?? now
  const gb = Number(value)
  const save = () => {
    void ask.run(async () => {
      queries.setQueryData(["settings"], await client.changeSetting("machine.models_budget", `${gb}GB`))
      setWritten(undefined)
    })
  }
  return (
    <>
      <form
        className="row center"
        onSubmit={(event) => {
          event.preventDefault()
          save()
        }}
      >
        <span>
          Cozy keeps its models on this computer, up to <BudgetField value={value} placeholder="100" onChange={setWritten} />
        </span>
        <button type="submit" className="tb" disabled={!settings || !gb || value === now}>
          Save
        </button>
      </form>
      <p className="muted">
        {status?.disk_total_bytes ? `They take ${diskBytes(status.disk_models_bytes ?? 0)} now, and ${diskBytes(status.disk_free_bytes ?? 0)} is free. ` : ""}
        {!set && "Not set yet: Cozy tells you before the first large download. "}
        {gb > 0 && gb < 100 ? "Running well on your own computer takes about 100 GB. With less, Cozy asks before each download." : "50 GB always stay free. When a new model needs room, the one unused longest goes, but never Qwen4 or MiniMax H3."}
      </p>
      <Failure error={ask.error} lead="Couldn't save the setting" />
    </>
  )
}

/** This computer's settings for every page (cl-1097): appearance, content filtering, and what rewrites prompts. */
export function Settings() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const { data } = useQuery(appearanceQuery(client))
  const [showNsfw, setShowNsfw] = useShowNsfw()
  const ask = useAsk()
  const { data: settings } = useQuery({
    queryKey: ["settings"],
    queryFn: ({ signal }) => client.settings(signal),
    enabled: !client.transport.channel,
  })
  const value = data ?? { theme: "paper" }
  const change = (next: Appearance) => {
    queries.setQueryData(["appearance"], next)
    client.setAppearance(next).catch((error) => {
      void queries.invalidateQueries({ queryKey: ["appearance"] })
      here("Couldn't save how the page looks", error)
    })
  }
  const choose = (field: "prompt_enhancer" | "assistant", choice: string) => {
    const before = settings
    queries.setQueryData(["settings"], { ...settings, [field]: choice })
    void ask.run(async () => {
      try {
        queries.setQueryData(["settings"], await client.changeSetting(`calcifer.${field}`, choice))
        // Whether that one can work here is asked once Calcifer has it.
        if (field === "assistant") void queries.invalidateQueries({ queryKey: ["assistant"] })
      } catch (failure) {
        queries.setQueryData(["settings"], before)
        throw failure
      }
    })
  }
  return (
    <DrawerFrame title="Settings">
      <Section title="Appearance">
        <p className="muted">How the page looks everywhere. A project can have its own in its settings.</p>
        <AppearanceChoice label="Appearance everywhere" value={value} onChange={change} />
      </Section>
      <Section title="Preferences">
        <ShowNsfw shown={showNsfw} onChange={setShowNsfw} />
        {!client.transport.channel && (
          <>
            <AssistantModel settings={settings} onChange={(model) => choose("assistant", model)} />
            <div className="row choices" role="radiogroup" aria-label="Rewrite prompts with">
              <span className="choices-label over">Rewrite prompts with</span>
              {([["qwen4", "Qwen4"], ["official", "The model's own"], ["off", "Don't rewrite"]] as const).map(([mode, label]) => {
                const active = (settings?.prompt_enhancer || "qwen4") === mode
                return (
                  <button key={mode} type="button" role="radio" aria-checked={active} disabled={!settings} className={`tab ${active ? "on" : ""}`}
                    onClick={() => settings && !active && choose("prompt_enhancer", mode)}>
                    {label}
                  </button>
                )
              })}
            </div>
            <p className="muted">Your words are written out the way each model works best with. Qwen4 also does it for a model that has no rewriter of its own.</p>
            <Failure error={ask.error} lead="Couldn't save the setting" />
          </>
        )}
      </Section>
      {!client.transport.channel && (
        <Section title="Models on this computer">
          <ModelsBudget settings={settings} />
        </Section>
      )}
    </DrawerFrame>
  )
}
