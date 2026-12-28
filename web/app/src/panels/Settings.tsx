import { useQuery, useQueryClient } from "@tanstack/react-query"
import type { Appearance, Settings as SettingsDocument } from "../api/calcifer"
import { appearanceQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { say } from "../ui/notes"
import { ShowNsfw, useShowNsfw } from "../ui/Tags"
import { THEMES, type Theme, optionOf, themeOf } from "../ui/theme"
import { DrawerFrame } from "./Drawer"
import { Failure, Section, useAsk } from "./common"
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

/** This computer's settings for every page (cl-1097): appearance, content filtering, and run reports. */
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
      say("Couldn't save how the page looks", error)
    })
  }
  const changeSettings = (next: SettingsDocument) => {
    const before = settings
    queries.setQueryData(["settings"], next)
    void ask.run(async () => {
      try {
        queries.setQueryData(["settings"], await client.changeSettings(next))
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
        <p className="muted">Applies to every model and LoRA list in Cozy.</p>
        {!client.transport.channel && (
          <>
            <div className="row choices" role="radiogroup" aria-label="Prompt enhancement">
              <span className="choices-label">Prompt enhancement</span>
              {(
                [
                  ["qwen4", "Qwen-4 (Default)", "Enhance prompts with Qwen-4 using each model's prompting guide"],
                  ["official", "Official", "Use each model's official pipeline-specific enhancer (falls back to Qwen-4 when unsupported)"],
                  ["off", "Off", "Send prompts verbatim without enhancement"],
                ] as const
              ).map(([mode, label, title]) => {
                const active = (settings?.prompt_enhancer || "qwen4") === mode
                return (
                  <button
                    key={mode}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    disabled={!settings}
                    title={title}
                    className={`tab ${active ? "on" : ""}`}
                    onClick={() => settings && !active && changeSettings({ ...settings, prompt_enhancer: mode })}
                  >
                    {label}
                  </button>
                )
              })}
            </div>
            <p className="muted">Enhances prompts with Qwen-4 using each model&apos;s prompting guide, the model&apos;s official pipeline-specific enhancer (falls back to Qwen-4 when unsupported), or turns enhancement off to send raw prompts.</p>
            <label className="row center">
              <input
                type="checkbox"
                checked={settings?.send_run_reports ?? false}
                disabled={!settings}
                onChange={(event) => settings && changeSettings({ ...settings, send_run_reports: event.target.checked })}
              />
              Send run reports
            </label>
            <p className="muted">After a run of one of Cozy&apos;s own tools, tells the Hub which tool and public models ran, the size, times and error codes, and the Cozy version, GPU, memory and system it ran on. Reports carry a random number that stays the same until you turn this off, and the Hub sees your IP address, as with any request. Prompts, pictures, names you gave, your account and anything of an encrypted project are never in them.</p>
            <Failure error={ask.error} lead="Couldn't save the setting" />
          </>
        )}
      </Section>
    </DrawerFrame>
  )
}
