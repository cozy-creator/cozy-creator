import type { ToolField } from "../api/calcifer"
import { optionWord } from "./controls"
import { goneSaid } from "./inferredParams"

/** What to choose in place of a saved choice that `field` no longer has (`goneChoices`): only what there is. */
export function GoneChoice({ field, was, onChoose }: { field: ToolField; was: unknown; onChoose: (option: string) => void }) {
  return (
    <label className="gone-choice canvas-control">
      <span>{goneSaid(field, was)}</span>
      <select className="field canvas-control" aria-label={field.label} value="" onChange={(event) => onChoose(event.target.value)}>
        <option value="" disabled>
          {field.label}…
        </option>
        {field.options?.map((option) => (
          <option key={String(option)} value={String(option)}>
            {optionWord(field, option)}
          </option>
        ))}
      </select>
    </label>
  )
}
