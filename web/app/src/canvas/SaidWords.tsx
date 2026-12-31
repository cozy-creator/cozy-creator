import { useCanvasStore } from "./context"
import { mentionRoleOf } from "./ranges"
import { chipWords, withMentions } from "./text"

/** Words as somebody typed them, only to read: each mention marked as where they're written. */
export function SaidWords({ name, words }: { name: string; words: string }) {
  const store = useCanvasStore()
  return withMentions(words).map((part, i) => {
    if (!part.mention) return part.text
    const mention = part.text.slice(1, -1)
    const role = mentionRoleOf(mention)
    const cls = role.kind === "edit" ? "chip edit" : role.kind === "slot" ? "chip slot" : "chip"
    return (
      <span key={i} className={cls} {...(role.kind === "slot" ? { "data-slot": role.key } : {})}>
        {chipWords(mention, store.toolFieldsOf(name))}
      </span>
    )
  })
}
