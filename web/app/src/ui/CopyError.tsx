import type { ErrorBody, Reason, Run } from "../api/calcifer"
import { CopyButton } from "./Copyable"

/** An error as plain text to paste: what it said, its code and cause, its run and machine, what to do, and what it said in full (a traceback).
 *  Each part only where it's known; no command (Paul, 11-16). */
export function errorText({
  message,
  code,
  cause,
  run,
  machine,
  remedy,
  detail,
}: {
  message: string
  code?: string
  cause?: string | null
  run?: number | string | null
  machine?: string | null
  remedy?: string | null
  detail?: string | null
}): string {
  const runVal = run !== undefined && run !== null && run !== "" ? run : undefined
  const showCause = cause && cause !== code ? cause : undefined
  return [
    message,
    code && `code: ${code}`,
    showCause && `cause: ${showCause}`,
    runVal !== undefined && `run: ${runVal}${machine ? ` on ${machine}` : ""}`,
    runVal === undefined && machine && `machine: ${machine}`,
    remedy,
    detail,
  ]
    .filter(Boolean)
    .join("\n")
}

/** Structured diagnostic fields Calcifer attaches to run failures in `ErrorBody.metadata`. */
export function bodyDiagnostics(metadata: ErrorBody["metadata"]): { run?: string | number; machine?: string; origin?: string; detail?: string } {
  if (!metadata || typeof metadata !== "object" || Array.isArray(metadata)) return {}
  const record = metadata as Record<string, unknown>
  const run = typeof record.run === "string" || typeof record.run === "number" ? record.run : undefined
  const machine = typeof record.machine === "string" && record.machine ? record.machine : undefined
  const origin = typeof record.origin === "string" && record.origin ? record.origin : undefined
  const detail = typeof record.detail === "string" && record.detail ? record.detail : undefined
  return { run, machine, origin, detail }
}

/** A refusal's or failure's text, from what the API answers. */
export const bodyText = (body: ErrorBody, run?: number | string, machine?: string | null) => {
  const meta = bodyDiagnostics(body.metadata)
  return errorText({
    message: body.message,
    code: body.code,
    cause: body.cause,
    run: run ?? meta.run,
    machine: machine ?? meta.machine,
    remedy: body.remedy,
    detail: meta.detail,
  })
}

/** A run's failure, from its record. */
export const runText = (run: Run, reason: Reason) =>
  errorText({ message: reason.message, code: reason.code, run: run.name || run.number || run.id, machine: run.machine, detail: reason.detail })

/** Copy: the error, whole, on the clipboard as plain text (Paul, 11-12: "so I can post them here to you"), by the usual copy icon. */
export function CopyError({ text, title = "Copy the whole error" }: { text: string; title?: string }) {
  return <CopyButton text={text} title={title} />
}
