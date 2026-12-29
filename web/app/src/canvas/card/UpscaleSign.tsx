import { useCallback, useState } from "react"
import type { VersionPrefix } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { Menu } from "../../ui/Menu"
import { useCanvasStore } from "../context"
import { shortFailureSummary } from "../FailedTakePanel"
import { pickedUpscale, upscaleName } from "../versions"
import "./UpscaleSign.css"

/** On a take with upscales, the size it has: a click lists them, and choosing one shows it and has it stand for the take. One that failed says why there, till the take is upscaled again. A take
 *  without any shows nothing. */
export function UpscaleSign({ name, take }: { name: string; take: VersionPrefix }) {
  const store = useCanvasStore()
  const [at, setAt] = useState<{ x: number; y: number } | null>(null)
  const [more, setMore] = useState<string | null>(null)
  const close = useCallback(() => {
    setAt(null)
    setMore(null)
  }, [])
  const made = take.upscales ?? []
  const coming = take.upscaling ?? []
  const failed = coming.length ? undefined : take.upscale_failed
  if (!made.length && !coming.length && !failed) return null
  const picked = pickedUpscale(take)
  const size = (picked ?? made.at(-1))?.size || (made.length ? "Upscale" : failed ? "Upscale failed" : "Upscaling")
  const pick = (upscale: string | null) => {
    store.pickUpscale(name, take.number, upscale)
    close()
  }
  return (
    <>
      <button
        type="button"
        className={`upscale-sign canvas-control ${picked ? "on" : failed ? "failed" : ""}`}
        aria-haspopup="menu"
        aria-expanded={Boolean(at)}
        aria-label={`Sizes of v${take.number}: ${picked ? upscaleName(picked) : "original"}`}
        title={failed ? "The last upscale failed" : picked ? `Shows ${upscaleName(picked)}` : made.length ? "Shows the original; larger ones are there" : "An upscale is on its way"}
        onClick={(event) => {
          event.stopPropagation()
          const box = event.currentTarget.getBoundingClientRect()
          setAt({ x: box.left, y: box.bottom + 6 })
        }}
      >
        {size}
      </button>
      {at && (
        <Menu x={at.x} y={at.y} label={`Sizes of ${name} v${take.number}`} close={close}>
          <button type="button" role="menuitem" aria-current={!picked || undefined} onClick={() => pick(null)}>
            Original{!picked && <Icon name="check" />}
          </button>
          {made.map((upscale) => (
            <div key={upscale.id} className="upscale-row">
              <button type="button" role="menuitem" aria-current={picked === upscale || undefined} onClick={() => pick(upscale.id)}>
                {upscaleName(upscale)}{picked === upscale && <Icon name="check" />}
              </button>
              <button type="button" role="menuitem" className="iconb" aria-label={`More for ${upscaleName(upscale)}`} aria-expanded={more === upscale.id} onClick={() => setMore(more === upscale.id ? null : upscale.id)}>
                <Icon name="more" />
              </button>
              {more === upscale.id && (
                <button type="button" role="menuitem" className="danger" onClick={() => {
                  store.dropUpscale(name, upscale.id, upscaleName(upscale))
                  close()
                }}>
                  Delete
                </button>
              )}
            </div>
          ))}
          {failed && (
            <div className="upscale-row failed">
              <span>Failed: {shortFailureSummary(name, failed.error)}</span>
              {failed.run != null && (
                <button type="button" role="menuitem" onClick={() => {
                  store.retryUpscale(name, failed.run!)
                  close()
                }}>
                  Retry
                </button>
              )}
            </div>
          )}
          {coming.map((next) => (
            <div key={next.id} className="upscale-row coming">
              <span title={next.why ?? undefined}>{next.why ?? (next.run != null ? "Upscaling…" : "Queued")}</span>
              <button type="button" role="menuitem" className="iconb" aria-label="Cancel this upscale" title="Cancel" onClick={() => store.cancelUpscale(name, next.id)}>
                <Icon name="close" />
              </button>
            </div>
          ))}
        </Menu>
      )}
    </>
  )
}
