import { type EditTargetImage, HERE_THUMB } from "../cardViewModel"
import { computeCropScrims, computeOutpaintStrips, type CropRect, isIdentityCrop } from "../cropMath"
import { Thumb } from "../Media"

/** Darkened background canvas shown exclusively in Edit mode (`<edit:target>`), with live Dual-Box preview when an `edit_frame` is saved. */
export function EditTargetBackdrop({
  target,
  savedFrame,
}: {
  target: EditTargetImage
  savedFrame: CropRect | null
}) {
  const framed = Boolean(savedFrame && !isIdentityCrop(savedFrame))
  if (!framed || !savedFrame) {
    return (
      <div className="edit-target-backdrop" data-edit-backdrop={target.targetName} aria-hidden="true">
        <div className="edit-target-source">
          <Thumb sha256={target.sha256} cardWidth={HERE_THUMB} />
        </div>
      </div>
    )
  }

  const pct = (value: number) => `${value * 100}%`
  const box1InBox2 = {
    x: -savedFrame.x / savedFrame.w,
    y: -savedFrame.y / savedFrame.h,
    w: 1 / savedFrame.w,
    h: 1 / savedFrame.h,
  }
  const outpaintStrips = computeOutpaintStrips(savedFrame).map((strip) => ({
    x: (strip.x - savedFrame.x) / savedFrame.w,
    y: (strip.y - savedFrame.y) / savedFrame.h,
    w: strip.w / savedFrame.w,
    h: strip.h / savedFrame.h,
  }))
  const cropScrims = computeCropScrims(savedFrame).map((scrim) => ({
    x: (scrim.x - savedFrame.x) / savedFrame.w,
    y: (scrim.y - savedFrame.y) / savedFrame.h,
    w: scrim.w / savedFrame.w,
    h: scrim.h / savedFrame.h,
  }))

  return (
    <div
      className="edit-target-backdrop is-framed"
      data-edit-backdrop={target.targetName}
      data-edit-framed="true"
      aria-hidden="true"
    >
      <div className="edit-target-stage">
        {outpaintStrips.map((strip, index) => (
          <div
            key={`outpaint-${index}`}
            className="edit-target-outpaint-strip"
            style={{ left: pct(strip.x), top: pct(strip.y), width: pct(strip.w), height: pct(strip.h) }}
          />
        ))}
        <div
          className="edit-target-source is-framed"
          style={{ left: pct(box1InBox2.x), top: pct(box1InBox2.y), width: pct(box1InBox2.w), height: pct(box1InBox2.h) }}
        >
          <Thumb sha256={target.sha256} cardWidth={HERE_THUMB} />
        </div>
        {cropScrims.map((scrim, index) => (
          <div
            key={`scrim-${index}`}
            className="edit-target-crop-scrim"
            style={{ left: pct(scrim.x), top: pct(scrim.y), width: pct(scrim.w), height: pct(scrim.h) }}
          />
        ))}
      </div>
    </div>
  )
}
