/** Drawn, not typed: a font's `✎` is a different picture on every computer, or none. All 20 by 20, in the text's colour. */
const STROKES = {
  menu: "M3 6h14M3 10h14M3 14h14",
  close: "M5.5 5.5l9 9M14.5 5.5l-9 9",
  /** Copy, as everywhere: two sheets, one over the other. */
  copy: "M7.5 7.5h8.5v8.5H7.5zM12.5 7.5V4H4v8.5h3.5",
  /** Copied. */
  check: "M4.5 10.5l3.5 3.5 7.5-8",
  /** What deletes or discards, which Undo brings back; ✕ only closes (Paul, 11-12). */
  trash: "M3.5 5.5h13M8 5.5V3.8h4v1.7M5.3 5.5l.8 11h7.8l.8-11M8.6 8.5v5.5M11.4 8.5v5.5",
  plus: "M10 4.5v11M4.5 10h11",
  minus: "M4.5 10h11",
  back: "M12 4.5L6.5 10l5.5 5.5",
  left: "M16 10H4.5M9.200 5l-5 5 5 5",
  /** The canvas: boxes lying about on it. */
  canvas: "M3 4h6v5H3zM12 6.500h5V11h-5zM5.500 12h6v4.500h-6z",
  forward: "M8 4.5l5.5 5.5L8 15.5",
  edit: "M12.8 4.2l3 3L7.2 15.8l-3.7.7.7-3.7z",
  picture: "M3.5 4.5h13v11h-13zM3.5 13l3.8-3.6 2.8 2.6 2.3-1.9 4.1 3.6",
  video: "M3.5 5h13v10h-13zM6.5 5v10M13.5 5v10M3.5 8.3h3M3.5 11.7h3M13.5 8.3h3M13.5 11.7h3",
  sound: "M4 8.5v3M7.3 6v8M10.6 3.5v13M13.9 6v8M17 8.5v3",
  /** A picture a video begins with, and one it ends with. */
  first: "M5 5v10M8.5 5.8v8.4l6.5-4.2z",
  last: "M15 5v10M5 5.8v8.4l6.5-4.2z",
  /** From its end on. */
  goOn: "M3 10h9.5M9 6l4 4-4 4M16.5 5v10",
  /** Somebody set it. */
  pin: "M7 3.5h6l-.8 5.2 2.800 2.800H5l2.800-2.800zM10 11.500V17",
  touch: "M10 3.5l1.5 4.9 5 1.6-5 1.6L10 16.5l-1.5-4.9-5-1.6 5-1.6z",
  download: "M10 3v10M5.5 8.8L10 13.3l4.5-4.5M4 16.5h12",
  upload: "M10 13V3M5.5 7.2L10 2.7l4.5 4.5M4 16.5h12",
  package: "M10 2.8l6.5 3.4v7.6L10 17.2l-6.5-3.4V6.2zM3.5 6.2L10 9.6l6.5-3.4M10 9.6v7.6M6.8 4.5l6.5 3.4",
  /** The assistant (Paul, 12-30): a talk, and the spark at its corner (`SPARK`). */
  assistant: "M10.8 3H4.8A1.8 1.8 0 0 0 3 4.8v7a1.8 1.8 0 0 0 1.8 1.8h.7v3.3l3.8-3.3h5.9a1.8 1.8 0 0 0 1.8-1.8V10M6.2 7h3.4M6.2 9.9h6.3",
  /** Send. */
  up: "M10 16V4.5M5 9.2l5-5 5 5",
  undo: "M7.5 4.5L4 8l3.5 3.5M4 8h7.5a4.5 4.5 0 010 9H8",
  redo: "M12.5 4.5L16 8l-3.5 3.5M16 8H8.5a4.5 4.5 0 000 9H12",
  history: "M10 3.5a6.5 6.5 0 110 13 6.5 6.5 0 010-13zM10 6.5V10l2.5 1.6",
  orbit: "M16.2 8.6A6.5 6.5 0 104 12.6M16.5 3.8v4.8h-4.8",
  /** Something to know before going on: a render that would be slow where it goes (cl-1004). */
  warning: "M10 3.2l7.3 13H2.7zM10 8.2v3.8M10 14.4v.1",
  /** Scissors: a clip cut in two at the playhead. */
  split: "M7.5 6a2 2 0 11-4 0 2 2 0 014 0zM7.5 14a2 2 0 11-4 0 2 2 0 014 0zM7.2 7.1L16 13.5M7.2 12.9L16 6.5",
  /** Crop frame: two intersecting corner brackets framing a picture. */
  /** Larger: an upscale. */
  grow: "M11.5 3.5h5v5M16.500 3.500l-6 6M8.500 16.500h-5v-5M3.500 16.500l6-6",
  compare: "M10 2.500v15M3.500 5h4v10h-4zM12.500 5h4v10h-4z",
  down: "M6 8l4 4 4-4",
  brush: "M16.8 3.2c-3.600 1.400-6.800 4.600-8.200 7.400l1.600 1.600c2.800-1.400 5.500-5.200 6.600-9zM7.700 12.200c-2.300 0-2.300 2.700-4.500 3.200 2.300 1.400 5.900.400 6-1.800",
  crop: "M6.5 3.5v10h10M3.5 6.5h10v10",
  /** A player full screen, and back (cl-1080): corners out, corners in. */
  fullscreen: "M3.5 7.5v-4h4M12.5 3.5h4v4M16.5 12.5v4h-4M7.5 16.5h-4v-4",
  windowed: "M7.5 3.5v4h-4M16.5 7.5h-4v-4M12.5 16.5v-4h4M3.5 12.5h4v4",
  /** Video player volume: full, low, and muted. */
  volume: "M3 7.8h3l4.2-3.3v11L6 12.2H3zM12.8 7.5a3.5 3.5 0 010 5M15 5.2a6.5 6.5 0 010 9.6",
  volumeLow: "M3 7.8h3l4.2-3.3v11L6 12.2H3zM12.8 7.5a3.5 3.5 0 010 5",
  volumeMute: "M3 7.8h3l4.2-3.3v11L6 12.2H3zM13 7.9l4.2 4.2M17.2 7.9l-4.2 4.2",
} as const

/** What of a drawn one is filled. */
const SPARK: Partial<Record<string, string>> = {
  assistant: "M15.7 .7Q16.28 3.72 19.3 4.3 16.28 4.88 15.7 7.9 15.12 4.88 12.1 4.3 15.12 3.72 15.7 .7z",
}

const FILLS = {
  /** What more can be done with it. */
  more: "M4 8.5a1.5 1.5 0 110 3 1.5 1.5 0 010-3zM10 8.5a1.5 1.5 0 110 3 1.5 1.5 0 010-3zM16 8.5a1.5 1.5 0 110 3 1.5 1.5 0 010-3z",
  play: "M6.5 4.3v11.4c0 .5.6.8 1 .5l8.8-5.7c.4-.3.4-.8 0-1L7.5 3.8c-.4-.3-1 0-1 .5z",
  stop: "M6 5h8c.6 0 1 .4 1 1v8c0 .6-.4 1-1 1H6c-.6 0-1-.4-1-1V6c0-.6.4-1 1-1z",
  pause: "M5.5 4h3v12h-3zM11.5 4h3v12h-3z",
} as const

export type IconName = keyof typeof STROKES | keyof typeof FILLS

export function Icon({ name }: { name: IconName }) {
  const stroke = name in STROKES ? STROKES[name as keyof typeof STROKES] : null
  return (
    <svg className="icon" data-icon={name} viewBox="0 0 20 20" width="14" height="14" aria-hidden="true" fill={stroke ? "none" : "currentColor"} stroke={stroke ? "currentColor" : "none"} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      <path d={stroke ?? FILLS[name as keyof typeof FILLS]} />
      {SPARK[name] && <path d={SPARK[name]} fill="currentColor" stroke="none" />}
    </svg>
  )
}
