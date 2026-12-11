import type { Transition } from "framer-motion"

/** Shared easing curve: brisk departure, crisp settle, zero sluggish tail. */
export const EASE = [0.22, 1, 0.36, 1] as const

/** Accordion expand / collapse: height and opacity move together cleanly. */
export const ACCORDION_TRANSITION: Transition = {
  height: { duration: 0.22, ease: EASE },
  opacity: { duration: 0.16, ease: EASE },
}

/** Popovers and menus: fast, tactile scale + glide. */
export const POPOVER_TRANSITION: Transition = {
  duration: 0.16,
  ease: EASE,
}

/** Side drawers: smooth horizontal glide in and out. */
export const DRAWER_TRANSITION: Transition = {
  duration: 0.21,
  ease: EASE,
}

/** Directional page slides (e.g., ModelPicker slot drill-down). */
export const PAGE_TRANSITION: Transition = {
  duration: 0.16,
  ease: EASE,
}

/** List row insert / dismiss (e.g., notification items). */
export const ITEM_TRANSITION: Transition = {
  duration: 0.18,
  ease: EASE,
}
