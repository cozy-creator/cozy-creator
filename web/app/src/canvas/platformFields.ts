/**
 * Canonical platform-owned keys stored on Calcifer's `asset.fields` alongside tool inputs.
 *
 * `BOX_METADATA_FIELDS` belong to the box container as a whole (not to an individual draft take
 * or tool parameter) and must survive draft switches and tool swaps untouched.
 * `PLATFORM_FIELDS` adds per-draft framing metadata (`edit_frame`) that is still platform-owned
 * (never a tool input, never a reference mention, never copied from Auto-route params).
 */
export const BOX_METADATA_FIELDS = [
  "node_kind",
  "asset_type",
  "description",
  "character",
  "video_timeline",
  "scene",
  "starred",
  "selected_version",
  "selected_version_id",
  "face_identity",
] as const

export const PLATFORM_FIELDS = [
  ...BOX_METADATA_FIELDS,
  "edit_frame",
] as const
