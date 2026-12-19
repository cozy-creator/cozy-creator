//! Re-export of canonical zero-stretch `EditFrame` crop & outpaint geometry helpers from
//! [`strassen_media::edit_frame`].

pub use strassen_media::edit_frame::{
    DEFAULT_EDIT_FRAME_FEATHER_PX, EditFrame, PreparedEditFrame, aspect_ratio_mismatches,
    outpaint_paste_allowed, prepare_edit_frame, prepare_edit_frame_rgba8,
    prepare_edit_frame_with_feather, resolve_effective_edit_frame, resolve_inherited_canvas_aspect,
};
