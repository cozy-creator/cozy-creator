//! A CPU-only package using the same media operation as direct Rust callers.
#![forbid(unsafe_code)]

use cozy_model_catalog::models::color_match::{SPEC, VideoInput};
use cozy_plugin_spec::StagedMedia;
use std::path::Path;
use strassen::prelude::*;
use strassen_media::mux::color_match;
use strassen_model::{EntrypointPrepareHints, TypedEntrypointPackage};

fn path(media: &StagedMedia) -> Result<&Path> {
    media
        .resolved()
        .and_then(|m| m.path())
        .ok_or_else(|| invalid(format!("Expected a staged video for {}", media.id())))
}

pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&SPEC)
        .with_entrypoint(&VIDEO_REGISTRATION, |_: &VideoInput, ctx| {
            Ok(EntrypointPrepareHints::typed(ctx.entrypoint))
        })
}

fn invalid(reason: impl ToString) -> AuthorError {
    AuthorError::InvalidOp {
        op: "color-match".into(),
        detail: reason.to_string(),
    }
}

#[entrypoint(package = "_/color-match")]
async fn video(req: &mut Request<'_>, input: VideoInput) -> Result<Video> {
    let dir = req
        .work_dir()
        .ok_or_else(|| invalid("Missing request work directory"))?;
    let cancel = req.cancel_token().local_flag();
    let result = color_match::apply(
        path(&input.video)?,
        path(&input.reference)?,
        input.mask.as_ref().map(path).transpose()?,
        &dir,
        &cancel,
        |phase| req.stage_phase(phase, "color_match"),
    );
    req.check_cancelled()?;
    let result = result.map_err(invalid)?;
    req.set_output_meta("color_match", serde_json::json!(result.measurement));
    req.video_from_encoded(
        result.mp4,
        "video/mp4",
        result.width,
        result.height,
        RationalFps::new(result.fps.0, result.fps.1),
        result.frames,
        result.has_audio,
    )
}
