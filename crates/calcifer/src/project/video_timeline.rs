//! A draft lives on the video node. It is neither the model's input nor a request to render.
use api::error::Error;
use serde::Deserialize;
use serde_json::Value;
use strassen_media::timeline::Timeline;

use super::{folder::{Folder, Lock}, format::{VIDEO_TIMELINE, invalid}};

fn bad(why: impl ToString) -> Error {
    invalid(VIDEO_TIMELINE, why.to_string())
}

pub(super) fn parse(value: &Value) -> Result<Option<Timeline>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let draft = Timeline::deserialize(value).map_err(bad)?;
    draft.validate().map_err(bad)?;
    Ok(Some(draft))
}

/// Check the referenced project material, not the node's currently selected take.
/// A source may come from another node. Never look it up by a mutable display number.
pub(super) fn check_source(lock: &Lock, draft: &Timeline) -> Result<(), Error> {
    let Some(source) = &draft.source else { return Ok(()) };
    let file = lock.files.get(&source.sha256)
        .filter(|file| file.media() == Some("video"))
        .ok_or_else(|| bad("The timeline needs a video held by this project."))?;
    if let Some(id) = source.take_id.as_deref()
        && !lock.assets.values().flat_map(|asset| &asset.versions)
            .any(|take| take.id == id && take.main() == Some(&source.sha256))
    {
        return Err(bad("The selected video take and source file no longer match."));
    }
    if file.frames > 0 && u64::from(source.end) > file.frames {
        return Err(bad(format!("The source trim extends past its {} frames.", file.frames)));
    }
    Ok(())
}

pub(super) fn check(folder: &Folder, kind: Option<&str>, value: &Value) -> Result<(), Error> {
    if let Some(draft) = parse(value)? {
        if kind != Some("video") {
            return Err(bad("Only a video node can hold a generation timeline."));
        }
        folder.reading_lock(|lock| check_source(lock, &draft))??;
    }
    Ok(())
}
