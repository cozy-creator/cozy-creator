//! File-to-file operations. No project, controller, model, or network request.
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use api::error::{Error, Kind};
use strassen_media::{
    MediaError,
    mux::composite::{self, Ffmpeg, Selection},
};

use crate::{Context, output, util};

#[derive(clap::Subcommand, Debug)]
pub(crate) enum Command {
    /// Apply an aligned replacement through a grayscale mask, keeping the source audio.
    #[command(
        after_help = "Use already exported, aligned SDR H.264 clips. A white pixel uses the replacement and a black pixel protects the source. Pink shows the selected area in a preview. A clip under 720 lines must carry colour tags: export it with the colour matrix, primaries and transfer all set to BT.709 (Rec. 709). The new MP4 is unencrypted. No model runs.\n\nExamples\n  cozy media composite --source original.mp4 --mask matte.png --preview -o preview.mp4\n  cozy media composite --source original.mp4 --take retake.mp4 --mask track.mkv --start-frame 22 --end-frame 318 --fade-frames 5 -o result.mp4"
    )]
    Composite(Args),
}

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Original MP4 with a single AAC track or no sound.
    #[arg(long)]
    source: PathBuf,
    /// Full-length replacement with exactly the same frame size and timing.
    #[arg(long, required_unless_present = "preview")]
    take: Option<PathBuf>,
    /// Single 8-bit gray PNG or a frame-aligned 8-bit gray FFV1 Matroska video.
    #[arg(long)]
    mask: PathBuf,
    /// Show the effective mask on the original without supplying a replacement.
    #[arg(long, conflicts_with = "take")]
    preview: bool,
    /// First selected frame (zero based).
    #[arg(long, default_value_t = 0)]
    start_frame: usize,
    /// First frame after the selection. Defaults to the end of the clip.
    #[arg(long)]
    end_frame: Option<usize>,
    /// Fade inside both ends of the selection.
    #[arg(long, default_value_t = 0)]
    fade_frames: usize,
    /// New output file. Never overwrite an existing path.
    #[arg(short, long)]
    output: PathBuf,
}

fn failed(error: MediaError) -> Error {
    let kind = match &error {
        MediaError::Io(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Kind::Conflict,
        MediaError::Io(e) if e.kind() == std::io::ErrorKind::NotFound => Kind::NotFound,
        MediaError::Io(_) | MediaError::Runtime(_) => Kind::Unavailable,
        _ => Kind::Validation,
    };
    Error::new(kind, "media_composite", error.to_string())
}

pub(crate) async fn exec(
    ctx: &Context,
    Command::Composite(args): Command,
) -> Result<ExitCode, Error> {
    let api::tools::Ffmpeg { ffmpeg, ffprobe, build } = api::tools::ready_ffmpeg(&ctx.home).await?;
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&cancel);
    let mut job = tokio::task::spawn_blocking(move || {
        let tools = Ffmpeg { ffmpeg, ffprobe, build };
        let range = Selection {
            start: args.start_frame,
            end: args.end_frame,
            fade: args.fade_frames,
        };
        let result = composite::apply(
            &tools,
            &args.source,
            args.take.as_deref(),
            &args.mask,
            &args.output,
            range,
            &flag,
        )?;
        Ok::<_, MediaError>((args.output, result))
    });
    let (outcome, stopped) = tokio::select! {
        done = &mut job => (done, false),
        _ = util::interrupt() => {
            cancel.store(true, Ordering::Relaxed);
            (job.await, true)
        }
    };
    let (path, summary) = outcome
        .map_err(|e| Error::new(Kind::Internal, "media_composite", e.to_string()))?
        // Ctrl-C reaches ffmpeg too, whose own complaint would say less.
        .map_err(|e| if stopped { Error::new(Kind::Unavailable, "media_composite_stopped", "Stopped. No file was written") } else { failed(e) })?;
    if ctx.json {
        output::json(&serde_json::json!({"output":path.to_string_lossy(), "composite":summary}));
    } else {
        anstream::println!(
            "{} ({} frames, {} selected pixels)",
            path.display(),
            summary.frames,
            summary.selected_pixels
        );
    }
    Ok(ExitCode::SUCCESS)
}
