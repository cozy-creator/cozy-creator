//! Exercise the real decoder and filter graph around two hard cuts. Use a
//! lossless final pass to distinguish frame selection from delivery compression.
use super::*;
use crate::FrameGrid;
use crate::timeline::{Goes, Source, Span, Timeline};

#[test]
fn edit_on_each_side_of_protected_footage() -> Result<()> {
    if !crate::mux::ffmpeg_available() || !crate::mux::ffprobe_available() {
        eprintln!("Skipping timeline assembly, requires ffmpeg and ffprobe.");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("full.mp4");
    let insert = dir.path().join("insert.mp4");
    let plate = dir.path().join("plate.mp4");
    let output = dir.path().join("out.mp4");
    for (path, pattern) in
        [(&source, "testsrc2=s=128x72:r=24:d=20"), (&insert, "color=c=blue:s=128x72:r=24:d=6")]
    {
        let filename = ffmpeg_file_arg(path)?;
        let mut args: Vec<&OsStr> = [
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            pattern,
            "-vf",
            "scale=in_range=tv:out_range=full,format=yuvj420p",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-g",
            "240",
            "-color_range",
            "pc",
        ]
        .map(OsStr::new)
        .into();
        args.push(&filename);
        run_ffmpeg_checked(&args)?;
    }
    let timeline = Timeline {
        version: 1,
        frames: 720,
        fps: Rate { num: 24, den: 1 },
        source: Some(Source {
            at: 120,
            start: 0,
            end: 480,
            take_id: None,
            sha256: format!("sha256:{}", "a".repeat(64)),
        }),
        generate: [(0, 120), (120, 264), (456, 600), (600, 720)]
            .map(|(start, end)| Span {
                id: start.to_string(),
                start,
                end,
                prompt: "Blue".into(),
                cut: true,
                same: None,
                segments: None,
            })
            .into(),
    };
    let plan = timeline.plan(&Goes { fps: 24, grid: FrameGrid::new(17, 5, 124, 362), carries: 22 })?;
    let run = plan.prepare(Some(&source))?;
    run.materialize(3, &plate)?;
    let mut results = vec![Some(insert.clone()); 5];
    results[2] = None;
    run.assemble_with(&results, &output, true)?;

    let read = |path: &Path| Mp4Reader::read_video_frames_rgb8(path, 0, None);
    let (src, picked, assembled, blue) =
        (read(&source)?, read(&plate)?, read(&output)?, read(&insert)?);
    assert_eq!((src.frame_count, picked.frame_count, assembled.frame_count), (480, 144, 720));
    for i in 0..144 {
        assert!(picked.frame(i) == src.frame(i + 336), "source plate frame {i}");
    }
    for i in 0..720 {
        let expected = if (264..456).contains(&i) { src.frame(i - 120) } else { blue.frame(0) };
        assert!(assembled.frame(i) == expected, "output frame {i}");
    }
    Ok(())
}
