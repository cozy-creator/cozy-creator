use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::thread;

use strassen_media::fit::FrameGrid;
use strassen_media::{MediaError, Result, signs};

use crate::{Checked, Shot};

/// Frames a second, of every clip.
pub const FPS: u32 = 24;
/// The lengths a clip has, MiniMax H3's.
const LENGTHS: FrameGrid = FrameGrid::new(17, 5, 5, u32::MAX);

impl Shot {
    /// How many frames its clip has: the first of 17n + 5 that is as long as the shot.
    pub fn frames(&self) -> u32 {
        LENGTHS.snap_up(((self.to - self.from) * f64::from(FPS) - 1e-6).ceil() as u32)
    }
}

impl Checked {
    /// A shot, by its number in the Scene, as an MP4 without sound. `ffmpeg` is the program as the caller wants it started, without arguments. Frames go to it and the clip
    /// comes back through pipes, so nothing is on any disk.
    ///
    /// In the frames beyond the shot's end, 16 at most, the Scene goes on and the camera stands.
    pub fn clip(&self, shot: usize, width: usize, height: usize, mut ffmpeg: Command) -> Result<Vec<u8>> {
        let shot = &self.shots[shot];
        ffmpeg.args(["-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-f", "rawvideo", "-pix_fmt", "rgb24"]);
        ffmpeg.args(["-s:v", &format!("{width}x{height}"), "-r", &FPS.to_string(), "-i", "pipe:0"]);
        // As strassen-media writes every video, but for the container: a pipe can't be gone back in, so its index comes in parts.
        ffmpeg.args(["-vf", "scale=in_range=full:out_range=full:in_color_matrix=bt709:out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:range=full"]);
        ffmpeg.args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads:v", "4", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "pc"]);
        ffmpeg.args(["-movflags", "+delay_moov+frag_keyframe+default_base_moof", "-f", "mp4", "pipe:1"]);
        let (mut child, _watch) = signs::start(ffmpeg.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()))?;
        let (mut frames, mut said) = (child.stdin.take().expect("piped"), child.stderr.take().expect("piped"));
        let (status, clip, said) = thread::scope(|scope| {
            // If ffmpeg ends early, writing fails, and it says why itself.
            scope.spawn(move || {
                let draw = |i: u32| {
                    let t = shot.from + f64::from(i) / f64::from(FPS);
                    self.draw(shot.room, t, &shot.camera(t), width, height).data
                };
                // Some at a time side by side, and written in their order.
                let side_by_side = thread::available_parallelism().map_or(1, |cores| cores.get().min(8)) as u32;
                (0..shot.frames()).step_by(side_by_side as usize).try_for_each(|first| {
                    let drawn: Vec<Vec<u8>> = thread::scope(|scope| {
                        let drawing: Vec<_> = (first..(first + side_by_side).min(shot.frames())).map(|i| scope.spawn(move || draw(i))).collect();
                        drawing.into_iter().map(|one| one.join().expect("drawing only reads the Scene")).collect()
                    });
                    drawn.iter().try_for_each(|frame| frames.write_all(frame))
                })
            });
            let said = scope.spawn(move || {
                let mut text = Vec::new();
                said.read_to_end(&mut text).map(|_| text)
            });
            let mut clip = Vec::new();
            let read = child.stdout.take().expect("piped").read_to_end(&mut clip);
            let status = child.wait();
            (read.and(status), clip, said.join().expect("reads only"))
        });
        let status = status?;
        if !status.success() {
            return Err(MediaError::Runtime(format!("ffmpeg made no clip ({status}): {}", String::from_utf8_lossy(&said?).trim())));
        }
        Ok(clip)
    }
}
