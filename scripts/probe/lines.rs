//! Throwaway (cl-1614): writes lines and, in between, one picture.
#![forbid(unsafe_code)]
use cozy_sdk::{CozyCtx, CozyError, LogLevel};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub struct Ask {
    pub lines: u32,
    pub pause: u64,
    pub at: u32,
    pub tag: u32,
}

#[derive(Serialize)]
pub struct Said {
    pub said: u32,
}

const PICTURE: &[u8] = &[
    0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d, b'I', b'H', b'D', b'R', 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0,
    0x1f, 0x15, 0xc4, 0x89, 0, 0, 0, 0x0d, b'I', b'D', b'A', b'T', 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0, 5, 0, 1,
    0xff, 0x56, 0xc7, 0x2f, 0x0d, 0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
];

pub async fn run_lines(ctx: &CozyCtx, ask: Ask) -> Result<Said, CozyError> {
    for n in 0..ask.lines {
        if n == ask.at {
            // What follows a PNG's end is no part of the picture: each run's is its own.
            let picture = [PICTURE, format!("{:08}", ask.tag).as_bytes()].concat();
            let mut picture = ctx.write_output("image", "image/png", &picture).await?;
            ctx.emit_output("image", &mut picture).await?;
        }
        ctx.log(LogLevel::Info, &format!("line {n:04}"));
        if ask.pause > 0 {
            std::thread::sleep(std::time::Duration::from_millis(ask.pause));
        }
    }
    Ok(Said { said: ask.lines })
}

#[cfg(target_arch = "wasm32")]
cozy_sdk::export_package!("lines" => run_lines);
