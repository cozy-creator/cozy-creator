//! Native JSON filter. Read the same track from stdin and print the same curve.
#![forbid(unsafe_code)]
use std::io::{self, Write};
use subject_stabilize::{Settings, Track, stabilize};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let settings = args
        .next()
        .map(|json| serde_json::from_str::<Settings>(&json))
        .transpose()?
        .unwrap_or_default();
    if args.next().is_some() {
        return Err("expected at most one JSON settings argument".into());
    }
    let track: Track = serde_json::from_reader(io::stdin().lock())?;
    let curve = stabilize(&track, settings)?;
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &curve)?;
    writeln!(out)?;
    Ok(())
}
