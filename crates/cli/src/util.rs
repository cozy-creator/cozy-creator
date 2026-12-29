//! Shared CLI helpers: idempotency keys, wall-clock timestamps, `--since` duration parsing,
//! byte/duration formatting, and SIGINT/SIGTERM handling.
use std::io;

use api::error::{Error, Kind};
use jiff::SignedDuration;

/// Mints a fresh random idempotency key prefixed with `prefix` (`<prefix>-<32 hex chars>`).
pub(crate) fn mint_key(prefix: &str) -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS has randomness");
    format!("{prefix}-{}", hex::encode(bytes))
}

/// Whether text begins with a byte order mark, as all does that Windows PowerShell 5.1 writes with `>` or `Out-File`. What another program
/// printed has gone through the console's code page there: an accent, a dash or an emoji is another character by then (cl-1849).
pub(crate) fn marked(bytes: &[u8]) -> bool {
    [&[0xff, 0xfe][..], &[0xfe, 0xff], &[0xef, 0xbb, 0xbf]].iter().any(|mark| bytes.starts_with(mark))
}

/// A file's text: UTF-8, or UTF-16 with its mark, as Windows PowerShell 5.1 writes it.
pub(crate) fn read_text(from: &mut impl io::Read) -> io::Result<String> {
    let mut bytes = vec![];
    from.read_to_end(&mut bytes)?;
    let unreadable = || io::Error::new(io::ErrorKind::InvalidData, "the file is neither UTF-8 nor UTF-16 text");
    let wide = |of: fn([u8; 2]) -> u16, bytes: &[u8]| {
        let (pairs, rest) = bytes.as_chunks::<2>();
        let units: Vec<u16> = pairs.iter().map(|pair| of(*pair)).collect();
        rest.is_empty().then(|| String::from_utf16(&units).ok()).flatten().ok_or_else(unreadable)
    };
    match bytes.as_slice() {
        [0xff, 0xfe, text @ ..] => wide(u16::from_le_bytes, text),
        [0xfe, 0xff, text @ ..] => wide(u16::from_be_bytes, text),
        [0xef, 0xbb, 0xbf, text @ ..] => String::from_utf8(text.to_vec()).map_err(|_| unreadable()),
        _ => String::from_utf8(bytes).map_err(|_| unreadable()),
    }
}

/// Current Unix timestamp in milliseconds as `i64`.
pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

/// Current Unix timestamp in milliseconds as `u64`.
pub(crate) fn now_ms_u64() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Parses a `--since` duration window supporting `s`, `m`, `h`, `d`, `w` (single or compound such as
/// `90s`, `30m`, `48h`, `7d`, `2w`, `1h30m`, `1d12h`), as well as non-negative `jiff::SignedDuration`
/// spellings like `PT2H`.
pub(crate) fn parse_since(text: &str) -> Result<SignedDuration, String> {
    let trimmed = text.trim();
    let refused = || format!("{text:?} is not a duration such as 90s, 30m, 48h, 7d or 2w");
    if trimmed.is_empty() {
        return Err(refused());
    }
    if let Some(duration) = parse_compact_since(trimmed) {
        return Ok(duration);
    }
    if let Ok(duration) = trimmed.parse::<SignedDuration>()
        && !duration.is_negative()
    {
        return Ok(duration);
    }
    Err(refused())
}

fn parse_compact_since(text: &str) -> Option<SignedDuration> {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut total_secs: i64 = 0;
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start || i >= bytes.len() {
            return None;
        }
        let count: i64 = text[start..i].parse().ok()?;
        let unit_secs: i64 = match bytes[i] {
            b's' => 1,
            b'm' => 60,
            b'h' => 3_600,
            b'd' => 86_400,
            b'w' => 604_800,
            _ => return None,
        };
        i += 1;
        let part = count.checked_mul(unit_secs)?;
        total_secs = total_secs.checked_add(part)?;
    }
    Some(SignedDuration::from_secs(total_secs))
}

/// A byte count in binary units: `512 B`, `6.9 GiB`, `12 GiB`.
pub(crate) fn bytes(n: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut value = n as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    match unit {
        0 => format!("{n} B"),
        _ if value < 10.0 => format!("{value:.1} {}", UNITS[unit]),
        _ => format!("{value:.0} {}", UNITS[unit]),
    }
}

/// A byte count in binary units with two decimals past 1 KiB: `512 B`, `12.50 MiB`.
pub(crate) fn bytes_precise(n: u64) -> String {
    const UNITS: [&str; 8] = ["Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "Zi", "Yi"];
    let mut value = n as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    match unit {
        0 => format!("{value:.0} B"),
        _ => format!("{value:.2} {}B", UNITS[unit - 1]),
    }
}

/// A duration in milliseconds as people read it: `850ms`, `7.6s`, `3m48.7s`.
pub(crate) fn duration_ms(ms: f64) -> String {
    match ms {
        ms if ms < 1000.0 => format!("{ms:.0}ms"),
        ms if ms < 60_000.0 => format!("{:.1}s", ms / 1000.0),
        ms => format!(
            "{}m{:.1}s",
            (ms / 60_000.0).floor(),
            (ms % 60_000.0) / 1000.0
        ),
    }
}

/// A non-negative millisecond duration as tenths of a second: `0.0s`, `12.3s`.
pub(crate) fn seconds_ms(ms: i64) -> String {
    format!("{:.1}s", ms.max(0) as f64 / 1000.0)
}

/// A millisecond duration as compact clock units: `2s`, `3m40s`, `1h02m`.
pub(crate) fn clock_ms(ms: u64) -> String {
    let s = (ms + 500) / 1000;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
    }
}

/// Waits for Ctrl-C (SIGINT) or SIGTERM from a supervisor (`timeout`).
pub(crate) async fn interrupt() {
    #[cfg(unix)]
    match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        Ok(mut term) => tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        },
        Err(_) => {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

/// Reusable SIGINT/SIGTERM listener for event loops that select across iterations.
pub(crate) struct Signals {
    #[cfg(unix)]
    term: tokio::signal::unix::Signal,
}

impl Signals {
    pub(crate) fn new() -> Result<Self, Error> {
        Ok(Self {
            #[cfg(unix)]
            term: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .map_err(signal_error)?,
        })
    }

    pub(crate) async fn next(&mut self) {
        #[cfg(unix)]
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = self.term.recv() => {}
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn signal_error(e: io::Error) -> Error {
    Error::new(Kind::Internal, "terminal", format!("the terminal: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_reads_the_same_however_windows_wrote_it() {
        let said = "note:\r\n  text: A café by the sea — 🌊\r\n";
        let wide = |mark: [u8; 2], of: fn(u16) -> [u8; 2]| mark.into_iter().chain(said.encode_utf16().flat_map(of)).collect::<Vec<u8>>();
        let marked = [&[0xef, 0xbb, 0xbf], said.as_bytes()].concat();
        for bytes in [said.as_bytes().to_vec(), marked, wide([0xff, 0xfe], u16::to_le_bytes), wide([0xfe, 0xff], u16::to_be_bytes)] {
            assert_eq!(read_text(&mut bytes.as_slice()).unwrap(), said);
            assert_eq!(super::marked(&bytes), bytes != said.as_bytes());
        }
        assert_eq!(read_text(&mut &b""[..]).unwrap(), "");
        for broken in [&b"caf\xe9"[..], b"\xff\xfea", b"\xff\xfe\x00\xd8"] {
            assert_eq!(read_text(&mut &broken[..]).unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn parse_since_supports_all_units_and_compounds() {
        assert_eq!(parse_since("90s").unwrap(), SignedDuration::from_secs(90));
        assert_eq!(parse_since("30m").unwrap(), SignedDuration::from_secs(30 * 60));
        assert_eq!(parse_since("48h").unwrap(), SignedDuration::from_secs(48 * 3_600));
        assert_eq!(parse_since("7d").unwrap(), SignedDuration::from_secs(7 * 86_400));
        assert_eq!(parse_since("2w").unwrap(), SignedDuration::from_secs(2 * 604_800));
        assert_eq!(parse_since("1h30m").unwrap(), SignedDuration::from_secs(5_400));
        assert_eq!(parse_since("1d12h30s").unwrap(), SignedDuration::from_secs(86_400 + 12 * 3_600 + 30));
        assert_eq!(parse_since("PT2H").unwrap(), SignedDuration::from_secs(7_200));
    }

    #[test]
    fn parse_since_rejects_invalid_and_negative_inputs() {
        for bad in ["", "   ", "42", "-5m", "-1d", "5y", "10x", "7d2", "d", "99999999999999999w"] {
            assert!(parse_since(bad).is_err(), "expected {bad:?} to be rejected");
        }
    }

    #[test]
    fn mint_key_uses_prefix_and_is_unique() {
        let a = mint_key("idem");
        let b = mint_key("idem");
        let r = mint_key("rent");
        assert!(a.starts_with("idem-") && a.len() == 5 + 32);
        assert!(r.starts_with("rent-") && r.len() == 5 + 32);
        assert_ne!(a, b);
    }

    #[test]
    fn formatters_render_expected_units() {
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(1536), "1.5 KiB");
        assert_eq!(bytes(12 * 1024 * 1024), "12 MiB");
        assert_eq!(bytes_precise(512), "512 B");
        assert_eq!(bytes_precise(12 * 1024 * 1024 + 512 * 1024), "12.50 MiB");
        assert_eq!(duration_ms(850.0), "850ms");
        assert_eq!(duration_ms(7_600.0), "7.6s");
        assert_eq!(duration_ms(228_700.0), "3m48.7s");
        assert_eq!(seconds_ms(12_340), "12.3s");
        assert_eq!(seconds_ms(-5), "0.0s");
        assert_eq!(clock_ms(2_000), "2s");
        assert_eq!(clock_ms(220_000), "3m40s");
        assert_eq!(clock_ms(3_720_000), "1h02m");
    }
}
