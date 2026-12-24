//! Rendering every verb shares. Structured documents use TOON, or JSON with `--json` (NDJSON while
//! following). Views keep their selected fields and bound long text; `--full` retains the whole document.
//! Existing table and record callers retain their rendering while they migrate to structured output.
//! Progress and prompts go to stderr. Colors go through anstream, which drops them for pipes and `NO_COLOR`.
use std::{
    fmt::Display,
    io::{IsTerminal, Write as _},
    path::Path,
    process::ExitCode,
    sync::atomic::{AtomicBool, Ordering},
};

static JSON_MODE: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_json_mode(enabled: bool) {
    JSON_MODE.store(enabled, Ordering::Relaxed);
}

pub(crate) fn is_json_mode() -> bool {
    JSON_MODE.load(Ordering::Relaxed)
}

use anstyle::{AnsiColor, Style};
use comfy_table::{ContentArrangement, presets};
use api::error::{Envelope, Error};
use api::names::shown;
use serde::Serialize;

use crate::Context;

const KEY: Style = Style::new().bold();
const DIM: Style = Style::new().dimmed();
const WARN: Style = AnsiColor::Yellow.on_default().bold();
const ALARM: Style = AnsiColor::Red.on_default().bold();

/// What the terminal can show, read once at the entry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Term {
    /// stdout is a terminal: tables fit its width and paths become links.
    pub stdout: bool,
    /// stderr is a terminal: live progress may redraw there.
    pub stderr: bool,
    hyperlinks: bool,
}

impl Term {
    pub(crate) fn detect() -> Self {
        let stdout = std::io::stdout().is_terminal();
        Self {
            stdout,
            stderr: std::io::stderr().is_terminal(),
            hyperlinks: stdout && hyperlinks(),
        }
    }
}

/// Whether the terminal shows OSC 8 links: `FORCE_HYPERLINK` (anything but `0`), or one known to.
fn hyperlinks() -> bool {
    let var = |name| std::env::var(name).ok();
    if let Some(force) = var("FORCE_HYPERLINK") {
        return force.trim() != "0";
    }
    let vte = var("VTE_VERSION").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0) >= 5000;
    let program = matches!(
        var("TERM_PROGRAM").as_deref(),
        Some("Hyper" | "iTerm.app" | "terminology" | "WezTerm" | "vscode" | "ghostty" | "zed")
    );
    let term = matches!(var("TERM").as_deref(), Some("xterm-kitty" | "alacritty" | "alacritty-direct"));
    let colorterm = var("COLORTERM").as_deref() == Some("xfce4-terminal");
    ["DOMTERM", "WT_SESSION", "KONSOLE_VERSION"].iter().any(|name| var(name).is_some()) || vte || program || term || colorterm
}

/// Outcome of one fallible write to stdout: `Open` means more output can follow; `Closed` means
/// the downstream reader closed the pipe (`BrokenPipe`), so callers should stop writing to stdout
/// without failing or canceling server work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StdoutState {
    Open,
    Closed,
}

/// Classifies a stdout write/flush result: `BrokenPipe` becomes `Ok(StdoutState::Closed)`,
/// while any other I/O failure (`ENOSPC`, etc.) propagates as `Err`.
pub(crate) fn stdout_state(result: std::io::Result<()>) -> std::io::Result<StdoutState> {
    match result {
        Ok(()) => Ok(StdoutState::Open),
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(StdoutState::Closed),
        Err(error) => Err(error),
    }
}

/// A pipeline consumer can finish before the last line. Only use this for
/// writing stdout, never for a transport error or an incomplete file export.
pub(crate) fn stdout_result(result: std::io::Result<()>) -> std::io::Result<()> {
    stdout_state(result).map(|_| ())
}

/// Formats one JSON document as compact single-line JSON (never pretty-printed, even on a PTY).
pub(crate) fn format_json<T: Serialize + ?Sized>(document: &T) -> String {
    serde_json::to_string(document).expect("a document serializes")
}

/// Prints one compact single-line JSON document on stdout, even on a PTY.
pub(crate) fn json<T: Serialize + ?Sized>(document: &T) {
    anstream::println!("{}", format_json(document));
}

/// [`json`], and whether stdout was still open for it.
pub(crate) fn try_json<T: Serialize + ?Sized>(document: &T) -> Result<StdoutState, Error> {
    write_line(&format_json(document), &mut anstream::stdout().lock())
}

/// Print a structured document in the selected output format.
pub(crate) fn document<T: Serialize + ?Sized>(ctx: &Context, value: &T) -> Result<(), Error> {
    if ctx.json {
        json(value);
        Ok(())
    } else {
        toon(value)
    }
}

fn format_toon<T: Serialize + ?Sized>(value: &T) -> Result<String, Error> {
    toon_format::encode_default(&value).map_err(|_| encoding_error())
}

fn toon<T: Serialize + ?Sized>(value: &T) -> Result<(), Error> {
    let text = format_toon(value)?;
    anstream::println!("{text}");
    Ok(())
}

fn encoding_error() -> Error {
    Error::new(
        api::error::Kind::Internal,
        "output_encoding",
        "could not format the command's response",
    )
    .next("cozy --help")
}

/// Print selected fields with bounded text, or the complete document with `--full`.
pub(crate) fn view<T: Serialize + ?Sized>(ctx: &Context, value: &T, paths: &[&str]) -> Result<(), Error> {
    if ctx.full {
        return document(ctx, value);
    }
    document(ctx, &projected(value, paths)?)
}

/// The same projection for callers that must handle a closed output pipe.
fn projected<T: Serialize + ?Sized>(value: &T, paths: &[&str]) -> Result<serde_json::Value, Error> {
    let value = serde_json::to_value(value).map_err(|_| encoding_error())?;
    let mut value = pick(value, paths);
    truncate(&mut value, None);
    Ok(value)
}

pub(crate) fn json_view<T: Serialize + ?Sized>(ctx: &Context, value: &T, paths: &[&str]) -> Result<String, Error> {
    if ctx.full {
        serde_json::to_string(value)
    } else {
        serde_json::to_string(&projected(value, paths)?)
    }
    .map_err(|_| encoding_error())
}

/// Formats selected fields with bounded text (or the complete document with `--full`) in the
/// selected output format, for callers writing through fallible stdout handling.
pub(crate) fn format_view<T: Serialize + ?Sized>(
    ctx: &Context,
    value: &T,
    paths: &[&str],
) -> Result<String, Error> {
    if ctx.json {
        json_view(ctx, value, paths)
    } else if ctx.full {
        format_toon(value)
    } else {
        format_toon(&projected(value, paths)?)
    }
}

/// `value` holding only what `paths` name (`machines.rental.sku`): a list is walked through, and a
/// path that ends at a field keeps it whole.
fn pick(value: serde_json::Value, paths: &[&str]) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::Array(items) => items.into_iter().map(|item| pick(item, paths)).collect(),
        Value::Object(fields) => fields
            .into_iter()
            .filter_map(|(key, field)| {
                let under: Vec<&str> = paths
                    .iter()
                    .filter_map(|path| path.strip_prefix(key.as_str()))
                    .filter_map(|rest| match rest {
                        "" => Some(""),
                        rest => rest.strip_prefix('.'),
                    })
                    .collect();
                match under.as_slice() {
                    [] => None,
                    _ if under.contains(&"") => Some((key, field)),
                    _ => Some((key, pick(field, &under))),
                }
            })
            .collect(),
        other => other,
    }
}

/// The most of a text a view shows; `--full` shows it whole.
const TEXT: usize = 800;

/// Bound display text recursively while retaining identifiers and usable locations.
fn truncate(value: &mut serde_json::Value, field: Option<&str>) {
    use serde_json::Value;
    match value {
        Value::Object(fields) => {
            for (name, value) in fields {
                truncate(value, Some(name));
            }
        }
        Value::Array(items) => {
            for value in items {
                truncate(value, field);
            }
        }
        Value::String(text) if !field.is_some_and(reference_field) => {
            let count = text.chars().count();
            if count > TEXT {
                let preview: String = text.chars().take(TEXT).collect();
                *text = format!("{preview}... (truncated, {count} chars total; use --full)");
            }
        }
        _ => {}
    }
}

fn reference_field(name: &str) -> bool {
    let name = name.rsplit('_').next().unwrap_or(name);
    matches!(name,
        "id" | "ids" | "path" | "paths" | "url" | "urls" | "uri" | "uris" |
        "file" | "files" | "folder" | "directory" | "root" | "sha256" | "hash" |
        "digest" | "key" | "name" | "target" | "command" | "next" | "help"
    )
}

/// `text` as a view shows it: past a quarter more than `TEXT` characters, its first `TEXT`, or its last
/// when `tail` (a traceback ends with what failed), saying how long it is.
pub(crate) fn cut(ctx: &Context, text: &str, tail: bool) -> String {
    let count = text.chars().count();
    if ctx.full || count <= TEXT + TEXT / 4 {
        return text.to_owned();
    }
    let said = format!("(cut, {count} chars: --full)");
    match tail {
        true => format!("{said} ...{}", text.chars().skip(count - TEXT).collect::<String>()),
        false => format!("{}... {said}", text.chars().take(TEXT).collect::<String>()),
    }
}

/// Typed NDJSON envelope adding a top-level `"type"` discriminator around `payload`.
#[derive(Serialize)]
pub(crate) struct TypedEvent<T: Serialize> {
    #[serde(rename = "type")]
    pub(crate) kind: &'static str,
    #[serde(flatten)]
    pub(crate) payload: T,
}

/// Serializes one NDJSON event as a single compact JSON line carrying a non-empty `"type"` discriminator.
pub(crate) fn format_ndjson<T: Serialize + ?Sized>(event: &T) -> String {
    let line = serde_json::to_string(event).expect("an event serializes");
    debug_assert!(!line.contains('\n'), "NDJSON event must be single-line: {line}");
    debug_assert!(
        serde_json::from_str::<serde_json::Value>(&line)
            .ok()
            .and_then(|v| v.get("type").and_then(|t| t.as_str()).map(|s| !s.is_empty()))
            .unwrap_or(false),
        "NDJSON event must carry a non-empty string \"type\" discriminator: {line}"
    );
    line
}

/// Writes one typed single-line NDJSON event to `out` and flushes it.
/// Returns `Ok(StdoutState::Closed)` on `BrokenPipe` and a `stdout_write` error on other I/O failures.
pub(crate) fn write_ndjson<T: Serialize + ?Sized>(
    event: &T,
    out: &mut impl std::io::Write,
) -> Result<StdoutState, Error> {
    write_line(&format_ndjson(event), out)
}

fn write_line(line: &str, out: &mut impl std::io::Write) -> Result<StdoutState, Error> {
    stdout_state(writeln!(out, "{line}").and_then(|()| out.flush()))
        .map_err(|error| Error::internal("stdout_write", format!("Could not write event output: {error}")))
}

/// Prints one typed single-line NDJSON event on stdout, flushed: a follower's reader sees it at once.
/// Returns `Ok(StdoutState::Closed)` on `BrokenPipe` and propagates other write failures (such as `ENOSPC`).
pub(crate) fn try_ndjson<T: Serialize + ?Sized>(event: &T) -> Result<StdoutState, Error> {
    write_ndjson(event, &mut anstream::stdout().lock())
}

/// Prints one typed single-line NDJSON event on stdout, flushed: a follower's reader sees it at once.
/// Stops quietly on `BrokenPipe`; reports other write failures on stderr.
pub(crate) fn ndjson<T: Serialize + ?Sized>(event: &T) {
    if let Err(error) = try_ndjson(event) {
        let mut err = anstream::stderr().lock();
        let _ = write!(err, "{}", human_error(&error));
    }
}

/// Prints a human refusal on stderr, or a JSON envelope on stdout, and answers its exit code.
pub(crate) fn refusal(ctx: &Context, error: &Error) -> ExitCode {
    refuse(ctx.json, error)
}

pub(crate) fn refuse(json: bool, error: &Error) -> ExitCode {
    if json && error.code != "stdout_write" {
        let mut out = anstream::stdout().lock();
        let line = format_json(&Envelope { error: error.clone() });
        if let Err(io_error) = stdout_result(writeln!(out, "{line}").and_then(|()| out.flush())) {
            let fallback = Error::internal("stdout_write", format!("Could not write error output: {io_error}"));
            let mut err = anstream::stderr().lock();
            let _ = write!(err, "{}", human_error(&fallback));
        }
    } else {
        let mut err = anstream::stderr().lock();
        let _ = write!(err, "{}", human_error(error));
    }
    ExitCode::from(error.exit_code() as u8)
}

fn human_error(error: &Error) -> String {
    let mut text = String::new();
    error_line(&mut text, &format!("error[{}]: ", error.code), &error.message);
    if let Some(cause) = &error.cause {
        if cause != &error.code {
            error_line(&mut text, "cause: ", cause);
        }
    }
    if let Some(seconds) = error.retry_after_s {
        error_line(&mut text, "hint: ", &format!("try again after {seconds} seconds"));
    }
    if let Some(remedy) = &error.remedy {
        let command = remedy.trim().starts_with("cozy ") && remedy.trim().lines().count() == 1;
        error_line(&mut text, if command { "next: " } else { "hint: " }, remedy);
    }
    for next in &error.next {
        if error.remedy.as_deref().map(str::trim) != Some(next.trim()) {
            error_line(&mut text, "next: ", next);
        }
    }
    text
}

fn error_line(out: &mut String, prefix: &str, value: &str) {
    for (index, line) in shown(value).trim().lines().enumerate() {
        out.push_str(if index == 0 { prefix } else { "  " });
        out.push_str(line);
        out.push('\n');
    }
}

pub(crate) fn failure(ctx: &Context, message: &str, next: &[String]) {
    if ctx.json {
        return;
    }
    let mut text = String::new();
    error_line(&mut text, "", message);
    for next in next {
        error_line(&mut text, "next: ", next);
    }
    anstream::eprint!("{text}");
}

/// What the command is doing, for a person on stderr; silent with `--json`.
pub(crate) fn say(ctx: &Context, message: &str) {
    if !ctx.json {
        anstream::eprintln!("{}", shown(message));
    }
}

/// [`say`], and whether stderr was still open for it.
pub(crate) fn try_say(ctx: &Context, message: &str) -> bool {
    !ctx.json && matches!(write_line(&shown(message), &mut anstream::stderr().lock()), Ok(StdoutState::Open))
}

/// A warning on stderr: the command goes on. Silent with `--json`.
pub(crate) fn warn(message: &str) {
    if JSON_MODE.load(Ordering::Relaxed) {
        return;
    }
    anstream::eprintln!("{WARN}warning{WARN:#}: {}", shown(message));
}

/// Whether `name` holds every one of `words`, in any case: `ls` words over what a machine holds.
pub(crate) fn names(name: &str, words: &[String]) -> bool {
    let name = name.to_lowercase();
    words.iter().all(|word| name.contains(&word.to_lowercase()))
}

/// `value` held between 1 and `most`, said when that moved it.
pub(crate) fn at_most(flag: &str, value: u32, most: u32) -> u32 {
    let held = value.clamp(1, most);
    if held != value {
        warn(&format!("{flag} {value}: using {held}"));
    }
    held
}

/// A definite answer of nothing (`0 nodes`, `no changes`): a command never prints nothing. A JSON document says it itself.
pub(crate) fn nothing(ctx: &Context, line: &str) {
    if !ctx.json {
        anstream::println!("{}", shown(line));
    }
}

/// Whether a person is there to answer a question: stdin and stderr are terminals, and no `--json`. Off a terminal nothing asks:
/// what a person would be asked is a one-line refusal naming the commands to run instead.
pub(crate) fn can_ask(ctx: &Context) -> bool {
    !ctx.json && ctx.term.stderr && std::io::stdin().is_terminal()
}

pub(crate) fn next_line(command: &str) -> String {
    format!("{DIM}next:{DIM:#} {}", shown(command))
}

/// At most two commands to try next, for a person; a JSON document carries its own.
pub(crate) fn next(ctx: &Context, commands: &[&str]) {
    if ctx.json {
        return;
    }
    for command in commands.iter().take(2) {
        anstream::println!("{}", next_line(command));
    }
}

/// The commands Calcifer's answer names, every one.
pub(crate) fn nexts(ctx: &Context, commands: &[String]) {
    for command in commands {
        next(ctx, &[command]);
    }
}

/// A local path, as an OSC 8 link on a terminal that opens them; the bare path anywhere else.
pub(crate) fn link(ctx: &Context, path: &Path) -> String {
    link_on(ctx.term, path)
}

/// `path` as `term` can show it: a link where it can.
pub(crate) fn link_on(term: Term, path: &Path) -> String {
    let shown = path.display().to_string();
    hyperlink(term, path, &shown).unwrap_or(shown)
}

/// `shown` as an OSC 8 link to the absolute `path`, on a terminal that opens them.
pub(crate) fn hyperlink(term: Term, path: &Path, shown: &str) -> Option<String> {
    if !term.hyperlinks || !path.is_absolute() {
        return None;
    }
    let url = url::Url::from_file_path(path).ok()?;
    Some(format!("\x1b]8;;{url}\x1b\\{shown}\x1b]8;;\x1b\\"))
}

/// `key  value` lines, keys aligned, then notes. An alarm's value is red.
#[derive(Default)]
pub(crate) struct Record {
    fields: Vec<(String, String, bool)>,
    notes: Vec<String>,
}

impl Record {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// One line per top-level key of `value`'s JSON: the same view `--json` prints whole.
    pub(crate) fn of<T: Serialize + ?Sized>(value: &T) -> Self {
        let mut record = Self::new();
        if let Ok(serde_json::Value::Object(map)) = serde_json::to_value(value) {
            for (key, value) in map {
                record = record.field(&key, plain(&value));
            }
        }
        record
    }

    pub(crate) fn field(mut self, key: &str, value: impl Display) -> Self {
        self.fields.push((key.to_owned(), shown(&value.to_string()), false));
        self
    }

    /// A field that says something is wrong now (a machine that makes its runs slow), red.
    pub(crate) fn alarm(mut self, key: &str, value: impl Display) -> Self {
        self.fields.push((key.to_owned(), shown(&value.to_string()), true));
        self
    }

    pub(crate) fn note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(shown(&note.into()));
        self
    }

    pub(crate) fn write(self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        for line in self.styled(KEY, DIM, ALARM) {
            writeln!(out, "{line}")?;
        }
        Ok(())
    }

    pub(crate) fn print(self, _ctx: &Context) {
        for line in self.styled(KEY, DIM, ALARM) {
            anstream::println!("{line}");
        }
    }

    /// The lines `print` writes, unstyled: keys aligned, then the notes.
    #[cfg(test)]
    pub(crate) fn lines(&self) -> Vec<String> {
        self.styled(Style::new(), Style::new(), Style::new())
    }

    fn styled(&self, key: Style, note: Style, alarm: Style) -> Vec<String> {
        let width = self.fields.iter().map(|(k, ..)| k.len()).max().unwrap_or(0);
        let fields = (self.fields.iter()).map(|(k, v, alarmed)| match alarmed {
            true => format!("{key}{k:<width$}{key:#}  {alarm}{v}{alarm:#}"),
            false => format!("{key}{k:<width$}{key:#}  {v}"),
        });
        let notes = self.notes.iter().map(|n| format!("{note}{n}{note:#}"));
        fields.chain(notes).collect()
    }
}

/// A JSON value as a person reads it: strings bare, lists comma-joined, absent as `-`.
fn plain(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "-".into(),
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(items) => items.iter().map(plain).collect::<Vec<_>>().join(", "),
        other => other.to_string(),
    }
}

pub(crate) use crate::util::bytes;

/// Whole percentage in `0..=100`, capped at 99 whenever `fraction < 1.0` so incomplete progress
/// never rounds up to 100%.
pub(crate) fn percent(fraction: f64) -> u64 {
    if !fraction.is_finite() || fraction <= 0.0 {
        0
    } else if fraction >= 1.0 {
        100
    } else {
        (fraction * 100.0).floor().min(99.0) as u64
    }
}

/// Formats `done` bytes against `total`, appending remaining bytes whenever `done < total` rounds
/// to the same display string (e.g. `6.5GB of 6.5GB (983KB left)`).
pub(crate) fn byte_progress(done: u64, total: u64, sep: &str) -> String {
    let done_text = bytes(done);
    let total_text = bytes(total);
    if done < total && done_text == total_text {
        format!("{done_text}{sep}{total_text} ({} left)", bytes(total - done))
    } else {
        format!("{done_text}{sep}{total_text}")
    }
}

/// How long ago a Unix-milliseconds instant was, in its two largest units: `42s`, `3m12s`,
/// `5h3m`, `2d4h`.
pub(crate) fn age(at_ms: i64) -> String {
    let now = crate::util::now_ms();
    span((now - at_ms).max(0) / 1000)
}

/// `s` seconds in their two largest units: `42s`, `3m12s`, `5h3m`, `2d4h`.
pub(crate) fn span(s: i64) -> String {
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m{}s", s / 60, s % 60),
        3600..86400 => format!("{}h{}m", s / 3600, s % 3600 / 60),
        _ => format!("{}d{}h", s / 86400, s % 86400 / 3600),
    }
}

/// Columns without borders. On a terminal rows wrap to its width; elsewhere each row is one
/// whole line, for grep and awk.
pub(crate) struct Table {
    table: comfy_table::Table,
    notes: Vec<String>,
}

impl Table {
    pub(crate) fn new<S: Display>(ctx: &Context, header: impl IntoIterator<Item = S>) -> Self {
        let mut table = comfy_table::Table::new();
        table.load_style(presets::NOTHING);
        if ctx.term.stdout {
            table.set_content_arrangement(ContentArrangement::Dynamic);
        } else {
            table.force_no_tty();
        }
        table.set_header(header.into_iter().map(|h| {
            let cell = comfy_table::Cell::new(h);
            if ctx.term.stdout {
                cell.add_attribute(comfy_table::Attribute::Bold)
            } else {
                cell
            }
        }));
        Self {
            table,
            notes: vec![],
        }
    }

    pub(crate) fn row<S: Display>(mut self, cells: impl IntoIterator<Item = S>) -> Self {
        self.table.add_row(cells.into_iter().map(|c| shown(&c.to_string())));
        self
    }

    /// A line under the table, such as "12 more: cozy run ls --before 40".
    pub(crate) fn note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(shown(&note.into()));
        self
    }

    pub(crate) fn lines(mut self) -> impl Iterator<Item = String> {
        for column in self.table.column_iter_mut() {
            column.set_padding((0, 2));
        }
        std::iter::once(self.table.trim_fmt())
            .chain(self.notes.into_iter().map(|note| format!("{DIM}{note}{DIM:#}")))
    }

    pub(crate) fn print(self) {
        for line in self.lines() {
            anstream::println!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{TEXT, human_error, pick, truncate};
    use api::error::{Envelope, Error};
    use serde_json::{Value, json};

    #[test]
    fn truncated_text_retains_unicode_count_and_full_hint() {
        let mut value = json!({ "runs": [{ "input": { "prompt": "猫".repeat(TEXT + 17) } }] });
        truncate(&mut value, None);
        let text = value["runs"][0]["input"]["prompt"].as_str().unwrap();
        assert!(text.starts_with(&"猫".repeat(TEXT)));
        assert!(text.ends_with("... (truncated, 817 chars total; use --full)"));
    }

    #[test]
    fn short_text_and_references_stay_whole() {
        let value = json!({
            "description": "x".repeat(TEXT),
            "run_id": "x".repeat(TEXT + 1),
            "path": format!("/{}", "x".repeat(TEXT + 1)),
            "urls": [format!("https://example.com/{}", "x".repeat(TEXT + 1))],
            "next": ["x".repeat(TEXT + 1)],
        });
        let mut truncated = value.clone();
        truncate(&mut truncated, None);
        assert_eq!(truncated, value);
    }

    #[test]
    fn projected_data_round_trips_through_toon() {
        let value = json!({ "runs": [
            { "id": "7", "state": "completed", "message": "a,b\n\"quoted\"", "hidden": 1 },
            { "id": "8", "state": "running", "message": "ready", "hidden": 2 },
        ], "hidden": true });
        let selected = pick(value, &["runs.id", "runs.state", "runs.message"]);
        let encoded = toon_format::encode_default(&selected).unwrap();
        let decoded: Value = toon_format::decode_default(&encoded).unwrap();
        assert_eq!(decoded, selected);
        assert!(encoded.starts_with("runs[2]{id,state,message}:"));
    }

    #[test]
    fn runtime_errors_render_multiline_remedies_without_escaping() {
        let mut error = Error::unavailable("machine_offline", "The machine is offline.\nConnection refused.")
            .remedy("Start its service.\nThen retry this request.")
            .next("cozy machine ls")
            .next("cozy doctor");
        error.cause = Some("connection_refused".into());
        error.retry_after_s = Some(5);
        let text = human_error(&error);
        assert_eq!(text, "error[machine_offline]: The machine is offline.\n  Connection refused.\ncause: connection_refused\nhint: try again after 5 seconds\nhint: Start its service.\n  Then retry this request.\nnext: cozy machine ls\nnext: cozy doctor\n");
        assert!(!text.contains("\\n"));
        assert_eq!(error.exit_code(), api::error::exit_code::UNAVAILABLE);
    }

    #[test]
    fn help_remedies_are_commands_and_duplicate_next_lines_are_omitted() {
        let error = Error::new(api::error::Kind::Usage, "usage", "unrecognized subcommand 'ls'")
            .remedy("cozy --help")
            .next("cozy --help");
        assert_eq!(human_error(&error), "error[usage]: unrecognized subcommand 'ls'\nnext: cozy --help\n");
        assert_eq!(error.exit_code(), 2);
    }

    #[test]
    fn structured_errors_keep_multiline_remedies_and_backend_details() {
        let mut error = Error::unavailable("machine_offline", "The machine is offline.\nConnection refused.")
            .remedy("Start its service.\nThen retry this request.")
            .next("cozy machine ls");
        error.cause = Some("connection_refused".into());
        error.retry_after_s = Some(5);
        error.metadata = Some(json!({"machine": "test", "detail": "first\nsecond"}));
        let envelope = Envelope { error: error.clone() };
        let serialized = serde_json::to_string(&envelope).unwrap();
        let restored: Envelope = serde_json::from_str(&serialized).unwrap();
        assert_eq!(restored.error, error);
        assert!(serialized.contains("\\n"));
        assert!(!human_error(&error).contains("metadata"));
    }

    #[test]
    fn toon_propagates_encoding_errors_instead_of_swallowing() {
        struct Unserializable;
        impl serde::Serialize for Unserializable {
            fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("cannot serialize"))
            }
        }
        let error = super::toon(&Unserializable).unwrap_err();
        assert_eq!(error.code, "output_encoding");
    }

    #[test]
    fn json_and_ndjson_always_emit_compact_single_line_and_typed_events() {
        let doc = json!({"a": 1, "nested": {"b": [1, 2]}});
        let line = super::format_json(&doc);
        assert!(!line.contains('\n'));
        assert_eq!(serde_json::from_str::<Value>(&line).unwrap(), doc);

        let typed = super::format_ndjson(&super::TypedEvent {
            kind: "machine.log",
            payload: json!({"machine": "local", "log": "engine", "text": "ready"}),
        });
        assert!(!typed.contains('\n'));
        let parsed: Value = serde_json::from_str(&typed).unwrap();
        assert_eq!(parsed["type"], "machine.log");
        assert_eq!(parsed["machine"], "local");
        assert_eq!(parsed["text"], "ready");
    }

    #[test]
    fn write_ndjson_handles_closed_pipe_and_reports_other_write_errors() {
        let event = super::TypedEvent {
            kind: "run.progress",
            payload: json!({"step": 1}),
        };
        let mut bytes = Vec::new();
        assert_eq!(super::write_ndjson(&event, &mut bytes).unwrap(), super::StdoutState::Open);
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.ends_with('\n'));
        assert_eq!(serde_json::from_str::<Value>(text.trim()).unwrap()["type"], "run.progress");

        let (reader, mut writer) = std::io::pipe().unwrap();
        drop(reader);
        assert_eq!(super::write_ndjson(&event, &mut writer).unwrap(), super::StdoutState::Closed);

        let mut buffered = std::io::BufWriter::with_capacity(65536, writer);
        assert_eq!(super::write_ndjson(&event, &mut buffered).unwrap(), super::StdoutState::Closed);

        let mut full_device = &mut [][..];
        assert_eq!(super::write_ndjson(&event, &mut full_device).unwrap_err().code, "stdout_write");
    }
}
