//! Pure-Rust `tokio::net::TcpListener` HTTP/1.1 static server for `/home/fidika/cozy_v2/reports/`.
//!
//! Dynamically auto-discovers every report directory containing `index.html` (preserving all
//! `v010-*` reports) plus standalone `.html` reports, with strict path-traversal protection.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::{EvalError, Result};

/// Default reports root directory served by `cozy-eval bench serve`.
pub const DEFAULT_REPORTS_DIR: &str = "/home/fidika/cozy_v2/reports";

/// Discovered report entry shown on the server's dynamic index page.
#[derive(Debug, Clone)]
pub struct DiscoveredReport {
    pub name: String,
    pub href: String,
    pub kind: &'static str,
    pub modified_epoch_s: u64,
}

/// Auto-discover all report directories containing `index.html` and top-level `.html` reports
/// inside `reports_dir`, sorted newest-first.
pub fn discover_reports(reports_dir: &Path) -> Result<Vec<DiscoveredReport>> {
    let mut entries = Vec::new();
    if !reports_dir.is_dir() {
        return Ok(entries);
    }
    for entry in fs::read_dir(reports_dir)?.flatten() {
        let path = entry.path();
        let Some(name) = entry.file_name().into_string().ok() else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() && path.join("index.html").is_file() {
            let mtime = modified_secs(&path.join("index.html"));
            entries.push(DiscoveredReport {
                href: format!("/{name}/"),
                name,
                kind: "bundle",
                modified_epoch_s: mtime,
            });
        } else if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("html"))
        {
            let mtime = modified_secs(&path);
            entries.push(DiscoveredReport {
                href: format!("/{name}"),
                name,
                kind: "html",
                modified_epoch_s: mtime,
            });
        }
    }
    entries.sort_by(|a, b| {
        b.modified_epoch_s
            .cmp(&a.modified_epoch_s)
            .then_with(|| a.name.cmp(&b.name))
    });
    Ok(entries)
}

/// Start a blocking pure-Rust Tokio HTTP/1.1 static server for `reports_dir` on `bind:port`.
pub fn serve_reports(reports_dir: &Path, bind: &str, port: u16) -> Result<()> {
    fs::create_dir_all(reports_dir)?;
    let canonical_root = Arc::new(fs::canonicalize(reports_dir)?);
    let addr = format!("{bind}:{port}");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| EvalError::Runner(format!("failed to start tokio runtime: {e}")))?;

    let res: Result<()> = rt.block_on(async move {
        let listener = TcpListener::bind(&addr)
            .await
            .map_err(|e| EvalError::Runner(format!("failed to bind {addr}: {e}")))?;
        eprintln!(
            "Serving Cozy benchmark reports from {} at http://{addr}/",
            canonical_root.display()
        );
        loop {
            let (stream, _peer) = listener.accept().await?;
            let root = Arc::clone(&canonical_root);
            tokio::spawn(async move {
                let _ = handle_connection(stream, &root).await;
            });
        }
    });
    res
}

async fn handle_connection(mut stream: TcpStream, root: &Path) -> std::io::Result<()> {
    let mut buf = [0u8; 8192];
    let n = match tokio::time::timeout(Duration::from_secs(10), stream.read(&mut buf)).await {
        Ok(Ok(n)) if n > 0 => n,
        _ => return Ok(()),
    };
    let req_text = String::from_utf8_lossy(&buf[..n]);
    let Some(first_line) = req_text.lines().next() else {
        return Ok(());
    };
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");

    if method != "GET" && method != "HEAD" {
        return write_response(
            &mut stream,
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            b"Method Not Allowed",
            method == "HEAD",
        )
        .await;
    }

    let path_only = raw_target.split('?').next().unwrap_or("/");
    let decoded = percent_decode(path_only);

    if decoded == "/" || decoded == "/index.html" {
        let reports = discover_reports(root).unwrap_or_default();
        let html = render_index_html(root, &reports);
        return write_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            html.as_bytes(),
            method == "HEAD",
        )
        .await;
    }

    if decoded == "/favicon.ico" {
        return write_response(&mut stream, "204 No Content", "image/x-icon", b"", true).await;
    }

    let Some(safe_path) = resolve_safe_path(root, &decoded) else {
        return write_response(
            &mut stream,
            "403 Forbidden",
            "text/plain; charset=utf-8",
            b"Forbidden",
            method == "HEAD",
        )
        .await;
    };

    let target_file = if safe_path.is_dir() {
        if !decoded.ends_with('/') {
            let loc = format!("{path_only}/");
            let header = format!(
                "HTTP/1.1 301 Moved Permanently\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(header.as_bytes()).await?;
            return Ok(());
        }
        safe_path.join("index.html")
    } else {
        safe_path
    };

    if !target_file.is_file() {
        return write_response(
            &mut stream,
            "404 Not Found",
            "text/plain; charset=utf-8",
            b"Not Found",
            method == "HEAD",
        )
        .await;
    }

    let Ok(canonical_target) = fs::canonicalize(&target_file) else {
        return write_response(
            &mut stream,
            "404 Not Found",
            "text/plain; charset=utf-8",
            b"Not Found",
            method == "HEAD",
        )
        .await;
    };
    if !canonical_target.starts_with(root) {
        return write_response(
            &mut stream,
            "403 Forbidden",
            "text/plain; charset=utf-8",
            b"Forbidden",
            method == "HEAD",
        )
        .await;
    }

    let mime = content_type_for(&canonical_target);
    match tokio::fs::read(&canonical_target).await {
        Ok(bytes) => {
            write_response(&mut stream, "200 OK", mime, &bytes, method == "HEAD").await
        }
        Err(_) => {
            write_response(
                &mut stream,
                "500 Internal Server Error",
                "text/plain; charset=utf-8",
                b"Failed to read file",
                method == "HEAD",
            )
            .await
        }
    }
}

async fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
) -> std::io::Result<()> {
    let headers = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(headers.as_bytes()).await?;
    if !head_only && !body.is_empty() {
        stream.write_all(body).await?;
    }
    stream.flush().await
}

fn resolve_safe_path(root: &Path, decoded_url_path: &str) -> Option<PathBuf> {
    if decoded_url_path.contains('\0') || decoded_url_path.contains('\\') {
        return None;
    }
    let rel = decoded_url_path.trim_start_matches('/');
    let mut joined = root.to_path_buf();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(part) => joined.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(joined)
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn content_type_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("svg") => "image/svg+xml",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("css") => "text/css; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("md") => "text/markdown; charset=utf-8",
        Some("txt" | "log") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn modified_secs(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        })
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_index_html(root: &Path, reports: &[DiscoveredReport]) -> String {
    let mut rows = String::new();
    for r in reports {
        let name = escape_html(&r.name);
        let href = escape_html(&r.href);
        let badge = if r.kind == "bundle" {
            "<span class=\"badge win\">report bundle</span>"
        } else {
            "<span class=\"badge neutral\">standalone html</span>"
        };
        rows.push_str(&format!(
            "<tr><td><a href=\"{href}\"><b>{name}</b></a></td><td>{badge}</td></tr>\n"
        ));
    }
    if rows.is_empty() {
        rows.push_str("<tr><td colspan=\"2\" class=\"muted\">No reports discovered yet.</td></tr>");
    }
    let root_esc = escape_html(&root.to_string_lossy());
    INDEX_HTML_TEMPLATE
        .replace("__ROOT__", &root_esc)
        .replace("__COUNT__", &reports.len().to_string())
        .replace("__ROWS__", &rows)
}

const INDEX_HTML_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Cozy Benchmark Reports</title>
<style>
body{margin:0;background:#0d1117;color:#e6edf7;font:14px/1.5 system-ui,-apple-system,sans-serif;padding:28px}
main{max-width:960px;margin:0 auto}
h1{margin:0 0 6px;font-size:22px}
.muted{color:#8fa1bd;font-size:12px;margin-bottom:20px}
table{width:100%;border-collapse:collapse;background:#151b26;border:1px solid #2a3548;border-radius:12px;overflow:hidden}
th,td{padding:12px 14px;border-bottom:1px solid #2a3548;text-align:left}
th{background:#1c2433;color:#8fa1bd;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
a{color:#68a9ff;text-decoration:none}
a:hover{text-decoration:underline}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700}
.badge.win{background:rgba(52,211,153,.15);color:#34d399;border:1px solid rgba(52,211,153,.4)}
.badge.neutral{background:#222c3f;color:#8fa1bd;border:1px solid #2a3548}
</style>
</head>
<body>
<main>
  <h1>Cozy Creator — Benchmark &amp; Checking Reports</h1>
  <div class="muted">Root: __ROOT__ &nbsp;·&nbsp; Auto-discovered __COUNT__ report(s)</div>
  <table>
    <thead><tr><th>Report</th><th>Type</th></tr></thead>
    <tbody>__ROWS__</tbody>
  </table>
</main>
</body>
</html>
"##;
