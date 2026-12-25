//! Project video-node resolution and opt-in `video_timeline` draft application via `cozy` CLI.
//! Never submits renders or mutates anything unless `--apply` is explicitly passed.

use std::fs::File;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use strassen_media::timeline::Timeline;

use crate::brief::name_key;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedVideoNode {
    pub(crate) canonical_name: String,
    pub(crate) rev: String,
    pub(crate) take_number: u32,
    pub(crate) take_id: Option<String>,
    pub(crate) sha256: String,
    pub(crate) local_file: Option<PathBuf>,
}

/// Compute `sha256:<64-hex>` of a local file using streaming SHA-256.
pub(crate) fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        File::open(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
}

fn find_node_entry<'a>(
    root: &'a Value,
    requested: &str,
) -> Result<(&'a str, &'a Value), String> {
    let nodes = root
        .get("nodes")
        .and_then(Value::as_object)
        .ok_or("Unexpected `cozy get` JSON: missing `nodes` object.")?;
    if let Some((name, node)) = nodes.get_key_value(requested) {
        return Ok((name.as_str(), node));
    }
    let wanted = name_key(requested);
    nodes
        .iter()
        .find(|(name, _)| name_key(name) == wanted)
        .map(|(name, node)| (name.as_str(), node))
        .ok_or_else(|| format!("Video node `{requested}` was not found in the current project."))
}

/// Parse the JSON returned by `cozy get <Node> --takes --json` into a pinned video take.
pub(crate) fn parse_video_node_json(
    root: &Value,
    requested_name: &str,
    requested_version: Option<u32>,
) -> Result<ResolvedVideoNode, String> {
    let (canonical, node) = find_node_entry(root, requested_name)?;
    let kind = node.get("kind").and_then(Value::as_str).unwrap_or_default();
    if kind != "video" {
        return Err(format!(
            "Node `{canonical}` is kind `{kind}`, expected a `video` node."
        ));
    }
    let rev = node
        .get("rev")
        .and_then(Value::as_str)
        .or_else(|| root.get("rev").and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("Node `{canonical}` is missing a revision (`rev`)."))?
        .to_owned();

    let takes = node
        .get("takes")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Video node `{canonical}` has no takes."))?;

    let done_takes: Vec<&Value> = takes
        .iter()
        .filter(|t| t.get("state").and_then(Value::as_str) == Some("done"))
        .collect();
    if done_takes.is_empty() {
        return Err(format!(
            "Video node `{canonical}` has no completed take to inspect."
        ));
    }

    let approved_num = node
        .get("approved")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok());

    let selected = if let Some(ver) = requested_version {
        done_takes
            .iter()
            .copied()
            .find(|t| t.get("number").and_then(Value::as_u64) == Some(u64::from(ver)))
            .ok_or_else(|| {
                format!("Take {ver} of video node `{canonical}` does not exist or is not completed.")
            })?
    } else if let Some(app) = approved_num {
        done_takes
            .iter()
            .copied()
            .find(|t| t.get("number").and_then(Value::as_u64) == Some(u64::from(app)))
            .ok_or_else(|| {
                format!("Approved take {app} of video node `{canonical}` is not available.")
            })?
    } else {
        done_takes
            .iter()
            .copied()
            .max_by_key(|t| t.get("number").and_then(Value::as_u64).unwrap_or(0))
            .ok_or_else(|| format!("Video node `{canonical}` has no completed take."))?
    };

    let take_number = selected
        .get("number")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| format!("Selected take on `{canonical}` has no take number."))?;
    let sha256 = selected
        .get("sha256")
        .and_then(Value::as_str)
        .filter(|s| {
            s.strip_prefix("sha256:").is_some_and(|hex_part| {
                hex_part.len() == 64
                    && hex_part
                        .bytes()
                        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            })
        })
        .ok_or_else(|| {
            format!("Take {take_number} of `{canonical}` is missing a valid `sha256:` digest.")
        })?
        .to_owned();
    let take_id = selected
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let local_file = selected
        .get("file")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);

    Ok(ResolvedVideoNode {
        canonical_name: canonical.to_owned(),
        rev,
        take_number,
        take_id,
        sha256,
        local_file,
    })
}

/// Fetch a video node and its takes from the current Cozy project via `cozy get`.
pub(crate) fn fetch_video_node(
    node_name: &str,
    version: Option<u32>,
) -> Result<ResolvedVideoNode, String> {
    let output = Command::new("cozy")
        .args(["get", "--takes", "--json", "--", node_name])
        .output()
        .map_err(|e| format!("Could not run `cozy get`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "`cozy get {node_name} --takes --json` failed: {}{}",
            stderr.trim(),
            if stderr.trim().is_empty() {
                stdout.trim()
            } else {
                ""
            }
        ));
    }
    let root: Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Invalid JSON from `cozy get {node_name}`: {e}"))?;
    parse_video_node_json(&root, node_name, version)
}

/// Fetch `(canonical_name, rev)` for an existing target video node when `--apply` targets
/// a different video node than the source clip.
pub(crate) fn fetch_target_video_node_rev(node_name: &str) -> Result<(String, String), String> {
    let output = Command::new("cozy")
        .args(["get", "--json", "--", node_name])
        .output()
        .map_err(|e| format!("Could not run `cozy get`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "`cozy get {node_name} --json` failed: {}{}",
            stderr.trim(),
            if stderr.trim().is_empty() {
                stdout.trim()
            } else {
                ""
            }
        ));
    }
    let root: Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Invalid JSON from `cozy get {node_name}`: {e}"))?;
    let (canonical, node) = find_node_entry(&root, node_name)?;
    let kind = node.get("kind").and_then(Value::as_str).unwrap_or_default();
    if kind != "video" {
        return Err(format!(
            "Target node `{canonical}` is kind `{kind}`, expected a `video` node."
        ));
    }
    let rev = node
        .get("rev")
        .and_then(Value::as_str)
        .or_else(|| root.get("rev").and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("Target node `{canonical}` is missing a revision (`rev`)."))?
        .to_owned();
    Ok((canonical.to_owned(), rev))
}

/// Build the minimal `cozy apply -f -` JSON map to write `video_timeline` onto `canonical_name`.
pub(crate) fn build_apply_payload(
    canonical_name: &str,
    rev: &str,
    timeline: &Timeline,
) -> Result<Value, String> {
    timeline
        .validate()
        .map_err(|e| format!("Refusing to apply invalid video_timeline: {e}"))?;
    let mut node_patch = Map::new();
    node_patch.insert("rev".to_owned(), json!(rev));
    node_patch.insert(
        "video_timeline".to_owned(),
        serde_json::to_value(timeline).map_err(|e| e.to_string())?,
    );
    let mut doc = Map::new();
    doc.insert(canonical_name.to_owned(), Value::Object(node_patch));
    Ok(Value::Object(doc))
}

/// Write a validated `video_timeline` draft onto `<canonical_name>` via `cozy apply -f - --json`.
/// Never starts any render.
pub(crate) fn apply_timeline_draft(
    canonical_name: &str,
    rev: &str,
    timeline: &Timeline,
) -> Result<Value, String> {
    let payload = build_apply_payload(canonical_name, rev, timeline)?;
    let bytes = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
    let mut child = Command::new("cozy")
        .args(["apply", "-f", "-", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not run `cozy apply`: {e}"))?;
    if let Some(mut stdin) = child.stdin.take()
        && let Err(e) = stdin.write_all(&bytes)
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(format!("Failed writing to `cozy apply` stdin: {e}"));
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for `cozy apply`: {e}"))?;
    let parsed = serde_json::from_slice::<Value>(&output.stdout).ok();
    if !output.status.success()
        || parsed
            .as_ref()
            .and_then(|v| v.get("applied"))
            .and_then(Value::as_bool)
            != Some(true)
    {
        let detail = parsed
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_else(|| String::from_utf8_lossy(&output.stderr).trim().to_owned());
        return Err(format!(
            "`cozy apply` refused video_timeline update for `{canonical_name}`: {detail}"
        ));
    }
    Ok(parsed.unwrap_or_else(|| json!({ "applied": true })))
}
