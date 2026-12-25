//! What a call may retain: the disk's room, which is the real limit, and never less than the
//! ordinary working allowance or its installed callable's declared fixed output slots.
use crate::journal::InputFile;
use serde_json::Value;
use std::io;

pub(crate) const DEFAULT_BYTES: u64 = 256 << 20;

/// `room` is what a write may still take of the disk that holds the call's output. Model manifests
/// use their separate weights grant and contribute no asset capacity.
pub(crate) fn for_callable(interface: &Value, name: &str, room: u64) -> io::Result<u64> {
    let row = api::interface::entrypoint(interface, name)
        .ok_or_else(|| invalid("installed output callable is absent"))?;
    let declared = capacity(result(row), None, &|_, bound| bound.unwrap_or(DEFAULT_BYTES))?;
    Ok(declared.max(DEFAULT_BYTES).max(room))
}

/// Why a run ends that no memory is left for beside such files (`machine_memory_small`).
pub(crate) const NO_ROOM: &str = "This machine has too little memory left for this run: an encrypted project's files are only ever kept in memory here. Run it on one with more memory.";

fn result(function: &Value) -> &Value {
    api::interface::result(function).unwrap_or(&Value::Null)
}

/// About what a run's files take where they're kept in memory: its inputs (a `tree`'s own size), its videos' frames, and its outputs
/// as its call makes them and again as it hands them over. A picture has at most 4096 x 4096 pixels, a video four times those of what
/// the run reads, and anything else takes `DEFAULT_BYTES`. A declared bound only lowers that: the built-in functions' of 1 TiB is none.
pub(crate) fn files(function: &Value, payload: &Value, inputs: &[InputFile], tree: impl Fn(&InputFile) -> io::Result<u64>) -> io::Result<u64> {
    let (mut read, mut sampled) = (0u64, 0u64);
    for input in inputs {
        read = read.saturating_add(if input.media_type == api::tree::MEDIA { tree(input)? } else { input.length });
        if input.media_type.starts_with("video/") {
            sampled = sampled.saturating_add(frames(payload));
        }
    }
    let video = read.saturating_mul(4).max(DEFAULT_BYTES);
    let usual = |kind: &Value| match kind["asset"].as_str() {
        Some("image") => 4 * 4096 * 4096,
        Some("video") => video,
        _ => DEFAULT_BYTES,
    };
    let outputs = capacity(result(function), None, &|kind, bound| bound.unwrap_or(u64::MAX).min(usual(kind)))?;
    Ok(outputs.saturating_mul(2).saturating_add(read).saturating_add(sampled))
}

/// The frames sampled of a video (`Mp4Reader::sample_video_frames_rgb8`): 64 of 1024 x 1024 pixels, unless the request asks for others.
fn frames(payload: &Value) -> u64 {
    let asked = |name: &str, usual: u64, most: u64| payload.get(name).and_then(Value::as_u64).unwrap_or(usual).min(most);
    (asked("max_frames", 64, 768) * asked("max_edge", 1024, 4096).pow(2) * 3).min(2 << 30)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(media: &str, length: u64) -> InputFile {
        InputFile { input_id: "file".into(), digest: String::new(), length, media_type: media.into(), order: 0 }
    }

    #[test]
    fn a_runs_files_are_its_inputs_and_frames_and_its_outputs_twice() {
        const MIB: u64 = 1 << 20;
        let function = |kind: &str, bound: u64| serde_json::json!({"result": {"fields": [{"name": "file", "type": {"asset": kind}, "asset_bound": {"max_bytes": bound}}]}});
        let (video, picture, small, none) = (function("video", 1 << 40), function("image", 1 << 40), function("image", MIB), serde_json::json!({"result": {"fields": []}}));
        let inputs = [input("image/png", 5), input("video/mp4", 7), input(api::tree::MEDIA, 9)];
        let size = |function: &Value, payload: Value, inputs: &[InputFile]| files(function, &payload, inputs, |_| Ok(1000)).unwrap();
        assert_eq!(size(&video, Value::Null, &[]), 512 * MIB);
        assert_eq!(size(&video, Value::Null, &[input("video/mp4", 100 * MIB)]), (800 + 100 + 64 * 3) * MIB);
        assert_eq!((size(&picture, Value::Null, &[]), size(&small, Value::Null, &[])), (128 * MIB, 2 * MIB));
        assert_eq!(size(&none, Value::Null, &inputs), 5 + 7 + 64 * 3 * MIB + 1000);
        assert_eq!(size(&none, serde_json::json!({"max_frames": 8, "max_edge": 512}), &inputs[1..2]), 7 + 8 * 512 * 512 * 3);
    }

    /// cl-1585: a machine with 32 GB has 12 GB for one run's files.
    #[test]
    fn every_built_in_function_has_room_on_a_small_machine() {
        let inputs = [input("image/png", 20_000_000), input("video/mp4", 100_000_000)];
        let mut makes_files = 0;
        for builtin in api::builtins::BUILTINS {
            let interface = builtin.interface_value();
            for function in api::interface::entrypoints(&interface) {
                let size = |inputs: &[InputFile]| files(function, &Value::Null, inputs, |_| unreachable!()).unwrap();
                makes_files += usize::from(size(&[]) > 0);
                assert!(size(&inputs) <= 12_000_000_000, "{:?} takes {}", api::interface::name(function), size(&inputs));
            }
        }
        assert!(makes_files > 20, "{makes_files}");
    }
}

fn invalid(detail: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, detail)
}

fn bound(field: &Value) -> io::Result<Option<u64>> {
    match field
        .get("asset_bound")
        .and_then(|value| value.get("max_bytes"))
    {
        None => Ok(None),
        Some(value) => value
            .as_u64()
            .filter(|n| *n > 0)
            .map(Some)
            .ok_or_else(|| invalid("installed file max_bytes must be a positive integer")),
    }
}

fn sum(mut values: impl Iterator<Item = io::Result<u64>>) -> io::Result<u64> {
    values.try_fold(0u64, |total, value| {
        total
            .checked_add(value?)
            .ok_or_else(|| invalid("installed output byte capacity overflows"))
    })
}

/// What the files of a result `schema` take, `file` of each: its type and its declared bound.
fn capacity(schema: &Value, bytes: Option<u64>, file: &impl Fn(&Value, Option<u64>) -> u64) -> io::Result<u64> {
    if schema.get("asset").is_some() || schema.get("input").and_then(Value::as_str) == Some("tree")
    {
        return Ok(file(schema, bytes));
    }
    if let Some(fields) = schema.get("fields").and_then(Value::as_array) {
        return sum(fields
            .iter()
            .map(|field| capacity(&field["type"], bound(field)?, file)));
    }
    if let Some(branches) = schema.get("union").and_then(Value::as_array) {
        return branches
            .iter()
            .map(|branch| capacity(branch, bytes, file))
            .try_fold(0, |most, n| Ok(most.max(n?)));
    }
    if let Some(items) = schema.get("tuple").and_then(Value::as_array) {
        return sum(items.iter().map(|item| capacity(item, None, file)));
    }
    // An unbounded collection has no fixed cardinality to sum. Preserve its ordinary
    // aggregate allowance instead of multiplying a per-element bound by an invented count.
    if let Some(item) = schema.get("list") {
        return Ok(if capacity(item, None, file)? > 0 {
            DEFAULT_BYTES
        } else {
            0
        });
    }
    if let Some(mapping) = schema.get("map") {
        return Ok(if capacity(&mapping["value"], None, file)? > 0 {
            DEFAULT_BYTES
        } else {
            0
        });
    }
    Ok(0)
}
