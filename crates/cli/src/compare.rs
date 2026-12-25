//! A comparison is a read of completed takes in one project snapshot. The link carries only
//! stable take ids, file digests and source times. It cannot select or approve a replacement.
use std::{collections::BTreeSet, io::Write, process::ExitCode};

use api::{
    calcifer::node::Nodes,
    error::{Error, Kind},
};
use serde_json::{Value, json};
use url::form_urlencoded;

use crate::{Context, calcifer_client::path, open, output, project};

#[derive(clap::Args, Debug)]
#[command(
    after_help = "The first take is the guide. Play the common interval, or jump to any listed source time to see gaps. Frame labels use nominal fps. With --json, print the link and take metadata without opening a browser. Add --full for saved fields and output digests.\n\nExamples\n  cozy compare shot_1.1 shot_1.3\n  cozy compare guide.1 shot_1.3 detail.2 --at 1,2.5s --json"
)]
pub(crate) struct Args {
    /// Two or three completed takes, from the same node or different nodes.
    #[arg(value_name = "NAME.N", num_args = 2..=3, required = true, value_parser = pin)]
    takes: Vec<Pin>,
    /// Source seconds from the start of every take. Up to 64 comma-separated times.
    #[arg(long, value_name = "SECONDS", value_delimiter = ',', value_parser = seconds, default_value = "0")]
    at: Vec<f64>,
}

#[derive(Clone, Debug)]
struct Pin {
    name: String,
    number: u32,
}

fn pin(text: &str) -> Result<Pin, String> {
    let invalid = || format!("Expected a pinned take like shot_1.2, got {text}");
    let (name, number) = text.rsplit_once('.').ok_or_else(invalid)?;
    if name.is_empty()
        || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
        || !number.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(invalid());
    }
    let number = number.parse::<u32>().ok().filter(|n| *n > 0).ok_or_else(invalid)?;
    Ok(Pin {
        name: name.to_owned(),
        number,
    })
}

fn seconds(text: &str) -> Result<f64, String> {
    let raw = text.strip_suffix('s').unwrap_or(text);
    raw.parse::<f64>()
        .ok()
        .filter(|n| n.is_finite() && raw.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
        .ok_or_else(|| format!("Expected non-negative source seconds such as 2.5s, got {text}"))
}

// Match the public node reader's spelling rules. Use its canonical name in the result.
fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn take_of(nodes: &Nodes, pin: &Pin) -> Result<Value, Error> {
    let key = name_key(&pin.name);
    let missing = || {
        Error::not_found(
            "compare_take_missing",
            format!("No completed take {}.{}", pin.name, pin.number),
        )
        .next(format!("cozy get {} --takes", pin.name))
    };
    let (name, node) = nodes
        .nodes
        .iter()
        .find(|(name, _)| name_key(name) == key)
        .ok_or_else(missing)?;
    let mut take = node["takes"]
        .as_array()
        .and_then(|rows| rows.iter().find(|row| row["number"] == pin.number && row["state"] == "done"))
        .cloned()
        .ok_or_else(missing)?;
    let label = format!("{name}.{}", pin.number);
    if !matches!(take["media"].as_str(), Some("image" | "video")) {
        return Err(Error::new(
            Kind::Validation,
            "compare_media",
            format!("{label} needs a video or image file"),
        )
        .next(format!("cozy get {label}")));
    }
    if take["availability"] != "local" || !take["sha256"].is_string() || take["id"].as_str().is_none_or(str::is_empty) {
        return Err(Error::new(
            Kind::Unavailable,
            "compare_not_local",
            format!("{label} has no local file with a stable take id"),
        )
        .next(format!("cozy get {label}")));
    }
    take["take"] = json!(label);
    take["approved"] = json!(node["approved"] == pin.number);
    Ok(take)
}

fn duration(take: &Value) -> Option<f64> {
    take["duration_ms"]
        .as_f64()
        .map(|ms| ms / 1000.0)
        .or_else(|| Some(take["frames"].as_f64()? / take["fps"].as_f64()?))
        .filter(|d| d.is_finite() && *d > 0.0)
}

/// Source times are zero based, end exclusive. A still holds throughout, and a missing
/// measurement stays unknown. Nominal fps cannot identify a VFR frame exactly.
fn position(take: &Value, at: f64) -> Value {
    let still = take["media"] == "image";
    let gap = if still {
        Some(false)
    } else {
        duration(take).map(|end| at >= end)
    };
    let frame = take["fps"]
        .as_f64()
        .filter(|_| !still && gap == Some(false))
        .map(|fps| (at * fps + 1e-8).floor() as u64)
        .filter(|frame| take["frames"].as_u64().is_none_or(|count| *frame < count));
    json!({"take": take["take"], "gap": gap, "nominal_frame": frame})
}

fn comparison(nodes: &Nodes, args: &Args, project_url: &str) -> Result<Value, Error> {
    let mut query = form_urlencoded::Serializer::new(String::new());
    let mut ids = BTreeSet::new();
    let mut takes = vec![];
    for pin in &args.takes {
        let take = take_of(nodes, pin)?;
        let id = take["id"].as_str().expect("checked take id");
        if !ids.insert(id.to_owned()) {
            return Err(Error::new(
                Kind::Usage,
                "compare_duplicate",
                format!("{} is listed twice", take["take"].as_str().unwrap_or_default()),
            )
            .next("cozy compare --help"));
        }
        query.append_pair("compare", id);
        query.append_pair("sha256", take["sha256"].as_str().expect("checked file digest"));
        takes.push(take);
    }
    let ends: Option<Vec<f64>> = takes.iter().filter(|t| t["media"] == "video").map(duration).collect();
    let common_end = ends.and_then(|values| values.into_iter().reduce(f64::min));
    let samples: Vec<_> = args
        .at
        .iter()
        .map(|&time| {
            query.append_pair("at", &time.to_string());
            json!({"time_s": time, "positions": takes.iter().map(|take| position(take, time)).collect::<Vec<_>>()})
        })
        .collect();
    Ok(json!({
        "url": format!("{project_url}?{}", query.finish()),
        "rev": nodes.rev,
        "alignment": "source",
        "common_end_s": common_end,
        "framing": "contain",
        "takes": takes,
        "samples": samples,
        "warnings": nodes.warnings,
    }))
}

fn write_output(json: bool, result: &Value, out: &mut impl Write) -> Result<(), Error> {
    let written = if json {
        writeln!(out, "{}", output::format_json(result))
    } else {
        let url = result["url"].as_str().expect("comparison URL");
        output::Record::new().field("url", url).write(out)
    };
    output::stdout_result(written.and_then(|()| out.flush())).map_err(|error| {
        Error::new(
            Kind::Internal,
            "stdout_write",
            format!("Could not write the comparison output: {error}"),
        )
    })
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    if args.at.len() > 64 {
        return Err(Error::new(Kind::Usage, "compare_times", "Choose at most 64 source times").next("cozy compare --help"));
    }
    let project = project::identity(ctx).await?;
    let client = ctx.calcifer().await?;
    // Asking the node map for a.1,a.2 would leave only one row under a. Read all takes
    // of each requested node once, then select the exact numbers in the caller's order.
    let names = args
        .takes
        .iter()
        .map(|pin| pin.name.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>()
        .join(",");
    let nodes: Nodes = client
        .get_query(
            &path(&["v1", "projects", &project.id, "nodes"]),
            &[
                ("names", names.as_str()),
                ("takes", "true"),
                ("full", if ctx.full { "true" } else { "false" }),
            ],
        )
        .await?;
    let result = comparison(&nodes, &args, &open::project_url(&client, &project.code)?)?;
    if !ctx.json {
        for warning in &nodes.warnings {
            output::warn(warning);
        }
        let url = result["url"].as_str().expect("comparison URL");
        if let Err(why) = open::open_browser(ctx, url).await {
            output::warn(&format!(
                "Could not open a private browser window ({why}). Open the link in one."
            ));
        }
    }
    match write_output(ctx.json, &result, &mut anstream::stdout().lock()) {
        // The usual JSON refusal uses stdout, which has just failed.
        Err(error) if ctx.json && error.code == "stdout_write" => Ok(output::refuse(false, &error)),
        Err(error) => Err(error),
        Ok(()) => Ok(ExitCode::SUCCESS),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    fn rows() -> Nodes {
        serde_json::from_value(json!({"rev":"r", "nodes":{"Shot_1":{"approved":1, "takes":[
            {"number":1, "state":"done", "media":"video", "availability":"local", "id":"a", "sha256":"sha256:one", "duration_ms":8000, "fps":24},
            {"number":2, "state":"done", "media":"video", "availability":"local", "id":"b", "sha256":"sha256:two", "duration_ms":1000, "fps":30}
        ]}}})).unwrap()
    }

    #[test]
    fn two_versions_in_caller_order_with_an_exclusive_end_and_stable_pins() {
        let args = Cli::try_parse_from(["compare", "shot-1.2", "Shot_1.1", "--at", "1,7.92s"])
            .unwrap()
            .args;
        let result = comparison(&rows(), &args, "http://127.0.0.1/p/project").unwrap();
        assert_eq!(result["takes"][0]["take"], "Shot_1.2");
        assert_eq!(result["takes"][1]["approved"], true);
        assert_eq!(result["common_end_s"], 1.0);
        assert_eq!(result["samples"][0]["positions"][0]["gap"], true);
        assert!(result["samples"][0]["positions"][0]["nominal_frame"].is_null());
        assert_eq!(result["samples"][1]["positions"][1]["nominal_frame"], 190);
        let url = url::Url::parse(result["url"].as_str().unwrap()).unwrap();
        assert_eq!(
            url.query(),
            Some("compare=b&sha256=sha256%3Atwo&compare=a&sha256=sha256%3Aone&at=1&at=7.92")
        );
    }

    #[test]
    fn reject_unpinned_duplicate_missing_remote_and_unknown_seconds() {
        for text in ["name", "name.0", "name.2.3", "a,b.1"] {
            assert!(pin(text).is_err());
        }
        for text in ["-1", "NaN", "infs", "2m", "", "0:03"] {
            assert!(seconds(text).is_err());
        }
        for (second, code) in [
            ("Shot_1.1", "compare_duplicate"),
            ("Shot_1.4", "compare_take_missing"),
            ("Shot_1.2", "compare_not_local"),
        ] {
            let args = Cli::try_parse_from(["compare", "Shot_1.1", second]).unwrap().args;
            let mut nodes = rows();
            nodes.nodes["Shot_1"]["takes"][1]["availability"] = json!("remote");
            let err = comparison(&nodes, &args, "url").unwrap_err();
            assert_eq!(err.code, code);
            if code == "compare_duplicate" {
                assert_eq!(err.message, "Shot_1.1 is listed twice");
            }
        }
    }

    #[test]
    fn closed_pipe_stops_cleanly_and_other_write_errors_propagate() {
        let args = Cli::try_parse_from(["compare", "Shot_1.1", "Shot_1.2"]).unwrap().args;
        let result = comparison(&rows(), &args, "http://127.0.0.1/p/project").unwrap();
        for json in [false, true] {
            let mut bytes = Vec::new();
            write_output(json, &result, &mut bytes).unwrap();
            let text = String::from_utf8(bytes).unwrap();
            if json {
                assert_eq!(serde_json::from_str::<Value>(text.trim()).unwrap(), result);
                assert_eq!(text.matches('\n').count(), 1);
            } else {
                assert!(text.contains(result["url"].as_str().unwrap()));
            }

            let (reader, mut writer) = std::io::pipe().unwrap();
            drop(reader);
            write_output(json, &result, &mut writer).unwrap();

            // A buffered writer sees the closed reader only on flush.
            let mut buffered = std::io::BufWriter::with_capacity(65536, writer);
            write_output(json, &result, &mut buffered).unwrap();

            let mut full_device = &mut [][..];
            let err = write_output(json, &result, &mut full_device).unwrap_err();
            assert_eq!(err.code, "stdout_write");
            assert_eq!(err.kind, Kind::Internal);
        }
    }
}
