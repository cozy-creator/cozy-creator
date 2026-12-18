//! `cozy place`: read and arrange node positions on the current project's canvas via
//! `GET` and `PATCH /v1/projects/{id}/canvas`.
use std::{collections::BTreeMap, process::ExitCode};

use api::{
    calcifer::{
        node,
        project::{Canvas, CanvasPatch, CanvasPatched, Card, State},
    },
    error::{Error, Kind},
};
use serde_json::json;

use crate::{Context, calcifer_client::path, output};

const DEFAULT_COLS: usize = 4;
const DEFAULT_STEP_X: f64 = 420.0;
const DEFAULT_STEP_Y: f64 = 520.0;

const EXAMPLES: &str = "Examples
  cozy place                                  list current canvas positions
  cozy place mio 0 0                          place one node at (x, y)
  cozy place mio=0,0 vega=420,0 rhea=840,0    place several nodes in one edit
  cozy place --grid shot_01 shot_02 shot_03   arrange named nodes in a grid
  cozy place --grid --cols 5 --origin 0,600 shot_01 shot_02 ...
  cozy place --grid                           arrange all unattached nodes in a grid";

/// Read or arrange node positions on the canvas.
#[derive(clap::Args, Debug)]
#[command(after_help = EXAMPLES)]
pub(crate) struct Args {
    /// Arrange nodes in a grid (one atomic edit). With no names, arranges all unattached nodes.
    #[arg(long)]
    grid: bool,
    /// Number of columns for `--grid` (default 4, or computed from `--rows`).
    #[arg(long, value_name = "N", requires = "grid", conflicts_with = "rows")]
    cols: Option<usize>,
    /// Number of rows for `--grid` (derives column count from the node count).
    #[arg(long, value_name = "N", requires = "grid", conflicts_with = "cols")]
    rows: Option<usize>,
    /// Top-left `X,Y` origin for `--grid` (default `0,0`).
    #[arg(long, value_name = "X,Y", requires = "grid", allow_hyphen_values = true, value_parser = parse_origin)]
    origin: Option<(f64, f64)>,
    /// Horizontal spacing in canvas units between columns for `--grid` (default 420).
    #[arg(long, value_name = "PX", requires = "grid")]
    step_x: Option<f64>,
    /// Vertical spacing in canvas units between rows for `--grid` (default 520).
    #[arg(long, value_name = "PX", requires = "grid")]
    step_y: Option<f64>,
    /// Optional card width in canvas units to apply to every placed node.
    #[arg(long, value_name = "PX")]
    width: Option<f64>,
    /// Either `NAME X Y`, one or more `NAME=X,Y` placements, or (with `--grid`) node names in order.
    #[arg(value_name = "ARGS", allow_negative_numbers = true)]
    args: Vec<String>,
}

fn parse_origin(raw: &str) -> Result<(f64, f64), String> {
    parse_xy(raw).map_err(|msg| format!("invalid --origin {raw:?}: {msg}"))
}

fn parse_xy(raw: &str) -> Result<(f64, f64), String> {
    let (xs, ys) = raw
        .split_once(',')
        .ok_or_else(|| "expected X,Y (for example 0,0 or -400,200)".to_owned())?;
    let x: f64 = xs.trim().parse().map_err(|_| format!("invalid x coordinate {xs:?}"))?;
    let y: f64 = ys.trim().parse().map_err(|_| format!("invalid y coordinate {ys:?}"))?;
    if !x.is_finite() || !y.is_finite() {
        return Err("coordinates must be finite numbers".to_owned());
    }
    Ok((x, y))
}

fn parse_coord(raw: &str, axis: &str) -> Result<f64, Error> {
    let value: f64 = raw.trim().parse().map_err(|_| {
        Error::new(
            Kind::Usage,
            "place_invalid_coord",
            format!("invalid {axis} coordinate {raw:?}: expected a number"),
        )
        .next("cozy place --help")
    })?;
    if !value.is_finite() {
        return Err(Error::new(
            Kind::Usage,
            "place_invalid_coord",
            format!("{axis} coordinate must be finite"),
        ));
    }
    Ok(value)
}

fn canonical_key(name: &str) -> String {
    name.replace('-', "_").to_ascii_lowercase()
}

fn resolve_name(wanted: &str, known: &BTreeMap<String, String>) -> Result<String, Error> {
    if let Some(exact) = known.get(&canonical_key(wanted)) {
        return Ok(exact.clone());
    }
    let hint = node::near(wanted, known.values().map(String::as_str))
        .map(|near| format!(". Did you mean {near}?"))
        .unwrap_or_default();
    Err(Error::new(
        Kind::NotFound,
        "node_unknown",
        format!("this project has no node {wanted}{hint}"),
    )
    .next("cozy get"))
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    if let Some(w) = args.width
        && (!w.is_finite() || w <= 0.0)
    {
        return Err(Error::new(Kind::Usage, "place_invalid_width", "--width must be a positive number"));
    }
    let project_id = crate::project::identity(ctx).await?.id;
    let calcifer = ctx.calcifer().await?;
    let canvas_path = path(&["v1", "projects", &project_id, "canvas"]);
    let state: State = calcifer.get(&path(&["v1", "projects", &project_id])).await?;
    let current: Canvas = calcifer.get(&canvas_path).await?;

    let known: BTreeMap<String, String> = state
        .assets
        .iter()
        .map(|asset| (canonical_key(&asset.name), asset.name.clone()))
        .collect();

    // No args and not --grid -> read current positions.
    if !args.grid && args.args.is_empty() {
        return print_positions(ctx, &state, &current, None);
    }

    // Build target positions `(canonical_name, x, y)`.
    let placements: Vec<(String, f64, f64)> = if args.grid {
        build_grid(&args, &state.assets, &current, &known)?
    } else if args.args.iter().all(|a| a.contains('=')) {
        let mut out = Vec::with_capacity(args.args.len());
        for entry in &args.args {
            let Some((raw_name, raw_xy)) = entry.split_once('=') else {
                unreachable!("checked contains('=')");
            };
            let name = resolve_name(raw_name.trim(), &known)?;
            let (x, y) = parse_xy(raw_xy).map_err(|msg| {
                Error::new(Kind::Usage, "place_invalid_coord", format!("{entry}: {msg}"))
                    .next("cozy place --help")
            })?;
            out.push((name, x, y));
        }
        out
    } else if args.args.len() == 3 {
        let name = resolve_name(&args.args[0], &known)?;
        let x = parse_coord(&args.args[1], "x")?;
        let y = parse_coord(&args.args[2], "y")?;
        vec![(name, x, y)]
    } else if args.args.len() == 1 && args.width.is_none() {
        // Single node name with no coordinates -> read its current position.
        let name = resolve_name(&args.args[0], &known)?;
        return print_positions(ctx, &state, &current, Some(&name));
    } else {
        return Err(Error::new(
            Kind::Usage,
            "place_usage",
            "pass `NAME X Y`, `NAME=X,Y ...`, or `--grid [NAME ...]`",
        )
        .next("cozy place --help"));
    };

    if placements.is_empty() {
        output::nothing(ctx, "0 nodes to place");
        return Ok(ExitCode::SUCCESS);
    }

    let mut cards: BTreeMap<String, Option<Card>> = BTreeMap::new();
    let mut placed_cards: BTreeMap<String, Card> = BTreeMap::new();
    for (name, x, y) in &placements {
        let existing = current
            .cards
            .iter()
            .find(|(k, _)| canonical_key(k) == canonical_key(name))
            .map(|(_, card)| card);
        let card = Card {
            x: *x,
            y: *y,
            w: args.width.or_else(|| existing.and_then(|c| c.w)),
            attached_to: existing.and_then(|c| c.attached_to.clone()),
            collapsed: existing.is_some_and(|c| c.collapsed),
        };
        placed_cards.insert(name.clone(), card.clone());
        cards.insert(name.clone(), Some(card));
    }

    let patched: CanvasPatched = calcifer
        .patch(
            &canvas_path,
            &CanvasPatch {
                cards,
                placed: BTreeMap::new(),
            },
        )
        .await?;

    if ctx.json {
        output::json(&json!({
            "seq": patched.seq,
            "cards": placed_cards,
        }));
        return Ok(ExitCode::SUCCESS);
    }

    let mut table = output::Table::new(ctx, ["NAME", "X", "Y", "WIDTH"]);
    for (name, x, y) in &placements {
        let w = placed_cards
            .get(name)
            .and_then(|c| c.w)
            .map(fmt_num)
            .unwrap_or_default();
        table = table.row([name.clone(), fmt_num(*x), fmt_num(*y), w]);
    }
    table.print();
    output::say(
        ctx,
        &format!(
            "placed {} node{} (canvas seq {})",
            placements.len(),
            if placements.len() == 1 { "" } else { "s" },
            patched.seq
        ),
    );
    Ok(ExitCode::SUCCESS)
}

fn build_grid(
    args: &Args,
    assets: &[api::calcifer::project::Asset],
    current: &Canvas,
    known: &BTreeMap<String, String>,
) -> Result<Vec<(String, f64, f64)>, Error> {
    let names: Vec<String> = if args.args.is_empty() {
        let mut all: Vec<String> = assets
            .iter()
            .filter(|asset| {
                !current
                    .cards
                    .iter()
                    .any(|(k, c)| canonical_key(k) == canonical_key(&asset.name) && c.attached_to.is_some())
            })
            .map(|asset| asset.name.clone())
            .collect();
        all.sort_by(|a, b| {
            a.to_ascii_lowercase()
                .cmp(&b.to_ascii_lowercase())
                .then_with(|| a.cmp(b))
        });
        all
    } else {
        let mut resolved = Vec::with_capacity(args.args.len());
        for raw in &args.args {
            resolved.push(resolve_name(raw, known)?);
        }
        resolved
    };

    if names.is_empty() {
        return Ok(vec![]);
    }

    let cols = match (args.cols, args.rows) {
        (Some(0), _) => return Err(Error::new(Kind::Usage, "place_invalid_grid", "--cols must be at least 1")),
        (_, Some(0)) => return Err(Error::new(Kind::Usage, "place_invalid_grid", "--rows must be at least 1")),
        (Some(cols), _) => cols,
        (None, Some(rows)) => names.len().div_ceil(rows).max(1),
        (None, None) => DEFAULT_COLS.min(names.len()).max(1),
    };
    let step_x = args.step_x.unwrap_or(DEFAULT_STEP_X);
    let step_y = args.step_y.unwrap_or(DEFAULT_STEP_Y);
    if !step_x.is_finite() || step_x <= 0.0 || !step_y.is_finite() || step_y <= 0.0 {
        return Err(Error::new(
            Kind::Usage,
            "place_invalid_step",
            "--step-x and --step-y must be positive numbers",
        ));
    }
    let (ox, oy) = args.origin.unwrap_or((0.0, 0.0));
    Ok(names
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let col = i % cols;
            let row = i / cols;
            (name, ox + (col as f64) * step_x, oy + (row as f64) * step_y)
        })
        .collect())
}

fn print_positions(
    ctx: &Context,
    state: &State,
    current: &Canvas,
    only: Option<&str>,
) -> Result<ExitCode, Error> {
    let mut names: Vec<String> = match only {
        Some(name) => vec![name.to_owned()],
        None => state.assets.iter().map(|asset| asset.name.clone()).collect(),
    };
    names.sort_by(|a, b| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });

    if ctx.json {
        let cards: BTreeMap<&str, Option<&Card>> = names
            .iter()
            .map(|name| {
                let card = current
                    .cards
                    .iter()
                    .find(|(k, _)| canonical_key(k) == canonical_key(name))
                    .map(|(_, c)| c);
                (name.as_str(), card)
            })
            .collect();
        output::json(&json!({
            "seq": current.seq,
            "cards": cards,
        }));
        return Ok(ExitCode::SUCCESS);
    }

    if names.is_empty() {
        output::nothing(ctx, "0 nodes");
        return Ok(ExitCode::SUCCESS);
    }

    let mut table = output::Table::new(ctx, ["NAME", "X", "Y", "WIDTH", "ATTACHED"]);
    for name in &names {
        let card = current
            .cards
            .iter()
            .find(|(k, _)| canonical_key(k) == canonical_key(name))
            .map(|(_, c)| c);
        match card {
            Some(c) => {
                table = table.row([
                    name.clone(),
                    fmt_num(c.x),
                    fmt_num(c.y),
                    c.w.map(fmt_num).unwrap_or_default(),
                    c.attached_to.clone().unwrap_or_default(),
                ]);
            }
            None => {
                table = table.row([name.clone(), "—".to_owned(), "—".to_owned(), String::new(), String::new()]);
            }
        }
    }
    table.print();
    Ok(ExitCode::SUCCESS)
}

fn fmt_num(v: f64) -> String {
    let rounded = (v * 100.0).round() / 100.0 + 0.0;
    if rounded.fract() == 0.0 {
        format!("{rounded:.0}")
    } else {
        format!("{rounded}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn place_parses_single_negative_coords_batch_and_grid() {
        let single = Cli::try_parse_from(["place", "mio", "-400", "-200", "--width", "320"]).unwrap();
        assert!(!single.args.grid);
        assert_eq!(single.args.args, vec!["mio", "-400", "-200"]);
        assert_eq!(single.args.width, Some(320.0));

        let batch = Cli::try_parse_from(["place", "mio=0,0", "vega=-420,100"]).unwrap();
        assert_eq!(batch.args.args, vec!["mio=0,0", "vega=-420,100"]);

        let grid = Cli::try_parse_from([
            "place",
            "--grid",
            "--cols",
            "5",
            "--origin",
            "-100,250",
            "--step-x",
            "400",
            "--step-y",
            "500",
            "shot_01",
            "shot_02",
        ])
        .unwrap();
        assert!(grid.args.grid);
        assert_eq!(grid.args.cols, Some(5));
        assert_eq!(grid.args.origin, Some((-100.0, 250.0)));
        assert_eq!(grid.args.args, vec!["shot_01", "shot_02"]);
    }

    #[test]
    fn grid_computes_deterministic_coordinates() {
        let args = Cli::try_parse_from([
            "place", "--grid", "--cols", "2", "--origin", "100,200", "--step-x", "400", "--step-y", "500", "b", "a", "c",
        ])
        .unwrap()
        .args;
        let known = BTreeMap::from([
            ("a".to_owned(), "a".to_owned()),
            ("b".to_owned(), "b".to_owned()),
            ("c".to_owned(), "c".to_owned()),
        ]);
        let current = Canvas {
            seq: 0,
            cards: BTreeMap::new(),
        };
        let placed = build_grid(&args, &[], &current, &known).unwrap();
        assert_eq!(
            placed,
            vec![
                ("b".to_owned(), 100.0, 200.0),
                ("a".to_owned(), 500.0, 200.0),
                ("c".to_owned(), 100.0, 700.0),
            ]
        );
    }
}
