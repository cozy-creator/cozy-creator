//! The agent API (tracker design/agent-api.md): a project's nodes as a file, read whole with `cozy get`, written back with `cozy apply`,
//! the same merge shown by `cozy diff`, gone by `cozy delete`, and what a file can hold by `cozy explain`. One file of nodes, edited with
//! the agent's own editor; Calcifer merges each node against the rev it was read at, so a person's edits on the page meanwhile stand.
use std::{
    io::Write,
    path::{Path, PathBuf},
    process::ExitCode,
};

use api::{
    builtins,
    calcifer::{
        hub::{ModelDetail, ModelExpert},
        node::{self, Applied, Apply as ApplyAsk, Nodes},
        project::{Asset, AssetDeleted, Deleted, DeletedItem, Restored, State},
        tool::{
            self, CatalogTool, CatalogToolField, CatalogToolSlot, Tool, ToolCatalog, Tools,
        },
    },
    error::{Error, Kind},
    guides::{self, LineageGuide},
    model_ref::ModelRef,
};
use serde_json::{Map, Value, json};

use crate::{Context, calcifer_client::{Client, path}, output, run::mint_key, send::Sender};

mod yaml;

const GET: &str = "Examples
  cozy get                     one line per node
  cozy get shot_1 shot_2       each node's every field, as a file apply takes
  cozy get shot_1 --prompt-context prompt   inspect the saved rewrite input without running a model
  cozy get shot_1 --prompt-context prompt --full --json   exact messages for the prompt
  cozy get shot_1 --takes      every take, not only the approved, the newest and what's going
  cozy get shot_1.12           take 12 of it
  cozy get shot_1.12 --full --json   include its saved fields and output digests
  cozy get --all -o film.yaml  every node, into a file";

const EXPLAIN: &str = "Examples
  cozy explain --guide                  list all official model lineage prompt guides (offline)
  cozy explain --guide --live           sync latest official model lineage guides from TensorHub
  cozy explain --guide minimax-h3       what the prompt rewriter follows for a model, to write the whole prompt yourself (offline)
  cozy explain --guide sdxl:pony-v6     official prompt guide for one model lineage (offline)
  cozy explain --guide video-editing    offline editing workflow for people and agents
  cozy explain --catalog                unified expert catalog of tools, checkpoints, and LoRAs
  cozy explain --catalog --kind image   image tools, fine-tunes, and LoRAs with expert guidance
  cozy explain                          what a file holds, and the tools a node can be
  cozy explain video                    a video node, and the tools that make one
  cozy explain minimax-h3/generate      a tool's block: each field, model slot and loras
  cozy explain minimax-h3/generate.prompt
  cozy explain --schema > cozy.json     JSON Schema 2020-12 for any validator or editor";

/// List nodes, or print named nodes whole as a file.
#[derive(clap::Args, Debug)]
#[command(after_help = GET)]
pub(crate) struct Get {
    /// Nodes to print whole; `NAME.N` for take N of one. None: one line per node.
    #[arg(value_name = "NAME")]
    names: Vec<String>,
    /// Every node, whole.
    #[arg(long, conflicts_with = "names")]
    all: bool,
    /// Every take of each node.
    #[arg(long)]
    takes: bool,
    /// Write the nodes into FILE, as UTF-8 on every system, whole or not at all. Of an encrypted project it's a readable copy that a lock doesn't take away.
    #[arg(short = 'o', long = "output", value_name = "FILE", value_hint = clap::ValueHint::FilePath, conflicts_with = "prompt_context")]
    output: Option<PathBuf>,
    /// Read one saved prompt's rewrite context without inference. --full or --json includes exact messages.
    #[arg(long, value_name = "FIELD", requires = "names", conflicts_with_all = ["takes", "all"])]
    prompt_context: Option<String>,
    /// Inspect the Original draft or the current model's Enhanced draft. Defaults to what a render sends: Enhanced only when the box shows it and it isn't stale.
    #[arg(long, value_name = "SOURCE", requires = "prompt_context", value_parser = ["original", "enhanced"])]
    prompt_source: Option<String>,
}

/// What a file of nodes can hold: a kind, a tool's block, a field of it.
#[derive(clap::Args, Debug)]
#[command(after_help = EXPLAIN)]
pub(crate) struct Explain {
    /// Print an offline guide: omit the value to list all official model lineage guides, pass a model, a tool or a lineage (e.g. `minimax-h3`, `sdxl:pony-v6`), or `video-editing`.
    #[arg(
        long,
        value_name = "LINEAGE",
        num_args = 0..=1,
        default_missing_value = "",
        conflicts_with_all = ["path", "schema", "catalog", "kind"]
    )]
    pub(crate) guide: Option<String>,
    /// Sync the latest official lineage guides live from TensorHub (`GET /v1/guides`), falling back offline if unreachable.
    #[arg(long, requires = "guide")]
    pub(crate) live: bool,
    /// Print the unified expert catalog of tools, checkpoints, and LoRAs.
    #[arg(long, conflicts_with_all = ["path", "schema"])]
    pub(crate) catalog: bool,
    /// Filter `--catalog` to one media kind (`image`, `video`, or `audio`).
    #[arg(long, value_name = "KIND", value_parser = ["image", "video", "audio"], requires = "catalog")]
    pub(crate) kind: Option<String>,
    /// `image`, `video`, `audio`, `text`, `edit`; a tool's id; or a field of one, `TOOL.FIELD[.MEMBER]`.
    #[arg(value_name = "KIND|TOOL[.FIELD]")]
    path: Option<String>,
    /// JSON Schema 2020-12 instead of words.
    #[arg(long)]
    schema: bool,
}

const APPLY: &str = "Examples
  cozy get shot_2 -o shot_2.yaml      read it, edit it with any editor, then
  cozy apply -f shot_2.yaml           merge it in; the file is rewritten as it stands, with new revs
  cozy apply -f film.yaml --force-conflicts
  cozy get --all | cozy apply -f -    the merged nodes print on stdout; not in Windows PowerShell 5.1, whose pipe changes accents

Each node merges against its rev: what the file changed is written, what the project changed since stands, and a value both
changed is a conflict (words both edited merge unless the edits overlap). A new name makes a node; a take with only
`file: <path>` imports that file as its next take. Exit 0 applied, 1 refused (nothing written).";

const DIFF: &str = "Examples
  cozy diff -f shot_2.yaml

What `cozy apply -f` would change, its own merge with nothing written. Exit 0 no changes, 1 changes, 2 it would refuse.";

/// Merge a file of nodes into the project: one edit, which the page's Undo takes back.
#[derive(clap::Args, Debug)]
#[command(after_help = APPLY)]
pub(crate) struct Apply {
    /// The file: YAML or JSON, node name to node; `-` reads stdin.
    #[arg(short = 'f', long = "filename", value_name = "FILE", required = true)]
    file: PathBuf,
    /// Where both sides changed a value, keep the file's.
    #[arg(long)]
    force_conflicts: bool,
}

/// What `cozy apply -f` would change, written nowhere.
#[derive(clap::Args, Debug)]
#[command(after_help = DIFF)]
pub(crate) struct Diff {
    /// The file: YAML or JSON, node name to node; `-` reads stdin.
    #[arg(short = 'f', long = "filename", value_name = "FILE", required = true)]
    file: PathBuf,
}

/// Remove nodes: one edit, which the page's Undo or `cozy restore` brings back.
#[derive(clap::Args, Debug)]
pub(crate) struct Delete {
    #[arg(value_name = "NAME", required = true)]
    names: Vec<String>,
}

/// Bring deleted nodes back with their takes, or with no name list what still can come back.
#[derive(clap::Args, Debug)]
pub(crate) struct Restore {
    /// A deleted node, or `name.N` for its take N.
    #[arg(value_name = "NAME")]
    names: Vec<String>,
}

/// The project the current directory is, as its routes name it.
struct Project {
    id: String,
    calcifer: Client,
}

impl Project {
    async fn current(ctx: &Context) -> Result<Self, Error> {
        let id = crate::project::identity(ctx).await?.id;
        Ok(Self { id, calcifer: ctx.calcifer().await? })
    }

    fn at(&self, rest: &[&str]) -> String {
        path(&[["v1", "projects", self.id.as_str()].as_slice(), rest].concat())
    }
}

const PROMPT_CONTEXT_FIELDS: &[&str] = &[
    "name",
    "rev",
    "tool",
    "model_key",
    "profile_label",
    "lineage",
    "guide",
    "schema_source",
    "source",
    "supports_negative",
    "request.tool",
    "request.field",
    "request.prompt",
    "request.mode",
    "request.aspect_ratio",
    "request.supports_negative",
    "effective.negative_prompt",
    "preserve",
    "workflow",
    "expert",
];

fn write_prompt_context(
    ctx: &Context,
    context: &Value,
    name: &str,
    field: &str,
    prompt_source: Option<&str>,
    out: &mut impl Write,
) -> Result<ExitCode, Error> {
    let written = if ctx.json {
        let document = output::format_json(context);
        writeln!(out, "{document}")
    } else {
        let view = output::format_view(ctx, context, PROMPT_CONTEXT_FIELDS)?;
        writeln!(out, "{view}").and_then(|()| {
            if !ctx.full {
                let option = prompt_source
                    .map_or_else(String::new, |source| format!(" --prompt-source {source}"));
                let next =
                    format!("cozy get {name} --prompt-context {field}{option} --full --json");
                writeln!(out, "{}", output::next_line(&next))
            } else {
                Ok(())
            }
        })
    };
    output::stdout_result(written.and_then(|()| out.flush())).map_err(|error| {
        Error::internal(
            "stdout_write",
            format!("Could not write prompt context: {error}"),
        )
    })?;
    Ok(ExitCode::SUCCESS)
}

pub(crate) async fn get(ctx: &Context, args: Get) -> Result<ExitCode, Error> {
    if let Some(field) = args.prompt_context {
        let [name] = args.names.as_slice() else {
            return Err(Error::new(
                Kind::Usage,
                "prompt_context_node",
                "--prompt-context needs exactly one node",
            )
            .next("cozy get NAME --prompt-context FIELD"));
        };
        let project = Project::current(ctx).await?;
        let path = project.at(&["assets", name, "prompt-context"]);
        let source = args.prompt_source.as_deref().unwrap_or("active");
        let context: Value = project
            .calcifer
            .get_query(&path, &[("field", field.as_str()), ("source", source)])
            .await?;
        let result = write_prompt_context(
            ctx,
            &context,
            name,
            &field,
            args.prompt_source.as_deref(),
            &mut anstream::stdout().lock(),
        );
        return match result {
            // The usual JSON refusal uses stdout, which has just failed.
            Err(error) if ctx.json && error.code == "stdout_write" => {
                Ok(output::refuse(false, &error))
            }
            other => other,
        };
    }
    let project = Project::current(ctx).await?;
    if args.names.is_empty() && !args.all {
        if args.takes {
            return Err(Error::new(Kind::Usage, "takes_of_nothing", "--takes prints the takes of the nodes it names").next("cozy get NAME --takes"));
        }
        if args.output.is_some() {
            return Err(Error::new(Kind::Usage, "output_of_nothing", "-o writes the nodes it names").next("cozy get NAME -o FILE").next("cozy get --all -o FILE"));
        }
        return list(ctx, &project).await;
    }
    let mut query = vec![];
    if !args.names.is_empty() {
        query.push(("names", args.names.join(",")));
    }
    if args.takes {
        query.push(("takes", "true".to_owned()));
    }
    if ctx.full {
        query.push(("full", "true".to_owned()));
    }
    let nodes: Nodes = project.calcifer.get_query(&project.at(&["nodes"]), &query).await?;
    if ctx.json && args.output.is_none() {
        output::json(&nodes);
        return Ok(ExitCode::SUCCESS);
    }
    for warning in &nodes.warnings {
        output::warn(warning);
    }
    if let Some(file) = args.output.filter(|_| !nodes.nodes.is_empty()) {
        let text = match ctx.json {
            true => format!("{}\n", output::format_json(&nodes)),
            false => yaml::file(&nodes.nodes, &nodes.older),
        };
        let file = std::path::absolute(&file).unwrap_or(file);
        platform::durable::replace(&file, text.as_bytes(), 0o600).map_err(|why| Error::new(Kind::Unavailable, "file_unwritten", why.to_string()))?;
        output::say(ctx, &format!("wrote {}", file.display()));
        return Ok(ExitCode::SUCCESS);
    }
    if nodes.nodes.is_empty() {
        output::nothing(ctx, "0 nodes");
        output::next(ctx, &["cozy explain", "cozy apply -f <file>"]);
        return Ok(ExitCode::SUCCESS);
    }
    anstream::print!("{}", yaml::file(&nodes.nodes, &nodes.older));
    Ok(ExitCode::SUCCESS)
}

/// One line per node: its name, kind, tool, approved take and its newest take's state, sorted by name.
async fn list(ctx: &Context, project: &Project) -> Result<ExitCode, Error> {
    let mut state: State = project.calcifer.get(&project.at(&[])).await?;
    state.assets.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.name.cmp(&b.name))
    });
    let rows: Vec<Value> = state.assets.iter().map(|asset| json!({
        "name": asset.name,
        "kind": node::kind_of(&asset.kind, asset.tool.as_deref()),
        "tool": asset.tool,
        "approved": asset.approved,
        "latest": latest(asset),
    })).collect();
    if ctx.json {
        output::json(&json!({"nodes": rows}));
        return Ok(ExitCode::SUCCESS);
    }
    if rows.is_empty() {
        output::nothing(ctx, "0 nodes");
        output::next(ctx, &["cozy explain", "cozy apply -f <file>"]);
        return Ok(ExitCode::SUCCESS);
    }
    let mut table = output::Table::new(ctx, ["NAME", "KIND", "TOOL", "APPROVED", "LATEST"]);
    for row in &rows {
        let text = |key: &str| match &row[key] {
            Value::String(text) => text.clone(),
            Value::Number(number) => number.to_string(),
            _ => String::new(),
        };
        table = table.row([text("name"), text("kind"), text("tool"), text("approved"), text("latest")]);
    }
    table.print();
    output::next(ctx, &["cozy get <name>"]);
    Ok(ExitCode::SUCCESS)
}

/// Its newest take's state: what's going, else its last try failed, else its newest version, done.
fn latest(asset: &Asset) -> Option<String> {
    if asset.kind == "text" && asset.tool.is_none() {
        return None;
    }
    if let Some(take) = asset.takes.last() {
        return Some(if take.queued { "queued".to_owned() } else { "running".to_owned() });
    }
    if asset.failure.is_some() {
        return Some("failed".to_owned());
    }
    asset.prefixes.iter().filter(|prefix| prefix.failure.is_none()).map(|prefix| prefix.number).max().map(|number| format!("{number} done"))
}

/// The installable skill and the offline guide share a single source.
pub(crate) const EDITING_GUIDE: &str = include_str!("../../skills/cozy/SKILL.md");

pub(crate) async fn explain(ctx: &Context, args: Explain) -> Result<ExitCode, Error> {
    if let Some(guide) = args.guide.as_deref() {
        return explain_guide_live(ctx, guide).await;
    }
    if args.catalog {
        return explain_catalog(ctx, args.kind.as_deref()).await;
    }
    let calcifer = ctx.calcifer().await?;
    let project = crate::project::address(ctx).await.ok().map(|address| address.id);
    let tools = listed(&calcifer, project.as_deref(), None).await?;
    let Some(asked) = args.path.as_deref().map(str::trim).filter(|asked| !asked.is_empty()) else {
        if args.schema {
            output::json(&node::schema(&tools));
        } else if ctx.json {
            output::json(&explain_file_json(&tools));
        } else {
            print(&node::explain_file(&tools));
        }
        return Ok(ExitCode::SUCCESS);
    };
    if node::KINDS.contains(&asked) {
        let matching: Vec<Tool> = tools
            .into_iter()
            .filter_map(|mut tool| {
                if let Some(scoped_fields) = tool.kind_fields.get(asked).cloned() {
                    tool.makes = asked.to_owned();
                    tool.fields = scoped_fields;
                    return Some(tool);
                }
                (node::kind_of(&tool.makes, Some(&tool.id)) == asked).then_some(tool)
            })
            .collect();
        if args.schema {
            output::json(&node::schema(&matching));
        } else if ctx.json {
            output::json(&explain_kind_json(asked, &matching));
        } else {
            print(&node::explain_kind(asked, &matching));
        }
        return Ok(ExitCode::SUCCESS);
    }
    let (tool, fields) = match find(&tools, asked) {
        Some(found) => found,
        None => {
            // Not on your list: the Hub's, by its package.
            let package = node::plain(asked).split('/').rev().nth(1).unwrap_or(asked).to_owned();
            let searched = listed(&calcifer, project.as_deref(), Some(&package)).await?;
            match find(&searched, asked) {
                Some((tool, fields)) => (tool, fields),
                None => {
                    let known = tools.iter().map(|tool| tool.id.as_str()).chain(node::KINDS);
                    let said = match node::near(asked.split('.').next().unwrap_or(asked), known) {
                        Some(near) => format!("no tool or kind {asked}: did you mean {near}?"),
                        None => format!("no tool or kind {asked}"),
                    };
                    return Err(Error::new(Kind::NotFound, "explain_unknown", said).next("cozy explain"));
                }
            }
        }
    };
    if args.schema {
        let schema = match fields.as_slice() {
            [] => node::block_schema(&tool),
            [field, rest @ ..] => {
                let mut at = tool.fields.iter().find(|held| held.field == *field);
                for step in rest {
                    at = at.and_then(|field| field.members.iter().find(|member| member.field == *step));
                }
                match at {
                    Some(field) => node::field_schema(field),
                    None => return Err(Error::new(Kind::NotFound, "explain_unknown", node::explain_tool(&tool, &fields).err().unwrap_or_default()).next(format!("cozy explain {}", tool.id))),
                }
            }
        };
        output::json(&schema);
        return Ok(ExitCode::SUCCESS);
    }
    let expert = if fields.is_empty() {
        fetch_tool_expert(&calcifer, ctx.hub().as_str(), &tool).await
    } else {
        None
    };
    if ctx.json {
        let doc = explain_tool_json_with_expert(&tool, &fields, expert.as_ref())
            .map_err(|said| Error::new(Kind::NotFound, "explain_unknown", said).next(format!("cozy explain {}", tool.id)))?;
        output::json(&doc);
        return Ok(ExitCode::SUCCESS);
    }
    match node::explain_tool(&tool, &fields) {
        Ok(mut lines) => {
            if fields.is_empty() {
                lines.extend(writing(&tool));
            }
            if let Some(exp) = expert.as_ref() {
                lines.extend(render_expert_lines(exp));
            }
            print(&lines);
        }
        Err(said) => return Err(Error::new(Kind::NotFound, "explain_unknown", said).next(format!("cozy explain {}", tool.id))),
    }
    Ok(ExitCode::SUCCESS)
}

/// The lineage whose guide says how to write `tool`'s prompt. None for one with no prompt, or no guide here.
fn prompt_guide(tool: &Tool) -> Option<String> {
    tool.fields.iter().any(|field| field.field == "prompt").then(|| guides::for_writing(&tool.id)).flatten().map(|guide| guide.lineage)
}

/// How to have a tool's prompt sent as it's written, and what to write it by.
fn writing(tool: &Tool) -> Vec<String> {
    let Some(lineage) = prompt_guide(tool) else { return vec![] };
    vec![
        String::new(),
        "A model rewrites the prompt before a render. To write the whole prompt yourself:".to_owned(),
        format!("  cozy explain --guide {lineage}   what the rewriter follows"),
        "  rewriter: off   on the node, or render with --no-enhance".to_owned(),
    ]
}

async fn explain_catalog(ctx: &Context, kind: Option<&str>) -> Result<ExitCode, Error> {
    let catalog = match fetch_live_catalog(ctx, kind).await {
        Some(live) => live,
        None => offline_tool_catalog(kind),
    };
    if ctx.json {
        output::json(&catalog);
        return Ok(ExitCode::SUCCESS);
    }
    anstream::print!("{}", render_catalog_markdown(&catalog, kind));
    Ok(ExitCode::SUCCESS)
}

async fn fetch_live_catalog(ctx: &Context, kind: Option<&str>) -> Option<ToolCatalog> {
    let calcifer = ctx.calcifer().await.ok()?;
    let project = crate::project::address(ctx).await.ok().map(|address| address.id);
    let mut query: Vec<(&str, String)> = vec![("hub", ctx.hub().to_string())];
    if let Some(project) = project {
        query.push(("project", project));
    }
    if let Some(kind) = kind {
        query.push(("kind", kind.to_owned()));
    }
    calcifer
        .get_query(&path(&["v1", "tools", "catalog"]), &query)
        .await
        .ok()
}

async fn fetch_tool_expert(calcifer: &Client, hub: &str, tool: &Tool) -> Option<ModelExpert> {
    let default_ref = tool
        .model
        .as_ref()
        .and_then(|m| m.default.as_deref())
        .or_else(|| tool.models.iter().find_map(|m| m.default.as_deref()))?;
    let (raw, _) = api::model_ref::components(default_ref.trim());
    let model = match ModelRef::parse(raw).ok()? {
        ModelRef::Hub { model, .. } | ModelRef::Checkpoint { model, .. } => model,
        ModelRef::Local(_) | ModelRef::Provider(_) => return None,
    };
    let route = path(&["v1", "models", &model.org, &model.name]);
    let query = [("hub", hub)];
    let req = calcifer.get_query::<_, ModelDetail>(&route, &query);
    match tokio::time::timeout(std::time::Duration::from_secs(2), req).await {
        Ok(Ok(detail)) => detail.expert,
        _ => None,
    }
}

pub(crate) fn render_lineage_guide_list_markdown(guides: &[LineageGuide]) -> String {
    let mut out = String::from("# Official Lineage Prompt Guides\n\n");
    out.push_str("| Lineage | Family | Dialect | Neg | Summary |\n");
    out.push_str("| --- | --- | --- | --- | --- |\n");
    for guide in guides {
        let neg = if guide.prompting.supports_negative_prompt {
            "yes"
        } else {
            "no"
        };
        out.push_str(&format!(
            "| `{}` | `{}` | `{}` | {} | {} |\n",
            md_cell(&guide.lineage),
            md_cell(&guide.family),
            md_cell(&guide.prompting.dialect),
            neg,
            md_cell(&guide.summary),
        ));
    }
    out.push_str("\nOther bundled guides: `video-editing` (`cozy explain --guide video-editing`).\n");
    out.push_str("Run `cozy explain --guide <lineage>` (or add `--json`) for full rules, defaults, and anti-patterns.\n");
    out
}

pub(crate) fn render_lineage_guide_markdown(guide: &LineageGuide) -> String {
    let mut out = format!("# Official Lineage Prompt Guide: `{}`\n\n", guide.lineage);
    out.push_str(&format!("{}\n\n", guide.summary));
    out.push_str(&format!("- **Lineage:** `{}`\n", guide.lineage));
    out.push_str(&format!("- **Family:** `{}`\n", guide.family));
    out.push_str(&format!("- **Dialect:** `{}`\n", guide.prompting.dialect));
    out.push_str(&format!(
        "- **Negative prompt:** {}\n",
        if guide.prompting.supports_negative_prompt {
            "supported"
        } else {
            "not supported"
        }
    ));
    if !guide.capabilities.is_empty() {
        out.push_str(&format!(
            "- **Capabilities:** {}\n",
            guide.capabilities.join(", ")
        ));
    }
    if !guide.styles.is_empty() {
        out.push_str(&format!("- **Styles:** {}\n", guide.styles.join(", ")));
    }
    out.push_str("\nTo have a prompt sent as you write it, set `rewriter: off` on the node. Mention a picture or a video by its node's name: `<hero>`, or `<edit:hero>` for the picture to edit in place. Do so also where these rules, written for the model that rewrites prompts, give it another label.\n");
    out.push_str("\n## Prompting Rules\n\n");
    out.push_str(&guide.prompting.rules);
    out.push('\n');
    if let Some(neg) = guide
        .prompting
        .default_negative_prompt
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        out.push_str("\n## Default Negative Prompt\n\n");
        out.push_str(&format!("`{neg}`\n"));
    }
    if !guide.prompting.avoid.is_empty() {
        out.push_str("\n## Avoid\n\n");
        for item in &guide.prompting.avoid {
            out.push_str(&format!("- {item}\n"));
        }
    }
    let mut rec = Vec::new();
    if let Some(cfg) = guide.recommended.cfg {
        rec.push(format!("cfg={cfg}"));
    }
    if let Some(steps) = guide.recommended.steps {
        rec.push(format!("steps={steps}"));
    }
    if let Some(mp) = guide.recommended.megapixels {
        rec.push(format!("megapixels={mp}"));
    }
    if !guide.recommended.aspect_ratios.is_empty() {
        rec.push(format!(
            "aspect_ratios={}",
            guide.recommended.aspect_ratios.join("/")
        ));
    }
    if !rec.is_empty() {
        out.push_str("\n## Recommended Defaults\n\n");
        out.push_str(&rec.join(", "));
        out.push('\n');
    }
    out
}

fn offline_tool_catalog(kind: Option<&str>) -> ToolCatalog {
    let tools = std::iter::once(tool::edit())
        .chain(builtins::tools())
        .filter(|t| {
            kind.is_none_or(|wanted| {
                node::kind_of(&t.makes, Some(&t.id)).eq_ignore_ascii_case(wanted)
            })
        })
        .map(|t| {
            let default_model = t
                .model
                .as_ref()
                .and_then(|m| m.default.clone())
                .or_else(|| t.models.iter().find_map(|m| m.default.clone()));
            let family = t
                .model
                .as_ref()
                .and_then(|m| m.family.clone())
                .or_else(|| t.models.iter().find_map(|m| m.family.clone()));
            let slots = if !t.models.is_empty() {
                t.models
                    .iter()
                    .map(|m| CatalogToolSlot {
                        slot: m.slot.clone(),
                        default: m.default.clone(),
                        family: m.family.clone(),
                    })
                    .collect()
            } else {
                t.model
                    .iter()
                    .map(|m| CatalogToolSlot {
                        slot: m.slot.clone(),
                        default: m.default.clone(),
                        family: m.family.clone(),
                    })
                    .collect()
            };
            let fields = t
                .fields
                .iter()
                .filter(|f| {
                    !f.hidden
                        || (f.inferable && f.when.is_none())
                        || matches!(f.field.as_str(), "first_frame" | "last_frame")
                })
                .map(|f| CatalogToolField {
                    field: f.field.clone(),
                    ty: f.ty,
                    required: f.required,
                    default: f.default.clone(),
                    accept: f.accept.clone(),
                })
                .collect();
            let guide = guides::for_tool(&t.id, family.as_deref(), default_model.as_deref());
            let lineage = guide.map(|g| g.lineage.clone());
            let expert = guide.map(LineageGuide::to_model_expert);
            CatalogTool {
                id: t.id.clone(),
                package: t.package.clone(),
                function: t.function.clone(),
                label: t.label.clone(),
                package_title: t.package_title.clone(),
                makes: node::kind_of(&t.makes, Some(&t.id)).to_owned(),
                description: t.description.clone(),
                role: t.role,
                supports_edit: t.supports_edit,
                router_priority: t.router_priority,
                supports_negative_prompt: t.fields.iter().any(|f| f.field == "negative_prompt"),
                default_model,
                family,
                lineage,
                slots,
                fields,
                expert,
            }
        })
        .collect();
    ToolCatalog {
        tools,
        checkpoints: vec![],
        loras: vec![],
    }
}

fn render_expert_lines(expert: &ModelExpert) -> Vec<String> {
    let mut lines = vec![String::new(), "expert:".to_owned()];
    if let Some(summary) = expert.summary.as_deref().filter(|s| !s.is_empty()) {
        lines.push(format!("  summary: {summary}"));
    }
    if !expert.capabilities.is_empty() {
        lines.push(format!("  capabilities: {}", expert.capabilities.join(", ")));
    }
    if !expert.styles.is_empty() {
        lines.push(format!("  styles: {}", expert.styles.join(", ")));
    }
    if let Some(p) = &expert.prompting {
        if let Some(dialect) = p.dialect.as_deref().filter(|s| !s.is_empty()) {
            lines.push(format!("  prompting.dialect: {dialect}"));
        }
        if let Some(rules) = p.rules.as_deref().filter(|s| !s.is_empty()) {
            lines.push(format!("  prompting.rules: {rules}"));
        }
        if let Some(supports_neg) = p.supports_negative_prompt {
            lines.push(format!(
                "  prompting.supports_negative_prompt: {supports_neg}"
            ));
        }
        if let Some(neg) = p
            .default_negative_prompt
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            lines.push(format!("  prompting.default_negative_prompt: {neg}"));
        }
        if !p.avoid.is_empty() {
            lines.push(format!("  prompting.avoid: {}", p.avoid.join(", ")));
        }
    }
    if let Some(r) = &expert.recommended {
        let mut parts = Vec::new();
        if let Some(cfg) = r.cfg {
            parts.push(format!("cfg={cfg}"));
        }
        if let Some(steps) = r.steps {
            parts.push(format!("steps={steps}"));
        }
        if let Some(mp) = r.megapixels {
            parts.push(format!("megapixels={mp}"));
        }
        if !r.aspect_ratios.is_empty() {
            parts.push(format!("aspect_ratios={}", r.aspect_ratios.join("/")));
        }
        if !parts.is_empty() {
            lines.push(format!("  recommended: {}", parts.join(", ")));
        }
    }
    lines
}

fn md_cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', " ")
}

fn render_catalog_markdown(catalog: &ToolCatalog, kind: Option<&str>) -> String {
    let mut out = String::new();
    match kind {
        Some(k) => out.push_str(&format!("# Expert Catalog ({k})\n\n")),
        None => out.push_str("# Expert Catalog\n\n"),
    }

    out.push_str("## Tools\n\n");
    if catalog.tools.is_empty() {
        out.push_str("_No matching tools._\n");
    } else {
        out.push_str("| Tool | Makes | Neg | Default Model | Summary / Capabilities |\n");
        out.push_str("| --- | --- | --- | --- | --- |\n");
        for t in &catalog.tools {
            let neg = if t.supports_negative_prompt { "yes" } else { "no" };
            let default_model = t.default_model.as_deref().unwrap_or("—");
            let mut summary = t
                .expert
                .as_ref()
                .and_then(|e| e.summary.as_deref())
                .filter(|s| !s.is_empty())
                .unwrap_or(t.description.as_str())
                .to_owned();
            if let Some(exp) = &t.expert
                && !exp.capabilities.is_empty()
            {
                if !summary.is_empty() {
                    summary.push(' ');
                }
                summary.push_str(&format!("[{}]", exp.capabilities.join(", ")));
            }
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} |\n",
                md_cell(&t.id),
                md_cell(&t.makes),
                neg,
                md_cell(default_model),
                md_cell(&summary),
            ));
        }
        let with_guidance: Vec<&CatalogTool> = catalog
            .tools
            .iter()
            .filter(|t| {
                t.expert
                    .as_ref()
                    .is_some_and(|e| e.prompting.is_some() || e.recommended.is_some())
            })
            .collect();
        if !with_guidance.is_empty() {
            out.push_str("\n### Tool Prompting & Defaults\n\n");
            for t in with_guidance {
                let Some(exp) = &t.expert else { continue };
                out.push_str(&format!("- **`{}`**", t.id));
                if let Some(lineage) = t.lineage.as_deref().filter(|s| !s.is_empty()) {
                    out.push_str(&format!(" (lineage: `{lineage}`)"));
                }
                if let Some(p) = &exp.prompting {
                    if let Some(dialect) = p.dialect.as_deref().filter(|s| !s.is_empty()) {
                        out.push_str(&format!(" (dialect: `{dialect}`)"));
                    }
                    if let Some(rules) = p
                        .rules
                        .as_deref()
                        .and_then(|s| s.lines().find(|l| !l.trim().is_empty()))
                        .map(str::trim)
                    {
                        out.push_str(&format!(": {rules}"));
                    }
                    if let Some(neg) = p
                        .default_negative_prompt
                        .as_deref()
                        .filter(|s| !s.is_empty())
                    {
                        out.push_str(&format!(" Default negative: `{neg}`."));
                    }
                    if !p.avoid.is_empty() {
                        out.push_str(&format!(" Avoid: {}.", p.avoid.join(", ")));
                    }
                }
                if let Some(r) = &exp.recommended {
                    let mut rec = Vec::new();
                    if let Some(cfg) = r.cfg {
                        rec.push(format!("cfg={cfg}"));
                    }
                    if let Some(steps) = r.steps {
                        rec.push(format!("steps={steps}"));
                    }
                    if let Some(mp) = r.megapixels {
                        rec.push(format!("megapixels={mp}"));
                    }
                    if !r.aspect_ratios.is_empty() {
                        rec.push(format!("ratios={}", r.aspect_ratios.join("/")));
                    }
                    if !rec.is_empty() {
                        out.push_str(&format!(" Recommended: {}.", rec.join(", ")));
                    }
                }
                out.push('\n');
            }
        }
    }

    if !catalog.checkpoints.is_empty() {
        out.push_str("\n## Checkpoints\n\n");
        out.push_str("| Model | Family | Styles / Tags | Summary & Dialect |\n");
        out.push_str("| --- | --- | --- | --- |\n");
        for cp in &catalog.checkpoints {
            let family = cp.family.as_deref().unwrap_or("—");
            let styles_or_tags = match cp.expert.as_ref().filter(|e| !e.styles.is_empty()) {
                Some(exp) => exp.styles.join(", "),
                None if !cp.tags.is_empty() => cp.tags.join(", "),
                None => "—".to_owned(),
            };
            let mut detail = cp
                .expert
                .as_ref()
                .and_then(|e| e.summary.as_deref())
                .unwrap_or("—")
                .to_owned();
            if let Some(lineage) = cp
                .lineage
                .as_deref()
                .or_else(|| guides::infer_lineage(cp.family.as_deref(), Some(&cp.model), &cp.tags))
            {
                detail.push_str(&format!(" (lineage: `{lineage}`)"));
            }
            if let Some(dialect) = cp
                .expert
                .as_ref()
                .and_then(|e| e.prompting.as_ref())
                .and_then(|p| p.dialect.as_deref())
                .filter(|d| !d.is_empty())
            {
                detail.push_str(&format!(" (dialect: `{dialect}`)"));
            }
            out.push_str(&format!(
                "| `{}` | {} | {} | {} |\n",
                md_cell(&cp.model),
                md_cell(family),
                md_cell(&styles_or_tags),
                md_cell(&detail),
            ));
        }
    }

    if !catalog.loras.is_empty() {
        out.push_str("\n## LoRAs\n\n");
        out.push_str("| LoRA | Family | Triggers | Strength | Summary |\n");
        out.push_str("| --- | --- | --- | --- | --- |\n");
        for lora in &catalog.loras {
            let family = lora.family.as_deref().unwrap_or("—");
            let triggers = if lora.triggers.is_empty() {
                "—".to_owned()
            } else {
                lora.triggers.join(", ")
            };
            let strength = lora
                .strength
                .map(|s| format!("{s}"))
                .unwrap_or_else(|| "1".to_owned());
            let summary = lora
                .expert
                .as_ref()
                .and_then(|e| e.summary.as_deref())
                .unwrap_or("—");
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} |\n",
                md_cell(&lora.model),
                md_cell(family),
                md_cell(&triggers),
                md_cell(&strength),
                md_cell(summary),
            ));
        }
    }

    out
}

async fn explain_guide_live(ctx: &Context, guide: &str) -> Result<ExitCode, Error> {
    let asked = guide.trim();
    if asked.eq_ignore_ascii_case("video-editing") {
        if ctx.json {
            output::json(&json!({"guide": "video-editing", "markdown": EDITING_GUIDE}));
        } else {
            anstream::print!("{EDITING_GUIDE}");
        }
        return Ok(ExitCode::SUCCESS);
    }
    #[derive(serde::Serialize)]
    struct Query<'a> {
        hub: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        lineage: Option<&'a str>,
    }
    #[derive(serde::Deserialize)]
    struct GuidesAnswer {
        schema: String,
        version: String,
        #[serde(default)]
        source: String,
        #[serde(default)]
        guides: Vec<LineageGuide>,
    }
    let calcifer = ctx.calcifer().await?;
    let lineage_arg = (!asked.is_empty()).then_some(asked);
    let answer: GuidesAnswer = calcifer
        .get_query(
            "/v1/guides",
            &Query {
                hub: ctx.hub().as_str(),
                lineage: lineage_arg,
            },
        )
        .await?;
    let live = answer.source == "tensorhub";
    if asked.is_empty() {
        if ctx.json {
            output::json(&json!({
                "schema": answer.schema,
                "version": answer.version,
                "source": if live { "tensorhub" } else { "offline-embedded" },
                "guides": answer.guides,
                "other_guides": ["video-editing"],
            }));
        } else {
            if !live {
                output::warn("TensorHub is unreachable; showing embedded offline lineage guides.");
            }
            anstream::print!("{}", render_lineage_guide_list_markdown(&answer.guides));
        }
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(found) = answer.guides.first() {
        if ctx.json {
            output::json(found);
        } else {
            if !live {
                output::warn("TensorHub is unreachable; showing embedded offline lineage guide.");
            }
            anstream::print!("{}", render_lineage_guide_markdown(found));
        }
        return Ok(ExitCode::SUCCESS);
    }
    let known = guides::all()
        .iter()
        .map(|g| g.lineage.as_str())
        .chain(std::iter::once("video-editing"));
    let message = match node::near(asked, known) {
        Some(near) => format!("no guide {asked}: did you mean {near}?"),
        None => format!("no guide {asked}"),
    };
    Err(Error::new(Kind::NotFound, "guide_unknown", message).next("cozy explain --guide"))
}

fn explain_tool_json_with_expert(
    tool: &Tool,
    path: &[&str],
    expert: Option<&ModelExpert>,
) -> Result<Value, String> {
    let mut doc = explain_tool_json(tool, path)?;
    if path.is_empty()
        && let Some(lineage) = prompt_guide(tool)
        && let Some(obj) = doc.as_object_mut()
    {
        obj.insert("prompt_guide".to_owned(), json!(format!("cozy explain --guide {lineage}")));
    }
    if path.is_empty()
        && let Some(exp) = expert
        && let Some(obj) = doc.as_object_mut()
    {
        obj.insert("expert".to_owned(), json!(exp));
    }
    Ok(doc)
}

fn explain_file_json(tools: &[Tool]) -> Value {
    json!({
        "kinds": node::KINDS,
        "tools": tools,
    })
}

fn explain_kind_json(kind: &str, tools: &[Tool]) -> Value {
    json!({
        "kind": kind,
        "tools": tools,
    })
}

fn explain_tool_json(tool: &Tool, path: &[&str]) -> Result<Value, String> {
    let Some((first, rest)) = path.split_first() else {
        return Ok(json!({
            "kind": node::kind_of(&tool.makes, Some(&tool.id)),
            "tool": tool,
        }));
    };
    if let Some(mut field) = tool.fields.iter().find(|held| held.field == *first) {
        for step in rest {
            let Some(member) = field.members.iter().find(|member| member.field == *step) else {
                return Err(node::explain_tool(tool, path).err().unwrap_or_default());
            };
            field = member;
        }
        if field.ty == api::calcifer::tool::FieldType::Prompt {
            let kinds: Vec<String> = field
                .takes
                .clone()
                .unwrap_or_else(|| vec!["image".into(), "video".into(), "audio".into(), "text".into()]);
            return Ok(json!({
                "tool": tool.id,
                "path": format!("{}.{}", tool.id, path.join(".")),
                "field": field,
                "structured": {
                    "text": "str",
                    "references": [{
                        "key": "str (referenced as <key> in text)",
                        "type": kinds,
                        "file": format!("attached file name (--file NAME=FILE), field path (--file {}.references.0.file=FILE), or sha256:<hex>", field.field),
                        "role": ["reference", "edit"],
                    }],
                },
            }));
        }
        return Ok(json!({
            "tool": tool.id,
            "path": format!("{}.{}", tool.id, path.join(".")),
            "field": field,
        }));
    }
    fn short_slot(slot: &str) -> &str {
        slot.rsplit_once(".models.").map_or(slot, |(_, param)| param)
    }
    let matched_model = tool
        .models
        .iter()
        .find(|slot| short_slot(&slot.slot) == *first || slot.slot == *first)
        .or_else(|| {
            tool.model
                .as_ref()
                .filter(|slot| short_slot(&slot.slot) == *first || slot.slot == *first)
        });
    if let Some(slot) = matched_model {
        if let Some(extra) = rest.first() {
            return Err(format!("{}.{first} has no field {extra}", tool.id));
        }
        return Ok(json!({
            "tool": tool.id,
            "path": format!("{}.{first}", tool.id),
            "model": slot,
        }));
    }
    if *first == "loras" {
        if let Some(extra) = rest.first() {
            return Err(format!("{}.loras has no field {extra}", tool.id));
        }
        return Ok(json!({
            "tool": tool.id,
            "path": format!("{}.loras", tool.id),
            "field": {
                "field": "loras",
                "type": "loras",
                "description": "list of ref (a LoRA, [org/]name@release) and strength (default 1)",
            },
        }));
    }
    Err(node::explain_tool(tool, path)
        .err()
        .unwrap_or_else(|| format!("{} has no field {first}", tool.id)))
}

/// The tools a box can be, as the page lists them: of this project's local code too, and with `q`, the Hub's search.
async fn listed(calcifer: &Client, project: Option<&str>, q: Option<&str>) -> Result<Vec<Tool>, Error> {
    let mut query = vec![];
    if let Some(project) = project {
        query.push(("project", project.to_owned()));
    }
    if let Some(q) = q {
        query.push(("q", q.to_owned()));
    }
    let tools: Tools = calcifer.get_query(&path(&["v1", "tools"]), &query).await?;
    Ok(tools.tools)
}

/// The tool `asked` names, with or without its release, and the field path after it.
fn find<'a>(tools: &[Tool], asked: &'a str) -> Option<(Tool, Vec<&'a str>)> {
    let mut best: Option<(&Tool, &str)> = None;
    for tool in tools {
        for id in [tool.id.as_str(), node::plain(&tool.id)] {
            let rest = match asked.strip_prefix(id) {
                Some("") => "",
                Some(rest) if rest.starts_with('.') => &rest[1..],
                _ => continue,
            };
            if best.is_none_or(|(held, _)| held.id.len() < tool.id.len()) {
                best = Some((tool, rest));
            }
        }
    }
    best.map(|(tool, rest)| (tool.clone(), rest.split('.').filter(|step| !step.is_empty()).collect()))
}

fn print(lines: &[String]) {
    for line in lines {
        anstream::println!("{line}");
    }
}

/// Identify a prospective media file's kind from its header bytes, matching
/// Calcifer's image/video/audio classification without staging file bytes.
fn sniff_media_kind(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(b"\x89PNG\r\n\x1a\n")
        || head.starts_with(b"\xFF\xD8\xFF")
        || head.starts_with(b"GIF87a")
        || head.starts_with(b"GIF89a")
        || head.starts_with(b"II*\0")
        || head.starts_with(b"MM\0*")
        || head.starts_with(b"8BPS")
        || head.starts_with(b"\x00\x00\x01\x00")
        || head.starts_with(b"\xFF\x0A")
        || head.starts_with(b"\x00\x00\x00\x0CJXL \r\n\x87\n")
    {
        return Some("image");
    }
    if head.len() >= 18
        && head.starts_with(b"BM")
        && matches!(u32::from_le_bytes([head[14], head[15], head[16], head[17]]), 12 | 40 | 52 | 56 | 108 | 124)
    {
        return Some("image");
    }
    if head.len() >= 12 && head.starts_with(b"RIFF") {
        return match &head[8..12] {
            b"WEBP" => Some("image"),
            b"AVI " => Some("video"),
            b"WAVE" => Some("audio"),
            _ => None,
        };
    }
    if head.len() >= 12 && &head[4..8] == b"ftyp" {
        let major = &head[8..12];
        let is_image = |brand: &[u8]| matches!(brand, b"avif" | b"avis" | b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1");
        let is_audio = |brand: &[u8]| matches!(brand, b"M4A " | b"M4B " | b"M4P " | b"F4A ");
        let is_video = |brand: &[u8]| {
            matches!(
                brand,
                b"isom"
                    | b"iso2"
                    | b"iso3"
                    | b"iso4"
                    | b"iso5"
                    | b"iso6"
                    | b"mp41"
                    | b"mp42"
                    | b"M4V "
                    | b"qt  "
                    | b"3gp4"
                    | b"3gp5"
                    | b"3gp6"
                    | b"3g2a"
                    | b"avc1"
                    | b"dash"
                    | b"msnv"
                    | b"mmp4"
                    | b"f4v "
            )
        };
        if is_image(major) {
            return Some("image");
        }
        if is_audio(major) {
            return Some("audio");
        }
        let box_end = (u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize).min(head.len());
        let compat = head.get(16..box_end).unwrap_or_default();
        if compat.chunks_exact(4).any(is_image) {
            return Some("image");
        }
        if compat.chunks_exact(4).any(is_audio) {
            return Some("audio");
        }
        if is_video(major) || compat.chunks_exact(4).any(is_video) {
            return Some("video");
        }
        return None;
    }
    if head.starts_with(b"\x1A\x45\xDF\xA3")
        || head.starts_with(b"FLV\x01")
        || head.starts_with(b"\x00\x00\x01\xBA")
        || head.starts_with(b"\x00\x00\x01\xB3")
        || head.starts_with(b"\x30\x26\xB2\x75\x8E\x66\xCF\x11\xA6\xD9\x00\xAA\x00\x62\xCE\x6C")
    {
        return Some("video");
    }
    if head.starts_with(b"fLaC")
        || head.starts_with(b"ID3")
        || head.starts_with(b"MThd")
        || head.starts_with(b"#!AMR")
        || (head.len() >= 12 && head.starts_with(b"FORM") && matches!(&head[8..12], b"AIFF" | b"AIFC"))
        || (head.len() >= 2 && head[0] == 0xFF && matches!(head[1], 0xF1 | 0xF9))
        || (head.len() >= 2 && head[0] == 0xFF && (head[1] & 0xE0) == 0xE0 && (head[1] & 0x18) != 0x08 && (head[1] & 0x06) != 0)
    {
        return Some("audio");
    }
    if head.starts_with(b"OggS") {
        return if head.windows(7).any(|w| w == b"\x80theora") { Some("video") } else { Some("audio") };
    }
    None
}

/// Identify a prospective import the same way as Calcifer's Folder::field_of.
/// Keep the digest local to this request (no global project-path memo).
fn preview_file(path: &Path) -> Result<(api::ids::Digest, &'static str), Error> {
    use std::io::Read as _;
    let mut header = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(8192).read_to_end(&mut header))
        .map_err(|why| Error::new(Kind::NotFound, "input_file_unreadable", format!("{}: {why}", path.display())))?;
    let Some(kind) = sniff_media_kind(&header) else {
        return Err(Error::new(Kind::Validation, "import_failed", format!("{} is not an image, video or sound file", path.display())));
    };
    Ok((api::digests::of(None, path)?, kind))
}

/// A file of nodes as JSON. Only an apply stages file contents, and only it refuses one that Windows PowerShell wrote: a prompt in it may have
/// other characters than the project's (`util::marked`).
async fn read_file(ctx: &Context, project: &Project, file: &Path, dry_run: bool) -> Result<ApplyAsk, Error> {
    let stdin = file == Path::new("-");
    let shown = if stdin { "stdin".to_owned() } else { file.display().to_string() };
    let mut piped = vec![];
    let bytes = match stdin {
        true => std::io::Read::read_to_end(&mut std::io::stdin().lock(), &mut piped).map(|_| piped),
        false => std::fs::read(file),
    };
    let unreadable = |why: std::io::Error| Error::new(if stdin { Kind::Usage } else { Kind::NotFound }, "file_unreadable", format!("{shown}: {why}"));
    let bytes = bytes.map_err(unreadable)?;
    if !dry_run && crate::util::marked(&bytes) {
        let said = format!("{shown} looks written by Windows PowerShell, which may have changed its accents, dashes and emojis. Nothing was changed");
        return Err(Error::new(Kind::Validation, "file_through_powershell", said)
            .remedy("Write the file with `cozy get NAME -o FILE`. If you wrote it yourself, save it as UTF-8 without a byte order mark.")
            .next("cozy get NAME -o FILE"));
    }
    let text = crate::util::read_text(&mut bytes.as_slice()).map_err(unreadable)?;
    if !stdin && !dry_run {
        Sender::for_project(ctx, &project.id).await?.independent(file, false).await?;
    }
    let nodes = match serde_json::from_str::<Value>(&text).or_else(|_| api::yaml::to_json(&text)) {
        Ok(Value::Object(nodes)) => nodes,
        Ok(Value::Null) => Map::new(),
        Ok(_) => return Err(Error::new(Kind::Validation, "file_not_nodes", format!("{shown} is not a map of node name to node")).next("cozy explain")),
        Err(why) => return Err(Error::new(Kind::Validation, "file_not_yaml", format!("{shown}: {why}"))),
    };
    let base = match stdin {
        true => std::env::current_dir().map_err(|why| Error::new(Kind::Unavailable, "cwd", why.to_string()))?,
        false => std::path::absolute(file).ok().and_then(|at| at.parent().map(Path::to_path_buf)).unwrap_or_default(),
    };
    let mut ask = ApplyAsk { nodes, dry_run, ..Default::default() };
    let mut sender = None;
    for node in ask.nodes.values_mut() {
        let Some(takes) = node.get_mut("takes").and_then(Value::as_array_mut) else { continue };
        for take in takes.iter_mut() {
            let Some(entry) = take.as_object_mut().filter(|entry| entry.len() == 1) else { continue };
            let Some(written) = entry.get("file").and_then(Value::as_str).filter(|file| !file.starts_with("sha256:")) else { continue };
            let at = api::target::spelled(written, &base, &ctx.user_home);
            let digest = if dry_run {
                let (digest, kind) = tokio::task::spawn_blocking(move || preview_file(&at))
                    .await
                    .map_err(|why| Error::internal("digest", why.to_string()))??;
                ask.preview_media.insert(digest, kind.into());
                digest
            } else {
                if sender.is_none() {
                    sender = Some(Sender::for_project(ctx, &project.id).await?.quiet());
                }
                sender.as_ref().expect("a sender").file(&at).await?
            };
            entry.insert("file".to_owned(), json!(digest.to_string()));
        }
    }
    if let Some(sent) = sender.as_ref().and_then(Sender::said) {
        output::say(ctx, &sent);
    }
    Ok(ask)
}

pub(crate) async fn apply(ctx: &Context, args: Apply) -> Result<ExitCode, Error> {
    let project = Project::current(ctx).await?;
    let mut ask = read_file(ctx, &project, &args.file, false).await?;
    ask.force_conflicts = args.force_conflicts;
    let applied: Applied = project.calcifer.post(&project.at(&["apply"]), &ask, Some(&mint_key())).await?;
    let to_stdout = args.file == Path::new("-");
    if let Some(merged) = applied.merged.as_ref().filter(|_| applied.applied) {
        // Each node of the file as it stands now, with its new rev, in the file's order: applying it again changes nothing.
        let mut file = Map::new();
        for name in ask.nodes.keys() {
            if let Some(node) = merged.nodes.get(name) {
                file.insert(name.clone(), node.clone());
            }
        }
        let text = yaml::file(&file, &merged.older);
        match to_stdout {
            true if !ctx.json => anstream::print!("{text}"),
            true => {}
            false => std::fs::write(&args.file, text).map_err(|why| Error::new(Kind::Unavailable, "file_unwritten", format!("{}: {why}", args.file.display())))?,
        }
    }
    if ctx.json {
        output::json(&applied);
        return Ok(if applied.applied { ExitCode::SUCCESS } else { ExitCode::from(1) });
    }
    if !applied.applied {
        refused(&applied, &args.file);
        return Ok(ExitCode::from(1));
    }
    said(&applied);
    // What stood is in the file once it's rewritten; on stdout, there.
    kept(&applied, Some(if to_stdout { Path::new("stdout") } else { args.file.as_path() }));
    let mut lines = vec![];
    for did in ["created", "configured", "unchanged"] {
        let named: Vec<String> = applied.nodes.iter().filter(|outcome| outcome.did == did).map(|outcome| {
            // A node made says only its takes; one changed, what changed.
            let changed: Vec<&str> = outcome.changed.iter().map(String::as_str).filter(|said| did == "configured" || said.starts_with("take ")).collect();
            match changed.is_empty() || did == "unchanged" {
                true => outcome.name.clone(),
                false => format!("{} ({})", outcome.name, changed.join(", ")),
            }
        }).collect();
        if !named.is_empty() {
            lines.push(format!("{did}: {}", named.join(", ")));
        }
    }
    let line = if lines.is_empty() { "0 nodes".to_owned() } else { lines.join("\n") };
    match to_stdout {
        true => output::say(ctx, &line),
        false => {
            anstream::println!("{line}");
            anstream::println!("{} rewritten: each node as it stands, with its rev", args.file.display());
        }
    }
    let next: Vec<&str> = applied.next.iter().map(String::as_str).collect();
    output::next(ctx, &next);
    Ok(ExitCode::SUCCESS)
}

pub(crate) async fn diff(ctx: &Context, args: Diff) -> Result<ExitCode, Error> {
    let project = Project::current(ctx).await?;
    let ask = read_file(ctx, &project, &args.file, true).await?;
    // Nothing is written, so nothing is kept under a key.
    let applied: Applied = project.calcifer.private_post(&project.at(&["apply"]), &ask).await?;
    let refuses = !applied.errors.is_empty() || !applied.conflicts.is_empty();
    let code = if refuses { 2 } else if applied.changes.is_empty() { 0 } else { 1 };
    if ctx.json {
        output::json(&applied);
        return Ok(ExitCode::from(code));
    }
    said(&applied);
    kept(&applied, None);
    // A node made is its name and kind, then each field it sets, as kubectl diff shows an object made.
    let made: Vec<&str> = applied.nodes.iter().filter(|outcome| outcome.did == "created").map(|outcome| outcome.name.as_str()).collect();
    for change in &applied.changes {
        if made.contains(&change.path.as_str()) {
            anstream::println!("+ {} ({})", change.path, change.after["kind"].as_str().unwrap_or_default());
            continue;
        }
        if let Some((_, field)) = change.path.split_once('.').filter(|(name, _)| made.contains(name)) {
            anstream::println!("  + {field}: {}", inline(&change.after));
            continue;
        }
        anstream::println!("{}", change.path);
        for (mark, value) in [("-", &change.before), ("+", &change.after)] {
            for line in shown(value).lines() {
                anstream::println!("  {mark} {line}");
            }
        }
    }
    if refuses {
        for error in &applied.errors {
            anstream::println!("error: {}: {}", error.path, error.message);
        }
        conflicts(&applied, &args.file);
        for next in error_nexts(&applied) {
            anstream::println!("next: {next}");
        }
        return Ok(ExitCode::from(code));
    }
    match applied.changes.is_empty() {
        true => output::nothing(ctx, "no changes"),
        false => output::next(ctx, &[&format!("cozy apply -f {}", args.file.display())]),
    }
    Ok(ExitCode::from(code))
}

/// A refused apply: every error with its fix and every conflict, and what to do.
fn refused(applied: &Applied, file: &Path) {
    said(applied);
    let mut counted = vec![];
    if !applied.errors.is_empty() {
        counted.push(format!("{} error{}", applied.errors.len(), if applied.errors.len() == 1 { "" } else { "s" }));
    }
    if !applied.conflicts.is_empty() {
        counted.push(format!("{} conflict{}", applied.conflicts.len(), if applied.conflicts.len() == 1 { "" } else { "s" }));
    }
    anstream::eprintln!("nothing applied: {}", counted.join(", "));
    for error in &applied.errors {
        anstream::eprintln!("  {}: {}", error.path, error.message);
    }
    for conflict in &applied.conflicts {
        anstream::eprintln!("  {}", conflict_line(conflict));
    }
    if let Some(next) = conflict_next(applied, file) {
        anstream::eprintln!("next: {next}");
    }
    for next in error_nexts(applied) {
        anstream::eprintln!("next: {next}");
    }
}

fn error_nexts(applied: &Applied) -> Vec<&str> {
    let mut seen = Vec::new();
    for error in &applied.errors {
        let next = error.next.trim();
        if !next.is_empty() && !seen.contains(&next) {
            seen.push(next);
        }
    }
    seen
}

fn conflicts(applied: &Applied, file: &Path) {
    for conflict in &applied.conflicts {
        anstream::println!("{}", conflict_line(conflict));
    }
    if let Some(next) = conflict_next(applied, file) {
        anstream::println!("next: {next}");
    }
}

/// `conflict: shot_2.duration_s: yours 6, the page's 8 since its rev 3e1f0a9c`.
fn conflict_line(conflict: &node::Conflict) -> String {
    format!("conflict: {}: yours {}, {}'s {} since its rev {}", conflict.path, inline(&conflict.yours), conflict.by, inline(&conflict.theirs), conflict.rev)
}

fn conflict_next(applied: &Applied, file: &Path) -> Option<String> {
    (!applied.conflicts.is_empty()).then(|| format!("cozy apply -f {} --force-conflicts", file.display()))
}

/// What the project changed since the file's rev that the file left as it was: it stands, said once, as nothing changes silently.
fn kept(applied: &Applied, file: Option<&Path>) {
    for kept in &applied.kept {
        match file {
            Some(file) => anstream::eprintln!("{}: {}; {} now shows it", kept.path, kept.message, file.display()),
            None => anstream::eprintln!("{}: {}", kept.path, kept.message),
        }
    }
}

/// What it fixed and what it left, on stderr.
fn said(applied: &Applied) {
    if applied.applied {
        for conflict in &applied.conflicts {
            anstream::eprintln!("kept yours: {}: {}, over {}'s {}", conflict.path, inline(&conflict.yours), conflict.by, inline(&conflict.theirs));
        }
    }
    for warning in &applied.warnings {
        output::warn(&at(&warning.path, &warning.message));
    }
    for note in &applied.notes {
        anstream::eprintln!("note: {}", at(&note.path, &note.message));
    }
}

fn at(path: &str, message: &str) -> String {
    if path.is_empty() { message.to_owned() } else { format!("{path}: {message}") }
}

/// A value on a line of its own: words as they are, anything else as JSON.
fn shown(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "null".to_owned(),
        other => other.to_string(),
    }
}

fn inline(value: &Value) -> String {
    match value {
        Value::String(text) if !text.contains('\n') => text.clone(),
        other => other.to_string(),
    }
}

pub(crate) async fn delete(ctx: &Context, args: Delete) -> Result<ExitCode, Error> {
    let project = Project::current(ctx).await?;
    let state: State = project.calcifer.get(&format!("{}?assets=true", project.at(&[]))).await?;
    let held: Vec<&str> = state.assets.iter().map(|asset| asset.name.as_str()).collect();
    let mut missing = vec![];
    for name in &args.names {
        let key = |name: &str| name.replace(['_', '-'], " ").to_lowercase();
        if !held.iter().any(|held| key(held) == key(name)) {
            missing.push(match node::near(name, held.iter().copied()) {
                Some(near) => format!("{name} (did you mean {near}?)"),
                None => name.clone(),
            });
        }
    }
    if !missing.is_empty() {
        return Err(Error::new(Kind::NotFound, "node_unknown", format!("the project has no node {}: nothing deleted", missing.join(", "))).next("cozy get"));
    }
    // One edit, one entry of the history: the page's Undo brings them all back.
    let edit = mint_key();
    let mut gone = vec![];
    for name in &args.names {
        let deleted: AssetDeleted = project.calcifer.delete_edit(&project.at(&["assets", name]), &edit).await?;
        gone.push(deleted.name);
    }
    if ctx.json {
        output::json(&json!({"deleted": gone}));
        return Ok(ExitCode::SUCCESS);
    }
    anstream::println!("deleted: {}", gone.join(", "));
    anstream::println!("`cozy restore` brings {} back", if gone.len() == 1 { "it" } else { "them" });
    Ok(ExitCode::SUCCESS)
}

pub(crate) async fn restore(ctx: &Context, args: Restore) -> Result<ExitCode, Error> {
    let project = Project::current(ctx).await?;
    let deleted: Deleted = project.calcifer.get(&project.at(&["deleted"])).await?;
    let called = |item: &DeletedItem| item.take.map_or_else(|| item.name.clone(), |take| format!("{}.{take}", item.name));
    if args.names.is_empty() {
        if ctx.json {
            output::json(&deleted);
            return Ok(ExitCode::SUCCESS);
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |now| now.as_millis() as i64);
        for item in &deleted.items {
            let left = item.gone_ms.map(|gone| format!(", gone for good in {}", output::span((gone - now) / 1000))).unwrap_or_default();
            anstream::println!("{}  deleted {} ago{left}", called(item), output::span((now - item.at_ms) / 1000));
        }
        if deleted.items.is_empty() {
            anstream::println!("nothing deleted that can still come back");
        }
        return Ok(ExitCode::SUCCESS);
    }
    let key = |name: &str| name.replace(['_', '-'], " ").to_lowercase();
    // All of them, or none: a name that isn't there is said before anything comes back.
    let found = args.names.iter().map(|name| {
        deleted.items.iter().find(|item| key(&called(item)) == key(name)).ok_or_else(|| Error::new(Kind::NotFound, "deleted_unknown", format!("{name} isn't among what can still come back: nothing restored")).next("cozy restore"))
    });
    let mut back: Vec<Restored> = vec![];
    for item in found.collect::<Result<Vec<_>, _>>()? {
        back.push(project.calcifer.post(&project.at(&["deleted", &item.id]), &json!({}), Some(&mint_key())).await?);
    }
    if ctx.json {
        output::json(&json!({"restored": back}));
        return Ok(ExitCode::SUCCESS);
    }
    for held in &back {
        let name = held.take.map_or_else(|| held.name.clone(), |take| format!("{}.{take}", held.name));
        anstream::println!("restored: {}", held.was.as_ref().map_or_else(|| name.clone(), |was| format!("{was}, as {name}: there's another {was} now")));
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::hub::ModelExpertPrompting;

    /// cl-1585: a file of nodes in an encrypted project is applied to no plain project, to one of its own it is.
    #[tokio::test]
    async fn an_encrypted_projects_nodes_are_applied_only_where_they_stay_encrypted() {
        let dir = tempfile::tempdir().unwrap();
        let dir = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir(dir.join("film")).unwrap();
        let file = dir.join("film/nodes.yaml");
        std::fs::write(&file, "hero:\n  prompt: some words\n").unwrap();
        let (ctx, _) = crate::send::tests::two_encrypted_and_a_plain_project(&dir);
        let read = async |project: &str| {
            let project = Project { id: project.into(), calcifer: ctx.calcifer().await.unwrap() };
            read_file(&ctx, &project, &file, false).await
        };
        assert_eq!(read("plain").await.err().unwrap().code, "project_source_scope");
        assert_eq!(read("film").await.unwrap().nodes.len(), 1);
    }

    /// cl-1849: Windows PowerShell 5.1 changes accents on their way into a file, so an apply takes none that it wrote; a diff reads it.
    #[tokio::test]
    async fn an_apply_takes_no_file_that_windows_powershell_wrote() {
        let dir = tempfile::tempdir().unwrap();
        let dir = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir(dir.join("film")).unwrap();
        let (file, text) = (dir.join("film/nodes.yaml"), "hero:\n  prompt: a caf\u{e9}\n");
        let (ctx, _) = crate::send::tests::two_encrypted_and_a_plain_project(&dir);
        let project = Project { id: "film".into(), calcifer: ctx.calcifer().await.unwrap() };
        let wide: Vec<u8> = [0xff, 0xfe].into_iter().chain(text.encode_utf16().flat_map(u16::to_le_bytes)).collect();
        for marked in [wide, [&[0xef, 0xbb, 0xbf], text.as_bytes()].concat()] {
            std::fs::write(&file, marked).unwrap();
            assert_eq!(read_file(&ctx, &project, &file, false).await.err().unwrap().code, "file_through_powershell");
            assert_eq!(read_file(&ctx, &project, &file, true).await.unwrap().nodes["hero"]["prompt"], "a caf\u{e9}");
        }
        std::fs::write(&file, text).unwrap();
        assert_eq!(read_file(&ctx, &project, &file, false).await.unwrap().nodes["hero"]["prompt"], "a caf\u{e9}");
    }

    #[test]
    fn explain_json_returns_structured_documents_for_file_kind_tool_and_field() {
        let edit = api::calcifer::tool::edit();
        let tools = vec![edit.clone()];

        let file = explain_file_json(&tools);
        assert!(file["kinds"].as_array().unwrap().iter().any(|k| k == "edit"));
        assert_eq!(file["tools"].as_array().unwrap().len(), 1);

        let kind = explain_kind_json("edit", &tools);
        assert_eq!(kind["kind"], "edit");
        assert_eq!(kind["tools"][0]["id"], "cozy/edit");

        let tool = explain_tool_json(&edit, &[]).unwrap();
        assert_eq!(tool["kind"], "edit");
        assert_eq!(tool["tool"]["id"], "cozy/edit");

        let field = explain_tool_json(&edit, &["fps"]).unwrap();
        assert_eq!(field["tool"], "cozy/edit");
        assert_eq!(field["path"], "cozy/edit.fps");
        assert_eq!(field["field"]["field"], "fps");

        let loras = explain_tool_json(&edit, &["loras"]).unwrap();
        assert_eq!(loras["path"], "cozy/edit.loras");

        let loras_extra = explain_tool_json(&edit, &["loras", "extra"]).unwrap_err();
        assert_eq!(loras_extra, "cozy/edit.loras has no field extra");

        let mut with_qualified_slot = edit.clone();
        with_qualified_slot.models.push(api::calcifer::tool::ToolModel {
            slot: "decode.models.vae".into(),
            default: Some("org/vae@1.0".into()),
            ..Default::default()
        });
        let matched = explain_tool_json(&with_qualified_slot, &["vae"]).unwrap();
        assert_eq!(matched["path"], "cozy/edit.vae");
        assert_eq!(matched["model"]["slot"], "decode.models.vae");
        assert_eq!(matched["model"]["default"], "org/vae@1.0");

        let slot_extra = explain_tool_json(&with_qualified_slot, &["vae", "extra"]).unwrap_err();
        assert_eq!(slot_extra, "cozy/edit.vae has no field extra");

        let missing = explain_tool_json(&edit, &["nonexistent_field"]).unwrap_err();
        assert!(!missing.is_empty() && missing.contains("nonexistent_field"));
    }

    #[test]
    fn conflict_next_emits_runnable_cozy_command() {
        let mut applied = Applied::default();
        assert_eq!(conflict_next(&applied, Path::new("shot.yaml")), None);
        applied.conflicts.push(node::Conflict {
            path: "shot_1.prompt".into(),
            yours: json!("a"),
            theirs: json!("b"),
            by: "the page".into(),
            rev: "abc".into(),
        });
        let next = conflict_next(&applied, Path::new("shot.yaml")).unwrap();
        assert_eq!(next, "cozy apply -f shot.yaml --force-conflicts");
        assert!(next.starts_with("cozy "));
    }

    #[test]
    fn sniff_media_kind_recognizes_common_containers_and_rejects_text() {
        assert_eq!(sniff_media_kind(b"\x89PNG\r\n\x1a\nrest"), Some("image"));
        assert_eq!(sniff_media_kind(b"\xFF\xD8\xFF\xE0rest"), Some("image"));
        assert_eq!(sniff_media_kind(b"RIFF\x00\x00\x00\x00WEBPVP8 "), Some("image"));
        assert_eq!(sniff_media_kind(b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00mif1"), Some("image"));
        assert_eq!(sniff_media_kind(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"), Some("video"));
        assert_eq!(sniff_media_kind(b"\x1A\x45\xDF\xA3\x9F\x42\x86\x81"), Some("video"));
        assert_eq!(sniff_media_kind(b"RIFF\x00\x00\x00\x00WAVEfmt "), Some("audio"));
        assert_eq!(sniff_media_kind(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00isomiso2"), Some("audio"));
        assert_eq!(sniff_media_kind(b"fLaC\x00\x00\x00\x22"), Some("audio"));
        assert_eq!(sniff_media_kind(b"plain text file"), None);
    }

    #[test]
    fn explain_catalog_flags_parse_and_enforce_conflicts() {
        use clap::Parser as _;

        #[derive(clap::Parser, Debug)]
        struct ExplainCmd {
            #[command(flatten)]
            args: Explain,
        }

        let plain = ExplainCmd::try_parse_from(["explain", "--catalog"]).unwrap();
        assert!(plain.args.catalog);
        assert_eq!(plain.args.kind, None);

        let image = ExplainCmd::try_parse_from(["explain", "--catalog", "--kind", "image"]).unwrap();
        assert!(image.args.catalog);
        assert_eq!(image.args.kind.as_deref(), Some("image"));

        // --kind requires --catalog.
        assert!(ExplainCmd::try_parse_from(["explain", "--kind", "image"]).is_err());
        // Invalid kind is rejected by clap.
        assert!(ExplainCmd::try_parse_from(["explain", "--catalog", "--kind", "3d"]).is_err());
        // --catalog conflicts with positional path, --schema, and --guide.
        assert!(ExplainCmd::try_parse_from(["explain", "--catalog", "sdxl/image"]).is_err());
        assert!(ExplainCmd::try_parse_from(["explain", "--catalog", "--schema"]).is_err());
        assert!(
            ExplainCmd::try_parse_from(["explain", "--catalog", "--guide", "video-editing"])
                .is_err()
        );
    }

    #[test]
    fn offline_catalog_and_markdown_rendering_include_tools_checkpoints_and_loras() {
        let mut catalog = offline_tool_catalog(Some("image"));
        assert!(!catalog.tools.is_empty());
        assert!(catalog.tools.iter().all(|t| t.makes == "image"));
        assert!(catalog.tools.iter().any(|t| t.id == "flux.3-klein/image"));

        catalog.checkpoints.push(tool::CatalogCheckpoint {
            model: "crody/nova-anime-xl".into(),
            family: Some("sdxl".into()),
            lineage: Some("sdxl:illustrious".into()),
            tags: vec!["anime".into()],
            expert: Some(ModelExpert {
                summary: Some("Cel-shaded anime fine-tune".into()),
                styles: vec!["anime".into()],
                prompting: Some(ModelExpertPrompting {
                    dialect: Some("illustrious".into()),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        });
        catalog.loras.push(tool::CatalogLora {
            model: "studio/ink-lora".into(),
            family: Some("sdxl".into()),
            tags: vec!["ink".into()],
            triggers: vec!["ink_lines".into()],
            strength: Some(0.8),
            expert: Some(ModelExpert {
                summary: Some("Clean ink lineart".into()),
                ..Default::default()
            }),
        });

        let md = render_catalog_markdown(&catalog, Some("image"));
        assert!(md.contains("# Expert Catalog (image)"));
        assert!(md.contains("## Tools"));
        assert!(md.contains("## Checkpoints"));
        assert!(md.contains("crody/nova-anime-xl"));
        assert!(md.contains("illustrious"));
        assert!(md.contains("## LoRAs"));
        assert!(md.contains("studio/ink-lora"));
        assert!(md.contains("ink_lines"));

        // explain_tool_json_with_expert enriches tool JSON and render_expert_lines formats text.
        let edit = tool::edit();
        let exp = ModelExpert {
            summary: Some("Fast composition".into()),
            capabilities: vec!["edit".into()],
            styles: vec!["cinematic".into()],
            prompting: Some(ModelExpertPrompting {
                dialect: Some("natural".into()),
                rules: Some("Describe cuts clearly.".into()),
                supports_negative_prompt: Some(false),
                default_negative_prompt: None,
                avoid: vec!["buzzwords".into()],
            }),
            recommended: Some(api::calcifer::hub::ModelExpertRecommended {
                cfg: Some(5.0),
                steps: Some(25),
                megapixels: Some(1.0),
                aspect_ratios: vec!["16:9".into()],
            }),
        };
        let enriched = explain_tool_json_with_expert(&edit, &[], Some(&exp)).unwrap();
        assert_eq!(enriched["expert"]["summary"], "Fast composition");
        let lines = render_expert_lines(&exp);
        assert!(lines.iter().any(|l| l.contains("summary: Fast composition")));
        assert!(lines.iter().any(|l| l.contains("prompting.dialect: natural")));
        assert!(lines.iter().any(|l| l.contains("recommended: cfg=5, steps=25")));
    }

    /// A tool whose prompt gets rewritten says what to write a whole one by, and how to have it sent as written.
    #[test]
    fn a_tool_points_to_the_guide_its_rewriter_follows() {
        let h3 = builtins::tool_of("minimax-h3/generate").unwrap();
        let said = writing(&h3).join("\n");
        assert!(said.contains("cozy explain --guide minimax-h3 ") && said.contains("rewriter: off") && said.contains("--no-enhance"), "{said}");
        assert_eq!(explain_tool_json_with_expert(&h3, &[], None).unwrap()["prompt_guide"], "cozy explain --guide minimax-h3");
        assert!(writing(&tool::edit()).is_empty());
        assert!(explain_tool_json_with_expert(&h3, &["prompt"], None).unwrap().get("prompt_guide").is_none());
    }

    #[test]
    fn get_prompt_context_flags_parse_and_enforce_conflicts() {
        use clap::Parser as _;

        #[derive(clap::Parser, Debug)]
        struct GetCmd {
            #[command(flatten)]
            args: Get,
        }

        let plain = GetCmd::try_parse_from(["get", "shot_1", "--prompt-context", "prompt"]).unwrap();
        assert_eq!(plain.args.names, vec!["shot_1"]);
        assert_eq!(plain.args.prompt_context.as_deref(), Some("prompt"));
        assert_eq!(plain.args.prompt_source, None);

        let orig = GetCmd::try_parse_from([
            "get",
            "shot_1",
            "--prompt-context",
            "prompt",
            "--prompt-source",
            "original",
        ])
        .unwrap();
        assert_eq!(orig.args.prompt_source.as_deref(), Some("original"));

        // --prompt-context requires NAME and conflicts with --takes and --all.
        assert!(GetCmd::try_parse_from(["get", "--prompt-context", "prompt"]).is_err());
        assert!(
            GetCmd::try_parse_from(["get", "shot_1", "--prompt-context", "prompt", "--takes"])
                .is_err()
        );
        assert!(
            GetCmd::try_parse_from(["get", "shot_1", "--prompt-context", "prompt", "--all"])
                .is_err()
        );
        // --prompt-source requires --prompt-context and accepts only original or enhanced.
        assert!(GetCmd::try_parse_from(["get", "shot_1", "--prompt-source", "original"]).is_err());
        assert!(
            GetCmd::try_parse_from([
                "get",
                "shot_1",
                "--prompt-context",
                "prompt",
                "--prompt-source",
                "active",
            ])
            .is_err()
        );
    }

    #[test]
    fn prompt_context_closed_pipe_stops_cleanly_but_write_errors_propagate() {
        use std::io;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_owned();
        let mut ctx = Context::new(
            false,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(&path),
                user_home: path,
                warnings: vec![],
            },
            output::Term::detect(),
        );
        let payload = json!({
            "name": "still",
            "rev": "abc123",
            "tool": "sdxl/image",
            "model_key": "sdxl/image",
            "source": "original",
            "supports_negative": true,
            "request": {
                "tool": "sdxl/image",
                "field": "prompt",
                "prompt": "A fox in snow",
                "mode": "auto",
                "supports_negative": true
            },
            "messages": {
                "system": "System prompt",
                "user": "A fox in snow"
            }
        });

        for (json_mode, full) in [(false, false), (false, true), (true, false), (true, true)] {
            ctx.json = json_mode;
            ctx.full = full;

            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert_eq!(
                write_prompt_context(&ctx, &payload, "still", "prompt", None, &mut writer)
                    .unwrap(),
                ExitCode::SUCCESS
            );

            // A buffered writer surfaces BrokenPipe only on flush.
            let mut buffered = io::BufWriter::with_capacity(65536, writer);
            assert_eq!(
                write_prompt_context(
                    &ctx,
                    &payload,
                    "still",
                    "prompt",
                    Some("original"),
                    &mut buffered
                )
                .unwrap(),
                ExitCode::SUCCESS
            );

            let mut full_device = &mut [][..];
            assert_eq!(
                write_prompt_context(
                    &ctx,
                    &payload,
                    "still",
                    "prompt",
                    None,
                    &mut full_device
                )
                .unwrap_err()
                .code,
                "stdout_write"
            );

            let mut bytes = Vec::new();
            assert_eq!(
                write_prompt_context(
                    &ctx,
                    &payload,
                    "still",
                    "prompt",
                    Some("original"),
                    &mut bytes
                )
                .unwrap(),
                ExitCode::SUCCESS
            );
            let rendered = String::from_utf8(bytes).unwrap();
            if json_mode {
                let parsed: Value = serde_json::from_str(rendered.trim()).unwrap();
                assert_eq!(parsed, payload);
            } else {
                assert!(rendered.contains("sdxl/image"));
                assert_eq!(
                    rendered.contains("--prompt-source original --full --json"),
                    !full
                );
            }
        }
    }
}
