//! `cozy model`: the Hub's model catalog, and models on machines.
use std::process::ExitCode;

use clap::Subcommand;
use api::error::Error;

use crate::{Context, output};

mod catalog;
mod machine;
mod live;
mod quantize;
mod releases;
mod show;

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(clap::Args, Debug)]
pub(crate) struct LoraArgs {
    #[command(subcommand)]
    verb: LoraVerb,
}

#[derive(Subcommand, Debug)]
enum LoraVerb {
    /// Browse LoRAs from the model catalog.
    #[command(alias = "list")]
    Ls(Ls),
    /// Show what each lane's checkpoint holds: its factors, α, adapter record and files.
    Show(Show),
    /// Install a LoRA on a machine.
    Install(Download),
    /// Uninstall downloaded copies from a machine.
    Uninstall(Remove),
    /// Update a LoRA's family, tags, trigger words or recommended strength.
    Edit(LoraEdit),
    /// Upload a LoRA as a private checkpoint.
    Upload(LoraUpload),
    /// Publish checkpoints as a LoRA release.
    Publish(Publish),
    /// Make a release private while keeping its checkpoints.
    Unpublish(Unpublish),
    /// Delete a LoRA, release or checkpoint from TensorHub.
    Delete(Delete),
}

/// `--trigger`s given, each kept whole, the empty ones dropped: none given leaves them as they are; only empty ones clear them.
fn given(triggers: Vec<String>) -> Option<Vec<String>> {
    (!triggers.is_empty()).then(|| triggers.into_iter().map(|t| t.trim().to_owned()).filter(|t| !t.is_empty()).collect())
}

pub(crate) async fn lora_exec(ctx: &Context, args: LoraArgs) -> Result<ExitCode, Error> {
    match args.verb {
        LoraVerb::Ls(args) => list(ctx, args, "lora").await,
        LoraVerb::Show(args) => show::show(ctx, args, "lora", None).await,
        LoraVerb::Install(args) => machine::download(ctx, args).await,
        LoraVerb::Uninstall(args) => machine::remove(ctx, &args.model, &args.on).await,
        LoraVerb::Edit(mut args) => {
            args.edit.triggers = given(args.trigger);
            args.edit.strength = args.strength;
            catalog::edit(ctx, args.edit).await
        }
        LoraVerb::Upload(mut args) => {
            args.upload.trained_on = args.trained_on;
            args.upload.triggers = given(args.trigger);
            args.upload.strength = args.strength;
            machine::upload(ctx, args.upload, "lora").await
        }
        LoraVerb::Publish(args) => releases::publish(ctx, args, "lora").await,
        LoraVerb::Unpublish(args) => releases::unpublish(ctx, args, "lora").await,
        LoraVerb::Delete(args) => releases::delete(ctx, args, "lora").await,
    }
}

#[derive(Subcommand, Debug)]
enum Verb {
    /// Search models on the Hub, or list downloaded models with --on.
    #[command(alias = "list")]
    Ls(Ls),
    /// Show what each lane's checkpoint holds: components, configs, files and its recorded base.
    Show(ModelShow),
    /// Update a model's family or tags.
    Edit(Edit),
    /// Install a model on a machine.
    Install(Download),
    /// Uninstall downloaded copies from a machine.
    Uninstall(Remove),
    /// Upload weights as a private model checkpoint, optionally quantizing, publishing and tagging it.
    Upload(ModelUpload),
    /// Create a model checkpoint in a package-defined quantization lane.
    Quantize(Quantize),
    /// Publish checkpoints as a model release.
    Publish(Publish),
    /// Make a release private while keeping its checkpoints.
    Unpublish(Unpublish),
    /// Delete a model, release or checkpoint from TensorHub.
    Delete(Delete),
}

#[derive(clap::Args, Debug)]
pub(crate) struct Ls {
    /// Search words or an exact org/name.
    query: Vec<String>,
    /// Filter by discovery family.
    #[arg(long)]
    family: Option<String>,
    /// Require this tag. Repeat for multiple tags.
    #[arg(long = "tag", value_name = "TAG")]
    tags: Vec<String>,
    /// Exclude this tag. Repeat for multiple tags.
    #[arg(long = "no-tag", value_name = "TAG")]
    no_tags: Vec<String>,
    /// Models per page (1–100).
    #[arg(long, default_value_t = 20)]
    limit: u32,
    /// Skip this many matching models.
    #[arg(long, default_value_t = 0)]
    offset: u32,
    /// List cached models on local, a named machine, or all machines.
    #[arg(long, value_name = "MACHINE")]
    on: Option<String>,
    /// Include TensorHub expert metadata (summary, capabilities, styles, prompting, recommended defaults).
    #[arg(long)]
    expert: bool,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Show {
    /// org/name, org/name@release or org/name@sha256:<checkpoint>. No release: the newest.
    #[arg(value_name = "MODEL")]
    model: String,
    /// Only this lane.
    #[arg(long, value_parser = api::model_ref::lane)]
    lane: Option<String>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct ModelShow {
    #[command(flatten)]
    show: Show,
    // Dev-only (DEV.md): the lane a machine resolves, as Engine asks the Hub for a slot (cl-1076).
    /// Only the lane a machine with these GPUs resolves, by compute capability (8.9; several: one machine's).
    #[arg(long, value_name = "CC[,CC…]")]
    gpu: Option<String>,
    /// With --gpu: the components a slot reads.
    #[arg(long, value_name = "COMPONENT[,…]", requires = "gpu")]
    components: Option<String>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Edit {
    /// org/name.
    #[arg(value_name = "MODEL")]
    model: String,
    /// Set the discovery family. Use none to clear.
    #[arg(long)]
    family: Option<String>,
    /// Add a tag. Repeat for multiple tags.
    #[arg(long = "tag", value_name = "TAG")]
    tag: Vec<String>,
    /// Remove a tag. Repeat for multiple tags.
    #[arg(long = "untag", value_name = "TAG")]
    untag: Vec<String>,
    /// Set structured expert metadata from inline JSON, @path/to/file.json, or none to clear.
    #[arg(long, value_name = "JSON|@FILE|none")]
    expert: Option<String>,
    #[arg(skip)]
    triggers: Option<Vec<String>>,
    #[arg(skip)]
    strength: Option<Strength>,
}

#[derive(clap::Args, Debug)]
struct LoraEdit {
    #[command(flatten)]
    edit: Edit,
    /// Set a trigger, kept whole (a word, words or a prompt). Repeat for several; an empty value clears them.
    #[arg(long = "trigger", value_name = "TRIGGER")]
    trigger: Vec<String>,
    /// Set recommended strength, or none to clear.
    #[arg(long, value_parser = strength)]
    strength: Option<Strength>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Remove {
    /// org/name. Removes all downloaded releases and lanes, keeping the Hub model.
    #[arg(value_name = "MODEL")]
    model: String,
    /// The machine to remove it from: local, an added machine or a rental.
    #[arg(long, value_name = "MACHINE", default_value = "local")]
    on: String,
}

/// `--strength`: a number, or `none`.
#[derive(Clone, Debug)]
pub(crate) struct Strength(Option<f64>);

fn strength(text: &str) -> Result<Strength, String> {
    match text.trim() {
        none if none.eq_ignore_ascii_case("none") => Ok(Strength(None)),
        number => number.parse().map(|n| Strength(Some(n))).map_err(|_| format!("{text:?} is no number; `none` clears it")),
    }
}

#[derive(clap::Args, Debug)]
pub(crate) struct Download {
    /// Storage lane, such as bf16 or fp8. Defaults to the machine's preferred lane.
    #[arg(long, value_parser = api::model_ref::lane)]
    lane: Option<String>,
    /// Model, checkpoint, provider URL, or local weights/checkpoint file.
    #[arg(value_name = "REFERENCE")]
    model: String,
    /// Local name for the downloaded copy. The local/ prefix is optional.
    #[arg(value_name = "NAME", value_parser = local_alias)]
    alias: Option<String>,
    /// Source format, such as h3.lora. Usually detected.
    #[arg(long = "source-format", value_name = "FORMAT")]
    format: Option<String>,
    /// What the source's model is, when it isn't detected: cozy.qwen3.lm/1, or your own, alice/my_dit/1. Of several components,
    /// name each: --arch vae=alice/my_vae/1.
    #[arg(long = "arch", value_name = "[COMPONENT=]ARCHITECTURE", value_parser = arch)]
    archs: Vec<(String, String)>,
    #[command(flatten)]
    placement: crate::run::Placement,
}

fn local_alias(text: &str) -> Result<String, String> {
    let text = text.trim();
    let name = match text.split_once('/') {
        Some((org, name)) if org.eq_ignore_ascii_case("local") => name,
        Some(_) => return Err("Use a local name; installing does not create a Hub model".into()),
        None => text,
    };
    let model_id = api::model_ref::ModelId::parse(&format!("local/{name}")).map_err(|error| error.into_message())?;
    Ok(model_id.to_string())
}

#[derive(clap::Args, Debug)]
pub(crate) struct Upload {
    /// Weights file, CozyTensors folder, local alias, model source, or run:N[#output]. Add :component,… to upload only those
    /// components; a source of one takes the name (file.safetensors:vae).
    #[arg(value_name = "SOURCE[:COMPONENT,…]", add = clap_complete::ArgValueCompleter::new(crate::completion::local))]
    source: String,
    /// Destination model, org/name.
    #[arg(value_name = "MODEL")]
    destination: String,
    /// Checkpoint lane, such as bf16 or fp8.
    #[arg(long, value_parser = api::model_ref::lane)]
    lane: String,
    /// Source format, such as h3.lora. Usually detected.
    #[arg(long = "source-format", value_name = "FORMAT")]
    format: Option<String>,
    /// What the source's model is, when it isn't detected: cozy.qwen3.lm/1, or your own, alice/my_dit/1. Of several components,
    /// name each: --arch vae=alice/my_vae/1.
    #[arg(long = "arch", value_name = "[COMPONENT=]ARCHITECTURE", value_parser = arch)]
    archs: Vec<(String, String)>,
    /// Mirror an author's model (admins). Optionally set its upstream URL.
    #[arg(long, value_name = "URL", num_args = 0..=1, default_missing_value = "")]
    mirror: Option<String>,
    #[arg(skip)]
    trained_on: Option<String>,
    #[arg(skip)]
    triggers: Option<Vec<String>>,
    #[arg(skip)]
    strength: Option<f64>,
    /// Base model or checkpoint. A Hub checkpoint takes only what it lacks from it (a LoRA, the adapter record its factors fit); a converted source's parts replace the base's. Add :component,… to place them.
    #[arg(long, value_name = "MODEL[:COMPONENT,…]")]
    base: Option<String>,
    /// Add a file as a component's asset, COMPONENT/PATH=FILE. Repeat for several.
    #[arg(long = "add", value_name = "COMPONENT/PATH=FILE")]
    add: Vec<String>,
    /// Publish the uploaded (and any quantized) checkpoints together as this release version (PEP 440).
    #[arg(long = "publish", value_name = "VERSION")]
    publish: Option<String>,
    /// Set the model's discovery family after upload. Use none to clear.
    #[arg(long)]
    family: Option<String>,
    /// Add a tag after upload. Repeat for multiple tags.
    #[arg(long = "tag", value_name = "TAG")]
    tag: Vec<String>,
    #[arg(skip)]
    quantize: Vec<String>,
    #[arg(skip)]
    package: Option<String>,
    #[command(flatten)]
    placement: crate::run::Placement,
}

/// `[COMPONENT=]ARCHITECTURE`; none is `*`, the only component with weights.
fn arch(value: &str) -> Result<(String, String), String> {
    let (component, arch) = value.split_once('=').unwrap_or(("*", value));
    match component.is_empty() || arch.is_empty() {
        true => Err("write [COMPONENT=]ARCHITECTURE, such as vae=alice/my_vae/1".into()),
        false => Ok((component.to_owned(), arch.to_owned())),
    }
}

fn quantize_lane(value: &str) -> Result<String, String> {
    api::model_ref::label("--quantize", value).map_err(|e| e.into_inner().message)
}

#[derive(clap::Args, Debug)]
struct ModelUpload {
    #[command(flatten)]
    upload: Upload,
    /// Quantize the uploaded checkpoint into this lane. Repeat for multiple lanes. Requires --package.
    #[arg(long = "quantize", value_name = "LANE", value_parser = quantize_lane, requires = "package")]
    quantize: Vec<String>,
    /// Package with the quantization recipe, [org/]name[@release] or ./dir. Required with --quantize.
    #[arg(long, requires = "quantize")]
    package: Option<String>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Quantize {
    /// Model release or checkpoint to read.
    model: String,
    /// Quantization lane declared by the package.
    #[arg(long, value_parser = api::model_ref::lane)]
    lane: String,
    /// Require this exact package recipe for the lane. Omit to select automatically.
    #[arg(long, value_name = "NAME", value_parser = recipe_name)]
    recipe: Option<String>,
    /// Package with the quantization recipe, [org/]name[@release] or ./dir.
    #[arg(long)]
    package: String,
    #[command(flatten)]
    placement: crate::run::Placement,
}

fn recipe_name(value: &str) -> Result<String, String> {
    api::model_ref::label("--recipe", value).map_err(|e| e.into_inner().message)
}

#[derive(clap::Args, Debug)]
struct LoraUpload {
    #[command(flatten)]
    upload: Upload,
    /// Base model or checkpoint this LoRA was trained on.
    #[arg(long)]
    trained_on: Option<String>,
    /// Override the LoRA's triggers, each kept whole. Repeat for several.
    #[arg(long = "trigger", value_name = "TRIGGER")]
    trigger: Vec<String>,
    /// Recommended LoRA strength.
    #[arg(long, allow_hyphen_values = true)]
    strength: Option<f64>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Publish {
    /// org/name.
    #[arg(value_name = "MODEL")]
    model: String,
    /// New, increasing release version (PEP 440).
    version: String,
    /// Checkpoint hashes, one per lane.
    #[arg(required = true, value_name = "CHECKPOINT")]
    checkpoints: Vec<String>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Unpublish {
    /// Named model release, org/name@version.
    #[arg(value_name = "MODEL@VERSION")]
    model: String,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Delete {
    /// org/name, org/name@version, or org/name@sha256:<checkpoint>.
    #[arg(value_name = "MODEL")]
    model: String,
}

async fn list(ctx: &Context, mut args: Ls, role: &str) -> Result<ExitCode, Error> {
    match args.on.clone() {
        Some(on) => {
            if args.family.is_some() || !args.tags.is_empty() || !args.no_tags.is_empty() || args.expert {
                output::warn("--family, --tag, --no-tag and --expert search the Hub; with --on they are ignored");
                args.family = None;
                args.tags.clear();
                args.no_tags.clear();
                args.expert = false;
            }
            machine::list(ctx, (on != "all").then_some(on), &args.query, role, args.limit, args.offset).await
        }
        None => catalog::search(ctx, args, role).await,
    }
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.verb {
        Verb::Ls(args) => list(ctx, args, "model").await,
        Verb::Show(args) => show::show(ctx, args.show, "model", args.gpu.as_deref().map(|gpus| (gpus, args.components.as_deref()))).await,
        Verb::Edit(args) => catalog::edit(ctx, args).await,
        Verb::Publish(args) => releases::publish(ctx, args, "model").await,
        Verb::Unpublish(args) => releases::unpublish(ctx, args, "model").await,
        Verb::Delete(args) => releases::delete(ctx, args, "model").await,
        Verb::Install(args) => machine::download(ctx, args).await,
        Verb::Uninstall(args) => machine::remove(ctx, &args.model, &args.on).await,
        Verb::Upload(mut args) => {
            args.upload.quantize = args.quantize;
            args.upload.package = args.package;
            machine::upload(ctx, args.upload, "model").await
        }
        Verb::Quantize(args) => quantize::quantize(ctx, args).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory as _, Parser};

    #[derive(Parser, Debug)]
    struct ModelCommand { #[command(flatten)] args: Args }
    #[derive(Parser, Debug)]
    struct LoraCommand { #[command(flatten)] args: LoraArgs }

    #[test]
    fn quantize_recipe_accepts_an_explicit_pin_and_keeps_lane_only_calls() {
        let args = ["model", "quantize", "org/model", "--package", "org/package", "--lane", "int8"];
        let Verb::Quantize(auto) = ModelCommand::try_parse_from(args).unwrap().args.verb else { panic!() };
        assert_eq!(auto.recipe, None);
        let parsed = ModelCommand::try_parse_from(args.into_iter().chain(["--recipe", "klein_int8"])).unwrap();
        let Verb::Quantize(pinned) = parsed.args.verb else { panic!() };
        assert_eq!(pinned.recipe.as_deref(), Some("klein_int8"));
        for invalid in ["", " ", "bad=name", "model.slot=foo"] {
            assert!(ModelCommand::try_parse_from(args.into_iter().chain(["--recipe", invalid])).is_err());
        }
    }

    #[test]
    fn catalog_paging_and_filters_parse_together() {
        let parsed = ModelCommand::try_parse_from(["model", "ls", "fox", "--family", "sdxl", "--tag", "art", "--no-tag", "nsfw", "--offset", "20", "--limit", "10"]).unwrap();
        let Verb::Ls(args) = parsed.args.verb else { panic!("expected catalog") };
        assert_eq!((args.offset, args.limit), (20, 10));
        assert_eq!(args.query, ["fox"]);
        assert_eq!(args.family.as_deref(), Some("sdxl"));
        assert_eq!(args.tags, ["art"]);
        assert_eq!(args.no_tags, ["nsfw"]);
        assert!(ModelCommand::try_parse_from(["model", "info", "author/model"]).is_err());
        assert!(ModelCommand::try_parse_from(["model", "ls", "--offset", "-1"]).is_err());
    }

    #[test]
    fn download_names_are_local_without_an_explicit_prefix() {
        for name in ["my-model", "local/my-model"] {
            let model = ModelCommand::try_parse_from(["model", "install", "hf://owner/model", name]).unwrap();
            let Verb::Install(model) = model.args.verb else { panic!("expected download") };
            assert_eq!(model.alias.as_deref(), Some("local/my-model"));
            let lora = LoraCommand::try_parse_from(["lora", "install", "civitai://123", name]).unwrap();
            let LoraVerb::Install(lora) = lora.args.verb else { panic!("expected download") };
            assert_eq!(lora.alias.as_deref(), Some("local/my-model"));
        }
        assert!(ModelCommand::try_parse_from(["model", "install", "hf://owner/model", "owner/model"]).is_err());
    }

    #[test]
    fn adapter_metadata_is_only_exposed_in_lora_commands() {
        for (flag, value) in [("--trigger", "word"), ("--strength", "0.5")] {
            let error = ModelCommand::try_parse_from(["model", "edit", "author/model", flag, value]).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
        }
        for (flag, value) in [("--trigger", "word"), ("--strength", "0.5"), ("--trained-on", "author/base")] {
            let error = ModelCommand::try_parse_from(["model", "upload", "file", "author/model", "--lane", "bf16", flag, value]).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
        }
        assert!(LoraCommand::try_parse_from(["lora", "edit", "author/adapter", "--trigger", "word", "--strength", "0.5"]).is_ok());
        LoraCommand::try_parse_from(["lora", "upload", "file", "author/adapter", "--lane", "bf16", "--trained-on", "base", "--strength", "0.5"]).unwrap_or_else(|error| panic!("{error}"));
        assert!(ModelCommand::try_parse_from(["model", "uninstall", "author/model"]).is_ok());
        assert!(LoraCommand::try_parse_from(["lora", "uninstall", "author/adapter"]).is_ok());
        assert!(LoraCommand::try_parse_from(["lora", "info", "author/adapter"]).is_err());
    }

    #[test]
    fn model_and_lora_help_list_their_public_controls() {
        let mut cli = crate::dev::hide(crate::Cli::command());
        cli.build();
        let names = |name: &str| cli.find_subcommand(name).unwrap().get_subcommands().filter(|command| !command.is_hide_set()).map(|command| command.get_name().to_owned()).collect::<Vec<_>>();
        assert_eq!(names("model"), ["ls", "show", "edit", "install", "uninstall", "upload", "quantize", "publish", "unpublish", "delete"]);
        assert_eq!(names("lora"), ["ls", "show", "install", "uninstall", "edit", "upload", "publish", "unpublish", "delete"]);
    }

    #[test]
    fn model_upload_one_shot_flags_parse_and_validate() {
        // Basic 1-step upload stays backwards-compatible with defaults.
        let basic = ModelCommand::try_parse_from(["model", "upload", "hf://org/model", "org/model", "--lane", "bf16"]).unwrap();
        let Verb::Upload(basic) = basic.args.verb else { panic!("expected upload") };
        assert!(basic.quantize.is_empty());
        assert_eq!(basic.package, None);
        assert_eq!(basic.upload.publish, None);
        assert_eq!(basic.upload.family, None);
        assert!(basic.upload.tag.is_empty());

        // Full one-shot upload + multi-lane quantize + publish + family + tags.
        let full = ModelCommand::try_parse_from([
            "model", "upload", "hf://black-forest-labs/FLUX.2-klein-9B", "black-forest-labs/flux-2-klein-9b",
            "--lane", "bf16",
            "--quantize", "int8", "--quantize", "fp8",
            "--package", "_/flux-2",
            "--publish", "0.1.0",
            "--family", "flux-2",
            "--tag", "fast", "--tag", "klein",
            "--on", "my-pod",
        ]).unwrap();
        let Verb::Upload(full) = full.args.verb else { panic!("expected upload") };
        assert_eq!(full.quantize, ["int8", "fp8"]);
        assert_eq!(full.package.as_deref(), Some("_/flux-2"));
        assert_eq!(full.upload.publish.as_deref(), Some("0.1.0"));
        assert_eq!(full.upload.family.as_deref(), Some("flux-2"));
        assert_eq!(full.upload.tag, ["fast", "klein"]);

        // --quantize without --package is rejected by clap.
        let missing_pkg = ModelCommand::try_parse_from([
            "model", "upload", "hf://org/m", "org/m", "--lane", "bf16", "--quantize", "int8",
        ]).unwrap_err();
        assert_eq!(missing_pkg.kind(), clap::error::ErrorKind::MissingRequiredArgument);

        // --package without --quantize is rejected by clap.
        let missing_quant = ModelCommand::try_parse_from([
            "model", "upload", "hf://org/m", "org/m", "--lane", "bf16", "--package", "_/flux-2",
        ]).unwrap_err();
        assert_eq!(missing_quant.kind(), clap::error::ErrorKind::MissingRequiredArgument);

        // Invalid --quantize lane error names --quantize rather than --lane.
        let bad_quant = ModelCommand::try_parse_from([
            "model", "upload", "hf://org/m", "org/m", "--lane", "bf16", "--quantize", "bad lane", "--package", "_/flux-2",
        ]).unwrap_err();
        let bad_msg = bad_quant.to_string();
        assert!(bad_msg.contains("--quantize"), "expected --quantize in error, got: {bad_msg}");

        // --quantize/--package are not exposed on `lora upload`.
        for (flag, val) in [("--quantize", "int8"), ("--package", "_/flux-2")] {
            let err = LoraCommand::try_parse_from(["lora", "upload", "file", "org/adapter", "--lane", "bf16", flag, val]).unwrap_err();
            assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);
        }
    }

    #[test]
    fn expert_flags_parse_on_model_and_lora_ls_and_edit() {
        let model_ls = ModelCommand::try_parse_from(["model", "ls", "--expert"]).unwrap();
        let Verb::Ls(ls) = model_ls.args.verb else { panic!("expected ls") };
        assert!(ls.expert);

        let lora_ls = LoraCommand::try_parse_from(["lora", "ls", "--expert"]).unwrap();
        let LoraVerb::Ls(lora_ls) = lora_ls.args.verb else { panic!("expected lora ls") };
        assert!(lora_ls.expert);

        let edit_json = ModelCommand::try_parse_from([
            "model",
            "edit",
            "crody/nova-anime-xl",
            "--expert",
            r#"{"summary":"Anime SDXL","capabilities":["t2i"]}"#,
        ])
        .unwrap();
        let Verb::Edit(edit_json) = edit_json.args.verb else { panic!("expected edit") };
        assert_eq!(edit_json.model, "crody/nova-anime-xl");
        assert_eq!(
            edit_json.expert.as_deref(),
            Some(r#"{"summary":"Anime SDXL","capabilities":["t2i"]}"#)
        );

        let edit_clear =
            ModelCommand::try_parse_from(["model", "edit", "crody/nova-anime-xl", "--expert", "none"])
                .unwrap();
        let Verb::Edit(edit_clear) = edit_clear.args.verb else { panic!("expected edit") };
        assert_eq!(edit_clear.expert.as_deref(), Some("none"));

        let lora_edit = LoraCommand::try_parse_from([
            "lora",
            "edit",
            "studio/ink-lora",
            "--expert",
            "@expert.json",
        ])
        .unwrap();
        let LoraVerb::Edit(lora_edit) = lora_edit.args.verb else { panic!("expected lora edit") };
        assert_eq!(lora_edit.edit.expert.as_deref(), Some("@expert.json"));
    }
}
