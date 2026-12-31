//! The packages that this `cozy` carries. Nothing is installed for them, and the Hub needn't be reached.
use api::{
    builtins::{self, BuiltinPackage},
    calcifer::hub::PackageDetail,
};
use serde::Serialize;
use std::process::ExitCode;

use crate::{
    Context,
    output::{self, Record, Table},
};

#[derive(Serialize)]
pub(super) struct BuiltIn {
    package: String,
    title: String,
    summary: &'static str,
    release: &'static str,
    functions: Vec<String>,
}

impl BuiltIn {
    /// `None` for one that this build can't run, or has only for Cozy's own use.
    fn of(package: &BuiltinPackage) -> Option<Self> {
        let functions: Vec<String> = package.interface().public().into_iter().map(str::to_owned).collect();
        (package.servable().is_ok() && !functions.is_empty()).then(|| Self {
            package: package.shown(),
            title: package.title(),
            summary: package.summary,
            release: api::release(),
            functions,
        })
    }
}

/// Those that have every word in their name, title, summary or functions, and the one that the words name in any spelling a run takes,
/// with its function or without; all of them with no words.
pub(super) fn matching(words: &[String]) -> Vec<BuiltIn> {
    let asked = words.join("-");
    let named = named(&asked).or_else(|| named(asked.rsplit_once('/')?.0)).map(|it| it.package);
    let words: Vec<String> = words.iter().flat_map(|word| word.split_whitespace()).map(str::to_lowercase).collect();
    let says = |it: &BuiltIn| {
        let text = format!("{} {} {} {}", it.package, it.title, it.summary, it.functions.join(" ")).to_lowercase();
        named.as_ref() == Some(&it.package) || words.iter().all(|word| text.contains(word))
    };
    builtins::all().iter().filter_map(BuiltIn::of).filter(says).collect()
}

/// The one that `[_/]name[@release]` names. A machine runs its own built-ins, whatever release is named.
pub(super) fn named(package: &str) -> Option<BuiltIn> {
    BuiltIn::of(builtins::find(package)?)
}

pub(super) fn print(ctx: &Context, packages: &[BuiltIn]) {
    if packages.is_empty() {
        return;
    }
    let mut table = Table::new(ctx, ["BUILT IN", "FUNCTIONS", "WHAT"]);
    for it in packages {
        table = table.row([it.package.clone(), it.functions.join(", "), it.summary.to_owned()]);
    }
    table.note("built into Cozy, nothing to install · cozy run <package>/<function> --describe").print();
}

/// The Hub's form for a package that has no releases there, and what's built in.
#[derive(Serialize)]
struct Shown<'a> {
    #[serde(flatten)]
    hub: PackageDetail,
    built_in: &'a BuiltIn,
}

pub(super) fn show(ctx: &Context, it: &BuiltIn) -> ExitCode {
    if ctx.json {
        output::json(&Shown { hub: PackageDetail { package: it.package.clone(), ..Default::default() }, built_in: it });
        return ExitCode::SUCCESS;
    }
    Record::new()
        .field("package", &it.package)
        .field("title", &it.title)
        .field("summary", it.summary)
        .field("installed", format!("built into Cozy {}", it.release))
        .field("functions", it.functions.join(", "))
        .print(ctx);
    let next: Vec<String> = it.functions.iter().map(|function| format!("cozy run {}/{function} --describe", it.package)).collect();
    output::next(ctx, &next.iter().map(String::as_str).collect::<Vec<_>>());
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_packages_are_listed_and_shown_with_their_functions() {
        let all = matching(&[]);
        let birefnet = all.iter().find(|it| it.package == "birefnet").expect("listed");
        assert_eq!(birefnet.functions, ["remove_background"]);
        assert!(all.iter().all(|it| !it.functions.is_empty() && !it.functions.iter().any(|function| function == "quantize")));

        let found = |words: &str| matching(&[words.to_owned()]).into_iter().map(|it| it.package).collect::<Vec<_>>();
        assert_eq!(found("Remove_Background"), ["birefnet"]);
        assert!(found("no such thing").is_empty());
        assert!(found("someone/birefnet").is_empty());
        for (spelling, package) in [
            ("flux-3-klein", "flux.3-klein"),
            ("minimax_h3", "minimax-h3"),
            ("ph3-image", "p-h3-image"),
            ("_/birefnet", "birefnet"),
            ("birefnet/remove_background", "birefnet"),
        ] {
            assert!(found(spelling).contains(&package.to_owned()), "{spelling}: {:?}", found(spelling));
        }

        for name in ["birefnet", "_/birefnet", "BiRefNet@0.1.0"] {
            assert_eq!(named(name).expect(name).package, "birefnet");
        }
        for name in ["someone/birefnet", "sdxl"] {
            assert!(named(name).is_none(), "{name} isn't built in");
        }
    }
}
