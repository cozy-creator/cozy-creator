//! The packages that this `cozy` carries. Nothing is installed for them, and the Hub needn't be reached.
use api::builtins::{self, BuiltinPackage};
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
            release: api::RELEASE,
            functions,
        })
    }
}

/// Those that have every word in their name, title, summary or functions; all of them with no words.
pub(super) fn matching(words: &[String]) -> Vec<BuiltIn> {
    let words: Vec<String> = words.iter().flat_map(|word| word.split_whitespace()).map(str::to_lowercase).collect();
    let says = |it: &BuiltIn| {
        let text = format!("{} {} {} {}", it.package, it.title, it.summary, it.functions.join(" ")).to_lowercase();
        words.iter().all(|word| text.contains(word))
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
        table = table.row([it.package.clone(), it.functions.join(", "), it.title.clone()]);
    }
    table.note("built into Cozy, nothing to install · cozy run <package>/<function> --describe").print();
}

pub(super) fn show(ctx: &Context, it: &BuiltIn) -> ExitCode {
    if ctx.json {
        output::json(&serde_json::json!({ "built_in": it }));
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

        for name in ["birefnet", "_/birefnet", "BiRefNet@0.1.0"] {
            assert_eq!(named(name).expect(name).package, "birefnet");
        }
        for name in ["someone/birefnet", "sdxl"] {
            assert!(named(name).is_none(), "{name} isn't built in");
        }
    }
}
