//! The packages a machine can run (cr-426): each entry is a `cozy.package/1` interface and where it
//! came from. Built-ins come from the runtime binary's `--describe`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    calcifer::tool::{self, Tool},
    interface::Interface,
    names::ROOT,
    target::Published,
};

/// The format tag of `cozy __cozy_runtime --describe` output.
pub const DESCRIBE_FORMAT: &str = "cozy.describe/1";

/// What a registry entry runs on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Source {
    /// Compiled into the runtime binary with this sha256; `application` is its worker entry.
    Builtin {
        runtime_sha256: String,
        application: String,
    },
}

/// One package this machine can run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// Canonical `org/name` (`_/flux-2`).
    pub package: String,
    pub release: String,
    /// Other accepted names (`_/flux-3-klein`).
    pub aliases: Vec<String>,
    /// Card tie-breakers within a release.
    pub revision: u64,
    pub updated_at: String,
    /// The `cozy.package/1` document.
    pub interface: Value,
    pub source: Source,
}

impl Entry {
    pub fn summary(&self) -> &str {
        self.interface["summary"].as_str().unwrap_or_default()
    }

    /// `llm` (served by cozy-llama) or `strassen` (the runtime), from the interface's family.
    pub fn runtime(&self) -> &'static str {
        if self.interface["family"] == "llm" {
            "llm"
        } else {
            "strassen"
        }
    }

    pub fn title(&self) -> String {
        tool::package_title(&self.package, self.summary())
    }

    /// Its canvas tools, each carrying the package's title.
    pub fn tools(&self) -> Vec<Tool> {
        let Ok(interface) = Interface::parse(&self.interface) else {
            return Vec::new();
        };
        let title = self.title();
        let mut tools = tool::tools_of(&self.package, &self.release, &interface, self.summary());
        for tool in &mut tools {
            tool.package_title.clone_from(&title);
        }
        tools
    }
}

/// Every package a machine can run, sorted by package, each name owned by one package.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Registry {
    pub packages: Vec<Entry>,
}

/// `flux-2`, `_/flux-2` or `_/Flux-2@0.13.2` as lowercase `org/name`.
pub fn normalize(raw: &str) -> String {
    let name = raw
        .trim()
        .split('@')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if name.is_empty() || name.contains('/') {
        name
    } else {
        format!("{ROOT}/{name}")
    }
}

impl Registry {
    /// Reads `--describe` output from a runtime binary whose sha256 is `runtime_sha256`.
    pub fn from_describe(document: &str, runtime_sha256: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Document {
            format: String,
            packages: Vec<Described>,
        }
        #[derive(Deserialize)]
        struct Described {
            aliases: Vec<String>,
            application: String,
            interface: Value,
            revision: u64,
            updated_at: String,
        }
        let document: Document =
            serde_json::from_str(document).map_err(|e| format!("invalid describe output: {e}"))?;
        if document.format != DESCRIBE_FORMAT {
            return Err(format!(
                "describe output is `{}`, not `{DESCRIBE_FORMAT}`",
                document.format
            ));
        }
        let mut packages = Vec::with_capacity(document.packages.len());
        for described in document.packages {
            let package = described.interface["package"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            Interface::parse(&described.interface).map_err(|e| format!("{package}: {e}"))?;
            if package.is_empty() || described.application.trim().is_empty() {
                return Err(format!(
                    "described package `{package}` lacks a name or application"
                ));
            }
            packages.push(Entry {
                release: described.interface["release"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                package,
                aliases: described.aliases,
                revision: described.revision,
                updated_at: described.updated_at,
                interface: described.interface,
                source: Source::Builtin {
                    runtime_sha256: runtime_sha256.to_owned(),
                    application: described.application,
                },
            });
        }
        Self::new(packages)
    }

    /// Refuses a name or application claimed by two packages.
    pub fn new(mut packages: Vec<Entry>) -> Result<Self, String> {
        packages.sort_by(|a, b| a.package.cmp(&b.package));
        let mut names: HashMap<String, &str> = HashMap::new();
        let mut applications: HashMap<String, &str> = HashMap::new();
        for entry in &packages {
            for name in std::iter::once(&entry.package).chain(&entry.aliases) {
                let key = normalize(name);
                if let Some(owner) = names.insert(key.clone(), &entry.package)
                    && owner != entry.package
                {
                    return Err(format!("`{key}` names both {owner} and {}", entry.package));
                }
            }
            let Source::Builtin { application, .. } = &entry.source;
            if let Some(owner) =
                applications.insert(application.trim().to_ascii_lowercase(), &entry.package)
            {
                return Err(format!(
                    "application `{application}` serves both {owner} and {}",
                    entry.package
                ));
            }
        }
        Ok(Self { packages })
    }

    /// Every package's canvas tools.
    pub fn tools(&self) -> Vec<Tool> {
        self.packages.iter().flat_map(Entry::tools).collect()
    }

    /// A tool by id (`flux-2/image`, `_/flux-2/image`), or a single-function package by name.
    pub fn tool_of(&self, tool_id: &str) -> Option<Tool> {
        let parsed = Published::parse(crate::calcifer::node::plain(tool_id.trim())).ok()?;
        let tools = self.find(&parsed.package)?.tools();
        match parsed.function.as_deref() {
            Some(function) => tools.into_iter().find(|tool| tool.function == function),
            None if tools.len() == 1 => tools.into_iter().next(),
            None => None,
        }
    }

    /// By canonical name, short name, versioned ref or alias.
    pub fn find(&self, name: &str) -> Option<&Entry> {
        let needle = normalize(name);
        if needle.is_empty() {
            return None;
        }
        self.packages.iter().find(|entry| {
            entry.package.eq_ignore_ascii_case(&needle)
                || entry
                    .aliases
                    .iter()
                    .any(|alias| alias.eq_ignore_ascii_case(&needle))
        })
    }

    /// By a built-in's worker application (`flux_2:app`); only `module:attribute` strings match.
    pub fn find_by_application(&self, application: &str) -> Option<&Entry> {
        let wanted = application.trim();
        if !wanted.contains(':') {
            return None;
        }
        self.packages.iter().find(|entry| match &entry.source {
            Source::Builtin { application, .. } => application.eq_ignore_ascii_case(wanted),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builtins() -> Registry {
        Registry::from_describe(&crate::builtins::described(), "ab12")
            .expect("today's built-ins form a registry")
    }

    #[test]
    fn describe_output_resolves_every_name_as_builtins_does() {
        let registry = builtins();
        assert_eq!(registry.packages.len(), crate::builtins::all().len());
        for builtin in crate::builtins::all() {
            let entry = registry.find(builtin.package).expect(builtin.package);
            assert_eq!(entry.release, builtin.release);
            assert_eq!(entry.interface, builtin.interface_value());
            let source = Source::Builtin {
                runtime_sha256: "ab12".into(),
                application: builtin.application.into(),
            };
            assert_eq!(entry.source, source);
            let mut names: Vec<String> = builtin
                .aliases
                .iter()
                .map(|alias| (*alias).to_owned())
                .collect();
            names.push(builtin.shown());
            names.push(format!(
                "{}@{}",
                builtin.package.to_ascii_uppercase(),
                builtin.release
            ));
            for name in &names {
                assert_eq!(
                    registry.find(name).map(|e| e.package.as_str()),
                    Some(builtin.package),
                    "{name}"
                );
                assert_eq!(
                    crate::builtins::find(name).map(|b| b.package),
                    Some(builtin.package),
                    "{name}"
                );
            }
            let by_application = registry
                .find_by_application(builtin.application)
                .map(|e| e.package.as_str());
            assert_eq!(by_application, Some(builtin.package));
        }
        assert!(registry.find("nonexistent-model").is_none());
        assert!(registry.find_by_application("flux_2").is_none());
    }

    #[test]
    fn tools_titles_and_runtimes_match_the_builtins() {
        let registry = builtins();
        let mut tools = registry.tools();
        let mut expected = crate::builtins::tools();
        tools.sort_by(|a, b| a.id.cmp(&b.id));
        expected.sort_by(|a, b| a.id.cmp(&b.id));
        assert_eq!(tools, expected);
        for builtin in crate::builtins::all() {
            let entry = registry.find(builtin.package).expect(builtin.package);
            assert_eq!(entry.title(), builtin.title());
            assert_eq!(entry.summary(), builtin.summary);
            assert_eq!(entry.runtime(), builtin.runtime.as_str());
        }
    }

    #[test]
    fn tool_of_resolves_every_tool_as_builtins_does() {
        let registry = builtins();
        let mut ids: Vec<String> = crate::builtins::tools()
            .into_iter()
            .map(|tool| tool.id)
            .collect();
        ids.extend(ids.clone().into_iter().map(|id| format!("_/{id}")));
        ids.extend(crate::builtins::all().iter().map(|b| b.shown()));
        ids.extend(["seedvr/upscale", "", "flux-2/nonexistent"].map(str::to_owned));
        for id in &ids {
            assert_eq!(registry.tool_of(id), crate::builtins::tool_of(id), "{id}");
        }
    }

    #[test]
    fn installed_package_names_resolve_as_builtins_do() {
        use crate::calcifer::tool::{InstalledPackage, PackageSource};
        for builtin in crate::builtins::all() {
            let installed = InstalledPackage {
                package: builtin.package.into(),
                aliases: builtin.aliases.iter().map(|a| (*a).to_owned()).collect(),
                name: builtin.shown(),
                title: String::new(),
                summary: String::new(),
                source: PackageSource::Builtin,
                runtime: None,
                version: builtin.release.into(),
                sha256: None,
                size_bytes: None,
                wit_version: None,
                installed_at_ms: None,
                tools: Vec::new(),
                removable: false,
            };
            let mut names: Vec<String> = builtin.aliases.iter().map(|a| (*a).to_owned()).collect();
            names.push(builtin.shown());
            names.push(format!(
                "{}@{}",
                builtin.package.to_ascii_uppercase(),
                builtin.release
            ));
            for name in &names {
                assert!(installed.is_named(name), "{name}");
            }
            for other in crate::builtins::all() {
                let same = other.package == builtin.package;
                assert_eq!(
                    installed.is_named(other.package),
                    same,
                    "{} {}",
                    builtin.package,
                    other.package
                );
            }
            assert!(!installed.is_named(""));
            assert!(!installed.is_named(&format!("{}/image", builtin.shown())));
        }
    }

    #[test]
    fn only_packages_declaring_no_prompting_get_the_generic_expander_rewriter() {
        // Built-ins carry only the rewriters they declare, as when `builtins::find` decided.
        for builtin in crate::builtins::all() {
            let iface = builtin.interface();
            for tool in builtin.tools() {
                if tool.native_rewriter.is_some() {
                    let declared = crate::prompt_compiler::resolve_native_rewriter_config(
                        Some(&iface),
                        &tool.function,
                    );
                    assert!(
                        declared.is_some(),
                        "{} fabricated a native rewriter",
                        tool.id
                    );
                }
            }
        }
        // The same declarations under another name: prompting without a rewriter gets none, and
        // no prompting at all gets the generic expander-slot rewriter.
        let mut doc = crate::builtins::find("minimax-h3-image")
            .unwrap()
            .interface_value();
        doc["package"] = "acme/custom".into();
        for set in doc["prompting"].as_object_mut().unwrap().values_mut() {
            for dialect in set.as_object_mut().unwrap().values_mut() {
                dialect.as_object_mut().unwrap().remove("native_rewriter");
            }
        }
        let declared = Interface::parse(&doc).unwrap();
        let tools = tool::tools_of("acme/custom", "0.1.0", &declared, "Custom");
        assert!(!tools.is_empty());
        assert!(tools.iter().all(|t| t.native_rewriter.is_none()));
        doc.as_object_mut().unwrap().remove("prompting");
        for function in doc["functions"].as_array_mut().unwrap() {
            function.as_object_mut().unwrap().remove("prompting");
        }
        let bare = Interface::parse(&doc).unwrap();
        let tools = tool::tools_of("acme/custom", "0.1.0", &bare, "Custom");
        assert!(tools.iter().any(|t| {
            t.native_rewriter
                .as_ref()
                .is_some_and(|r| r.slots.iter().any(|s| s == "expander"))
        }));
    }

    #[test]
    fn refuses_a_name_or_application_owned_twice_and_a_foreign_format() {
        let base = builtins().packages;
        let twin = |aliases: Vec<String>, application: &str| {
            let mut twin = base[0].clone();
            twin.package = "_/twin".into();
            twin.aliases = aliases;
            twin.source = Source::Builtin {
                runtime_sha256: "ab12".into(),
                application: application.into(),
            };
            twin
        };
        let with = |extra: Entry| {
            let mut all = base.clone();
            all.push(extra);
            Registry::new(all)
        };
        let taken = with(twin(vec![base[1].package.to_ascii_uppercase()], "twin:app")).unwrap_err();
        assert!(taken.contains("names both"), "{taken}");
        let Source::Builtin { application, .. } = &base[0].source;
        let shared = with(twin(Vec::new(), application.as_str())).unwrap_err();
        assert!(shared.contains("serves both"), "{shared}");
        assert!(with(twin(Vec::new(), "twin:app")).is_ok());
        let foreign = crate::builtins::described().replace(DESCRIBE_FORMAT, "cozy.describe/0");
        assert!(Registry::from_describe(&foreign, "ab12").is_err());
    }
}
