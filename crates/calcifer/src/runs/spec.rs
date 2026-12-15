//! What a run sends: the machine's `RunSpec`, frozen at submit, inside Calcifer's `SubmitRun`.
use std::path::PathBuf;

use api::{
    calcifer::{On, StagedInput, SubmitRun, Warning},
    choices::{self, Choice},
    error::{Error, Kind},
    interface::Callable,
    machine as v1,
};

use super::bind::Bound;

/// A function as a run names it: a published release's, or local code's.
pub(crate) struct Call<'a> {
    /// `org/pkg`, or local code's `local/<dist>`.
    pub package: &'a str,
    pub source: Source<'a>,
    pub callable: &'a Callable,
    /// 0: every GPU the run's slots support on its machine.
    pub gpus: u32,
    /// The main model's lane; empty: the Hub's pick for the machine.
    pub lane: String,
    /// `--attention-kernel`; empty: the machine's own selection.
    pub attention_kernel: &'a str,
    /// Dev-only `--attention-capture`; empty: none.
    pub attention_capture: &'a str,
}

/// Where the machine finds the function's code.
pub(crate) enum Source<'a> {
    /// A published release; none: the one the machine holds, else the newest. With the digest its files must have (the card this
    /// computer keeps, xs-196); empty: none. Optional third field carries a controller-staged install card digest (`Release.card`).
    Release(Option<&'a str>, &'a str, Option<&'a str>),
    /// Local code the machine installed under `installation`, from `source`, for `owner`.
    Local {
        source: &'a v1::LocalSource,
        installation: Option<&'a str>,
    },
}

impl Call<'_> {
    /// The run's name for people: `org/pkg/fn[@release]`, `local/<dist>/fn`.
    pub(crate) fn target(&self) -> String {
        let target = format!("{}/{}", self.package, self.callable.name);
        match self.source {
            Source::Release(Some(release), _, _) => format!("{target}@{release}"),
            _ => target,
        }
    }

    /// A CALL of the function with `bound`.
    pub(crate) fn spec(&self, bound: &Bound) -> Result<v1::RunSpec, Error> {
        Ok(v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(match self.source {
                Source::Release(..) => v1::Source::Release(self.release()),
                // The same source as the install: unchanged, the machine installs nothing again.
                Source::Local { source, .. } => v1::Source::Local(source.clone()),
            }),
            entrypoint: self.callable.name.clone(),
            payload: Some(bound.canonical_payload()),
            inputs: bound
                .files
                .iter()
                .map(|f| v1::InputFile {
                    field: f.field.clone(),
                    digest: f.digest.to_string(),
                    length: f.length,
                    media_type: f.media_type.clone(),
                    order: f.order,
                })
                .collect(),
            models: choices::wire(&bound.models)?,
            weights_destination: bound.destination.clone().unwrap_or_default(),
            attention_kernel: self.attention_kernel.to_owned(),
            attention_capture: self.attention_capture.to_owned(),
            gpus: self.gpus,
            lane: self.lane.clone(),
            ..Default::default()
        })
    }

    /// A WARM run that sets the function's place in the machine's warm set: Calcifer merges
    /// this one item into the set the machine last reported, and level 0 takes it out.
    pub(crate) fn warm(&self, level: v1::WarmLevel, models: &[Choice], payload: Option<v1::Json>) -> Result<v1::RunSpec, Error> {
        let source = match self.source {
            Source::Release(..) => v1::WarmSource::Release(self.release()),
            Source::Local {
                installation: Some(installation),
                ..
            } => v1::WarmSource::Installation(installation.to_owned()),
            // A kept interface names no installation; a warm set always installs first.
            Source::Local {
                installation: None, ..
            } => {
                return Err(Error::new(
                    Kind::Internal,
                    "local_warm_uninstalled",
                    "a warm set of local code needs the installation its install named",
                ));
            }
        };
        let item = v1::WarmItem {
            source: Some(source),
            entrypoint: self.callable.name.clone(),
            models: choices::wire(models)?,
            level,
            lane: self.lane.clone(),
            payload,
            ..Default::default()
        };
        Ok(v1::RunSpec {
            kind: v1::RunKind::Warm,
            set: Some(v1::WarmSet { items: vec![item] }),
            ..Default::default()
        })
    }

    /// The submission Calcifer records: the spec, the files a call reads, and its warnings.
    pub(crate) fn submission(
        &self,
        on: On,
        hub: &str,
        spec: &v1::RunSpec,
        bound: Option<&Bound>,
        out: Option<PathBuf>,
    ) -> SubmitRun {
        let target = self.target();
        let kind = super::kind(spec);
        let inputs = bound.map_or_else(Vec::new, |b| {
            let files = b
                .files
                .iter()
                .filter(|f| f.remote.is_none())
                .map(|f| StagedInput {
                    path: f.path.clone(),
                    digest: f.digest,
                    length: f.length,
                });
            files.chain(b.tree_files.iter().cloned()).collect()
        });
        let ignored = bound
            .and_then(|b| b.warning(&target))
            .map(|message| Warning {
                code: "request_fields_ignored".into(),
                message,
            });
        let cuts = bound.into_iter().flat_map(|b| &b.cuts).map(|cut| Warning {
            code: "input_cut".into(),
            message: cut.to_string(),
        });
        let limits = bound.into_iter().flat_map(|b| &b.cut).map(|cut| Warning {
            code: "input_limit".into(),
            message: cut.clone(),
        });
        let unused = bound.into_iter().flat_map(|b| &b.unused).map(|line| Warning {
            code: api::calcifer::MENTION_UNUSED.into(),
            message: line.clone(),
        });
        let warnings = ignored.into_iter().chain(cuts).chain(limits).chain(unused).collect();
        SubmitRun { project: None,
            agreed: None,
            stays: api::calcifer::tool::stays(self.callable),
            placed: false,
            on,
            hub: hub.to_owned(),
            kind,
            target,
            spec: spec.clone(),
            inputs,
            held: vec![],
            out,
            warnings,
        }
    }

    fn release(&self) -> v1::Release {
        let (release, digest, card) = match self.source {
            Source::Release(release, digest, card) => {
                (release.unwrap_or_default(), digest, card.unwrap_or_default())
            }
            Source::Local { .. } => ("", "", ""),
        };
        v1::Release {
            package: self.package.to_owned(),
            release: release.to_owned(),
            digest: digest.to_owned(),
            card: card.to_owned(),
        }
    }
}
