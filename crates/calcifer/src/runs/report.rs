//! What a run's machine measured (`Outcome.measurements`, `Call.measurements`), worked out into
//! `api::calcifer::report::Report` for `GET /v1/runs/{id}?detail=full`: where each executor's time went, its models and kernels, and the
//! most memory each GPU had in use.
use std::collections::BTreeMap;

use api::{
    calcifer::{Call, Run},
    calcifer::report::{self, Report},
};
use serde::Deserialize;

/// The run's report: its own executor's measurements over its execution, then each call's over
/// its call. None when nothing measured it.
pub(crate) fn of(run: &Run) -> Option<Report> {
    // On the machine's clock, as its calls' spans are: settling can come long after it finished.
    let execution = (run.started_at_ms.or(run.settled_at_ms.zip(run.execution_ms).map(|(end, ms)| end - ms as i64)))
        .zip(run.execution_ms)
        .map(|(start, ms)| (start, start + ms as i64));
    let measured = measured(run.measurements.as_ref().map(|m| (m, execution)), &run.calls);
    if measured.is_empty() {
        return None;
    }
    let mut pins: Vec<String> = (measured.iter())
        .flat_map(|m| &m.m.execution.gpus)
        .map(|gpu| gpu.attention.requested.clone())
        .filter(|pin| !pin.is_empty())
        .collect();
    pins.sort_unstable();
    pins.dedup();
    let measured = measured
        .iter()
        .map(|m| report::Measured {
            by: m.who.clone(),
            stages: stages(m),
            models: models(m),
            components: components(m),
            kernels: kernels(m),
            memory: memory(m),
        })
        .collect();
    Some(Report { attention_pins: pins, measured })
}

/// What an executor measured (`Outcome.measurements`, `Call.measurements`), read tolerantly: a
/// newer machine's fields are ignored and absent ones are empty.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Measurements {
    #[serde(deserialize_with = "lenient")]
    attribution: Attribution,
    #[serde(deserialize_with = "lenient")]
    execution: Execution,
    #[serde(deserialize_with = "lenient")]
    observations: Vec<Observation>,
    /// The models it ran, as its machine resolved them.
    #[serde(deserialize_with = "lenient")]
    models: Vec<Model>,
    #[serde(deserialize_with = "lenient")]
    memory: Memory,
}

/// A field of a shape Calcifer does not read (`null`, a newer one) reads as empty: it never
/// takes the other measurements with it.
fn lenient<'de, D: serde::Deserializer<'de>, T: Default + serde::de::DeserializeOwned>(d: D) -> Result<T, D::Error> {
    Ok(T::deserialize(serde_json::Value::deserialize(d)?).unwrap_or_default())
}

/// Its executor's memory (Engine's `call_memory`).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Memory {
    #[serde(deserialize_with = "each")]
    driver: Vec<DriverMemory>,
}

/// What the driver read on one GPU: the only peak that was ever on the card.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct DriverMemory {
    gpu: u32,
    peak_bytes: Option<u64>,
}

/// Each row of a list that reads, the others left out.
fn each<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(d: D) -> Result<Vec<T>, D::Error> {
    let rows = Vec::<serde_json::Value>::deserialize(d).unwrap_or_default();
    Ok(rows.into_iter().filter_map(|row| T::deserialize(row).ok()).collect())
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Attribution {
    stages: BTreeMap<String, Track>,
    steps: BTreeMap<String, Track>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Track {
    count: u64,
    total_ms: f64,
    started_unix_ms: i64,
    ended_unix_ms: Option<i64>,
    first_ms: Option<f64>,
    last_ms: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Execution {
    gpus: Vec<Gpu>,
    /// The executor's start: its fork, imports and CUDA initialization, one after another.
    executor: Option<Legs>,
    /// Its construction's preparation (qualifying, constructing, registering its models).
    construction: Option<Legs>,
    /// Each on-demand model's build, by slot, made inside the stage that first used it.
    on_demand: BTreeMap<String, Legs>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Legs {
    legs_ms: BTreeMap<String, f64>,
    started_unix_ms: Option<i64>,
    prepare_ms: Option<f64>,
    prepared_unix_ms: Option<i64>,
}

impl Legs {
    /// When it ran: an executor from its start for its legs' sum, a construction for its
    /// `prepare_ms` until it was prepared.
    fn span(&self) -> Option<(f64, f64)> {
        match (self.started_unix_ms, self.prepare_ms, self.prepared_unix_ms) {
            (Some(start), _, _) => Some((
                start as f64,
                start as f64 + self.legs_ms.values().sum::<f64>(),
            )),
            (None, Some(ms), Some(end)) if ms > 0.0 => Some((end as f64 - ms, end as f64)),
            _ => None,
        }
    }

    /// Its three longest legs, a construction's sub-legs aside.
    fn longest(&self) -> Vec<report::Leg> {
        let mut legs: Vec<(&String, &f64)> =
            self.legs_ms.iter().filter(|(name, ms)| **ms >= 1.0 && !name.contains("construct.")).collect();
        legs.sort_by(|a, b| b.1.total_cmp(a.1));
        legs.iter().take(3).map(|(name, ms)| report::Leg { name: (*name).clone(), ms: **ms }).collect()
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Gpu {
    gpu: Option<i64>,
    arch: String,
    attention: Attention,
    /// Where each package Triton set it loaded came from: `shipped`, `compiled` (`compile_ms`) or `store`.
    kernels: Vec<PackageSet>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct PackageSet {
    kernel: String,
    source: String,
    compile_ms: f64,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Attention {
    /// The request's pin ("" = the machine's own selection).
    requested: String,
    kernels: Vec<Kernel>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Kernel {
    kernel: String,
    state: String,
    served: bool,
    progress: Option<f64>,
    compile_ms: f64,
    detail: String,
}

/// One kernel choice the executor confessed: `attention.selected` and `gemm.selected` per
/// component, `gemm.fallback` when a component's GEMM leaf could not serve (its log warns).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Observation {
    name: String,
    value: serde_json::Value,
    fields: Fields,
}

impl Observation {
    fn value(&self) -> String {
        match &self.value {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Fields {
    component: String,
    format: String,
    wanted: String,
    served: String,
    reason: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Model {
    slot: String,
    #[serde(rename = "repository")]
    model: String,
    release: String,
    lane: String,
    /// The header's precision family (`int8`, …), shown beside the lane.
    precision: String,
    manifest: String,
    /// The LoRAs on it, as the run named them.
    adapters: Vec<Adapter>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Adapter {
    model: String,
    strength: f64,
    components: Vec<String>,
}


/// One executor's measurements, by who measured them (`run`, or the call's index), and the
/// span they account for: the run's execution, or the call from its call to its end. The run's
/// calls account for their own spans within it.
struct Measured {
    who: String,
    span: Option<(i64, i64)>,
    calls: Vec<(i64, i64)>,
    m: Measurements,
}

type Span = Option<(i64, i64)>;

/// The run's measurements and each call's, by where it sits (`0`, `0/1`): what each made covers its
/// own calls' time.
fn measured(own: Option<(&serde_json::Value, Span)>, calls: &[Call]) -> Vec<Measured> {
    let read = |who: String, m: &serde_json::Value, span: Span, within: Vec<(i64, i64)>| {
        let m = Measurements::deserialize(m).ok()?;
        Some(Measured { who, span, calls: within, m })
    };
    let span = |c: &Call| (c.finished_at_ms >= c.called_at_ms).then_some((c.called_at_ms, c.finished_at_ms));
    let paths: Vec<String> = calls.iter().map(Call::path).collect();
    let under = |of: Option<&str>| -> Vec<(i64, i64)> {
        let within = calls.iter().zip(&paths).filter(|(_, path)| path.rsplit_once('/').map(|(parent, _)| parent) == of);
        within.filter_map(|(c, _)| span(c)).collect()
    };
    let own = own.and_then(|(m, own)| read("run".into(), m, own, under(None)));
    let calls = calls.iter().zip(&paths).filter_map(|(c, path)| read(path.clone(), c.measurements.as_ref()?, span(c), under(Some(path.as_str()))));
    own.into_iter().chain(calls).collect()
}

/// Where the span's time went, in the order it ran: the executor's start and its construction
/// when they ran inside it (a warm executor's were an earlier call's), each stage with its steps,
/// and last what no measurement covers. None when no stage was measured.
fn stages(measured: &Measured) -> Vec<report::Stage> {
    let (attribution, execution) = (&measured.m.attribution, &measured.m.execution);
    let inside = |(start, end): (f64, f64)| measured.span.is_none_or(|(from, to)| end > from as f64 && start < to as f64);
    // Each row by its start, and the times it covers: a stage met twice covers its first and
    // its last occurrence; those between are counted, not placed.
    let (mut rows, mut covers, mut unplaced) = (vec![], vec![], 0.0);
    let built = execution.on_demand.iter().map(|(slot, legs)| (format!("loading {slot}"), Some(legs)));
    let prepared = [
        ("executor start".to_string(), execution.executor.as_ref()),
        ("construction".to_string(), execution.construction.as_ref()),
    ];
    for (name, legs) in prepared.into_iter().chain(built) {
        if let Some((legs, span)) = legs.and_then(|l| Some((l, l.span()?))).filter(|(_, s)| inside(*s)) {
            covers.push(span);
            let row = report::Stage { name, ms: span.1 - span.0, legs: legs.longest(), ..Default::default() };
            rows.push((span.0, row));
        }
    }
    let mut tracks: Vec<(&String, &Track)> = attribution.stages.iter().collect();
    for (name, track) in &attribution.steps {
        if !attribution.stages.contains_key(name) {
            tracks.push((name, track));
        }
    }
    for (name, track) in tracks {
        let steps = (attribution.steps.get(name))
            .map(|s| report::Steps { count: s.count, each_ms: s.total_ms / s.count.max(1) as f64 });
        let start = track.started_unix_ms as f64;
        let end = track.ended_unix_ms.map_or(start + track.total_ms, |end| end as f64);
        match (track.count, track.first_ms, track.last_ms) {
            (2.., Some(first), Some(last)) => {
                covers.extend([(start, start + first), (end - last, end)]);
                unplaced += track.total_ms - first - last;
            }
            _ => covers.push((start, end)),
        }
        rows.push((start, report::Stage { name: name.clone(), ms: track.total_ms, steps, ..Default::default() }));
    }
    covers.extend(measured.calls.iter().map(|&(start, end)| (start as f64, end as f64)));
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.name.cmp(&b.1.name)));
    covers.sort_by(|a, b| a.0.total_cmp(&b.0));
    let unaccounted = measured.span.map(|(from, to)| {
        let (from, to) = (from as f64, to as f64);
        let (mut covered, mut reached) = (unplaced, from);
        for (start, end) in covers {
            let (start, end) = (start.max(reached), end.min(to));
            if end > start {
                covered += end - start;
                reached = end;
            }
        }
        to - from - covered
    });
    let mut rows: Vec<report::Stage> = rows.into_iter().map(|(_, row)| row).collect();
    if let Some(ms) = unaccounted.filter(|ms| *ms >= 1.0 && !rows.is_empty()) {
        rows.push(report::Stage { name: "unaccounted".into(), ms, unaccounted: true, ..Default::default() });
    }
    rows
}

fn models(measured: &Measured) -> Vec<report::Model> {
    let model = |m: &Model| report::Model {
        slot: m.slot.clone(),
        model: m.model.clone(),
        release: m.release.clone(),
        manifest: m.manifest.clone(),
        lane: m.lane.clone(),
        precision: m.precision.clone(),
        adapters: (m.adapters.iter())
            .map(|a| report::Adapter { model: a.model.clone(), strength: a.strength, components: a.components.clone() })
            .collect(),
    };
    measured.m.models.iter().map(model).collect()
}

/// Each component's attention and GEMM kernels, as its executor confessed them.
fn components(measured: &Measured) -> Vec<report::Component> {
    let mut components: BTreeMap<&str, report::Component> = BTreeMap::new();
    for o in &measured.m.observations {
        let fields = &o.fields;
        let row = components.entry(&fields.component).or_insert_with(|| report::Component {
            component: fields.component.clone(),
            ..Default::default()
        });
        match o.name.as_str() {
            "attention.selected" => row.attention.push(o.value()),
            "gemm.selected" => row.gemm.push(report::Gemm { kernel: o.value(), format: fields.format.clone(), fallback: None }),
            "gemm.fallback" => {
                let kernel = o.value();
                let served = [&fields.format, &fields.served].into_iter().find(|s| !s.is_empty() && **s != kernel);
                row.gemm.push(report::Gemm {
                    kernel,
                    format: fields.format.clone(),
                    fallback: Some(report::Fallback {
                        served: served.cloned().unwrap_or_default(),
                        wanted: fields.wanted.clone(),
                        reason: fields.reason.clone(),
                    }),
                });
            }
            _ => {}
        }
    }
    components.into_values().filter(|c| !c.attention.is_empty() || !c.gemm.is_empty()).collect()
}

fn kernels(measured: &Measured) -> Vec<report::Kernel> {
    let mut rows = vec![];
    for gpu in &measured.m.execution.gpus {
        let at = gpu.gpu.filter(|n| *n >= 0).map(|n| n as u32);
        for kernel in &gpu.attention.kernels {
            rows.push(report::Kernel {
                gpu: at,
                arch: gpu.arch.clone(),
                kernel: kernel.kernel.clone(),
                state: kernel.state.clone(),
                served: kernel.served,
                progress: kernel.progress,
                compile_ms: kernel.compile_ms,
                detail: kernel.detail.clone(),
            });
        }
        // A package's Triton sets: their state is where they came from.
        for set in &gpu.kernels {
            rows.push(report::Kernel {
                gpu: at,
                arch: gpu.arch.clone(),
                kernel: set.kernel.clone(),
                state: set.source.clone(),
                compile_ms: set.compile_ms,
                ..report::Kernel::default()
            });
        }
    }
    rows
}

fn memory(measured: &Measured) -> Vec<report::Memory> {
    let row = |d: &DriverMemory| Some(report::Memory { gpu: d.gpu, peak: d.peak_bytes.filter(|bytes| *bytes > 0)? });
    measured.m.memory.driver.iter().filter_map(row).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// cl-1696: as a machine of 0.30.0 measured a picture by MiniMax-H3 on its GPU.
    #[test]
    fn a_run_says_its_models_names_and_the_most_memory_in_use() {
        let from_machine = serde_json::json!({
            "attribution": null,
            "execution": {"degree": 1, "gpus": [{"gpu": 0, "arch": "sm_120", "attention": {"requested": "", "kernels": []}}]},
            "observations": [],
            "memory": {"peak_allocated_bytes": 22_874_947_584_u64, "driver": [{"gpu": 0, "before_bytes": 297_009_152, "peak_bytes": 22_874_947_584_u64, "busy_ms": 14_600}]},
            "models": [{"slot": "model", "repository": "minimaxai/minimax-h3-image", "release": "0.1.1", "lane": "int8", "manifest": "sha256:4d2f", "precision": "int8"}],
        });
        let measured = measured(Some((&from_machine, Some((1_798_241_704_217, 1_798_241_719_059)))), &[]);
        let [own] = measured.as_slice() else { panic!("{} measured", measured.len()) };
        assert_eq!(models(own).iter().map(|m| (m.model.as_str(), m.release.as_str())).collect::<Vec<_>>(), [("minimaxai/minimax-h3-image", "0.1.1")]);
        assert_eq!(memory(own), [report::Memory { gpu: 0, peak: 22_874_947_584 }]);
        assert_eq!(stages(own), [], "nothing measured a stage");
    }
}
