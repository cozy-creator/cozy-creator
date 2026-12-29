//! What a request costs (cl-1286; Paul, 11-18: "all we need is something so that calcifer or the planner more generally can be like
//! 'how long will X workload take with model Y on GPU G' and it can get that from a formula, with the formula hand-built per package
//! based on measured times we store in the same benchmark"). A function says it in its interface, beside its `needs`: `estimate` holds
//! its size variables (`size`: a name to a CEL expression over `request`, a number) and any of `OUTPUTS` (a CEL expression over
//! `request`, `size` and `machine`, a number). The expressions call three helpers, and nothing else of their own:
//! - `measured(machine)`, `measured(machine, "function")`: the function's own benchmark row for this machine (another function of its
//!   package, named), the one the platform's own estimate reads (`References::estimate`): `warm_ms`, `cold_ms`, `peak_device_bytes`,
//!   `peak_host_bytes`, `budget_bytes`, `request` (its size), `gpu`, `lane` and `scale` (`row`). No value where nothing measured
//!   relates to the machine; `measured(machine, "function", {…})`, that map instead: a placeholder until a row of it exists.
//! - `pow(x, y)`: x to the power y.
//! - `sum(list)`: its numbers added; `min(x, y, …)`, `max(x, y, …)`: the least and the greatest.
//! - `words(text)`: how many words it has, as whitespace parts them (a prompt's length: Qwen Image 2's rewrite grows with it).
//! - `megapixels(file)`: a picture's (`Pictures`), for a size that is its picture's. No value for a file nobody measured.
//!
//! One evaluation of a request on a machine gives its size and its outputs. A function that declares no `ms` is timed by the platform's
//! own default from the same row (`References::estimate`); one that declares no `size` is sized by `JobSize::of`'s guess. On a machine
//! with no GPU a formula's time counts only where it read a CPU row: one that reads none is no time there.

use std::collections::HashMap;

use api::{
    estimate::{Pick, References, Runs},
    interface::Struct,
    machine::{Basis, JobSize},
};
use serde::Deserialize as _;
use serde_json::{json, Map, Value};

use crate::{
    compiled,
    expr::{Budget, Context, Program, Value as ExprValue},
    first_line, named, value,
};

/// What an `estimate` may say of a request beside its size.
pub const OUTPUTS: [&str; 4] = ["ms", "cold_ms", "peak_device_bytes", "peak_host_bytes"];
/// Each picture a request reads, its megapixels by its digest (`sha256:<hex>`), as whoever holds the files measured them.
pub type Pictures = HashMap<String, f64>;
const UNMEASURED: &str = "nobody measured that picture";

/// The `Pictures` of `request`, by the width and height that `measured` says of a file.
pub fn pictures(request: &Value, measured: &dyn Fn(&str) -> Option<(u64, u64)>) -> Pictures {
    match request {
        Value::Object(fields) => fields.values().flat_map(|value| pictures(value, measured)).collect(),
        Value::Array(items) => items.iter().flat_map(|value| pictures(value, measured)).collect(),
        Value::String(file) if file.starts_with("sha256:") => {
            measured(file).filter(|(width, height)| width * height > 0).map(|(width, height)| (file.clone(), (width * height) as f64 / 1e6)).into_iter().collect()
        }
        _ => Pictures::new(),
    }
}

/// The helper that reads a function's benchmark rows. The others: `pow`, `sum`, `min`, `max`, `words`, `megapixels` (`context`).
pub(crate) const MEASURED: &str = "measured";

/// A function's `estimate` as its interface declares it: its size variables and its outputs, by name, each one CEL expression.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Declared {
    pub size: Vec<(String, String)>,
    pub outputs: Vec<(String, String)>,
}

impl Declared {
    pub fn of(entry: &Value) -> Self {
        Self::parse(&entry["estimate"])
    }

    /// An `estimate` declaration as written: `{"size": {name: expression}, output: expression}`.
    pub fn parse(estimate: &Value) -> Self {
        let pairs = |held: &Value| -> Vec<(String, String)> {
            (held.as_object().into_iter().flatten()).filter_map(|(name, expression)| Some((name.clone(), expression.as_str()?.to_owned()))).collect()
        };
        let outputs = pairs(estimate).into_iter().filter(|(name, _)| OUTPUTS.contains(&name.as_str())).collect();
        Declared { size: pairs(&estimate["size"]), outputs }
    }
}

/// The machine an estimate reads (`machine`): a live one's, or a card the Hub sells, with no machine behind it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Card {
    /// Its GPU as its driver or the Hub names it (`NVIDIA GeForce RTX 4090`); empty: it has none, and runs on its CPU.
    pub gpu: String,
    pub gpus: u32,
    /// One GPU's memory; with no GPU, the host's.
    pub memory_bytes: u64,
    /// What its call runs there (`api::estimate::Runs`): its main slot's lane (`int8-convrot`; empty: unknown), and its model where
    /// that was picked over the slot's default.
    pub lane: String,
    pub model: String,
    pub picked: bool,
    /// Its processor as its OS names it, its physical cores and its threads.
    pub cpu: String,
    pub cores: u32,
    pub threads: u32,
}

impl Card {
    pub fn runs(&self) -> Runs<'_> {
        Runs { lane: &self.lane, model: &self.model, picked: self.picked }
    }

    fn value(&self) -> Value {
        json!({"gpu": self.gpu, "gpus": f64::from(self.gpus), "memory_bytes": self.memory_bytes as f64, "lane": self.lane,
            "cpu": self.cpu, "cores": f64::from(self.cores), "threads": f64::from(self.threads)})
    }
}

/// The fields `machine` holds, for the checker.
pub(crate) const MACHINE: [&str; 7] = ["gpu", "gpus", "memory_bytes", "lane", "cpu", "cores", "threads"];
/// The fields `measured(…)` gives, for the checker.
pub(crate) const ROW: [&str; 9] = ["warm_ms", "cold_ms", "peak_device_bytes", "peak_host_bytes", "budget_bytes", "request", "gpu", "lane", "scale"];

/// What a request costs on a card: its time and its peaks where known, and what they stand on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Estimated {
    pub ms: Option<f64>,
    pub cold_ms: Option<f64>,
    pub peak_device_bytes: Option<f64>,
    pub peak_host_bytes: Option<f64>,
    /// As `References::estimate`'s row: `Reference`, the card's own (a CPU row with no GPU); `Scaled`, another card's; `None`: no row
    /// relates to the card. A formula that reads none stands on its author (`Reference`), on a machine with a GPU only.
    pub basis: Basis,
    /// Its time is the function's own formula's, not the platform's default: false where it declares none, or where its formula gives
    /// none on this card (`unanswered` says why).
    pub declared: bool,
    /// Each declared output that gave no value, and why.
    pub unanswered: Vec<(String, String)>,
}

/// Pre-checked, pre-compiled `estimate` programs for one admitted entrypoint (cl-1364).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct AdmittedEstimate {
    pub(crate) declared: Declared,
    pub(crate) size: Vec<(String, Program)>,
    pub(crate) outputs: Vec<(String, Program)>,
    pub(crate) faults: Vec<String>,
}

impl AdmittedEstimate {
    pub(crate) fn compile(declared: Declared, request: &Struct) -> Self {
        let faults = crate::declared_faults(&declared, request);
        if !faults.is_empty() {
            return Self {
                declared: Declared::default(),
                size: Vec::new(),
                outputs: Vec::new(),
                faults,
            };
        }
        let mut size = Vec::with_capacity(declared.size.len());
        for (name, expr) in &declared.size {
            if let Ok(program) = compiled(expr) {
                size.push((name.clone(), program));
            }
        }
        let mut outputs = Vec::with_capacity(declared.outputs.len());
        for (name, expr) in &declared.outputs {
            if let Ok(program) = compiled(expr) {
                outputs.push((name.clone(), program));
            }
        }
        Self { declared, size, outputs, faults }
    }

    fn output(&self, name: &str) -> Option<&Program> {
        self.outputs.iter().find(|(held, _)| held == name).map(|(_, program)| program)
    }
}

/// One request as its function's estimate reads it (cl-1286): filled at its defaults, sized, and what its function declares of its
/// cost; what it costs on a machine is `Cost::on`. Built from an admitted manifest (`Admitted::cost`), an interface's entry (`Cost::of`)
/// or a parsed callable's request and `estimate` (`Cost::declared`), one path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cost {
    /// Its size: its function's declared variables, else `JobSize::of`'s guess.
    pub size: JobSize,
    /// Each declared size variable that gave no number for it, and why: left out of `size`.
    pub size_unanswered: Vec<(String, String)>,
    /// Its function's estimate where it can't be read against its request, in words: it is then as one that declares none (today's
    /// guessed size and time). Refused where a package is read (`estimate_faults`); a run of one read before only says so.
    pub faults: Vec<String>,
    request: Value,
    admitted: AdmittedEstimate,
}

impl Cost {
    /// The request `sent` to the function `entry` of an interface.
    pub fn of(entry: &Value, sent: &Value, pictures: &Pictures) -> Self {
        match Struct::deserialize(&entry["request"]) {
            Ok(request) => Self::declared(&request, &entry["estimate"], sent, pictures),
            Err(error) => {
                let declared = Declared::parse(&entry["estimate"]);
                let why = format!("its request can't be read: {error}");
                let size_unanswered = declared.size.iter().map(|(name, _)| (name.clone(), why.clone())).collect();
                Cost {
                    size: JobSize::of(sent),
                    size_unanswered,
                    faults: vec![],
                    request: sent.clone(),
                    admitted: AdmittedEstimate::default(),
                }
            }
        }
    }

    /// The request `sent` to a function whose request is `request` and whose `estimate` is `estimate` (null: none declared).
    pub fn declared(request: &Struct, estimate: &Value, sent: &Value, pictures: &Pictures) -> Self {
        let admitted = AdmittedEstimate::compile(Declared::parse(estimate), request);
        Self::from_admitted(request, &admitted, sent, pictures)
    }

    pub(crate) fn fallback(sent: &Value, size_unanswered: Vec<(String, String)>) -> Self {
        Cost {
            size: JobSize::of(sent),
            size_unanswered,
            faults: vec![],
            request: sent.clone(),
            admitted: AdmittedEstimate::default(),
        }
    }

    pub(crate) fn from_admitted(request: &Struct, admitted: &AdmittedEstimate, sent: &Value, pictures: &Pictures) -> Self {
        let request_val = Value::Object(crate::fields(&request.fields, sent.as_object().unwrap_or(&Map::new())));
        let (mut size, mut size_unanswered) = (JobSize::default(), vec![]);
        match admitted.size.is_empty() {
            true => size = JobSize::of(sent),
            false => size.declared = admitted.output("ms").is_none(),
        }
        let mut context = context(&request_val, None, HashMap::new());
        let pictures = pictures.clone();
        context.add_fn("megapixels", move |args, budget: &mut Budget| {
            budget.step(1)?;
            match args.first() {
                Some(ExprValue::String(file)) => pictures.get(file.as_ref()).map(|n| ExprValue::Float(*n)).ok_or_else(|| UNMEASURED.into()),
                _ => Err("megapixels(file) takes a request's file".into()),
            }
        });
        for (name, program) in &admitted.size {
            match number_program(program, &context) {
                Ok(n) if n >= 0.0 => {
                    size.values.insert(name.clone(), n);
                }
                Ok(n) => size_unanswered.push((name.clone(), format!("it gives {n}, below 0"))),
                Err(why) => size_unanswered.push((name.clone(), why)),
            }
        }
        Cost {
            size,
            size_unanswered,
            faults: admitted.faults.clone(),
            request: request_val,
            admitted: admitted.clone(),
        }
    }

    /// Its formula's time on `card` at each of `sizes` but its own, once each (cl-1286): what a past run of it at that size is scaled
    /// from to its own (`api::estimate::Shape`). None where it declares no `ms`, or that gives none there.
    pub fn formula_at<'s>(&self, function: &str, card: &Card, references: &References, sizes: impl IntoIterator<Item = &'s JobSize>) -> Vec<(JobSize, f64)> {
        let mut at: Vec<(JobSize, f64)> = vec![];
        for size in sizes.into_iter().filter(|_| self.timed()) {
            if size.values == self.size.values || at.iter().any(|(had, _)| had.values == size.values) {
                continue;
            }
            let there = Cost { size: size.clone(), ..self.clone() }.on(function, card, references);
            at.extend(there.ms.filter(|_| there.declared).map(|ms| (size.clone(), ms)));
        }
        at
    }

    /// A variable waits for the size of a picture that `Pictures` didn't have.
    pub fn unmeasured(&self) -> bool {
        self.size_unanswered.iter().any(|(_, why)| why.contains(UNMEASURED))
    }

    /// Its function declares its own size variables.
    pub fn sized(&self) -> bool {
        !self.admitted.size.is_empty()
    }

    /// Its function declares its own time.
    pub fn timed(&self) -> bool {
        self.admitted.output("ms").is_some()
    }

    /// What it costs on `card`, its function (`[org/]package/function`, as `References` keys it) timed by its rows in `references`: its
    /// declared outputs; where it declares no `ms`, or its `ms` gives none here, the platform's default (`References::estimate`), a
    /// warm call's; and its row's peaks and first call where it declares none.
    pub fn on(&self, function: &str, card: &Card, references: &References) -> Estimated {
        on(&self.admitted, function, &self.request, &self.size, card, references)
    }
}

fn on(admitted: &AdmittedEstimate, function: &str, request: &Value, size: &JobSize, card: &Card, references: &References) -> Estimated {
    let pick = |function: &str| references.estimate(function, &card.gpu, card.memory_bytes, size, card.runs(), true);
    let own = pick(function);
    let mut rows = HashMap::from([(String::new(), own)]);
    let package = function.rsplit_once('/').map_or("", |(package, _)| package);
    for (_, program) in &admitted.outputs {
        for other in crate::measured_names_in_expr(program.expr()).into_iter().filter(|other| !other.is_empty()) {
            let key = format!("{package}/{other}");
            rows.entry(other).or_insert_with(|| pick(&key));
        }
    }
    // A formula's time stands on the least sure of the rows it reads: a card's own, else scaled; one that reads none, on its author.
    let read = admitted.output("ms").map(|program| crate::measured_names_in_expr(program.expr())).unwrap_or_default();
    // A row a formula reads with a placeholder may be absent: it then stands on the rows it does read. One read without a placeholder
    // and absent gives no time at all (below).
    let present: Vec<Basis> = read.iter().filter_map(|name| rows.get(name).copied().flatten().map(|pick| pick.basis)).collect();
    let basis = match (read.is_empty(), present.iter().max_by_key(|basis| matches!(basis, Basis::Scaled))) {
        (true, _) => Basis::Reference,
        (false, Some(basis)) => *basis,
        (false, None) => Basis::None,
    };
    let context = context(request, Some((size, card)), rows.iter().map(|(name, pick)| (name.clone(), pick.as_ref().map(row))).collect());
    let mut estimated = Estimated { basis, declared: admitted.output("ms").is_some(), ..Estimated::default() };
    for name in OUTPUTS {
        let Some(program) = admitted.output(name) else { continue };
        match number_program(program, &context) {
            Ok(n) if n >= 0.0 => *slot(&mut estimated, name) = Some(n),
            Ok(n) => estimated.unanswered.push((name.to_owned(), format!("it gives {n}, below 0"))),
            Err(why) => estimated.unanswered.push((name.to_owned(), why)),
        }
    }
    // No GPU: only a CPU row says it runs without one (cl-1279's `no_gpu`), so a time that read none is no time there.
    if estimated.declared && card.gpu.is_empty() && present.is_empty() && estimated.ms.is_some() {
        estimated.ms = None;
        estimated.unanswered.push(("ms".to_owned(), "this machine has no GPU, and it reads no CPU row".to_owned()));
    }
    // A formula that gives no time here leaves it to the platform's default, as the quote does.
    estimated.declared &= estimated.ms.is_some();
    if !estimated.declared {
        estimated.ms = own.map(|pick| pick.ms);
        estimated.basis = own.map_or(Basis::None, |pick| pick.basis);
    }
    if let Some(pick) = own.filter(|_| estimated.ms.is_some()) {
        let cold = pick.row.cold_ms.map(|cold| cold as f64 / pick.row.warm_ms.max(1) as f64);
        estimated.cold_ms = estimated.cold_ms.or(estimated.ms.zip(cold).map(|(ms, cold)| ms * cold.max(1.0)));
        estimated.peak_device_bytes = estimated.peak_device_bytes.or(pick.row.peak_device_bytes.map(|b| b as f64));
        estimated.peak_host_bytes = estimated.peak_host_bytes.or(pick.row.peak_host_bytes.map(|b| b as f64));
    }
    if estimated.ms.is_none() {
        estimated.basis = Basis::None;
    }
    estimated
}

fn slot<'e>(estimated: &'e mut Estimated, name: &str) -> &'e mut Option<f64> {
    match name {
        "ms" => &mut estimated.ms,
        "cold_ms" => &mut estimated.cold_ms,
        "peak_device_bytes" => &mut estimated.peak_device_bytes,
        _ => &mut estimated.peak_host_bytes,
    }
}

/// `pick`'s row as `measured(…)` gives it: its times times its `scale`, how much longer this card takes than the row's.
fn row(pick: &Pick) -> Value {
    let (row, scale) = (pick.row, pick.scale);
    let mut held = Map::new();
    held.insert("warm_ms".into(), json!(row.warm_ms as f64 * scale));
    let mut put = |name: &str, n: Option<f64>| {
        if let Some(n) = n {
            held.insert(name.into(), json!(n));
        }
    };
    put("cold_ms", row.cold_ms.map(|ms| ms as f64 * scale));
    put("peak_device_bytes", row.peak_device_bytes.map(|b| b as f64));
    put("peak_host_bytes", row.peak_host_bytes.map(|b| b as f64));
    put("budget_bytes", row.budget_bytes.map(|b| b as f64));
    put("scale", Some(scale));
    held.insert("request".into(), json!(row.request.values));
    held.insert("gpu".into(), json!(row.gpu));
    held.insert("lane".into(), json!(row.lane));
    Value::Object(held)
}

/// An estimate's context: `request`; with a machine, `size`, `machine` and `measured`'s rows by function (`""`: its own; none: nothing
/// measured relates to it).
fn context(request: &Value, machine: Option<(&JobSize, &Card)>, rows: HashMap<String, Option<Value>>) -> Context {
    let mut context = Context::default();
    context.add_var(crate::REQUEST, value(request));
    if let Some((size, card)) = machine {
        context.add_var("size", value(&json!(size.values)));
        context.add_var("machine", value(&card.value()));
    }
    context.add_fn("pow", |args, budget: &mut Budget| {
        budget.step(1)?;
        match (args.first().and_then(real), args.get(1).and_then(real)) {
            (Some(x), Some(y)) => Ok(ExprValue::Float(x.powf(y))),
            _ => Err("pow(x, y) takes two numbers".into()),
        }
    });
    for (name, pick) in [("min", f64::min as fn(f64, f64) -> f64), ("max", f64::max)] {
        context.add_fn(name, move |args, budget: &mut Budget| {
            budget.step(args.len().max(1))?;
            let numbers: Option<Vec<f64>> = args.iter().map(real).collect();
            match numbers.and_then(|numbers| numbers.into_iter().reduce(pick)) {
                Some(n) => Ok(ExprValue::Float(n)),
                None => Err(format!("{name}(x, y, …) takes numbers")),
            }
        });
    }
    context.add_fn("sum", |args, budget: &mut Budget| {
        let Some(ExprValue::List(items)) = args.first() else {
            return Err("sum(list) adds a list".into());
        };
        let mut total = 0.0f64;
        for item in items.iter() {
            budget.step(1)?;
            let Some(n) = real(item) else {
                return Err("sum(list) adds numbers".into());
            };
            total += n;
        }
        Ok(ExprValue::Float(total))
    });
    context.add_fn("words", |args, budget: &mut Budget| match args.first() {
        Some(ExprValue::String(text)) => {
            budget.step(1 + text.len() / 64)?;
            let mut count = 0usize;
            for _ in text.split_whitespace() {
                budget.step(1)?;
                count += 1;
            }
            Ok(ExprValue::Float(count as f64))
        }
        _ => Err("words(text) counts a text's words".into()),
    });
    context.add_fn("measured", move |args, budget: &mut Budget| {
        budget.step(1)?;
        let function = match args.get(1) {
            Some(ExprValue::String(name)) => name.as_ref().to_owned(),
            _ => String::new(),
        };
        match (rows.get(&function), args.get(2)) {
            (Some(Some(row)), _) => {
                budget.alloc(256)?;
                Ok(value(row))
            }
            (_, Some(placeholder @ ExprValue::Map(_))) => Ok(placeholder.clone()),
            _ => Err("nothing measured relates to this machine".into()),
        }
    });
    context
}

fn real(held: &ExprValue) -> Option<f64> {
    match held {
        ExprValue::Int(n) => Some(*n as f64),
        ExprValue::UInt(n) => Some(*n as f64),
        ExprValue::Float(n) => Some(*n),
        _ => None,
    }
}

/// `program`'s number in `context`; why not, in words.
fn number_program(program: &Program, context: &Context) -> Result<f64, String> {
    match program.eval(context) {
        Ok(held) => match real(&held) {
            Some(n) if n.is_finite() => Ok(n),
            Some(_) => Err("it gives no finite number".into()),
            None => Err(format!("it gives {}, not a number", named(&held))),
        },
        Err(error) => Err(first_line(&error)),
    }
}
