//! The one contract printer: the usage line a refusal's remedy names, `--describe`, and a
//! package's function list. No other module renders a request schema.
use std::fmt::Write as _;

use serde_json::Value;

use crate::interface::{Callable, Constraints, Field, GoesOn, Interface, Struct, Type, Wire};

/// One concrete invocation: required terms bare, optional ones bracketed. A conversion reads its
/// input model and the repository it writes first.
pub fn usage_line(target: &str, callable: &Callable) -> String {
    let mut line = format!("cozy run {target}");
    if callable.is_conversion() {
        let source = &callable.models[0].param;
        let _ = write!(line, " <{source}> [<org/model>]");
        for slot in &callable.models[1..] {
            let _ = write!(line, " model.{}=<ref>", slot.param);
        }
    }
    for field in &callable.request.fields {
        line.push(' ');
        line.push_str(&term(callable, field));
    }
    line
}

fn term(callable: &Callable, field: &Field) -> String {
    if callable.is_assets(&field.name) {
        return if field.constraints.min_length.unwrap_or(0) > 0 {
            "--file <file> [--file <file>]...".into()
        } else {
            "[--file <file>]...".into()
        };
    }
    let term = match &field.ty {
        Type::Asset(_) => format!("--file {}=<file>", field.name),
        Type::Str
        | Type::Int
        | Type::Float
        | Type::Bool
        | Type::Null
        | Type::Literal(_)
        | Type::Union { .. }
        | Type::Tree => {
            format!("{}=<{}>", field.name, phrase(&field.ty))
        }
        _ => format!("{}:=<json>", field.name),
    };
    if field.wire == Wire::Required {
        term
    } else {
        format!("[{term}]")
    }
}

/// A type in one compact phrase: `int`, `1:1|16:9`, `int|null`, `list[image-file]`.
pub fn phrase(ty: &Type) -> String {
    match ty {
        Type::Str => "str".into(),
        Type::Int => "int".into(),
        Type::Float => "float".into(),
        Type::Bool => "bool".into(),
        Type::Null => "null".into(),
        Type::Literal(members) => members
            .iter()
            .map(|m| m.as_str().map_or_else(|| m.to_string(), str::to_owned))
            .collect::<Vec<_>>()
            .join("|"),
        Type::Union { branches, .. } => branches.iter().map(phrase).collect::<Vec<_>>().join("|"),
        Type::List(item) => format!("list[{}]", phrase(item)),
        Type::Map(item) => format!("map[{}]", phrase(item)),
        Type::Struct(_) => "object".into(),
        Type::Asset(kind) => format!("{kind}-file"),
        Type::Prompt(_) => "prompt".into(),
        Type::Media { kind, .. } => kind.clone(),
        Type::Pickup(_) => "pickup".into(),
        Type::Shape => "aspect-ratio".into(),
        Type::Seed => "seed".into(),
        Type::Tree => "tree-ref".into(),
        Type::Model => "model".into(),
        Type::Json | Type::Unknown => "json".into(),
    }
}

/// A field as people read it: name, type and bounds.
pub fn signature(field: &Field) -> String {
    let mut out = format!("{}: ", field.name);
    match &field.ty {
        Type::Asset(kind) if !field.asset_bound.media_types.is_empty() => {
            let _ = write!(
                out,
                "{kind} file ({})",
                field.asset_bound.media_types.join(", ")
            );
        }
        Type::Asset(kind) => {
            let _ = write!(out, "{kind} file");
        }
        ty => out.push_str(&phrase(ty)),
    }
    if let Some(bounds) = bounds(&field.constraints) {
        let _ = write!(out, " ({bounds})");
    }
    out
}

fn bounds(c: &Constraints) -> Option<String> {
    let mut parts = Vec::new();
    for (bound, says) in [(c.gt, ">"), (c.ge, ">="), (c.lt, "<"), (c.le, "<=")] {
        if let Some(bound) = bound {
            parts.push(format!("{says}{bound}"));
        }
    }
    if let Some(min) = c.min_length {
        parts.push(format!("min length {min}"));
    }
    if let Some(max) = c.max_length {
        parts.push(format!("max length {max}"));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// `--describe`: where it runs, request, model slots with their defaults, output, and the
/// usage line.
pub fn contract(target: &str, interface: &Interface, callable: &Callable) -> String {
    let mut out = target.to_owned();
    if callable.accelerator == Some(false) {
        out.push_str(match interface.composes(callable) {
            true => "\n  runs on: CPU; its calls run on GPUs",
            false => "\n  runs on: CPU",
        });
    }
    out.push('\n');
    if callable.request.fields.is_empty() {
        out.push_str("  request: none\n");
    } else {
        out.push_str("  request:\n");
        fields(
            &mut out,
            callable,
            &callable.request.fields,
            "    ",
            "request",
            true,
        );
    }
    if !callable.models.is_empty() {
        out.push_str("  models:\n");
        for slot in &callable.models {
            let _ = write!(out, "    {}: {}", slot.param, slot.class);
            if slot.weights {
                out.push_str(" weights");
            }
            let mut notes = Vec::new();
            if let Some(default) = &slot.default {
                notes.push(format!("default {default}"));
            }
            if let Some(lane) = &slot.lane {
                notes.push(format!("lane {lane}"));
            }
            if let Some(phase) = &slot.phase {
                notes.push(phase.clone());
            }
            if !notes.is_empty() {
                let _ = write!(out, " ({})", notes.join("; "));
            }
            out.push('\n');
        }
    }
    let mut called: Vec<(&str, &str, Vec<&str>)> = Vec::new();
    for slot in interface.call_slots(callable) {
        let callee = slot.path.split(".models.").next().unwrap_or_default();
        match called.iter_mut().find(|(param, class, _)| *param == slot.param && *class == slot.class) {
            Some((_, _, callees)) => callees.push(callee),
            None => called.push((&slot.param, &slot.class, vec![callee])),
        }
    }
    if !called.is_empty() {
        out.push_str("  models, through the calls it makes (model.<slot>=, --lora <slot>=):\n");
        for (param, class, callees) in called {
            let _ = writeln!(out, "    {param}: {class} ({})", callees.join(", "));
        }
    }
    if !callable.weights_outputs.is_empty() {
        let written: Vec<&str> = callable
            .weights_outputs
            .iter()
            .map(|w| w.output_id.as_str())
            .collect();
        let _ = writeln!(out, "  writes weights: {}", written.join(", "));
    }
    if callable.result.input.as_deref() == Some("model") {
        out.push_str("  output: a model\n");
    } else if !callable.result.fields.is_empty() {
        out.push_str("  output:\n");
        fields(
            &mut out,
            callable,
            &callable.result.fields,
            "    ",
            "result",
            false,
        );
    }
    let _ = writeln!(out, "\nusage: {}", usage_line(target, callable));
    out
}

fn fields(
    out: &mut String,
    callable: &Callable,
    fields: &[Field],
    indent: &str,
    path: &str,
    request: bool,
) {
    for field in fields {
        let _ = write!(out, "{indent}{}", signature(field));
        if let Some(longest) = callable.goes_on.as_ref().filter(|on| request && on.length == field.name).and_then(GoesOn::longest) {
            let _ = write!(out, " (in one go; up to {longest} in several)");
        }
        let defaults = &callable.invocable.defaults;
        let default = defaults
            .get(&format!("{path}/{}", field.name))
            .or(field.default.as_ref());
        match default {
            Some(value) => {
                let _ = write!(out, " (default = {})", spell(value));
            }
            None if request
                && callable.is_assets(&field.name)
                && field.constraints.min_length.unwrap_or(0) == 0 =>
            {
                out.push_str(" (default = [])");
            }
            None if field.wire == Wire::Optional => out.push_str(" (optional)"),
            None if field.wire == Wire::Omissible => out.push_str(" (optional; model default)"),
            None => {}
        }
        if let Some(when) = field.when().filter(|when| !when.for_rewriter) {
            let toggle = fields.iter().any(|peer| peer.name == when.field && *peer.ty.plain() == Type::Bool);
            let _ = write!(out, " ({})", when.words(toggle));
        }
        out.push('\n');
        if request
            && indent.len() < 12
            && let Type::Prompt(spec) = field.ty.plain()
        {
            let kinds = spec.kinds();
            let kind_hint = if kinds.is_empty() {
                "image|video|audio|text".to_owned()
            } else {
                kinds.join("|")
            };
            let bounds_hint = match (spec.min.filter(|&m| m > 0), spec.max) {
                (Some(min), Some(max)) => format!(" (min {min}, max {max})"),
                (Some(min), None) => format!(" (min {min})"),
                (None, Some(max)) => format!(" (max {max})"),
                (None, None) => String::new(),
            };
            let _ = writeln!(out, "{indent}  text: str");
            let _ = writeln!(
                out,
                "{indent}  references: list[{{key: str, type: {kind_hint}, file: <name|sha256:...>, role: reference|edit}}]{bounds_hint}"
            );
        }
        if let Some(nested) = members(&field.ty)
            && field.constraints.max_length != Some(0)
            && indent.len() < 12
        {
            self::fields(
                out,
                callable,
                &nested.fields,
                &format!("{indent}  "),
                &format!("{path}/{}", field.name),
                request,
            );
        }
    }
}

/// The struct whose members a field is filled with: its own, its list items', or an optional one's.
fn members(ty: &Type) -> Option<&Struct> {
    match ty {
        Type::Struct(nested) => Some(nested),
        Type::List(item) => members(item),
        Type::Union { branches, .. } if branches.len() == 2 && branches.contains(&Type::Null) => {
            branches.iter().find(|b| **b != Type::Null).and_then(members)
        }
        _ => None,
    }
}

fn spell(value: &Value) -> String {
    value.to_string()
}
