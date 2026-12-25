//! What may come next in an answer that has to fit a JSON schema (`cr-463`).
//!
//! A [`Reading`] follows the answer byte by byte along every way the schema can still be met, so a
//! token is allowed exactly when its bytes leave at least one. Properties may come in any order;
//! without `additionalProperties`, an object that names its properties has only those.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::ptr;
use std::rc::Rc;
use std::sync::LazyLock;

use serde_json::{Map, Number, Value};

/// Between two parts goes one space, or up to two new lines and an indent: left free, a model can
/// fall into writing blanks for ever.
const MAX_LINES: u8 = 2;
const MAX_INDENT: u8 = 32;
/// Decimals that `f64` keeps: a model that has started `0.333` would not stop by itself.
const MAX_DECIMALS: usize = 17;
/// Digits of the longest `i64`.
const MAX_DIGITS: usize = 19;
/// From here on an `f64` has no fraction, and skips whole numbers.
const COARSE: f64 = (1u64 << 53) as f64;
/// Past every number of 64 bits.
const FAR: f64 = (1u128 << 64) as f64;
/// Ways kept at once. `anyOf` inside itself can double them at each level until a later property tells
/// them apart; past this the first ones go on, so an answer still fits but has fewer shapes to choose from.
const MAX_WAYS: usize = 32;
/// Schemas inside each other, `$ref` by `$ref` too.
const MAX_DEPTH: usize = 256;

static ANYTHING: LazyLock<Value> = LazyLock::new(|| Value::Object(Map::new()));

/// Why a schema can't be followed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refused {
    Unsupported(String),
    Invalid(String),
}

#[derive(Debug, Clone)]
pub(crate) struct JsonSchema(Value);

impl JsonSchema {
    pub(crate) fn parse(text: &str) -> Result<Self, Refused> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| Refused::Invalid(format!("invalid JSON schema: {e}")))?;
        let mut met = Vec::new();
        check(&root, &root, "$", 0, &mut met)?;
        if let Some(at) = endless(&root, &met) {
            return Err(Refused::Invalid(format!("an answer that fits would never end at '{at}'")));
        }
        Ok(Self(root))
    }

    /// Before the first byte.
    pub(crate) fn begin(&self) -> Reading<'_> {
        self.begin_at(&self.0)
    }

    /// Before the first byte of a value of `rules`, which are part of this schema.
    pub(crate) fn begin_at<'s>(&'s self, rules: &'s Value) -> Reading<'s> {
        Reading { root: &self.0, ways: vec![Way { stack: vec![Part::Value(rules)], lines: 0, spaces: 0 }] }
    }

    /// The rules of its objects, if one set of them is all it allows.
    pub(crate) fn object(&self) -> Option<&Value> {
        match choices(&self.0, &self.0).as_slice() {
            &[rules] if types(rules).eq(["object"]) && spellings(&self.0, rules).is_none() => Some(rules),
            _ => None,
        }
    }

    /// The strings `rules` allow, beside what else they do.
    pub(crate) fn strings<'s>(&'s self, rules: &'s Value) -> Vec<Strings<'s>> {
        let mut found = Vec::new();
        for rules in choices(&self.0, rules).into_iter().filter(|rules| types(rules).any(|kind| kind == "string")) {
            let limit = |key: &str| rules.get(key).and_then(Value::as_u64);
            match listed_values(&self.0, rules) {
                Some(all) => found.extend(all.into_iter().filter_map(Value::as_str).map(Strings::One)),
                None => found.push(Strings::Any { least: limit("minLength").unwrap_or(0), most: limit("maxLength").unwrap_or(u64::MAX) }),
            }
        }
        found
    }
}

pub(crate) enum Strings<'s> {
    /// Any of `least` to `most` characters.
    Any { least: u64, most: u64 },
    One(&'s str),
}

/// What `text`, a string without its quotes or else JSON, is as the property `name` of an object of `root`. Any schema
/// will do, one that can't be followed too; what doesn't fit it stays the words it is.
pub(crate) fn unquoted(root: &Value, name: &str, text: &str) -> Value {
    let rules = choices(root, root).into_iter().find_map(|rules| {
        let named = rules.get("properties").and_then(|named| named.get(name));
        named.or_else(|| rules.get("additionalProperties").filter(|rules| rules.is_object()))
    });
    let kinds = rules.map(|rules| kinds_of(root, rules)).unwrap_or_default();
    let words = Value::from(text);
    let json = match text.trim() {
        "True" => Some(true.into()),
        "False" => Some(false.into()),
        "None" => Some(Value::Null),
        json => serde_json::from_str::<Value>(json).ok(),
    };
    let whole = |value: &Value| value.as_f64().filter(|n| value.is_f64() && n.fract() == 0.0 && n.abs() < COARSE);
    let json = json.map(|json| match whole(&json) {
        Some(n) if kinds.contains(&"integer") && !kinds.contains(&"number") => (n as i64).into(),
        _ => json,
    });
    let may_be = |value: &Value| kinds.is_empty() || kinds.iter().any(|kind| is_a(value, kind));
    let fit = |value: &&Value| may_be(value) && rules.is_none_or(|rules| fits(root, rules, value));
    let null = json.as_ref().filter(|json| json.is_null());
    let first = if kinds.iter().find(|kind| **kind != "null") == Some(&"string") { null } else { json.as_ref() };
    let best = [first, Some(&words), json.as_ref()].into_iter().flatten().find(fit);
    best.or(first.filter(|value| may_be(value))).unwrap_or(&words).clone()
}

/// The kinds of value `rules` name, in their order; none if they don't say.
fn kinds_of<'s>(root: &'s Value, rules: &'s Value) -> Vec<&'s str> {
    let (mut left, mut met, mut kinds) = (vec![rules], HashSet::new(), Vec::new());
    while let Some(rules) = left.pop() {
        if !met.insert(ptr::from_ref(rules)) {
            continue;
        }
        if rules.get("type").is_some() {
            kinds.extend(types(rules));
        } else if rules.get("properties").is_some() {
            kinds.push("object");
        } else if rules.get("items").is_some() {
            kinds.push("array");
        } else {
            let listed = rules.get("enum").and_then(Value::as_array).into_iter().flatten().chain(rules.get("const"));
            kinds.extend(listed.map(|value| match value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            }));
            let any = ["anyOf", "oneOf", "allOf"].iter().filter_map(|key| rules.get(*key)?.as_array()).flatten();
            let inner: Vec<_> = rules.get("$ref").and_then(|to| referred(root, to)).into_iter().chain(any).collect();
            left.extend(inner.into_iter().rev());
        }
    }
    kinds
}

/// Everything in `schema` is followed by [`Reading`], and some value fits it: any other is refused
/// before the model runs. Leaves each schema it `met`, and where.
fn check<'s>(root: &'s Value, schema: &'s Value, at: &str, depth: usize, met: &mut Vec<(&'s Value, String)>) -> Result<(), Refused> {
    let invalid = |why: &str| Err(Refused::Invalid(format!("{why} at '{at}'")));
    let Some(rules) = schema.as_object() else {
        return invalid("a JSON schema must be an object");
    };
    if depth > MAX_DEPTH {
        return Err(Refused::Unsupported(format!("the JSON schema has more than {MAX_DEPTH} schemas inside each other")));
    }
    met.push((schema, at.into()));
    const NOTES: &[&str] = &[
        "$schema", "$id", "$comment", "$defs", "definitions", "title", "description", "default",
        "examples", "format", "deprecated", "readOnly", "writeOnly",
    ];
    let branch = ["anyOf", "$ref"].into_iter().find(|key| rules.contains_key(*key));
    for (key, rule) in rules {
        if NOTES.contains(&key.as_str()) {
            continue;
        }
        if let Some(branch) = branch.filter(|branch| branch != key) {
            return Err(Refused::Unsupported(format!(
                "unsupported JSON schema keyword '{key}' beside '{branch}' at '{at}'"
            )));
        }
        let is_type = |t: &Value| {
            let known = ["object", "array", "string", "number", "integer", "boolean", "null"];
            t.as_str().is_some_and(|t| known.contains(&t))
        };
        let list = |ok: &dyn Fn(&Value) -> bool| {
            rule.as_array().is_some_and(|all| !all.is_empty() && all.iter().all(ok))
        };
        // Farther than any answer goes, a bound needn't be exact.
        let long = match key.as_str() {
            "enum" | "const" => rounded(rule, f64::INFINITY),
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => rounded(rule, FAR),
            _ => None,
        };
        if let Some(number) = long {
            return Err(Refused::Unsupported(format!(
                "'{key}' at '{at}' has {number:e}, too long to be held exactly: write a whole number of at most 64 bits"
            )));
        }
        let fine = match key.as_str() {
            "type" => is_type(rule) || list(&is_type),
            "enum" => list(&|_| true),
            "const" => true,
            "required" => rule.as_array().is_some_and(|all| all.iter().all(Value::is_string)),
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => rule.is_number(),
            "minItems" | "maxItems" | "minLength" | "maxLength" | "minProperties"
            | "maxProperties" => rule.is_u64(),
            "items" => {
                check(root, rule, &format!("{at}.items"), depth + 1, met)?;
                true
            }
            "additionalProperties" => {
                if !rule.is_boolean() {
                    check(root, rule, &format!("{at}.additionalProperties"), depth + 1, met)?;
                }
                true
            }
            "properties" => {
                let Some(named) = rule.as_object() else {
                    return invalid("'properties' must be an object");
                };
                for (name, rule) in named {
                    check(root, rule, &format!("{at}.properties.{name}"), depth + 1, met)?;
                }
                true
            }
            "anyOf" => {
                for (n, rule) in rule.as_array().into_iter().flatten().enumerate() {
                    check(root, rule, &format!("{at}.{key}[{n}]"), depth + 1, met)?;
                }
                list(&|_| true)
            }
            "$ref" => {
                let Some(target) = referred(root, rule) else {
                    return Err(Refused::Unsupported(format!("'$ref' {rule} at '{at}' isn't in this schema")));
                };
                if !met.iter().any(|(one, _)| ptr::eq(*one, target)) {
                    check(root, target, &format!("{at}.$ref"), depth + 1, met)?;
                }
                true
            }
            _ => {
                return Err(Refused::Unsupported(format!(
                    "unsupported JSON schema keyword '{key}' at '{at}'; refusing before generation"
                )));
            }
        };
        if !fine {
            return invalid(&format!("'{key}' can't be {rule}"));
        }
    }
    if rules.contains_key("enum") || rules.contains_key("const") {
        if spellings(root, schema).is_some_and(|all| all.is_empty()) {
            return invalid("no value of 'enum' or 'const' meets the rules beside it");
        }
        return Ok(());
    }
    let count = |key: &str| rules.get(key).and_then(Value::as_u64);
    for (least, most) in [("minItems", "maxItems"), ("minLength", "maxLength"), ("minProperties", "maxProperties")] {
        if count(least).unwrap_or(0) > count(most).unwrap_or(u64::MAX) {
            return invalid(&format!("'{least}' is over '{most}'"));
        }
    }
    let whole = types(schema).any(|kind| kind == "integer") && types(schema).all(|kind| kind != "number");
    let numbers = Numbers::of(schema, whole);
    if numbers.least > numbers.most {
        let kind = if whole { "whole number of 64 bits" } else { "number of 64 bits and 17 decimals" };
        return invalid(&format!("no {kind} is within the bounds"));
    }
    if missing(schema, &[]) > count("maxProperties").unwrap_or(u64::MAX) {
        return invalid("'required' names more than 'maxProperties'");
    }
    if others(schema).is_none() && (names(schema).count() as u64) < count("minProperties").unwrap_or(0) {
        return invalid("'minProperties' is more than there are properties");
    }
    let closed = rules.get("additionalProperties") == Some(&Value::Bool(false));
    if let Some(name) = required(schema).find(|name| closed && schema["properties"].get(name).is_none()) {
        return invalid(&format!("'{name}' is required, but 'additionalProperties' rules it out"));
    }
    Ok(())
}

/// A number in `value`, nearer than `far`, that isn't surely the one that was written: past 2^53 an
/// `f64` stands for others too.
fn rounded(value: &Value, far: f64) -> Option<f64> {
    let long = |n: &f64| {
        let size = n.abs();
        let digits = format!("{size:e}").bytes().take_while(|&b| b != b'e').filter(u8::is_ascii_digit).count();
        (COARSE..far).contains(&size)
            && (digits > 15 || (size < FAR && (size as u64).to_string() != size.to_string()))
    };
    match value {
        Value::Number(n) if n.is_f64() => n.as_f64().filter(long),
        Value::Array(all) => all.iter().find_map(|one| rounded(one, far)),
        Value::Object(held) => held.values().find_map(|one| rounded(one, far)),
        _ => None,
    }
}

/// Where one of the schemas `met` needs itself inside itself, so that no answer to it could end.
fn endless<'m>(root: &Value, met: &'m [(&Value, String)]) -> Option<&'m str> {
    let mut ends: HashSet<*const Value> = HashSet::from([ptr::from_ref(&*ANYTHING)]);
    loop {
        let before = ends.len();
        for &(rules, _) in met.iter().rev() {
            let done = |rules: &Value| ends.contains(&ptr::from_ref(rules));
            let least = |key: &str| rules.get(key).and_then(Value::as_u64).unwrap_or(0);
            let can_end = if let Some(to) = rules.get("$ref") {
                referred(root, to).is_some_and(done)
            } else if let Some(any) = rules.get("anyOf").and_then(Value::as_array) {
                any.iter().any(done)
            } else {
                let named = |name: &&str| property(rules, name).is_some_and(done);
                rules.get("enum").or(rules.get("const")).is_some()
                    || types(rules).any(|kind| match kind {
                        "object" => {
                            required(rules).all(|name| named(&name))
                                && (others(rules).is_some_and(done)
                                    || names(rules).filter(named).count() as u64 >= least("minProperties"))
                        }
                        "array" => least("minItems") == 0 || done(rules.get("items").unwrap_or(&ANYTHING)),
                        _ => true,
                    })
            };
            if can_end {
                ends.insert(ptr::from_ref(rules));
            }
        }
        if ends.len() == before {
            break;
        }
    }
    met.iter().rev().find(|(rules, _)| !ends.contains(&ptr::from_ref(*rules))).map(|(_, at)| at.as_str())
}

fn referred<'s>(root: &'s Value, to: &Value) -> Option<&'s Value> {
    root.pointer(to.as_str()?.strip_prefix('#')?)
}

/// What `rules` comes to through `$ref` and `anyOf`, each schema once.
fn choices<'s>(root: &'s Value, rules: &'s Value) -> Vec<&'s Value> {
    let (mut left, mut met, mut found) = (vec![rules], Vec::new(), Vec::new());
    while let Some(rules) = left.pop() {
        if met.iter().any(|&one| ptr::eq(one, rules)) {
            continue;
        }
        met.push(rules);
        if let Some(to) = rules.get("$ref") {
            left.extend(referred(root, to));
        } else if let Some(any) = rules.get("anyOf").and_then(Value::as_array) {
            left.extend(any.iter().rev());
        } else {
            found.push(rules);
        }
    }
    found
}

/// The answer so far, along every way it can still go on.
#[derive(Clone)]
pub(crate) struct Reading<'s> {
    root: &'s Value,
    ways: Vec<Way<'s>>,
}

/// The parts that are open, the innermost last. None are when the answer is complete.
#[derive(Clone, PartialEq)]
struct Way<'s> {
    stack: Vec<Part<'s>>,
    /// The new lines and spaces since the last part.
    lines: u8,
    spaces: u8,
}

#[derive(Clone, PartialEq)]
enum Part<'s> {
    /// A value that hasn't begun.
    Value(&'s Value),
    /// One of these, spelled just so.
    Spelled { all: Rc<[String]>, written: Vec<u8> },
    Number { numbers: Numbers, written: String },
    Text { rules: &'s Value, chars: u64, inside: Inside },
    Name { written: Vec<u8>, inside: Inside },
    /// The colon after a name, then a value of these rules.
    Colon(&'s Value),
    Object { rules: &'s Value, seen: Vec<String>, next: Next },
    Array { rules: &'s Value, items: u64, next: Next },
}

#[derive(Clone, Copy, PartialEq)]
enum Next {
    /// Right after the opening bracket.
    First,
    /// After a comma.
    Another,
    CommaOrEnd,
}

impl<'s> Reading<'s> {
    /// With `bytes` added, or `None` if no answer that fits goes on like that.
    pub(crate) fn with(&self, bytes: &[u8]) -> Option<Self> {
        bytes.iter().try_fold(self.clone(), |reading, &byte| reading.then(byte))
    }

    pub(crate) fn then(mut self, byte: u8) -> Option<Self> {
        let now = std::mem::take(&mut self.ways);
        let mut next = Vec::with_capacity(now.len());
        for way in now {
            self.step(way, byte, &mut next);
        }
        self.ways = next;
        (!self.ways.is_empty()).then_some(self)
    }

    /// Whether the answer may end here.
    pub(crate) fn complete(&self) -> bool {
        self.ways.iter().any(|way| match way.stack.as_slice() {
            [] => true,
            [Part::Number { numbers, written }] => numbers.allow(written, true),
            _ => false,
        })
    }

    fn step(&self, mut way: Way<'s>, byte: u8, out: &mut Vec<Way<'s>>) {
        let blank = matches!(byte, b' ' | b'\n' | b'\r' | b'\t');
        let between = !matches!(
            way.stack.last(),
            Some(Part::Spelled { .. } | Part::Number { .. } | Part::Text { .. } | Part::Name { .. })
        );
        if blank && between && !way.stack.is_empty() {
            let fits = if byte == b'\n' {
                way.lines += 1;
                way.spaces == 0 && way.lines <= MAX_LINES
            } else {
                way.spaces += 1;
                way.spaces <= if way.lines == 0 { 1 } else { MAX_INDENT }
            };
            if fits {
                keep(out, way);
            }
            return;
        }
        (way.lines, way.spaces) = (0, 0);
        let Some(part) = way.stack.pop() else {
            return;
        };
        match part {
            Part::Value(rules) => self.open(&way, rules, byte, out),
            Part::Colon(rules) => {
                if byte == b':' {
                    way.stack.push(Part::Value(rules));
                    keep(out, way);
                }
            }
            Part::Spelled { all, mut written } => {
                written.push(byte);
                let (mut done, mut longer) = (false, false);
                for one in all.iter().map(String::as_bytes).filter(|one| one.starts_with(&written)) {
                    done |= one.len() == written.len();
                    longer |= one.len() > written.len();
                }
                if longer {
                    let mut way = way.clone();
                    way.stack.push(Part::Spelled { all, written });
                    keep(out, way);
                }
                if done {
                    keep(out, way);
                }
            }
            Part::Number { numbers, mut written } => {
                if !matches!(byte, b'0'..=b'9' | b'.' | b'e' | b'E') && numbers.allow(&written, true) {
                    return self.step(way, byte, out);
                }
                written.push(char::from(byte));
                if numbers.allow(&written, false) {
                    way.stack.push(Part::Number { numbers, written });
                    keep(out, way);
                }
            }
            Part::Text { rules, chars, inside } => {
                let limit = |key: &str| rules.get(key).and_then(Value::as_u64);
                if inside == Inside::Plain && byte == b'"' {
                    if chars >= limit("minLength").unwrap_or(0) {
                        keep(out, way);
                    }
                    return;
                }
                if chars >= limit("maxLength").unwrap_or(u64::MAX) {
                    return;
                }
                if let Some((inside, whole)) = inside.step(byte) {
                    way.stack.push(Part::Text { rules, chars: chars + u64::from(whole), inside });
                    keep(out, way);
                }
            }
            Part::Name { mut written, inside } => {
                let Some(Part::Object { rules, seen, next }) = way.stack.last_mut() else {
                    return;
                };
                written.push(byte);
                if inside == Inside::Plain && byte == b'"' {
                    let Some(name) = serde_json::from_slice::<String>(&written)
                        .ok()
                        .filter(|name| !seen.contains(name) && room_for(rules, seen, name))
                    else {
                        return;
                    };
                    let Some(value) = property(rules, &name) else {
                        return;
                    };
                    seen.push(name);
                    *next = Next::CommaOrEnd;
                    way.stack.push(Part::Colon(value));
                    return keep(out, way);
                }
                let Some((inside, _)) = inside.step(byte) else {
                    return;
                };
                if may_be_named(rules, seen, &written) {
                    way.stack.push(Part::Name { written, inside });
                    keep(out, way);
                }
            }
            Part::Object { rules, seen, next } => {
                let (part, next) = match (next, byte) {
                    (Next::First | Next::CommaOrEnd, b'}') => {
                        if may_end(rules, &seen) {
                            keep(out, way);
                        }
                        return;
                    }
                    (Next::CommaOrEnd, b',') if may_be_named(rules, &seen, b"\"") => (None, Next::Another),
                    (Next::First | Next::Another, b'"') if may_be_named(rules, &seen, b"\"") => {
                        (Some(Part::Name { written: vec![b'"'], inside: Inside::Plain }), next)
                    }
                    _ => return,
                };
                way.stack.push(Part::Object { rules, seen, next });
                way.stack.extend(part);
                keep(out, way);
            }
            Part::Array { rules, items, next } => {
                let limit = |key: &str| rules.get(key).and_then(Value::as_u64);
                match (next, byte) {
                    (Next::First | Next::CommaOrEnd, b']') => {
                        if items >= limit("minItems").unwrap_or(0) {
                            keep(out, way);
                        }
                    }
                    (Next::CommaOrEnd, b',') => {
                        if items < limit("maxItems").unwrap_or(u64::MAX) {
                            way.stack.push(Part::Array { rules, items, next: Next::Another });
                            keep(out, way);
                        }
                    }
                    (Next::First | Next::Another, _) if items < limit("maxItems").unwrap_or(u64::MAX) => {
                        way.stack.push(Part::Array { rules, items: items + 1, next: Next::CommaOrEnd });
                        self.open(&way, rules.get("items").unwrap_or(&ANYTHING), byte, out);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Begins a value of `rules` with `byte`, once for each kind of value it can be.
    fn open(&self, way: &Way<'s>, rules: &'s Value, byte: u8, out: &mut Vec<Way<'s>>) {
        for rules in choices(self.root, rules) {
            let begin = |part: Part<'s>, out: &mut Vec<Way<'s>>| {
                let mut way = way.clone();
                way.stack.push(part);
                keep(out, way);
            };
            let spell = |all: Vec<String>, out: &mut Vec<Way<'s>>| {
                let mut way = way.clone();
                way.stack.push(Part::Spelled { all: all.into(), written: Vec::new() });
                self.step(way, byte, out);
            };
            if let Some(all) = spellings(self.root, rules) {
                spell(all, out);
                continue;
            }
            for kind in types(rules) {
                match (kind, byte) {
                    ("object", b'{') => begin(Part::Object { rules, seen: Vec::new(), next: Next::First }, out),
                    ("array", b'[') => begin(Part::Array { rules, items: 0, next: Next::First }, out),
                    ("string", b'"') => begin(Part::Text { rules, chars: 0, inside: Inside::Plain }, out),
                    ("boolean", b't' | b'f') => spell(vec!["true".into(), "false".into()], out),
                    ("null", b'n') => spell(vec!["null".into()], out),
                    ("integer" | "number", b'-' | b'0'..=b'9') => {
                        let numbers = Numbers::of(rules, kind == "integer");
                        let written = char::from(byte).to_string();
                        if numbers.allow(&written, false) {
                            begin(Part::Number { numbers, written }, out);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn keep<'s>(out: &mut Vec<Way<'s>>, way: Way<'s>) {
    if out.len() < MAX_WAYS && !out.contains(&way) {
        out.push(way);
    }
}

fn types(rules: &Value) -> impl Iterator<Item = &str> {
    const ALL: [&str; 6] = ["object", "array", "string", "number", "boolean", "null"];
    let (one, all, any) = match rules.get("type") {
        Some(Value::String(one)) => (Some(one.as_str()), None, None),
        Some(Value::Array(all)) => (None, Some(all), None),
        _ => (None, None, Some(ALL)),
    };
    one.into_iter()
        .chain(all.into_iter().flatten().filter_map(Value::as_str))
        .chain(any.into_iter().flatten())
}

fn is_a(value: &Value, kind: &str) -> bool {
    match kind {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        "boolean" => value.is_boolean(),
        _ => value.is_null(),
    }
}

/// The only values `rules` allow, if they list them: those that meet every other rule too.
fn listed_values<'s>(root: &Value, rules: &'s Value) -> Option<Vec<&'s Value>> {
    let listed = rules.get("enum").and_then(Value::as_array);
    let all: &[Value] = match rules.get("const") {
        Some(only) if listed.is_some_and(|all| !all.contains(only)) => &[],
        Some(only) => std::slice::from_ref(only),
        None => listed?.as_slice(),
    };
    Some(all.iter().filter(|value| meets(root, rules, value)).collect())
}

fn spellings(root: &Value, rules: &Value) -> Option<Vec<String>> {
    Some(listed_values(root, rules)?.into_iter().map(Value::to_string).collect())
}

/// Whether `value`, whole, meets every rule.
pub(crate) fn fits(root: &Value, rules: &Value, value: &Value) -> bool {
    choices(root, rules).into_iter().any(|rules| {
        meets(root, rules, value)
            && rules.get("const").is_none_or(|only| only == value)
            && rules.get("enum").and_then(Value::as_array).is_none_or(|all| all.contains(value))
    })
}

/// Whether `value` meets the rules beside a list of values, in `rules` without a `$ref` or `anyOf`.
fn meets(root: &Value, rules: &Value, value: &Value) -> bool {
    let sized = |size: usize, least: &str, most: &str| {
        let limit = |key: &str| rules.get(key).and_then(Value::as_u64);
        (limit(least).unwrap_or(0)..=limit(most).unwrap_or(u64::MAX)).contains(&(size as u64))
    };
    let within = match value {
        Value::Number(n) => {
            let to = |key: &str| rules.get(key).and_then(Value::as_number).map(|bound| compare(n, bound));
            to("minimum").is_none_or(Ordering::is_ge)
                && to("maximum").is_none_or(Ordering::is_le)
                && to("exclusiveMinimum").is_none_or(Ordering::is_gt)
                && to("exclusiveMaximum").is_none_or(Ordering::is_lt)
        }
        Value::String(text) => sized(text.chars().count(), "minLength", "maxLength"),
        Value::Array(all) => {
            sized(all.len(), "minItems", "maxItems")
                && rules.get("items").is_none_or(|rules| all.iter().all(|one| fits(root, rules, one)))
        }
        Value::Object(held) => {
            sized(held.len(), "minProperties", "maxProperties")
                && required(rules).all(|name| held.contains_key(name))
                && held.iter().all(|(name, one)| {
                    match rules.get("properties").and_then(|named| named.get(name)).or(rules.get("additionalProperties")) {
                        Some(Value::Bool(any)) => *any,
                        Some(rules) => fits(root, rules, one),
                        None => true,
                    }
                })
        }
        _ => true,
    };
    within && types(rules).any(|kind| is_a(value, kind))
}

/// Which is greater, without rounding a whole number to an `f64`.
fn compare(a: &Number, b: &Number) -> Ordering {
    let place = |n: &Number| {
        let near = n.as_f64().unwrap_or(0.0);
        n.as_i128().map_or((near.floor() as i128, near - near.floor(), near), |whole| (whole, 0.0, near))
    };
    place(a).partial_cmp(&place(b)).unwrap_or(Ordering::Equal)
}

/// Whether an object with the properties `seen` may have another whose name begins with the bytes `begins`.
pub(crate) fn may_have_another(rules: &Value, seen: &[String], begins: &[u8]) -> bool {
    (others(rules).is_some() && has_room(rules, seen))
        || names(rules).any(|name| name.as_bytes().starts_with(begins) && !seen.iter().any(|s| s == name) && room_for(rules, seen, name))
}

/// The rules of the property `name`, if an object with the properties `seen` may have it.
pub(crate) fn another<'s>(rules: &'s Value, seen: &[String], name: &str) -> Option<&'s Value> {
    property(rules, name).filter(|_| !seen.iter().any(|s| s == name) && room_for(rules, seen, name))
}

/// Whether an object may end with the properties `seen`.
pub(crate) fn may_end(rules: &Value, seen: &[String]) -> bool {
    let least = rules.get("minProperties").and_then(Value::as_u64).unwrap_or(0);
    missing(rules, seen) == 0 && seen.len() as u64 >= least
}

/// Every property the schema names.
pub(crate) fn names(rules: &Value) -> impl Iterator<Item = &str> {
    let named = rules.get("properties").and_then(Value::as_object);
    let unlisted = move |name: &&str| !named.is_some_and(|named| named.contains_key(*name));
    named.into_iter().flat_map(Map::keys).map(String::as_str).chain(required(rules).filter(unlisted))
}

/// Whether another property may come whose name, quoted, begins like `written`.
fn may_be_named(rules: &Value, seen: &[String], written: &[u8]) -> bool {
    (others(rules).is_some() && has_room(rules, seen))
        || names(rules).any(|name| {
            !seen.iter().any(|s| s == name)
                && room_for(rules, seen, name)
                && Value::from(name).to_string().as_bytes().starts_with(written)
        })
}

/// What a property that isn't named may hold, if there may be one.
fn others(rules: &Value) -> Option<&Value> {
    match rules.get("additionalProperties") {
        Some(Value::Bool(false)) => None,
        Some(rule @ Value::Object(_)) => Some(rule),
        None if rules.get("properties").is_some() => None,
        _ => Some(&ANYTHING),
    }
}

pub(crate) fn property<'s>(rules: &'s Value, name: &str) -> Option<&'s Value> {
    let named = rules.get("properties").and_then(|named| named.get(name));
    named.or_else(|| others(rules)).or_else(|| required(rules).any(|r| r == name).then_some(&ANYTHING))
}

fn required(rules: &Value) -> impl Iterator<Item = &str> {
    let all = rules.get("required").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    all.iter().enumerate().filter(|(n, name)| !all[..*n].contains(name)).filter_map(|(_, name)| name.as_str())
}

fn missing(rules: &Value, seen: &[String]) -> u64 {
    required(rules).filter(|name| !seen.iter().any(|s| s == name)).count() as u64
}

/// Whether one more property that isn't required leaves room for those that are.
fn has_room(rules: &Value, seen: &[String]) -> bool {
    let most = rules.get("maxProperties").and_then(Value::as_u64).unwrap_or(u64::MAX);
    seen.len() as u64 + missing(rules, seen) < most
}

fn room_for(rules: &Value, seen: &[String], name: &str) -> bool {
    has_room(rules, seen) || required(rules).any(|r| r == name)
}

/// Where in a string the next byte falls.
#[derive(Clone, Copy, PartialEq)]
enum Inside {
    Plain,
    Escape,
    /// `\u`: the digits so far, how many are to come, and whether it's a pair's second half.
    Hex { value: u16, left: u8, low: bool },
    /// After a pair's first half, which only another `\u` may follow.
    Pair { slash: bool },
    /// A character's further bytes: how many, and the range of the next.
    Utf8 { left: u8, from: u8, to: u8 },
}

impl Inside {
    /// After `byte`, and whether that ends a character. A closing quote is the caller's.
    fn step(self, byte: u8) -> Option<(Self, bool)> {
        let utf8 = |left, from, to| Some((Self::Utf8 { left, from, to }, false));
        match self {
            Self::Plain => match byte {
                b'\\' => Some((Self::Escape, false)),
                b'"' | 0..=0x1f => None,
                0x20..=0x7f => Some((Self::Plain, true)),
                0xc2..=0xdf => utf8(1, 0x80, 0xbf),
                0xe0 => utf8(2, 0xa0, 0xbf),
                0xed => utf8(2, 0x80, 0x9f),
                0xe1..=0xef => utf8(2, 0x80, 0xbf),
                0xf0 => utf8(3, 0x90, 0xbf),
                0xf1..=0xf3 => utf8(3, 0x80, 0xbf),
                0xf4 => utf8(3, 0x80, 0x8f),
                _ => None,
            },
            Self::Utf8 { left, from, to } => match (byte >= from && byte <= to, left) {
                (false, _) => None,
                (true, 1) => Some((Self::Plain, true)),
                (true, _) => utf8(left - 1, 0x80, 0xbf),
            },
            Self::Escape => match byte {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Some((Self::Plain, true)),
                b'u' => Some((Self::Hex { value: 0, left: 4, low: false }, false)),
                _ => None,
            },
            Self::Hex { value, left, low } => {
                let digit = char::from(byte).to_digit(16)?;
                let value = value << 4 | digit as u16;
                match (left, value) {
                    // `dc` to `df` begin a pair's second half, and nothing else.
                    (4, _) if low && value != 0xd => None,
                    (3, _) if low != (0xdc..=0xdf).contains(&value) => None,
                    (2.., _) => Some((Self::Hex { value, left: left - 1, low }, false)),
                    (_, 0xd800..=0xdbff) => Some((Self::Pair { slash: false }, false)),
                    _ => Some((Self::Plain, true)),
                }
            }
            Self::Pair { slash: false } => (byte == b'\\').then_some((Self::Pair { slash: true }, false)),
            Self::Pair { slash: true } => {
                (byte == b'u').then_some((Self::Hex { value: 0, left: 4, low: true }, false))
            }
        }
    }
}

/// The numbers an answer may hold, counted in steps of 1 when whole and of 10^-17 when not, so that
/// none is rounded.
#[derive(Clone, Copy, PartialEq)]
struct Numbers {
    whole: bool,
    bounded: bool,
    least: i128,
    most: i128,
}

impl Numbers {
    fn of(rules: &Value, whole: bool) -> Self {
        let first = |at: &str, past: &str, flip: bool| {
            let bound = |key: &str, past: bool| rules.get(key).map(|bound| first_step(bound, whole, flip, past));
            bound(at, false).max(bound(past, true))
        };
        let least = first("minimum", "exclusiveMinimum", false);
        let most = first("maximum", "exclusiveMaximum", true).map(|step| -step);
        let one = 10i128.pow(places(whole));
        Self {
            whole,
            bounded: least.or(most).is_some(),
            least: least.unwrap_or(i128::MIN).max(i128::from(i64::MIN) * one),
            most: most.unwrap_or(i128::MAX).min(i128::from(i64::MAX) * one),
        }
    }

    /// Whether `written` is one of them, if `done`, or can become one with more digits.
    fn allow(self, written: &str, done: bool) -> bool {
        let (negative, digits) = match written.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, written),
        };
        let (mantissa, exponent) = match digits.split_once(['e', 'E']) {
            Some((mantissa, exponent)) => (mantissa, Some(exponent)),
            None => (digits, None),
        };
        let (int, fraction) = match mantissa.split_once('.') {
            Some((int, fraction)) => (int, Some(fraction)),
            None => (mantissa, None),
        };
        let all_digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
        let sound = all_digits(int)
            && int.len() <= MAX_DIGITS
            && (int == "0" || !int.starts_with('0'))
            && !(self.whole && (fraction.is_some() || exponent.is_some() || (negative && int == "0")))
            && fraction.is_none_or(|f| !int.is_empty() && all_digits(f) && f.len() <= MAX_DECIMALS)
            && exponent.is_none_or(|e| {
                let e = e.strip_prefix(['+', '-']).unwrap_or(e);
                !int.is_empty() && fraction != Some("") && all_digits(e) && e.len() <= 2
            });
        let ended = written.ends_with(|last: char| last.is_ascii_digit());
        // Under a bound an exponent could turn any beginning into any number.
        if !sound || (done && !ended) || (self.bounded && exponent.is_some()) {
            return false;
        }
        if exponent.is_some() {
            return true;
        }
        let one = 10i128.pow(places(self.whole));
        // Whether any of the sizes `from` to `to` will do.
        let reaches = |from: i128, to: i128| {
            let (from, to) = if negative { (-to, -from) } else { (from, to) };
            from.max(self.least) <= to.min(self.most)
        };
        if int.is_empty() {
            return reaches(i128::from(self.whole), i128::MAX);
        }
        let size: i128 = int.parse().unwrap_or(0);
        if let Some(fraction) = fraction {
            // Read as an `f64`, a longer number would lose its fraction and could pass a bound.
            if self.bounded && size as f64 >= COARSE {
                return false;
            }
            let from = format!("{int}{fraction:0<MAX_DECIMALS$}").parse().unwrap_or(0);
            let more = 10i128.pow((MAX_DECIMALS - fraction.len()) as u32) - 1;
            return reaches(from, if done { from } else { from + more });
        }
        if done {
            return reaches(size * one, size * one);
        }
        let more = if size == 0 { 0 } else { MAX_DIGITS - int.len() };
        (0..=more).any(|n| {
            let scale = 10i128.pow(n as u32) * one;
            reaches(size * scale, (size + 1) * scale - 1)
        })
    }
}

fn places(whole: bool) -> u32 {
    if whole { 0 } else { MAX_DECIMALS as u32 }
}

/// The first step of [`Numbers`] at `bound`, or `past` it; with `flip`, at minus `bound`.
fn first_step(bound: &Value, whole: bool, flip: bool, past: bool) -> i128 {
    let near = bound.as_f64().unwrap_or(0.0);
    if near.abs() >= FAR {
        return if (near < 0.0) == flip { i128::MAX } else { -i128::MAX };
    }
    // A decimal just past the bound could be read as the bound: the next `f64` can't.
    let next = past && !whole && near.abs() < COARSE;
    let text = match (next, flip) {
        (true, false) => near.next_up().to_string(),
        (true, true) => near.next_down().to_string(),
        _ if bound.is_f64() => near.to_string(),
        _ => bound.to_string(),
    };
    let digits = text.trim_start_matches('-');
    let (int, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    let width = places(whole) as usize;
    let (kept, lost) = fraction.split_at(fraction.len().min(width));
    let size: i128 = format!("{int}{kept:0<width$}").parse().unwrap_or(i128::MAX);
    let step = match text.starts_with('-') == flip {
        true => size + i128::from(!lost.is_empty()),
        false => -size,
    };
    if past && !next && lost.is_empty() { step + 10i128.pow(places(whole)) } else { step }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn ends(schema: &str, answer: &str) -> bool {
        let schema = JsonSchema::parse(schema).unwrap();
        schema.begin().with(answer.as_bytes()).is_some_and(|read| read.complete())
    }

    fn goes_on(schema: &str, answer: &str) -> bool {
        JsonSchema::parse(schema).unwrap().begin().with(answer.as_bytes()).is_some()
    }

    #[test]
    fn an_answer_is_held_to_its_schema_from_the_first_byte_that_breaks_it() {
        let ticket = r##"{"type":"object","properties":{"id":{"type":"integer","minimum":1,"maximum":250},
            "mood":{"enum":["calm","upset","\"so-so\""]},"note":{"anyOf":[{"type":"string","maxLength":3},{"type":"null"}]},
            "tags":{"type":"array","items":{"$ref":"#/$defs/tag"},"minItems":1,"maxItems":2}},
            "required":["id","mood"],"$defs":{"tag":{"type":"object","properties":{"t":{"type":"number"}},"required":["t"]}}}"##;
        for good in [
            r#"{"id":7,"mood":"calm"}"#,
            "{\n  \"mood\": \"upset\",\n  \"tags\": [ {\"t\": -0.5e3}, {\"t\": 1} ],\n  \"id\": 250\n}",
            r#"{"id":25,"note":null,"mood":"\"so-so\""}"#,
            r#"{"id":1,"note":"é😀\n","mood":"calm"}"#,
        ] {
            assert!(ends(ticket, good), "{good}");
            for end in (1..good.len()).filter(|&end| good.is_char_boundary(end)) {
                assert!(goes_on(ticket, &good[..end]) && !ends(ticket, &good[..end]), "{}", &good[..end]);
            }
        }
        for bad in [
            "[", "{}", r#"{"id":0"#, r#"{"id":251"#, r#"{"id":26 ,"id"#, r#"{"id":1."#, r#"{"id":-"#, r#"{"id":01"#,
            r#"{"x"#, r#"{"mood":"c","#, r#"{"mood":"happy"#, r#"{"id":1}"#, r#"{"id":1,}"#, r#"{,"#,
            r#"{"note":"long"#, r#"{"note":"\x"#, r#"{"note":"\ud83dx"#, r#"{"note":true"#, "{\"note\":\"\n",
            r#"{"tags":[]"#, r#"{"tags":[{"t":1,"#, "{\"id\":1,\"mood\":\"calm\"}\n", r#"{"tags":[{}"#, r#"{"tags":[{"t":1},{"t":1},"#, r#"{"tags":[{"t":1},]"#,
            r#"{"id":1,"mood":"calm"}}"#, r#"{"id":1,"mood":"calm"} x"#,
        ] {
            assert!(!goes_on(ticket, bad), "{bad}");
        }
    }

    #[test]
    fn what_a_schema_leaves_open_stays_open() {
        assert!(ends("{}", r#"{"a":[1,"b",null,{"c":true}]}"#));
        assert!(ends("{}", "12.5") && ends(r#"{"type":["string","null"]}"#, "null"));
        assert!(ends(r#"{"type":"object","additionalProperties":{"type":"integer"}}"#, r#"{"any":1}"#));
        assert!(!goes_on(r#"{"type":"object","additionalProperties":{"type":"integer"}}"#, r#"{"any":""#));
        assert!(!goes_on(r#"{"type":"object","properties":{"a":{},"b":{}},"required":["b"],"maxProperties":1}"#, r#"{"a"#));
        assert!(ends(r#"{"enum":[1,10]}"#, "1") && ends(r#"{"enum":[1,10]}"#, "10"));
        assert!(!ends(r#"{"exclusiveMinimum":0,"type":"number"}"#, "0") && ends(r#"{"exclusiveMinimum":0,"type":"number"}"#, "0.1"));
        assert!(ends(r#"{"type":"object","properties":{},"required":["ok"]}"#, r#"{"ok":[]}"#));
        assert!(!goes_on(r#"{"type":"object","properties":{}}"#, "{\""));
        assert!(ends(r#"{"type":"integer"}"#, "1234567890123456789") && !goes_on(r#"{"type":"integer"}"#, "-0"));
        assert!(!goes_on(r#"{"type":"integer","minimum":0}"#, "-") && goes_on(r#"{"type":"number","minimum":-0.5}"#, "-0.4"));
        let tree = r##"{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#"}}}}"##;
        assert!(ends(tree, r#"{"kids":[{"kids":[]},{}]}"#));
        assert!(goes_on("{}", "{\n\n    ") && !goes_on("{}", "{  ") && !goes_on("{}", "{\n\n\n") && !goes_on("{}", "{ \n"));
    }

    #[test]
    fn a_rule_beside_a_list_of_values_still_holds() {
        for (schema, good, bad) in [
            (r#"{"type":"integer","enum":[1,5],"minimum":3}"#, "5", "1"),
            (r#"{"type":"string","enum":["a","abc"],"minLength":2}"#, r#""abc""#, r#""a""#),
            (r#"{"type":"string","enum":["é","éé"],"maxLength":1}"#, r#""é""#, r#""éé""#),
            (r#"{"type":"object","enum":[{},{"name":1}],"required":["name"]}"#, r#"{"name":1}"#, "{}"),
            (r#"{"enum":[1,2,3],"const":2}"#, "2", "1"),
            (r#"{"enum":[18014398509481985,18014398509481983],"maximum":18014398509481984}"#, "18014398509481983", "18014398509481985"),
            (r#"{"enum":[0.1,1e-20,0],"exclusiveMinimum":0,"exclusiveMaximum":0.1}"#, "1e-20", "0.1"),
            (r#"{"enum":[-3,-2.5,1e300],"exclusiveMaximum":-2.5}"#, "-3", "-2.5"),
            (r#"{"enum":[[1],[1,2],[1,"b"]],"minItems":2,"items":{"type":"integer"}}"#, "[1,2]", r#"[1,"b"]"#),
            (r#"{"enum":[{"a":1},{"a":1,"b":2}],"additionalProperties":false,"properties":{"a":{}}}"#, r#"{"a":1}"#, r#"{"a":1,"b":2}"#),
            (r##"{"enum":[{"a":1},{"a":null}],"properties":{"a":{"anyOf":[{"$ref":"#/$defs/n"}]}},"$defs":{"n":{"type":"null"}}}"##, r#"{"a":null}"#, r#"{"a":1}"#),
            // A rule for another type says nothing of this value.
            (r#"{"enum":["a",1],"minimum":3}"#, r#""a""#, "1"),
        ] {
            assert!(ends(schema, good) && !ends(schema, bad), "{schema}");
        }
    }

    #[test]
    fn a_bound_is_exact() {
        for (schema, good, bad) in [
            (r#"{"type":"integer","maximum":18014398509481984}"#, "18014398509481984", "18014398509481985"),
            (r#"{"type":"integer","minimum":-18014398509481984}"#, "-18014398509481984", "-18014398509481985"),
            (r#"{"type":"number","maximum":9007199254740993}"#, "9007199254740993", "9007199254740994"),
            (r#"{"type":"integer","exclusiveMinimum":9007199254740992}"#, "9007199254740993", "9007199254740992"),
            (r#"{"type":"number","exclusiveMaximum":-9007199254740993}"#, "-9007199254740994", "-9007199254740993"),
            (r#"{"type":"integer","maximum":18446744073709551615}"#, "9223372036854775807", "9223372036854775808"),
            (r#"{"type":"integer","maximum":-9223372036854775808}"#, "-9223372036854775808", "-9223372036854775809"),
            (r#"{"type":"integer","minimum":2.5,"exclusiveMaximum":4}"#, "3", "4"),
            (r#"{"type":"integer","minimum":-2.5}"#, "-2", "-3"),
            (r#"{"type":"integer","maximum":1.5e3}"#, "1500", "1501"),
            (r#"{"type":"integer","maximum":1e18}"#, "1000000000000000000", "1000000000000000001"),
            (r#"{"type":"integer","minimum":3,"exclusiveMinimum":3}"#, "4", "3"),
            (r#"{"type":"number","maximum":0.3}"#, "0.3", "0.30000000000000001"),
            // Read as an `f64`, this is 0.1 itself.
            (r#"{"type":"number","exclusiveMinimum":0.1}"#, "0.10000000000000002", "0.10000000000000001"),
            (r#"{"type":"number","minimum":0}"#, "-0", "-0.1"),
            (r#"{"type":"number","exclusiveMaximum":0}"#, "-0.00000000000000001", "-0.0"),
            (r#"{"type":"number","maximum":1e300}"#, "9.5", "1e2"),
        ] {
            assert!(ends(schema, good) && !ends(schema, bad), "{schema}");
            assert!((1..good.len()).all(|end| goes_on(schema, &good[..end])), "{schema}");
        }
        assert!(!goes_on(r#"{"type":"number","minimum":9007199254740993}"#, "9007199254740993."));
        assert!(!goes_on(r#"{"type":"number","minimum":5.2,"maximum":5.8}"#, "6"));
        assert!(!goes_on(r#"{"type":["integer","null"],"minimum":-5,"maximum":-3}"#, "-1"));
    }

    #[test]
    fn no_beginning_leads_nowhere() {
        for hundredths in (1..=100).step_by(7).chain([30, 120]) {
            let least = f64::from(hundredths) / 100.0;
            for (schema, sign) in [(format!(r#"{{"type":"number","minimum":{least}}}"#), ""), (format!(r#"{{"type":"number","maximum":-{least}}}"#), "-")] {
                for tenths in 0..=10 {
                    let begun = format!("{sign}{}.{}", tenths / 10, tenths % 10);
                    let further = (0..100).any(|more| ends(&schema, &format!("{begun}{more:02}")));
                    assert_eq!(goes_on(&schema, &begun), further, "{schema}: {begun}");
                }
            }
        }
        let text = r#"{"type":"string"}"#;
        assert!(!goes_on(text, r#""\udc"#) && !goes_on(text, r#""\ud83d\u0"#) && !goes_on(text, r#""\ud83d\ud8"#));
        assert!(ends(text, r#""\ud83d\ude00\u00e9\ud7ff""#));
        let sums = r##"{"$ref":"#/$defs/e","$defs":{"e":{"anyOf":[{"type":"integer"},
            {"type":"object","properties":{"l":{"$ref":"#/$defs/e"},"r":{"$ref":"#/$defs/e"},"op":{"const":"+"}},"required":["l","r","op"]},
            {"type":"object","properties":{"l":{"$ref":"#/$defs/e"},"r":{"$ref":"#/$defs/e"},"op":{"const":"-"}},"required":["l","r","op"]}]}}}"##;
        assert!(ends(sums, r#"{"l":{"l":1,"r":2,"op":"-"},"r":3,"op":"+"}"#));
        let (deep, schema) = (r#"{"l":"#.repeat(12), JsonSchema::parse(sums).unwrap());
        assert!(schema.begin().with(deep.as_bytes()).unwrap().ways.len() <= MAX_WAYS);
        assert!(ends(sums, &format!("{deep}1{}", r#","r":1,"op":"+"}"#.repeat(12))));
    }

    #[test]
    fn schemas_nested_without_end_are_refused_before_they_fill_the_stack() {
        let chain = |links: usize| {
            let next = |n: usize| if n + 1 == links { json!({"type": "null"}) } else { json!({"$ref": format!("#/$defs/{}", n + 1)}) };
            json!({"$ref": "#/$defs/0", "$defs": (0..links).map(|n| (n.to_string(), next(n))).collect::<Map<_, _>>()}).to_string()
        };
        assert!(JsonSchema::parse(&chain(200)).is_ok());
        assert!(matches!(JsonSchema::parse(&chain(50_000)), Err(Refused::Unsupported(_))));
        let again: Value = serde_json::from_str(&chain(50_000)).unwrap();
        assert_eq!(kinds_of(&again, &again), ["null"]);
        let itself = json!({"anyOf": vec![json!({"$ref": "#"}); 1000]});
        assert!(kinds_of(&itself, &itself).is_empty());
    }

    #[test]
    fn a_rule_that_is_not_followed_is_refused() {
        for bad in [r#"{"type":"string","pattern":"^a"}"#, r##"{"$ref":"#/$defs/None"}"##, r#"{"allOf":[{}]}"#, r#"{"oneOf":[{}]}"#,
            r#"{"type":"object","anyOf":[{}]}"#, r#"{"type":"integer","multipleOf":2}"#, r##"{"$ref":"#/$defs/a","minimum":1,"$defs":{"a":{}}}"##,
            r#"{"maximum":18014398509481985.0}"#, r#"{"minimum":1.23456789012345e18}"#, r#"{"enum":[[18446744073709551617]]}"#]
        {
            assert!(matches!(JsonSchema::parse(bad), Err(Refused::Unsupported(_))), "{bad}");
        }
        for bad in ["{", "[]", r#"{"type":"text"}"#, r#"{"enum":[]}"#, r#"{"properties":{"a":1}}"#, r#"{"minItems":-1}"#,
            r#"{"minItems":2,"maxItems":1}"#, r#"{"minimum":2,"maximum":1}"#, r#"{"type":"string","enum":[1]}"#,
            r#"{"properties":{"a":{}},"required":["b"],"additionalProperties":false}"#,
            r#"{"type":"object","const":{},"required":["name"]}"#, r#"{"enum":[1,2],"minimum":3}"#, r#"{"enum":[1],"const":2}"#,
            r#"{"type":"integer","minimum":5.2,"maximum":5.8}"#, r#"{"exclusiveMinimum":1,"maximum":1}"#, r#"{"type":"integer","minimum":9223372036854775808}"#,
            r#"{"properties":{},"required":["a","a"],"minProperties":2}"#, r##"{"$ref":"#"}"##, r##"{"type":"array","items":{"$ref":"#"},"minItems":1}"##,
            r##"{"properties":{"a":{"$ref":"#/$defs/a"}},"$defs":{"a":{"type":"object","required":["a"],"properties":{"a":{"$ref":"#/$defs/a"}}}}}"##] {
            assert!(matches!(JsonSchema::parse(bad), Err(Refused::Invalid(_))), "{bad}");
        }
    }
}
