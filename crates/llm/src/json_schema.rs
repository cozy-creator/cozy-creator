//! Pure-Rust JSON Schema → GBNF grammar compiler and JSON output validator for `cozy-llama`.
//!
//! Converts standard JSON Schema objects (`type`, `properties`, `required`,
//! `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `oneOf`,
//! `minLength`, `maxLength`, local `$defs`/`definitions` `$ref`) into `llama.cpp`-compatible
//! GBNF grammars (root rule [`ROOT_RULE`] = `"root"`) for grammar-constrained decoding via
//! `llama_sampler_init_grammar`, and validates parsed JSON outputs against the same schema.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use serde_json::{Map, Value};

/// Root GBNF non-terminal emitted by [`json_schema_to_gbnf`] and passed to
/// `llama_sampler_init_grammar`.
pub const ROOT_RULE: &str = "root";

/// Maximum schema nesting depth accepted to bound recursion and prevent stack exhaustion.
const MAX_SCHEMA_DEPTH: usize = 32;
/// Maximum number of generated GBNF rules allowed for a single schema.
const MAX_GRAMMAR_RULES: usize = 512;
/// Maximum `minItems`/`maxItems` bound translated into explicit GBNF repetition counts.
const MAX_ARRAY_REPETITION_BOUND: usize = 64;
/// Maximum `minLength`/`maxLength` bound translated into explicit GBNF repetition counts.
const MAX_STRING_LENGTH_BOUND: usize = 1024;

/// Recognized standard JSON Schema keywords accepted inside a schema object.
const RECOGNIZED_KEYWORDS: &[&str] = &[
    "$schema",
    "$id",
    "$ref",
    "$defs",
    "definitions",
    "title",
    "description",
    "default",
    "examples",
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "format",
    "pattern",
];

/// Failure returned when compiling a JSON Schema to GBNF or validating output JSON against it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SchemaError {
    #[error("invalid JSON schema at `{path}`: {message}")]
    InvalidSchema { path: String, message: String },
    #[error("output is not valid JSON: {0}")]
    InvalidJson(String),
    #[error("output JSON failed schema validation at `{path}`: {message}")]
    ValidationFailed { path: String, message: String },
}

impl SchemaError {
    fn invalid(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidSchema {
            path: path.into(),
            message: message.into(),
        }
    }

    fn validation(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self::ValidationFailed {
            path: path.into(),
            message: message.into(),
        }
    }
}

/// Compiles a standard JSON Schema [`Value`] into a `llama.cpp` GBNF grammar rooted at
/// [`ROOT_RULE`] (`"root"`).
pub fn json_schema_to_gbnf(schema: &Value) -> Result<String, SchemaError> {
    let mut compiler = GbnfCompiler::new(schema);
    let root_expr = compiler.compile_node(schema, "$", 0)?;
    compiler.emit(root_expr)
}

/// Parses `text` (trimmed) as JSON and validates the resulting [`Value`] against `schema`.
pub fn parse_and_validate_json(text: &str, schema: &Value) -> Result<Value, SchemaError> {
    // Ensure schema itself is well-formed before checking output.
    validate_schema_root(schema)?;
    let trimmed = text.trim();
    let value: Value =
        serde_json::from_str(trimmed).map_err(|e| SchemaError::InvalidJson(e.to_string()))?;
    validate_json_value(&value, schema)?;
    Ok(value)
}

/// Validates a parsed JSON [`Value`] against a JSON Schema [`Value`].
pub fn validate_json_value(value: &Value, schema: &Value) -> Result<(), SchemaError> {
    validate_schema_root(schema)?;
    validate_node(value, schema, schema, "$", 0)
}

fn validate_schema_root(schema: &Value) -> Result<&Map<String, Value>, SchemaError> {
    let obj = schema
        .as_object()
        .ok_or_else(|| SchemaError::invalid("$", "schema must be a JSON object"))?;
    check_recognized_keywords(obj, "$")?;
    Ok(obj)
}

fn check_recognized_keywords(obj: &Map<String, Value>, path: &str) -> Result<(), SchemaError> {
    if !obj.is_empty()
        && !obj
            .keys()
            .any(|k| RECOGNIZED_KEYWORDS.contains(&k.as_str()))
    {
        return Err(SchemaError::invalid(
            path,
            "schema object contains no recognized JSON Schema keywords (`type`, `properties`, `enum`, `const`, `anyOf`, `oneOf`, `items`, `$ref`)",
        ));
    }
    Ok(())
}

fn resolve_local_ref<'a>(
    root: &'a Value,
    ref_str: &str,
    path: &str,
) -> Result<&'a Value, SchemaError> {
    let Some(pointer) = ref_str.strip_prefix('#') else {
        return Err(SchemaError::invalid(
            path,
            format!(
                "unsupported external `$ref` `{ref_str}`; only local `#/$defs/...` and `#/definitions/...` refs are supported"
            ),
        ));
    };
    if pointer.is_empty() {
        return Ok(root);
    }
    if !pointer.starts_with('/') {
        return Err(SchemaError::invalid(
            path,
            format!("invalid JSON Pointer in `$ref`: `{ref_str}`"),
        ));
    }
    let mut current = root;
    for raw_seg in pointer[1..].split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        current = current.get(&seg).ok_or_else(|| {
            SchemaError::invalid(
                path,
                format!("unresolved local `$ref` `{ref_str}` (missing segment `{seg}`)"),
            )
        })?;
    }
    Ok(current)
}

// --------------------------------------------------------------------------- GBNF compiler

struct GbnfCompiler<'a> {
    root: &'a Value,
    rules: Vec<(String, String)>,
    next_id: usize,
    ref_rules: HashMap<String, String>,
    /// `$ref` pointers currently being expanded without having crossed a structural delimiter
    /// (`object` `"{"` or `array` `"["`). Re-entering any pointer in this set indicates an
    /// unguarded left-recursive cycle (e.g. `{"$ref": "#"}` or `a -> b -> a`) and is refused.
    unguarded_refs: BTreeSet<String>,
    need_space: bool,
    need_char: bool,
    need_string: bool,
    need_integer: bool,
    need_number: bool,
    need_boolean: bool,
    need_null: bool,
    need_value: bool,
    need_object: bool,
    need_array: bool,
}

impl<'a> GbnfCompiler<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            root,
            rules: Vec::new(),
            next_id: 0,
            ref_rules: HashMap::new(),
            unguarded_refs: BTreeSet::new(),
            need_space: true,
            need_char: false,
            need_string: false,
            need_integer: false,
            need_number: false,
            need_boolean: false,
            need_null: false,
            need_value: false,
            need_object: false,
            need_array: false,
        }
    }

    fn alloc_rule_name(&mut self, hint: &str) -> Result<String, SchemaError> {
        if self.rules.len() >= MAX_GRAMMAR_RULES {
            return Err(SchemaError::invalid(
                "$",
                format!("schema exceeds maximum generated rule budget ({MAX_GRAMMAR_RULES})"),
            ));
        }
        let id = self.next_id;
        self.next_id += 1;
        let sanitized: String = hint
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let trimmed = sanitized.trim_matches('-');
        let prefix = if trimmed.is_empty() { "rule" } else { trimmed };
        let prefix = &prefix[..prefix.len().min(32)];
        Ok(format!("{prefix}-{id}"))
    }

    fn define_rule(&mut self, hint: &str, expr: String) -> Result<String, SchemaError> {
        let name = self.alloc_rule_name(hint)?;
        self.rules.push((name.clone(), expr));
        Ok(name)
    }

    fn use_string(&mut self) -> &'static str {
        self.need_space = true;
        self.need_char = true;
        self.need_string = true;
        "string"
    }

    fn use_integer(&mut self) -> &'static str {
        self.need_space = true;
        self.need_integer = true;
        "integer"
    }

    fn use_number(&mut self) -> &'static str {
        self.need_space = true;
        self.need_number = true;
        "number"
    }

    fn use_boolean(&mut self) -> &'static str {
        self.need_space = true;
        self.need_boolean = true;
        "boolean"
    }

    fn use_null(&mut self) -> &'static str {
        self.need_space = true;
        self.need_null = true;
        "null"
    }

    fn use_value(&mut self) -> &'static str {
        self.need_space = true;
        self.need_char = true;
        self.need_string = true;
        self.need_number = true;
        self.need_boolean = true;
        self.need_null = true;
        self.need_object = true;
        self.need_array = true;
        self.need_value = true;
        "value"
    }

    fn use_generic_object(&mut self) -> &'static str {
        self.use_value();
        "object"
    }

    fn use_generic_array(&mut self) -> &'static str {
        self.use_value();
        "array"
    }

    fn compile_node(
        &mut self,
        schema: &Value,
        path: &str,
        depth: usize,
    ) -> Result<String, SchemaError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(SchemaError::invalid(
                path,
                format!("schema nesting depth exceeds limit ({MAX_SCHEMA_DEPTH})"),
            ));
        }
        let obj = schema
            .as_object()
            .ok_or_else(|| SchemaError::invalid(path, "schema must be a JSON object"))?;
        check_recognized_keywords(obj, path)?;

        if let Some(ref_val) = obj.get("$ref") {
            let ref_str = ref_val
                .as_str()
                .ok_or_else(|| SchemaError::invalid(path, "`$ref` must be a string"))?;
            if self.unguarded_refs.contains(ref_str) {
                return Err(SchemaError::invalid(
                    path,
                    format!(
                        "unguarded cyclic `$ref` `{ref_str}` produces a left-recursive grammar"
                    ),
                ));
            }
            if let Some(existing) = self.ref_rules.get(ref_str) {
                return Ok(existing.clone());
            }
            let target = resolve_local_ref(self.root, ref_str, path)?;
            let rule_name = self.alloc_rule_name(ref_str.rsplit('/').next().unwrap_or("ref"))?;
            self.ref_rules.insert(ref_str.to_owned(), rule_name.clone());
            self.unguarded_refs.insert(ref_str.to_owned());
            let expr = self.compile_node(target, ref_str, depth + 1)?;
            self.unguarded_refs.remove(ref_str);
            self.rules.push((rule_name.clone(), expr));
            return Ok(rule_name);
        }

        if let Some(const_val) = obj.get("const") {
            return Ok(format_json_literal_gbnf(const_val));
        }

        if let Some(enum_val) = obj.get("enum") {
            let arr = enum_val
                .as_array()
                .ok_or_else(|| SchemaError::invalid(path, "`enum` must be a non-empty array"))?;
            if arr.is_empty() {
                return Err(SchemaError::invalid(path, "`enum` must not be empty"));
            }
            let alts: Vec<String> = arr.iter().map(format_json_literal_gbnf).collect();
            return Ok(if alts.len() == 1 {
                alts[0].clone()
            } else {
                format!("({})", alts.join(" | "))
            });
        }

        for combinator in ["anyOf", "oneOf"] {
            if let Some(branches_val) = obj.get(combinator) {
                let branches = branches_val.as_array().ok_or_else(|| {
                    SchemaError::invalid(path, format!("`{combinator}` must be a non-empty array"))
                })?;
                if branches.is_empty() {
                    return Err(SchemaError::invalid(
                        path,
                        format!("`{combinator}` must not be empty"),
                    ));
                }
                let mut compiled = Vec::with_capacity(branches.len());
                for (idx, branch) in branches.iter().enumerate() {
                    let branch_path = format!("{path}.{combinator}[{idx}]");
                    let expr = self.compile_node(branch, &branch_path, depth + 1)?;
                    let rule = self.define_rule("alt", expr)?;
                    compiled.push(rule);
                }
                return Ok(if compiled.len() == 1 {
                    compiled[0].clone()
                } else {
                    format!("({})", compiled.join(" | "))
                });
            }
        }

        if let Some(type_val) = obj.get("type") {
            return match type_val {
                Value::String(ty) => self.compile_typed(ty, obj, path, depth),
                Value::Array(types) => {
                    if types.is_empty() {
                        return Err(SchemaError::invalid(path, "`type` array must not be empty"));
                    }
                    let mut alts = Vec::with_capacity(types.len());
                    for (idx, t) in types.iter().enumerate() {
                        let ty = t.as_str().ok_or_else(|| {
                            SchemaError::invalid(
                                format!("{path}.type[{idx}]"),
                                "`type` entries must be strings",
                            )
                        })?;
                        let expr = self.compile_typed(ty, obj, path, depth)?;
                        alts.push(expr);
                    }
                    Ok(if alts.len() == 1 {
                        alts[0].clone()
                    } else {
                        format!("({})", alts.join(" | "))
                    })
                }
                _ => Err(SchemaError::invalid(
                    path,
                    "`type` must be a string or non-empty array of strings",
                )),
            };
        }

        // Inferred type from structural keywords when `type` is omitted.
        if obj.contains_key("properties")
            || obj.contains_key("required")
            || obj.contains_key("additionalProperties")
        {
            return self.compile_object(obj, path, depth);
        }
        if obj.contains_key("items") || obj.contains_key("minItems") || obj.contains_key("maxItems")
        {
            return self.compile_array(obj, path, depth);
        }
        if obj.contains_key("minLength") || obj.contains_key("maxLength") {
            return self.compile_string(obj, path);
        }

        // Empty schema `{}` (or metadata-only schema like `{"description": "..."}`) matches any JSON value.
        Ok(self.use_value().to_owned())
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &Map<String, Value>,
        path: &str,
        depth: usize,
    ) -> Result<String, SchemaError> {
        match ty {
            "object" => self.compile_object(obj, path, depth),
            "array" => self.compile_array(obj, path, depth),
            "string" => self.compile_string(obj, path),
            "integer" => Ok(self.use_integer().to_owned()),
            "number" => Ok(self.use_number().to_owned()),
            "boolean" => Ok(self.use_boolean().to_owned()),
            "null" => Ok(self.use_null().to_owned()),
            other => Err(SchemaError::invalid(
                path,
                format!(
                    "unsupported JSON Schema type `{other}` (expected object, array, string, integer, number, boolean, or null)"
                ),
            )),
        }
    }

    fn compile_string(
        &mut self,
        obj: &Map<String, Value>,
        path: &str,
    ) -> Result<String, SchemaError> {
        let min_len = parse_optional_bound(obj, "minLength", path, MAX_STRING_LENGTH_BOUND)?;
        let max_len = parse_optional_bound(obj, "maxLength", path, MAX_STRING_LENGTH_BOUND)?;
        if let (Some(lo), Some(hi)) = (min_len, max_len)
            && lo > hi
        {
            return Err(SchemaError::invalid(
                path,
                format!("`minLength` ({lo}) exceeds `maxLength` ({hi})"),
            ));
        }
        match (min_len, max_len) {
            (None, None) => Ok(self.use_string().to_owned()),
            (None | Some(0), Some(0)) => {
                self.need_space = true;
                Ok("\"\\\"\\\"\" space".to_owned())
            }
            (min, max) => {
                self.need_space = true;
                self.need_char = true;
                let lo = min.unwrap_or(0);
                let quant = match max {
                    Some(hi) if lo == hi => format!("{{{lo}}}"),
                    Some(hi) => format!("{{{lo},{hi}}}"),
                    None => format!("{{{lo},}}"),
                };
                Ok(format!("\"\\\"\" char{quant} \"\\\"\" space"))
            }
        }
    }

    fn compile_array(
        &mut self,
        obj: &Map<String, Value>,
        path: &str,
        depth: usize,
    ) -> Result<String, SchemaError> {
        // Crossing `"["` guards any enclosing recursive `$ref` against left recursion.
        let saved_unguarded = std::mem::take(&mut self.unguarded_refs);
        let result = self.compile_array_inner(obj, path, depth);
        self.unguarded_refs = saved_unguarded;
        result
    }

    fn compile_array_inner(
        &mut self,
        obj: &Map<String, Value>,
        path: &str,
        depth: usize,
    ) -> Result<String, SchemaError> {
        let min_items = parse_optional_bound(obj, "minItems", path, MAX_ARRAY_REPETITION_BOUND)?;
        let max_items = parse_optional_bound(obj, "maxItems", path, MAX_ARRAY_REPETITION_BOUND)?;
        if let (Some(lo), Some(hi)) = (min_items, max_items)
            && lo > hi
        {
            return Err(SchemaError::invalid(
                path,
                format!("`minItems` ({lo}) exceeds `maxItems` ({hi})"),
            ));
        }

        let item_rule = match obj.get("items") {
            None => {
                if min_items.is_none() && max_items.is_none() {
                    return Ok(self.use_generic_array().to_owned());
                }
                self.use_value().to_owned()
            }
            Some(items_schema) => {
                let item_expr =
                    self.compile_node(items_schema, &format!("{path}.items"), depth + 1)?;
                self.define_rule("item", item_expr)?
            }
        };

        self.need_space = true;
        let lo = min_items.unwrap_or(0);
        let expr = match (lo, max_items) {
            (0, None) => {
                format!("\"[\" space ( {item_rule} ( \",\" space {item_rule} )* )? \"]\" space")
            }
            (0, Some(0)) => "\"[\" space \"]\" space".to_owned(),
            (0, Some(1)) => format!("\"[\" space ( {item_rule} )? \"]\" space"),
            (0, Some(hi)) => {
                let tail_max = hi - 1;
                format!(
                    "\"[\" space ( {item_rule} ( \",\" space {item_rule} ){{0,{tail_max}}} )? \"]\" space"
                )
            }
            (1, Some(1)) => format!("\"[\" space {item_rule} \"]\" space"),
            (lo, None) => {
                let tail_min = lo - 1;
                if tail_min == 0 {
                    format!("\"[\" space {item_rule} ( \",\" space {item_rule} )* \"]\" space")
                } else {
                    format!(
                        "\"[\" space {item_rule} ( \",\" space {item_rule} ){{{tail_min},}} \"]\" space"
                    )
                }
            }
            (lo, Some(hi)) => {
                let tail_min = lo - 1;
                let tail_max = hi - 1;
                if tail_min == tail_max {
                    format!(
                        "\"[\" space {item_rule} ( \",\" space {item_rule} ){{{tail_min}}} \"]\" space"
                    )
                } else {
                    format!(
                        "\"[\" space {item_rule} ( \",\" space {item_rule} ){{{tail_min},{tail_max}}} \"]\" space"
                    )
                }
            }
        };
        Ok(expr)
    }

    fn compile_object(
        &mut self,
        obj: &Map<String, Value>,
        path: &str,
        depth: usize,
    ) -> Result<String, SchemaError> {
        // Crossing `"{"` guards any enclosing recursive `$ref` against left recursion.
        let saved_unguarded = std::mem::take(&mut self.unguarded_refs);
        let result = self.compile_object_inner(obj, path, depth);
        self.unguarded_refs = saved_unguarded;
        result
    }

    fn compile_object_inner(
        &mut self,
        obj: &Map<String, Value>,
        path: &str,
        depth: usize,
    ) -> Result<String, SchemaError> {
        let props_map: BTreeMap<String, &Value> = match obj.get("properties") {
            None => BTreeMap::new(),
            Some(Value::Object(map)) => map.iter().map(|(k, v)| (k.clone(), v)).collect(),
            Some(_) => {
                return Err(SchemaError::invalid(
                    path,
                    "`properties` must be a JSON object",
                ));
            }
        };

        let mut required_keys: Vec<String> = Vec::new();
        let mut required_set: BTreeSet<String> = BTreeSet::new();
        if let Some(req_val) = obj.get("required") {
            let arr = req_val.as_array().ok_or_else(|| {
                SchemaError::invalid(path, "`required` must be an array of strings")
            })?;
            for (idx, item) in arr.iter().enumerate() {
                let key = item.as_str().ok_or_else(|| {
                    SchemaError::invalid(
                        format!("{path}.required[{idx}]"),
                        "`required` entries must be strings",
                    )
                })?;
                if required_set.insert(key.to_owned()) {
                    required_keys.push(key.to_owned());
                }
            }
        }

        // Compile `additionalProperties` policy (`false`, `true`/omitted, or subschema).
        let additional_kv: Option<String> = match obj.get("additionalProperties") {
            Some(Value::Bool(false)) => None,
            None | Some(Value::Bool(true)) => {
                if props_map.is_empty() && required_keys.is_empty() {
                    return Ok(self.use_generic_object().to_owned());
                }
                let val_rule = self.use_value().to_owned();
                let key_rule = self.use_string();
                Some(self.define_rule("extra-kv", format!("{key_rule} \":\" space {val_rule}"))?)
            }
            Some(additional_schema @ Value::Object(_)) => {
                let val_expr = self.compile_node(
                    additional_schema,
                    &format!("{path}.additionalProperties"),
                    depth + 1,
                )?;
                let val_rule = self.define_rule("extra-val", val_expr)?;
                let key_rule = self.use_string();
                Some(self.define_rule("extra-kv", format!("{key_rule} \":\" space {val_rule}"))?)
            }
            Some(_) => {
                return Err(SchemaError::invalid(
                    path,
                    "`additionalProperties` must be a boolean or a schema object",
                ));
            }
        };

        // Compile required properties in declared `required` order.
        let mut req_kv_rules: Vec<String> = Vec::with_capacity(required_keys.len());
        for key in &required_keys {
            let val_expr = match props_map.get(key) {
                Some(prop_schema) => {
                    self.compile_node(prop_schema, &format!("{path}.properties.{key}"), depth + 1)?
                }
                None => self.use_value().to_owned(),
            };
            let key_lit = format_json_string_gbnf(key);
            let kv_rule = self.define_rule(
                &format!("prop-{key}"),
                format!("{key_lit} \":\" space {val_expr}"),
            )?;
            req_kv_rules.push(kv_rule);
        }

        // Compile optional properties in deterministic sorted order.
        let mut opt_kv_rules: Vec<String> = Vec::new();
        for (key, prop_schema) in &props_map {
            if required_set.contains(key) {
                continue;
            }
            let val_expr =
                self.compile_node(prop_schema, &format!("{path}.properties.{key}"), depth + 1)?;
            let key_lit = format_json_string_gbnf(key);
            let kv_rule = self.define_rule(
                &format!("prop-{key}"),
                format!("{key_lit} \":\" space {val_expr}"),
            )?;
            opt_kv_rules.push(kv_rule);
        }

        self.need_space = true;
        if !req_kv_rules.is_empty() {
            let req_seq = req_kv_rules.join(" \",\" space ");
            let mut tail: Option<String> = match additional_kv {
                Some(ek) => Some(self.define_rule(
                    "extra-tail",
                    format!("\",\" space {ek} ( \",\" space {ek} )*"),
                )?),
                None => None,
            };
            for opt in opt_kv_rules.into_iter().rev() {
                let expr = match &tail {
                    Some(next) => format!("\",\" space {opt} ( {next} )? | {next}"),
                    None => format!("\",\" space {opt}"),
                };
                tail = Some(self.define_rule("opt", expr)?);
            }
            Ok(match tail {
                Some(suffix) => format!("\"{{\" space {req_seq} ( {suffix} )? \"}}\" space"),
                None => format!("\"{{\" space {req_seq} \"}}\" space"),
            })
        } else {
            let mut tail: Option<String> = match additional_kv {
                Some(ek) => {
                    Some(self.define_rule("extra-body", format!("{ek} ( \",\" space {ek} )*"))?)
                }
                None => None,
            };
            for opt in opt_kv_rules.into_iter().rev() {
                let expr = match &tail {
                    Some(next) => format!("{opt} ( \",\" space {next} )? | {next}"),
                    None => opt,
                };
                tail = Some(self.define_rule("opt", expr)?);
            }
            Ok(match tail {
                Some(body) => format!("\"{{\" space ( {body} )? \"}}\" space"),
                None => "\"{\" space \"}\" space".to_owned(),
            })
        }
    }

    fn emit(self, root_expr: String) -> Result<String, SchemaError> {
        let mut out = String::new();
        let _ = writeln!(out, "{ROOT_RULE} ::= {root_expr}");
        for (name, expr) in &self.rules {
            let _ = writeln!(out, "{name} ::= {expr}");
        }
        if self.need_value {
            out.push_str("value ::= object | array | string | number | boolean | null\n");
        }
        if self.need_object {
            out.push_str(
                "object ::= \"{\" space ( string \":\" space value ( \",\" space string \":\" space value )* )? \"}\" space\n",
            );
        }
        if self.need_array {
            out.push_str("array ::= \"[\" space ( value ( \",\" space value )* )? \"]\" space\n");
        }
        if self.need_string {
            out.push_str("string ::= \"\\\"\" char* \"\\\"\" space\n");
        }
        if self.need_char {
            out.push_str(
                "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})\n",
            );
        }
        if self.need_integer {
            out.push_str("integer ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,15})) space\n");
        }
        if self.need_number {
            out.push_str(
                "number ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,15})) (\".\" [0-9]+)? ([eE] [-+]? [0-9] [0-9]{0,15})? space\n",
            );
        }
        if self.need_boolean {
            out.push_str("boolean ::= (\"true\" | \"false\") space\n");
        }
        if self.need_null {
            out.push_str("null ::= \"null\" space\n");
        }
        if self.need_space {
            out.push_str("space ::= | \" \" | \"\\n\" [ \\t]{0,20}\n");
        }
        if out.contains('\0') {
            return Err(SchemaError::invalid(
                "$",
                "compiled GBNF grammar contains interior NUL byte",
            ));
        }
        Ok(out)
    }
}

fn parse_optional_bound(
    obj: &Map<String, Value>,
    key: &str,
    path: &str,
    limit: usize,
) -> Result<Option<usize>, SchemaError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let n = val
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| {
            SchemaError::invalid(path, format!("`{key}` must be a non-negative integer"))
        })?;
    if n > limit {
        return Err(SchemaError::invalid(
            path,
            format!("`{key}` ({n}) exceeds supported bound ({limit})"),
        ));
    }
    Ok(Some(n))
}

/// Formats an arbitrary string as a GBNF double-quoted literal.
fn format_gbnf_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7F' => {
                let _ = write!(out, "\\x{:02X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats a JSON string key/value as a GBNF literal including its JSON quotes (`"\"key\""`).
fn format_json_string_gbnf(s: &str) -> String {
    let json_text = serde_json::to_string(s).expect("string always serializes as JSON");
    format_gbnf_literal(&json_text)
}

/// Formats an arbitrary JSON literal (`enum` / `const` entry) as a GBNF literal + `space`.
fn format_json_literal_gbnf(val: &Value) -> String {
    let json_text = serde_json::to_string(val).expect("serde_json::Value always serializes");
    format!("{} space", format_gbnf_literal(&json_text))
}

// --------------------------------------------------------------------------- JSON output validator

fn validate_node(
    value: &Value,
    schema: &Value,
    root: &Value,
    path: &str,
    depth: usize,
) -> Result<(), SchemaError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(SchemaError::invalid(
            path,
            format!("schema nesting depth exceeds limit ({MAX_SCHEMA_DEPTH})"),
        ));
    }
    let obj = schema
        .as_object()
        .ok_or_else(|| SchemaError::invalid(path, "schema must be a JSON object"))?;
    check_recognized_keywords(obj, path)?;

    if let Some(ref_val) = obj.get("$ref") {
        let ref_str = ref_val
            .as_str()
            .ok_or_else(|| SchemaError::invalid(path, "`$ref` must be a string"))?;
        let target = resolve_local_ref(root, ref_str, path)?;
        return validate_node(value, target, root, path, depth + 1);
    }

    if let Some(expected) = obj.get("const")
        && !json_values_equal(value, expected)
    {
        return Err(SchemaError::validation(
            path,
            format!("expected constant `{expected}`, got `{value}`"),
        ));
    }

    if let Some(enum_val) = obj.get("enum") {
        let arr = enum_val
            .as_array()
            .ok_or_else(|| SchemaError::invalid(path, "`enum` must be a non-empty array"))?;
        if arr.is_empty() {
            return Err(SchemaError::invalid(path, "`enum` must not be empty"));
        }
        if !arr.iter().any(|allowed| json_values_equal(value, allowed)) {
            return Err(SchemaError::validation(
                path,
                format!("value `{value}` is not in allowed enum"),
            ));
        }
    }

    if let Some(any_of) = obj.get("anyOf") {
        let branches = any_of
            .as_array()
            .ok_or_else(|| SchemaError::invalid(path, "`anyOf` must be a non-empty array"))?;
        if branches.is_empty() {
            return Err(SchemaError::invalid(path, "`anyOf` must not be empty"));
        }
        let mut matched = false;
        for branch in branches {
            if validate_node(value, branch, root, path, depth + 1).is_ok() {
                matched = true;
                break;
            }
        }
        if !matched {
            return Err(SchemaError::validation(
                path,
                "value did not match any branch of `anyOf`",
            ));
        }
    }

    if let Some(one_of) = obj.get("oneOf") {
        let branches = one_of
            .as_array()
            .ok_or_else(|| SchemaError::invalid(path, "`oneOf` must be a non-empty array"))?;
        if branches.is_empty() {
            return Err(SchemaError::invalid(path, "`oneOf` must not be empty"));
        }
        let mut matches = 0usize;
        for branch in branches {
            if validate_node(value, branch, root, path, depth + 1).is_ok() {
                matches += 1;
            }
        }
        if matches != 1 {
            return Err(SchemaError::validation(
                path,
                format!("expected value to match exactly 1 `oneOf` branch, matched {matches}"),
            ));
        }
    }

    if let Some(type_val) = obj.get("type") {
        let allowed_types: Vec<&str> = match type_val {
            Value::String(s) => vec![s.as_str()],
            Value::Array(arr) if !arr.is_empty() => arr
                .iter()
                .map(|v| {
                    v.as_str()
                        .ok_or_else(|| SchemaError::invalid(path, "`type` entries must be strings"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => {
                return Err(SchemaError::invalid(
                    path,
                    "`type` must be a string or non-empty array of strings",
                ));
            }
        };
        if !allowed_types.iter().any(|t| value_matches_type(value, t)) {
            return Err(SchemaError::validation(
                path,
                format!(
                    "expected type {}, got {}",
                    allowed_types.join("|"),
                    json_type_name(value)
                ),
            ));
        }
    }

    match value {
        Value::Object(map) => {
            if let Some(req_val) = obj.get("required") {
                let reqs = req_val.as_array().ok_or_else(|| {
                    SchemaError::invalid(path, "`required` must be an array of strings")
                })?;
                for req in reqs {
                    let key = req.as_str().ok_or_else(|| {
                        SchemaError::invalid(path, "`required` entries must be strings")
                    })?;
                    if !map.contains_key(key) {
                        return Err(SchemaError::validation(
                            path,
                            format!("missing required property `{key}`"),
                        ));
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            for (key, val) in map {
                let child_path = format!("{path}.{key}");
                if let Some(prop_schema) = props.and_then(|p| p.get(key)) {
                    validate_node(val, prop_schema, root, &child_path, depth + 1)?;
                } else {
                    match obj.get("additionalProperties") {
                        Some(Value::Bool(false)) => {
                            return Err(SchemaError::validation(
                                &child_path,
                                format!("unexpected additional property `{key}`"),
                            ));
                        }
                        Some(additional_schema @ Value::Object(_)) => {
                            validate_node(val, additional_schema, root, &child_path, depth + 1)?;
                        }
                        None | Some(Value::Bool(true)) => {}
                        Some(_) => {
                            return Err(SchemaError::invalid(
                                path,
                                "`additionalProperties` must be a boolean or a schema object",
                            ));
                        }
                    }
                }
            }
        }
        Value::Array(items) => {
            if let Some(min) = obj.get("minItems").and_then(Value::as_u64)
                && (items.len() as u64) < min
            {
                return Err(SchemaError::validation(
                    path,
                    format!(
                        "array length {} is less than `minItems` ({min})",
                        items.len()
                    ),
                ));
            }
            if let Some(max) = obj.get("maxItems").and_then(Value::as_u64)
                && (items.len() as u64) > max
            {
                return Err(SchemaError::validation(
                    path,
                    format!("array length {} exceeds `maxItems` ({max})", items.len()),
                ));
            }
            if let Some(item_schema) = obj.get("items") {
                for (idx, item) in items.iter().enumerate() {
                    validate_node(
                        item,
                        item_schema,
                        root,
                        &format!("{path}[{idx}]"),
                        depth + 1,
                    )?;
                }
            }
        }
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min) = obj.get("minLength").and_then(Value::as_u64)
                && char_len < min
            {
                return Err(SchemaError::validation(
                    path,
                    format!("string length {char_len} is less than `minLength` ({min})"),
                ));
            }
            if let Some(max) = obj.get("maxLength").and_then(Value::as_u64)
                && char_len > max
            {
                return Err(SchemaError::validation(
                    path,
                    format!("string length {char_len} exceeds `maxLength` ({max})"),
                ));
            }
        }
        Value::Number(n) => {
            if let Some(num) = n.as_f64() {
                if let Some(min) = obj.get("minimum").and_then(Value::as_f64)
                    && num < min
                {
                    return Err(SchemaError::validation(
                        path,
                        format!("number {num} is less than `minimum` ({min})"),
                    ));
                }
                if let Some(max) = obj.get("maximum").and_then(Value::as_f64)
                    && num > max
                {
                    return Err(SchemaError::validation(
                        path,
                        format!("number {num} exceeds `maximum` ({max})"),
                    ));
                }
                if let Some(emin) = obj.get("exclusiveMinimum").and_then(Value::as_f64)
                    && num <= emin
                {
                    return Err(SchemaError::validation(
                        path,
                        format!("number {num} must be > `exclusiveMinimum` ({emin})"),
                    ));
                }
                if let Some(emax) = obj.get("exclusiveMaximum").and_then(Value::as_f64)
                    && num >= emax
                {
                    return Err(SchemaError::validation(
                        path,
                        format!("number {num} must be < `exclusiveMaximum` ({emax})"),
                    ));
                }
            }
        }
        Value::Bool(_) | Value::Null => {}
    }

    Ok(())
}

fn value_matches_type(value: &Value, expected: &str) -> bool {
    match expected {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => {
            value.as_i64().is_some()
                || value.as_u64().is_some()
                || value
                    .as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        _ => false,
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            x == y || (x.as_f64().is_some() && x.as_f64() == y.as_f64())
        }
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Structural sanity check: every GBNF output starts with `root ::=`, has no NUL bytes,
    /// defines valid `[a-z0-9-]+` rule names, and defines every non-terminal referenced on RHS.
    fn assert_gbnf_well_formed(gbnf: &str) {
        assert!(!gbnf.contains('\0'), "GBNF must never contain NUL bytes");
        let mut defined = BTreeSet::new();
        let mut rhs_list = Vec::new();
        for line in gbnf.lines().filter(|l| !l.trim().is_empty()) {
            let (lhs, rhs) = line
                .split_once("::=")
                .unwrap_or_else(|| panic!("invalid GBNF rule line: {line:?}"));
            let name = lhs.trim();
            assert!(!name.is_empty(), "empty rule name in {line:?}");
            assert!(
                name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'),
                "invalid GBNF rule name {name:?}"
            );
            assert!(
                defined.insert(name.to_owned()),
                "duplicate GBNF rule {name:?}"
            );
            rhs_list.push(rhs.to_owned());
        }
        assert!(
            defined.contains(ROOT_RULE),
            "missing `root` rule in:\n{gbnf}"
        );

        // Scan unquoted/non-charclass tokens on RHS and confirm every identifier is defined.
        for rhs in &rhs_list {
            let mut chars = rhs.chars().peekable();
            while let Some(ch) = chars.next() {
                match ch {
                    '"' => {
                        while let Some(c) = chars.next() {
                            if c == '\\' {
                                let _ = chars.next();
                            } else if c == '"' {
                                break;
                            }
                        }
                    }
                    '[' => {
                        while let Some(c) = chars.next() {
                            if c == '\\' {
                                let _ = chars.next();
                            } else if c == ']' {
                                break;
                            }
                        }
                    }
                    '{' => {
                        for c in chars.by_ref() {
                            if c == '}' {
                                break;
                            }
                        }
                    }
                    c if c.is_ascii_alphabetic() => {
                        let mut ident = String::from(c);
                        while let Some(&next) = chars.peek() {
                            if next.is_ascii_alphanumeric() || next == '-' {
                                ident.push(next);
                                chars.next();
                            } else {
                                break;
                            }
                        }
                        assert!(
                            defined.contains(&ident),
                            "undefined GBNF non-terminal `{ident}` in:\n{gbnf}"
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn compiles_primitives_booleans_integers_numbers_strings_null_and_type_unions() {
        let bool_g = json_schema_to_gbnf(&json!({"type": "boolean"})).unwrap();
        assert_gbnf_well_formed(&bool_g);
        assert!(bool_g.contains("root ::= boolean"));
        assert!(bool_g.contains("boolean ::= (\"true\" | \"false\") space"));

        let int_g = json_schema_to_gbnf(&json!({"type": "integer"})).unwrap();
        assert_gbnf_well_formed(&int_g);
        assert!(int_g.contains("root ::= integer"));
        assert!(int_g.contains("integer ::="));

        let num_g = json_schema_to_gbnf(&json!({"type": "number"})).unwrap();
        assert_gbnf_well_formed(&num_g);
        assert!(num_g.contains("root ::= number"));

        let str_g =
            json_schema_to_gbnf(&json!({"type": "string", "minLength": 1, "maxLength": 128}))
                .unwrap();
        assert_gbnf_well_formed(&str_g);
        assert!(str_g.contains("char{1,128}"));

        let nullable = json_schema_to_gbnf(&json!({"type": ["string", "null"]})).unwrap();
        assert_gbnf_well_formed(&nullable);
        assert!(nullable.contains("root ::= (string | null)"));
        assert!(parse_and_validate_json("\"hello\"", &json!({"type": ["string", "null"]})).is_ok());
        assert!(parse_and_validate_json("null", &json!({"type": ["string", "null"]})).is_ok());
        assert!(parse_and_validate_json("42", &json!({"type": ["string", "null"]})).is_err());
    }

    #[test]
    fn compiles_enums_and_const_with_special_character_escaping() {
        let schema = json!({
            "type": "string",
            "enum": ["pass", "retry", "needs \"quote\" & \\slash"]
        });
        let gbnf = json_schema_to_gbnf(&schema).unwrap();
        assert_gbnf_well_formed(&gbnf);
        assert!(gbnf.contains("\"\\\"pass\\\"\" space"));
        assert!(gbnf.contains("\"\\\"retry\\\"\" space"));
        assert!(parse_and_validate_json("\"pass\"", &schema).is_ok());
        assert!(parse_and_validate_json("\"unknown\"", &schema).is_err());

        let mixed_enum = json!({"enum": [1, 2, true, null]});
        let mixed_g = json_schema_to_gbnf(&mixed_enum).unwrap();
        assert_gbnf_well_formed(&mixed_g);
        assert!(mixed_g.contains("\"1\" space | \"2\" space | \"true\" space | \"null\" space"));

        let const_schema = json!({"const": "v1"});
        let const_g = json_schema_to_gbnf(&const_schema).unwrap();
        assert_gbnf_well_formed(&const_g);
        assert!(parse_and_validate_json("\"v1\"", &const_schema).is_ok());
        assert!(parse_and_validate_json("\"v2\"", &const_schema).is_err());
    }

    #[test]
    fn compiles_and_validates_judge_schema() {
        // Judge schema: {extra_fingers: bool, broken_text: bool, ok: bool, reason: string}
        let judge_schema = json!({
            "type": "object",
            "properties": {
                "extra_fingers": { "type": "boolean" },
                "broken_text": { "type": "boolean" },
                "ok": { "type": "boolean" },
                "reason": { "type": "string" }
            },
            "required": ["extra_fingers", "broken_text", "ok", "reason"],
            "additionalProperties": false
        });

        let gbnf = json_schema_to_gbnf(&judge_schema).unwrap();
        assert_gbnf_well_formed(&gbnf);
        assert!(gbnf.contains("\"\\\"extra_fingers\\\"\" \":\" space boolean"));
        assert!(gbnf.contains("\"\\\"broken_text\\\"\" \":\" space boolean"));
        assert!(gbnf.contains("\"\\\"ok\\\"\" \":\" space boolean"));
        assert!(gbnf.contains("\"\\\"reason\\\"\" \":\" space string"));
        // Verify exact required field emission order in `root`.
        let root_line = gbnf.lines().next().unwrap();
        let idx_ef = root_line.find("prop-extra-fingers").unwrap();
        let idx_bt = root_line.find("prop-broken-text").unwrap();
        let idx_ok = root_line.find("prop-ok").unwrap();
        let idx_rs = root_line.find("prop-reason").unwrap();
        assert!(idx_ef < idx_bt && idx_bt < idx_ok && idx_ok < idx_rs);

        // Valid judge JSON output passes validation.
        let valid_out = r#"{"extra_fingers": false, "broken_text": false, "ok": true, "reason": "hands and sign text are clean"}"#;
        let parsed = parse_and_validate_json(valid_out, &judge_schema).unwrap();
        assert_eq!(parsed["ok"], json!(true));
        assert_eq!(parsed["extra_fingers"], json!(false));

        // Missing required key, extra key, wrong field type, and truncated JSON all fail.
        assert!(
            parse_and_validate_json(r#"{"extra_fingers": false, "ok": true}"#, &judge_schema)
                .is_err()
        );
        assert!(parse_and_validate_json(
            r#"{"extra_fingers": false, "broken_text": false, "ok": true, "reason": "ok", "extra": 1}"#,
            &judge_schema
        ).is_err());
        assert!(
            parse_and_validate_json(
                r#"{"extra_fingers": "no", "broken_text": false, "ok": true, "reason": "ok"}"#,
                &judge_schema
            )
            .is_err()
        );
        assert!(parse_and_validate_json(r#"{"extra_fingers": false"#, &judge_schema).is_err());
    }

    #[test]
    fn compiles_nested_objects_optional_properties_and_additional_properties() {
        let schema = json!({
            "type": "object",
            "properties": {
                "route": {
                    "type": "object",
                    "properties": {
                        "tool": { "type": "string" },
                        "confidence": { "type": "number" },
                        "fallback": { "type": ["string", "null"] }
                    },
                    "required": ["tool", "confidence"],
                    "additionalProperties": false
                },
                "notes": { "type": "string" },
                "retries": { "type": "integer" }
            },
            "required": ["route"],
            "additionalProperties": { "type": "string" }
        });
        let gbnf = json_schema_to_gbnf(&schema).unwrap();
        assert_gbnf_well_formed(&gbnf);

        // Required + optional + typed additional property all validate cleanly.
        assert!(parse_and_validate_json(
            r#"{"route": {"tool": "flux-2/image", "confidence": 0.95}, "notes": "clean", "custom_tag": "portrait"}"#,
            &schema
        ).is_ok());
        // Additional property violating `{ "type": "string" }` is rejected.
        assert!(
            parse_and_validate_json(
                r#"{"route": {"tool": "flux-2/image", "confidence": 0.95}, "custom_tag": 123}"#,
                &schema
            )
            .is_err()
        );
        // Nested object forbids additional properties.
        assert!(
            parse_and_validate_json(
                r#"{"route": {"tool": "flux-2/image", "confidence": 0.95, "bogus": true}}"#,
                &schema
            )
            .is_err()
        );
    }

    #[test]
    fn compiles_arrays_bounded_and_of_objects_and_local_refs() {
        let schema = json!({
            "$defs": {
                "issue": {
                    "type": "object",
                    "properties": {
                        "kind": { "enum": ["anatomy", "text", "artifact"] },
                        "severity": { "type": "integer", "minimum": 1, "maximum": 5 }
                    },
                    "required": ["kind", "severity"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "issues": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/issue" },
                    "minItems": 0,
                    "maxItems": 4
                }
            },
            "required": ["issues"],
            "additionalProperties": false
        });
        let gbnf = json_schema_to_gbnf(&schema).unwrap();
        assert_gbnf_well_formed(&gbnf);

        assert!(parse_and_validate_json(r#"{"issues": []}"#, &schema).is_ok());
        assert!(
            parse_and_validate_json(
                r#"{"issues": [{"kind": "anatomy", "severity": 4}]}"#,
                &schema
            )
            .is_ok()
        );
        // Severity above maximum fails validation.
        assert!(
            parse_and_validate_json(
                r#"{"issues": [{"kind": "anatomy", "severity": 9}]}"#,
                &schema
            )
            .is_err()
        );
        // Exceeding maxItems fails validation.
        assert!(
            parse_and_validate_json(
                r#"{"issues": [
                {"kind": "anatomy", "severity": 1},
                {"kind": "text", "severity": 2},
                {"kind": "artifact", "severity": 3},
                {"kind": "anatomy", "severity": 4},
                {"kind": "text", "severity": 5}
            ]}"#,
                &schema
            )
            .is_err()
        );

        // Non-zero exact bounded array.
        let fixed_arr =
            json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2});
        let fixed_g = json_schema_to_gbnf(&fixed_arr).unwrap();
        assert_gbnf_well_formed(&fixed_g);
        assert!(parse_and_validate_json("[1, 2]", &fixed_arr).is_ok());
        assert!(parse_and_validate_json("[1]", &fixed_arr).is_err());
    }

    #[test]
    fn compiles_any_of_and_one_of() {
        let schema = json!({
            "anyOf": [
                { "type": "object", "properties": { "ok": { "const": true } }, "required": ["ok"], "additionalProperties": false },
                { "type": "object", "properties": { "ok": { "const": false }, "error": { "type": "string" } }, "required": ["ok", "error"], "additionalProperties": false }
            ]
        });
        let gbnf = json_schema_to_gbnf(&schema).unwrap();
        assert_gbnf_well_formed(&gbnf);
        assert!(parse_and_validate_json(r#"{"ok": true}"#, &schema).is_ok());
        assert!(
            parse_and_validate_json(r#"{"ok": false, "error": "extra finger"}"#, &schema).is_ok()
        );
        assert!(parse_and_validate_json(r#"{"ok": false}"#, &schema).is_err());
    }

    #[test]
    fn refuses_invalid_schemas() {
        for bad in [
            json!(null),
            json!(true),
            json!(42),
            json!("object"),
            json!([]),
            json!({"type": "widget"}),
            json!({"type": 123}),
            json!({"type": []}),
            json!({"enum": []}),
            json!({"enum": "not-array"}),
            json!({"anyOf": []}),
            json!({"oneOf": []}),
            json!({"type": "object", "properties": "not-an-object"}),
            json!({"type": "object", "required": "ok"}),
            json!({"type": "object", "required": [123]}),
            json!({"type": "object", "additionalProperties": "invalid"}),
            json!({"type": "array", "minItems": 5, "maxItems": 2}),
            json!({"type": "string", "minLength": 10, "maxLength": 4}),
            json!({"$ref": "https://example.com/schema.json"}),
            json!({"$ref": "#/$defs/does_not_exist"}),
            json!({"not_a_schema_key": "value"}),
        ] {
            assert!(
                json_schema_to_gbnf(&bad).is_err(),
                "expected invalid schema refusal for {bad}"
            );
        }

        // Deeply nested schema beyond MAX_SCHEMA_DEPTH is refused cleanly.
        let mut deep = json!({"type": "string"});
        for _ in 0..(MAX_SCHEMA_DEPTH + 4) {
            deep = json!({"type": "array", "items": deep});
        }
        assert!(json_schema_to_gbnf(&deep).is_err());
    }

    #[test]
    fn refuses_unguarded_ref_cycles_and_allows_guarded_structural_recursion() {
        // 1. Direct root self-cycle `{"$ref": "#"}` must be refused.
        let root_cycle = json!({"$ref": "#"});
        let err = json_schema_to_gbnf(&root_cycle).expect_err("direct self-cycle must fail");
        assert!(
            err.to_string().contains("unguarded cyclic `$ref`"),
            "unexpected error: {err}"
        );

        // 2. Mutual alias cycle `a -> b -> a` with zero intervening tokens must be refused.
        let mutual_cycle = json!({
            "$defs": {
                "a": { "$ref": "#/$defs/b" },
                "b": { "$ref": "#/$defs/a" }
            },
            "$ref": "#/$defs/a"
        });
        let err = json_schema_to_gbnf(&mutual_cycle).expect_err("a -> b -> a cycle must fail");
        assert!(
            err.to_string().contains("unguarded cyclic `$ref`"),
            "unexpected error: {err}"
        );

        // 3. Left-recursive `anyOf` cycle with no leading terminal token must be refused.
        let any_of_cycle = json!({
            "$defs": {
                "a": { "anyOf": [{ "$ref": "#/$defs/a" }, { "type": "string" }] }
            },
            "$ref": "#/$defs/a"
        });
        let err =
            json_schema_to_gbnf(&any_of_cycle).expect_err("left-recursive anyOf cycle must fail");
        assert!(
            err.to_string().contains("unguarded cyclic `$ref`"),
            "unexpected error: {err}"
        );

        // 4. Guarded structural object recursion (`node -> object -> next: $ref node`) succeeds.
        let linked_list = json!({
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "value": { "type": "string" },
                        "next": { "anyOf": [{ "$ref": "#/$defs/node" }, { "type": "null" }] }
                    },
                    "required": ["value", "next"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/node"
        });
        let list_gbnf =
            json_schema_to_gbnf(&linked_list).expect("guarded object recursion compiles");
        assert_gbnf_well_formed(&list_gbnf);
        assert!(
            parse_and_validate_json(
                r#"{"value":"a","next":{"value":"b","next":null}}"#,
                &linked_list
            )
            .is_ok()
        );
        assert!(parse_and_validate_json(r#"{"value":"a","next":123}"#, &linked_list).is_err());

        // 5. Guarded structural array recursion (`tree -> array -> items: $ref tree`) succeeds.
        let nested_tree = json!({
            "$defs": {
                "tree": {
                    "type": "array",
                    "items": { "anyOf": [{ "$ref": "#/$defs/tree" }, { "type": "integer" }] }
                }
            },
            "$ref": "#/$defs/tree"
        });
        let tree_gbnf =
            json_schema_to_gbnf(&nested_tree).expect("guarded array recursion compiles");
        assert_gbnf_well_formed(&tree_gbnf);
        assert!(parse_and_validate_json("[1, [2, [3]], []]", &nested_tree).is_ok());
        assert!(parse_and_validate_json(r#"[1, ["bad"]]"#, &nested_tree).is_err());
    }

    #[test]
    fn empty_string_bounds_emit_empty_literal_without_char_zero() {
        for schema in [
            json!({"type": "string", "minLength": 0, "maxLength": 0}),
            json!({"type": "string", "maxLength": 0}),
        ] {
            let gbnf = json_schema_to_gbnf(&schema).expect("empty-string schema compiles");
            assert_gbnf_well_formed(&gbnf);
            assert!(
                gbnf.contains("root ::= \"\\\"\\\"\" space"),
                "expected empty JSON string literal, got:\n{gbnf}"
            );
            assert!(
                !gbnf.contains("char{0}"),
                "must not emit `char{{0}}`, got:\n{gbnf}"
            );
            assert!(parse_and_validate_json("\"\"", &schema).is_ok());
            assert!(parse_and_validate_json("\"a\"", &schema).is_err());
        }
    }
}
