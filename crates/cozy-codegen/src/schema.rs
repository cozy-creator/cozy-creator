//! Language-agnostic wire type IR resolved from `cozy_plugin_spec::InputFieldSpec`.

use cozy_plugin_spec::{DefaultValue, FieldConstraint, FieldType, FieldWire, InputFieldSpec};
use serde_json::Value;

/// Literal wire value in a constrained choice union.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LiteralVal {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Null,
}

/// One field inside a structured wire object type (`{"fields": [...]}`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ObjectField {
    pub(crate) name: String,
    pub(crate) ty: TypeExpr,
    pub(crate) required: bool,
}

/// Resolved language-agnostic wire type expression.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TypeExpr {
    String,
    Bool,
    Int,
    Float,
    Null,
    Json,
    Media,
    Prompt,
    Literal(Vec<LiteralVal>),
    Union(Vec<TypeExpr>),
    List(Box<TypeExpr>),
    Map {
        key: Box<TypeExpr>,
        value: Box<TypeExpr>,
    },
    Object {
        name: Option<String>,
        media: bool,
        fields: Vec<ObjectField>,
    },
}

/// Resolve the canonical wire [`TypeExpr`] for one [`InputFieldSpec`].
pub(crate) fn resolve_field_type(field: &InputFieldSpec) -> Result<TypeExpr, String> {
    if let Some(raw_json) = field.type_json {
        let value: Value = serde_json::from_str(raw_json)
            .map_err(|e| format!("invalid type_json on field `{}`: {e}", field.name))?;
        return parse_type_json(&value, field.name);
    }

    let base = resolve_rust_field_type(field);
    let nullable = field.wire == FieldWire::Omissible
        || (!field.required && matches!(field.default, Some(DefaultValue::Null)));
    if nullable {
        Ok(with_null(base))
    } else {
        Ok(base)
    }
}

fn resolve_rust_field_type(field: &InputFieldSpec) -> TypeExpr {
    for c in field.constraints {
        match (*c, field.ty) {
            (FieldConstraint::ChoicesStr(choices), FieldType::String) => {
                return TypeExpr::Literal(
                    choices
                        .iter()
                        .map(|&s| LiteralVal::Str(s.to_owned()))
                        .collect(),
                );
            }
            (FieldConstraint::ChoicesStr(choices), FieldType::List(inner))
                if matches!(*inner, FieldType::String) =>
            {
                return TypeExpr::List(Box::new(TypeExpr::Literal(
                    choices
                        .iter()
                        .map(|&s| LiteralVal::Str(s.to_owned()))
                        .collect(),
                )));
            }
            (FieldConstraint::ChoicesI64(choices), FieldType::I64 | FieldType::U64) => {
                return TypeExpr::Literal(choices.iter().map(|&n| LiteralVal::Int(n)).collect());
            }
            (FieldConstraint::ChoicesI64(choices), FieldType::List(inner))
                if matches!(*inner, FieldType::I64 | FieldType::U64) =>
            {
                return TypeExpr::List(Box::new(TypeExpr::Literal(
                    choices.iter().map(|&n| LiteralVal::Int(n)).collect(),
                )));
            }
            _ => {}
        }
    }

    resolve_raw_field_type(field.ty)
}

fn resolve_raw_field_type(ty: FieldType) -> TypeExpr {
    match ty {
        FieldType::String | FieldType::AspectRatio => TypeExpr::String,
        FieldType::Bool => TypeExpr::Bool,
        FieldType::I64 | FieldType::U64 | FieldType::Seed => TypeExpr::Int,
        FieldType::F64 => TypeExpr::Float,
        FieldType::Prompt => TypeExpr::Prompt,
        FieldType::ImageFormat => TypeExpr::Literal(vec![
            LiteralVal::Str("png".to_owned()),
            LiteralVal::Str("webp".to_owned()),
            LiteralVal::Str("jpeg".to_owned()),
        ]),
        FieldType::StagedMedia(_) => TypeExpr::Media,
        FieldType::List(inner) => TypeExpr::List(Box::new(resolve_raw_field_type(*inner))),
        FieldType::MapStringToF64List => TypeExpr::Map {
            key: Box::new(TypeExpr::String),
            value: Box::new(TypeExpr::List(Box::new(TypeExpr::Float))),
        },
        FieldType::Json => TypeExpr::Json,
    }
}

fn with_null(ty: TypeExpr) -> TypeExpr {
    match ty {
        TypeExpr::Null => TypeExpr::Null,
        TypeExpr::Union(mut arms) => {
            if !arms.contains(&TypeExpr::Null) {
                arms.push(TypeExpr::Null);
            }
            TypeExpr::Union(arms)
        }
        other => TypeExpr::Union(vec![other, TypeExpr::Null]),
    }
}

fn parse_type_json(value: &Value, context: &str) -> Result<TypeExpr, String> {
    match value {
        Value::String(s) => match s.as_str() {
            "str" => Ok(TypeExpr::String),
            "bool" => Ok(TypeExpr::Bool),
            "int" => Ok(TypeExpr::Int),
            "float" => Ok(TypeExpr::Float),
            "null" => Ok(TypeExpr::Null),
            "any" | "json" => Ok(TypeExpr::Json),
            other => Err(format!(
                "unknown primitive wire type `{other}` in `{context}`"
            )),
        },
        Value::Object(map) => {
            if let Some(items) = map.get("literal").and_then(Value::as_array) {
                let mut lits = Vec::with_capacity(items.len());
                for item in items {
                    let lit = match item {
                        Value::String(s) => LiteralVal::Str(s.clone()),
                        Value::Bool(b) => LiteralVal::Bool(*b),
                        Value::Null => LiteralVal::Null,
                        Value::Number(n) => {
                            if let Some(i) = n.as_i64() {
                                LiteralVal::Int(i)
                            } else if let Some(f) = n.as_f64() {
                                LiteralVal::Float(f)
                            } else {
                                return Err(format!(
                                    "unsupported numeric literal `{n}` in `{context}`"
                                ));
                            }
                        }
                        other => {
                            return Err(format!(
                                "unsupported literal item `{other}` in `{context}`"
                            ));
                        }
                    };
                    lits.push(lit);
                }
                return Ok(TypeExpr::Literal(lits));
            }

            if let Some(arms) = map.get("union").and_then(Value::as_array) {
                let mut parsed = Vec::with_capacity(arms.len());
                for arm in arms {
                    let ty = parse_type_json(arm, context)?;
                    if !parsed.contains(&ty) {
                        parsed.push(ty);
                    }
                }
                return Ok(TypeExpr::Union(parsed));
            }

            if let Some(inner) = map.get("list") {
                return Ok(TypeExpr::List(Box::new(parse_type_json(inner, context)?)));
            }

            if let Some(map_obj) = map.get("map").and_then(Value::as_object) {
                let key = map_obj
                    .get("key")
                    .ok_or_else(|| format!("map missing `key` in `{context}`"))?;
                let val = map_obj
                    .get("value")
                    .ok_or_else(|| format!("map missing `value` in `{context}`"))?;
                return Ok(TypeExpr::Map {
                    key: Box::new(parse_type_json(key, context)?),
                    value: Box::new(parse_type_json(val, context)?),
                });
            }

            if map.contains_key("asset") {
                return Ok(TypeExpr::Media);
            }

            if map.contains_key("prompt") {
                return Ok(TypeExpr::Prompt);
            }

            if let Some(input_kind) = map.get("input").and_then(Value::as_str) {
                return match input_kind {
                    "aspect_ratio" => Ok(TypeExpr::String),
                    "seed" => Ok(TypeExpr::Int),
                    _ => Ok(TypeExpr::Json),
                };
            }

            if let Some(pickup) = map.get("pickup").and_then(Value::as_object) {
                let fields_arr = pickup
                    .get("fields")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("pickup missing `fields` in `{context}`"))?;
                let fields = parse_object_fields(fields_arr, context)?;
                return Ok(TypeExpr::Object {
                    name: Some("Pickup".to_owned()),
                    media: false,
                    fields,
                });
            }

            if let Some(fields_arr) = map.get("fields").and_then(Value::as_array) {
                let fields = parse_object_fields(fields_arr, context)?;
                let name = map
                    .get("name")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let media = map.contains_key("media");
                return Ok(TypeExpr::Object {
                    name,
                    media,
                    fields,
                });
            }

            Err(format!(
                "unsupported type_json object `{value}` in `{context}`"
            ))
        }
        other => Err(format!("unsupported type_json `{other}` in `{context}`")),
    }
}

fn parse_object_fields(arr: &[Value], context: &str) -> Result<Vec<ObjectField>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("field entry must be object in `{context}`"))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("field entry missing `name` in `{context}`"))?
            .to_owned();
        let ty_val = obj
            .get("type")
            .ok_or_else(|| format!("field `{name}` missing `type` in `{context}`"))?;
        let field_ctx = format!("{context}.{name}");
        let ty = parse_type_json(ty_val, &field_ctx)?;
        let wire = obj.get("wire").and_then(Value::as_str);
        let has_default = obj.contains_key("default");
        let required = !matches!(wire, Some("optional" | "omissible")) && !has_default;
        out.push(ObjectField { name, ty, required });
    }
    Ok(out)
}
