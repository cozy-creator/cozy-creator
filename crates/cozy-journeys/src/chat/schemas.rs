//! Questions whose answer must fit a JSON schema, and a check of that which shares nothing with the engine's own.
use std::cmp::Ordering;

use serde_json::{Value, json};

pub(super) struct Case {
    pub(super) id: &'static str,
    pub(super) ask: &'static str,
    /// What a right answer holds.
    pub(super) wants: &'static [&'static str],
    pub(super) schema: Value,
}

/// Every property required, and no others.
pub(super) fn object(properties: Value) -> Value {
    let names: Vec<&String> = properties
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, _)| name)
        .collect();
    json!({"type": "object", "required": names, "additionalProperties": false, "properties": properties})
}

pub(super) fn cases() -> Vec<Case> {
    let list = |of: Value| json!({"type": "array", "items": of});
    let or_null = |kind: &str| json!({"anyOf": [{"type": kind}, {"type": "null"}]});
    let (text, whole, number) = (
        json!({"type": "string"}),
        json!({"type": "integer"}),
        json!({"type": "number"}),
    );
    vec![
        Case {
            id: "recipe",
            ask: "Give me a simple recipe for pancakes for four people.",
            wants: &["flour"],
            schema: object(json!({
                "name": text, "serves": whole, "difficulty": {"enum": ["easy", "medium", "hard"]},
                "ingredients": list(object(json!({"item": text, "amount": number, "unit": {"enum": ["g", "ml", "piece", "tsp", "tbsp"]}}))),
                "steps": list(text.clone()),
            })),
        },
        Case {
            id: "ticket",
            ask: "A customer writes: 'My order 48213 arrived with a cracked screen, I need a replacement before Friday!' Turn this into a support ticket.",
            wants: &["48213", "damaged"],
            schema: object(json!({
                "order": whole, "priority": {"enum": ["low", "normal", "urgent"]},
                "category": {"enum": ["damaged", "late", "refund", "other"]},
                "customer": object(json!({"mood": {"enum": ["calm", "upset"]}, "wants": text})), "tags": list(text.clone()),
            })),
        },
        Case {
            id: "people",
            ask: "Extract the people from: 'Marta, 34, a nurse from Lisbon, met Jon, a 41-year-old baker, and their friend Ade.'",
            wants: &["Marta", "34", "Jon", "41", "Ade", "null"],
            schema: object(
                json!({"people": list(object(json!({"name": text, "age": or_null("integer"), "job": or_null("string")})))}),
            ),
        },
        Case {
            id: "proverbs",
            ask: "Dame tres refranes españoles con su significado.",
            wants: &[],
            schema: json!({"type": "array", "minItems": 3, "maxItems": 3, "items": object(json!({"refran": text, "significado": text}))}),
        },
        Case {
            id: "tree",
            ask: "Draw up a small family tree of the Greek gods, from Cronus down to the children of Zeus.",
            wants: &["Cronus", "Zeus"],
            schema: json!({"$ref": "#/$defs/god", "$defs": {"god": object(json!({"name": text, "children": list(json!({"$ref": "#/$defs/god"}))}))}}),
        },
        Case {
            id: "review",
            ask: "Review a cheap pair of headphones that sounds great but breaks quickly.",
            wants: &[],
            schema: object(json!({
                "title": {"type": "string", "maxLength": 40}, "stars": {"type": "integer", "minimum": 1, "maximum": 5},
                "pros": {"type": "array", "items": text, "minItems": 1, "maxItems": 3},
            })),
        },
    ]
}

/// Where `value` breaks `schema`: each rule is looked at by itself, whatever stands beside it, and one
/// this doesn't know is a fault too.
pub(super) fn breaks(value: &Value, schema: &Value, root: &Value, at: &str) -> Vec<String> {
    let mut wrong = vec![];
    for (key, rule) in schema.as_object().into_iter().flatten() {
        let over = |size: Option<usize>| size.is_some_and(|size| rule.as_u64() < Some(size as u64));
        let under =
            |size: Option<usize>| size.is_some_and(|size| rule.as_u64() > Some(size as u64));
        let is = |order: &[Ordering]| compare(value, rule).is_none_or(|is| order.contains(&is));
        let (text, items, held) = (
            value.as_str().map(|text| text.chars().count()),
            value.as_array().map(Vec::len),
            value.as_object().map(|held| held.len()),
        );
        let holds = match key.as_str() {
            "$schema" | "$defs" | "title" | "description" => true,
            "$ref" => {
                let to = rule
                    .as_str()
                    .and_then(|to| root.pointer(to.trim_start_matches('#')));
                wrong.extend(to.map_or_else(
                    || vec![format!("{at}: there is no {rule}")],
                    |rules| breaks(value, rules, root, at),
                ));
                true
            }
            "anyOf" => {
                let mut any = rule.as_array().into_iter().flatten();
                any.any(|rules| breaks(value, rules, root, at).is_empty())
            }
            "enum" => rule.as_array().is_some_and(|all| all.contains(value)),
            "const" => rule == value,
            "type" => match rule.as_array() {
                Some(any) => any.iter().any(|kind| is_a(value, kind)),
                None => is_a(value, rule),
            },
            "minimum" => is(&[Ordering::Greater, Ordering::Equal]),
            "maximum" => is(&[Ordering::Less, Ordering::Equal]),
            "exclusiveMinimum" => is(&[Ordering::Greater]),
            "exclusiveMaximum" => is(&[Ordering::Less]),
            "minLength" => !under(text),
            "maxLength" => !over(text),
            "minItems" => !under(items),
            "maxItems" => !over(items),
            "minProperties" => !under(held),
            "maxProperties" => !over(held),
            "items" => {
                for (n, item) in value.as_array().into_iter().flatten().enumerate() {
                    wrong.extend(breaks(item, rule, root, &format!("{at}[{n}]")));
                }
                true
            }
            "properties" => {
                for (name, rules) in rule.as_object().into_iter().flatten() {
                    if let Some(item) = value.get(name) {
                        wrong.extend(breaks(item, rules, root, &format!("{at}.{name}")));
                    }
                }
                true
            }
            "additionalProperties" => {
                let named = |name: &String| schema["properties"].get(name).is_some();
                let held = value.as_object().into_iter().flatten();
                for (name, item) in held.filter(|(name, _)| !named(name)) {
                    if rule == false {
                        wrong.push(format!("{at}.{name} isn't in the schema"));
                    } else {
                        wrong.extend(breaks(item, rule, root, &format!("{at}.{name}")));
                    }
                }
                true
            }
            "required" => {
                let mut names = rule
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str);
                !value.is_object() || names.all(|name| value.get(name).is_some())
            }
            _ => false,
        };
        if !holds {
            wrong.push(format!("{at} is {value}, against its '{key}': {rule}"));
        }
    }
    wrong
}

fn is_a(value: &Value, kind: &Value) -> bool {
    match kind.as_str().unwrap_or_default() {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    }
}

/// Which of two numbers is greater; nothing for other values. A whole number is never rounded.
fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    let whole = |n: &Value| n.as_i64().map(i128::from).or(n.as_u64().map(i128::from));
    match (whole(a), whole(b)) {
        (Some(a), Some(b)) => Some(a.cmp(&b)),
        (Some(a), None) => {
            let b = b.as_f64()?;
            // Past 2^53 an `f64` is whole itself, and before that it holds every whole number.
            if b.abs() < 9_007_199_254_740_992.0 {
                (a as f64).partial_cmp(&b)
            } else {
                Some(a.cmp(&(b as i128)))
            }
        }
        (None, Some(_)) => compare(b, a).map(Ordering::reverse),
        (None, None) => a.as_f64()?.partial_cmp(&b.as_f64()?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A schema, an answer that breaks it, and any that fits.
    #[test]
    fn every_rule_is_looked_at() {
        for row in [
            r#"{"type":"integer","enum":[1,5],"minimum":3} | 1 | 5"#,
            r#"{"type":"string","enum":["a","abc"],"minLength":2} | "a" | "abc""#,
            r#"{"type":"object","const":{},"required":["name"]} | {}"#,
            r#"{"type":"integer","maximum":18014398509481984} | 18014398509481985 | 18014398509481984"#,
            r#"{"minimum":-9007199254740993} | -9007199254740994 | -9007199254740993"#,
            r#"{"exclusiveMaximum":2.5} | 2.5 | 2"#,
            r#"{"type":["string","null"],"maxLength":1} | "éé" | null"#,
            r##"{"$ref":"#/$defs/a","maxItems":1,"$defs":{"a":{"items":{"type":"null"}}}} | [1] | [null]"##,
            r#"{"anyOf":[{"type":"integer"},{"type":"null"}],"maximum":3} | 4 | 3"#,
            r#"{"properties":{"a":{"const":1}},"additionalProperties":false} | {"b":1} | {"a":1}"#,
            r#"{"additionalProperties":{"type":"null"},"minProperties":1} | {"a":1} | {"a":null}"#,
            r#"{"multipleOf":2} | 3"#,
        ] {
            let mut row = row
                .split(" | ")
                .map(|part| serde_json::from_str::<Value>(part).unwrap());
            let (schema, bad) = (row.next().unwrap(), row.next().unwrap());
            assert!(!breaks(&bad, &schema, &schema, "$").is_empty(), "{schema}");
            for good in row {
                let wrong = breaks(&good, &schema, &schema, "$");
                assert!(wrong.is_empty(), "{schema}: {wrong:?}");
            }
        }
    }
}
