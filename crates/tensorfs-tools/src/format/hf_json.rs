//! HuggingFace-compatible `config.json` formatting for offline export and table metadata
//! extraction (`tensorfs-tools` only; runtime crates never serialize configs back to HF text).

use super::{Config, ConfigValue};

/// A config as the Diffusers and Transformers writers write one, `json.dumps(config, indent=2,
/// sort_keys=True) + "\n"`, with Python's float spelling (`1e-05`, `1.0`).
pub fn config_json(config: &Config) -> Vec<u8> {
    let mut out = String::new();
    map(&mut out, config, 0);
    out.push('\n');
    out.into_bytes()
}

fn map(out: &mut String, m: &Config, depth: usize) {
    let mut sorted: Vec<_> = m.iter().collect();
    sorted.sort_by_key(|(k, _)| *k);
    nested(out, '{', '}', depth, sorted.into_iter(), |out, (k, v)| {
        out.push_str(&serde_json::to_string(k).expect("a string serializes"));
        out.push_str(": ");
        value(out, v, depth + 1);
    });
}

fn nested<T>(
    out: &mut String,
    open: char,
    close: char,
    depth: usize,
    items: impl ExactSizeIterator<Item = T>,
    mut each: impl FnMut(&mut String, T),
) {
    out.push(open);
    let empty = items.len() == 0;
    for (i, item) in items.enumerate() {
        out.push_str(if i == 0 { "\n" } else { ",\n" });
        out.push_str(&"  ".repeat(depth + 1));
        each(out, item);
    }
    if !empty {
        out.push('\n');
        out.push_str(&"  ".repeat(depth));
    }
    out.push(close);
}

fn value(out: &mut String, v: &ConfigValue, depth: usize) {
    match v {
        ConfigValue::Number(n) if n.is_f64() => {
            out.push_str(&python_float(n.as_f64().expect("a float")))
        }
        ConfigValue::Array(l) => nested(out, '[', ']', depth, l.iter(), |out, v| {
            value(out, v, depth + 1)
        }),
        ConfigValue::Object(m) => map(out, m, depth),
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// Python's `repr` of a finite float: the shortest round-trip digits (ryu's, the closest of them),
/// positional for decimal exponents -4 through 15, else `d.ddde±XX`.
fn python_float(f: f64) -> String {
    let ryu = serde_json::to_string(&f).expect("a finite float");
    let (sign, ryu) = ryu
        .strip_prefix('-')
        .map_or(("", ryu.as_str()), |r| ("-", r));
    let (mantissa, exp) = ryu.split_once('e').unwrap_or((ryu, "0"));
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all = format!("{int}{frac}");
    let digits = all.trim_start_matches('0').trim_end_matches('0');
    if digits.is_empty() {
        return format!("{sign}0.0");
    }
    let lead = (all.len() - all.trim_start_matches('0').len()) as i32;
    let exp = exp.parse::<i32>().expect("an integer exponent") + int.len() as i32 - 1 - lead;
    if (-4..16).contains(&exp) {
        let point = exp + 1;
        if point <= 0 {
            return format!("{sign}0.{}{digits}", "0".repeat(-point as usize));
        }
        let point = point as usize;
        return match digits.len() <= point {
            true => format!("{sign}{digits}{}.0", "0".repeat(point - digits.len())),
            false => format!("{sign}{}.{}", &digits[..point], &digits[point..]),
        };
    }
    let mantissa = match digits.len() {
        1 => digits.to_owned(),
        _ => format!("{}.{}", &digits[..1], &digits[1..]),
    };
    format!(
        "{sign}{mantissa}e{}{:02}",
        if exp < 0 { '-' } else { '+' },
        exp.abs()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_matches_cpython_repr() {
        assert_eq!(python_float(0.0), "0.0");
        assert_eq!(python_float(-0.0), "-0.0");
        assert_eq!(python_float(1.0), "1.0");
        assert_eq!(python_float(-3.5), "-3.5");
        assert_eq!(python_float(0.125), "0.125");
        assert_eq!(python_float(1e-4), "0.0001");
        assert_eq!(python_float(1e-5), "1e-05");
        assert_eq!(python_float(1.25e-6), "1.25e-06");
        assert_eq!(python_float(1e15), "1000000000000000.0");
        assert_eq!(python_float(1e16), "1e+16");
        assert_eq!(python_float(1.25e20), "1.25e+20");
    }

    #[test]
    fn config_json_sorts_keys_indents_two_spaces_and_uses_python_floats() {
        let mut cfg = Config::new();
        cfg.insert("z_empty_obj".into(), serde_json::json!({}));
        cfg.insert("a_eps".into(), serde_json::json!(1e-5));
        cfg.insert("m_scale".into(), serde_json::json!(1.0));
        cfg.insert("b_arr".into(), serde_json::json!([1, 0.5, []]));
        let rendered = String::from_utf8(config_json(&cfg)).unwrap();
        assert_eq!(
            rendered,
            "{\n  \"a_eps\": 1e-05,\n  \"b_arr\": [\n    1,\n    0.5,\n    []\n  ],\n  \"m_scale\": 1.0,\n  \"z_empty_obj\": {}\n}\n"
        );
    }
}
