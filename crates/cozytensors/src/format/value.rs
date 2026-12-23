//! Free-form values for metadata and scheme params (no null, integers only), and config values
//! (parsed JSON). Codec-agnostic.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, DeserializeOwned, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A metadata or scheme param value: no null, integers only.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Value {
    Bool(bool),
    /// Any integer in the i64 or u64 range.
    Int(i128),
    Str(String),
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Int(i) => u64::try_from(*i).ok(),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// Strings quoted, lists `[a, b]`, maps `{k: v}` with bare keys: for reading, not parsing.
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Value::Bool(b) => write!(f, "{b}"),
            Value::Int(i) => write!(f, "{i}"),
            Value::Str(s) => f.write_str(&serde_json::to_string(s).map_err(|_| fmt::Error)?),
            Value::List(items) => {
                f.write_str("[")?;
                for (i, v) in items.iter().enumerate() {
                    write!(f, "{}{v}", if i > 0 { ", " } else { "" })?;
                }
                f.write_str("]")
            }
            Value::Map(map) => {
                f.write_str("{")?;
                for (i, (k, v)) in map.iter().enumerate() {
                    write!(f, "{}{k}: {v}", if i > 0 { ", " } else { "" })?;
                }
                f.write_str("}")
            }
        }
    }
}

impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Value::Int(v.into())
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v.into())
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Str(v.into())
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}

impl Serialize for Value {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Value::Bool(b) => s.serialize_bool(*b),
            Value::Int(i) => match (i64::try_from(*i), u64::try_from(*i)) {
                (Ok(v), _) => s.serialize_i64(v),
                (_, Ok(v)) => s.serialize_u64(v),
                _ => Err(serde::ser::Error::custom(format!("{i} is outside i64/u64"))),
            },
            Value::Str(v) => s.serialize_str(v),
            Value::List(v) => s.collect_seq(v),
            Value::Map(v) => s.collect_map(v),
        }
    }
}

impl<'de> Deserialize<'de> for Value {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Value, D::Error> {
        d.deserialize_any(ValueVisitor)
    }
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a bool, an integer, a string, a list or a map")
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Int(v.into()))
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Int(v.into()))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        Err(E::custom(format!("{v} is not an integer")))
    }
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(Value::Str(v.into()))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = seq.next_element()? {
            out.push(v);
        }
        Ok(Value::List(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((k, v)) = map.next_entry()? {
            out.insert(k, v);
        }
        Ok(Value::Map(out))
    }
}

/// A config's value: parsed JSON, so also floats (finite) and null, which only configs hold.
pub type ConfigValue = serde_json::Value;

/// A structured config: `config.json` as parsed JSON, never a file.
pub type Config = serde_json::Map<String, ConfigValue>;

/// Borrowing deserializer over a parsed [`Config`] map with full JSON-object semantics
/// (`Option<T>` and newtype wrappers behave identically to deserializing `Value::Object`).
struct ConfigMapDeserializer<'de>(&'de Config);

impl<'de> Deserializer<'de> for ConfigMapDeserializer<'de> {
    type Error = serde_json::Error;

    fn deserialize_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_any(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_some(self)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_enum(name, variants, visitor)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_ignored_any(visitor)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct identifier
    }
}

/// Deserialize a parsed [`Config`] map directly into `T`, without serializing to JSON text via
/// [`super::config_json`] and reparsing.
pub fn deserialize_config<T: DeserializeOwned>(
    config: &Config,
) -> Result<T, serde_json::Error> {
    T::deserialize(ConfigMapDeserializer(config))
}

/// Wrap a parsed [`Config`] map as a [`ConfigValue::Object`] without JSON text round-tripping.
pub fn config_value(config: &Config) -> ConfigValue {
    ConfigValue::Object(config.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::config_json;

    #[derive(Debug, PartialEq, Deserialize)]
    struct SampleConfig {
        dim: usize,
        eps: f64,
        flag: bool,
        name: String,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct WrappedConfig(SampleConfig);

    #[test]
    fn deserialize_config_and_config_value_match_json_without_roundtrip() {
        let mut cfg = Config::new();
        cfg.insert("dim".into(), serde_json::json!(3072));
        cfg.insert("eps".into(), serde_json::json!(1e-6));
        cfg.insert("flag".into(), serde_json::json!(true));
        cfg.insert("name".into(), serde_json::json!("demo"));

        let legacy: ConfigValue = serde_json::from_slice(&config_json(&cfg)).unwrap();
        assert_eq!(config_value(&cfg), legacy);
        assert_eq!(deserialize_config::<ConfigValue>(&cfg).unwrap(), legacy);

        let expected = SampleConfig {
            dim: 3072,
            eps: 1e-6,
            flag: true,
            name: "demo".into(),
        };
        assert_eq!(deserialize_config::<SampleConfig>(&cfg).unwrap(), expected);
        assert_eq!(
            deserialize_config::<Option<SampleConfig>>(&cfg).unwrap(),
            Some(expected)
        );
        assert_eq!(
            deserialize_config::<WrappedConfig>(&cfg).unwrap().0.dim,
            3072
        );

        #[derive(Debug, Deserialize)]
        struct MissingRequired {
            #[allow(dead_code)]
            absent_field: usize,
        }
        assert!(deserialize_config::<MissingRequired>(&cfg).is_err());
    }
}
