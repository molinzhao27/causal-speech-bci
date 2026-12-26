//! Strict JSON at the trust boundary. serde_json::Value on its own silently
//! keeps the last duplicate key, which is unacceptable for split/hash fields.
#![forbid(unsafe_code)]

use crate::{pack_error, Result};
use serde::de::{DeserializeOwned, DeserializeSeed, Error, MapAccess, SeqAccess, Visitor};
use serde::Deserializer;
use serde_json::{Map, Value};
use std::fmt;

#[derive(Clone, Copy)]
struct Checked(u8);

impl<'de> DeserializeSeed<'de> for Checked {
    type Value = Value;
    fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Value, D::Error> {
        if self.0 >= 96 {
            return Err(D::Error::custom("too many levels in JSON"));
        }
        de.deserialize_any(Self(self.0 + 1))
    }
}

impl<'de> Visitor<'de> for Checked {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON with unique object keys")
    }
    fn visit_bool<E: Error>(self, v: bool) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E: Error>(self, v: u64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E: Error>(self, v: i64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: Error>(self, v: f64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_unit<E: Error>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_str<E: Error>(self, v: &str) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Value, A::Error> {
        let mut rows = Vec::new();
        while let Some(v) = seq.next_element_seed(self)? {
            rows.push(v);
        }
        Ok(Value::Array(rows))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Value, A::Error> {
        let mut obj = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if obj.contains_key(&key) {
                return Err(A::Error::custom(format!("duplicate JSON key {key}")));
            }
            obj.insert(key, map.next_value_seed(self)?);
        }
        Ok(Value::Object(obj))
    }
}

pub(crate) fn parse(bytes: &[u8]) -> Result<Value> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let root = Checked(0)
        .deserialize(&mut de)
        .map_err(|e| pack_error(e.to_string()))?;
    de.end().map_err(|e| pack_error(e.to_string()))?;
    Ok(root)
}

pub(crate) fn field<T: DeserializeOwned>(obj: &Value, key: &str) -> Result<T> {
    let value = obj
        .get(key)
        .ok_or_else(|| pack_error(format!("missing {key}")))?;
    T::deserialize(value).map_err(|e| pack_error(format!("{key}: {e}")))
}

/// Missing is optional. An explicitly present null or wrong type is an error.
pub(crate) fn optional<T: DeserializeOwned>(obj: &Value, key: &str) -> Result<Option<T>> {
    obj.get(key).map(|_| field(obj, key)).transpose()
}

pub(crate) fn array<'a>(obj: &'a Value, key: &str) -> Result<&'a [Value]> {
    obj.get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| pack_error(format!("expected array {key}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_duplicate_nested_escaped_keys_and_extra_content() {
        assert!(parse(br#"{"a":[{"split":"val","spl\u0069t":"train"}]}"#).is_err());
        assert!(parse(b"{}{}").is_err());
        assert!(parse(format!("{}0{}", "[".repeat(96), "]".repeat(96)).as_bytes()).is_err());
        for bad in ["null", "3.2", "-1", "4294967296", "true", "\"2\""] {
            let obj = parse(format!("{{\"n\":{bad}}}").as_bytes()).unwrap();
            assert!(optional::<u32>(&obj, "n").is_err());
        }
    }
}
