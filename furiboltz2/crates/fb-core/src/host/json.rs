//! Fields of the JSON metadata that feature bundles, weight archives and fixtures carry.
use eyre::Result;
use serde_json::Value;

/// The string field `key` of `value`, or an error naming the missing key.
pub(crate) fn string<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| eyre::eyre!("missing string {key}"))
}
