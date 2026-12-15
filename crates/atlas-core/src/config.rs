//! Tiny `key = value` config format.
//!
//! ```text
//! # comment
//! render_width  = 1920
//! vsync = on
//! ```
//!
//! Keys are case-sensitive, values are trimmed strings. Typed getters parse on
//! demand and report a readable error.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

#[derive(Debug, Default, Clone)]
pub struct Config {
    entries: BTreeMap<String, String>,
}

#[derive(Debug)]
pub enum ConfigError {
    Syntax { line: usize, text: String },
    Value { key: String, value: String, expected: &'static str },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Syntax { line, text } => write!(f, "line {line}: expected `key = value`, got `{text}`"),
            ConfigError::Value { key, value, expected } => write!(f, "`{key} = {value}`: expected {expected}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let mut entries = BTreeMap::new();
        for (i, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(ConfigError::Syntax { line: i + 1, text: raw.to_owned() });
            };
            let k = k.trim();
            if k.is_empty() {
                return Err(ConfigError::Syntax { line: i + 1, text: raw.to_owned() });
            }
            entries.insert(k.to_owned(), v.trim().to_owned());
        }
        Ok(Self { entries })
    }

    /// Reads and parses a file. A missing file yields `Ok(None)`.
    pub fn load(path: &Path) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        match std::fs::read_to_string(path) {
            Ok(text) => Ok(Some(Self::parse(&text)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(String::as_str)
    }

    pub fn get<T: FromStr>(&self, key: &str, expected: &'static str) -> Result<Option<T>, ConfigError> {
        match self.entries.get(key) {
            None => Ok(None),
            Some(v) => v
                .parse()
                .map(Some)
                .map_err(|_| ConfigError::Value { key: key.to_owned(), value: v.clone(), expected }),
        }
    }

    /// Accepts `on/off`, `true/false`, `yes/no`, `1/0`.
    pub fn get_bool(&self, key: &str) -> Result<Option<bool>, ConfigError> {
        match self.entries.get(key).map(|v| v.to_ascii_lowercase()) {
            None => Ok(None),
            Some(v) => match v.as_str() {
                "on" | "true" | "yes" | "1" => Ok(Some(true)),
                "off" | "false" | "no" | "0" => Ok(Some(false)),
                _ => Err(ConfigError::Value { key: key.to_owned(), value: v, expected: "on/off" }),
            },
        }
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_values_and_comments() {
        let c = Config::parse("# hi\nrender_width = 2560 # trailing\n\nvsync=off\n").unwrap();
        assert_eq!(c.get::<u32>("render_width", "integer").unwrap(), Some(2560));
        assert_eq!(c.get_bool("vsync").unwrap(), Some(false));
        assert_eq!(c.get::<u32>("missing", "integer").unwrap(), None);
    }

    #[test]
    fn rejects_bad_lines_and_values() {
        assert!(Config::parse("just a line").is_err());
        assert!(Config::parse("= 3").is_err());
        let c = Config::parse("w = abc").unwrap();
        assert!(c.get::<u32>("w", "integer").is_err());
    }
}
