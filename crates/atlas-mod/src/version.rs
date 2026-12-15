//! Semantic versions and requirements (`^1.2`, `~1.2.3`, `>=1, <2`, `*`).

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl Version {
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self { major, minor, patch }
    }

    /// Parses `1`, `1.2` or `1.2.3` and returns how many parts were given.
    fn parse_partial(s: &str) -> Result<(Self, u8), String> {
        let s = s.trim();
        let mut parts = [0u32; 3];
        let mut n = 0u8;
        for p in s.split('.') {
            if n == 3 {
                return Err(format!("`{s}`: too many version parts"));
            }
            parts[n as usize] = p.parse().map_err(|_| format!("`{s}` is not a version (expected e.g. 1.2.0)"))?;
            n += 1;
        }
        Ok((Self::new(parts[0], parts[1], parts[2]), n))
    }
}

impl FromStr for Version {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::parse_partial(s).map(|(v, _)| v)
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// One `[lo, hi)` range; `hi = None` is unbounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    lo: Option<(Version, bool)>, // (bound, inclusive)
    hi: Option<(Version, bool)>,
}

impl Range {
    fn contains(&self, v: &Version) -> bool {
        let lo_ok = self.lo.is_none_or(|(b, inc)| match v.cmp(&b) {
            Ordering::Greater => true,
            Ordering::Equal => inc,
            Ordering::Less => false,
        });
        let hi_ok = self.hi.is_none_or(|(b, inc)| match v.cmp(&b) {
            Ordering::Less => true,
            Ordering::Equal => inc,
            Ordering::Greater => false,
        });
        lo_ok && hi_ok
    }
}

/// A version requirement: comma-separated comparators that must all match.
///
/// | form | meaning |
/// |---|---|
/// | `*` | anything |
/// | `1.2.3`, `^1.2.3` | `>=1.2.3, <2.0.0` (`^0.2.3` → `<0.3.0`) |
/// | `~1.2.3` | `>=1.2.3, <1.3.0` |
/// | `=1.2` | `>=1.2.0, <1.3.0` |
/// | `>=`, `>`, `<=`, `<` | plain comparisons |
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionReq {
    text: String,
    ranges: Vec<Range>,
}

impl VersionReq {
    pub fn any() -> Self {
        Self { text: "*".into(), ranges: Vec::new() }
    }

    pub fn matches(&self, v: &Version) -> bool {
        self.ranges.iter().all(|r| r.contains(v))
    }
}

fn bump(v: Version, part: u8) -> Version {
    match part {
        0 => Version::new(v.major + 1, 0, 0),
        1 => Version::new(v.major, v.minor + 1, 0),
        _ => Version::new(v.major, v.minor, v.patch + 1),
    }
}

impl FromStr for VersionReq {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let text = s.trim().to_owned();
        let mut ranges = Vec::new();
        for c in text.split(',').map(str::trim) {
            if c.is_empty() {
                return Err(format!("`{text}`: empty comparator"));
            }
            if c == "*" {
                continue;
            }
            let (op, rest) = ["^", "~", ">=", "<=", ">", "<", "="]
                .iter()
                .find_map(|op| c.strip_prefix(op).map(|r| (*op, r)))
                .unwrap_or(("^", c));
            let (v, n) = Version::parse_partial(rest)?;
            let incl = |v| Some((v, true));
            let excl = |v| Some((v, false));
            ranges.push(match op {
                "^" => {
                    // First non-zero part given decides what may change.
                    let part = if v.major > 0 || n == 1 {
                        0
                    } else if v.minor > 0 || n == 2 {
                        1
                    } else {
                        2
                    };
                    Range { lo: incl(v), hi: excl(bump(v, part)) }
                }
                "~" => Range { lo: incl(v), hi: excl(bump(v, if n == 1 { 0 } else { 1 })) },
                "=" => Range { lo: incl(v), hi: if n == 3 { incl(v) } else { excl(bump(v, n - 1)) } },
                ">=" => Range { lo: incl(v), hi: None },
                ">" => Range { lo: excl(v), hi: None },
                "<=" => Range { lo: None, hi: incl(v) },
                _ => Range { lo: None, hi: excl(v) },
            });
        }
        Ok(Self { text, ranges })
    }
}

impl fmt::Display for VersionReq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(req: &str, v: &str) -> bool {
        req.parse::<VersionReq>().unwrap().matches(&v.parse().unwrap())
    }

    #[test]
    fn requirements() {
        assert!(m("*", "0.0.1"));
        assert!(m("1.2", "1.9.0") && !m("1.2", "2.0.0") && !m("1.2", "1.1.9"));
        assert!(m("^0.2.3", "0.2.9") && !m("^0.2.3", "0.3.0"));
        assert!(m("^0.0.3", "0.0.3") && !m("^0.0.3", "0.0.4"));
        assert!(m("^0", "0.9.9") && !m("^0", "1.0.0"));
        assert!(m("~1.2.3", "1.2.9") && !m("~1.2.3", "1.3.0"));
        assert!(m("=1.2", "1.2.7") && !m("=1.2.3", "1.2.4"));
        assert!(m(">=1.0, <2.0", "1.5.0") && !m(">=1.0, <2.0", "2.0.0"));
        assert!(m(">1.0", "1.0.1") && !m(">1.0", "1.0.0"));
        assert!("1.x".parse::<VersionReq>().is_err());
        assert_eq!("1.2".parse::<Version>().unwrap().to_string(), "1.2.0");
    }
}
