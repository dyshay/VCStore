//! What the resource side knows of one title: program hashes and the names
//! its programs carry, by the part they play. VIctory kept such lists in its
//! source (which programs to make at creation, which to leave out on 32-lane
//! hosts, which feed ray tracing, which the indirect-light stand-in edits).
//! They are title data, so VCStore keeps none in the repository: they are
//! read from a per-title profile outside it, and are empty without one.
//!
//! The profile is a TOML file named by `VCSTORE_TITLE_PROFILE`, else
//! `<VCSTORE_HOME or %LOCALAPPDATA%\vcstore>\title-profile.toml`; a path
//! inside the repository is refused (asset policy).
//!
//! ```toml
//! [hashes]   # program hashes (the first 16 hex digits of the container's BLAKE3)
//! scene-input = ["<hash>"]
//! wave32-left-out = ["<hash>"]
//!
//! [names]    # patterns over the container's bytes, by role (see `Pattern`)
//! long-compute = ["<name>"]
//! ```
//!
//! Roles read by this crate: hashes `scene-input`, `wave32-left-out`; names
//! `long-compute`, `rt-resolve`, `rt-activate`, `rt-skin`, `rt-hair`,
//! `rt-probe-trace`, `rt-vbuffer`, `rt-gather-copy`, `ambient-resolve`,
//! `ambient-radiance`, `ambient-air`, `ambient-miss`, `mirror-mask`,
//! `mirror-sky`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

/// A title profile.
#[derive(Debug, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    /// Program hashes by role.
    #[serde(default)]
    pub hashes: BTreeMap<String, Vec<String>>,
    /// Name patterns by role.
    #[serde(default)]
    pub names: BTreeMap<String, Vec<String>>,
}

impl Profile {
    /// Reads a profile's text.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut profile: Profile = toml::from_str(text).map_err(|e| e.to_string())?;
        for hashes in profile.hashes.values_mut() {
            for h in hashes.iter_mut() {
                *h = h.trim().to_ascii_lowercase();
            }
        }
        Ok(profile)
    }

    /// Whether `hash` has `role`.
    pub fn hash_is(&self, role: &str, hash: &str) -> bool {
        self.hashes.get(role).is_some_and(|list| list.iter().any(|h| h == hash))
    }

    /// Whether a container's bytes match a name pattern of `role`.
    pub fn named(&self, role: &str, container: &[u8]) -> bool {
        self.names
            .get(role)
            .is_some_and(|list| list.iter().any(|p| Pattern::new(p).matches(container)))
    }
}

/// A name pattern: terms joined by `&`, each a run of bytes the container
/// must hold, or with a leading `!` must not hold. In a term `?` stands for
/// any hexadecimal digit (names that carry a variant's hash).
pub struct Pattern<'a> {
    terms: Vec<(bool, &'a [u8])>,
}

impl<'a> Pattern<'a> {
    pub fn new(text: &'a str) -> Self {
        let terms = text
            .split('&')
            .map(str::trim)
            .filter(|t| !t.is_empty() && *t != "!")
            .map(|t| match t.strip_prefix('!') {
                Some(rest) => (false, rest.as_bytes()),
                None => (true, t.as_bytes()),
            })
            .collect();
        Self { terms }
    }

    pub fn matches(&self, container: &[u8]) -> bool {
        !self.terms.is_empty() && self.terms.iter().all(|&(want, term)| holds(container, term) == want)
    }
}

fn holds(bytes: &[u8], term: &[u8]) -> bool {
    bytes.len() >= term.len()
        && bytes
            .windows(term.len())
            .any(|w| w.iter().zip(term).all(|(&b, &t)| if t == b'?' { b.is_ascii_hexdigit() } else { b == t }))
}

/// Where the profile is read from.
fn path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VCSTORE_TITLE_PROFILE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let home = vcs_core::config::home_override()
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|l| PathBuf::from(l).join("vcstore")))?;
    Some(home.join("title-profile.toml"))
}

#[cfg(test)]
thread_local! {
    /// A test's profile, for its thread only.
    static TEST: std::cell::Cell<Option<&'static Profile>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the profile of `text` on this thread (tests only).
#[cfg(test)]
pub(crate) fn with_profile<R>(text: &str, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<&'static Profile>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST.with(|c| c.set(self.0));
        }
    }
    let profile: &'static Profile = Box::leak(Box::new(Profile::parse(text).expect("a test profile")));
    let _reset = Reset(TEST.with(|c| c.replace(Some(profile))));
    f()
}

/// The title's profile, read once; empty when there is none.
pub fn profile() -> &'static Profile {
    #[cfg(test)]
    if let Some(p) = TEST.with(std::cell::Cell::get) {
        return p;
    }
    static PROFILE: OnceLock<Profile> = OnceLock::new();
    PROFILE.get_or_init(|| {
        let Some(path) = path() else { return Profile::default() };
        if let Err(e) = vcs_core::ensure_outside_repo(&path) {
            tracing::warn!(path = %path.display(), error = %e, "the title profile is not read from inside the repository");
            return Profile::default();
        }
        let Ok(text) = std::fs::read_to_string(&path) else { return Profile::default() };
        match Profile::parse(&text) {
            Ok(p) => {
                tracing::info!(
                    path = %path.display(),
                    hashes = p.hashes.values().map(Vec::len).sum::<usize>(),
                    names = p.names.values().map(Vec::len).sum::<usize>(),
                    "title profile"
                );
                p
            }
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "the title profile does not read; none used");
                Profile::default()
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_profile_knows_nothing() {
        let p = Profile::default();
        assert!(!p.hash_is("scene-input", "0123456789abcdef"));
        assert!(!p.named("long-compute", b"anything"));
    }

    #[test]
    fn hashes_and_patterns_by_role() {
        let p = Profile::parse(
            r#"
            [hashes]
            scene-input = ["0123456789ABCDEF"]
            [names]
            rt-probe-trace = ["Probe_Trace & _BVH & !Voxels"]
            ambient-miss = ["Miss_????????_"]
            "#,
        )
        .unwrap();
        assert!(p.hash_is("scene-input", "0123456789abcdef"));
        assert!(!p.hash_is("wave32-left-out", "0123456789abcdef"));
        assert!(p.named("rt-probe-trace", b"..Probe_Trace_x_BVH.."));
        assert!(!p.named("rt-probe-trace", b"..Probe_Trace_x_BVH_Voxels.."));
        assert!(!p.named("rt-probe-trace", b"..Probe_Trace.."));
        assert!(p.named("ambient-miss", b"xMiss_0a1b2c3d_y"));
        assert!(!p.named("ambient-miss", b"xMiss_Volumetrics_y"));
    }

    #[test]
    fn an_empty_pattern_matches_nothing() {
        assert!(!Pattern::new("").matches(b"abc"));
        assert!(!Pattern::new(" & !").matches(b"abc"));
    }

    #[test]
    fn unknown_keys_are_refused() {
        assert!(Profile::parse("[other]\nx = 1").is_err());
    }
}
