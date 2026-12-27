use std::fmt;
use std::num::ParseIntError;
use std::str::FromStr;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

/// The isolation scope for cache entries. A hit never crosses a namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Namespace(pub [u8; 32]);

/// Identifies a cache entry. Prints as 32 hex digits and parses back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntryId(pub u128);

impl fmt::Display for EntryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

impl FromStr for EntryId {
    type Err = ParseIntError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        u128::from_str_radix(text, 16).map(Self)
    }
}

/// Hashes a tenant name into the form entries store, so a store never holds
/// the name itself.
pub fn tenant_hash(tenant: &str) -> [u8; 32] {
    *blake3::hash(tenant.as_bytes()).as_bytes()
}

/// A prompt plus the features guards compare, extracted once.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Analyzed {
    /// The prompt text.
    pub text: String,
    /// Version of the extraction rules that produced these features.
    pub feature_version: u32,
    /// Numbers with their units, and units without a number, in prompt order. The words
    /// before and after can come with each, as in `what is|10|divided by`.
    pub numbers: Vec<String>,
    /// Normalized dates and relative-date words, sorted.
    pub dates: Vec<String>,
    /// Entity spans, sorted.
    pub entities: Vec<String>,
    /// Negation words, sorted.
    pub negations: Vec<String>,
    /// Directional and relational words, in prompt order.
    pub directions: Vec<String>,
    /// Quoted strings and code spans, sorted.
    pub quotes: Vec<String>,
    /// Whether the guards cover this prompt's language.
    pub language: LanguageCheck,
}

/// Whether a prompt is in a language the guards cover.
///
/// Only [`LanguageCheck::Supported`] allows a semantic hit. Every other value,
/// including the default, means exact matches only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LanguageCheck {
    /// No language check ran. Fails closed.
    #[default]
    NotChecked,
    /// The guards cover this prompt's language.
    Supported,
    /// The prompt has a letter outside the Latin script.
    NonLatinScript,
    /// Too few words to tell the language.
    TooShort {
        /// Words in the prompt.
        words: u32,
    },
    /// Not enough evidence that the prompt is English.
    TooFewEnglishWords {
        /// Words found in the English word list.
        english: u32,
        /// Words found in the non-English list or with non-ASCII letters.
        foreign: u32,
        /// Words in the prompt.
        words: u32,
    },
}

impl LanguageCheck {
    /// True only when a semantic hit is allowed.
    pub fn is_supported(self) -> bool {
        self == Self::Supported
    }
}

impl fmt::Display for LanguageCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotChecked => f.write_str("language not checked"),
            Self::Supported => f.write_str("supported language"),
            Self::NonLatinScript => f.write_str("non-Latin script"),
            Self::TooShort { words } => write!(f, "too short to tell language ({words} words)"),
            Self::TooFewEnglishWords {
                english,
                foreign,
                words,
            } => write!(
                f,
                "too few English words ({english} English, {foreign} non-English, {words} words)"
            ),
        }
    }
}

/// Why a guard rejected a candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectReason {
    /// Name of the guard that rejected.
    pub guard: &'static str,
    /// What differed.
    pub detail: String,
}

impl RejectReason {
    /// Creates a reject reason.
    pub fn new(guard: &'static str, detail: impl Into<String>) -> Self {
        Self {
            guard,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for RejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.guard, self.detail)
    }
}

/// Metadata about a cached upstream response.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseMeta {
    /// Model that produced the response.
    pub model: String,
    /// Finish reason reported by upstream.
    pub finish_reason: String,
    /// Prompt tokens, when upstream reports them.
    pub prompt_tokens: Option<u32>,
    /// Completion tokens, when upstream reports them.
    pub completion_tokens: Option<u32>,
}

/// Feedback counts for one entry at one similarity level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    /// Similarity in hundredths, from [`Feedback::level`].
    pub level: u8,
    /// Reports that the response was correct at this level.
    pub correct: u32,
    /// Reports that the response was wrong at this level.
    pub wrong: u32,
}

impl Evidence {
    /// Adds one report to an entry's evidence, which stays sorted by level.
    pub fn record(evidence: &mut Vec<Self>, feedback: Feedback) {
        let level = feedback.level();
        let index = match evidence.binary_search_by_key(&level, |e| e.level) {
            Ok(index) => index,
            Err(index) => {
                let empty = Self {
                    level,
                    ..Self::default()
                };
                evidence.insert(index, empty);
                index
            }
        };
        let counts = &mut evidence[index];
        let count = if feedback.correct {
            &mut counts.correct
        } else {
            &mut counts.wrong
        };
        *count = count.saturating_add(1);
    }
}

/// A stored prompt and response.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheEntry {
    /// Entry identifier.
    pub id: EntryId,
    /// Namespace this entry belongs to.
    pub namespace: Namespace,
    /// From [`tenant_hash`]. Scopes feedback to the tenant that owns the entry.
    pub tenant_hash: [u8; 32],
    /// Hash of the normalized prompt.
    pub key_hash: [u8; 32],
    /// Prompt text. Absent in no-text mode.
    pub prompt_text: Option<String>,
    /// Extracted features. In no-text mode, only the language check.
    pub analyzed: Option<Analyzed>,
    /// Normalized embedding vector.
    pub embedding: Vec<f32>,
    /// Original upstream response bytes.
    pub response: Vec<u8>,
    /// Response metadata.
    pub response_meta: ResponseMeta,
    /// When this entry was stored.
    pub created_at: SystemTime,
    /// Time to live. `None` means no expiry.
    pub ttl: Option<Duration>,
    /// Invalidation tags.
    pub tags: Vec<String>,
    /// Invalidation version.
    pub version: Option<String>,
    /// Feedback counts by similarity level, lowest level first.
    pub evidence: Vec<Evidence>,
}

impl CacheEntry {
    /// Whether this entry's time to live has passed.
    pub fn is_expired(&self, now: SystemTime) -> bool {
        self.expires_at().is_some_and(|end| end <= now)
    }

    /// When this entry expires. `None` means never, which includes a time to
    /// live too long for the clock to represent.
    pub fn expires_at(&self) -> Option<SystemTime> {
        self.created_at.checked_add(self.ttl?)
    }
}

/// A search result: an entry that is not yet accepted as a hit.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// The stored entry.
    pub entry: CacheEntry,
    /// Dot-product similarity to the query.
    pub score: f32,
}

/// Selects entries to delete.
///
/// All set fields must match. An empty filter matches nothing, so a default
/// value can never clear the store.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeleteFilter {
    /// Match entries in this namespace.
    pub namespace: Option<Namespace>,
    /// Match entries with this tag.
    pub tag: Option<String>,
    /// Match entries with this version.
    pub version: Option<String>,
    /// Match entries created before this time.
    pub created_before: Option<SystemTime>,
}

/// A report on whether an entry's response was correct for a query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Feedback {
    /// Whether the response was correct.
    pub correct: bool,
    /// Similarity between the query and the entry.
    pub score: f32,
}

impl Feedback {
    /// The similarity in whole hundredths, rounded down so that evidence never
    /// counts for a higher similarity than it was seen at.
    pub fn level(&self) -> u8 {
        // The nudge keeps 0.29 at 29: as an f32 it is slightly under.
        ((f64::from(self.score) * 100.0 + 1e-4).floor()).clamp(0.0, 100.0) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_reason_keeps_guard_and_detail() {
        let reason = RejectReason::new("number", String::from("Q2 vs Q3"));
        assert_eq!(reason.guard, "number");
        assert_eq!(reason.detail, "Q2 vs Q3");
        assert_eq!(reason.to_string(), "number: Q2 vs Q3");
    }

    #[test]
    fn entry_id_round_trips_through_text() {
        let id = EntryId(0xab);
        assert_eq!(id.to_string(), format!("{:0>32}", "ab"));
        assert_eq!(id.to_string().parse(), Ok(id));
        assert!("not hex".parse::<EntryId>().is_err());
    }

    #[test]
    fn feedback_level_rounds_down() {
        let level = |score| {
            Feedback {
                correct: true,
                score,
            }
            .level()
        };
        for hundredths in 0..=100u8 {
            assert_eq!(level(f32::from(hundredths) / 100.0), hundredths);
        }
        assert_eq!(level(0.879_9), 87);
        assert_eq!(level(1.000_001), 100);
        assert_eq!(level(-0.5), 0);
        assert_eq!(level(f32::NAN), 0);
    }

    #[test]
    fn default_delete_filter_sets_nothing() {
        let filter = DeleteFilter::default();
        assert!(filter.namespace.is_none());
        assert!(filter.tag.is_none());
        assert!(filter.version.is_none());
        assert!(filter.created_before.is_none());
    }
}
