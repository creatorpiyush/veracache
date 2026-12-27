//! Replay, sweep, and reports for veracache.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod correctness;
mod golden_log;
mod judge;
mod records;
mod replay;
mod report;
mod sweep;

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

use std::sync::Arc;

use serde_json::Value;
use veracache::{Analyzer, Guard, differing_passages, normalize};

/// Error type for loading evaluation data.
pub type LoadError = Box<dyn Error + Send + Sync>;

pub use correctness::{Correctness, Labels, Source, Verdict};
pub use golden_log::golden_log;
pub use judge::{JudgeConfig, LlmJudge};
pub use records::{decision_text, outcome_name, replay_text, replayed_json};
pub use replay::{LogRow, Replayed, Usage, load_log, parse_log, replay};
pub use report::Report;
pub use sweep::{Pricing, SweepPoint, recommend, sweep, thresholds};

/// Whether a pair should share one cached answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Label {
    /// One answer is correct for both prompts.
    Hit,
    /// The prompts need different answers.
    Miss,
}

/// Which part of the suite a pair belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Split {
    /// Used while tuning guards.
    Tuning,
    /// Reserved for the final measurement.
    HeldOut,
}

/// A labelled pair of prompts from the golden suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pair {
    /// Stable identifier.
    pub id: String,
    /// Which false-hit class the pair exercises.
    pub category: String,
    /// Expected outcome.
    pub label: Label,
    /// Suite split.
    pub split: Split,
    /// The stored prompt.
    pub a: String,
    /// The query prompt.
    pub b: String,
    /// Conversation before `a`, for follow-ups.
    pub a_history: Option<Vec<String>>,
    /// Conversation before `b`, for follow-ups.
    pub b_history: Option<Vec<String>>,
}

impl Pair {
    /// Hashes all texts that a score compares, so stale precomputed scores can be detected.
    pub fn content_hash(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        let passages = differing_passages(&normalize(&self.a), &normalize(&self.b));
        let passages = passages.iter().flatten().flatten();
        for text in [&self.a, &self.b].into_iter().chain(passages) {
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        hasher.finalize().to_hex().to_string()
    }
}

fn parse_pair(line: &str) -> Result<Pair, LoadError> {
    let row: Value = serde_json::from_str(line)?;
    let text = |field: &str| -> Result<String, LoadError> {
        Ok(row[field]
            .as_str()
            .ok_or_else(|| format!("missing {field}: {line}"))?
            .to_owned())
    };
    let history = |field: &str| {
        row[field].as_array().map(|turns| {
            turns
                .iter()
                .filter_map(|turn| turn.as_str().map(str::to_owned))
                .collect()
        })
    };
    Ok(Pair {
        id: text("id")?,
        category: text("category")?,
        label: match text("label")?.as_str() {
            "hit" => Label::Hit,
            "miss" => Label::Miss,
            other => return Err(format!("bad label: {other}").into()),
        },
        split: match text("split")?.as_str() {
            "tuning" => Split::Tuning,
            "held_out" => Split::HeldOut,
            other => return Err(format!("bad split: {other}").into()),
        },
        a: text("a")?,
        b: text("b")?,
        a_history: history("a_history"),
        b_history: history("b_history"),
    })
}

/// Loads a golden suite from a JSONL file.
pub fn load_pairs(path: impl AsRef<Path>) -> Result<Vec<Pair>, LoadError> {
    std::fs::read_to_string(path)?
        .lines()
        .map(parse_pair)
        .collect()
}

/// Precomputed similarities of a pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    /// Similarity of the whole prompts.
    pub prompts: f32,
    /// Lowest similarity of the passages in which the prompts differ. 1.0 if no
    /// passage needs to be compared on its own.
    pub passages: f32,
}

/// Loads precomputed similarity scores by pair id, refusing stale ones.
pub fn load_scores(
    path: impl AsRef<Path>,
    pairs: &[Pair],
) -> Result<HashMap<String, Score>, LoadError> {
    let mut hashes: HashMap<_, _> = pairs
        .iter()
        .map(|pair| (pair.id.as_str(), pair.content_hash()))
        .collect();
    let mut scores = HashMap::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let row: Value = serde_json::from_str(line)?;
        let id = row["id"].as_str().ok_or("score row has no id")?;
        let expected = hashes
            .remove(id)
            .ok_or_else(|| format!("score for unknown pair: {id}"))?;
        if row["hash"].as_str() != Some(expected.as_str()) {
            return Err(format!("stale score: {id}").into());
        }
        let prompts = row["score"]
            .as_f64()
            .ok_or_else(|| format!("score row has no score: {id}"))?;
        let score = Score {
            prompts: prompts as f32,
            passages: row["passages"].as_f64().unwrap_or(1.0) as f32,
        };
        scores.insert(id.to_owned(), score);
    }
    match hashes.keys().next() {
        Some(missing) => Err(format!("no score for pair: {missing}").into()),
        None => Ok(scores),
    }
}

/// Outcome counts for a set of pairs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    /// Pairs that should have hit and did.
    pub correct_hits: usize,
    /// Pairs that should have missed and hit.
    pub false_hits: usize,
    /// Pairs labelled as should-hit.
    pub should_hit: usize,
}

impl Counts {
    /// Records one pair's outcome.
    pub fn record(&mut self, label: Label, served: bool) {
        match (label, served) {
            (Label::Hit, true) => {
                self.correct_hits += 1;
                self.should_hit += 1;
            }
            (Label::Hit, false) => self.should_hit += 1,
            (Label::Miss, true) => self.false_hits += 1,
            (Label::Miss, false) => {}
        }
    }

    /// False hits divided by all hits served. `None` if nothing was served.
    pub fn false_hit_rate(&self) -> Option<f32> {
        let served = self.correct_hits + self.false_hits;
        (served > 0).then(|| self.false_hits as f32 / served as f32)
    }

    /// Correct hits divided by pairs that should have hit. `None` if none should.
    pub fn hit_recall(&self) -> Option<f32> {
        (self.should_hit > 0).then(|| self.correct_hits as f32 / self.should_hit as f32)
    }
}

/// Decides if the guarded cache would serve `pair`, given its similarities.
///
/// Different histories mean different namespaces, so those pairs never hit.
/// A prompt the analyzer cannot read is a miss, as in the pipeline.
pub fn serves(
    pair: &Pair,
    score: Score,
    threshold: f32,
    analyzer: &dyn Analyzer,
    guards: &[Arc<dyn Guard>],
) -> bool {
    if score.prompts.min(score.passages) < threshold || pair.a_history != pair.b_history {
        return false;
    }
    let whole = [normalize(&pair.b), normalize(&pair.a)];
    let Ok(mut texts) = differing_passages(&whole[0], &whole[1]) else {
        return false;
    };
    texts.push(whole);
    texts.iter().all(|[query, stored]| {
        let (Ok(query), Ok(stored)) = (analyzer.analyze(query), analyzer.analyze(stored)) else {
            return false;
        };
        query.language.is_supported()
            && stored.language.is_supported()
            && guards
                .iter()
                .all(|guard| guard.check(&query, &stored).is_ok())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: &str =
        r#"{"id":"x","category":"number","label":"hit","split":"tuning","a":"A","b":"B"}"#;

    /// Whether a pair with these similarities is served without any guard.
    fn is_served(a: &str, b: &str, prompts: f32, passages: f32) -> bool {
        let pair = Pair {
            id: "x".into(),
            category: "language".into(),
            label: Label::Miss,
            split: Split::Tuning,
            a: a.into(),
            b: b.into(),
            a_history: None,
            b_history: None,
        };
        let score = Score { prompts, passages };
        serves(&pair, score, 0.88, &veracache::EnglishAnalyzer, &[])
    }

    // Matches the pipeline: a semantic hit needs a supported language on both sides.
    #[test]
    fn unsupported_language_on_either_side_is_not_served() {
        let english = "What is the capital of France?";
        let spanish = "¿Cuál es la capital de Francia?";
        let same = "What is the capital city of France?";
        assert!(is_served(english, same, 0.99, 1.0));
        assert!(!is_served(english, spanish, 0.99, 1.0));
        assert!(!is_served(spanish, english, 0.99, 1.0));
    }

    // Matches the pipeline here too: every passage that differs has to pass.
    #[test]
    fn a_passage_that_does_not_pass_is_not_served() {
        let text = "The old mill by the river was a quiet place, and farmers met there.";
        let ask = |question: &str| format!("{text} {question}");
        let (a, b) = (ask("Who built it?"), ask("Who was it built by?"));
        assert!(is_served(&a, &b, 0.99, 0.9));
        assert!(!is_served(&a, &b, 0.99, 0.8), "not similar enough");
        assert!(
            !is_served(&a, &ask("¿Quién lo construyó?"), 0.99, 0.9),
            "not English"
        );
        assert!(
            !is_served(&a, &format!("{a} Be brief."), 0.99, 1.0),
            "asks for more"
        );
    }

    #[test]
    fn counts_each_outcome() {
        let mut counts = Counts::default();
        counts.record(Label::Hit, true);
        counts.record(Label::Hit, false);
        counts.record(Label::Miss, true);
        counts.record(Label::Miss, false);
        assert_eq!(
            counts,
            Counts {
                correct_hits: 1,
                false_hits: 1,
                should_hit: 2
            }
        );
    }

    #[test]
    fn rates_follow_their_definitions() {
        let counts = Counts {
            correct_hits: 3,
            false_hits: 1,
            should_hit: 6,
        };
        assert_eq!(counts.false_hit_rate(), Some(0.25));
        assert_eq!(counts.hit_recall(), Some(0.5));
    }

    #[test]
    fn rates_are_none_without_data() {
        assert_eq!(Counts::default().false_hit_rate(), None);
        assert_eq!(Counts::default().hit_recall(), None);
    }

    #[test]
    fn parses_a_pair() {
        let pair = parse_pair(ROW).unwrap();
        assert_eq!(pair.id, "x");
        assert_eq!(pair.label, Label::Hit);
        assert_eq!(pair.split, Split::Tuning);
        assert_eq!(pair.a_history, None);
    }

    #[test]
    fn parses_held_out_miss_with_history() {
        let row = r#"{"id":"x","category":"follow_up","label":"miss","split":"held_out","a":"A","b":"B","a_history":[],"b_history":["q","r"]}"#;
        let pair = parse_pair(row).unwrap();
        assert_eq!(pair.label, Label::Miss);
        assert_eq!(pair.split, Split::HeldOut);
        assert_eq!(pair.a_history, Some(vec![]));
        assert_eq!(pair.b_history, Some(vec!["q".into(), "r".into()]));
    }

    #[test]
    fn rejects_bad_rows() {
        assert!(parse_pair("not json").is_err());
        assert!(parse_pair(r#"{"id":"x"}"#).is_err());
        assert!(parse_pair(&ROW.replace("\"hit\"", "\"maybe\"")).is_err());
        assert!(parse_pair(&ROW.replace("\"tuning\"", "\"other\"")).is_err());
    }

    #[test]
    fn hash_tracks_text_and_field_boundaries() {
        let pair = parse_pair(ROW).unwrap();
        let mut changed = pair.clone();
        changed.b = "C".into();
        assert_ne!(pair.content_hash(), changed.content_hash());

        let (mut one, mut two) = (pair.clone(), pair);
        (one.a, one.b) = ("ab".into(), "c".into());
        (two.a, two.b) = ("a".into(), "bc".into());
        assert_ne!(one.content_hash(), two.content_hash());
    }

    // The rule that finds the passages can change too, and then their scores are stale.
    #[test]
    fn hash_covers_the_passages() {
        let text = "The old mill by the river was a quiet place, and farmers met there.";
        let mut pair = parse_pair(ROW).unwrap();
        (pair.a, pair.b) = (format!("{text} Who built it?"), format!("{text} Why?"));

        let mut hasher = blake3::Hasher::new();
        for text in [&pair.a, &pair.b, "Who built it?", "Why?"] {
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        assert_eq!(pair.content_hash(), hasher.finalize().to_hex().to_string());
    }
}
