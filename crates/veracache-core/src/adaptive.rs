//! Learns a threshold for each entry from reports on its answers.
//!
//! `docs/adaptive-thresholds.md` explains the math.

use serde::Deserialize;

use crate::{Evidence, Feedback};

/// Accepted chance that an entry is ever served at a similarity where its true
/// error rate is above the target.
const RISK: f64 = 0.05;

/// The test for relaxing compares the target error rate with this fraction of
/// it. A smaller one relaxes sooner on perfect evidence, and forgives a wrong
/// report less.
const HOPED_FRACTION: f64 = 0.25;

/// Settings for learning a threshold for each entry.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adaptive {
    /// Highest acceptable share of wrong answers among an entry's semantic
    /// hits, such as 0.02.
    pub target_error: f64,
    /// Lowest similarity a threshold can relax to.
    #[serde(default = "default_floor")]
    pub floor: f32,
}

fn default_floor() -> f32 {
    0.8
}

impl Adaptive {
    /// The threshold for an entry with this evidence, where `configured` is
    /// the one for its route. Above 1, only exact matches are left.
    pub fn threshold(&self, configured: f32, evidence: &[Evidence]) -> f32 {
        let configured_level = level(configured);
        let blocked = evidence
            .iter()
            .filter(|e| e.level >= configured_level && self.has_too_many_wrong(e))
            .map(|e| e.level)
            .max();
        if let Some(blocked) = blocked {
            return f32::from(blocked + 1) / 100.0;
        }

        let mut threshold = configured;
        let lowest = level_at_or_above(self.floor);
        for level in (lowest..level_at_or_above(configured)).rev() {
            // One level without support stops it, whatever lies below.
            if !self.is_supported(evidence, lowest, level) {
                break;
            }
            threshold = f32::from(level) / 100.0;
        }
        threshold.min(configured)
    }

    fn has_too_many_wrong(&self, evidence: &Evidence) -> bool {
        let reports = f64::from(evidence.correct) + f64::from(evidence.wrong);
        f64::from(evidence.wrong) > self.target_error * reports
    }

    /// Whether the reports show that the error rate at `level` is within the
    /// target, given that errors do not get rarer as similarity falls.
    fn is_supported(&self, evidence: &[Evidence], lowest: u8, level: u8) -> bool {
        let hoped = self.target_error * HOPED_FRACTION;
        let correct = ((1.0 - hoped) / (1.0 - self.target_error)).ln();
        let wrong = HOPED_FRACTION.ln();
        // How much likelier the reports are at the hoped rate than at the
        // target, for the reports from `level` down to each lower level.
        let mut log_ratio = 0.0;
        let mut sum = 0.0;
        for bottom in (lowest..=level).rev() {
            if let Ok(index) = evidence.binary_search_by_key(&bottom, |e| e.level) {
                let counts = evidence[index];
                log_ratio += correct * f64::from(counts.correct) + wrong * f64::from(counts.wrong);
            }
            sum += log_ratio.exp();
        }
        let windows = f64::from(level - lowest) + 1.0;
        sum / windows >= 1.0 / RISK
    }
}

fn level(score: f32) -> u8 {
    let correct = true;
    Feedback { correct, score }.level()
}

/// The lowest level whose whole range is at or above `score`.
fn level_at_or_above(score: f32) -> u8 {
    let level = level(score);
    level + u8::from(f32::from(level) / 100.0 < score - 1e-6)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    const LEARN: Adaptive = Adaptive {
        target_error: 0.05,
        floor: 0.80,
    };

    fn reports(levels: &[(u8, u32, u32)]) -> Vec<Evidence> {
        let evidence = levels.iter().map(|&(level, correct, wrong)| Evidence {
            level,
            correct,
            wrong,
        });
        evidence.collect()
    }

    fn threshold(levels: &[(u8, u32, u32)]) -> f32 {
        LEARN.threshold(0.88, &reports(levels))
    }

    #[test]
    fn without_evidence_the_configured_threshold_stands() {
        assert_eq!(threshold(&[]), 0.88);
        assert_eq!(
            threshold(&[(95, 1_000, 0)]),
            0.88,
            "only shows it is safe above"
        );
        assert_eq!(threshold(&[(70, 1_000, 0)]), 0.88, "below the floor");
    }

    #[test]
    fn one_wrong_hit_tightens_the_entry() {
        assert_eq!(threshold(&[(92, 0, 1)]), 0.93);
        assert_eq!(threshold(&[(88, 5, 1)]), 0.89);
        assert_eq!(
            threshold(&[(90, 0, 1), (95, 0, 1)]),
            0.96,
            "the highest counts"
        );
        assert_eq!(
            threshold(&[(100, 0, 1)]),
            1.01,
            "only exact matches are left"
        );
    }

    #[test]
    fn enough_correct_reports_undo_a_wrong_one() {
        assert_eq!(threshold(&[(92, 18, 1)]), 0.93);
        assert_eq!(threshold(&[(92, 19, 1)]), 0.88);
    }

    #[test]
    fn enough_correct_reports_relax_the_entry() {
        assert_eq!(threshold(&[(85, 77, 0)]), 0.88);
        assert_eq!(threshold(&[(85, 100, 0)]), 0.85);
        assert_eq!(
            threshold(&[(85, 1_000, 0)]),
            0.85,
            "says nothing about 0.84"
        );
        assert_eq!(threshold(&[(80, 200, 0)]), 0.80);
    }

    #[test]
    fn wrong_reports_below_the_threshold_hold_it_back() {
        assert_eq!(threshold(&[(85, 100, 1)]), 0.88);
        assert_eq!(threshold(&[(85, 160, 1)]), 0.85);
        // Errors at 0.86 block everything below it, however good that looks.
        let evidence = [(82, 500, 0), (86, 0, 40), (87, 200, 0)];
        assert_eq!(threshold(&evidence), 0.87);
    }

    #[test]
    fn a_wrong_hit_overrides_reasons_to_relax() {
        assert_eq!(threshold(&[(85, 1_000, 0), (90, 0, 1)]), 0.91);
    }

    #[test]
    fn thresholds_between_levels_are_respected() {
        // Level 88 covers 0.880 to 0.889, and only its upper half is served.
        let at = |evidence: &[_]| LEARN.threshold(0.885, &reports(evidence));
        assert_eq!(at(&[]), 0.885);
        assert_eq!(at(&[(88, 200, 0)]), 0.88);
        assert_eq!(at(&[(87, 200, 0)]), 0.87);
        assert_eq!(at(&[(88, 0, 1)]), 0.89);
    }

    /// The chance that an entry whose true error rate is exactly the target
    /// ever becomes eligible, looking after each of `reports` reports.
    fn chance_of_a_wrong_relaxation(learn: Adaptive, reports: u32) -> f64 {
        let error = learn.target_error;
        // Indexed by wrong reports so far: the chance of being there without
        // having been eligible before.
        let mut chances = vec![1.0];
        let mut eligible = 0.0;
        for total in 1..=reports {
            chances.push(0.0);
            for wrong in (0..chances.len()).rev() {
                let from_wrong = if wrong > 0 { chances[wrong - 1] } else { 0.0 };
                chances[wrong] = chances[wrong] * (1.0 - error) + from_wrong * error;
            }
            for (wrong, chance) in chances.iter_mut().enumerate() {
                let wrong = wrong as u32;
                let evidence = [Evidence {
                    level: 87,
                    correct: total - wrong,
                    wrong,
                }];
                if *chance > 0.0 && learn.threshold(0.88, &evidence) < 0.88 {
                    eligible += *chance;
                    *chance = 0.0;
                }
            }
        }
        eligible
    }

    #[test]
    fn an_entry_at_the_target_error_rate_rarely_relaxes() {
        for target_error in [0.01, 0.05, 0.2] {
            let learn = Adaptive {
                target_error,
                ..LEARN
            };
            let chance = chance_of_a_wrong_relaxation(learn, 1_500);
            assert!(chance > 0.0 && chance <= RISK, "{target_error}: {chance}");
        }
    }

    fn any_evidence() -> impl Strategy<Value = Vec<Evidence>> {
        let counts = (0..400_u32, 0..6_u32);
        proptest::collection::btree_map(70..=100_u8, counts, 0..8).prop_map(|levels| {
            let evidence = levels
                .into_iter()
                .map(|(level, (correct, wrong))| Evidence {
                    level,
                    correct,
                    wrong,
                });
            evidence.collect()
        })
    }

    proptest! {
        #[test]
        fn a_relaxed_threshold_has_the_evidence_for_it(
            evidence in any_evidence(),
            target_error in 0.005..0.3_f64,
            configured in 0.80..=1.0_f32,
        ) {
            let learn = Adaptive { target_error, floor: 0.75 };
            let threshold = learn.threshold(configured, &evidence);
            prop_assert!(threshold >= 0.75);
            if threshold < configured {
                // Even with nothing wrong, the test needs this many reports
                // between the floor and the new threshold.
                let relevant = |e: &&Evidence| e.level >= 75 && f32::from(e.level) < configured * 100.0;
                let correct: u32 = evidence.iter().filter(relevant).map(|e| e.correct).sum();
                let needed = RISK.ln() / (1.0 - target_error).ln();
                prop_assert!(f64::from(correct) >= needed, "{correct} < {needed}");
                let blocked = |e: &Evidence| {
                    f32::from(e.level) >= configured * 100.0 && learn.has_too_many_wrong(e)
                };
                prop_assert!(!evidence.iter().any(blocked));
            }
        }

        #[test]
        fn a_wrong_report_never_loosens_and_a_correct_one_never_tightens(
            evidence in any_evidence(),
            score in 0.70..=1.0_f32,
        ) {
            let before = LEARN.threshold(0.88, &evidence);
            for correct in [false, true] {
                let mut evidence = evidence.clone();
                Evidence::record(&mut evidence, Feedback { correct, score });
                let after = LEARN.threshold(0.88, &evidence);
                let right_way = if correct { after <= before } else { after >= before };
                prop_assert!(right_way, "{before} became {after}");
            }
        }
    }
}
