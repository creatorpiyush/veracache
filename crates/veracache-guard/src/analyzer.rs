use veracache_core::{Analyzed, Analyzer, Result, fold_variants};

use crate::date::extract_dates;
use crate::direction::extract_directions;
use crate::entity::extract_entities;
use crate::language::check_language;
use crate::negation::extract_negations;
use crate::number::{extract_numbers, extract_special_words};
use crate::quote::extract_quotes;

const FEATURE_VERSION: u32 = 5;

/// Extracts guard features from English prompts.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnglishAnalyzer;

impl Analyzer for EnglishAnalyzer {
    fn feature_version(&self) -> u32 {
        FEATURE_VERSION
    }

    fn analyze(&self, text: &str) -> Result<Analyzed> {
        let plain = fold_variants(text);
        let (dates, without_dates) = extract_dates(&plain);
        let (quotes, without_quotes) = extract_quotes(&plain);
        let mut numbers = extract_numbers(&without_dates);
        numbers.extend(extract_special_words(text));
        Ok(Analyzed {
            text: text.to_owned(),
            feature_version: FEATURE_VERSION,
            numbers,
            dates,
            entities: extract_entities(&without_quotes),
            negations: extract_negations(&plain),
            directions: extract_directions(&plain),
            quotes,
            language: check_language(&plain),
        })
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use veracache_core::Guard;

    use super::*;
    use crate::NumberGuard;

    #[test]
    fn keeps_the_text_and_stamps_the_version() {
        let analyzed = EnglishAnalyzer.analyze("hello world").unwrap();
        assert_eq!(analyzed.text, "hello world");
        assert_eq!(analyzed.feature_version, EnglishAnalyzer.feature_version());
    }

    #[test]
    fn records_the_language_check() {
        let english = EnglishAnalyzer.analyze("What is the capital of France?");
        assert!(english.unwrap().language.is_supported());
        let hindi = EnglishAnalyzer.analyze("भारत की राजधानी क्या है?").unwrap();
        assert_eq!(
            hindi.language,
            veracache_core::LanguageCheck::NonLatinScript
        );
    }

    // Entries analyzed in an older way must be rejected instead of compared.
    // Version 1 had no language check, version 2 took "5²" for 52, version 3 skipped units
    // and words like "200mg", and version 4 lost the order of numbers.
    #[test]
    fn feature_version_counts_every_change_to_the_features() {
        assert_eq!(EnglishAnalyzer.feature_version(), 5);
    }

    #[test]
    fn powers_fractions_and_the_like_are_compared_as_written() {
        let conflict = |a: &str, b: &str| {
            let [a, b] = [a, b].map(|text| EnglishAnalyzer.analyze(text).unwrap());
            NumberGuard.check(&a, &b).is_err()
        };
        for (a, b) in [
            ("what is 5²", "what is 52"),
            ("what is 5²", "what is 5³"),
            ("what is 5²", "what is 2⁵"),
            ("what is 10²³", "what is 10³²"),
            ("what is 10⁻³", "what is 10³"),
            ("what is 2ⁿ", "what is 2n"),
            ("the derivative of x²", "the derivative of x³"),
            ("what is log₂8", "what is log₃8"),
            ("1½ cups of flour", "11/2 cups of flour"),
            ("½ a cup of flour", "¼ of a cup of flour"),
            ("explain step ①", "explain step ②"),
            ("what is 5² + 3", "what is 3² + 5"),
            ("what is 3.5² + 2.5", "what is 2.5² + 3.5"),
            ("simplify x² + y³", "simplify x³ + y²"),
            ("1½ cups and 2 eggs", "2½ cups and 1 egg"),
            ("is x² + y large", "is x + y² large"),
            ("20 m² and 5 m³", "20 m³ and 5 m²"),
            ("what is new in ３．１２", "what is new in １２．３"),
            ("the derivative of 2ˣ", "the derivative of 2x"),
            ("what is xₙ", "what is xn"),
            ("what is Na⁺", "what is Na"),
            ("a room of 20㎡", "a room of 20㎥"),
        ] {
            assert!(conflict(a, b), "{a} / {b}");
            assert!(!conflict(a, a), "{a}");
        }
        assert!(!conflict("what is X²+1", "so what is x² + 1?"));
    }

    #[test]
    fn variants_of_plain_characters_are_read_as_plain() {
        let analyze = |text: &str| EnglishAnalyzer.analyze(text).unwrap();
        let plain = analyze("is the first file not in \"use\" from France, 3.12 on 2024-01-05");
        let variant = analyze(
            "is the ﬁrst ﬁle ｎｏｔ in ＂ｕｓｅ＂ from Ｆrance, 𝟑．１２ on ２０２４－０１－０５",
        );
        assert_eq!(variant.numbers, plain.numbers);
        assert_eq!(variant.dates, plain.dates);
        assert_eq!(variant.negations, plain.negations);
        assert_eq!(variant.quotes, plain.quotes);
        assert_eq!(variant.entities, plain.entities);
        assert_eq!(variant.directions, plain.directions);
        assert_eq!(variant.language, plain.language);
    }

    proptest! {
        // A guard that reads wide text differently is a guard that can be passed.
        #[test]
        fn wide_text_is_read_like_plain_text(text in "[0-9 .,:/%-]{0,24}|[ -~]{0,40}") {
            let widen = |c: char| match c {
                '!'..='~' => char::from_u32(u32::from(c) + 0xFEE0).unwrap(),
                _ => c,
            };
            let wide: String = text.chars().map(widen).collect();
            let [plain, wide] = [text, wide].map(|text| Analyzed {
                text: String::new(),
                ..EnglishAnalyzer.analyze(&text).unwrap()
            });
            prop_assert_eq!(plain, wide);
        }
    }

    #[test]
    fn date_digits_are_not_counted_as_numbers() {
        let iso = EnglishAnalyzer.analyze("price on 2024-01-15").unwrap();
        let written = EnglishAnalyzer
            .analyze("price on January 15, 2024")
            .unwrap();
        assert_eq!(iso.dates, written.dates);
        assert!(iso.numbers.is_empty());
        assert!(written.numbers.is_empty());
    }

    #[test]
    fn numbers_outside_dates_are_kept() {
        let analyzed = EnglishAnalyzer.analyze("buy 300 on 2024-01-15").unwrap();
        assert_eq!(analyzed.numbers, ["buy|300|on"]);
    }
}
