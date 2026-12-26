use unicode_normalization::UnicodeNormalization;

/// Applies Unicode NFC and collapses whitespace. An exact hit skips guards, so
/// whatever may change the meaning is preserved: "Turkey" is not "turkey", and
/// "5²" is not "52".
///
/// ```
/// assert_eq!(veracache_core::normalize("  Hello\n\tworld "), "Hello world");
/// ```
pub fn normalize(text: &str) -> String {
    let composed: String = text.nfc().collect();
    composed.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Turns variants of a character, such as `ﬁ` and `Ｑ`, into the plain one with
/// Unicode NFKC. Everything that reads a prompt needs this, because analyzers and
/// embedding models only know plain text. It also turns `5²` into `52`, so the
/// result must never identify a prompt.
///
/// ```
/// assert_eq!(veracache_core::fold_variants("ﬁle Ｑ"), "file Q");
/// ```
pub fn fold_variants(text: &str) -> String {
    text.nfkc().collect()
}

/// Hashes a normalized prompt into its exact-match key.
pub fn key_hash(normalized: &str) -> [u8; 32] {
    *blake3::hash(normalized.as_bytes()).as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn preserves_case() {
        assert_eq!(normalize("Turkey"), "Turkey");
        assert_ne!(
            key_hash(&normalize("Turkey")),
            key_hash(&normalize("turkey"))
        );
    }

    #[test]
    fn unifies_spellings_of_the_same_character() {
        assert_eq!(normalize("cafe\u{0301}"), normalize("caf\u{00E9}"));
        assert_eq!(normalize("a\u{00A0}b"), "a b");
    }

    // An exact hit skips guards, so these must not share a key.
    #[test]
    fn keeps_characters_that_only_look_alike_apart() {
        for (a, b) in [("5²", "52"), ("1½", "11⁄2"), ("2ⁿ", "2n"), ("①②", "12")] {
            assert_ne!(normalize(a), normalize(b), "{a}");
        }
    }

    proptest! {
        #[test]
        fn is_idempotent(text in "\\PC*") {
            let once = normalize(&text);
            prop_assert_eq!(normalize(&once), once);
        }

        #[test]
        fn whitespace_runs_do_not_change_the_key(a in "\\S+", b in "\\S+", gap in "[ \t\n]{1,5}") {
            prop_assert_eq!(
                key_hash(&normalize(&format!("{a}{gap}{b}"))),
                key_hash(&normalize(&format!("{a} {b}"))),
            );
        }
    }
}
