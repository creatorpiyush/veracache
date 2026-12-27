use std::collections::HashSet;
use std::ops::Range;

use crate::RejectReason;

/// Prompts of up to so many words are compared as a whole. In longer ones, the words
/// that both share can hide a difference from the similarity score.
const SHORT: usize = 12;

/// How many words in a row make a shared text.
const RUN: usize = 8;

/// How many of the words around a difference are compared with it, on each side.
const NEARBY: usize = 4;

/// How many characters one score can judge. Small models read only 512 tokens, but a
/// token has at least one character, so they always read this much.
const LONGEST: usize = 300;

/// How many passages, and how many words between the first and the last difference, to
/// compare at most, so that no prompt can keep the cache busy.
const MOST_PASSAGES: usize = 8;
const MOST_WORDS: usize = 5_000;

/// Finds the passages in which two prompts differ. A text that both share makes any
/// two prompts similar, such as two questions about one document, so each passage
/// needs to be compared on its own.
///
/// Returns nothing if comparing the whole prompts is enough, and an error if the
/// prompts cannot be compared, as when only one of them asks for something more.
///
/// ```
/// let text = "The mill by the river was built by two brothers from the next village.";
/// let passages = veracache_core::differing_passages(
///     &format!("{text} How old is it?"),
///     &format!("{text} Who lives there now?"),
/// );
/// assert_eq!(passages.unwrap(), [["How old is it?", "Who lives there now?"]]);
/// ```
pub fn differing_passages(a: &str, b: &str) -> Result<Vec<[String; 2]>, RejectReason> {
    let reject = |detail: &str| Err(RejectReason::new("passage", detail));
    let [a, b] = [a, b].map(|text| text.split_whitespace().collect::<Vec<_>>());
    let whole = [a.join(" "), b.join(" ")];
    let mut passages = Vec::new();
    if a.len().max(b.len()) <= SHORT {
        passages.push(whole.clone());
    } else {
        let start = same_words(a.iter().zip(&b));
        let end = same_words(a[start..].iter().rev().zip(b[start..].iter().rev()));
        let (middle_a, middle_b) = (&a[start..a.len() - end], &b[start..b.len() - end]);
        if middle_a.len().max(middle_b.len()) > MOST_WORDS {
            return reject("too long to compare");
        }
        let in_a = in_shared_run(middle_a, middle_b);
        let in_b = in_shared_run(middle_b, middle_a);
        // Walks through both at once. The words that both share must be the same ones.
        let (mut i, mut j) = (0, 0);
        loop {
            let (gap_a, gap_b) = (gap(&in_a, i), gap(&in_b, j));
            (i, j) = (gap_a.end, gap_b.end);
            if middle_a.get(i) != middle_b.get(j) {
                return reject("shared text in another place");
            }
            if !(gap_a.is_empty() && gap_b.is_empty()) {
                let is_open =
                    |words: &[&str]| words.last().is_some_and(|word| !ends_sentence(word));
                let is_open =
                    is_open(&middle_a[gap_a.clone()]) || is_open(&middle_b[gap_b.clone()]);
                let shift = |gap: Range<usize>| gap.start + start..gap.end + start;
                passages.push([
                    passage(&a, shift(gap_a), is_open),
                    passage(&b, shift(gap_b), is_open),
                ]);
            }
            if i == middle_a.len() {
                break;
            }
            (i, j) = (i + 1, j + 1);
        }
    }
    if passages.iter().flatten().any(String::is_empty) {
        return reject("text on one side only");
    }
    if passages
        .iter()
        .flatten()
        .any(|text| text.chars().count() > LONGEST)
    {
        return reject("too long to compare");
    }
    if passages.len() > MOST_PASSAGES {
        return reject("too many differences");
    }
    passages.retain(|passage| *passage != whole);
    Ok(passages)
}

/// Counts the pairs of equal words before the first pair that differs.
fn same_words<'a>(pairs: impl Iterator<Item = (&'a &'a str, &'a &'a str)>) -> usize {
    pairs.take_while(|(a, b)| a == b).count()
}

/// Tells for each word whether it belongs to a run of words that the other text has too.
fn in_shared_run(words: &[&str], other: &[&str]) -> Vec<bool> {
    let runs: HashSet<&[&str]> = other.windows(RUN).collect();
    let mut shared = vec![false; words.len()];
    for (i, run) in words.windows(RUN).enumerate() {
        if runs.contains(run) {
            shared[i..i + RUN].fill(true);
        }
    }
    shared
}

/// The words from `start` on that are not shared.
fn gap(shared: &[bool], start: usize) -> Range<usize> {
    let words = shared[start..]
        .iter()
        .take_while(|&&shared| !shared)
        .count();
    start..start + words
}

/// A gap with the words around it that stand in the same sentence. An open gap does not
/// end with its sentence.
fn passage(words: &[&str], gap: Range<usize>, is_open: bool) -> String {
    let before = words[..gap.start].iter().rev().take(NEARBY);
    let before = before.take_while(|word| !ends_sentence(word)).count();
    let after = &words[gap.end..];
    let after = &after[..after.len().min(if is_open { NEARBY } else { 0 })];
    let after = after
        .iter()
        .position(|word| ends_sentence(word))
        .map_or(after.len(), |last| last + 1);
    words[gap.start - before..gap.end + after].join(" ")
}

fn ends_sentence(word: &str) -> bool {
    word.trim_end_matches(['"', '\'', ')', ']', '”', '’'])
        .ends_with(['.', '!', '?', ':'])
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    const TEXT: &str = "The old mill by the river was a quiet place. Farmers met there \
        after work and talked about the weather. In winter the wheel froze.";

    fn passages(a: &str, b: &str) -> Vec<[String; 2]> {
        differing_passages(a, b).unwrap()
    }

    fn rejection(a: &str, b: &str) -> String {
        differing_passages(a, b).unwrap_err().detail
    }

    #[test]
    fn a_shared_text_is_left_out() {
        let questions = ["Who built the mill?", "Why did the farmers leave?"];
        for layout in [
            "{t} {q}",
            "{q} {t}",
            "Text: {t} Question: {q}",
            "{t} {q} {t}",
        ] {
            let [a, b] = questions.map(|q| layout.replace("{t}", TEXT).replace("{q}", q));
            assert_eq!(passages(&a, &b), [questions], "{layout}");
        }
    }

    #[test]
    fn a_sentence_can_end_with_a_closing_quote() {
        let [a, b] = ["Who said it?", "Why did they leave?"];
        let ask = |question: &str| format!("{TEXT} They said: \"Never again!\" {question}");
        assert_eq!(passages(&ask(a), &ask(b)), [[a, b]]);
    }

    #[test]
    fn every_difference_is_its_own_passage() {
        let text = TEXT.replace("quiet", "loud");
        assert_eq!(
            passages(
                &format!("Hi! {TEXT} Who built the mill?"),
                &format!("Hello! {text} Who sold the mill?"),
            ),
            [
                ["Hi!", "Hello!"],
                [
                    "the river was a quiet place.",
                    "the river was a loud place."
                ],
                ["Who built the mill?", "Who sold the mill?"],
            ]
        );
    }

    #[test]
    fn a_difference_keeps_the_words_around_it() {
        let sentence = "which of the plants on my balcony {} well in summer when it is hot";
        let [a, b] = ["grow", "smell"].map(|word| sentence.replace("{}", word));
        assert_eq!(
            passages(&a, &b),
            [[
                "plants on my balcony grow well in summer when",
                "plants on my balcony smell well in summer when"
            ]]
        );
        // New words belong to the sentence that they stand in.
        let more = sentence.replace("{}", "really grow");
        assert_eq!(
            passages(&a, &more),
            [[
                "plants on my balcony grow well in summer",
                "plants on my balcony really grow well in summer"
            ]]
        );
    }

    #[test]
    fn short_or_unrelated_prompts_are_compared_as_a_whole() {
        for (a, b) in [
            ("How do I change the oil?", "How do I change the tires?"),
            (
                "Hi! How do I reset my password?",
                "How do I reset my password? Thanks!",
            ),
            // Seven words in a row are a common phrase, not a shared text.
            (
                "My neighbor wants to know how to get rid of the ants near our house.",
                "Tell a beginner how to get rid of the ants that live in the garden.",
            ),
            (
                "I moved into a flat last summer and the radiator in my bedroom stays cold.",
                "Since we live here, one of the heaters does not get warm. What can I do?",
            ),
        ] {
            assert!(passages(a, b).is_empty(), "{a} / {b}");
        }
    }

    #[test]
    fn prompts_of_twelve_words_are_short() {
        let ask = |words: usize, last: &str| "How ".repeat(words - 1) + last;
        assert!(passages(&ask(12, "old?"), &ask(12, "new?")).is_empty());
        assert_eq!(
            passages(&ask(13, "old?"), &ask(13, "new?")),
            [["How How How How old?", "How How How How new?"]]
        );
    }

    #[test]
    fn text_on_one_side_only_is_a_difference() {
        let short = "Who built the mill?";
        for question in [short, &format!("{TEXT} {short}")] {
            for more in [
                format!("{question} Answer in French, and use no more than ten words."),
                format!("Answer in French, and use no more than ten words. {question}"),
            ] {
                assert_eq!(rejection(question, &more), "text on one side only");
                assert_eq!(rejection(&more, question), "text on one side only");
            }
        }
    }

    #[test]
    fn moved_text_is_a_difference() {
        let other = "A browser can keep a copy of a response and use it again later.";
        assert_eq!(
            rejection(
                &format!("A: {TEXT} B: {other} Which one is longer?"),
                &format!("A: {other} B: {TEXT} Which one is longer?"),
            ),
            "shared text in another place"
        );
    }

    #[test]
    fn a_long_passage_cannot_be_compared() {
        let list = |word: &str| (0..40).map(|i| format!("{word}{i}")).collect::<Vec<_>>();
        let [a, b] = ["apple", "pear"].map(|word| list(word).join(" "));
        assert_eq!(rejection(&a, &b), "too long to compare");
        // One word can be long too, such as minified JSON.
        let ask = |word: &str| format!("{TEXT} {word}");
        assert_eq!(
            passages(&ask(&"é".repeat(300)), &ask(&"è".repeat(300))).len(),
            1
        );
        assert_eq!(
            rejection(&ask(&"é".repeat(301)), &ask("è")),
            "too long to compare"
        );
    }

    #[test]
    fn differences_that_are_far_apart_cannot_be_compared() {
        let ask = |words: usize, first: &str, last: &str| {
            let text: Vec<_> = (0..words).map(|i| format!("word{i}")).collect();
            format!("{first} {} {last}", text.join(" "))
        };
        assert_eq!(
            passages(&ask(4_998, "a", "b"), &ask(4_998, "c", "d")).len(),
            2
        );
        assert_eq!(
            rejection(&ask(4_999, "a", "b"), &ask(4_999, "c", "d")),
            "too long to compare"
        );
    }

    #[test]
    fn too_many_differences_cannot_be_compared() {
        let steps = |count: usize, word: &str| {
            let step = |i| format!("Step {i} is to take the {word} box from the shelf.");
            (0..count).map(step).collect::<Vec<_>>().join(" ")
        };
        assert_eq!(passages(&steps(8, "red"), &steps(8, "blue")).len(), 8);
        assert_eq!(
            rejection(&steps(9, "red"), &steps(9, "blue")),
            "too many differences"
        );
    }

    proptest! {
        // The promise: whatever differs is compared, in the whole prompts or in a passage.
        #[test]
        fn no_difference_goes_unseen(
            text in prop::collection::vec("[a-c]{1,2}[.]?", 1..60),
            cuts in prop::collection::vec((0usize..60, 0usize..3, prop::collection::vec("[a-e]{1,2}[.?]?", 0..3)), 0..5),
        ) {
            let mut changed = text.clone();
            for (at, remove, insert) in cuts {
                let at = at.min(changed.len());
                let end = (at + remove).min(changed.len());
                changed.splice(at..end, insert);
            }
            let (a, b) = (text.join(" "), changed.join(" "));
            if let Ok(found) = differing_passages(&a, &b) {
                let compared = if found.is_empty() { vec![[a.clone(), b.clone()]] } else { found };
                let count = |text: &str, word: &str| text.split(' ').filter(|w| *w == word).count() as i32;
                for word in a.split(' ').chain(b.split(' ')) {
                    let differs: i32 = compared.iter().map(|[a, b]| count(a, word) - count(b, word)).sum();
                    prop_assert_eq!(differs, count(&a, word) - count(&b, word), "{} in {:?}", word, compared);
                }
            }
        }

        #[test]
        fn never_panics(a in "\\PC*", b in "\\PC*") {
            let _ = differing_passages(&a, &b);
        }
    }
}
