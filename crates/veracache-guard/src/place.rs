//! Where the numbers of a prompt stand, told by the words around them.

/// How many words on each side of a number tell its place.
const NEARBY: usize = 12;

/// How many pairs of numbers to compare at most, so that no prompt can keep the guard
/// busy. Numbers with more pairs than that count as traded.
const MAX_PAIRS: usize = 10_000;

/// A number and its place in a prompt.
pub(crate) struct Placed<'a> {
    pub(crate) value: &'a str,
    /// The words before and after it.
    words: [&'a str; 2],
    position: usize,
}

/// Joins each number with the words around it, as in `what is|10|divided by`. The
/// gaps are the words before the first number, between two, and after the last.
pub(crate) fn join(numbers: &[String], gaps: &[Vec<&str>]) -> Vec<String> {
    let joined = numbers.iter().zip(gaps.windows(2)).map(|(number, gaps)| {
        let (before, after) = (words_before(&gaps[0]), words_after(&gaps[1]));
        format!("{}|{number}|{}", before.join(" "), after.join(" "))
    });
    joined.collect()
}

/// The words of a gap that belong to the number after it. "And" and "or" start a new
/// part, as in "Ann is 30 and Bob is 25".
pub(crate) fn words_before<'a, 'b>(gap: &'b [&'a str]) -> &'b [&'a str] {
    let start = gap.iter().rposition(is_joint).map_or(0, |joint| joint + 1);
    &gap[start.max(gap.len().saturating_sub(NEARBY))..]
}

fn words_after<'a, 'b>(gap: &'b [&'a str]) -> &'b [&'a str] {
    let end = gap.iter().position(is_joint).unwrap_or(gap.len());
    &gap[..end.min(NEARBY)]
}

fn is_joint(word: &&str) -> bool {
    matches!(*word, "and" | "or")
}

/// Splits what [`join`] has joined. The numbers must be in prompt order.
pub(crate) fn split(numbers: &[String]) -> Vec<Placed<'_>> {
    let split = numbers.iter().enumerate().map(|(position, number)| {
        let mut parts = number.splitn(3, '|');
        let (value, words) = match (parts.next(), parts.next(), parts.next()) {
            (Some(before), Some(value), Some(after)) => (value, [before, after]),
            _ => (number.as_str(), ["", ""]),
        };
        Placed {
            value,
            words,
            position,
        }
    });
    split.collect()
}

/// Whether two numbers traded places, as in "10 divided by 2" and "2 divided by 10".
/// Both lists must hold the same numbers, sorted alike.
pub(crate) fn traded(a: &[Placed], b: &[Placed]) -> bool {
    let stays: Vec<bool> = a
        .iter()
        .zip(b)
        .map(|(a, b)| a.position == b.position && a.words == b.words)
        .collect();
    let moved: Vec<usize> = (0..a.len()).filter(|&i| !stays[i]).collect();
    let is_traded = |i: usize, j: usize| {
        let same_order = (a[i].position < a[j].position) == (b[i].position < b[j].position);
        a[i].value != a[j].value
            && !(stays[j] && same_order)
            && is_pair_traded([&a[i], &a[j]], [&b[i], &b[j]], same_order)
    };
    moved.len() * a.len() > MAX_PAIRS
        || moved.iter().any(|&i| (0..a.len()).any(|j| is_traded(i, j)))
}

/// Whether two numbers traded places. A word that stands on one side of only one of
/// them tells whose place that is.
fn is_pair_traded<'a>(a: [&Placed<'a>; 2], b: [&Placed<'a>; 2], same_order: bool) -> bool {
    let (mut kept, mut moved, mut left) = ([false; 2], false, false);
    for side in 0..2 {
        let words = |number: &Placed<'a>| number.words[side];
        let mut gone = [false; 2];
        for (i, j) in [(0, 1), (1, 0)] {
            kept[i] |= share_a_word([a[i], b[i]].map(words), &[a[j], b[j]].map(words));
            gone[i] = share_a_word([a[i], b[j]].map(words), &[a[j], b[i]].map(words));
            // The word may still stand on the other side of its number.
            left |= gone[i]
                && share_a_word([a[i], b[j]].map(words), &[a[j].words, b[i].words].concat());
        }
        // Each number now has a word of the other one.
        if gone == [true; 2] {
            return true;
        }
        moved |= gone != [false; 2];
    }
    if same_order {
        left || moved && kept != [true; 2]
    } else {
        // "For 3 days, take 5 mg" moves the numbers, but with their words.
        kept == [false; 2]
    }
}

/// Whether two texts share a word that none of the others has.
fn share_a_word(texts: [&str; 2], others: &[&str]) -> bool {
    let has = |text: &str, word: &str| text.split_ascii_whitespace().any(|other| other == word);
    let mut words = texts[0].split_ascii_whitespace();
    words.any(|word| has(texts[1], word) && !others.iter().any(|other| has(other, word)))
}
