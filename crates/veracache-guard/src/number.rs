use veracache_core::{Analyzed, Guard, RejectReason, fold_variants};

use crate::place::{Placed, join, split, traded, words_before};
use crate::unit::units;

/// Rejects a candidate whose numbers or units differ from the query's, or stand in
/// each other's places.
#[derive(Debug, Clone, Copy, Default)]
pub struct NumberGuard;

impl Guard for NumberGuard {
    fn name(&self) -> &'static str {
        "number"
    }

    fn check(&self, query: &Analyzed, candidate: &Analyzed) -> Result<(), RejectReason> {
        let [a, b] = [query, candidate].map(|side| {
            let mut numbers = split(&side.numbers);
            numbers.sort_by_key(sort_key);
            numbers
        });
        // "How many days until Christmas" is also asked as "how long until Christmas".
        let is_unit = |number: &Placed| units(number.value).is_some();
        if (a.is_empty() || b.is_empty()) && a.iter().chain(&b).all(is_unit) {
            return Ok(());
        }
        if a.len() != b.len() || !a.iter().zip(&b).all(|(a, b)| is_same(a.value, b.value)) {
            return Err(RejectReason::new(self.name(), "numbers or units differ"));
        }
        if traded(&a, &b) {
            return Err(RejectReason::new(self.name(), "numbers traded places"));
        }
        Ok(())
    }
}

/// "1 hour" is the same as "an hour", so both sort as "hour".
fn sort_key<'a>(number: &Placed<'a>) -> &'a str {
    number.value.strip_prefix("1 ").unwrap_or(number.value)
}

/// Whether two numbers are the same. The unit of "10k" is open, so it is the same
/// as both "10,000" and "10,000 meters". "1 hour" is the same as "an hour".
fn is_same(a: &str, b: &str) -> bool {
    let is_short_for = |short: &str, long: &str| {
        let number = short.strip_suffix(" ?");
        number.is_some_and(|number| long.split(' ').next() == Some(number))
            || long.strip_prefix("1 ") == Some(short)
    };
    a == b || is_short_for(a, b) || is_short_for(b, a)
}

fn has_digit(text: &str) -> bool {
    text.contains(|c: char| c.is_ascii_digit())
}

// "one" is left out: it is usually a pronoun, as in "which one is better".
const CARDINALS: [(&str, u64); 26] = [
    ("two", 2),
    ("three", 3),
    ("four", 4),
    ("five", 5),
    ("six", 6),
    ("seven", 7),
    ("eight", 8),
    ("nine", 9),
    ("ten", 10),
    ("eleven", 11),
    ("twelve", 12),
    ("thirteen", 13),
    ("fourteen", 14),
    ("fifteen", 15),
    ("sixteen", 16),
    ("seventeen", 17),
    ("eighteen", 18),
    ("nineteen", 19),
    ("twenty", 20),
    ("thirty", 30),
    ("forty", 40),
    ("fifty", 50),
    ("sixty", 60),
    ("seventy", 70),
    ("eighty", 80),
    ("ninety", 90),
];

const ORDINALS: [(&str, u64); 20] = [
    ("first", 1),
    ("second", 2),
    ("third", 3),
    ("fourth", 4),
    ("fifth", 5),
    ("sixth", 6),
    ("seventh", 7),
    ("eighth", 8),
    ("ninth", 9),
    ("tenth", 10),
    ("eleventh", 11),
    ("twelfth", 12),
    ("thirteenth", 13),
    ("fourteenth", 14),
    ("fifteenth", 15),
    ("sixteenth", 16),
    ("seventeenth", 17),
    ("eighteenth", 18),
    ("nineteenth", 19),
    ("twentieth", 20),
];

const SCALES: [(&str, u64); 4] = [
    ("hundred", 100),
    ("thousand", 1_000),
    ("million", 1_000_000),
    ("billion", 1_000_000_000),
];

fn lookup(table: &[(&str, u64)], word: &str) -> Option<u64> {
    table
        .iter()
        .find(|(name, _)| *name == word)
        .map(|(_, value)| *value)
}

/// A number being spelled out across several words.
#[derive(Default)]
struct SpelledNumber {
    total: u64,
    current: u64,
    active: bool,
}

impl SpelledNumber {
    fn add(&mut self, value: u64) {
        self.current = self.current.saturating_add(value);
        self.active = true;
    }

    fn scale(&mut self, scale: u64) {
        let scaled = self.current.max(1).saturating_mul(scale);
        if scale == 100 {
            self.current = scaled;
        } else {
            self.total = self.total.saturating_add(scaled);
            self.current = 0;
        }
        self.active = true;
    }

    /// Whether the number ends in ones or teens, so no ordinal can follow it.
    fn has_ones(&self) -> bool {
        !self.current.is_multiple_of(10) || self.current % 100 == 10
    }

    fn finish(&mut self, numbers: &mut Vec<String>) {
        if self.active {
            let value = self.total.saturating_add(self.current);
            numbers.push(value.to_string());
        }
        *self = Self::default();
    }
}

/// Whether a character means more than its plain form, such as the `²` in `5²` and
/// the `ˣ` in `2ˣ`. Wide and bold letters and ligatures only look different. Any
/// other variant counts, because a lost match costs less than a wrong answer.
fn is_special(c: char) -> bool {
    if c.is_ascii() || matches!(c, '！'..='～' | '𝐀'..='𝟿' | 'ﬀ'..='ﬆ') {
        return false;
    }
    let plain = fold_variants(c.encode_utf8(&mut [0; 4]));
    // The ranges hold the signs of powers and indices.
    matches!(c, '⁺'..='⁾' | '₊'..='₎')
        || c.is_numeric()
        || (!plain.contains(c) && plain.contains(char::is_alphanumeric))
}

/// Splits text into words, keeping numbers such as `3.5`, `.5`, and `10,000` whole.
fn words(text: &str) -> impl Iterator<Item = &str> {
    let is_part =
        |c: char| c.is_alphanumeric() || is_special(c) || matches!(c, '.' | ',' | '%' | '\'' | '’');
    text.split(move |c| !is_part(c))
        .flat_map(|word| {
            // "2023's" is only 2023.
            let word = word.trim_end_matches(['.', ',']);
            let owner = word.strip_suffix("'s").or(word.strip_suffix("’s"));
            owner.unwrap_or(word).split(['\'', '’'])
        })
        .map(|word| match word.strip_prefix('.') {
            Some(rest) if rest.starts_with(|c: char| c.is_ascii_digit()) => word,
            _ => word.trim_matches(['.', ',']),
        })
        .filter(|word| !word.is_empty())
}

/// Lowercases a word. Case tells the megabit `Mb` from `MB`, and `mW` from `MW`.
fn lowercase(word: &str) -> String {
    let lower = word.to_lowercase();
    if ["Kb", "Mb", "Gb"].iter().any(|bits| word.ends_with(bits)) {
        lower + "it"
    } else if word.ends_with("mW") {
        lower.replace("mw", "milliwatt")
    } else {
        lower
    }
}

/// Returns the words with special characters, such as `5²` and `1½`, as written and
/// in order, as one number. [`extract_numbers`] reads the same text with plain
/// characters, where `5²` is 52, so both are needed.
pub(crate) fn extract_special_words(text: &str) -> Option<String> {
    let special: Vec<&str> = words(text)
        .filter(|word| word.contains(is_special))
        .collect();
    (!special.is_empty()).then(|| special.join(" ").to_lowercase())
}

/// Whether the words ask for "the difference between" two things. A percentage or time
/// difference can depend on their order.
fn is_difference(words: &[&str]) -> bool {
    let named = |word: &&str| matches!(*word, "difference" | "differences");
    words
        .iter()
        .position(named)
        .is_some_and(|i| words.get(i + 1) == Some(&"between") && (i == 0 || words[i - 1] == "the"))
}

/// What stands right before a word.
#[derive(Clone, Copy, PartialEq)]
enum Before {
    Number,
    Unit,
    Word,
}

/// Extracts numbers and units in a canonical form and in prompt order, each with the
/// words around it. A unit right after a number belongs to it, as in `5 mg`.
pub(crate) fn extract_numbers(text: &str) -> Vec<String> {
    let text = text.replace("per cent", "percent");
    let text = text.replace("Bps", "B/s").replace('/', " per ");
    let tokens: Vec<String> = words(&text).map(lowercase).collect();

    let mut numbers = Vec::new();
    let mut gaps = vec![Vec::new()];
    let mut spelled = SpelledNumber::default();
    let mut before = Before::Word;
    for (i, token) in tokens.iter().enumerate() {
        let next = tokens.get(i + 1).map_or("", String::as_str);
        let next_is_scale = lookup(&SCALES, next).is_some();
        // "5 second" is a time, but "twenty second" can be the 22nd.
        let is_time = token == "second" && (before != Before::Word || spelled.has_ones());
        // "30 years old" is only 30, and "the year 2000" is only 2000.
        let is_age = matches!(token.as_str(), "year" | "years") && matches!(next, "old" | "olds");
        let is_date = token == "year" && next.len() == 4 && next.parse::<u16>().is_ok();

        if is_age || is_date {
            continue;
        } else if let Some(value) = lookup(&CARDINALS, token) {
            spelled.add(value);
        } else if token == "one" && (spelled.active || next_is_scale) {
            spelled.add(1);
        } else if let Some(scale) = lookup(&SCALES, token) {
            spelled.scale(scale);
        } else if let Some(value) = lookup(&ORDINALS, token).filter(|_| !is_time) {
            spelled.add(value);
            spelled.finish(&mut numbers);
            before = Before::Word;
        } else {
            if spelled.active {
                before = Before::Number;
            }
            spelled.finish(&mut numbers);
            gaps.resize(numbers.len() + 1, Vec::new());
            before = push_word(token, before, &mut numbers);
            if before == Before::Word && numbers.len() < gaps.len() {
                gaps[numbers.len()].push(token.as_str());
            }
        }
    }
    spelled.finish(&mut numbers);
    gaps.resize(numbers.len() + 1, Vec::new());
    sort_free_pairs(&mut numbers, &gaps);
    join(&numbers, &gaps)
}

/// Sorts the numbers whose order means nothing, so "PS5 or PS4" is "PS4 or PS5".
fn sort_free_pairs(numbers: &mut [String], gaps: &[Vec<&str>]) {
    let is_plain = |number: &str| number.bytes().all(|b| b.is_ascii_digit());
    let is_period = |name: &str| units(name).is_some() || matches!(name, "q1" | "q2" | "q3" | "q4");
    // More numbers than two can belong together, as in "3 times 4 or 2 times 5".
    let is_only_pair = numbers.len() == 2;
    for i in 1..numbers.len() {
        let (a, b) = (&numbers[i - 1], &numbers[i]);
        let before = words_before(&gaps[i - 1]);
        let is_free = match gaps[i].split_first() {
            // "Q3 2024" is "2024 Q3", and "week 3" is "the third week".
            None => is_period(a) && is_plain(b),
            Some((&"or", name)) => is_only_pair && before.ends_with(name),
            Some((&"and", name)) => is_only_pair && before.ends_with(name) && is_difference(before),
            _ => false,
        };
        if is_free && b < a {
            numbers.swap(i - 1, i);
        }
    }
}

/// Adds the numbers and units that a word stands for, and tells what it was.
fn push_word(word: &str, before: Before, numbers: &mut Vec<String>) -> Before {
    match word {
        "per" => return Before::Unit,
        "degree" | "degrees" => return before,
        // These are units only after a number or a unit, as "I am 30" shows.
        "am" | "a.m" | "cup" | "m" | "ma" | "min" | "mo" | "ms" | "pm" | "p.m" | "s" | "v"
        | "w"
            if before == Before::Word =>
        {
            return Before::Word;
        }
        _ if !has_digit(word) => return push_units(word, before, numbers),
        _ => {}
    }

    let end = word.find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | ',')));
    let (digits, suffix) = word.split_at(end.unwrap_or(word.len()));
    let zeros = match suffix {
        "k" => 3,
        "m" => 6,
        "b" => 9,
        _ => 0,
    };
    let value = digits.replace(',', "");
    let (whole, fraction) = value.split_once('.').unwrap_or((&value, ""));
    if zeros > 0 && fraction.len() <= zeros && !fraction.contains('.') {
        let scaled = canonical(&format!("{whole}{fraction:0<zeros$}"));
        numbers.push(format!("{scaled} ?"));
        return Before::Number;
    }
    match suffix {
        "" => {
            push_digits(digits, numbers);
            Before::Number
        }
        "st" | "nd" | "rd" | "th" => {
            push_digits(digits, numbers);
            Before::Word
        }
        _ if units(suffix).is_some() => {
            push_digits(digits, numbers);
            push_units(suffix, Before::Number, numbers)
        }
        // A name such as "b12" or "1080p". No digit may go unnoticed.
        _ => {
            numbers.push(word.to_owned());
            Before::Word
        }
    }
}

fn push_units(word: &str, mut before: Before, numbers: &mut Vec<String>) -> Before {
    let Some(units) = units(word) else {
        return Before::Word;
    };
    for unit in units.split(' ') {
        match numbers.last_mut() {
            // "$5 monthly" is "$5 per month", not 5 months.
            _ if unit == "per" => {}
            Some(number) if before == Before::Number => {
                *number = format!("{} {unit}", number.trim_end_matches(" ?"));
            }
            _ => numbers.push(unit.to_owned()),
        }
        before = Before::Unit;
    }
    before
}

fn push_digits(digits: &str, numbers: &mut Vec<String>) {
    let groups: Vec<&str> = digits.split(',').collect();
    let thousands = groups[0].len() <= 3 && groups[1..].iter().all(|group| group.len() == 3);
    if thousands {
        numbers.push(canonical(&groups.concat()));
    } else {
        let groups = groups.iter().filter(|group| !group.is_empty());
        numbers.extend(groups.map(|group| canonical(group)));
    }
}

// Decimals stay as written, because version 3.10 is not version 3.1.
fn canonical(digits: &str) -> String {
    if digits.starts_with('.') {
        return format!("0{digits}");
    }
    if digits.contains('.') {
        return digits.to_owned();
    }
    match digits.trim_start_matches('0') {
        "" => "0".to_owned(),
        trimmed => trimmed.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use veracache_core::Analyzer;

    use super::*;
    use crate::{DateGuard, EnglishAnalyzer};

    /// The numbers in a text, without the words around them.
    fn numbers(text: &str) -> Vec<String> {
        let numbers = extract_numbers(text);
        let mut values: Vec<String> = split(&numbers).iter().map(|n| n.value.to_owned()).collect();
        values.sort();
        values
    }

    #[test]
    fn plain_integers_and_years() {
        assert_eq!(numbers("the 2018 World Cup"), ["2018"]);
        assert_eq!(numbers("no numbers here"), Vec::<String>::new());
    }

    #[test]
    fn quarters_stay_tagged() {
        assert_eq!(numbers("revenue in Q3 2024"), ["2024", "q3"]);
        assert_ne!(numbers("Q2"), numbers("Q3"));
        assert_ne!(numbers("Q3"), numbers("3"));
    }

    #[test]
    fn thousands_separators_and_suffixes() {
        assert_eq!(numbers("10,000 meters"), ["10000 m"]);
        assert_eq!(numbers("walk 10k"), ["10000 ?"]);
        assert_eq!(numbers("80K salary"), ["80000 ?"]);
        assert_eq!(numbers("1.5m users"), ["1500000 ?"]);
        assert_eq!(numbers("0.25k and .5k"), ["250 ?", "500 ?"]);
        assert_eq!(numbers("1.2345k"), ["1.2345k"]);
        assert_eq!(numbers("2b market"), ["2000000000 ?"]);
    }

    #[test]
    fn comma_lists_are_separate_numbers() {
        assert_eq!(numbers("pick 1,2,3"), ["1", "2", "3"]);
    }

    #[test]
    fn percent_is_the_number() {
        assert_eq!(numbers("15% of 200"), numbers("15 percent of 200"));
    }

    #[test]
    fn decimals_keep_their_digits() {
        assert_eq!(numbers("Python 3.11."), ["3.11"]);
        assert_ne!(numbers("3.10"), numbers("3.1"));
        assert_ne!(numbers("3.11"), numbers("3.12"));
    }

    #[test]
    fn ordinals_match_words_and_digits() {
        assert_eq!(numbers("the 16th president"), ["16"]);
        assert_eq!(numbers("the sixteenth president"), ["16"]);
        assert_eq!(numbers("the 2nd largest"), numbers("the second largest"));
        assert_eq!(numbers("the 1st"), numbers("the first"));
        assert_eq!(numbers("the 3rd"), numbers("the third"));
    }

    #[test]
    fn number_words_match_digits() {
        assert_eq!(numbers("two plus two"), ["2", "2"]);
        assert_eq!(numbers("five tips"), numbers("5 tips"));
        assert_eq!(numbers("a seven-day forecast"), numbers("a 7 day forecast"));
        assert_eq!(numbers("twenty one days"), ["21 day"]);
        assert_eq!(numbers("two hundred"), ["200"]);
        assert_eq!(numbers("one hundred"), ["100"]);
        assert_eq!(numbers("three thousand five hundred"), ["3500"]);
    }

    #[test]
    fn bare_one_is_not_a_number() {
        assert!(numbers("which one is better").is_empty());
    }

    /// Whether the guard accepts a pair, in both directions.
    fn agree(a: &str, b: &str) -> bool {
        let [a, b] = [a, b].map(|text| EnglishAnalyzer.analyze(text).unwrap());
        assert_eq!(NumberGuard.check(&a, &b), NumberGuard.check(&b, &a));
        NumberGuard.check(&a, &b).is_ok()
    }

    #[test]
    fn no_digit_is_skipped() {
        for (a, b) in [
            ("take 200mg", "take 800mg"),
            ("vitamin B6", "vitamin B12"),
            ("a 1080p screen", "a 720p screen"),
            ("error E0282", "error E0308"),
            ("is 5G ready", "is 4G ready"),
            ("solve 2x + 1", "solve 3x + 1"),
        ] {
            assert!(!agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn a_unit_is_the_same_in_any_spelling() {
        for (a, b) in [
            ("take 200mg", "take 200 milligrams"),
            ("take 200 μg", "take 200 mcg"),
            ("a 2kg chicken", "a chicken of 2 kilos"),
            ("at 7am", "at 7 a.m."),
            ("drive 60 mph", "drive 60 miles per hour"),
            ("cycle at 60 km/h", "cycle at 60 kmph"),
            ("a wind of 5 m/s", "a wind of 5 meters per second"),
            ("16GB of RAM", "16 gigs of RAM"),
            ("a 30s plank", "a plank for 30 seconds"),
            ("100 m in 10 s", "100 meters in 10 seconds"),
            ("my $5/mo plan", "my $5 a month plan"),
            ("a 100 Mbps line", "a line with 100 megabits per second"),
            ("a 5 mb file", "a 5 MB file"),
            ("copy at 100 MBps", "copy at 100 MB/s"),
            ("the 5 second rule", "the five second rule"),
            ("a 10 second clip", "a ten second clip"),
            ("a 25 second clip", "a twenty five second clip"),
            ("800 mg of it a day", "800 mg of it daily"),
            ("my $5/month plan", "my $5 monthly plan"),
            ("in week 3", "in the third week"),
            ("20°C in F", "20 degrees Celsius in Fahrenheit"),
            ("15% of 200", "15 per cent of 200"),
            ("a 500 sqft flat", "a flat of 500 square feet"),
            ("a 60 kWh battery", "a battery of 60 kilowatt hours"),
            ("five miles", "5 miles"),
            ("Paris in 1 hour", "Paris in one hour"),
            ("Paris in 1 hour", "Paris in an hour"),
        ] {
            assert!(agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn another_unit_or_none_is_a_difference() {
        for (a, b) in [
            ("take 200 mg", "take 200 g"),
            ("take 200mg", "take 200mcg"),
            ("10 mg/kg for a child", "10 mg for a child"),
            ("10 mg/l in water", "10 mg in water"),
            ("fuel at 60 km/h", "fuel for 60 km"),
            ("8 hours a day", "8 hours a week"),
            ("800 mg a day", "800 mg"),
            ("$50 a year", "$50"),
            ("at 7 am", "at 7 pm"),
            ("20 degrees C", "20 degrees F"),
            ("raise it by 10%", "raise it by 10"),
            ("week 8", "month 8"),
            ("a 3 day trip", "a 3 city trip"),
            ("500 sq ft", "500 ft"),
            ("5 acres of land", "5 hectares of land"),
            ("2 dozen eggs", "2 eggs"),
            ("take 1 g of it", "take it"),
            ("Paris in 1 hour", "Paris in one day"),
            ("a shock of 2 mA", "a shock of 2 A"),
            ("8 bytes", "8 bits"),
            ("10 GB at 100 Mb/s", "10 GB at 100 MB/s"),
            ("10 GB at 100 Mbps", "10 GB at 100 MBps"),
            ("a 5 Kb file", "a 5 KB file"),
            ("a 5 mW laser", "a 5 MW laser"),
            ("12 px", "12 pt"),
            ("'sixty' in French", "'seventy' in French"),
        ] {
            assert!(!agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn a_unit_belongs_to_its_number() {
        for (a, b) in [
            ("5 mg for 3 days", "3 mg for 5 days"),
            ("2 tablets of 5 mg", "5 tablets of 2 mg"),
            ("in week 3", "in 3 weeks"),
            ("in my 3rd month", "in 3 months"),
            ("in my third month", "in 3 months"),
            ("2 and a half hours", "2 hours"),
        ] {
            assert!(!agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn units_without_a_number_differ_only_from_other_units() {
        for (a, b) in [
            ("days until Christmas", "hours until Christmas"),
            ("learn it in a week", "learn it in a month"),
            ("feet in a mile", "yards in a mile"),
        ] {
            assert!(!agree(a, b), "{a} / {b}");
        }
        for (a, b) in [
            ("how many days until Christmas", "how long until Christmas"),
            ("healthy everyday habits", "healthy daily habits"),
            ("one day in Rome", "a day in Rome"),
        ] {
            assert!(agree(a, b), "{a} / {b}");
        }
        assert!(!agree("what is xⁿ", "what is x"));
    }

    #[test]
    fn a_leading_point_is_a_decimal_point() {
        assert!(agree("take .5 mg", "take 0.5mg"));
        assert!(!agree("take .5 mg", "take 5 mg"));
        assert!(agree("wait ...5", "wait 5"));
    }

    #[test]
    fn words_that_only_look_like_units_are_ignored() {
        for (a, b) in [
            ("I'm 30", "I am 30 years old"),
            ("gifts for 30 year olds", "gifts at age 30"),
            ("in the year 2000", "in 2000"),
            ("2023's best movie", "best movie of 2023"),
            ("2023’s best movie", "best movie of 2023"),
            ("India v Australia in 2023", "India vs Australia in 2023"),
            ("MS Word 2016", "Microsoft Word 2016"),
            ("the min of 3 numbers", "the minimum of 3 numbers"),
        ] {
            assert!(agree(a, b), "{a} / {b}");
        }
        assert!(!agree("an 18 month old", "an 18 year old"));
    }

    #[test]
    fn a_short_form_leaves_its_unit_open() {
        for (a, b) in [
            ("walk 10k", "a 10,000 meter walk"),
            ("walk 10k meters", "a 10,000 meter walk"),
            ("a salary of 80k", "a salary of 80,000"),
        ] {
            assert!(agree(a, b), "{a} / {b}");
        }
        for (a, b) in [
            ("walk 10k", "walk 10,000 meters a day"),
            ("80k a month", "80k a week"),
            ("walk 10k", "walk 10,000 or 20,000"),
            ("walk 10k meters", "walk 10k feet"),
        ] {
            assert!(!agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn leading_zeros_are_ignored() {
        assert_eq!(numbers("007"), ["7"]);
        assert_eq!(numbers("0"), ["0"]);
    }

    #[test]
    fn numbers_that_trade_places_are_a_difference() {
        for (a, b) in [
            ("10 divided by 2", "2 divided by 10"),
            ("what is 10 minus 4", "what is 4 minus 10"),
            ("what is 10 - 4", "what is 4 - 10"),
            ("is 3/4 enough", "is 4/3 enough"),
            ("2 to the power of 10", "10 to the power of 2"),
            ("Python 3.11 to 3.12", "Python 3.12 to 3.11"),
            (
                "can 3 people sit in 5 chairs",
                "can 5 people sit in 3 chairs",
            ),
            ("2 adults and 3 children", "3 adults and 2 children"),
            ("5 out of 8 as a percentage", "8 out of 5 as a percentage"),
            ("the log base 2 of 8", "the log base 8 of 2"),
            ("if x = 10 and y = 2", "if x = 2 and y = 10"),
            (
                "is version 2 newer than version 3",
                "is version 3 newer than version 2",
            ),
            ("is 5 a factor of 20", "is 20 a factor of 5"),
            (
                "Tom and Ann have 3 and 5 apples",
                "Tom and Ann have 5 and 3 apples",
            ),
            ("2 plus 3 squared", "3 plus 2 squared"),
            ("from 5 kg to 3 kg", "from 3 kg to 5 kg"),
            ("mp3 to mp4", "mp4 to mp3"),
            ("ten divided by two", "two divided by ten"),
            ("the second of 3 parts", "the third of 2 parts"),
            (
                "how many feet are in a yard",
                "how many yards are in a foot",
            ),
            ("the derivative of 2x - 5", "the derivative of 5 - 2x"),
            (
                "the increase between 50 and 80",
                "the increase between 80 and 50",
            ),
            (
                "is 3 times 4 or 2 times 5 more",
                "is 3 times 2 or 4 times 5 more",
            ),
            ("walk 5 km or run 3 km", "walk 3 km or run 5 km"),
            (
                "the percentage difference between 50 and 80",
                "the percentage difference between 80 and 50",
            ),
            (
                "the difference between group 5 and team 3",
                "the difference between group 3 and team 5",
            ),
            (
                "the difference between 3 times 4 and 2 times 5",
                "the difference between 3 times 2 and 4 times 5",
            ),
            (
                "the difference between 3 and 5 times 2",
                "the difference between 5 and 3 times 2",
            ),
            ("the difference of 10 and 2", "the difference of 2 and 10"),
            ("Q3 - Q2 revenue", "Q2 - Q3 revenue"),
            // 8 stays where it is, but 7 jumps over it.
            ("add 7, 8, and also 9", "also 9, 8, 7"),
        ] {
            assert!(!agree(a, b), "{a} / {b}");
        }
        assert!(!agree("2 and 2", "2"));
        // A "|" in the prompt is not the one that keeps a number and its words apart.
        assert!(!agree("a|b|10|c", "a|b|20|c"));
    }

    #[test]
    fn words_that_trade_places_are_a_difference() {
        for (a, b) in [
            (
                "a room for 2 adults and 3 kids",
                "a room for 2 kids and 3 adults",
            ),
            (
                "feed 2 adults with 3 kids today",
                "feed 2 kids with 3 adults today",
            ),
            (
                "if x = 10 and y = 2, what is x",
                "if y = 10 and x = 2, what is x",
            ),
            ("book 3, chapter 2", "chapter 3 of book 2"),
            (
                "800 mg in the morning and 400 mg at night",
                "800 mg at night and 400 mg in the morning",
            ),
            (
                "the maximum number of links in the pool should be 9 and the minimum 5",
                "the minimum number of links in the pool should be 9 and the maximum 5",
            ),
            // Only one word shows the trade, because the others are new words.
            (
                "a room for 2 adults and 3 kids at the hotel",
                "a room for 2 children and 3 adults at the hotel",
            ),
            (
                "what if I subtract 5 from 10 and divide by 2",
                "what if I take 5, subtract 10, and divide by 2",
            ),
        ] {
            assert!(!agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn other_words_around_the_same_numbers_are_fine() {
        for (a, b) in [
            ("drive 300 km at 100 km/h", "a 300 km drive at 100 km/h"),
            (
                "how do I split a bill of 120 between 4 people",
                "how can a 120 bill be split by 4 people",
            ),
            (
                "how many ways can 5 people sit in 8 chairs",
                "in how many ways can 5 people sit on 8 chairs",
            ),
            (
                "how old is someone in 2024 who was born in 1990",
                "in 2024, how old is a person born in 1990",
            ),
            ("add 5 to 10 in Python", "in Python, add 5 to 10"),
        ] {
            assert!(agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn many_moved_numbers_count_as_a_difference() {
        let agree_on = |count: u32| {
            let list: Vec<String> = (100..100 + count).map(|n| n.to_string()).collect();
            let list = list.join(" ");
            agree(
                &format!("in 3 steps, add {list}"),
                &format!("add {list} in 3 steps"),
            )
        };
        assert!(agree_on(20));
        assert!(!agree_on(200));
    }

    #[test]
    fn numbers_that_keep_their_place_may_move() {
        for (a, b) in [
            (
                "the top 5 scorers in 2018",
                "in 2018, who were the top 5 scorers",
            ),
            ("the top 10 movies of 2023", "2023's top 10 movies"),
            (
                "a 3 bedroom flat for 4 people",
                "for 4 people, a 3 bedroom flat",
            ),
            ("take 5 mg for 3 days", "for 3 days, take 5 mg"),
            ("run 10 km in 50 minutes", "in 50 minutes, run 10 km"),
            ("70 kg for a man of 180 cm", "a man of 180 cm at 70 kg"),
            ("split 120 between 4 people", "how can 4 people split 120"),
            (
                "30 minutes a day for 2 weeks",
                "for 2 weeks, 30 minutes a day",
            ),
            ("2 adults and 3 children", "3 children and 2 adults"),
            ("chapter 3 of book 2", "book 2, chapter 3"),
            (
                "in 2024, how old is someone born in 1990",
                "someone born in 1990 in 2024",
            ),
            ("2 sixes in 10 rolls", "in 10 rolls, 2 sixes"),
            ("subtract 5 from 12", "from 12, subtract 5"),
            ("Apple's revenue in Q3 2024", "Apple's 2024 Q3 revenue"),
            ("give 5 apples to 3 kids", "give 3 kids 5 apples"),
            (
                "how many days are in a year",
                "in a year, how many days are there",
            ),
            ("how many feet are in 1 mile", "how many feet are in a mile"),
            (
                "which is cheaper, 3 small pizzas or 2 large pizzas",
                "which is cheaper, 2 large pizzas or 3 small pizzas",
            ),
            ("2 cats and 2 dogs", "2 dogs and 2 cats"),
            ("2 cats, 5 birds, and 2 dogs", "2 dogs, 5 birds, and 2 cats"),
        ] {
            assert!(agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn a_choice_has_no_order() {
        for (a, b) in [
            ("which is better, ps4 or ps5", "which is better, ps5 or ps4"),
            ("water it daily or weekly", "water it weekly or daily"),
            (
                "the difference between GPT-4 and GPT-5",
                "the difference between GPT-5 and GPT-4",
            ),
            (
                "the difference between Python 3.11 and 3.12",
                "the difference between Python 3.12 and 3.11",
            ),
            (
                "differences between Windows 10 and Windows 11",
                "differences between Windows 11 and Windows 10",
            ),
        ] {
            assert!(agree(a, b), "{a} / {b}");
        }
    }

    #[test]
    fn guard_rejects_only_differences() {
        let analyzed = |text: &str| Analyzed {
            numbers: numbers(text),
            ..Analyzed::default()
        };
        let guard = NumberGuard;
        assert!(guard.check(&analyzed("Q3"), &analyzed("q3")).is_ok());
        let reason = guard.check(&analyzed("Q2"), &analyzed("Q3")).unwrap_err();
        assert_eq!(reason.guard, "number");
    }

    proptest! {
        #[test]
        fn integers_round_trip(n in 0u32..10_000_000) {
            prop_assert_eq!(numbers(&format!("about {n} items")), [n.to_string()]);
        }

        #[test]
        fn separators_do_not_change_the_value(n in 1_000u32..1_000_000) {
            let (high, low) = (n / 1_000, n % 1_000);
            let with_comma = format!("{high},{low:03}");
            prop_assert_eq!(numbers(&with_comma), [n.to_string()]);
        }

        // The promise of this guard: 200mg never gets the answer about 800mg.
        #[test]
        fn no_changed_digit_goes_unnoticed(
            text in "([0-9]{1,3}[a-zA-Z%.,/' -]{0,4}){1,5}",
            at in any::<prop::sample::Index>(),
            step in 1u8..10,
        ) {
            let digits: Vec<_> = (0..text.len())
                .filter(|&i| text.as_bytes()[i].is_ascii_digit())
                .collect();
            let mut changed = text.clone().into_bytes();
            let digit = &mut changed[*at.get(&digits)];
            *digit = b'0' + (*digit - b'0' + step) % 10;
            let changed = String::from_utf8(changed).unwrap();

            let [a, b] = [&text, &changed].map(|text| EnglishAnalyzer.analyze(text).unwrap());
            let noticed = NumberGuard.check(&a, &b).is_err() || DateGuard.check(&a, &b).is_err();
            prop_assert!(noticed, "{text:?} / {changed:?}");
        }

        // The other promise: "10 divided by 2" never gets the answer to "2 divided by 10".
        #[test]
        fn no_swapped_numbers_go_unnoticed(
            [left, middle, right] in prop::array::uniform3("([a-c]{1,2} |in |of |and |[0-9] ){0,3}"),
            a in 2u8..100,
            step in 1u8..98,
            unit in "(mg|x|th|k)?",
        ) {
            let b = (a - 2 + step) % 98 + 2;
            let text = |a, b| format!("{left}{a}{unit} {middle}{b}{unit} {right}");
            prop_assert!(!agree(&text(a, b), &text(b, a)), "{:?}", text(a, b));
        }

        #[test]
        fn extraction_never_panics(text in "\\PC*") {
            let _ = numbers(&text);
        }
    }
}
