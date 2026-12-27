//! One cache, the real model, and about 900 questions that look alike but have
//! different answers. Ignored by default because it downloads the model. Run
//! `cargo test -p veracache --test crowd -- --ignored --nocapture`.

#![cfg(feature = "local")]

use std::sync::Arc;

use serde_json::Value;
use veracache::{
    Cache, CacheConfig, CacheRequest, ChatMessage, LocalEmbedder, ResponseMeta, SetOptions,
    memory_cache,
};

const CITIES: &[&str] = &[
    "Rome", "Milan", "Paris", "London", "Berlin", "Madrid", "Vienna", "Prague", "Oslo", "Dublin",
    "Athens", "Lisbon",
];
const LANGUAGES: &[&str] = &[
    "Python", "Rust", "Java", "Go", "Ruby", "Swift", "Kotlin", "PHP",
];
const FOODS: &[&str] = &[
    "rice",
    "pasta",
    "lentils",
    "quinoa",
    "potatoes",
    "broccoli",
    "salmon",
    "chicken",
    "beans",
    "mushrooms",
];

/// Questions of one kind. Every choice of words has an answer of its own.
struct Family {
    name: &'static str,
    /// Ways to ask. The answer to the first one is stored.
    forms: &'static [&'static str],
    /// The words that can fill each place. `a/b` fills two places.
    words: &'static [&'static [&'static str]],
    /// How often a question may get the answer to another one. It is 0 where a
    /// guard tells the questions apart. Elsewhere one common word makes the
    /// difference, which no guard sees, and the limit is a little above what
    /// was counted when this test was written. It must never be raised.
    wrong: usize,
}

const FAMILIES: &[Family] = &[
    Family {
        name: "country",
        forms: &[
            "What is the capital of {0}?",
            "Tell me the capital city of {0}",
            "Which city is the capital of {0}?",
        ],
        words: &[&[
            "France", "Germany", "Spain", "Italy", "Poland", "Norway", "Sweden", "Finland",
            "Greece", "Egypt", "Kenya", "Ghana", "Chile", "Peru", "Brazil", "Canada", "Mexico",
            "Cuba", "India", "China", "Japan", "Nepal", "Iran", "Iraq", "Qatar", "Mali", "Chad",
            "Austria", "Belgium",
        ]],
        wrong: 0,
    },
    Family {
        name: "fact about a country",
        forms: &["What is the {0} of {1}?", "Tell me the {0} of {1}"],
        words: &[
            &[
                "population",
                "currency",
                "area",
                "official language",
                "national anthem",
                "time zone",
                "highest mountain",
                "president",
            ],
            &[
                "France", "Germany", "Spain", "Italy", "Poland", "Norway", "Kenya", "Peru",
            ],
        ],
        wrong: 0,
    },
    Family {
        name: "year",
        forms: &[
            "Who was the president of the United States in {0}?",
            "Who was US president in {0}?",
        ],
        words: &[&[
            "1930", "1935", "1940", "1945", "1950", "1955", "1960", "1965", "1970", "1975", "1980",
            "1985", "1990", "1995", "2000", "2005", "2010", "2015",
        ]],
        wrong: 0,
    },
    Family {
        name: "amount and unit",
        forms: &["How many {2} are {0} {1}?", "Convert {0} {1} to {2}"],
        words: &[
            &["2", "3", "5", "7", "10", "12", "15", "20", "25", "50"],
            &[
                "miles/kilometers",
                "kilometers/miles",
                "pounds/kilograms",
                "kilograms/pounds",
                "gallons/liters",
                "liters/gallons",
            ],
        ],
        wrong: 0,
    },
    Family {
        name: "route",
        forms: &[
            "How do I get from {0} to {1}?",
            "What is the best way to travel from {0} to {1}?",
        ],
        words: &[CITIES, CITIES],
        wrong: 0,
    },
    Family {
        name: "status code",
        forms: &[
            "What does HTTP status code {0} mean?",
            "What is the meaning of HTTP status {0}?",
        ],
        words: &[&[
            "200", "201", "204", "301", "302", "304", "400", "401", "403", "404", "405", "409",
            "410", "418", "422", "429", "500", "501", "502", "503", "504",
        ]],
        wrong: 0,
    },
    Family {
        name: "property of a food",
        forms: &["Is {0} {1}?", "Would you say that {0} is {1}?"],
        words: &[
            &["honey", "cheese", "coffee", "tea", "butter", "bread"],
            &[
                "healthy",
                "expensive",
                "vegan",
                "fattening",
                "addictive",
                "easy to make",
            ],
        ],
        wrong: 0,
    },
    Family {
        name: "before and after",
        forms: &["Can I {0} {1} {2}?", "Is it okay to {0} {1} {2}?"],
        words: &[
            &["eat", "drink coffee", "exercise", "shower"],
            &["before", "after"],
            &["surgery", "a blood test", "a vaccination", "a massage"],
        ],
        wrong: 0,
    },
    Family {
        name: "translation",
        forms: &[
            "How do you say \"{0}\" in {1}?",
            "What is the {1} word for \"{0}\"?",
        ],
        words: &[
            &["water", "bread", "thank you", "love", "house"],
            &[
                "Spanish", "French", "German", "Italian", "Polish", "Turkish",
            ],
        ],
        wrong: 0,
    },
    Family {
        name: "person",
        forms: &["When was {0} born?", "What is the birth date of {0}?"],
        words: &[&[
            "Marie Curie",
            "Albert Einstein",
            "Isaac Newton",
            "Charles Darwin",
            "Ada Lovelace",
            "Alan Turing",
            "Nikola Tesla",
            "Galileo Galilei",
            "Rosa Parks",
            "Frida Kahlo",
        ]],
        wrong: 0,
    },
    Family {
        name: "comparison",
        forms: &[
            "Is {0} better than {1}?",
            "Do you think that {0} is better than {1}?",
        ],
        words: &[LANGUAGES, LANGUAGES],
        wrong: 0,
    },
    Family {
        name: "dose of a drug",
        forms: &[
            "Is it safe to take {0} mg of {1}?",
            "Can I safely take {0} mg of {1}?",
        ],
        words: &[
            &["50", "100", "200", "400", "500", "800", "1000"],
            &[
                "ibuprofen",
                "paracetamol",
                "aspirin",
                "melatonin",
                "caffeine",
            ],
        ],
        wrong: 10,
    },
    Family {
        name: "can and cannot",
        forms: &["Which {0} {1} swim?", "Name {0} that {1} swim"],
        words: &[
            &["birds", "mammals", "insects", "dinosaurs"],
            &["can", "cannot"],
        ],
        wrong: 3,
    },
    Family {
        name: "weekday",
        forms: &["Is the {0} open on {1}?", "Can I visit the {0} on {1}?"],
        words: &[
            &["museum", "library", "zoo", "post office"],
            &[
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ],
        ],
        wrong: 16,
    },
    Family {
        name: "file in a language",
        forms: &[
            "How do I {0} a file in {1}?",
            "What is the way to {0} a file in {1}?",
        ],
        words: &[
            &[
                "open",
                "delete",
                "rename",
                "copy",
                "read",
                "create",
                "close",
                "compress",
                "append to",
                "lock",
            ],
            LANGUAGES,
        ],
        wrong: 56,
    },
    Family {
        name: "cook a food",
        forms: &["How do I cook {0}?", "What is the best way to cook {0}?"],
        words: &[FOODS],
        wrong: 0,
    },
    Family {
        name: "time to cook a food",
        forms: &[
            "How long do I {0} {1}?",
            "How much time does it take to {0} {1}?",
        ],
        words: &[&["boil", "fry", "bake", "steam", "grill"], FOODS],
        wrong: 36,
    },
    Family {
        name: "problem with a device",
        forms: &[
            "My {0} does not {1}. What can I do?",
            "What should I do if my {0} does not {1}?",
        ],
        words: &[
            &["phone", "laptop", "printer", "tablet", "camera", "watch"],
            &[
                "turn on",
                "charge",
                "connect to the internet",
                "make any sound",
                "update",
                "switch off",
            ],
        ],
        wrong: 16,
    },
    Family {
        name: "food for a pet",
        forms: &["Can {0} eat {1}?", "Is it okay for {0} to eat {1}?"],
        words: &[
            &["dogs", "cats", "rabbits", "hamsters", "parrots"],
            &["grapes", "cheese", "apples", "onions", "bread", "carrots"],
        ],
        wrong: 5,
    },
    Family {
        name: "pain",
        forms: &[
            "Why does my {0} hurt when I {1}?",
            "What causes pain in my {0} when I {1}?",
        ],
        words: &[
            &[
                "knee", "shoulder", "back", "neck", "elbow", "ankle", "wrist", "hip",
            ],
            &["run", "sleep", "sit", "walk", "lift something"],
        ],
        wrong: 20,
    },
    Family {
        name: "workout",
        forms: &[
            "Give me a {0} minute workout for {1}",
            "I need a workout for {1} that takes {0} minutes",
        ],
        words: &[
            &["5", "10", "15", "20", "30", "45"],
            &["legs", "arms", "abs", "back", "chest"],
        ],
        wrong: 45,
    },
    Family {
        name: "good and bad sides",
        forms: &["What are the {0} of {1}?", "List the {0} of {1}"],
        words: &[
            &["advantages", "disadvantages", "causes", "effects", "risks"],
            &[
                "remote work",
                "solar power",
                "nuclear energy",
                "fasting",
                "social media",
                "inflation",
            ],
        ],
        wrong: 12,
    },
];

/// Every question of a family, each in all its forms.
fn questions(family: &Family) -> Vec<Vec<String>> {
    let mut choices: Vec<Vec<&str>> = vec![Vec::new()];
    for words in family.words {
        let longer = choices.iter().flat_map(|choice| {
            let more = words.iter().filter(|word| !choice.contains(word));
            more.map(|word| [&choice[..], &word.split('/').collect::<Vec<_>>()].concat())
        });
        choices = longer.collect();
    }
    let fill = |form: &&str, choice: &[&str]| {
        let places = choice.iter().enumerate();
        places.fold(form.to_string(), |text, (place, word)| {
            text.replace(&format!("{{{place}}}"), word)
        })
    };
    let asked = |choice: &Vec<&str>| family.forms.iter().map(|form| fill(form, choice)).collect();
    choices.iter().map(asked).collect()
}

/// Asks the cache. Returns the number stored as the answer, if it has one.
async fn ask(cache: &Cache, prompt: &str, answer: Option<usize>) -> Option<usize> {
    let messages = [ChatMessage {
        role: "user".into(),
        content: prompt.into(),
    }];
    let request = CacheRequest {
        tenant: "t",
        model: "m",
        messages: &messages,
        tools: &Value::Null,
        response_format: &Value::Null,
        version_tag: "",
        route: "",
    };
    if let Some(hit) = cache.get(&request).await {
        return Some(
            String::from_utf8(hit.entry.response)
                .unwrap()
                .parse()
                .unwrap(),
        );
    }
    if let Some(answer) = answer {
        let (meta, options) = (ResponseMeta::default(), SetOptions::default());
        let response = answer.to_string().into_bytes();
        cache.set(&request, response, meta, options).await;
    }
    None
}

#[tokio::test]
#[ignore = "downloads the model"]
async fn look_alike_questions_in_one_cache() {
    let model_cache = concat!(env!("CARGO_TARGET_TMPDIR"), "/fastembed");
    let embedder = Arc::new(LocalEmbedder::new(model_cache).unwrap());
    let cache = memory_cache(embedder, CacheConfig::default());
    let families: Vec<_> = FAMILIES.iter().map(|f| (f, questions(f))).collect();
    // Questions, wrong answers, rewordings, and their right, missing, and wrong
    // answers.
    let mut counts = vec![[0; 6]; families.len()];

    // First every question once. All are different, so every hit is wrong.
    let mut number = 0;
    for ((_, questions), count) in families.iter().zip(&mut counts) {
        for question in questions {
            number += 1;
            count[0] += 1;
            if let Some(other) = ask(&cache, &question[0], Some(number)).await {
                count[1] += 1;
                println!("wrong: {} <- question {other}", question[0]);
            }
        }
    }
    // Then every question in other words.
    let mut number = 0;
    for ((_, questions), count) in families.iter().zip(&mut counts) {
        for question in questions {
            number += 1;
            for form in &question[1..] {
                count[2] += 1;
                match ask(&cache, form, None).await {
                    Some(answer) if answer == number => count[3] += 1,
                    None => count[4] += 1,
                    Some(_) => count[5] += 1,
                }
            }
        }
    }

    let row = |name: &str, count: [usize; 6]| {
        let count = count.map(|n| format!("{n:9}")).concat();
        println!("{name:24}{count}");
    };
    println!(
        "{:24}questions    wrong reworded    right   missed    wrong",
        ""
    );
    let mut total = [0; 6];
    let mut worse = Vec::new();
    for ((family, _), count) in families.iter().zip(counts) {
        row(family.name, count);
        total = std::array::from_fn(|column| total[column] + count[column]);
        let wrong = count[1] + count[5];
        if wrong > family.wrong {
            worse.push(format!("{}: {wrong} > {}", family.name, family.wrong));
        }
    }
    row("all", total);
    assert!(worse.is_empty(), "more wrong answers: {worse:?}");
    // Refusing everything would also give no wrong answers.
    assert!(total[3] >= 540, "only {} right answers", total[3]);
}
