//! Simulates traffic to compare learned thresholds with fixed ones.
//!
//! `cargo test -p veracache --test adaptive -- --nocapture` prints the table in
//! `docs/adaptive-thresholds.md`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::Value;
use veracache::{
    Adaptive, Cache, CacheConfig, CacheRequest, ChatMessage, Embedder, EnglishAnalyzer, Feedback,
    LookupOptions, MemoryStore, ResponseMeta, Result, SetOptions,
};

const DIM: usize = 48;
const REQUESTS: usize = 3_000;
const TOPICS: u64 = 8;
/// Topics below this have a lookalike: a similar question whose answer differs.
const HARD_TOPICS: u64 = 3;
const TARGET: f64 = 0.05;

/// SplitMix64, so that every run sees the same traffic.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as f64 / u64::MAX as f64
    }

    /// A random unit vector.
    fn direction(&mut self) -> Vec<f64> {
        let mut gaussian = || {
            let (u, v) = (self.next().max(1e-12), self.next());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        let vector: Vec<f64> = (0..DIM).map(|_| gaussian()).collect();
        let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        vector.iter().map(|x| x / norm).collect()
    }

    /// A vector whose similarity to `center` is `similarity`.
    fn near(&mut self, center: &[f64], similarity: f64) -> Vec<f64> {
        let other = self.direction();
        let along: f64 = other.iter().zip(center).map(|(a, b)| a * b).sum();
        let across: Vec<f64> = other
            .iter()
            .zip(center)
            .map(|(a, b)| a - along * b)
            .collect();
        let norm = across.iter().map(|x| x * x).sum::<f64>().sqrt();
        let sine = (1.0 - similarity * similarity).sqrt();
        let parts = center.iter().zip(&across);
        parts
            .map(|(c, a)| similarity * c + sine * a / norm)
            .collect()
    }
}

/// Looks vectors up by prompt, since the traffic decides what is similar.
#[derive(Default)]
struct Scripted(Mutex<HashMap<String, Vec<f32>>>);

#[async_trait]
impl Embedder for Scripted {
    fn id(&self) -> &str {
        "scripted"
    }

    fn dim(&self) -> usize {
        DIM
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let vectors = self.0.lock().unwrap();
        Ok(texts.iter().map(|text| vectors[text].clone()).collect())
    }
}

struct Outcome {
    hit_rate: f64,
    error_rate: f64,
}

/// Replays the traffic. After a miss the new answer is compared with the near
/// misses, as the proxy does, and callers report on one hit in five.
async fn simulate(seed: u64, threshold: f32, adaptive: Option<Adaptive>) -> Outcome {
    let embedder = Arc::new(Scripted::default());
    let config = CacheConfig {
        threshold,
        adaptive,
        ..CacheConfig::default()
    };
    // No guards: this measures thresholds, so errors have to reach them.
    let store = Arc::new(MemoryStore::new());
    let cache = Cache::new(
        embedder.clone(),
        store,
        Arc::new(EnglishAnalyzer),
        vec![],
        config,
    );

    let mut random = Random(seed);
    let centers: Vec<_> = (0..TOPICS).map(|_| random.direction()).collect();
    let lookalikes: Vec<_> = centers.iter().map(|c| random.near(c, 0.95)).collect();
    let (mut hits, mut wrong) = (0, 0);
    for number in 0..REQUESTS {
        let topic = (random.next() * TOPICS as f64) as usize;
        let lookalike = (topic as u64) < HARD_TOPICS && random.next() < 0.3;
        let center = if lookalike {
            &lookalikes[topic]
        } else {
            &centers[topic]
        };
        let similarity = 0.9 + 0.1 * random.next();
        let vector = random.near(center, similarity);
        let answer = format!("answer {topic} {lookalike}").into_bytes();

        let prompt = format!("please tell me what the answer to this question is {number}");
        let vector = vector.iter().map(|x| *x as f32).collect();
        embedder.0.lock().unwrap().insert(prompt.clone(), vector);
        let messages = [ChatMessage {
            role: "user".into(),
            content: prompt,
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
        let lookup = cache.decide_with(&request, LookupOptions::default()).await;
        let mut reports = Vec::new();
        if let Some(hit) = lookup.hit {
            hits += 1;
            wrong += usize::from(hit.entry.response != answer);
            if random.next() < 0.2 {
                reports.push(hit);
            }
        } else {
            reports = lookup.near_misses;
            let meta = ResponseMeta::default();
            let options = SetOptions::default();
            cache.set(&request, answer.clone(), meta, options).await;
        }
        for report in reports {
            let feedback = Feedback {
                correct: report.entry.response == answer,
                score: report.score,
            };
            assert!(
                cache
                    .feedback("t", report.entry.id, feedback)
                    .await
                    .unwrap()
            );
        }
    }
    assert_eq!(cache.error_count(), 0);
    Outcome {
        hit_rate: hits as f64 / REQUESTS as f64,
        error_rate: wrong as f64 / f64::from(hits.max(1)),
    }
}

/// Mean hit rate, mean share of wrong hits, and the largest share in one run.
fn summarize(runs: &[Outcome]) -> (f64, f64, f64) {
    let mean = |value: fn(&Outcome) -> f64| {
        let values = runs.iter().map(value);
        values.sum::<f64>() / runs.len() as f64
    };
    let worst = runs.iter().map(|run| run.error_rate).fold(0.0, f64::max);
    (mean(|run| run.hit_rate), mean(|run| run.error_rate), worst)
}

#[test]
fn learned_thresholds_stay_within_the_target_and_hit_more_often() {
    let learn = Adaptive {
        target_error: TARGET,
        floor: 0.8,
    };
    let run = |seed, threshold, adaptive| {
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        runtime
            .unwrap()
            .block_on(simulate(seed, threshold, adaptive))
    };
    let settings = [
        ("fixed 0.95", 0.95, None),
        ("fixed 0.80", 0.80, None),
        ("learned from 0.95", 0.95, Some(learn)),
    ];
    let results = std::thread::scope(|scope| {
        let start = |(_, threshold, adaptive)| {
            [1, 2, 3, 4].map(|seed| scope.spawn(move || run(seed, threshold, adaptive)))
        };
        let started = settings.map(start);
        started.map(|runs| summarize(&runs.map(|run| run.join().unwrap())))
    });

    println!("| Threshold | Hit rate | Wrong hits | Wrong hits, worst run |\n|---|---|---|---|");
    for ((name, ..), (hit, wrong, worst)) in settings.iter().zip(results) {
        let [hit, wrong, worst] = [hit, wrong, worst].map(|share| share * 100.0);
        println!("| {name} | {hit:.1}% | {wrong:.1}% | {worst:.1}% |");
    }
    let [strict, loose, learned] = results;
    assert!(learned.2 <= TARGET, "every run stays within the target");
    assert!(learned.0 > strict.0, "learning pays off");
    assert!(loose.1 > TARGET, "or there is nothing to learn");
}
