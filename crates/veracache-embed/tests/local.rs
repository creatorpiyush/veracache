//! Runs the real model. Ignored by default because it downloads weights.
//! Run with `cargo test -p veracache-embed -- --ignored`.

#![cfg(feature = "local")]

use std::fs::File;
use std::path::Path;
use std::time::{Duration, Instant};

use veracache_core::Embedder;
use veracache_embed::LocalEmbedder;

const CACHE_DIR: &str = concat!(env!("CARGO_TARGET_TMPDIR"), "/fastembed");

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[tokio::test]
#[ignore = "downloads the model"]
async fn paraphrases_score_higher_than_unrelated_text() {
    let embedder = LocalEmbedder::new(CACHE_DIR).unwrap();

    let texts = [
        "what is the capital of France?",
        "tell me the capital city of France",
        "how do I bake sourdough bread?",
    ]
    .map(String::from);
    let vectors = embedder.embed(&texts).await.unwrap();

    assert_eq!(vectors.len(), 3);
    assert!(vectors.iter().all(|v| v.len() == embedder.dim()));
    let paraphrase = dot(&vectors[0], &vectors[1]);
    let unrelated = dot(&vectors[0], &vectors[2]);
    assert!(paraphrase > unrelated + 0.2, "{paraphrase} vs {unrelated}");
}

#[tokio::test]
#[ignore = "downloads the model"]
async fn reports_its_model_and_handles_empty_input() {
    let embedder = LocalEmbedder::new(CACHE_DIR).unwrap();

    assert_eq!(embedder.id(), "bge-small-en-v1.5");
    assert_eq!(embedder.dim(), 384);
    assert!(embedder.embed(&[]).await.unwrap().is_empty());
}

#[tokio::test]
#[ignore = "downloads the model"]
async fn identical_text_gives_identical_vectors() {
    let embedder = LocalEmbedder::new(CACHE_DIR).unwrap();
    let text = ["same text".to_string()];

    let first = embedder.embed(&text).await.unwrap();
    let second = embedder.embed(&text).await.unwrap();

    assert_eq!(first, second);
}

/// A burst must not slow down the callers after it. Lookups give up after a
/// while, and then nobody needs their vectors.
#[tokio::test]
#[ignore = "downloads the model"]
async fn callers_that_gave_up_are_not_worked_for() {
    let embedder = LocalEmbedder::new(CACHE_DIR).unwrap();
    let text = ["what is the capital of France?".to_owned()];
    embedder.embed(&text).await.unwrap();
    let start = Instant::now();
    embedder.embed(&text).await.unwrap();
    let alone = start.elapsed();

    let burst = (0..500).map(|_| tokio::time::timeout(alone, embedder.embed(&text)));
    let served = futures_util::future::join_all(burst).await;
    let served = served.iter().filter(|done| done.is_ok()).count();
    assert!(served < 100, "{served} of 500 were not in a hurry");

    let start = Instant::now();
    embedder.embed(&text).await.unwrap();
    let after = start.elapsed();
    assert!(
        after < alone * 20,
        "{after:?} after a burst, {alone:?} alone"
    );
}

/// Two downloads into one folder at the same time would fail.
#[test]
#[ignore = "downloads the model"]
fn loading_waits_while_another_process_loads() {
    drop(LocalEmbedder::new(CACHE_DIR).unwrap());
    let path = Path::new(CACHE_DIR).join(".lock");
    std::fs::write(&path, "kept").unwrap();
    let other = File::open(&path).unwrap();
    other.lock().unwrap();
    let load = std::thread::spawn(|| LocalEmbedder::new(CACHE_DIR).map(drop));
    std::thread::sleep(Duration::from_secs(2));
    assert!(!load.is_finished(), "loading takes far less than 2 s");
    other.unlock().unwrap();
    load.join().unwrap().unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept");
}
