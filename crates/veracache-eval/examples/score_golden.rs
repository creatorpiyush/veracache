//! Precomputes the golden suite's similarity scores with the real model, so
//! measurements and CI need no model.
//!
//! Run with `cargo run -p veracache-eval --example score_golden` after any
//! change to `eval/datasets/golden.jsonl`. Pass the path of another file of
//! pairs to score that one.

use std::path::PathBuf;

use serde_json::json;
use veracache::{Embedder, LocalEmbedder, differing_passages, fold_variants, normalize};
use veracache_eval::{LoadError, load_pairs};

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../eval/datasets/golden.jsonl"
);

fn unit(vector: &[f32]) -> Vec<f32> {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    vector.iter().map(|x| x / norm).collect()
}

async fn similarity(embedder: &LocalEmbedder, texts: &[String; 2]) -> Result<f64, LoadError> {
    let texts = texts.each_ref().map(|text| fold_variants(text));
    let vectors = embedder.embed(&texts).await?;
    let (a, b) = (unit(&vectors[0]), unit(&vectors[1]));
    let score: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    Ok((f64::from(score) * 1e6).round() / 1e6)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), LoadError> {
    let path = std::env::args().nth(1).unwrap_or(GOLDEN.into());
    let pairs = load_pairs(&path)?;
    let embedder = LocalEmbedder::new(".fastembed_cache")?;

    let mut lines = String::new();
    for pair in &pairs {
        let prompts = [normalize(&pair.a), normalize(&pair.b)];
        let mut row = json!({
            "id": pair.id,
            "hash": pair.content_hash(),
            "score": similarity(&embedder, &prompts).await?,
        });
        // Prompts whose passages cannot be compared never match, so they need no score.
        let passages = differing_passages(&prompts[0], &prompts[1]).unwrap_or_default();
        let mut lowest: f64 = 1.0;
        for passage in &passages {
            lowest = lowest.min(similarity(&embedder, passage).await?);
        }
        if !passages.is_empty() {
            row["passages"] = json!(lowest);
        }
        lines.push_str(&format!("{row}\n"));
    }

    let path = PathBuf::from(path).with_extension(format!("scores.{}.jsonl", embedder.id()));
    std::fs::write(&path, lines)?;
    println!("wrote {} scores to {}", pairs.len(), path.display());
    Ok(())
}
