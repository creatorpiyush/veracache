//! Time to embed one short prompt with the local model. The first run downloads
//! the model to `.fastembed_cache`.

use std::time::Instant;

use veracache::{Embedder, LocalEmbedder, Result};

const PROMPTS: usize = 1_000;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.fastembed_cache");
    let embedder = LocalEmbedder::new(models)?;
    let mut times = Vec::with_capacity(PROMPTS);
    for i in 0..PROMPTS {
        let prompt = [format!("What is the capital of country number {i}?")];
        let start = Instant::now();
        embedder.embed(&prompt).await?;
        times.push(start.elapsed());
    }
    times.sort_unstable();
    let (p50, p99) = (times[PROMPTS / 2], times[PROMPTS * 99 / 100]);
    println!("embed_short_prompt: p50 {p50:?}, p99 {p99:?}");
    Ok(())
}
