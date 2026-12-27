//! Runs the real model in a process of its own, to see how much memory it takes.
//! `cargo test -p veracache-embed --test memory -- --ignored --nocapture`
//! prints the numbers in the guide.

#![cfg(all(feature = "local", unix))]

use std::process::Command;

use veracache_core::Embedder;
use veracache_embed::LocalEmbedder;

/// Prints how much memory this process takes, and returns it in megabytes.
fn memory(when: &str) -> u64 {
    let id = std::process::id().to_string();
    let output = Command::new("ps").args(["-o", "rss=", "-p", &id]).output();
    let resident = String::from_utf8(output.unwrap().stdout).unwrap();
    let megabytes = resident.trim().parse::<u64>().unwrap() / 1024;
    println!("{megabytes} MB {when}");
    megabytes
}

#[tokio::test]
#[ignore = "downloads the model"]
async fn one_lookup_cannot_use_up_the_memory() {
    let model_cache = concat!(env!("CARGO_TARGET_TMPDIR"), "/fastembed");
    let embedder = LocalEmbedder::new(model_cache).unwrap();
    let words = "and then there is some more to say, ";
    embedder.embed(&[words.into()]).await.unwrap();
    memory("after a short prompt");
    embedder.embed(&[words.repeat(63)]).await.unwrap();
    memory("after a prompt of 500 words");
    // The most that one lookup asks for: both sides of eight passages with 300
    // characters, for each of five stored prompts.
    let passages = Vec::from_iter((10..90).map(|n| format!("{n} {}", words.repeat(8))));
    embedder.embed(&passages).await.unwrap();
    assert!(memory("after 80 passages") < 2_000);
}
