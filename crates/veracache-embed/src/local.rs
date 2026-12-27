use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use tokio::sync::Mutex;
use veracache_core::{Embedder, Error, Result};

/// How many texts the model reads at once. More are no faster, and take several
/// gigabytes of memory if they are long.
const BATCH: usize = 8;

/// Embeds text in-process with ONNX Runtime, using bge-small-en-v1.5.
pub struct LocalEmbedder {
    model: Arc<Mutex<TextEmbedding>>,
}

impl LocalEmbedder {
    /// Loads the model from `cache_dir`, downloading it first if absent. A
    /// directory that already holds the model needs no network. Waits while
    /// another process does the same with this directory.
    pub fn new(cache_dir: impl Into<PathBuf>) -> Result<Self> {
        let cache_dir = cache_dir.into();
        let _lock = lock(&cache_dir);
        let options = TextInitOptions::new(EmbeddingModel::BGESmallENV15)
            .with_cache_dir(cache_dir)
            .with_show_download_progress(false);
        let model = TextEmbedding::try_new(options).map_err(embed_error)?;
        Ok(Self {
            model: Arc::new(Mutex::new(model)),
        })
    }
}

/// Keeps a second process from downloading into `cache_dir` at the same time,
/// which would fail after a few seconds. Returns `None` if the directory cannot
/// be written to, because then nothing is downloaded into it either.
fn lock(cache_dir: &Path) -> Option<File> {
    std::fs::create_dir_all(cache_dir).ok()?;
    // Opened without emptying it, in case the name is taken by another file.
    let path = cache_dir.join(".lock");
    let file = File::options().append(true).create(true).open(path).ok()?;
    file.lock().ok()?;
    Some(file)
}

#[async_trait]
impl Embedder for LocalEmbedder {
    fn id(&self) -> &str {
        "bge-small-en-v1.5"
    }

    fn dim(&self) -> usize {
        384
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        // Waiting out here lets a caller that gives up leave the queue. A started
        // blocking task cannot be stopped.
        let mut model = self.model.clone().lock_owned().await;
        let texts = texts.to_vec();
        tokio::task::spawn_blocking(move || model.embed(texts, Some(BATCH)).map_err(embed_error))
            .await
            .map_err(embed_error)?
    }
}

fn embed_error(error: impl std::fmt::Display) -> Error {
    Error::Embed(error.to_string())
}
