//! Correctness-first semantic cache for LLMs.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod json;
mod messages;
mod settings;

use std::sync::Arc;

pub use json::JsonCache;
pub use messages::chat_messages;
pub use settings::{EmbedderSettings, RouteSettings, Secret, Settings, StoreSettings};
pub use veracache_core::*;
pub use veracache_embed::*;
pub use veracache_guard::*;
#[cfg(feature = "pgvector")]
pub use veracache_store::PgvectorStore;
#[cfg(feature = "redis")]
pub use veracache_store::RedisStore;
#[cfg(feature = "sqlite")]
pub use veracache_store::SqliteStore;
pub use veracache_store::{Clock, MemoryStore};

/// Creates a guarded cache backed by an in-process store.
pub fn memory_cache(embedder: Arc<dyn Embedder>, config: CacheConfig) -> Cache {
    Cache::new(
        embedder,
        Arc::new(MemoryStore::new()),
        Arc::new(EnglishAnalyzer),
        default_guards(),
        config,
    )
}
