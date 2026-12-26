//! Vector stores for veracache.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(test)]
mod conformance;
mod memory;
#[cfg(feature = "pgvector")]
mod pgvector;
#[cfg(any(feature = "pgvector", feature = "redis", feature = "sqlite"))]
mod record;
#[cfg(feature = "redis")]
mod redis;
#[cfg(feature = "sqlite")]
mod sqlite;

pub use memory::{Clock, MemoryStore};
#[cfg(feature = "pgvector")]
pub use pgvector::PgvectorStore;
#[cfg(feature = "redis")]
pub use redis::RedisStore;
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteStore;
