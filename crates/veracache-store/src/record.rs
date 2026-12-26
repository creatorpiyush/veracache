//! How entries are written down by the persistent backends.

use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use veracache_core::{Analyzed, CacheEntry, Error, ResponseMeta, Result};

/// The parts of an entry that no backend searches by, kept as JSON.
#[derive(Serialize, Deserialize)]
pub(crate) struct Document {
    pub tenant_hash: [u8; 32],
    pub prompt_text: Option<String>,
    pub analyzed: Option<Analyzed>,
    pub response_meta: ResponseMeta,
    pub created_at: SystemTime,
    pub ttl: Option<Duration>,
    pub tags: Vec<String>,
    pub version: Option<String>,
}

impl Document {
    pub fn of(entry: &CacheEntry) -> Self {
        Self {
            tenant_hash: entry.tenant_hash,
            prompt_text: entry.prompt_text.clone(),
            analyzed: entry.analyzed.clone(),
            response_meta: entry.response_meta.clone(),
            created_at: entry.created_at,
            ttl: entry.ttl,
            tags: entry.tags.clone(),
            version: entry.version.clone(),
        }
    }
}

pub(crate) fn to_json(value: &impl Serialize) -> Result<String> {
    serde_json::to_string(value).map_err(store_error)
}

pub(crate) fn from_json<T: DeserializeOwned>(text: &str) -> Result<T> {
    serde_json::from_str(text).map_err(store_error)
}

pub(crate) fn store_error(error: impl std::fmt::Display) -> Error {
    Error::Store(error.to_string())
}

/// Reads a fixed-size hash or id.
pub(crate) fn fixed<const N: usize>(bytes: &[u8]) -> Result<[u8; N]> {
    let wrong = |_| Error::Store("stored id or hash has the wrong length".into());
    bytes.try_into().map_err(wrong)
}

/// Little-endian `f32`s, which is also the format RediSearch reads.
#[cfg(any(feature = "redis", feature = "sqlite"))]
pub(crate) fn encode_vector(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(any(feature = "redis", feature = "sqlite"))]
pub(crate) fn decode_vector(bytes: &[u8]) -> Result<Vec<f32>> {
    let (chunks, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(Error::Store("stored vector is cut short".into()));
    }
    Ok(chunks.iter().map(|x| f32::from_le_bytes(*x)).collect())
}

/// Milliseconds since 1970, limited to `max`.
#[cfg(any(feature = "pgvector", feature = "redis"))]
pub(crate) fn millis(time: SystemTime, max: i64) -> i64 {
    let since = time
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    i64::try_from(since.as_millis()).unwrap_or(max).min(max)
}

#[cfg(any(feature = "pgvector", feature = "redis"))]
pub(crate) fn check_dim(vector: &[f32], dim: usize) -> Result<()> {
    if vector.len() == dim {
        crate::memory::check_finite(vector)
    } else {
        Err(Error::Store("vector dimension mismatch".into()))
    }
}
