//! Node bindings for veracache.
//!
//! JSON text crosses the boundary. `index.js` turns it into objects and is the
//! package's public API.

#![warn(missing_docs)]

use napi::{Error, Result, Status};
use napi_derive::napi;
use veracache::JsonCache;

/// A cache that takes and returns JSON text.
#[napi]
pub struct NativeCache {
    cache: JsonCache,
}

#[napi]
impl NativeCache {
    /// Builds a cache from its settings.
    #[napi(factory)]
    pub async fn create(settings: String) -> Result<Self> {
        let cache = JsonCache::create(&settings).await.map_err(to_js)?;
        Ok(Self { cache })
    }

    /// Looks a request up.
    #[napi]
    pub async fn get(&self, request: String) -> Result<Option<String>> {
        self.cache.get(&request).await.map_err(to_js)
    }

    /// Stores a response.
    #[napi]
    pub async fn set(&self, request: String, response: String, options: String) -> Result<()> {
        let done = self.cache.set(&request, response, &options).await;
        done.map_err(to_js)
    }

    /// Reports whether a hit was right.
    #[napi]
    pub async fn feedback(&self, report: String) -> Result<bool> {
        self.cache.feedback(&report).await.map_err(to_js)
    }

    /// Deletes matching entries.
    #[napi]
    pub async fn delete(&self, filter: String) -> Result<f64> {
        let count = self.cache.delete(&filter).await.map_err(to_js)?;
        Ok(count as f64)
    }

    /// Frees the space of expired entries.
    #[napi]
    pub async fn purge_expired(&self) -> Result<f64> {
        let count = self.cache.purge_expired().await.map_err(to_js)?;
        Ok(count as f64)
    }

    /// Cache failures so far.
    #[napi(getter)]
    pub fn error_count(&self) -> f64 {
        self.cache.error_count() as f64
    }
}

fn to_js(error: veracache::Error) -> Error {
    let status = match error {
        veracache::Error::Config(_) | veracache::Error::Request(_) => Status::InvalidArg,
        _ => Status::GenericFailure,
    };
    Error::new(status, error.to_string())
}
