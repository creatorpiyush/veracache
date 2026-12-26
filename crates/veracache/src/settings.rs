//! Settings that compose a cache, shared by the proxy and the bindings.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use serde::Deserialize;
use veracache_core::{
    Adaptive, Cache, CacheConfig, ContextMode, Embedder, Error, Guard, Result, VectorStore,
};
use veracache_embed::{CachedEmbedder, RemoteConfig, RemoteEmbedder};
use veracache_guard::{EnglishAnalyzer, LengthRatioGuard, default_guards};
use veracache_store::MemoryStore;

/// Recent embeddings kept, so that storing a miss does not embed twice.
const EMBEDDING_LRU: usize = 10_000;
/// Entries kept in memory by default.
const MAX_ENTRIES: usize = 100_000;

/// A credential. Its `Debug` output hides the value.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct Secret(pub String);

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(***)")
    }
}

/// Everything needed to build a [`Cache`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Minimum similarity for a semantic hit.
    pub threshold: f32,
    /// Candidates fetched from vector search.
    pub k: usize,
    /// Prior messages hashed into the namespace. 0 caches only conversations
    /// with one user turn.
    pub prior_turns: usize,
    /// Where embeddings come from.
    pub embedder: EmbedderSettings,
    /// Where entries are kept.
    pub store: StoreSettings,
    /// Whether to store prompts. Without them guards have nothing to compare,
    /// so only exact matches can hit.
    pub store_prompt_text: bool,
    /// Lets entries stored without their prompt hit on similarity alone. This
    /// gives up the protection against wrong answers, so it is off by default.
    pub allow_unguarded_hits: bool,
    /// Learns a threshold for each entry from feedback. Off by default.
    pub adaptive: Option<Adaptive>,
    /// Overrides by route. The proxy uses the model name as the route.
    pub routes: BTreeMap<String, RouteSettings>,
}

impl Default for Settings {
    fn default() -> Self {
        let config = CacheConfig::default();
        Self {
            threshold: config.threshold,
            k: config.k,
            prior_turns: 0,
            embedder: EmbedderSettings::default(),
            store: StoreSettings::default(),
            store_prompt_text: config.store_text,
            allow_unguarded_hits: config.unguarded,
            adaptive: config.adaptive,
            routes: BTreeMap::new(),
        }
    }
}

/// Which embedder to use.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum EmbedderSettings {
    /// bge-small-en-v1.5, run in this process.
    Local {
        /// Directory that holds the model. It is downloaded there if absent.
        #[serde(default = "default_model_cache")]
        model_cache: PathBuf,
    },
    /// An OpenAI-compatible `/embeddings` API.
    Remote {
        /// API root, such as `https://api.openai.com/v1`.
        base_url: String,
        /// Bearer token. Leave out for servers that need none.
        #[serde(default)]
        api_key: Option<Secret>,
        /// Model name.
        model: String,
        /// Length of the model's vectors.
        dim: usize,
    },
}

fn default_model_cache() -> PathBuf {
    ".fastembed_cache".into()
}

impl Default for EmbedderSettings {
    fn default() -> Self {
        Self::Local {
            model_cache: default_model_cache(),
        }
    }
}

/// Which store to use.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum StoreSettings {
    /// In this process. Entries are lost when it exits.
    Memory {
        /// Entries kept. A full store drops its oldest ones.
        #[serde(default = "default_max_entries")]
        max_entries: usize,
    },
    /// In a SQLite file, and in memory for searching. One process can use a
    /// file at a time.
    Sqlite {
        /// The database file. It is created if absent.
        path: PathBuf,
        /// Entries kept. A full store drops its oldest ones.
        #[serde(default = "default_max_entries")]
        max_entries: usize,
    },
    /// In Redis 8 or Redis Stack, which several processes can share.
    Redis {
        /// Such as `redis://user:password@host:6379`, or `rediss://` for TLS.
        url: Secret,
    },
    /// In Postgres with pgvector, which several processes can share.
    Pgvector {
        /// Such as `postgres://user:password@host/database`.
        url: Secret,
    },
}

fn default_max_entries() -> usize {
    MAX_ENTRIES
}

impl Default for StoreSettings {
    fn default() -> Self {
        Self::Memory {
            max_entries: MAX_ENTRIES,
        }
    }
}

/// Overrides for one route.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RouteSettings {
    /// Replaces the global threshold.
    pub threshold: Option<f32>,
    /// Names of guards to turn off, such as `length_ratio`.
    pub disabled_guards: Vec<String>,
    /// Replaces the highest length ratio `length_ratio` accepts.
    pub max_length_ratio: Option<f32>,
}

impl RouteSettings {
    fn guards(&self) -> Vec<Arc<dyn Guard>> {
        default_guards()
            .into_iter()
            .filter(|guard| !self.disabled_guards.iter().any(|name| name == guard.name()))
            .map(|guard| match self.max_length_ratio {
                Some(ratio) if guard.name() == LengthRatioGuard::default().name() => {
                    Arc::new(LengthRatioGuard::new(ratio))
                }
                _ => guard,
            })
            .collect()
    }
}

impl Settings {
    /// Checks every value that can be checked without connecting to anything.
    pub fn validate(&self) -> Result<()> {
        check_threshold("threshold", self.threshold)?;
        if self.k == 0 {
            return Err(Error::Config("k must be at least 1".into()));
        }
        if let StoreSettings::Memory { max_entries: 0 }
        | StoreSettings::Sqlite { max_entries: 0, .. } = self.store
        {
            return Err(Error::Config("store.max_entries must be at least 1".into()));
        }
        if self.allow_unguarded_hits && self.store_prompt_text {
            return Err(Error::Config(
                "allow_unguarded_hits only applies when store_prompt_text is false".into(),
            ));
        }
        if let Some(adaptive) = self.adaptive {
            if !(adaptive.target_error > 0.0 && adaptive.target_error <= 0.5) {
                return Err(Error::Config(
                    "adaptive.target_error must be above 0 and at most 0.5".into(),
                ));
            }
            check_threshold("adaptive.floor", adaptive.floor)?;
        }
        for (route, settings) in &self.routes {
            if let Some(threshold) = settings.threshold {
                check_threshold(&format!("routes.{route}.threshold"), threshold)?;
            }
            if settings
                .max_length_ratio
                .is_some_and(|r| r.is_nan() || r < 1.0)
            {
                return Err(Error::Config(format!(
                    "routes.{route}.max_length_ratio must be at least 1"
                )));
            }
            let known: Vec<_> = default_guards().iter().map(|g| g.name()).collect();
            for name in &settings.disabled_guards {
                if !known.contains(&name.as_str()) {
                    return Err(Error::Config(format!(
                        "routes.{route}.disabled_guards has no guard named {name}; the guards are {}",
                        known.join(", ")
                    )));
                }
            }
        }
        Ok(())
    }

    /// Creates the embedder. The local one loads its model, and downloads it
    /// first if absent.
    pub fn embedder(&self) -> Result<Arc<dyn Embedder>> {
        match &self.embedder {
            #[cfg(feature = "local")]
            EmbedderSettings::Local { model_cache } => {
                Ok(Arc::new(veracache_embed::LocalEmbedder::new(model_cache)?))
            }
            #[cfg(not(feature = "local"))]
            EmbedderSettings::Local { .. } => Err(Error::Config(
                "this build has no local embedder; set embedder.kind to remote".into(),
            )),
            EmbedderSettings::Remote {
                base_url,
                api_key,
                model,
                dim,
            } => Ok(Arc::new(RemoteEmbedder::new(RemoteConfig {
                base_url: base_url.clone(),
                api_key: api_key.as_ref().map(|key| key.0.clone()),
                model: model.clone(),
                dim: *dim,
            })?)),
        }
    }

    /// Creates the store, for vectors of length `dim`.
    pub async fn store(&self, dim: usize) -> Result<Arc<dyn VectorStore>> {
        #[cfg(not(all(feature = "pgvector", feature = "redis", feature = "sqlite")))]
        let missing = |kind| Err(Error::Config(format!("this build has no {kind} store")));
        #[cfg(not(any(feature = "pgvector", feature = "redis")))]
        let _ = dim;
        let memory = |max_entries| MemoryStore::new().with_max_entries(max_entries);
        match &self.store {
            StoreSettings::Memory { max_entries } => Ok(Arc::new(memory(*max_entries))),
            #[cfg(feature = "sqlite")]
            StoreSettings::Sqlite { path, max_entries } => {
                let store = veracache_store::SqliteStore::open(path, memory(*max_entries));
                Ok(Arc::new(store.await?))
            }
            #[cfg(not(feature = "sqlite"))]
            StoreSettings::Sqlite { .. } => missing("sqlite"),
            #[cfg(feature = "redis")]
            StoreSettings::Redis { url } => {
                let store = veracache_store::RedisStore::connect(&url.0, dim);
                Ok(Arc::new(store.await?))
            }
            #[cfg(not(feature = "redis"))]
            StoreSettings::Redis { .. } => missing("redis"),
            #[cfg(feature = "pgvector")]
            StoreSettings::Pgvector { url } => {
                let store = veracache_store::PgvectorStore::connect(&url.0, dim);
                Ok(Arc::new(store.await?))
            }
            #[cfg(not(feature = "pgvector"))]
            StoreSettings::Pgvector { .. } => missing("pgvector"),
        }
    }

    /// Composes a guarded cache from an embedder and a store.
    pub fn compose(
        &self,
        embedder: Arc<dyn Embedder>,
        store: Arc<dyn VectorStore>,
    ) -> Result<Cache> {
        self.validate()?;
        let config = CacheConfig {
            threshold: self.threshold,
            k: self.k,
            context_mode: match self.prior_turns {
                0 => ContextMode::SingleTurn,
                turns => ContextMode::LastNTurns(turns),
            },
            store_text: self.store_prompt_text,
            unguarded: self.allow_unguarded_hits,
            adaptive: self.adaptive,
        };
        let mut cache = Cache::new(
            Arc::new(CachedEmbedder::new(embedder, EMBEDDING_LRU)),
            store,
            Arc::new(EnglishAnalyzer),
            default_guards(),
            config,
        );
        for (route, settings) in &self.routes {
            cache = cache.with_route_guards(route, settings.guards());
            if let Some(threshold) = settings.threshold {
                cache = cache.with_route_threshold(route, threshold);
            }
        }
        Ok(cache)
    }

    /// Creates the embedder and store, and composes a cache from them.
    pub async fn build(&self) -> Result<Cache> {
        self.validate()?;
        let embedder = self.embedder()?;
        let store = self.store(embedder.dim()).await?;
        self.compose(embedder, store)
    }
}

fn check_threshold(name: &str, threshold: f32) -> Result<()> {
    if threshold > 0.0 && threshold <= 1.0 {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "{name} must be above 0 and at most 1"
        )))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn parse(value: serde_json::Value) -> std::result::Result<Settings, serde_json::Error> {
        serde_json::from_value(value)
    }

    #[test]
    fn empty_settings_are_the_defaults() {
        let settings = parse(json!({})).unwrap();
        assert_eq!(settings, Settings::default());
        assert_eq!(settings.threshold, 0.88);
        assert_eq!(
            settings.store,
            StoreSettings::Memory {
                max_entries: 100_000
            }
        );
        settings.validate().unwrap();
    }

    #[test]
    fn unknown_fields_are_errors() {
        for value in [
            json!({"treshold": 0.9}),
            json!({"routes": {"m": {"guards": []}}}),
            json!({"embedder": {"kind": "local", "model": "x"}}),
            json!({"embedder": {"kind": "other"}}),
            json!({"store": {"kind": "memory", "path": "x"}}),
            json!({"store": {"kind": "sqlite"}}),
        ] {
            assert!(parse(value.clone()).is_err(), "{value}");
        }
    }

    #[test]
    fn bad_values_are_explained() {
        let cases = [
            (json!({"threshold": 0}), "threshold must be above 0"),
            (json!({"threshold": 1.5}), "threshold must be above 0"),
            (json!({"k": 0}), "k must be at least 1"),
            (
                json!({"store": {"kind": "memory", "max_entries": 0}}),
                "store.max_entries must be",
            ),
            (
                json!({"adaptive": {"target_error": 0}}),
                "adaptive.target_error must be",
            ),
            (
                json!({"adaptive": {"target_error": 0.02, "floor": 0}}),
                "adaptive.floor must be",
            ),
            (
                json!({"allow_unguarded_hits": true}),
                "only applies when store_prompt_text is false",
            ),
            (
                json!({"routes": {"m": {"threshold": 2}}}),
                "routes.m.threshold must be",
            ),
            (
                json!({"routes": {"m": {"max_length_ratio": 0.5}}}),
                "routes.m.max_length_ratio must be",
            ),
            (
                json!({"routes": {"m": {"disabled_guards": ["numbers"]}}}),
                "no guard named numbers; the guards are number, date",
            ),
        ];
        for (value, expected) in cases {
            let error = parse(value).unwrap().validate().unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn a_route_turns_off_only_the_guards_it_names() {
        let names = |route: &RouteSettings| -> Vec<_> {
            route.guards().iter().map(|guard| guard.name()).collect()
        };
        let all = names(&RouteSettings::default());
        assert_eq!(all.len(), default_guards().len());

        let route = RouteSettings {
            disabled_guards: vec!["entity".into()],
            max_length_ratio: Some(9.0),
            ..RouteSettings::default()
        };
        let expected: Vec<_> = all.into_iter().filter(|name| *name != "entity").collect();
        assert_eq!(names(&route), expected);
    }

    #[test]
    fn debug_output_hides_secrets() {
        let settings = parse(json!({
            "embedder": {
                "kind": "remote",
                "base_url": "http://x",
                "api_key": "hunter2",
                "model": "m",
                "dim": 2
            },
            "store": {"kind": "redis", "url": "redis://:hunter2@host"}
        }));
        let debug = format!("{:?}", settings.unwrap());
        assert!(!debug.contains("hunter2"), "{debug}");
    }
}
