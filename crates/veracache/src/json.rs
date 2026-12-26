//! A cache that takes and returns JSON text, for bindings to other languages.

use std::time::{Duration, SystemTime};

use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use veracache_core::{
    Cache, CacheRequest, ChatMessage, DeleteFilter, Error, Feedback, LookupOptions, ResponseMeta,
    Result, SetOptions,
};

use crate::messages::NOT_TEXT;
use crate::{Settings, chat_messages};

/// A [`Cache`] that takes and returns JSON text, which is what the Node and
/// Python packages pass across the language boundary. Fields that are null
/// count as absent.
pub struct JsonCache(Cache);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    tenant: String,
    model: String,
    prompt: Option<String>,
    messages: Option<Vec<Value>>,
    #[serde(default)]
    tools: Value,
    #[serde(default)]
    response_format: Value,
    #[serde(default)]
    version: String,
    route: Option<String>,
    min_threshold: Option<f32>,
    #[serde(default)]
    exact_only: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetFields {
    ttl_secs: Option<u64>,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FeedbackFields {
    tenant: String,
    entry_id: String,
    correct: bool,
    /// Without it the report counts at 1.0, where it can make the entry
    /// stricter but never looser.
    score: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteFields {
    tag: Option<String>,
    version: Option<String>,
    older_than_secs: Option<u64>,
}

fn parse<T: DeserializeOwned>(text: &str, wrap: fn(String) -> Error) -> Result<T> {
    let wrong = |error: serde_json::Error| wrap(error.to_string());
    let mut value: Value = serde_json::from_str(text).map_err(wrong)?;
    if let Value::Object(fields) = &mut value {
        fields.retain(|_, value| !value.is_null());
    }
    serde_json::from_value(value).map_err(wrong)
}

/// The parts of a request that [`CacheRequest`] borrows.
struct Owned {
    request: Request,
    messages: Vec<ChatMessage>,
    isolation: Value,
}

impl Owned {
    /// `None` if the prompt is something other than text, which is not cached.
    fn parse(text: &str) -> Result<Option<Self>> {
        let mut request: Request = parse(text, Error::Request)?;
        let messages = match (request.prompt.take(), request.messages.take()) {
            (Some(prompt), None) => vec![json!({"role": "user", "content": prompt})],
            (None, Some(messages)) => messages,
            _ => return Err(Error::Request("pass either prompt or messages".into())),
        };
        let (messages, extras) = match chat_messages(messages) {
            Ok(converted) => converted,
            Err(NOT_TEXT) => return Ok(None),
            Err(reason) => return Err(Error::Request(reason.into())),
        };
        let isolation = json!({
            "response_format": request.response_format,
            "prompt_extras": extras,
        });
        Ok(Some(Self {
            request,
            messages,
            isolation,
        }))
    }

    fn as_request(&self) -> CacheRequest<'_> {
        let request = &self.request;
        CacheRequest {
            tenant: &request.tenant,
            model: &request.model,
            messages: &self.messages,
            tools: &request.tools,
            response_format: &self.isolation,
            version_tag: &request.version,
            route: request.route.as_ref().unwrap_or(&request.model),
        }
    }
}

impl JsonCache {
    /// Builds a cache from [`Settings`].
    pub async fn create(settings: &str) -> Result<Self> {
        let settings: Settings = parse(settings, Error::Config)?;
        Ok(settings.build().await?.into())
    }

    /// Looks a request up. Returns the hit, or `None` on a miss or a cache
    /// failure.
    pub async fn get(&self, request: &str) -> Result<Option<String>> {
        let Some(owned) = Owned::parse(request)? else {
            return Ok(None);
        };
        let options = LookupOptions {
            exact_only: owned.request.exact_only,
            min_threshold: owned.request.min_threshold,
        };
        let lookup = self.0.decide_with(&owned.as_request(), options).await;
        Ok(lookup.hit.map(|hit| {
            json!({
                "response": String::from_utf8_lossy(&hit.entry.response),
                "score": hit.score,
                "exact": hit.exact,
                "entry_id": hit.entry.id.to_string(),
            })
            .to_string()
        }))
    }

    /// Stores the response to a request.
    pub async fn set(&self, request: &str, response: String, options: &str) -> Result<()> {
        let options: SetFields = parse(options, Error::Request)?;
        let Some(owned) = Owned::parse(request)? else {
            return Ok(());
        };
        let meta = ResponseMeta {
            model: owned.request.model.clone(),
            ..ResponseMeta::default()
        };
        let version = &owned.request.version;
        let options = SetOptions {
            ttl: options.ttl_secs.map(Duration::from_secs),
            tags: options.tags,
            version: (!version.is_empty()).then(|| version.clone()),
        };
        let request = owned.as_request();
        self.0.set(&request, response.into(), meta, options).await;
        Ok(())
    }

    /// Reports whether a hit was right. Returns `false` if the tenant has no
    /// such entry.
    pub async fn feedback(&self, report: &str) -> Result<bool> {
        let report: FeedbackFields = parse(report, Error::Request)?;
        let wrong = |_| Error::Request("entry_id is not an entry id".into());
        let feedback = Feedback {
            correct: report.correct,
            score: report.score.unwrap_or(1.0),
        };
        let id = report.entry_id.parse().map_err(wrong)?;
        self.0.feedback(&report.tenant, id, feedback).await
    }

    /// Deletes the entries that match every given field, and counts them.
    pub async fn delete(&self, filter: &str) -> Result<u64> {
        let fields: DeleteFields = parse(filter, Error::Request)?;
        let filter = DeleteFilter {
            namespace: None,
            tag: fields.tag,
            version: fields.version,
            created_before: fields.older_than_secs.map(|seconds| {
                let time = SystemTime::now().checked_sub(Duration::from_secs(seconds));
                // No entry is older than the clock can represent.
                time.unwrap_or(SystemTime::UNIX_EPOCH)
            }),
        };
        if filter == DeleteFilter::default() {
            let usage = "pass at least one of tag, version, or older_than_secs";
            return Err(Error::Request(usage.into()));
        }
        self.0.delete(filter).await
    }

    /// Frees the space of expired entries, which are never served, and counts
    /// them.
    pub async fn purge_expired(&self) -> Result<u64> {
        self.0.purge_expired().await
    }

    /// Cache failures so far. Each one became a miss or a response not stored.
    pub fn error_count(&self) -> u64 {
        self.0.error_count()
    }
}

impl From<Cache> for JsonCache {
    fn from(cache: Cache) -> Self {
        Self(cache)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use async_trait::async_trait;
    use veracache_core::{CacheConfig, Embedder};

    use super::*;
    use crate::memory_cache;

    /// Puts all prompts close together, so only guards tell them apart.
    struct FakeEmbedder;

    #[async_trait]
    impl Embedder for FakeEmbedder {
        fn id(&self) -> &str {
            "fake"
        }

        fn dim(&self) -> usize {
            2
        }

        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let vector = |text: &String| vec![1.0, text.len() as f32 / 300.0];
            Ok(texts.iter().map(vector).collect())
        }
    }

    fn cache() -> JsonCache {
        memory_cache(Arc::new(FakeEmbedder), CacheConfig::default()).into()
    }

    fn ask(prompt: &str, extra: Value) -> String {
        let mut request = json!({"tenant": "t", "model": "m", "prompt": prompt});
        for (key, value) in extra.as_object().unwrap() {
            request[key] = value.clone();
        }
        request.to_string()
    }

    async fn hit(cache: &JsonCache, request: &str) -> Option<Value> {
        let hit = cache.get(request).await.unwrap();
        hit.map(|text| serde_json::from_str(&text).unwrap())
    }

    const FRANCE: &str = "what is the capital of France?";

    #[tokio::test]
    async fn a_stored_response_comes_back_for_a_paraphrase_only() {
        let cache = cache();
        let request = ask(FRANCE, json!({"version": null}));
        assert_eq!(hit(&cache, &request).await, None);
        cache.set(&request, "Paris".into(), "{}").await.unwrap();

        let exact = hit(&cache, &request).await.unwrap();
        assert_eq!(
            (&exact["response"], &exact["exact"]),
            (&json!("Paris"), &json!(true))
        );
        let paraphrase = ask("tell me the capital of France", json!({}));
        let semantic = hit(&cache, &paraphrase).await.unwrap();
        assert_eq!(semantic["exact"], false);
        assert_eq!(semantic["entry_id"], exact["entry_id"]);

        let germany = ask("what is the capital of Germany?", json!({}));
        assert_eq!(hit(&cache, &germany).await, None);
        assert_eq!(cache.error_count(), 0);
    }

    #[tokio::test]
    async fn every_isolating_field_separates_entries() {
        let cache = cache();
        let stored = ask(FRANCE, json!({}));
        cache.set(&stored, "Paris".into(), "{}").await.unwrap();
        for other in [
            json!({"tenant": "u"}),
            json!({"model": "n"}),
            json!({"version": "2"}),
            json!({"tools": [{"type": "function"}]}),
            json!({"response_format": {"type": "json_object"}}),
            json!({"prompt": null, "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": FRANCE},
            ]}),
            json!({"prompt": null, "messages": [{"role": "user", "content": FRANCE, "name": "a"}]}),
        ] {
            let request = ask(FRANCE, other.clone());
            assert_eq!(hit(&cache, &request).await, None, "{other}");
        }
        let same = json!({"prompt": null, "messages": [{"role": "user", "content": FRANCE}]});
        assert!(hit(&cache, &ask(FRANCE, same)).await.is_some());
    }

    #[tokio::test]
    async fn callers_can_tighten_a_lookup() {
        let cache = cache();
        let stored = ask(FRANCE, json!({}));
        cache.set(&stored, "Paris".into(), "{}").await.unwrap();
        for stricter in [json!({"exact_only": true}), json!({"min_threshold": 1})] {
            let paraphrase = ask("tell me the capital of France", stricter.clone());
            assert_eq!(hit(&cache, &paraphrase).await, None, "{stricter}");
        }
    }

    #[tokio::test]
    async fn prompts_that_are_not_text_are_not_cached() {
        let cache = cache();
        let image = json!([{"type": "image_url", "image_url": {"url": "x"}}]);
        let messages = json!([{"role": "user", "content": image}]);
        let request = ask("", json!({"prompt": null, "messages": messages}));
        cache.set(&request, "A cat".into(), "{}").await.unwrap();
        assert_eq!(hit(&cache, &request).await, None);
    }

    #[tokio::test]
    async fn entries_take_feedback_and_can_be_deleted() {
        let cache = cache();
        let request = ask(FRANCE, json!({}));
        let options = json!({"ttl_secs": 60, "tags": ["geo"]}).to_string();
        cache.set(&request, "Paris".into(), &options).await.unwrap();
        let id = hit(&cache, &request).await.unwrap()["entry_id"].clone();

        let report = |tenant: &str| {
            json!({"tenant": tenant, "entry_id": id, "correct": false, "score": 0.9}).to_string()
        };
        assert!(cache.feedback(&report("t")).await.unwrap());
        assert!(!cache.feedback(&report("other")).await.unwrap());

        assert_eq!(cache.delete(r#"{"tag": "food"}"#).await.unwrap(), 0);
        assert_eq!(cache.delete(r#"{"tag": "geo"}"#).await.unwrap(), 1);
        assert_eq!(hit(&cache, &request).await, None);
        assert_eq!(cache.purge_expired().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn malformed_input_is_explained() {
        let cache = cache();
        let error = async |request: Value| {
            let result = cache.get(&request.to_string()).await;
            result.unwrap_err().to_string()
        };
        let cases = [
            (
                json!({"model": "m", "prompt": "x"}),
                "missing field `tenant`",
            ),
            (
                json!({"tenant": "t", "model": "m"}),
                "either prompt or messages",
            ),
            (
                json!({"tenant": "t", "model": "m", "prompt": "x", "threshold": 0.5}),
                "unknown field `threshold`",
            ),
            (
                json!({"tenant": "t", "model": "m", "messages": [{"content": "x"}]}),
                "a message has no role",
            ),
        ];
        for (request, expected) in cases {
            let error = error(request).await;
            assert!(error.contains(expected), "{error}");
        }
        assert!(cache.get("not json").await.is_err());
        assert!(
            cache.delete("{}").await.is_err(),
            "deletes nothing by default"
        );
        let settings = JsonCache::create(r#"{"treshold": 0.9}"#).await;
        let error = settings.err().unwrap().to_string();
        assert!(
            error.starts_with("invalid settings: unknown field"),
            "{error}"
        );
    }
}
