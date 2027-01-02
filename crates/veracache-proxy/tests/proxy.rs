//! The proxy end to end, against a scripted upstream.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::Request;
use axum::http::HeaderMap;
use axum::response::Response;
use futures_util::{StreamExt, stream};
use reqwest::{Client, RequestBuilder};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use veracache::{
    Adaptive, CacheEntry, Candidate, DeleteFilter, Embedder, EntryId, Error, Feedback, Namespace,
    Result, Secret, StoreSettings, VectorStore,
};
use veracache_proxy::{App, Config, TenantMode, TenantSource, router};

const FRANCE: &str = "what is the capital of France?";
const PARAPHRASE: &str = "tell me the capital of France";
const GERMANY: &str = "what is the capital of Germany?";
/// An answer that a stream delivers a few bytes at a time.
const PIECES: &str = "Zürich, 東京 and \"data: [DONE]\"\n\ndata: [DONE]\n\n🙂";

/// How something the proxy depends on behaves right now.
#[derive(Debug, Clone, Copy, Default)]
enum State {
    #[default]
    Works,
    Fails,
    Hangs,
    /// Takes 20 ms for each call, one after the other.
    Slow,
}

/// Lets a test break a dependency, and repair it, while the proxy runs.
#[derive(Clone, Default)]
struct Health(Arc<Mutex<State>>, Arc<tokio::sync::Mutex<()>>);

impl Health {
    fn set(&self, state: State) {
        *self.0.lock().unwrap() = state;
    }

    async fn check(&self) -> Result<()> {
        let state = *self.0.lock().unwrap();
        match state {
            State::Works => Ok(()),
            State::Fails => Err(Error::Store("it is down".into())),
            State::Hangs => std::future::pending().await,
            State::Slow => {
                let _turn = self.1.lock().await;
                tokio::time::sleep(Duration::from_millis(20)).await;
                Ok(())
            }
        }
    }
}

/// Puts every "capital" prompt close together, so only guards tell them apart.
#[derive(Default)]
struct FakeEmbedder(Health);

#[async_trait]
impl Embedder for FakeEmbedder {
    fn id(&self) -> &str {
        "fake"
    }

    fn dim(&self) -> usize {
        2
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.0.check().await?;
        let vector = |text: &String| match text.contains("capital") {
            true => vec![1.0, text.len() as f32 / 300.0],
            false => vec![-1.0, text.len() as f32],
        };
        Ok(texts.iter().map(vector).collect())
    }
}

/// The configured store, which a test can break.
struct FakeStore {
    inner: Arc<dyn VectorStore>,
    health: Health,
}

#[async_trait]
impl VectorStore for FakeStore {
    async fn upsert(&self, entry: CacheEntry) -> Result<()> {
        self.health.check().await?;
        self.inner.upsert(entry).await
    }

    async fn search(&self, ns: &Namespace, vector: &[f32], k: usize) -> Result<Vec<Candidate>> {
        self.health.check().await?;
        self.inner.search(ns, vector, k).await
    }

    async fn get_exact(&self, ns: &Namespace, key_hash: &[u8; 32]) -> Result<Option<CacheEntry>> {
        self.health.check().await?;
        self.inner.get_exact(ns, key_hash).await
    }

    async fn delete(&self, filter: DeleteFilter) -> Result<u64> {
        self.health.check().await?;
        self.inner.delete(filter).await
    }

    async fn record_feedback(
        &self,
        tenant_hash: &[u8; 32],
        id: EntryId,
        feedback: Feedback,
    ) -> Result<bool> {
        self.health.check().await?;
        let recorded = self.inner.record_feedback(tenant_hash, id, feedback);
        recorded.await
    }

    async fn purge_expired(&self) -> Result<u64> {
        self.health.check().await?;
        self.inner.purge_expired().await
    }
}

/// One request the upstream received.
#[derive(Clone)]
struct Seen {
    path: String,
    headers: HeaderMap,
    body: Bytes,
}

#[derive(Clone, Default)]
struct Upstream {
    seen: Arc<Mutex<Vec<Seen>>>,
    /// Sends the stream's second half only after this many milliseconds.
    pause: Arc<AtomicUsize>,
    health: Health,
}

impl Upstream {
    fn calls(&self) -> usize {
        self.seen.lock().unwrap().len()
    }

    fn last(&self) -> Seen {
        self.seen.lock().unwrap().last().unwrap().clone()
    }

    async fn answer(self, request: Request) -> Response {
        let (parts, body) = request.into_parts();
        let body = to_bytes(body, usize::MAX).await.unwrap();
        self.health.check().await.unwrap();
        let number = {
            let mut seen = self.seen.lock().unwrap();
            seen.push(Seen {
                path: parts.uri.to_string(),
                headers: parts.headers,
                body: body.clone(),
            });
            seen.len()
        };
        let body: Value = serde_json::from_slice(&body).unwrap_or_default();
        let prompt = body["messages"][0]["content"].as_str();
        let prompt = prompt.or(body["prompt"].as_str()).unwrap_or_default();
        let chat = parts.uri.path().ends_with("/chat/completions");
        if !chat && !parts.uri.path().ends_with("/completions") {
            return Response::builder()
                .header("x-from", "upstream")
                .body(Body::from(format!("passed {}", parts.uri)))
                .unwrap();
        }
        if prompt.contains("fail") {
            return Response::builder()
                .status(429)
                .header("content-type", "application/json")
                .body(Body::from(r#"{"error":{"message":"slow down"}}"#))
                .unwrap();
        }
        if prompt.contains("breaks off") {
            let start = Ok(r#"{"choices": [{"index": 0,"#);
            let parts = [start, Err(std::io::Error::other("the connection broke"))];
            // The pause lets the start leave before the connection breaks.
            let parts = stream::iter(parts).then(|part| async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                part
            });
            return Response::builder()
                .header("content-type", "application/json")
                .body(Body::from_stream(parts))
                .unwrap();
        }
        let answer = if prompt.contains("long") {
            "x".repeat(5_000)
        } else if prompt.contains("constant") {
            "the same".into()
        } else if prompt.contains("pieces") {
            PIECES.into()
        } else {
            format!("answer {number}")
        };
        let finish = if prompt.contains("cut off") {
            "length"
        } else {
            "stop"
        };
        if body["stream"] == json!(true) {
            let usage = body["stream_options"]["include_usage"] == json!(true);
            return self.stream(chat, &answer, finish, usage, prompt.contains("broken"));
        }
        let choice = if chat {
            json!({"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": finish})
        } else {
            json!({"index": 0, "text": answer, "finish_reason": finish})
        };
        let response = json!({
            "id": format!("id-{number}"), "created": 1, "model": "m-2026", "choices": [choice],
            "object": if chat { "chat.completion" } else { "text_completion" },
            "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
        });
        Response::builder()
            .header("content-type", "application/json")
            .body(Body::from(response.to_string()))
            .unwrap()
    }

    fn stream(
        &self,
        chat: bool,
        answer: &str,
        finish: &str,
        usage: bool,
        broken: bool,
    ) -> Response {
        let chunk = |text: &str, finish: Value| {
            let choice = if chat {
                json!({"index": 0, "delta": {"content": text}, "finish_reason": finish})
            } else {
                json!({"index": 0, "text": text, "finish_reason": finish})
            };
            let chunk = json!({"id": "s", "created": 1, "model": "m-2026", "choices": [choice]});
            format!("data: {chunk}\n\n")
        };
        let (first, second) = answer.split_at(answer.len() / 2);
        let mut rest = chunk(second, Value::Null) + &chunk("", finish.into());
        if usage {
            let usage = json!({"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9});
            rest += &format!(
                "data: {}\n\n",
                json!({"id": "s", "choices": [], "usage": usage})
            );
        }
        if !broken {
            rest += "data: [DONE]\n\n";
        }
        let pause = Duration::from_millis(self.pause.load(Ordering::SeqCst) as u64);
        let first = chunk(first, Value::Null);
        let mut parts = vec![(Duration::ZERO, first.clone().into_bytes())];
        if answer == PIECES {
            // Cuts characters and event names in half.
            let whole = (first + &rest).into_bytes();
            let pieces = whole
                .chunks(5)
                .map(|piece| (Duration::ZERO, piece.to_vec()));
            parts = pieces.collect();
        } else {
            parts.push((pause, rest.into_bytes()));
        }
        let body = stream::iter(parts).then(|(pause, part)| async move {
            tokio::time::sleep(pause).await;
            Ok::<_, Infallible>(part)
        });
        Response::builder()
            .header("content-type", "text/event-stream; charset=utf-8")
            .body(Body::from_stream(body))
            .unwrap()
    }
}

async fn listen(router: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await });
    address
}

struct Harness {
    upstream: Upstream,
    embedder: Health,
    store: Health,
    base: String,
    client: Client,
}

impl Harness {
    async fn new() -> Self {
        Self::with(|_| {}).await
    }

    async fn with(change: impl FnOnce(&mut Config)) -> Self {
        let upstream = Upstream::default();
        let answer = upstream.clone();
        let address = listen(Router::new().fallback(move |r| answer.clone().answer(r))).await;
        let mut config = Config::default();
        config.upstream.base_url = format!("http://{address}/api/v1");
        change(&mut config);
        let embedder = FakeEmbedder::default();
        let store = FakeStore {
            inner: config.cache.store(embedder.dim()).await.unwrap(),
            health: Health::default(),
        };
        let healths = (embedder.0.clone(), store.health.clone());
        let app = App::new(config, Arc::new(embedder), Arc::new(store)).unwrap();
        let address = listen(router(Arc::new(app))).await;
        Self {
            upstream,
            embedder: healths.0,
            store: healths.1,
            base: format!("http://{address}"),
            client: Client::new(),
        }
    }

    fn post(&self, path: &str, body: &Value) -> RequestBuilder {
        self.post_as("key-a", path, body)
    }

    fn post_as(&self, key: &str, path: &str, body: &Value) -> RequestBuilder {
        let request = self.client.post(format!("{}{path}", self.base));
        request.bearer_auth(key).json(body)
    }

    fn ask(&self, prompt: &str) -> RequestBuilder {
        self.post("/v1/chat/completions", &chat(prompt, json!({})))
    }

    fn ask_streaming(&self, prompt: &str) -> RequestBuilder {
        let extra = json!({"stream": true, "stream_options": {"include_usage": true}});
        self.post("/v1/chat/completions", &chat(prompt, extra))
    }
}

fn chat(prompt: &str, extra: Value) -> Value {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": prompt}]});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

/// Sends a request and returns its `x-veracache` result and body.
async fn send(request: RequestBuilder) -> (String, String) {
    let response = request.send().await.unwrap();
    let result = response.headers().get("x-veracache");
    let result = result
        .map_or("", |value| value.to_str().unwrap())
        .to_owned();
    (result, response.text().await.unwrap())
}

async fn result(request: RequestBuilder) -> String {
    send(request).await.0
}

fn content(body: &str) -> String {
    let body: Value = serde_json::from_str(body).unwrap();
    let text = body["choices"][0]["message"]["content"].as_str();
    text.unwrap().to_owned()
}

/// Joins a stream's text, checking that it ends with `[DONE]`.
fn streamed_content(body: &str) -> String {
    let mut text = String::new();
    let events: Vec<_> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(events.last(), Some(&"[DONE]"), "{body}");
    for event in &events[..events.len() - 1] {
        let event: Value = serde_json::from_str(event).unwrap();
        text += event["choices"][0]["delta"]["content"]
            .as_str()
            .unwrap_or("");
    }
    text
}

#[tokio::test]
async fn a_repeated_request_is_a_hit_with_no_upstream_call() {
    let proxy = Harness::new().await;
    let (first, original) = send(proxy.ask(FRANCE)).await;
    assert_eq!(first, "MISS");

    let response = proxy.ask(FRANCE).send().await.unwrap();
    let header = |name: &str| response.headers()[name].to_str().unwrap().to_owned();
    assert_eq!(header("x-veracache"), "HIT");
    assert_eq!(header("x-veracache-score"), "1.0000");
    assert_eq!(header("x-veracache-entry-id").len(), 32);
    assert_eq!(header("content-type"), "application/json");
    assert_eq!(response.text().await.unwrap(), original);
    assert_eq!(proxy.upstream.calls(), 1);

    let (paraphrase, body) = send(proxy.ask(PARAPHRASE)).await;
    assert_eq!((paraphrase.as_str(), body), ("HIT", original));
    assert_eq!(proxy.upstream.calls(), 1);
}

#[tokio::test]
async fn a_similar_question_with_another_answer_is_a_miss() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE)).await;
    let (outcome, body) = send(proxy.ask(GERMANY)).await;
    assert_eq!(
        (outcome.as_str(), content(&body).as_str()),
        ("MISS", "answer 2")
    );
}

#[tokio::test]
async fn upstream_gets_the_request_without_proxy_headers() {
    let proxy = Harness::new().await;
    let body = r#"{ "model":"m", "messages":[{"role":"user","content":"hello there"}] }"#;
    let request = proxy
        .client
        .post(format!("{}/v1/chat/completions?api-version=1", proxy.base))
        .bearer_auth("key-a")
        .header("x-veracache-tags", "t")
        .header("x-custom", "kept")
        .header("connection", "x-hop")
        .header("x-hop", "dropped")
        .body(body);
    assert_eq!(result(request).await, "MISS");

    let seen = proxy.upstream.last();
    assert_eq!(seen.path, "/api/v1/chat/completions?api-version=1");
    assert_eq!(seen.body, body);
    assert_eq!(seen.headers["authorization"], "Bearer key-a");
    assert_eq!(seen.headers["x-custom"], "kept");
    assert!(!seen.headers.contains_key("x-hop"));
    let mut names = seen.headers.keys().map(|name| name.as_str());
    assert!(!names.any(|name| name.starts_with("x-veracache")));
}

#[tokio::test]
async fn other_routes_pass_through() {
    let proxy = Harness::new().await;
    let get = |path: &str| proxy.client.get(format!("{}{path}", proxy.base));
    for (path, upstream_path) in [
        ("/v1/models?limit=2", "/api/v1/models?limit=2"),
        (
            "/v1/chat/completions/id/messages",
            "/api/v1/chat/completions/id/messages",
        ),
        (
            "/openai/deployments/d/embeddings",
            "/openai/deployments/d/embeddings",
        ),
        ("/v1beta/x", "/v1beta/x"),
        ("//elsewhere.example/x", "//elsewhere.example/x"),
    ] {
        let response = get(path).send().await.unwrap();
        assert_eq!(response.headers()["x-from"], "upstream");
        assert_eq!(
            response.text().await.unwrap(),
            format!("passed {upstream_path}")
        );
        let seen = proxy.upstream.last();
        assert_eq!(seen.path, upstream_path);
        assert!(seen.body.is_empty() && !seen.headers.contains_key("transfer-encoding"));
    }

    // Listing stored completions shares a path with creating one.
    let response = get("/v1/chat/completions").send().await.unwrap();
    assert!(!response.headers().contains_key("x-veracache"));

    let upload = "x".repeat(3 << 20);
    let request = proxy.client.post(format!("{}/v1/files", proxy.base));
    request.body(upload.clone()).send().await.unwrap();
    assert_eq!(proxy.upstream.last().body, upload);

    let calls = proxy.upstream.calls();
    let unknown = get("/veracache/nope").send().await.unwrap();
    assert_eq!(unknown.status(), 404);
    assert_eq!(proxy.upstream.calls(), calls, "reserved paths stay here");
}

#[tokio::test]
async fn errors_and_incomplete_answers_are_not_cached() {
    let proxy = Harness::with(|config| config.policy.max_entry_bytes = 2_000).await;
    for prompt in [
        "please fail this request",
        "please get cut off in the middle",
        "please write a long answer",
    ] {
        let (first, body) = send(proxy.ask(prompt)).await;
        assert_eq!(first, "MISS", "{prompt}");
        assert!(!body.is_empty());
        assert_eq!(result(proxy.ask(prompt)).await, "MISS", "{prompt}");
    }
    let (_, body) = send(proxy.ask("please write a long answer")).await;
    assert_eq!(
        content(&body).len(),
        5_000,
        "an oversize body arrives whole"
    );

    let status = proxy.ask("please fail this request").send().await.unwrap();
    assert_eq!(status.status(), 429);
}

#[tokio::test]
async fn uncacheable_requests_bypass() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE)).await;
    let history = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": FRANCE},
    ]);
    for extra in [
        json!({"temperature": 0.9}),
        json!({"n": 2}),
        json!({"tool_choice": "required"}),
        json!({"messages": history}),
    ] {
        let body = chat(FRANCE, extra.clone());
        for _ in 0..2 {
            let outcome = result(proxy.post("/v1/chat/completions", &body)).await;
            assert_eq!(outcome, "BYPASS", "{extra}");
        }
    }
    let off = proxy.ask(FRANCE).header("x-veracache-mode", "off");
    assert_eq!(result(off).await, "BYPASS");
}

#[tokio::test]
async fn an_unreachable_upstream_is_a_bad_gateway() {
    let proxy = Harness::with(|c| c.upstream.base_url = "http://127.0.0.1:1/v1".into()).await;
    let response = proxy.ask(FRANCE).send().await.unwrap();
    assert_eq!(response.status(), 502);
    assert_eq!(response.headers()["x-veracache"], "MISS");
}

#[tokio::test]
async fn request_headers_can_only_tighten_a_lookup() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE)).await;
    // Similar enough for a lowered threshold, not for the configured one.
    let far = "what is the capital of France, and please give me a very long explanation of how \
               the place came to be the seat of government over the centuries, in some detail?";
    let lowered = proxy.ask(far).header("x-veracache-threshold", "0.1");
    assert_eq!(result(lowered.header("x-veracache-ttl", "0")).await, "MISS");

    let raised = proxy.ask(PARAPHRASE).header("x-veracache-threshold", "1");
    assert_eq!(result(raised.header("x-veracache-ttl", "0")).await, "MISS");
    let exact = proxy.ask(PARAPHRASE).header("x-veracache-mode", "exact");
    assert_eq!(result(exact.header("x-veracache-ttl", "0")).await, "MISS");
    assert_eq!(
        result(proxy.ask(PARAPHRASE)).await,
        "HIT",
        "a zero TTL stored nothing"
    );

    for (name, value) in [
        ("x-veracache-mode", "loose"),
        ("x-veracache-threshold", "2"),
        ("x-veracache-threshold", "NaN"),
        ("x-veracache-ttl", "-1"),
        ("x-veracache-ttl", "soon"),
    ] {
        let response = proxy.ask(FRANCE).header(name, value).send().await.unwrap();
        assert_eq!(response.status(), 400, "{name}: {value}");
    }
    let endless = proxy
        .ask("how do I bake bread?")
        .header("x-veracache-ttl", u64::MAX);
    assert_eq!(result(endless).await, "MISS");
    assert_eq!(result(proxy.ask("how do I bake bread?")).await, "HIT");
}

#[tokio::test]
async fn an_entry_expires_after_its_ttl() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE).header("x-veracache-ttl", "1")).await;
    assert_eq!(result(proxy.ask(FRANCE)).await, "HIT");
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    assert_eq!(result(proxy.ask(FRANCE)).await, "MISS");
}

#[tokio::test]
async fn tenants_never_share_entries() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE)).await;
    let as_other = |header: &str, value: &str| {
        let body = chat(FRANCE, json!({}));
        let request = proxy
            .client
            .post(format!("{}/v1/chat/completions", proxy.base));
        request.header(header, value).json(&body)
    };
    assert_eq!(
        result(as_other("authorization", "Bearer key-b")).await,
        "MISS"
    );
    assert_eq!(result(as_other("api-key", "key-a")).await, "MISS");

    // Naming a tenant is not proof of being one.
    let spoof = as_other("authorization", "Bearer key-c").header("x-veracache-tenant", "key-a");
    assert_eq!(result(spoof).await, "MISS");

    // A shared placeholder key must not join callers with different real keys.
    let placeholder = |key: &str| as_other("authorization", "Bearer none").header("api-key", key);
    assert_eq!(result(placeholder("real-1")).await, "MISS");
    assert_eq!(result(placeholder("real-2")).await, "MISS");
    assert_eq!(result(placeholder("real-1")).await, "HIT");

    // One key can act for several organizations and projects.
    let project = |name: &str| proxy.ask(FRANCE).header("openai-project", name);
    assert_eq!(result(project("one")).await, "MISS");
    assert_eq!(result(project("two")).await, "MISS");
    assert_eq!(result(project("one")).await, "HIT");
    assert_eq!(
        result(proxy.ask(FRANCE).header("cookie", "user=1")).await,
        "MISS"
    );

    for (header, value) in [("openai-project", "one"), ("cookie", "consent=yes")] {
        let outcome = result(as_other(header, value)).await;
        assert_eq!(outcome, "BYPASS", "{header} alone identifies nobody");
    }

    for blank in ["", "Bearer", "Bearer "] {
        let outcome = result(as_other("authorization", blank)).await;
        assert_eq!(outcome, "BYPASS", "{blank:?} identifies nobody");
    }
}

#[tokio::test]
async fn configured_headers_also_separate_callers() {
    let proxy = Harness::with(|c| c.tenant.extra_headers = vec!["X-Corp-User".into()]).await;
    let ask = |user: &str| proxy.ask(FRANCE).header("x-corp-user", user);
    assert_eq!(result(ask("ann")).await, "MISS");
    assert_eq!(result(ask("ben")).await, "MISS");
    assert_eq!(result(ask("ann")).await, "HIT");
}

#[tokio::test]
async fn a_different_query_string_is_a_different_request() {
    let proxy = Harness::new().await;
    let ask = |query: &str| {
        let path = format!("/v1/chat/completions{query}");
        proxy.post(&path, &chat(FRANCE, json!({})))
    };
    assert_eq!(result(ask("?api-version=1")).await, "MISS");
    assert_eq!(result(ask("?api-version=2")).await, "MISS");
    assert_eq!(result(ask("")).await, "MISS");
    assert_eq!(result(ask("?api-version=1")).await, "HIT");
}

#[tokio::test]
async fn a_request_cannot_outlive_the_configured_ttl() {
    let proxy = Harness::with(|config| config.policy.ttl_secs = 1).await;
    send(proxy.ask(FRANCE).header("x-veracache-ttl", u64::MAX)).await;
    assert_eq!(result(proxy.ask(FRANCE)).await, "HIT");
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    assert_eq!(result(proxy.ask(FRANCE)).await, "MISS");
}

#[tokio::test]
async fn a_trusted_gateway_names_the_tenant() {
    let proxy = Harness::with(|config| {
        config.tenant.source = TenantSource::Header;
        config.tenant.trusted_gateway = true;
    })
    .await;
    let ask = |tenant: &str| proxy.ask(FRANCE).header("x-veracache-tenant", tenant);
    assert_eq!(result(ask("acme")).await, "MISS");
    assert_eq!(result(ask("acme")).await, "HIT");
    assert_eq!(result(ask("globex")).await, "MISS");
    assert_eq!(result(proxy.ask(FRANCE)).await, "BYPASS");
    let doubled = ask("acme").header("x-veracache-tenant", "globex");
    assert_eq!(result(doubled).await, "BYPASS", "two values are ambiguous");
}

#[tokio::test]
async fn single_mode_shares_one_cache() {
    let proxy = Harness::with(|config| config.tenant.mode = TenantMode::Single).await;
    send(proxy.ask(FRANCE)).await;
    let body = chat(FRANCE, json!({}));
    let anonymous = proxy
        .client
        .post(format!("{}/v1/chat/completions", proxy.base));
    assert_eq!(result(anonymous.json(&body)).await, "HIT");
}

#[tokio::test]
async fn a_streamed_miss_is_stored_and_served_in_both_forms() {
    let proxy = Harness::new().await;
    let (first, body) = send(proxy.ask_streaming(FRANCE)).await;
    assert_eq!(first, "MISS");
    assert_eq!(streamed_content(&body), "answer 1");

    let response = proxy.ask_streaming(FRANCE).send().await.unwrap();
    assert_eq!(response.headers()["x-veracache"], "HIT");
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let body = response.text().await.unwrap();
    assert_eq!(streamed_content(&body), "answer 1");
    assert!(body.contains("\"total_tokens\":9"), "{body}");

    let (plain, body) = send(proxy.ask(FRANCE)).await;
    assert_eq!(
        (plain.as_str(), content(&body).as_str()),
        ("HIT", "answer 1")
    );
    assert_eq!(proxy.upstream.calls(), 1);

    send(proxy.ask(GERMANY)).await;
    let (streamed, body) = send(proxy.ask_streaming(GERMANY)).await;
    assert_eq!(streamed, "HIT", "a plain response also serves a stream");
    assert_eq!(streamed_content(&body), "answer 2");
}

#[tokio::test]
async fn a_stream_in_tiny_pieces_arrives_and_is_stored_whole() {
    let proxy = Harness::new().await;
    let prompt = "please send it in pieces";
    let (first, body) = send(proxy.ask_streaming(prompt)).await;
    assert_eq!(
        (first.as_str(), &*streamed_content(&body)),
        ("MISS", PIECES)
    );
    let (streamed, body) = send(proxy.ask_streaming(prompt)).await;
    assert_eq!(
        (streamed.as_str(), &*streamed_content(&body)),
        ("HIT", PIECES)
    );
    let (plain, body) = send(proxy.ask(prompt)).await;
    assert_eq!((plain.as_str(), &*content(&body)), ("HIT", PIECES));
    assert_eq!(proxy.upstream.calls(), 1);
}

#[tokio::test]
async fn an_entry_without_usage_does_not_serve_callers_who_need_it() {
    let proxy = Harness::new().await;
    let no_usage = || {
        proxy.post(
            "/v1/chat/completions",
            &chat(FRANCE, json!({"stream": true})),
        )
    };
    assert_eq!(result(no_usage()).await, "MISS");
    assert_eq!(result(no_usage()).await, "HIT");
    assert_eq!(result(proxy.ask(FRANCE)).await, "MISS");
    assert_eq!(
        result(proxy.ask(FRANCE)).await,
        "HIT",
        "replaced by a full one"
    );
    assert_eq!(result(no_usage()).await, "HIT");
}

#[tokio::test]
async fn streams_that_do_not_complete_are_not_stored() {
    let proxy = Harness::with(|config| config.policy.max_entry_bytes = 2_000).await;
    for prompt in [
        "please send a broken stream",
        "please get cut off in the middle",
        "please write a long answer",
        "please fail this request",
    ] {
        for _ in 0..2 {
            assert_eq!(
                result(proxy.ask_streaming(prompt)).await,
                "MISS",
                "{prompt}"
            );
        }
    }
    let (_, body) = send(proxy.ask_streaming("please write a long answer")).await;
    assert_eq!(streamed_content(&body).len(), 5_000);
}

#[tokio::test]
async fn a_client_that_disconnects_stores_nothing() {
    let proxy = Harness::new().await;
    proxy.upstream.pause.store(300, Ordering::SeqCst);
    let mut response = proxy.ask_streaming(FRANCE).send().await.unwrap();
    let first = response.chunk().await.unwrap().unwrap();
    assert!(
        first.starts_with(b"data: "),
        "chunks arrive as they are sent"
    );
    drop(response);
    tokio::time::sleep(Duration::from_millis(600)).await;

    proxy.upstream.pause.store(0, Ordering::SeqCst);
    assert_eq!(result(proxy.ask_streaming(FRANCE)).await, "MISS");
}

#[tokio::test]
async fn completions_are_cached_apart_from_chat() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE)).await;
    let ask = |extra: Value| {
        let mut body = json!({"model": "m", "prompt": FRANCE});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        proxy.post("/v1/completions", &body)
    };
    let (first, original) = send(ask(json!({}))).await;
    assert_eq!(first, "MISS");
    assert_eq!(send(ask(json!({}))).await, ("HIT".into(), original));

    let (streamed, body) = send(ask(json!({"stream": true}))).await;
    assert_eq!(streamed, "HIT");
    assert!(body.contains("\"text\":\"answer 2\"") && body.ends_with("data: [DONE]\n\n"));

    let stream = json!({"stream": true, "max_tokens": 9});
    assert_eq!(result(ask(stream.clone())).await, "MISS");
    assert_eq!(result(ask(stream)).await, "HIT");
    assert_eq!(result(ask(json!({"prompt": ["a", "b"]}))).await, "BYPASS");
}

#[tokio::test]
async fn feedback_reaches_only_the_callers_own_entries() {
    let proxy = Harness::with(|config| config.admin_token = Some(Secret("token".into()))).await;
    send(proxy.ask(FRANCE)).await;
    let hit = proxy.ask(FRANCE).send().await.unwrap();
    let id = hit.headers()["x-veracache-entry-id"]
        .to_str()
        .unwrap()
        .to_owned();

    let report = |key: &str, token: &str, body: &Value| {
        let request = proxy
            .client
            .post(format!("{}/veracache/feedback", proxy.base));
        let request = request.bearer_auth(key).header("x-veracache-token", token);
        let request = request.json(body);
        async { request.send().await.unwrap().status().as_u16() }
    };
    let wrong = json!({"entry_id": id, "correct": false});
    assert_eq!(report("key-a", "token", &wrong).await, 204);
    assert_eq!(report("key-b", "token", &wrong).await, 404);
    assert_eq!(report("key-a", "nope", &wrong).await, 401);
    // The bearer token names the tenant here, so it cannot also be the admin.
    assert_eq!(report("token", "", &wrong).await, 401);

    let scored = json!({"entry_id": id, "correct": true, "score": 0.93});
    assert_eq!(report("key-a", "token", &scored).await, 204);
    for (body, status) in [
        (json!({"entry_id": "ff", "correct": true}), 404),
        (json!({"entry_id": "not an id", "correct": true}), 404),
        (json!({"entry_id": id}), 400),
        (json!({"entry_id": id, "correct": true, "score": 1.5}), 400),
        (json!({"entry_id": id, "correct": true, "extra": 1}), 400),
    ] {
        assert_eq!(report("key-a", "token", &body).await, status, "{body}");
    }
    assert_eq!(proxy.upstream.calls(), 1);
}

#[tokio::test]
async fn a_wrong_hit_tightens_its_entry_when_thresholds_are_adaptive() {
    let proxy = Harness::with(|config| {
        config.cache.adaptive = Some(Adaptive {
            target_error: 0.05,
            floor: 0.8,
        });
    });
    let proxy = proxy.await;
    send(proxy.ask(FRANCE)).await;
    let hit = proxy.ask(PARAPHRASE).send().await.unwrap();
    let header = |name: &str| hit.headers()[name].to_str().unwrap().to_owned();
    assert_eq!(header("x-veracache"), "HIT");
    let score: f32 = header("x-veracache-score").parse().unwrap();
    let id = header("x-veracache-entry-id");
    let report = json!({"entry_id": id, "correct": false, "score": score});
    let reported = proxy.post("/veracache/feedback", &report).send().await;
    assert_eq!(reported.unwrap().status(), 204);

    assert_eq!(result(proxy.ask(PARAPHRASE)).await, "MISS");
    assert_eq!(result(proxy.ask(FRANCE)).await, "HIT", "the same text");
}

#[tokio::test]
async fn equal_answers_to_near_misses_relax_an_entry() {
    // The upstream answers "constant" prompts the same way every time.
    for (word, last) in [("constant", "HIT"), ("official", "MISS")] {
        let proxy = Harness::with(|config| {
            config.admin_token = Some(Secret("token".into()));
            config.cache.threshold = 0.998;
            // Lenient, so that six equal answers are enough.
            config.cache.adaptive = Some(Adaptive {
                target_error: 0.5,
                floor: 0.9,
            });
        });
        let proxy = proxy.await;
        let stored = format!("what is the {word} capital of France?");
        let near = format!("could you please tell me what the {word} capital of France is");
        assert_eq!(result(proxy.ask(&stored)).await, "MISS");
        for round in 0..6 {
            let asked = proxy.ask(&near).header("x-veracache-tags", "near");
            assert_eq!(result(asked).await, "MISS", "{word} {round}");
            // Leaves only the first entry to match.
            let url = format!("{}/veracache/entries?tag=near", proxy.base);
            let delete = proxy
                .client
                .delete(url)
                .header("x-veracache-token", "token");
            assert_eq!(delete.send().await.unwrap().status(), 200);
        }
        assert_eq!(result(proxy.ask(&near)).await, last, "{word}");
    }
}

#[tokio::test]
async fn admin_endpoints_need_the_token() {
    let proxy = Harness::with(|config| config.admin_token = Some(Secret("token".into()))).await;
    for (method, path) in [
        ("GET", "/metrics"),
        ("GET", "/veracache/stats"),
        ("DELETE", "/veracache/entries?tag=t"),
    ] {
        let call = |token: Option<&str>| {
            let url = format!("{}{path}", proxy.base);
            let mut request = proxy.client.request(method.parse().unwrap(), url);
            if let Some(token) = token {
                request = request.bearer_auth(token);
            }
            async { request.send().await.unwrap().status().as_u16() }
        };
        assert_eq!(call(None).await, 401, "{path}");
        assert_eq!(call(Some("nope")).await, 401, "{path}");
        assert_eq!(call(Some("token")).await, 200, "{path}");
    }
    let health = proxy.client.get(format!("{}/healthz", proxy.base));
    assert_eq!(health.send().await.unwrap().status(), 200);
}

/// A web page can point its own name at 127.0.0.1 and then send requests here.
#[tokio::test]
async fn without_a_token_only_local_host_names_are_answered() {
    const PATHS: [(&str, &str); 5] = [
        ("DELETE", "/veracache/entries?older_than_secs=0"),
        ("GET", "/veracache/stats"),
        ("GET", "/metrics"),
        ("POST", "/v1/chat/completions"),
        ("GET", "/v1/models"),
    ];
    let status = |proxy: &Harness, (method, path): (&str, &str), host: &str| {
        let url = format!("{}{path}", proxy.base);
        let request = proxy.client.request(method.parse().unwrap(), url);
        let request = request.header("host", host).json(&chat(FRANCE, json!({})));
        async { request.send().await.unwrap().status().as_u16() }
    };

    let open = Harness::with(|config| config.tenant.mode = TenantMode::Single).await;
    send(open.ask(FRANCE)).await;
    let calls = open.upstream.calls();
    for host in [
        "evil.example",
        "evil.example:8080",
        "localhost.evil.example",
        "127.0.0.1.evil.example",
        "localhost@evil.example",
        "192.168.1.5:8080",
        "",
    ] {
        for path in PATHS {
            assert_eq!(status(&open, path, host).await, 403, "{host:?} {path:?}");
        }
    }
    assert_eq!(open.upstream.calls(), calls, "nothing went upstream");
    assert_eq!(result(open.ask(FRANCE)).await, "HIT", "nothing was deleted");
    let stats = ("GET", "/veracache/stats");
    for host in ["localhost", "LOCALHOST:8080", "127.0.0.1:1", "[::1]:8080"] {
        assert_eq!(status(&open, stats, host).await, 200, "{host}");
    }

    // With a token, a gateway on the same machine may pass on its own name.
    let token = |config: &mut Config| config.admin_token = Some(Secret("token".into()));
    let closed = Harness::with(token).await;
    assert_eq!(status(&closed, stats, "cache.example").await, 401);
    let chat = ("POST", "/v1/chat/completions");
    assert_eq!(status(&closed, chat, "cache.example").await, 200);
}

#[tokio::test]
async fn entries_are_deleted_by_tag_and_version() {
    let proxy = Harness::with(|config| config.policy.version = "v1".into()).await;
    let delete = |query: &str| {
        let url = format!("{}/veracache/entries{query}", proxy.base);
        let request = proxy.client.delete(url);
        async {
            let response = request.send().await.unwrap();
            let status = response.status().as_u16();
            let body: Value = response.json().await.unwrap();
            (status, body["deleted"].as_u64())
        }
    };
    send(proxy.ask(FRANCE).header("x-veracache-tags", "geo, eu")).await;
    send(proxy.ask(GERMANY).header("x-veracache-tags", "geo")).await;

    assert_eq!(delete("").await, (400, None));
    // A typo must not widen the match.
    assert_eq!(delete("?tags=eu&version=v1").await, (400, None));
    assert_eq!(delete("?older_than_secs=3600").await, (200, Some(0)));
    assert_eq!(delete("?tag=eu&version=v2").await, (200, Some(0)));
    assert_eq!(delete("?tag=eu").await, (200, Some(1)));
    assert_eq!(result(proxy.ask(GERMANY)).await, "HIT");
    assert_eq!(delete("?version=v1").await, (200, Some(1)));
    assert_eq!(result(proxy.ask(GERMANY)).await, "MISS");
}

#[tokio::test]
async fn metrics_count_every_result() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE)).await;
    send(proxy.ask(FRANCE)).await;
    send(proxy.ask(PARAPHRASE)).await;
    send(proxy.ask(GERMANY)).await;
    send(proxy.ask("भारत की राजधानी क्या है?")).await;
    send(proxy.ask(FRANCE).header("x-veracache-mode", "off")).await;

    let get = |path: &str| proxy.client.get(format!("{}{path}", proxy.base)).send();
    let stats: Value = get("/veracache/stats").await.unwrap().json().await.unwrap();
    assert_eq!(
        stats,
        json!({
            "exact_hits": 1, "semantic_hits": 1, "misses": 3, "bypasses": 1, "hit_rate": 0.4,
            "guard_rejects": {"entity": 1}, "language_refusals": 1, "errors": 0,
        })
    );

    let text = get("/metrics").await.unwrap().text().await.unwrap();
    for line in [
        "veracache_requests_total{result=\"hit\",kind=\"exact\"} 1",
        "veracache_requests_total{result=\"hit\",kind=\"semantic\"} 1",
        "veracache_requests_total{result=\"miss\",kind=\"\"} 3",
        "veracache_requests_total{result=\"bypass\",kind=\"\"} 1",
        "veracache_guard_rejects_total{guard=\"entity\"} 1",
        "veracache_language_refusals_total 1",
        "veracache_errors_total 0",
        "veracache_lookup_seconds_count 5",
        "veracache_embed_seconds_count 4",
    ] {
        assert!(text.lines().any(|found| found == line), "{line}\n{text}");
    }
    assert!(text.contains("veracache_store_seconds_bucket"));
}

/// Runs one proxy per question, all with the same SQLite file, and returns
/// each result and the file's final content.
fn across_restarts(name: &str, store_prompt_text: bool, prompts: &[&str]) -> (Vec<String>, String) {
    let file = format!("veracache-{}-{name}.db", std::process::id());
    let path = std::env::temp_dir().join(file);
    let mut results = Vec::new();
    for prompt in prompts {
        // Dropping the runtime stops the proxy, as a restart would.
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let proxy = Harness::with(|config| {
                config.cache.store_prompt_text = store_prompt_text;
                config.cache.store = StoreSettings::Sqlite {
                    path: path.clone(),
                    max_entries: 10,
                };
            });
            results.push(result(proxy.await.ask(prompt)).await);
        });
    }
    let mut content = Vec::new();
    for suffix in ["", "-wal", "-shm"] {
        let file = format!("{}{suffix}", path.display());
        content.extend(std::fs::read(&file).unwrap_or_default());
        let _ = std::fs::remove_file(file);
    }
    (results, String::from_utf8_lossy(&content).into_owned())
}

#[test]
fn a_sqlite_cache_survives_restarts() {
    let (results, content) = across_restarts("text", true, &[FRANCE, FRANCE, PARAPHRASE, GERMANY]);
    assert_eq!(results, ["MISS", "HIT", "HIT", "MISS"]);
    assert!(content.contains(FRANCE));
}

#[test]
fn no_text_mode_writes_no_prompt_and_only_matches_exactly() {
    let (results, content) = across_restarts("no-text", false, &[FRANCE, FRANCE, PARAPHRASE]);
    assert_eq!(results, ["MISS", "HIT", "MISS"]);
    assert!(content.contains("answer 1"), "the file is readable");
    assert!(!content.to_lowercase().contains("france"));
}

/// Sends a request that has to finish well within a second.
async fn send_quickly(request: RequestBuilder) -> (String, String) {
    let limit = Duration::from_secs(1);
    let sent = tokio::time::timeout(limit, send(request)).await;
    sent.expect("the caller is not kept waiting")
}

#[tokio::test]
async fn a_broken_model_costs_misses_but_no_answers() {
    for state in [State::Fails, State::Hangs] {
        let proxy = Harness::with(|config| config.policy.lookup_timeout_ms = 100).await;
        assert_eq!(result(proxy.ask(FRANCE)).await, "MISS");

        proxy.embedder.set(state);
        let same_text = send_quickly(proxy.ask(FRANCE)).await.0;
        assert_eq!(same_text, "HIT", "{state:?}: the same text needs no model");
        let (plain, body) = send_quickly(proxy.ask(PARAPHRASE)).await;
        assert_eq!(
            (plain.as_str(), content(&body).as_str()),
            ("MISS", "answer 2"),
            "{state:?}"
        );
        let (streamed, body) = send_quickly(proxy.ask_streaming(PARAPHRASE)).await;
        assert_eq!(
            (streamed.as_str(), streamed_content(&body).as_str()),
            ("MISS", "answer 3"),
            "{state:?}"
        );

        proxy.embedder.set(State::Works);
        assert_eq!(result(proxy.ask(PARAPHRASE)).await, "HIT", "{state:?}");
    }
}

// An answer whose lookup timed out still needs the model to be stored.
#[tokio::test]
async fn a_burst_does_not_hold_up_the_callers_after_it() {
    let proxy = Harness::with(|config| config.policy.lookup_timeout_ms = 500).await;
    assert_eq!(result(proxy.ask(FRANCE)).await, "MISS");

    proxy.embedder.set(State::Slow);
    let questions = (0..100).map(|n| format!("what is the answer to question number {n}?"));
    let burst = questions.map(|question| result(proxy.ask(&question)));
    let results = futures_util::future::join_all(burst).await;
    assert!(results.iter().all(|result| result == "MISS"));

    assert_eq!(result(proxy.ask(PARAPHRASE)).await, "HIT");
}

#[tokio::test]
async fn a_broken_store_costs_misses_but_no_answers() {
    for state in [State::Fails, State::Hangs] {
        let proxy = Harness::with(|config| config.policy.lookup_timeout_ms = 100).await;
        assert_eq!(result(proxy.ask(FRANCE)).await, "MISS");

        proxy.store.set(state);
        for number in 2..5 {
            let (plain, body) = send_quickly(proxy.ask(FRANCE)).await;
            let answer = format!("answer {number}");
            assert_eq!(
                (plain, content(&body)),
                ("MISS".into(), answer),
                "{state:?}"
            );
        }
        let (streamed, body) = send_quickly(proxy.ask_streaming(FRANCE)).await;
        assert_eq!(
            (streamed.as_str(), streamed_content(&body).as_str()),
            ("MISS", "answer 5"),
            "{state:?}"
        );
        let stats = proxy.client.get(format!("{}/veracache/stats", proxy.base));
        let stats: Value = stats.send().await.unwrap().json().await.unwrap();
        assert!(stats["errors"].as_u64() >= Some(4), "{state:?}: {stats}");

        proxy.store.set(State::Works);
        let (repaired, body) = send(proxy.ask(FRANCE)).await;
        assert_eq!(
            (repaired.as_str(), content(&body).as_str()),
            ("HIT", "answer 1"),
            "{state:?}"
        );
    }
}

#[tokio::test]
async fn deleting_and_reporting_say_that_the_store_failed() {
    let proxy = Harness::new().await;
    send(proxy.ask(FRANCE)).await;
    let hit = proxy.ask(FRANCE).send().await.unwrap();
    let id = hit.headers()["x-veracache-entry-id"].to_str().unwrap();
    proxy.store.set(State::Fails);

    let url = format!("{}/veracache/entries?version=v1", proxy.base);
    let deleted = proxy.client.delete(url).send().await.unwrap();
    assert_eq!(deleted.status(), 503);
    let report = json!({"entry_id": id, "correct": false});
    let reported = proxy.post("/veracache/feedback", &report).send().await;
    assert_eq!(reported.unwrap().status(), 503);
}

#[tokio::test]
async fn stored_answers_are_served_while_the_upstream_is_down() {
    let proxy = Harness::with(|config| config.upstream.idle_timeout_secs = 1).await;
    send(proxy.ask(FRANCE)).await;
    proxy.upstream.health.set(State::Hangs);

    assert_eq!(send_quickly(proxy.ask(FRANCE)).await.0, "HIT");
    assert_eq!(send_quickly(proxy.ask(PARAPHRASE)).await.0, "HIT");
    let failed = proxy.ask(GERMANY).send().await.unwrap();
    assert_eq!(failed.status(), 502);
    let failed: Value = failed.json().await.unwrap();
    assert_eq!(failed["error"]["message"], "the upstream request failed");

    proxy.upstream.health.set(State::Works);
    assert_eq!(result(proxy.ask(GERMANY)).await, "MISS", "not stored");
    assert_eq!(result(proxy.ask(GERMANY)).await, "HIT");
}

#[tokio::test]
async fn an_answer_that_breaks_off_is_an_error_and_is_not_stored() {
    let proxy = Harness::new().await;
    for _ in 0..2 {
        let request = proxy.ask("write a text that breaks off");
        let response = request.send().await.unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["x-veracache"], "MISS");
        assert!(response.text().await.is_err(), "the caller can tell");
    }
    assert_eq!(proxy.upstream.calls(), 2);
}

#[tokio::test]
async fn a_request_that_is_too_large_is_refused() {
    let proxy = Harness::new().await;
    let request = proxy.ask(&"x".repeat(65 << 20));
    // The proxy may answer before it has read everything.
    if let Ok(response) = request.send().await {
        assert_eq!(response.status(), 413);
    }
    assert_eq!(proxy.upstream.calls(), 0);
    assert_eq!(result(proxy.ask(FRANCE)).await, "MISS", "it still works");
}

/// Many clients, several keys, and both wordings of every question at once.
/// The fake model finds all of them alike, so only the namespace and the guards
/// keep the answers apart.
async fn storm(change: impl FnOnce(&mut Config)) {
    const COUNTRIES: [&str; 12] = [
        "France", "Germany", "Spain", "Italy", "Norway", "Sweden", "Poland", "Greece", "Japan",
        "Kenya", "Peru", "Chile",
    ];
    const WORKERS: usize = 32;
    const ROUNDS: usize = 40;
    let proxy = Arc::new(Harness::with(change).await);

    // Asks one question and checks that its answer was made for the same key
    // and the same country.
    let ask = async |proxy: &Harness, key: usize, country: &str, form: usize| {
        let key = format!("key-{key}");
        let prompt = match form % 2 {
            0 => format!("what is the capital of {country}?"),
            _ => format!("tell me the capital of {country}"),
        };
        let stream = form % 4 > 1;
        let extra = json!({"stream": stream, "stream_options": {"include_usage": true}});
        let extra = if stream { extra } else { json!({}) };
        let request = proxy.post_as(&key, "/v1/chat/completions", &chat(&prompt, extra));
        let (result, body) = send(request).await;
        let answer = match stream {
            true => streamed_content(&body),
            false => content(&body),
        };
        let number: usize = answer.strip_prefix("answer ").unwrap().parse().unwrap();
        let made_for = proxy.upstream.seen.lock().unwrap()[number - 1].clone();
        let bearer = format!("Bearer {key}");
        assert_eq!(made_for.headers["authorization"], bearer, "{prompt}");
        let body = String::from_utf8_lossy(&made_for.body).into_owned();
        assert!(body.contains(country), "{prompt} got the answer to {body}");
        result
    };

    let workers = (0..WORKERS).map(|worker| {
        let proxy = proxy.clone();
        tokio::spawn(async move {
            let mut hits = 0;
            for round in 0..ROUNDS {
                // Every key asks about every country, in every form.
                let number = worker * 31 + round * 17;
                let country = COUNTRIES[number % COUNTRIES.len()];
                let result = ask(&proxy, round % 3, country, number / 5).await;
                hits += usize::from(result == "HIT");
            }
            hits
        })
    });
    let mut hits = 0;
    for worker in workers.collect::<Vec<_>>() {
        hits += worker.await.unwrap();
    }

    let total = WORKERS * ROUNDS;
    assert_eq!(proxy.upstream.calls(), total - hits, "one call per miss");
    let stats = proxy.client.get(format!("{}/veracache/stats", proxy.base));
    let stats: Value = stats.send().await.unwrap().json().await.unwrap();
    let count = |name: &str| stats[name].as_u64().unwrap() as usize;
    assert_eq!(count("exact_hits") + count("semantic_hits"), hits);
    assert_eq!(count("misses"), total - hits);
    assert_eq!((count("errors"), count("bypasses")), (0, 0));
    for (number, country) in COUNTRIES.iter().enumerate() {
        ask(&proxy, number % 3, country, 0).await;
        assert_eq!(ask(&proxy, number % 3, country, 0).await, "HIT");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn many_callers_at_once_get_their_own_answers() {
    storm(|_| {}).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn many_callers_at_once_share_one_sqlite_file() {
    let path = std::env::temp_dir().join(format!("veracache-{}-storm.db", std::process::id()));
    let store = StoreSettings::Sqlite {
        path: path.clone(),
        max_entries: 1_000,
    };
    storm(|config| config.cache.store = store).await;
    for suffix in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{suffix}", path.display()));
    }
}
