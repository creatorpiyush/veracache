//! HTTP handlers: cached endpoints, passthrough, feedback, and admin.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use axum::body::{Body, Bytes, to_bytes};
use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{Query, Request, State};
use axum::http::header::{
    ACCEPT_ENCODING, AUTHORIZATION, CACHE_CONTROL, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE,
    EXPECT, HOST, TRANSFER_ENCODING,
};
use axum::http::request::Parts;
use axum::http::uri::Authority;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, delete, get, post};
use axum::{Json, Router};
use futures_util::stream;
use reqwest::Url;
use reqwest::redirect;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use veracache::{
    Cache, CacheRequest, DeleteFilter, Embedder, EntryId, Error, Feedback, Hit, LookupOptions,
    Result, SetOptions, VectorStore,
};

use crate::config::{Config, TenantMode, TenantSource};
use crate::metrics::{Metrics, Served, Timed};
use crate::openai::{self, Endpoint, Parsed};

const RESULT: HeaderName = HeaderName::from_static("x-veracache");
const SCORE: HeaderName = HeaderName::from_static("x-veracache-score");
const ENTRY_ID: HeaderName = HeaderName::from_static("x-veracache-entry-id");
const TENANT: &str = "x-veracache-tenant";
const TOKEN: &str = "x-veracache-token";
/// Marks headers meant for the proxy. None are sent upstream.
const OWN_PREFIX: &str = "x-veracache";
/// Headers that can identify a caller to an OpenAI-compatible API.
const CREDENTIALS: [&str; 4] = ["authorization", "api-key", "x-api-key", "x-goog-api-key"];
/// Headers that further separate callers but do not identify one alone. A
/// cookie may be the same for everyone.
const SCOPES: [&str; 3] = ["openai-organization", "openai-project", "cookie"];

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_REQUEST_BYTES: usize = 64 << 20;
/// How long a finished response waits for its entry to be stored, so that a
/// caller who repeats a request right away finds it. A slower store carries on
/// in the background.
const STORE_GRACE: Duration = Duration::from_millis(20);

/// How many answers may be stored at once whose lookup timed out. Storing them
/// needs the same model that was too slow, so a burst of them would hold up the
/// next lookups. The others are not stored.
const LATE_STORES: usize = 8;

/// The proxy's state.
pub struct App {
    config: Config,
    cache: Cache,
    client: reqwest::Client,
    metrics: Arc<Metrics>,
    late_stores: Semaphore,
    /// Replaces `/v1` in a request path.
    api_root: String,
    /// Scheme and host for every other path.
    origin: String,
}

impl App {
    /// Creates the proxy from its config, an embedder, and a store.
    pub fn new(
        config: Config,
        embedder: Arc<dyn Embedder>,
        store: Arc<dyn VectorStore>,
    ) -> Result<Self> {
        let invalid = |error: &dyn std::fmt::Display| Error::Config(error.to_string());
        config.validate().map_err(|e| invalid(&e))?;
        let base = Url::parse(&config.upstream.base_url).map_err(|e| invalid(&e))?;
        let client = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(Duration::from_secs(config.upstream.idle_timeout_secs))
            // A redirect is the caller's to follow, not ours.
            .redirect(redirect::Policy::none())
            .build()
            .map_err(|e| invalid(&e))?;
        let metrics = Arc::new(Metrics::default());
        let cache = config.cache.compose(
            Arc::new(Timed {
                metrics: metrics.clone(),
                inner: embedder,
            }),
            Arc::new(Timed {
                metrics: metrics.clone(),
                inner: store,
            }),
        )?;
        Ok(Self {
            api_root: base.as_str().trim_end_matches('/').to_owned(),
            origin: base.origin().ascii_serialization(),
            config,
            cache,
            client,
            metrics,
            late_stores: Semaphore::new(LATE_STORES),
        })
    }

    /// Deletes expired entries. Call it now and then to reclaim space.
    pub async fn purge_expired(&self) -> Result<u64> {
        self.cache.purge_expired().await
    }

    /// The caller's tenant. `None` means it cannot be told, so nothing may be
    /// cached for this caller.
    fn tenant(&self, headers: &HeaderMap) -> Option<String> {
        match (self.config.tenant.mode, self.config.tenant.source) {
            (TenantMode::Single, _) => Some("single".into()),
            (TenantMode::Shared, TenantSource::ApiKey) => {
                credentials_hash(headers, &self.config.tenant.extra_headers)
            }
            (TenantMode::Shared, TenantSource::Header) => {
                // Two values mean a gateway added its own next to a client's.
                let mut values = headers.get_all(TENANT).iter();
                let (value, None) = (values.next()?.to_str().ok()?.trim(), values.next()) else {
                    return None;
                };
                (!value.is_empty()).then(|| format!("header:{value}"))
            }
            (TenantMode::Shared, TenantSource::None) => None,
        }
    }

    /// Whether a request may use the admin endpoints. Without a token they are
    /// open, which startup allows only on a loopback address.
    fn is_admin(&self, headers: &HeaderMap, accept_bearer: bool) -> bool {
        let Some(token) = &self.config.admin_token else {
            return true;
        };
        let bearer = headers
            .get(AUTHORIZATION)
            .filter(|_| accept_bearer)
            .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
        let given = headers.get(TOKEN).map(HeaderValue::as_bytes).or(bearer);
        // Comparing hashes takes the same time whatever the token is.
        given.is_some_and(|given| blake3::hash(given) == blake3::hash(token.0.as_bytes()))
    }

    fn upstream_url(&self, path_and_query: &str) -> String {
        match path_and_query.strip_prefix("/v1") {
            Some(rest) if rest.starts_with(['/', '?']) || rest.is_empty() => {
                format!("{}{rest}", self.api_root)
            }
            _ => format!("{}{path_and_query}", self.origin),
        }
    }

    async fn forward(
        &self,
        parts: &Parts,
        mut headers: HeaderMap,
        body: reqwest::Body,
    ) -> reqwest::Result<reqwest::Response> {
        remove_hop_by_hop(&mut headers);
        headers.remove(HOST);
        headers.remove(EXPECT);
        let own: Vec<_> = headers
            .keys()
            .filter(|name| name.as_str().starts_with(OWN_PREFIX))
            .cloned()
            .collect();
        for name in own {
            headers.remove(name);
        }
        for name in CREDENTIALS {
            if let Some(value) = headers.get_mut(name) {
                value.set_sensitive(true);
            }
        }
        let target = parts.uri.path_and_query().map_or("/", |p| p.as_str());
        self.client
            .request(parts.method.clone(), self.upstream_url(target))
            .headers(headers)
            .body(body)
            .send()
            .await
    }
}

/// Hashes every credential the caller sent, and what it acts for. All of them
/// count, because a client may send a placeholder in one header and its real
/// key in another. `None` if the caller sent no credential.
fn credentials_hash(headers: &HeaderMap, extra: &[String]) -> Option<String> {
    let mut hasher = blake3::Hasher::new_derive_key("veracache tenant from caller credentials v1");
    let mut found = false;
    let extra: Vec<_> = extra.iter().map(|name| name.to_ascii_lowercase()).collect();
    let credentials = CREDENTIALS
        .into_iter()
        .chain(extra.iter().map(String::as_str));
    let names = credentials.map(|name| (name, true));
    for (name, is_credential) in names.chain(SCOPES.map(|name| (name, false))) {
        for value in headers.get_all(name) {
            let value = value.as_bytes().trim_ascii();
            if value.is_empty() || value.eq_ignore_ascii_case(b"bearer") {
                continue;
            }
            found |= is_credential;
            for part in [name.as_bytes(), value] {
                hasher.update(&(part.len() as u64).to_le_bytes());
                hasher.update(part);
            }
        }
    }
    found.then(|| format!("key:{}", hasher.finalize().to_hex()))
}

/// Removes headers that describe one connection, not the message.
fn remove_hop_by_hop(headers: &mut HeaderMap) {
    let listed: Vec<HeaderName> = headers
        .get_all(CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| name.trim().parse().ok())
        .collect();
    for name in listed {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }
}

/// What a caller asked for in `x-veracache-*` headers.
#[derive(Debug, Default, PartialEq)]
struct Controls {
    off: bool,
    lookup: LookupOptions,
    ttl: Option<Duration>,
    tags: Vec<String>,
}

impl Controls {
    /// A bad value is an error, because ignoring one could serve a caller a
    /// looser match than they asked for.
    fn read(headers: &HeaderMap) -> std::result::Result<Self, &'static str> {
        let mut controls = Self::default();
        let get = |name: &str| {
            headers
                .get(name)
                .map(|value| value.to_str().unwrap_or("\u{0}"))
        };
        match get("x-veracache-mode") {
            None | Some("semantic") => {}
            Some("exact") => controls.lookup.exact_only = true,
            Some("off") => controls.off = true,
            Some(_) => return Err("x-veracache-mode must be off, exact, or semantic"),
        }
        if let Some(value) = get("x-veracache-threshold") {
            let threshold = value.parse().ok().filter(|t| (0.0..=1.0).contains(t));
            controls.lookup.min_threshold =
                Some(threshold.ok_or("x-veracache-threshold must be between 0 and 1")?);
        }
        if let Some(value) = get("x-veracache-ttl") {
            let seconds = value
                .parse()
                .map_err(|_| "x-veracache-ttl must be whole seconds")?;
            controls.ttl = Some(Duration::from_secs(seconds));
        }
        if let Some(value) = get("x-veracache-tags") {
            let tags = value
                .split(',')
                .map(str::trim)
                .filter(|tag| !tag.is_empty());
            controls.tags = tags.map(str::to_owned).collect();
        }
        Ok(controls)
    }
}

/// Why a lookup gave no answer.
#[derive(Default)]
struct Miss {
    near_misses: Vec<Hit>,
    timed_out: bool,
}

/// Everything needed to store the response to a miss later.
struct Pending {
    app: Arc<App>,
    tenant: String,
    request: Parsed,
    options: SetOptions,
    miss: Miss,
}

impl Pending {
    fn cache_request(&self) -> CacheRequest<'_> {
        cache_request(&self.app.config, &self.tenant, &self.request)
    }

    /// Reports whether each near miss would have given this answer. Another
    /// wording counts as wrong, because nothing here can tell that it is not.
    async fn learn(&self, response: &Value) {
        for near in &self.miss.near_misses {
            let stored = &near.entry.response;
            let feedback = Feedback {
                correct: openai::same_answer(self.request.endpoint, stored, response),
                score: near.score,
            };
            let done = self
                .app
                .cache
                .feedback(&self.tenant, near.entry.id, feedback);
            if let Err(error) = done.await {
                tracing::warn!(%error, "could not record a near miss");
            }
        }
    }

    /// Stores a complete response body, if it may be cached.
    async fn store(self, body: Vec<u8>, streamed: bool) {
        let task = tokio::spawn(async move {
            let endpoint = self.request.endpoint;
            let response = if streamed {
                openai::assemble(endpoint, &body)
            } else {
                serde_json::from_slice(&body).ok()
            };
            let Some(response) = response else {
                tracing::debug!("not stored: the response could not be read");
                return;
            };
            let policy = &self.app.config.policy;
            let Some(meta) = openai::storable(endpoint, &response, policy) else {
                tracing::debug!("not stored: not a complete answer");
                return;
            };
            // Held until the answer is stored.
            let slot = self
                .miss
                .timed_out
                .then(|| self.app.late_stores.try_acquire());
            if let Some(Err(_)) = slot {
                tracing::debug!("not stored: too many lookups timed out");
                return;
            }
            self.learn(&response).await;
            let body = if streamed {
                response.to_string().into_bytes()
            } else {
                body
            };
            let request = self.cache_request();
            let options = self.options.clone();
            self.app.cache.set(&request, body, meta, options).await;
        });
        let _ = tokio::time::timeout(STORE_GRACE, task).await;
    }
}

fn cache_request<'a>(config: &'a Config, tenant: &'a str, request: &'a Parsed) -> CacheRequest<'a> {
    CacheRequest {
        tenant,
        model: &request.model,
        messages: &request.messages,
        tools: &request.tools,
        response_format: &request.isolation,
        version_tag: &config.policy.version,
        // Routes are named in the operator's config. The model is also part of
        // the namespace, so naming another model reaches only that model's
        // entries.
        route: &request.model,
    }
}

/// Builds the router.
pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat).fallback(pass_through))
        .route("/v1/completions", post(completions).fallback(pass_through))
        .route("/healthz", get(|| async { "ok" }))
        .route("/metrics", get(metrics))
        .route("/veracache/stats", get(stats))
        .route("/veracache/entries", delete(delete_entries))
        .route("/veracache/feedback", post(feedback))
        .route(
            "/veracache/{*rest}",
            any(|| async { error(StatusCode::NOT_FOUND, "no such veracache endpoint") }),
        )
        .fallback(pass_through)
        .layer(middleware::from_fn_with_state(app.clone(), check_host))
        .with_state(app)
}

/// Without a token the proxy answers only requests for a local name. A web page
/// can make its own name resolve to 127.0.0.1, and the browser then lets it send
/// any request here. It still sends the page's name as the host.
async fn check_host(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    if app.config.admin_token.is_none() && !is_for_local_host(&request) {
        let message = "without an admin_token, the proxy only answers requests whose host is \
                       localhost or a loopback address";
        return error(StatusCode::FORBIDDEN, message);
    }
    next.run(request).await
}

/// Whether every host that a request names is local, and it names one.
fn is_for_local_host(request: &Request) -> bool {
    let headers = request.headers().get_all(HOST).iter();
    let headers = headers.map(|value| value.as_bytes().try_into().ok());
    // HTTP/2, and requests written for a proxy, name the host in the URI.
    let mut hosts = headers
        .chain(request.uri().authority().cloned().map(Some))
        .peekable();
    hosts.peek().is_some()
        && hosts.all(|host: Option<Authority>| {
            host.is_some_and(|host| {
                let name = host.host().trim_matches(['[', ']']);
                let ip = name.parse::<IpAddr>();
                name.eq_ignore_ascii_case("localhost") || ip.is_ok_and(|ip| ip.is_loopback())
            })
        })
}

fn error(status: StatusCode, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": "veracache_error"}});
    (status, Json(body)).into_response()
}

async fn chat(State(app): State<Arc<App>>, request: Request) -> Response {
    complete(app, Endpoint::Chat, request).await
}

async fn completions(State(app): State<Arc<App>>, request: Request) -> Response {
    complete(app, Endpoint::Completions, request).await
}

async fn complete(app: Arc<App>, endpoint: Endpoint, request: Request) -> Response {
    let started = Instant::now();
    let (parts, body) = request.into_parts();
    let Ok(body) = to_bytes(body, MAX_REQUEST_BYTES).await else {
        let message = "the request body is too large or could not be read";
        return error(StatusCode::PAYLOAD_TOO_LARGE, message);
    };
    let controls = match Controls::read(&parts.headers) {
        Ok(controls) => controls,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };

    let mut response = match app.plan(&parts, &controls, endpoint, &body) {
        Err(reason) => {
            tracing::debug!(reason, "not cacheable");
            app.metrics.served(Served::Bypass);
            relay(&app, &parts, body, None).await
        }
        Ok((tenant, request)) => match app.lookup(&tenant, &request, &controls).await {
            Ok(hit) => hit,
            Err(miss) => {
                app.metrics.served(Served::Miss);
                let policy = &app.config.policy;
                let longest = Duration::from_secs(policy.ttl_secs);
                let ttl = controls.ttl.map_or(longest, |ttl| ttl.min(longest));
                let version = Some(policy.version.clone()).filter(|v| !v.is_empty());
                let pending = Pending {
                    app: app.clone(),
                    tenant,
                    request,
                    options: SetOptions {
                        ttl: Some(ttl),
                        tags: controls.tags,
                        version,
                    },
                    miss,
                };
                // A zero TTL asks not to store.
                let pending = (!ttl.is_zero()).then_some(pending);
                let mut response = relay(&app, &parts, body, pending).await;
                let miss = HeaderValue::from_static("MISS");
                response.headers_mut().insert(RESULT, miss);
                response
            }
        },
    };
    let headers = response.headers_mut();
    let result = headers
        .entry(RESULT)
        .or_insert(HeaderValue::from_static("BYPASS"))
        .to_str()
        .unwrap_or_default()
        .to_owned();
    tracing::info!(
        endpoint = endpoint.name(),
        result,
        status = response.status().as_u16(),
        millis = started.elapsed().as_millis(),
        "request",
    );
    response
}

impl App {
    /// Decides whether a request may use the cache. `Err` says why not.
    fn plan(
        &self,
        parts: &Parts,
        controls: &Controls,
        endpoint: Endpoint,
        body: &[u8],
    ) -> std::result::Result<(String, Parsed), &'static str> {
        if controls.off {
            return Err("x-veracache-mode is off");
        }
        let mut request = openai::parse(endpoint, body, &self.config.policy)?;
        // Upstream sees the query, so it may change the answer.
        request.isolation["query"] = parts.uri.query().into();
        let tenant = self.tenant(&parts.headers).ok_or("the tenant is unknown")?;
        let key = cache_request(&self.config, &tenant, &request);
        if self.cache.entry_id(&key).is_none() {
            return Err("the conversation has earlier turns");
        }
        Ok((tenant, request))
    }

    /// Answers from the cache.
    async fn lookup(
        &self,
        tenant: &str,
        request: &Parsed,
        controls: &Controls,
    ) -> std::result::Result<Response, Miss> {
        let started = Instant::now();
        let key = cache_request(&self.config, tenant, request);
        let decide = self.cache.decide_with(&key, controls.lookup);
        let limit = Duration::from_millis(self.config.policy.lookup_timeout_ms);
        let Ok(lookup) = tokio::time::timeout(limit, decide).await else {
            tracing::warn!("lookup timed out, served as a miss");
            self.metrics.timed_out();
            return Err(Miss {
                timed_out: true,
                ..Miss::default()
            });
        };
        self.metrics.looked_up(&lookup.decision, started.elapsed());
        if let veracache::Outcome::Failed(error) = &lookup.decision.outcome {
            tracing::warn!(error, "lookup failed, served as a miss");
        }
        let hit = lookup.hit.ok_or(Miss {
            near_misses: lookup.near_misses,
            timed_out: false,
        })?;
        let response = serve_hit(request, &hit).ok_or_else(Miss::default)?;
        self.metrics.served(if hit.exact {
            Served::ExactHit
        } else {
            Served::SemanticHit
        });
        Ok(response)
    }
}

/// Answers from an entry. `None` if the entry cannot answer in the form this
/// caller expects, such as one stored from a stream that had no token usage.
fn serve_hit(request: &Parsed, hit: &Hit) -> Option<Response> {
    let entry = &hit.entry;
    let stored: Value = serde_json::from_slice(&entry.response).ok()?;
    if request.needs_usage && stored["usage"].is_null() {
        return None;
    }
    let mut response = if request.stream {
        let stream = openai::replay(request.endpoint, &stored, request.needs_usage)?;
        let mut response = Response::new(Body::from(stream));
        let headers = response.headers_mut();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        response
    } else {
        let mut response = Response::new(Body::from(entry.response.clone()));
        let json = HeaderValue::from_static("application/json");
        response.headers_mut().insert(CONTENT_TYPE, json);
        response
    };
    let headers = response.headers_mut();
    headers.insert(RESULT, HeaderValue::from_static("HIT"));
    headers.insert(SCORE, format!("{:.4}", hit.score).parse().ok()?);
    headers.insert(ENTRY_ID, entry.id.to_string().parse().ok()?);
    Some(response)
}

/// Sends a buffered request upstream and streams the response back, storing a
/// copy if `pending` is given.
async fn relay(app: &Arc<App>, parts: &Parts, body: Bytes, pending: Option<Pending>) -> Response {
    let mut headers = parts.headers.clone();
    if pending.is_some() {
        // The copy has to be readable.
        headers.remove(ACCEPT_ENCODING);
    }
    let upstream = match app.forward(parts, headers, body.into()).await {
        Ok(upstream) => upstream,
        Err(error) => return bad_gateway(error),
    };
    let head = response_head(&upstream);
    let body = match pending.filter(|_| upstream.status() == StatusCode::OK) {
        Some(pending) => tee(upstream, pending),
        None => Body::from_stream(upstream.bytes_stream()),
    };
    with_head(head, body)
}

fn bad_gateway(error: reqwest::Error) -> Response {
    // The URL may hold a key in its query.
    tracing::warn!(error = %error.without_url(), "upstream request failed");
    self::error(StatusCode::BAD_GATEWAY, "the upstream request failed")
}

fn response_head(upstream: &reqwest::Response) -> (StatusCode, HeaderMap) {
    let mut headers = upstream.headers().clone();
    remove_hop_by_hop(&mut headers);
    headers.remove(RESULT);
    (upstream.status(), headers)
}

fn with_head((status, headers): (StatusCode, HeaderMap), body: Body) -> Response {
    let mut response = Response::new(body);
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

/// Streams a response to the client while keeping a copy, and stores the copy
/// only once the response is complete: at `[DONE]` for a stream, or at the end
/// of the body otherwise. If either side stops early, nothing is stored.
fn tee(mut upstream: reqwest::Response, pending: Pending) -> Body {
    let streamed = upstream
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("text/event-stream"));
    let limit = pending.app.config.policy.max_entry_bytes;
    let (sender, receiver) = mpsc::channel::<reqwest::Result<Bytes>>(16);
    tokio::spawn(async move {
        let mut copy = Some((Vec::new(), pending));
        // The last chunk of a JSON body is held until the copy is stored.
        let mut held = None;
        loop {
            let chunk = tokio::select! {
                // Dropping the upstream response stops it generating.
                () = sender.closed() => return,
                chunk = upstream.chunk() => chunk,
            };
            let chunk = match chunk {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(error) => {
                    let _ = sender.send(Err(error)).await;
                    return;
                }
            };
            copy = copy.filter(|(copy, _)| copy.len() + chunk.len() <= limit);
            if let Some((copy, _)) = &mut copy {
                copy.extend_from_slice(&chunk);
            }
            let ready = if streamed {
                if let Some((copy, pending)) = copy.take_if(|(copy, _)| openai::is_done(copy)) {
                    pending.store(copy, true).await;
                }
                Some(chunk)
            } else {
                held.replace(chunk)
            };
            if let Some(ready) = ready
                && sender.send(Ok(ready)).await.is_err()
            {
                return;
            }
        }
        if let Some((copy, pending)) = copy.filter(|_| !streamed) {
            pending.store(copy, false).await;
        }
        if let Some(last) = held {
            let _ = sender.send(Ok(last)).await;
        }
    });
    Body::from_stream(stream::unfold(receiver, |mut receiver| async move {
        receiver.recv().await.map(|chunk| (chunk, receiver))
    }))
}

/// Forwards any other request unchanged, streaming both ways.
async fn pass_through(State(app): State<Arc<App>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let headers = parts.headers.clone();
    let has_body = headers.contains_key(CONTENT_LENGTH) || headers.contains_key(TRANSFER_ENCODING);
    let body = if has_body {
        reqwest::Body::wrap_stream(body.into_data_stream())
    } else {
        reqwest::Body::from("")
    };
    match app.forward(&parts, headers, body).await {
        Ok(upstream) => {
            let head = response_head(&upstream);
            with_head(head, Body::from_stream(upstream.bytes_stream()))
        }
        Err(error) => bad_gateway(error),
    }
}

fn unauthorized() -> Response {
    let message = "a valid x-veracache-token header is required";
    error(StatusCode::UNAUTHORIZED, message)
}

async fn metrics(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if !app.is_admin(&headers, true) {
        return unauthorized();
    }
    let text = app
        .metrics
        .prometheus(app.cache.error_count(), app.cache.language_refusals());
    ([(CONTENT_TYPE, "text/plain; version=0.0.4")], text).into_response()
}

async fn stats(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if !app.is_admin(&headers, true) {
        return unauthorized();
    }
    let (errors, refusals) = (app.cache.error_count(), app.cache.language_refusals());
    Json(app.metrics.json(errors, refusals)).into_response()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteQuery {
    tag: Option<String>,
    version: Option<String>,
    older_than_secs: Option<u64>,
}

async fn delete_entries(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    query: std::result::Result<Query<DeleteQuery>, QueryRejection>,
) -> Response {
    if !app.is_admin(&headers, true) {
        return unauthorized();
    }
    let usage = "pass at least one of tag, version, or older_than_secs, and nothing else";
    let Ok(Query(query)) = query else {
        return error(StatusCode::BAD_REQUEST, usage);
    };
    let filter = DeleteFilter {
        namespace: None,
        tag: query.tag,
        version: query.version,
        created_before: query.older_than_secs.map(|seconds| {
            let time = SystemTime::now().checked_sub(Duration::from_secs(seconds));
            // No entry is older than the clock can represent.
            time.unwrap_or(SystemTime::UNIX_EPOCH)
        }),
    };
    if filter == DeleteFilter::default() {
        return error(StatusCode::BAD_REQUEST, usage);
    }
    match app.cache.delete(filter).await {
        Ok(deleted) => Json(json!({"deleted": deleted})).into_response(),
        Err(error) => store_failed(&error),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FeedbackBody {
    entry_id: String,
    correct: bool,
    /// The hit's `x-veracache-score`. Without it the report counts at 1.0,
    /// where it can make the entry stricter but never looser.
    #[serde(default = "full_score")]
    score: f32,
}

fn full_score() -> f32 {
    1.0
}

async fn feedback(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    body: std::result::Result<Json<FeedbackBody>, JsonRejection>,
) -> Response {
    // `Authorization` identifies the tenant here, so it cannot hold the token.
    if !app.is_admin(&headers, false) {
        return unauthorized();
    }
    let usage = "send JSON with entry_id, correct, and optionally score between 0 and 1";
    let Ok(Json(body)) = body else {
        return error(StatusCode::BAD_REQUEST, usage);
    };
    if !(0.0..=1.0).contains(&body.score) {
        return error(StatusCode::BAD_REQUEST, usage);
    }
    let not_found = || error(StatusCode::NOT_FOUND, "no such entry");
    let (Ok(id), Some(tenant)) = (body.entry_id.parse::<EntryId>(), app.tenant(&headers)) else {
        return not_found();
    };
    let report = Feedback {
        correct: body.correct,
        score: body.score,
    };
    match app.cache.feedback(&tenant, id, report).await {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => not_found(),
        Err(error) => store_failed(&error),
    }
}

fn store_failed(error: &Error) -> Response {
    tracing::warn!(%error, "store request failed");
    self::error(StatusCode::SERVICE_UNAVAILABLE, "the store failed")
}
