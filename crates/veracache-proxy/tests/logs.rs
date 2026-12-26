//! Credentials and prompts never reach the logs, even at the most verbose
//! level. In its own binary because the subscriber is global.

use std::io::Write;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::Router;
use serde_json::json;
use tokio::net::TcpListener;
use tracing_subscriber::fmt::MakeWriter;
use veracache::{Embedder, MemoryStore, Result, Secret};
use veracache_proxy::{App, Config, router};

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Captured {
    type Writer = Self;

    fn make_writer(&'a self) -> Self {
        self.clone()
    }
}

struct FakeEmbedder;

#[async_trait]
impl Embedder for FakeEmbedder {
    fn id(&self) -> &str {
        "fake"
    }

    fn dim(&self) -> usize {
        1
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(vec![vec![1.0]; texts.len()])
    }
}

#[tokio::test]
async fn logs_never_hold_credentials_or_prompts() {
    let logs = Captured::default();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(logs.clone())
        .init();

    let answer = json!({"choices": [{
        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"},
    }], "usage": {}});
    let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut config = Config::default();
    config.upstream.base_url = format!("http://{}/v1", upstream.local_addr().unwrap());
    config.admin_token = Some(Secret("ADMINTOKEN".into()));
    let handler = Router::new().fallback(move || async move { axum::Json(answer) });
    tokio::spawn(async move { axum::serve(upstream, handler).await });

    let app = App::new(config, Arc::new(FakeEmbedder), Arc::new(MemoryStore::new())).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router(Arc::new(app))).await });

    let client = reqwest::Client::new();
    let body =
        json!({"model": "m", "messages": [{"role": "user", "content": "PROMPTTEXT is what"}]});
    for path in ["/v1/chat/completions", "/v1/chat/completions", "/v1/models"] {
        let request = client.post(format!("{base}{path}")).json(&body);
        let request = request.header("authorization", "Bearer APIKEY");
        let request = request.header("api-key", "APIKEY");
        let request = request.header("x-veracache-token", "ADMINTOKEN");
        assert!(request.send().await.unwrap().status().is_success());
    }

    let logs = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    assert!(
        logs.contains("result=\"HIT\""),
        "the log was captured: {logs}"
    );
    for secret in ["APIKEY", "ADMINTOKEN", "PROMPTTEXT"] {
        assert!(!logs.contains(secret), "{secret} was logged");
    }
}
