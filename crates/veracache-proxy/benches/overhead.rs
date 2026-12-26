//! Time the proxy adds to a miss, without embedding time: the same requests are
//! sent to a local upstream directly and through the proxy.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::Router;
use axum::response::IntoResponse;
use reqwest::Client;
use serde_json::json;
use tokio::net::TcpListener;
use veracache::{Embedder, MemoryStore, Result};
use veracache_proxy::{App, Config, router};

const REQUESTS: usize = 5_000;
const DIM: usize = 384;

/// Gives every prompt an unrelated vector, so each lookup searches and misses.
struct Unrelated;

#[async_trait]
impl Embedder for Unrelated {
    fn id(&self) -> &str {
        "unrelated"
    }

    fn dim(&self) -> usize {
        DIM
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let vector = |text: &String| {
            let mut state = text
                .bytes()
                .fold(7, |s: u64, b| s.wrapping_mul(31).wrapping_add(b.into()));
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            };
            (0..DIM).map(|_| next()).collect()
        };
        Ok(texts.iter().map(vector).collect())
    }
}

async fn answer() -> impl IntoResponse {
    let body = json!({
        "id": "x", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "word ".repeat(200)},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 9, "completion_tokens": 200, "total_tokens": 209},
    });
    ([("content-type", "application/json")], body.to_string())
}

async fn listen(router: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    address
}

async fn ask(client: &Client, address: SocketAddr, number: usize) -> Duration {
    let prompt = format!("What is the best way to solve problem number {number}?");
    let body = json!({"model": "m", "messages": [{"role": "user", "content": prompt}]});
    let request = client.post(format!("http://{address}/v1/chat/completions"));
    let request = request.bearer_auth("key").json(&body);
    let start = Instant::now();
    let response = request.send().await.unwrap();
    let result = response.headers().get("x-veracache");
    assert!(result.is_none_or(|result| result == "MISS"));
    response.bytes().await.unwrap();
    start.elapsed()
}

#[tokio::main]
async fn main() {
    let upstream = listen(Router::new().fallback(answer)).await;
    let mut config = Config::default();
    config.upstream.base_url = format!("http://{upstream}/v1");
    let app = App::new(config, Arc::new(Unrelated), Arc::new(MemoryStore::new())).unwrap();
    let proxy = listen(router(Arc::new(app))).await;

    let client = Client::new();
    let (mut direct, mut proxied) = (Vec::new(), Vec::new());
    // Taking turns keeps other load on the machine from favoring one side.
    for number in 0..REQUESTS {
        direct.push(ask(&client, upstream, number).await);
        proxied.push(ask(&client, proxy, number).await);
    }
    direct.sort_unstable();
    proxied.sort_unstable();
    for (name, at) in [("p50", REQUESTS / 2), ("p99", REQUESTS * 99 / 100)] {
        let added = proxied[at].saturating_sub(direct[at]);
        println!(
            "miss_overhead {name}: {added:?} (direct {:?}, proxied {:?})",
            direct[at], proxied[at]
        );
    }
}
