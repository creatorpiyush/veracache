//! Runs `veracache serve`: with settings that must stop it, and with the model
//! and guards that people get by default.

use std::net::TcpListener;
use std::process::{Command, Stdio};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};
use veracache::{CacheConfig, EnglishAnalyzer, default_guards};
use veracache_eval::{load_pairs, load_scores, serves};
use wiremock::{Mock, MockServer, Request, ResponseTemplate, matchers::any};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// Expects the proxy to refuse to start, and returns what it said.
fn refusal(settings: &[(&str, &str)]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_veracache"))
        .arg("serve")
        .env_clear()
        .env("VERACACHE_LISTEN", "127.0.0.1:0")
        // Needs no model.
        .env("VERACACHE_CACHE__EMBEDDER__KIND", "remote")
        .env("VERACACHE_CACHE__EMBEDDER__BASE_URL", "http://127.0.0.1:1")
        .env("VERACACHE_CACHE__EMBEDDER__MODEL", "m")
        .env("VERACACHE_CACHE__EMBEDDER__DIM", "4")
        .envs(settings.iter().copied())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{settings:?}");
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn a_mistake_in_the_settings_is_named() {
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let taken = taken.local_addr().unwrap().to_string();
    let kind = "VERACACHE_CACHE__STORE__KIND";
    for (settings, expected) in [
        (vec![("VERACACHE_CACHE__TRESHOLD", "0.9")], "TRESHOLD"),
        (vec![("VERACACHE_CACHE__THRESHOLD", "high")], "THRESHOLD"),
        (vec![("VERACACHE_LISTEN", "0.0.0.0:0")], "admin_token"),
        (vec![("VERACACHE_LISTEN", &taken)], &taken),
        (vec![("VERACACHE_TENANT__SOURCE", "none")], "tenant.source"),
        (vec![("VERACACHE_LOG__LEVEL", "loud==")], "level"),
        (
            vec![
                (kind, "sqlite"),
                ("VERACACHE_CACHE__STORE__PATH", "missing/cache.db"),
            ],
            "missing/cache.db",
        ),
    ] {
        let said = refusal(&settings);
        assert!(said.contains(expected), "{settings:?}: {said}");
    }
}

#[test]
fn a_mistyped_store_address_does_not_show_its_password() {
    for (kind, url) in [
        ("redis", "redis://:hunter2@127.0.0.1:port"),
        ("pgvector", "postgres://user:hunter2@127.0.0.1:port/db"),
    ] {
        let said = refusal(&[
            ("VERACACHE_CACHE__STORE__KIND", kind),
            ("VERACACHE_CACHE__STORE__URL", url),
        ]);
        assert!(said.contains("store error"), "{said}");
        assert!(!said.contains("hunter2"), "{said}");
    }
}

/// Answers with the question, so that every answer shows where it comes from.
fn echo(request: &Request) -> ResponseTemplate {
    let body: Value = request.body_json().unwrap();
    let question = &body["messages"].as_array().unwrap().last().unwrap()["content"];
    let message = json!({"role": "assistant", "content": question});
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }))
}

// The published numbers are computed without the proxy. This proves that they
// hold for it.
#[tokio::test]
#[ignore = "downloads the model"]
async fn the_proxy_decides_like_the_published_numbers() {
    let upstream = MockServer::start().await;
    Mock::given(any()).respond_with(echo).mount(&upstream).await;
    let mut proxy = tokio::process::Command::new(env!("CARGO_BIN_EXE_veracache"))
        .arg("serve")
        .current_dir(ROOT)
        .env("VERACACHE_LISTEN", "127.0.0.1:0")
        .env("VERACACHE_LOG__FORMAT", "json")
        .env("VERACACHE_UPSTREAM__BASE_URL", upstream.uri())
        .env("VERACACHE_CACHE__PRIOR_TURNS", "2")
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut log = BufReader::new(proxy.stdout.take().unwrap()).lines();
    let address = loop {
        let line = log.next_line().await.unwrap().expect("the proxy stopped");
        let line: Value = serde_json::from_str(&line).unwrap();
        if let Some(address) = line["fields"]["address"].as_str() {
            break address.to_owned();
        }
    };
    // The proxy waits when nobody reads its log.
    tokio::spawn(async move { while let Ok(Some(_)) = log.next_line().await {} });
    let client = reqwest::Client::new();
    // Each pair has its own key, so no pair can get an answer from another one.
    let ask = async |key: &str, history: &Option<Vec<String>>, question: &str| {
        let turns = history
            .iter()
            .flatten()
            .zip(["user", "assistant"].iter().cycle());
        let mut messages =
            Vec::from_iter(turns.map(|(text, role)| json!({"role": role, "content": text})));
        messages.push(json!({"role": "user", "content": question}));
        let request = client
            .post(format!("http://{address}/v1/chat/completions"))
            .bearer_auth(key)
            .json(&json!({"model": "m", "messages": messages}));
        let answer: Value = request.send().await.unwrap().json().await.unwrap();
        let answer = &answer["choices"][0]["message"]["content"];
        answer.as_str().unwrap().to_owned()
    };

    let golden = format!("{ROOT}/eval/datasets/golden");
    let pairs = load_pairs(format!("{golden}.jsonl")).unwrap();
    let scores = load_scores(format!("{golden}.scores.bge-small-en-v1.5.jsonl"), &pairs).unwrap();
    let threshold = CacheConfig::default().threshold;
    let guards = default_guards();
    let mut hits = 0;
    for pair in &pairs {
        assert_eq!(ask(&pair.id, &pair.a_history, &pair.a).await, pair.a);
        let answer = ask(&pair.id, &pair.b_history, &pair.b).await;
        let hit = serves(pair, scores[&pair.id], threshold, &EnglishAnalyzer, &guards);
        assert_eq!(
            answer,
            if hit { &pair.a } else { &pair.b }.as_str(),
            "{}",
            pair.id
        );
        hits += usize::from(hit);
    }
    println!("{hits} of {} pairs share an answer", pairs.len());
}
