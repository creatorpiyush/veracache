//! Runs `veracache serve` with settings that must stop it.

use std::net::TcpListener;
use std::process::Command;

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
