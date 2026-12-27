//! OpenAI-compatible caching proxy.
//!
//! ```no_run
//! # async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
//! let config = veracache_proxy::Config::load(Some("veracache.toml".as_ref()))?;
//! veracache_proxy::serve(config).await
//! # }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod config;
mod metrics;
mod openai;
mod server;

use std::error::Error;
use std::io::IsTerminal;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

pub use config::{
    Config, ConfigError, Log, LogFormat, Policy, Tenant, TenantMode, TenantSource, Upstream,
};
pub use server::{App, router};

const PURGE_INTERVAL: Duration = Duration::from_secs(60);

/// Runs the proxy until it receives an interrupt or terminate signal.
pub async fn serve(config: Config) -> Result<(), Box<dyn Error + Send + Sync>> {
    start_logging(&config.log)?;
    let embedder = config.cache.embedder()?;
    let store = config.cache.store(embedder.dim()).await?;
    let listen = config.listen;
    let upstream = config.upstream.base_url.clone();
    let app = Arc::new(App::new(config, embedder, store)?);

    let listener = TcpListener::bind(listen).await;
    let listener = listener.map_err(|error| format!("cannot listen on {listen}: {error}"))?;
    tracing::info!(address = %listener.local_addr()?, upstream, "listening");
    tokio::spawn(purge(app.clone()));
    axum::serve(listener, router(app))
        .with_graceful_shutdown(shutdown())
        .await?;
    Ok(())
}

fn start_logging(log: &Log) -> Result<(), Box<dyn Error + Send + Sync>> {
    let builder = tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_new(&log.level)?)
        .with_ansi(std::io::stdout().is_terminal());
    match log.format {
        LogFormat::Text => builder.try_init(),
        LogFormat::Json => builder.json().try_init(),
    }
}

async fn purge(app: Arc<App>) {
    let mut interval = tokio::time::interval(PURGE_INTERVAL);
    loop {
        interval.tick().await;
        match app.purge_expired().await {
            Ok(0) => {}
            Ok(count) => tracing::debug!(count, "purged expired entries"),
            Err(error) => tracing::warn!(%error, "purge failed"),
        }
    }
}

async fn shutdown() {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = interrupt => {}
        () = terminate => {}
    }
}
