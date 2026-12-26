//! Proxy configuration: a TOML file with environment overrides.

use std::fmt;
use std::net::SocketAddr;
use std::path::Path;

use axum::http::HeaderName;
use figment::Figment;
use figment::providers::{Env, Format, Toml};
use reqwest::Url;
use serde::Deserialize;
use veracache::{Secret, Settings};

/// Top-level keys an environment variable may set. Others are ignored, because
/// Kubernetes injects names like `VERACACHE_PORT` for a service called
/// `veracache`, and those must not stop the proxy from starting.
const ENV_KEYS: [&str; 7] = [
    "listen",
    "admin_token",
    "upstream",
    "tenant",
    "policy",
    "log",
    "cache",
];

/// Why the proxy refuses to start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "refusing to start: {}", self.0)
    }
}

impl std::error::Error for ConfigError {}

/// Everything the proxy can be configured with.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Address to listen on.
    pub listen: SocketAddr,
    /// Token for the feedback and admin endpoints. Required unless `listen` is
    /// a loopback address.
    pub admin_token: Option<Secret>,
    /// Where misses go.
    pub upstream: Upstream,
    /// How callers are kept apart.
    pub tenant: Tenant,
    /// What may be cached.
    pub policy: Policy,
    /// Log output.
    pub log: Log,
    /// The cache itself.
    pub cache: Settings,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: SocketAddr::from(([127, 0, 0, 1], 8080)),
            admin_token: None,
            upstream: Upstream::default(),
            tenant: Tenant::default(),
            policy: Policy::default(),
            log: Log::default(),
            cache: Settings::default(),
        }
    }
}

/// The OpenAI-compatible API behind the proxy.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Upstream {
    /// What a client's base URL would be without the proxy, such as
    /// `https://api.openai.com/v1`.
    pub base_url: String,
    /// Seconds without any bytes from upstream before a request fails.
    pub idle_timeout_secs: u64,
}

impl Default for Upstream {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".into(),
            idle_timeout_secs: 600,
        }
    }
}

/// How callers are kept apart.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Tenant {
    /// Whether callers are separate tenants.
    pub mode: TenantMode,
    /// Where a caller's tenant comes from in shared mode.
    pub source: TenantSource,
    /// Confirms that a gateway in front of the proxy sets
    /// `x-veracache-tenant` and removes any value a client sent.
    pub trusted_gateway: bool,
    /// Other request headers that tell callers apart, such as a custom auth
    /// header. Each distinct value gets its own cache.
    pub extra_headers: Vec<String>,
}

/// Whether callers are separate tenants.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TenantMode {
    /// Callers never share entries across tenants.
    #[default]
    Shared,
    /// Every caller shares one cache.
    Single,
}

/// Where a caller's tenant comes from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TenantSource {
    /// A hash of the API key the caller sent.
    #[default]
    ApiKey,
    /// The `x-veracache-tenant` header, set by a trusted gateway.
    Header,
    /// Nowhere. Refused in shared mode.
    None,
}

/// What may be cached.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Policy {
    /// Requests with a higher temperature are not cached.
    pub max_temperature: f64,
    /// Caches responses that call tools.
    pub cache_tool_calls: bool,
    /// Larger responses are delivered but not stored.
    pub max_entry_bytes: usize,
    /// Longest an entry may live, in seconds. A request can ask for less with
    /// `x-veracache-ttl`.
    pub ttl_secs: u64,
    /// Cache version. Changing it starts an empty cache.
    pub version: String,
    /// Milliseconds a lookup may take before it counts as a miss.
    pub lookup_timeout_ms: u64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            max_temperature: 0.3,
            cache_tool_calls: false,
            max_entry_bytes: 1 << 20,
            ttl_secs: 24 * 60 * 60,
            version: String::new(),
            lookup_timeout_ms: 2_000,
        }
    }
}

/// Log output.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Log {
    /// Line format.
    pub format: LogFormat,
    /// Level, or `tracing` filter directives such as
    /// `info,veracache::decision=debug`.
    pub level: String,
}

impl Default for Log {
    fn default() -> Self {
        Self {
            format: LogFormat::Text,
            level: "info".into(),
        }
    }
}

/// Log line format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogFormat {
    /// For people.
    #[default]
    Text,
    /// One JSON object per line.
    Json,
}

impl Config {
    /// Loads and validates a config. Environment variables override the file:
    /// `VERACACHE_UPSTREAM__BASE_URL` sets `base_url` in `[upstream]`.
    pub fn load(path: Option<&Path>) -> Result<Self, ConfigError> {
        let mut figment = Figment::new();
        if let Some(path) = path {
            let text = std::fs::read_to_string(path)
                .map_err(|error| ConfigError(format!("cannot read {}: {error}", path.display())))?;
            figment = figment.merge(Toml::string(&text));
        }
        let env = Env::prefixed("VERACACHE_")
            .filter(|key| {
                let key = key.as_str().to_ascii_lowercase();
                let section = key
                    .split_once("__")
                    .map_or(key.as_str(), |(first, _)| first);
                ENV_KEYS.contains(&section)
            })
            .split("__");
        let config: Self = figment
            .merge(env)
            .extract()
            .map_err(|error| ConfigError(error.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    /// Rejects configs that are invalid or unsafe.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let refuse = |reason: &str| Err(ConfigError(reason.to_owned()));
        match (self.tenant.mode, self.tenant.source) {
            (TenantMode::Shared, TenantSource::None) => {
                return refuse("tenant.mode is shared but tenant.source is none");
            }
            (TenantMode::Shared, TenantSource::Header) if !self.tenant.trusted_gateway => {
                return refuse(
                    "tenant.source is header, which any client can set. Put a gateway in front \
                     that sets x-veracache-tenant itself, then set tenant.trusted_gateway = true",
                );
            }
            _ => {}
        }
        match &self.admin_token {
            Some(token) if token.0.trim().is_empty() => return refuse("admin_token is empty"),
            None if !self.listen.ip().is_loopback() => {
                return refuse(
                    "admin_token is required when listen is not a loopback address, because the \
                     feedback and admin endpoints would be open to the network",
                );
            }
            _ => {}
        }
        match Url::parse(&self.upstream.base_url) {
            Ok(url)
                if matches!(url.scheme(), "http" | "https")
                    && url.has_host()
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.query().is_none()
                    && url.fragment().is_none() => {}
            // The URL is logged at startup, so it must not hold a password.
            _ => {
                return refuse(
                    "upstream.base_url must be an http or https URL with no credentials and no \
                     query",
                );
            }
        }
        let by_key =
            (self.tenant.mode, self.tenant.source) == (TenantMode::Shared, TenantSource::ApiKey);
        if !by_key && !self.tenant.extra_headers.is_empty() {
            return refuse(
                "tenant.extra_headers only applies when tenant.mode is shared and tenant.source \
                 is api_key",
            );
        }
        for name in &self.tenant.extra_headers {
            if name.parse::<HeaderName>().is_err() {
                return Err(ConfigError(format!(
                    "tenant.extra_headers has {name:?}, which is not a header name"
                )));
            }
        }
        if self.upstream.idle_timeout_secs == 0 || self.policy.lookup_timeout_ms == 0 {
            return refuse("timeouts must be at least 1");
        }
        if self.policy.ttl_secs == 0 {
            return refuse("policy.ttl_secs must be at least 1");
        }
        if self.policy.max_temperature.is_nan() || self.policy.max_temperature < 0.0 {
            return refuse("policy.max_temperature must be at least 0");
        }
        self.cache
            .validate()
            .map_err(|error| ConfigError(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(toml: &str) -> Result<Config, ConfigError> {
        let config: Config = Figment::from(Toml::string(toml))
            .extract()
            .map_err(|error| ConfigError(error.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    #[test]
    fn an_empty_config_is_safe() {
        let config = parse("").unwrap();
        assert_eq!(config, Config::default());
        assert!(config.listen.ip().is_loopback());
        assert_eq!(config.tenant.mode, TenantMode::Shared);
        assert_eq!(config.tenant.source, TenantSource::ApiKey);
        assert_eq!(config.policy.max_temperature, 0.3);
    }

    #[test]
    fn unsafe_configs_are_refused() {
        let cases = [
            (
                "[tenant]\nsource = 'none'",
                "tenant.mode is shared but tenant.source is none",
            ),
            (
                "[tenant]\nsource = 'header'",
                "tenant.source is header, which any client can set",
            ),
            ("listen = '0.0.0.0:8080'", "admin_token is required"),
            ("listen = '[::]:8080'", "admin_token is required"),
            ("listen = '192.168.1.5:80'", "admin_token is required"),
            ("admin_token = ' '", "admin_token is empty"),
            ("[upstream]\nbase_url = 'ftp://x'", "upstream.base_url"),
            ("[upstream]\nbase_url = 'nope'", "upstream.base_url"),
            (
                "[upstream]\nbase_url = 'https://user:pass@x/v1'",
                "no credentials",
            ),
            (
                "[tenant]\nextra_headers = ['not a header']",
                "tenant.extra_headers",
            ),
            (
                "[tenant]\nmode = 'single'\nextra_headers = ['x-user']",
                "tenant.extra_headers only applies",
            ),
            (
                "[tenant]\nsource = 'header'\ntrusted_gateway = true\nextra_headers = ['x-user']",
                "tenant.extra_headers only applies",
            ),
            ("[policy]\nttl_secs = 0", "policy.ttl_secs"),
            ("[policy]\nmax_temperature = -1", "policy.max_temperature"),
            ("[cache]\nthreshold = 0", "threshold must be above 0"),
            ("[tennant]\nmode = 'single'", "tennant"),
            ("[policy]\nmax_temprature = 1", "max_temprature"),
        ];
        for (toml, expected) in cases {
            let error = parse(toml).unwrap_err().to_string();
            assert!(error.contains(expected), "{toml}: {error}");
        }
    }

    #[test]
    fn safe_configs_are_accepted() {
        for toml in [
            "listen = '0.0.0.0:8080'\nadmin_token = 'secret'",
            "[tenant]\nsource = 'header'\ntrusted_gateway = true",
            "[tenant]\nmode = 'single'\nsource = 'none'",
            "listen = '[::1]:9000'",
            "[cache.routes.'gpt-4o-mini']\nthreshold = 0.92\ndisabled_guards = ['length_ratio']",
        ] {
            assert!(parse(toml).is_ok(), "{toml}: {:?}", parse(toml));
        }
    }

    #[test]
    fn the_example_config_shows_the_defaults() {
        let example = include_str!("../../../veracache.example.toml");
        assert_eq!(parse(example).unwrap(), Config::default());
    }

    #[test]
    fn debug_output_hides_the_token() {
        let config = parse("admin_token = 'hunter2'").unwrap();
        assert!(!format!("{config:?}").contains("hunter2"));
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let error = Config::load(Some(Path::new("/no/such/veracache.toml"))).unwrap_err();
        assert!(error.to_string().contains("cannot read"), "{error}");
    }

    #[test]
    #[expect(clippy::result_large_err, reason = "figment's Jail fixes the type")]
    fn environment_overrides_the_file() {
        figment::Jail::expect_with(|jail| {
            jail.create_file(
                "veracache.toml",
                "[upstream]\nbase_url = 'http://file/v1'\n[policy]\nttl_secs = 60",
            )?;
            jail.set_env("VERACACHE_UPSTREAM__BASE_URL", "http://env/v1");
            jail.set_env("VERACACHE_ADMIN_TOKEN", "secret");
            jail.set_env("VERACACHE_CACHE__THRESHOLD", "0.9");
            // Injected by Kubernetes for a service named veracache.
            jail.set_env("VERACACHE_PORT", "tcp://10.0.0.1:8080");
            jail.set_env("VERACACHE_SERVICE_HOST", "10.0.0.1");

            let config = Config::load(Some(Path::new("veracache.toml"))).unwrap();
            assert_eq!(config.upstream.base_url, "http://env/v1");
            assert_eq!(config.admin_token, Some(Secret("secret".into())));
            assert_eq!(config.cache.threshold, 0.9);
            assert_eq!(config.policy.ttl_secs, 60);
            Ok(())
        });
    }
}
