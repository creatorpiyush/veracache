//! Keeps and searches entries in Redis 8, or Redis Stack, with RediSearch.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use ::redis::aio::{ConnectionManager, ConnectionManagerConfig};
use ::redis::{Client, Script, Value, cmd, from_redis_value, pipe};
use async_trait::async_trait;
use veracache_core::{
    CacheEntry, Candidate, DeleteFilter, EntryId, Error, Evidence, Feedback, Namespace, Result,
    VectorStore,
};

use crate::Clock;
use crate::memory::score;
use crate::record::{
    Document, check_dim, decode_vector, encode_vector, fixed, from_json, millis, store_error,
    to_json,
};

const TIMEOUT: Duration = Duration::from_secs(5);
/// The largest whole number RediSearch, which uses `f64`, can compare exactly.
/// Entries that never expire get it as their expiry.
const NEVER: i64 = (1 << 53) - 1;
/// Entries deleted per round trip.
const BATCH: usize = 1_000;

/// Adds one report, if the entry is live and belongs to the tenant. A script,
/// so the entry cannot be deleted halfway and leave a stray counter behind.
const RECORD: &str = "
local key = redis.call('GET', KEYS[1])
if not key then return 0 end
local entry = redis.call('HMGET', key, 'id', 'tenant', 'expires')
if entry[1] ~= ARGV[1] or entry[2] ~= ARGV[2] then return 0 end
if tonumber(entry[3]) <= tonumber(ARGV[3]) then return 0 end
redis.call('HINCRBY', key, ARGV[4], 1)
return 1";

/// A store in Redis, which several processes can share.
///
/// Search is exact: RediSearch compares the query with every live entry in the
/// namespace. Redis Cluster is not supported.
// ponytail: cost grows with the namespace. Move the vector field to HNSW once
// one namespace holds more than about 50k entries.
pub struct RedisStore {
    connection: ConnectionManager,
    prefix: String,
    dim: usize,
    clock: Clock,
}

impl RedisStore {
    /// Connects, and creates the index for vectors of length `dim` if absent.
    pub async fn connect(url: &str, dim: usize) -> Result<Self> {
        let prefix = format!("veracache:v1:{dim}");
        Self::open(url, dim, prefix, Arc::new(SystemTime::now)).await
    }

    async fn open(url: &str, dim: usize, prefix: String, clock: Clock) -> Result<Self> {
        let config = ConnectionManagerConfig::new()
            .set_connection_timeout(Some(TIMEOUT))
            .set_response_timeout(Some(TIMEOUT));
        let client = Client::open(url).map_err(store_error)?;
        let connection = ConnectionManager::new_with_config(client, config);
        let mut store = Self {
            connection: connection.await.map_err(store_error)?,
            prefix,
            dim,
            clock,
        };
        store.create_index().await?;
        Ok(store)
    }

    async fn create_index(&mut self) -> Result<()> {
        let created = cmd("FT.CREATE")
            .arg(self.index())
            .arg(&["ON", "HASH", "PREFIX", "1"])
            .arg(format!("{}:entry:", self.prefix))
            .arg(&["SCHEMA", "ns", "TAG", "tags", "TAG", "version", "TAG"])
            .arg(&["created", "NUMERIC", "expires", "NUMERIC"])
            .arg(&["vector", "VECTOR", "FLAT", "6", "TYPE", "FLOAT32", "DIM"])
            .arg(self.dim)
            .arg(&["DISTANCE_METRIC", "IP"])
            .query_async::<()>(&mut self.connection)
            .await;
        match created {
            Err(error) if !error.to_string().contains("already exists") => Err(store_error(error)),
            _ => Ok(()),
        }
    }

    fn index(&self) -> String {
        format!("{}:index", self.prefix)
    }

    fn entry_key(&self, ns: &Namespace, key_hash: &[u8; 32]) -> String {
        format!("{}:entry:{}:{}", self.prefix, hex(&ns.0), hex(key_hash))
    }

    fn id_key(&self, id: EntryId) -> String {
        format!("{}:id:{id}", self.prefix)
    }

    fn now(&self) -> i64 {
        millis((self.clock)(), NEVER)
    }

    /// Deletes every entry that matches a RediSearch query.
    async fn delete_matching(&self, query: &str) -> Result<u64> {
        let mut connection = self.connection.clone();
        let mut deleted = 0;
        loop {
            let reply = cmd("FT.SEARCH")
                .arg(self.index())
                .arg(query)
                .arg(&["NOCONTENT", "DIALECT", "2", "LIMIT", "0"])
                .arg(BATCH)
                .query_async::<Vec<Value>>(&mut connection)
                .await;
            let keys = found_keys(reply.map_err(store_error)?)?;
            if keys.is_empty() {
                return Ok(deleted);
            }
            let count = cmd("DEL")
                .arg(&keys)
                .query_async::<u64>(&mut connection)
                .await
                .map_err(store_error)?;
            deleted += count;
            if count == 0 {
                return Ok(deleted);
            }
        }
    }
}

/// The keys in an `FT.SEARCH ... NOCONTENT` reply, which starts with a count.
fn found_keys(reply: Vec<Value>) -> Result<Vec<String>> {
    let keys = reply.into_iter().skip(1);
    keys.map(|key| from_redis_value(key).map_err(store_error))
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Encodes text for a TAG field, where punctuation and case would otherwise
/// have a meaning. The letter in front keeps empty text searchable.
fn tag(text: &str) -> String {
    format!("t{}", hex(text.as_bytes()))
}

fn count_field(level: u8, correct: bool) -> String {
    format!("{}:{level}", if correct { "correct" } else { "wrong" })
}

/// Reads an entry's fields. `None` if the key does not exist.
fn read(fields: &HashMap<String, Vec<u8>>) -> Result<Option<CacheEntry>> {
    if fields.is_empty() {
        return Ok(None);
    }
    let get = |name: &str| -> Result<&[u8]> {
        let field = fields.get(name).map(Vec::as_slice);
        field.ok_or_else(|| Error::Store(format!("stored entry has no {name}")))
    };
    let text = |name: &str| std::str::from_utf8(get(name)?).map_err(store_error);
    let document: Document = from_json(text("document")?)?;
    let mut evidence = Vec::new();
    for level in 0..=100 {
        let count = |correct| match fields.get(&count_field(level, correct)) {
            Some(value) => {
                let value = std::str::from_utf8(value).map_err(store_error)?;
                value.parse::<u32>().map_err(store_error)
            }
            None => Ok(0),
        };
        let (correct, wrong) = (count(true)?, count(false)?);
        if correct + wrong > 0 {
            evidence.push(Evidence {
                level,
                correct,
                wrong,
            });
        }
    }
    Ok(Some(CacheEntry {
        id: text("id")?.parse().map_err(store_error)?,
        namespace: Namespace(fixed(get("namespace")?)?),
        tenant_hash: document.tenant_hash,
        key_hash: fixed(get("key_hash")?)?,
        prompt_text: document.prompt_text,
        analyzed: document.analyzed,
        embedding: decode_vector(get("vector")?)?,
        response: get("response")?.to_vec(),
        response_meta: document.response_meta,
        created_at: document.created_at,
        ttl: document.ttl,
        tags: document.tags,
        version: document.version,
        evidence,
    }))
}

#[async_trait]
impl VectorStore for RedisStore {
    async fn upsert(&self, entry: CacheEntry) -> Result<()> {
        check_dim(&entry.embedding, self.dim)?;
        let key = self.entry_key(&entry.namespace, &entry.key_hash);
        let id_key = self.id_key(entry.id);
        let tags: Vec<String> = entry.tags.iter().map(|text| tag(text)).collect();

        let mut writes = pipe();
        writes.atomic().del(&key).ignore();
        writes
            .cmd("HSET")
            .arg(&key)
            .arg("id")
            .arg(entry.id.to_string())
            .arg("namespace")
            .arg(&entry.namespace.0)
            .arg("ns")
            .arg(hex(&entry.namespace.0))
            .arg("key_hash")
            .arg(&entry.key_hash)
            .arg("tenant")
            .arg(hex(&entry.tenant_hash))
            .arg("created")
            .arg(millis(entry.created_at, NEVER))
            .arg("expires")
            .arg(entry.expires_at().map_or(NEVER, |time| millis(time, NEVER)))
            .arg("tags")
            .arg(tags.join(","))
            .arg("version")
            .arg(entry.version.as_deref().map(tag).unwrap_or_default())
            .arg("document")
            .arg(to_json(&Document::of(&entry))?)
            .arg("vector")
            .arg(encode_vector(&entry.embedding))
            .arg("response")
            .arg(&entry.response)
            .ignore();
        writes.set(&id_key, &key).ignore();
        // Reads check `expires` themselves. This reclaims the space.
        let ttl = entry
            .ttl
            .and_then(|ttl| i64::try_from(ttl.as_millis()).ok());
        if let Some(ttl) = ttl.filter(|ttl| (1..NEVER).contains(ttl)) {
            writes.pexpire(&key, ttl).ignore();
            writes.pexpire(&id_key, ttl).ignore();
        }
        let mut connection = self.connection.clone();
        let done = writes.query_async::<()>(&mut connection).await;
        done.map_err(store_error)
    }

    async fn search(&self, ns: &Namespace, vector: &[f32], k: usize) -> Result<Vec<Candidate>> {
        check_dim(vector, self.dim)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let query = format!(
            "(@ns:{{{}}} @expires:[({} +inf])=>[KNN {k} @vector $vector HYBRID_POLICY ADHOC_BF AS distance]",
            hex(&ns.0),
            self.now(),
        );
        let mut connection = self.connection.clone();
        let reply = cmd("FT.SEARCH")
            .arg(self.index())
            .arg(query)
            .arg(&[
                "NOCONTENT",
                "SORTBY",
                "distance",
                "DIALECT",
                "2",
                "LIMIT",
                "0",
            ])
            .arg(k)
            .arg(&["PARAMS", "2", "vector"])
            .arg(encode_vector(vector))
            .query_async::<Vec<Value>>(&mut connection)
            .await;
        let keys = found_keys(reply.map_err(store_error)?)?;
        if keys.is_empty() {
            return Ok(Vec::new());
        }

        let mut reads = pipe();
        for key in &keys {
            reads.hgetall(key);
        }
        let entries = reads.query_async::<Vec<HashMap<String, Vec<u8>>>>(&mut connection);
        let mut candidates = Vec::with_capacity(keys.len());
        for fields in entries.await.map_err(store_error)? {
            // An entry can be deleted between the two calls.
            if let Some(entry) = read(&fields)?.filter(|entry| entry.namespace == *ns) {
                candidates.extend(score(&entry, vector).map(|score| Candidate { entry, score }));
            }
        }
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(candidates)
    }

    async fn get_exact(&self, ns: &Namespace, key_hash: &[u8; 32]) -> Result<Option<CacheEntry>> {
        let mut connection = self.connection.clone();
        let fields = cmd("HGETALL")
            .arg(self.entry_key(ns, key_hash))
            .query_async::<HashMap<String, Vec<u8>>>(&mut connection)
            .await
            .map_err(store_error)?;
        let now = (self.clock)();
        Ok(read(&fields)?.filter(|entry| !entry.is_expired(now)))
    }

    async fn delete(&self, filter: DeleteFilter) -> Result<u64> {
        if filter == DeleteFilter::default() {
            return Ok(0);
        }
        let mut terms = Vec::new();
        if let Some(ns) = filter.namespace {
            terms.push(format!("@ns:{{{}}}", hex(&ns.0)));
        }
        if let Some(text) = filter.tag {
            terms.push(format!("@tags:{{{}}}", tag(&text)));
        }
        if let Some(text) = filter.version {
            terms.push(format!("@version:{{{}}}", tag(&text)));
        }
        if let Some(time) = filter.created_before {
            terms.push(format!("@created:[-inf ({}]", millis(time, NEVER)));
        }
        self.delete_matching(&terms.join(" ")).await
    }

    async fn record_feedback(
        &self,
        tenant_hash: &[u8; 32],
        id: EntryId,
        fb: Feedback,
    ) -> Result<bool> {
        let mut connection = self.connection.clone();
        Script::new(RECORD)
            .key(self.id_key(id))
            .arg(id.to_string())
            .arg(hex(tenant_hash))
            .arg(self.now())
            .arg(count_field(fb.level(), fb.correct))
            .invoke_async(&mut connection)
            .await
            .map_err(store_error)
    }

    async fn purge_expired(&self) -> Result<u64> {
        let query = format!("@expires:[-inf {}]", self.now());
        self.delete_matching(&query).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use testcontainers::GenericImage;
    use testcontainers::core::{IntoContainerPort, WaitFor};
    use testcontainers::runners::AsyncRunner;

    use super::*;
    use crate::conformance;

    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs Docker"]
    async fn passes_conformance() {
        let container = GenericImage::new("redis", "8")
            .with_exposed_port(6379.tcp())
            .with_wait_for(WaitFor::message_on_stdout("Ready to accept connections"))
            .start()
            .await
            .unwrap();
        let port = container.get_host_port_ipv4(6379).await.unwrap();
        let url = format!("redis://127.0.0.1:{port}");

        let next = AtomicU32::new(0);
        conformance::run(async |clock| {
            let prefix = format!("test-{}", next.fetch_add(1, Ordering::SeqCst));
            RedisStore::open(&url, 2, prefix, clock).await.unwrap()
        })
        .await;

        // Two proxies may start at once, and both see the same entries.
        let connect = || RedisStore::connect(&url, 2);
        let (first, second) = tokio::join!(connect(), connect());
        conformance::shared_by_two(&first.unwrap(), &second.unwrap()).await;

        let link = conformance::Link::to(port).await;
        let url = format!("redis://127.0.0.1:{}", link.port);
        let store = RedisStore::connect(&url, 2).await.unwrap();
        conformance::outlasts_a_broken_network(&store, &link).await;
    }
}
