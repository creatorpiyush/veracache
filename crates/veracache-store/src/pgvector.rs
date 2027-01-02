//! Keeps and searches entries in Postgres with the pgvector extension.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use sqlx::postgres::{PgPool, PgPoolOptions, PgRow};
use sqlx::{AssertSqlSafe, Row};
use veracache_core::{
    CacheEntry, Candidate, DeleteFilter, EntryId, Evidence, Feedback, Namespace, Result,
    VectorStore,
};

use crate::Clock;
use crate::memory::score;
use crate::record::{Document, check_dim, fixed, from_json, millis, store_error, to_json};

/// How long a call that answers a request may take. Deleting may take longer.
const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONNECTIONS: u32 = 10;
/// Taken while creating the table, so that proxies starting together do not
/// race. Any fixed number works.
const SETUP_LOCK: i64 = 0x7665_7261_6361_6368;

/// A store in Postgres, which several processes can share.
///
/// Search is exact: Postgres compares the query with every live entry in the
/// namespace, found through an index.
// ponytail: cost grows with the namespace. Add an HNSW index, with iterative
// scans so its namespace filter keeps finding results, once one namespace
// holds more than about 50k entries.
pub struct PgvectorStore {
    pool: PgPool,
    table: String,
    dim: usize,
    clock: Clock,
}

impl PgvectorStore {
    /// Connects, and creates the table for vectors of length `dim` if absent.
    pub async fn connect(url: &str, dim: usize) -> Result<Self> {
        let table = format!("veracache_v1_entries_{dim}");
        Self::open(url, dim, table, Arc::new(SystemTime::now)).await
    }

    /// `table` is put into SQL as it is, so it must never come from outside.
    async fn open(url: &str, dim: usize, table: String, clock: Clock) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(MAX_CONNECTIONS)
            .acquire_timeout(TIMEOUT)
            .connect(url)
            .await
            .map_err(store_error)?;
        let mut transaction = pool.begin().await.map_err(store_error)?;
        for statement in [
            format!("SELECT pg_advisory_xact_lock({SETUP_LOCK})"),
            "CREATE EXTENSION IF NOT EXISTS vector".into(),
            format!(
                "CREATE TABLE IF NOT EXISTS {table} (
                    id BYTEA NOT NULL,
                    namespace BYTEA NOT NULL,
                    key_hash BYTEA NOT NULL,
                    tenant_hash BYTEA NOT NULL,
                    created_at_ms BIGINT NOT NULL,
                    expires_at_ms BIGINT NOT NULL,
                    tags TEXT[] NOT NULL,
                    version TEXT,
                    document TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    embedding vector({dim}) NOT NULL,
                    response BYTEA NOT NULL,
                    PRIMARY KEY (namespace, key_hash)
                )"
            ),
            // Not unique: `ON CONFLICT` in `upsert` covers the primary key only, so
            // callers storing the same new entry at once would fail on this one.
            // Ids are hashes of the primary key, which keeps them apart.
            format!("CREATE INDEX IF NOT EXISTS {table}_id ON {table} (id)"),
            format!("CREATE INDEX IF NOT EXISTS {table}_expiry ON {table} (expires_at_ms)"),
        ] {
            let done = sqlx::query(AssertSqlSafe(statement)).execute(&mut *transaction);
            done.await.map_err(store_error)?;
        }
        transaction.commit().await.map_err(store_error)?;
        Ok(Self {
            pool,
            table,
            dim,
            clock,
        })
    }

    fn sql(&self, template: &str) -> AssertSqlSafe<String> {
        AssertSqlSafe(template.replace("{table}", &self.table))
    }

    fn now(&self) -> i64 {
        millis((self.clock)(), i64::MAX)
    }
}

/// Gives up on a server that took a statement but does not answer, as when
/// another session has locked the table.
async fn in_time<T>(call: impl Future<Output = sqlx::Result<T>>) -> Result<T> {
    let done = tokio::time::timeout(TIMEOUT, call).await;
    done.map_err(store_error)?.map_err(store_error)
}

fn id_bytes(id: EntryId) -> Vec<u8> {
    id.0.to_be_bytes().to_vec()
}

fn read(row: &PgRow) -> Result<CacheEntry> {
    let bytes = |name: &str| row.try_get::<&[u8], _>(name).map_err(store_error);
    let text = |name: &str| row.try_get::<&str, _>(name).map_err(store_error);
    let document: Document = from_json(text("document")?)?;
    Ok(CacheEntry {
        id: EntryId(u128::from_be_bytes(fixed(bytes("id")?)?)),
        namespace: Namespace(fixed(bytes("namespace")?)?),
        tenant_hash: document.tenant_hash,
        key_hash: fixed(bytes("key_hash")?)?,
        prompt_text: document.prompt_text,
        analyzed: document.analyzed,
        embedding: row.try_get("vector").map_err(store_error)?,
        response: bytes("response")?.to_vec(),
        response_meta: document.response_meta,
        created_at: document.created_at,
        ttl: document.ttl,
        tags: document.tags,
        version: document.version,
        evidence: from_json(text("evidence")?)?,
    })
}

#[async_trait]
impl VectorStore for PgvectorStore {
    async fn upsert(&self, entry: CacheEntry) -> Result<()> {
        check_dim(&entry.embedding, self.dim)?;
        let expires_at = entry.expires_at().map_or(i64::MAX, |t| millis(t, i64::MAX));
        let insert = sqlx::query(self.sql(
            "INSERT INTO {table} VALUES
                ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::real[]::vector, $12)
             ON CONFLICT (namespace, key_hash) DO UPDATE SET
                id = excluded.id, tenant_hash = excluded.tenant_hash,
                created_at_ms = excluded.created_at_ms, expires_at_ms = excluded.expires_at_ms,
                tags = excluded.tags, version = excluded.version, document = excluded.document,
                evidence = excluded.evidence, embedding = excluded.embedding,
                response = excluded.response",
        ))
        .bind(id_bytes(entry.id))
        .bind(entry.namespace.0.to_vec())
        .bind(entry.key_hash.to_vec())
        .bind(entry.tenant_hash.to_vec())
        .bind(millis(entry.created_at, i64::MAX))
        .bind(expires_at)
        .bind(&entry.tags)
        .bind(&entry.version)
        .bind(to_json(&Document::of(&entry))?)
        .bind(to_json(&entry.evidence)?)
        .bind(&entry.embedding)
        .bind(&entry.response)
        .execute(&self.pool);
        in_time(insert).await.map(|_| ())
    }

    async fn search(&self, ns: &Namespace, vector: &[f32], k: usize) -> Result<Vec<Candidate>> {
        check_dim(vector, self.dim)?;
        // `<#>` is the negative dot product, so the best score comes first.
        let rows = sqlx::query(self.sql(
            "SELECT *, embedding::real[] AS vector FROM {table}
             WHERE namespace = $1 AND expires_at_ms > $2
             ORDER BY embedding <#> $3::real[]::vector LIMIT $4",
        ))
        .bind(ns.0.to_vec())
        .bind(self.now())
        .bind(vector)
        .bind(i64::try_from(k).unwrap_or(i64::MAX))
        .fetch_all(&self.pool);
        let rows = in_time(rows).await?;
        let mut candidates = Vec::with_capacity(rows.len());
        for row in &rows {
            let entry = read(row)?;
            candidates.extend(score(&entry, vector).map(|score| Candidate { entry, score }));
        }
        Ok(candidates)
    }

    async fn get_exact(&self, ns: &Namespace, key_hash: &[u8; 32]) -> Result<Option<CacheEntry>> {
        let row = sqlx::query(self.sql(
            "SELECT *, embedding::real[] AS vector FROM {table}
             WHERE namespace = $1 AND key_hash = $2 AND expires_at_ms > $3",
        ))
        .bind(ns.0.to_vec())
        .bind(key_hash.to_vec())
        .bind(self.now())
        .fetch_optional(&self.pool);
        in_time(row).await?.as_ref().map(read).transpose()
    }

    async fn delete(&self, filter: DeleteFilter) -> Result<u64> {
        if filter == DeleteFilter::default() {
            return Ok(0);
        }
        sqlx::query(self.sql(
            "DELETE FROM {table}
             WHERE ($1::bytea IS NULL OR namespace = $1)
               AND ($2::text IS NULL OR $2 = ANY(tags))
               AND ($3::text IS NULL OR version = $3)
               AND ($4::bigint IS NULL OR created_at_ms < $4)",
        ))
        .bind(filter.namespace.map(|ns| ns.0.to_vec()))
        .bind(filter.tag)
        .bind(filter.version)
        .bind(filter.created_before.map(|time| millis(time, i64::MAX)))
        .execute(&self.pool)
        .await
        .map(|done| done.rows_affected())
        .map_err(store_error)
    }

    async fn record_feedback(
        &self,
        tenant_hash: &[u8; 32],
        id: EntryId,
        fb: Feedback,
    ) -> Result<bool> {
        let mut transaction = in_time(self.pool.begin()).await?;
        // The row lock makes reports that arrive together add up.
        let row = sqlx::query(self.sql(
            "SELECT evidence FROM {table}
             WHERE id = $1 AND tenant_hash = $2 AND expires_at_ms > $3 FOR UPDATE",
        ))
        .bind(id_bytes(id))
        .bind(tenant_hash.to_vec())
        .bind(self.now())
        .fetch_optional(&mut *transaction);
        let Some(row) = in_time(row).await? else {
            return Ok(false);
        };
        let mut evidence: Vec<Evidence> = from_json(row.try_get("evidence").map_err(store_error)?)?;
        Evidence::record(&mut evidence, fb);
        let update = sqlx::query(self.sql("UPDATE {table} SET evidence = $1 WHERE id = $2"))
            .bind(to_json(&evidence)?)
            .bind(id_bytes(id))
            .execute(&mut *transaction);
        in_time(update).await?;
        in_time(transaction.commit()).await?;
        Ok(true)
    }

    async fn purge_expired(&self) -> Result<u64> {
        sqlx::query(self.sql("DELETE FROM {table} WHERE expires_at_ms <= $1"))
            .bind(self.now())
            .execute(&self.pool)
            .await
            .map(|done| done.rows_affected())
            .map_err(store_error)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use testcontainers::core::{IntoContainerPort, WaitFor};
    use testcontainers::runners::AsyncRunner;
    use testcontainers::{GenericImage, ImageExt};

    use sqlx::{Connection, PgConnection};

    use super::*;
    use crate::conformance;

    const WRONG: Feedback = Feedback {
        correct: false,
        score: 0.9,
    };

    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs Docker"]
    async fn passes_conformance() {
        let container = GenericImage::new("pgvector/pgvector", "pg16")
            .with_exposed_port(5432.tcp())
            // It starts once to set up, then again to serve.
            .with_wait_for(WaitFor::message_on_stdout("init process complete"))
            .with_wait_for(WaitFor::message_on_stderr("ready to accept connections"))
            .with_env_var("POSTGRES_PASSWORD", "test")
            .start()
            .await
            .unwrap();
        let port = container.get_host_port_ipv4(5432).await.unwrap();
        let url = format!("postgres://postgres:test@127.0.0.1:{port}/postgres");

        let next = AtomicU32::new(0);
        conformance::run(async |clock| {
            let table = format!("entries_{}", next.fetch_add(1, Ordering::SeqCst));
            PgvectorStore::open(&url, 2, table, clock).await.unwrap()
        })
        .await;

        // Two proxies may start at once, and both see the same entries.
        let connect = || PgvectorStore::connect(&url, 2);
        let (first, second) = tokio::join!(connect(), connect());
        conformance::shared_by_two(&first.unwrap(), &second.unwrap()).await;

        let link = conformance::Link::to(port).await;
        let url = format!("postgres://postgres:test@127.0.0.1:{}/postgres", link.port);
        let store = PgvectorStore::connect(&url, 2).await.unwrap();
        conformance::outlasts_a_broken_network(&store, &link).await;

        // A locked table takes queries but answers none, as in a `VACUUM FULL`.
        let mut other = PgConnection::connect(&url).await.unwrap();
        let lock = format!("BEGIN; LOCK TABLE {}", store.table);
        let locked = sqlx::raw_sql(AssertSqlSafe(lock)).execute(&mut other);
        locked.await.unwrap();
        let entry = conformance::full_entry(1);
        let exact = || store.get_exact(&entry.namespace, &entry.key_hash);
        let ended = tokio::time::timeout(TIMEOUT * 3, async {
            tokio::join!(
                exact(),
                store.search(&entry.namespace, &entry.embedding, 5),
                store.upsert(entry.clone()),
                store.record_feedback(&entry.tenant_hash, entry.id, WRONG),
            )
        });
        let ended = ended.await.expect("every call ends");
        assert!(ended.0.is_err() && ended.1.is_err());
        assert!(ended.2.is_err() && ended.3.is_err());
        sqlx::raw_sql("ROLLBACK").execute(&mut other).await.unwrap();
        assert!(exact().await.is_ok(), "it works again");
    }
}
