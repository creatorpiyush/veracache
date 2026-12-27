//! Keeps entries in a SQLite file, and searches them in memory.

use std::path::Path;

use async_trait::async_trait;
use futures_util::TryStreamExt;
use sqlx::sqlite::{
    SqliteConnectOptions, SqliteJournalMode, SqliteLockingMode, SqliteRow, SqliteSynchronous,
};
use sqlx::{ConnectOptions, Connection, Row, SqliteConnection};
use tokio::sync::Mutex;
use veracache_core::{
    CacheEntry, Candidate, DeleteFilter, EntryId, Error, Feedback, Namespace, Result, VectorStore,
};

use crate::MemoryStore;
use crate::memory::{check_finite, matches};
use crate::record::{
    Document, decode_vector, encode_vector, fixed, from_json, store_error, to_json,
};

/// Version of the file's layout, kept in SQLite's `user_version`.
const FORMAT: i64 = 1;

/// A [`MemoryStore`] whose entries are also written to a SQLite file and read
/// back when it is opened. One process can have a file open at a time.
pub struct SqliteStore {
    memory: MemoryStore,
    /// Held for a whole write, so the file and memory change in one order.
    connection: Mutex<SqliteConnection>,
}

impl SqliteStore {
    /// Opens or creates `path`, and loads its entries into `memory`.
    pub async fn open(path: impl AsRef<Path>, memory: MemoryStore) -> Result<Self> {
        let path = path.as_ref();
        create_private(path)?;
        let mut connection = SqliteConnectOptions::new()
            .filename(path)
            .journal_mode(SqliteJournalMode::Wal)
            // A power cut can lose the last writes but not corrupt the file.
            .synchronous(SqliteSynchronous::Normal)
            // A second process would not see this one's writes, so keep it out.
            .locking_mode(SqliteLockingMode::Exclusive)
            .connect()
            .await
            .map_err(store_error)?;
        create_table(&mut connection).await?;
        let store = Self {
            memory,
            connection: Mutex::new(connection),
        };
        store.load().await?;
        Ok(store)
    }

    async fn load(&self) -> Result<()> {
        let mut connection = self.connection.lock().await;
        let mut dropped = Vec::new();
        {
            let mut rows = sqlx::query("SELECT * FROM entries").fetch(&mut *connection);
            while let Some(row) = rows.try_next().await.map_err(store_error)? {
                match read(&row) {
                    Ok(entry) => dropped.extend(self.memory.insert(entry)?),
                    // One bad row costs a miss, not the whole cache.
                    Err(error) => tracing::warn!(%error, "skipped an unreadable entry"),
                }
            }
        }
        remove(&mut connection, &dropped).await
    }

    /// Removes entries from the file, then from memory. If the file cannot be
    /// changed nothing is, so a deleted entry never returns after a restart.
    async fn remove_where(&self, wanted: impl Fn(&CacheEntry) -> bool) -> Result<u64> {
        let mut connection = self.connection.lock().await;
        let ids = self.memory.ids_where(wanted)?;
        remove(&mut connection, &ids).await?;
        self.memory.remove(&ids)
    }
}

/// Creates the file readable only by its owner, because it holds prompts.
/// SQLite gives its side files the same permissions.
fn create_private(path: &Path) -> Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.append(true).create(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    match options.open(path) {
        Ok(_) => Ok(()),
        Err(error) => {
            let path = path.display();
            Err(Error::Store(format!("cannot open {path}: {error}")))
        }
    }
}

async fn create_table(connection: &mut SqliteConnection) -> Result<()> {
    let version = sqlx::query("PRAGMA user_version").fetch_one(&mut *connection);
    let version: i64 = version.await.map_err(store_error)?.get(0);
    match version {
        FORMAT => return Ok(()),
        0 => {}
        other => {
            return Err(Error::Store(format!(
                "the file has format {other}, but this version reads format {FORMAT}"
            )));
        }
    }
    let mut transaction = connection.begin().await.map_err(store_error)?;
    for statement in [
        "CREATE TABLE entries (
            id BLOB NOT NULL UNIQUE,
            namespace BLOB NOT NULL,
            key_hash BLOB NOT NULL,
            document TEXT NOT NULL,
            evidence TEXT NOT NULL,
            embedding BLOB NOT NULL,
            response BLOB NOT NULL,
            PRIMARY KEY (namespace, key_hash)
        )",
        "PRAGMA user_version = 1",
    ] {
        let created = sqlx::query(statement).execute(&mut *transaction).await;
        created.map_err(store_error)?;
    }
    transaction.commit().await.map_err(store_error)
}

async fn remove(connection: &mut SqliteConnection, ids: &[EntryId]) -> Result<()> {
    if ids.is_empty() {
        return Ok(());
    }
    let mut transaction = connection.begin().await.map_err(store_error)?;
    for id in ids {
        sqlx::query("DELETE FROM entries WHERE id = ?")
            .bind(id.0.to_be_bytes().to_vec())
            .execute(&mut *transaction)
            .await
            .map_err(store_error)?;
    }
    transaction.commit().await.map_err(store_error)
}

fn read(row: &SqliteRow) -> Result<CacheEntry> {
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
        embedding: decode_vector(bytes("embedding")?)?,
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
impl VectorStore for SqliteStore {
    async fn upsert(&self, entry: CacheEntry) -> Result<()> {
        check_finite(&entry.embedding)?;
        let mut connection = self.connection.lock().await;
        sqlx::query("INSERT OR REPLACE INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)")
            .bind(entry.id.0.to_be_bytes().to_vec())
            .bind(entry.namespace.0.to_vec())
            .bind(entry.key_hash.to_vec())
            .bind(to_json(&Document::of(&entry))?)
            .bind(to_json(&entry.evidence)?)
            .bind(encode_vector(&entry.embedding))
            .bind(entry.response.clone())
            .execute(&mut *connection)
            .await
            .map_err(store_error)?;
        let dropped = self.memory.insert(entry)?;
        remove(&mut connection, &dropped).await
    }

    async fn search(&self, ns: &Namespace, vector: &[f32], k: usize) -> Result<Vec<Candidate>> {
        self.memory.search(ns, vector, k).await
    }

    async fn get_exact(&self, ns: &Namespace, key_hash: &[u8; 32]) -> Result<Option<CacheEntry>> {
        self.memory.get_exact(ns, key_hash).await
    }

    async fn delete(&self, filter: DeleteFilter) -> Result<u64> {
        self.remove_where(|entry| matches(&filter, entry)).await
    }

    async fn record_feedback(
        &self,
        tenant_hash: &[u8; 32],
        id: EntryId,
        fb: Feedback,
    ) -> Result<bool> {
        let mut connection = self.connection.lock().await;
        if !self.memory.record_feedback(tenant_hash, id, fb).await? {
            return Ok(false);
        }
        let Some(evidence) = self.memory.evidence(id)? else {
            return Ok(false);
        };
        sqlx::query("UPDATE entries SET evidence = ? WHERE id = ?")
            .bind(to_json(&evidence)?)
            .bind(id.0.to_be_bytes().to_vec())
            .execute(&mut *connection)
            .await
            .map_err(store_error)?;
        Ok(true)
    }

    async fn purge_expired(&self) -> Result<u64> {
        let now = self.memory.now();
        self.remove_where(|entry| entry.is_expired(now)).await
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::conformance;

    /// A database path that is removed when the test ends.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let name = format!(
                "veracache-{}-{}.db",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::SeqCst)
            );
            Self(std::env::temp_dir().join(name))
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            for suffix in ["", "-wal", "-shm"] {
                let _ = std::fs::remove_file(format!("{}{suffix}", self.0.display()));
            }
        }
    }

    async fn open(file: &TempFile) -> Result<SqliteStore> {
        SqliteStore::open(&file.0, MemoryStore::new()).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn passes_conformance() {
        let files = std::sync::Mutex::new(Vec::new());
        conformance::run(async |clock| {
            let file = TempFile::new();
            let store = SqliteStore::open(&file.0, MemoryStore::with_clock(clock)).await;
            files.lock().unwrap().push(file);
            store.unwrap()
        })
        .await;
    }

    #[tokio::test]
    async fn entries_survive_a_restart_unchanged() {
        let file = TempFile::new();
        let (kept, deleted) = (conformance::full_entry(1), conformance::full_entry(2));
        let wrong = Feedback {
            correct: false,
            score: 0.9,
        };
        let before = {
            let store = open(&file).await.unwrap();
            store.upsert(kept.clone()).await.unwrap();
            store.upsert(deleted.clone()).await.unwrap();
            let recorded = store.record_feedback(&kept.tenant_hash, kept.id, wrong);
            assert!(recorded.await.unwrap());
            let filter = DeleteFilter {
                tag: Some(deleted.tags[0].clone()),
                ..DeleteFilter::default()
            };
            assert_eq!(store.delete(filter).await.unwrap(), 1);
            let entry = store.get_exact(&kept.namespace, &kept.key_hash).await;
            entry.unwrap().unwrap()
        };
        assert_eq!(before.evidence.len(), 1);

        let store = open(&file).await.unwrap();
        let after = store.get_exact(&kept.namespace, &kept.key_hash).await;
        assert_eq!(after.unwrap(), Some(before));
        let found = store.search(&kept.namespace, &kept.embedding, 5).await;
        assert_eq!(found.unwrap().len(), 1, "the deleted entry stays deleted");
    }

    #[tokio::test]
    async fn entries_dropped_for_room_leave_the_file() {
        let file = TempFile::new();
        {
            let memory = MemoryStore::new().with_max_entries(2);
            let store = SqliteStore::open(&file.0, memory).await.unwrap();
            for id in 1..=4 {
                store.upsert(conformance::full_entry(id)).await.unwrap();
            }
        }
        let store = open(&file).await.unwrap();
        assert_eq!(store.memory.ids_where(|_| true).unwrap().len(), 2);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn parallel_writes_leave_the_file_and_memory_equal() {
        let file = TempFile::new();
        let store = Arc::new(open(&file).await.unwrap());
        let stored = conformance::full_entry(1);
        for round in 0..50 {
            let writers = (0..8).map(|writer| {
                let (store, mut entry) = (store.clone(), stored.clone());
                entry.response = vec![round, writer];
                tokio::spawn(async move { store.upsert(entry).await })
            });
            for writer in writers.collect::<Vec<_>>() {
                writer.await.unwrap().unwrap();
            }
            let in_memory = store.get_exact(&stored.namespace, &stored.key_hash).await;
            let mut connection = store.connection.lock().await;
            let in_file = sqlx::query("SELECT response FROM entries");
            let in_file = in_file.fetch_one(&mut *connection).await.unwrap();
            assert_eq!(
                in_file.get::<Vec<u8>, _>(0),
                in_memory.unwrap().unwrap().response
            );
        }
    }

    #[tokio::test]
    async fn a_failed_write_changes_neither_the_file_nor_memory() {
        let file = TempFile::new();
        let (kept, refused) = (conformance::full_entry(1), conformance::full_entry(2));
        let holds = async |store: &SqliteStore, entry: &CacheEntry| {
            let found = store.get_exact(&entry.namespace, &entry.key_hash).await;
            found.unwrap().is_some()
        };
        {
            let store = open(&file).await.unwrap();
            store.upsert(kept.clone()).await.unwrap();
            // Every write now fails, as on a full disk.
            let read_only = async |statement: &'static str| {
                let mut connection = store.connection.lock().await;
                let done = sqlx::query(statement).execute(&mut *connection).await;
                done.unwrap();
            };
            read_only("PRAGMA query_only = ON").await;
            assert!(store.upsert(refused.clone()).await.is_err());
            let everything = DeleteFilter {
                namespace: Some(kept.namespace),
                ..DeleteFilter::default()
            };
            assert!(store.delete(everything).await.is_err());
            assert!(holds(&store, &kept).await && !holds(&store, &refused).await);

            read_only("PRAGMA query_only = OFF").await;
            store.upsert(refused.clone()).await.unwrap();
        }
        let store = open(&file).await.unwrap();
        assert!(holds(&store, &kept).await && holds(&store, &refused).await);
    }

    #[tokio::test]
    async fn a_file_that_is_not_a_database_is_refused_and_left_alone() {
        let file = TempFile::new();
        let notes = "something else ".repeat(500);
        std::fs::write(&file.0, &notes).unwrap();
        assert!(open(&file).await.is_err());
        assert_eq!(std::fs::read_to_string(&file.0).unwrap(), notes);
    }

    #[tokio::test]
    async fn a_second_process_is_kept_out() {
        let file = TempFile::new();
        let first = open(&file).await.unwrap();
        first.upsert(conformance::full_entry(1)).await.unwrap();
        assert!(open(&file).await.is_err());
    }

    #[tokio::test]
    async fn unreadable_rows_are_skipped_and_other_formats_refused() {
        let file = TempFile::new();
        {
            let store = open(&file).await.unwrap();
            store.upsert(conformance::full_entry(1)).await.unwrap();
            store.upsert(conformance::full_entry(2)).await.unwrap();
            let mut connection = store.connection.lock().await;
            let broken = "UPDATE entries SET document = '{}' WHERE rowid = 1";
            sqlx::query(broken).execute(&mut *connection).await.unwrap();
        }
        {
            let store = open(&file).await.unwrap();
            assert_eq!(store.memory.ids_where(|_| true).unwrap().len(), 1);
            let mut connection = store.connection.lock().await;
            let newer = "PRAGMA user_version = 99";
            sqlx::query(newer).execute(&mut *connection).await.unwrap();
        }
        let error = open(&file).await.err().unwrap().to_string();
        assert!(error.contains("format 99"), "{error}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn only_the_owner_can_read_the_files() {
        use std::os::unix::fs::PermissionsExt;
        let file = TempFile::new();
        let store = open(&file).await.unwrap();
        store.upsert(conformance::full_entry(1)).await.unwrap();
        for suffix in ["", "-wal"] {
            let path = format!("{}{suffix}", file.0.display());
            let mode = std::fs::metadata(path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "{suffix}");
        }
    }
}
