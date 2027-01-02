//! Behavior every [`VectorStore`] backend must satisfy.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use veracache_core::{
    CacheEntry, DeleteFilter, EntryId, Evidence, Feedback, Namespace, ResponseMeta, VectorStore,
};

use crate::Clock;

const NS_A: Namespace = Namespace([1; 32]);
const NS_B: Namespace = Namespace([2; 32]);
const TENANT: [u8; 32] = [7; 32];
const OTHER_TENANT: [u8; 32] = [8; 32];
const WRONG: Feedback = Feedback {
    correct: false,
    score: 0.91,
};
const CORRECT: Feedback = Feedback {
    correct: true,
    score: 0.95,
};

/// A clock tests can move forward.
struct TestClock(Arc<AtomicU64>);

impl TestClock {
    fn new() -> (Self, Clock) {
        let seconds = Arc::new(AtomicU64::new(1_000));
        let reader = seconds.clone();
        let clock: Clock =
            Arc::new(move || UNIX_EPOCH + Duration::from_secs(reader.load(Ordering::SeqCst)));
        (Self(seconds), clock)
    }

    fn set(&self, seconds: u64) {
        self.0.store(seconds, Ordering::SeqCst);
    }
}

fn at(seconds: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(seconds)
}

fn entry(id: u8, namespace: Namespace, embedding: Vec<f32>) -> CacheEntry {
    CacheEntry {
        id: EntryId(id.into()),
        namespace,
        tenant_hash: TENANT,
        key_hash: [id; 32],
        prompt_text: Some(format!("prompt {id}")),
        analyzed: None,
        embedding,
        response: vec![id],
        response_meta: ResponseMeta::default(),
        created_at: at(1_000),
        ttl: None,
        tags: Vec::new(),
        version: None,
        evidence: Vec::new(),
    }
}

/// An entry with every field set, for checking that a store keeps them all.
#[cfg(any(feature = "pgvector", feature = "redis", feature = "sqlite"))]
pub fn full_entry(id: u8) -> CacheEntry {
    use veracache_core::{Analyzed, LanguageCheck};
    CacheEntry {
        analyzed: Some(Analyzed {
            text: "Q3 \u{0} \"naïve\" 日本".into(),
            feature_version: 2,
            numbers: vec!["q3".into()],
            language: LanguageCheck::TooFewEnglishWords {
                english: 1,
                foreign: 2,
                words: 3,
            },
            ..Analyzed::default()
        }),
        response: vec![0, 159, 146, 150, id],
        response_meta: ResponseMeta {
            model: "m".into(),
            finish_reason: "stop".into(),
            prompt_tokens: Some(7),
            completion_tokens: None,
        },
        created_at: SystemTime::now(),
        ttl: Some(Duration::MAX),
        tags: vec![format!("tag, {id}"), "Ünï-{code}|*".into()],
        version: Some("v1 (beta)".into()),
        ..entry(id, NS_A, vec![0.6, -0.8])
    }
}

/// Runs every check, giving each a fresh store from `make`.
pub async fn run<S: VectorStore + 'static>(make: impl AsyncFn(Clock) -> S) {
    let fresh = || TestClock::new().1;

    exact_is_scoped_to_namespace(&make(fresh()).await).await;
    upsert_replaces_by_key_hash(&make(fresh()).await).await;
    search_is_scoped_ordered_and_limited(&make(fresh()).await).await;
    search_rejects_dimension_mismatch(&make(fresh()).await).await;
    delete_by_each_field(&make).await;
    empty_delete_filter_matches_nothing(&make(fresh()).await).await;
    #[cfg(any(feature = "pgvector", feature = "redis", feature = "sqlite"))]
    every_field_is_kept(&make(fresh()).await).await;
    feedback_accumulates_by_level(&make(fresh()).await).await;
    feedback_is_scoped_to_the_tenant(&make(fresh()).await).await;

    let (time, clock) = TestClock::new();
    purge_removes_only_expired_entries(&make(clock).await, &time).await;

    let (time, clock) = TestClock::new();
    expired_entries_are_never_returned(&make(clock).await, &time).await;

    let (time, clock) = TestClock::new();
    expired_entries_do_not_crowd_out_live_ones(&make(clock).await, &time).await;

    for seed in 1..=3 {
        let (time, clock) = TestClock::new();
        random_calls_match_a_plain_list(&make(clock).await, &time, seed).await;
    }
    callers_can_store_the_same_new_entry_at_once(Arc::new(make(fresh()).await)).await;
    parallel_calls_never_fail_or_mix_entries(Arc::new(make(fresh()).await)).await;
}

/// Numbers that look random but are the same in every run.
struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// A number below `limit`.
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) % limit
    }
}

/// The entry stored under `key`. Its id follows from its place, as the cache's
/// ids do.
fn entry_at(namespace: Namespace, key: u8) -> CacheEntry {
    let id = u128::from(namespace.0[0]) * 1_000 + u128::from(key);
    let angle = f32::from(key) * 0.1;
    CacheEntry {
        id: EntryId(id),
        ..entry(key, namespace, vec![angle.cos(), angle.sin()])
    }
}

/// Makes random calls on a store and on a plain list of entries, and compares
/// every answer.
async fn random_calls_match_a_plain_list(store: &impl VectorStore, time: &TestClock, seed: u64) {
    let mut random = Random::new(seed);
    let mut list: Vec<CacheEntry> = Vec::new();
    let mut now = 1_000;
    for step in 0..500 {
        let place = format!("seed {seed}, step {step}");
        let namespace = [NS_A, NS_B][random.below(2) as usize];
        let key = random.below(12) as u8;
        match random.below(10) {
            0..=3 => {
                let mut new = entry_at(namespace, key);
                let angle = random.below(600) as f32 * 0.01;
                new.embedding = vec![angle.cos(), angle.sin()];
                new.response = vec![random.below(256) as u8; random.below(4) as usize];
                new.tenant_hash = [TENANT, OTHER_TENANT][random.below(2) as usize];
                new.created_at = at(now);
                // Long enough for a store that also expires entries itself.
                let ttl = 1_000 * (1 + random.below(3));
                new.ttl = (random.below(3) > 0).then(|| Duration::from_secs(ttl));
                new.tags = (0..random.below(3)).map(|n| format!("t{n}")).collect();
                new.version = (random.below(2) == 0).then(|| "v1".into());
                list.retain(|old| old.id != new.id);
                list.push(new.clone());
                store.upsert(new).await.unwrap();
            }
            4..=5 => {
                let angle = random.below(600) as f32 * 0.01;
                let vector = [angle.cos(), angle.sin()];
                let k = random.below(8) as usize;
                let found = store.search(&namespace, &vector, k).await.unwrap();
                let live = list.iter().filter(|e| e.namespace == namespace);
                let live = live.filter(|e| !e.is_expired(at(now)));
                let mut scores: Vec<_> = live
                    .map(|e| e.embedding[0] * vector[0] + e.embedding[1] * vector[1])
                    .collect();
                scores.sort_by(|a, b| b.total_cmp(a));
                scores.truncate(k);
                assert_eq!(found.len(), scores.len(), "{place}");
                for (found, score) in found.iter().zip(scores) {
                    assert!((found.score - score).abs() < 1e-5, "{place}");
                    assert!(list.contains(&found.entry), "{place}");
                }
            }
            6 => {
                let id = entry_at(namespace, key).id;
                let report = [CORRECT, WRONG][random.below(2) as usize];
                let known = list.iter_mut().find(|entry| {
                    entry.id == id && entry.tenant_hash == TENANT && !entry.is_expired(at(now))
                });
                let recorded = store.record_feedback(&TENANT, id, report).await;
                assert_eq!(recorded.unwrap(), known.is_some(), "{place}");
                if let Some(known) = known {
                    Evidence::record(&mut known.evidence, report);
                }
            }
            7 if random.below(3) == 0 => {
                let mut filter = DeleteFilter::default();
                match random.below(4) {
                    0 => filter.created_before = Some(at(now.saturating_sub(1_500))),
                    1 => filter.tag = Some("t1".into()),
                    2 => (filter.version, filter.tag) = (Some("v1".into()), Some("t0".into())),
                    _ => (filter.namespace, filter.version) = (Some(NS_B), Some("v1".into())),
                }
                let before = list.len();
                list.retain(|entry| !crate::memory::matches(&filter, entry));
                let deleted = store.delete(filter.clone()).await.unwrap();
                assert_eq!(deleted as usize, before - list.len(), "{place}: {filter:?}");
            }
            8 if random.below(4) == 0 => {
                let before = list.len();
                list.retain(|entry| !entry.is_expired(at(now)));
                let purged = store.purge_expired().await.unwrap();
                assert_eq!(purged as usize, before - list.len(), "{place}");
            }
            9 => {
                now += random.below(1_000);
                time.set(now);
            }
            _ => {}
        }
        let expected = list
            .iter()
            .find(|e| e.id == entry_at(namespace, key).id && !e.is_expired(at(now)));
        let found = store.get_exact(&namespace, &[key; 32]).await.unwrap();
        assert_eq!(found.as_ref(), expected, "{place}");
    }
}

/// Callers who miss on the same question at once all store its answer.
async fn callers_can_store_the_same_new_entry_at_once<S: VectorStore + 'static>(store: Arc<S>) {
    for key in 0..=u8::MAX {
        let callers = [(); 8].map(|()| {
            let store = store.clone();
            tokio::spawn(async move { store.upsert(entry_at(NS_A, key)).await })
        });
        for caller in callers {
            let stored = caller.await.unwrap();
            stored.unwrap_or_else(|error| panic!("entry {key}: {error}"));
        }
    }
    let found = store.search(&NS_A, &[1.0, 0.0], 1_000).await.unwrap();
    assert_eq!(found.len(), 256, "one entry for each key");
}

/// Several tasks change and read the same few entries at the same time.
async fn parallel_calls_never_fail_or_mix_entries<S: VectorStore + 'static>(store: Arc<S>) {
    const KEYS: u64 = 10;
    let check = |found: &CacheEntry, namespace: Namespace| {
        assert_eq!(found.namespace, namespace);
        assert_eq!(found.response[0], found.key_hash[0], "parts of two entries");
        assert_eq!(found.response[1], namespace.0[0], "parts of two entries");
    };
    let workers: Vec<_> = (1..=8)
        .map(|worker: u64| {
            let store = store.clone();
            tokio::spawn(async move {
                let mut random = Random::new(worker);
                for _ in 0..60 {
                    let namespace = [NS_A, NS_B][random.below(2) as usize];
                    let mut new = entry_at(namespace, random.below(KEYS) as u8);
                    new.response = vec![new.key_hash[0], namespace.0[0], worker as u8];
                    let (id, key) = (new.id, new.key_hash);
                    store.upsert(new).await.unwrap();
                    if let Some(found) = store.get_exact(&namespace, &key).await.unwrap() {
                        check(&found, namespace);
                    }
                    let found = store.search(&namespace, &[1.0, 0.0], 5).await.unwrap();
                    assert!(!found.is_empty() && found.len() <= 5);
                    found
                        .iter()
                        .for_each(|found| check(&found.entry, namespace));
                    store.record_feedback(&TENANT, id, CORRECT).await.unwrap();
                    store.purge_expired().await.unwrap();
                }
            })
        })
        .collect();
    for worker in workers {
        worker.await.unwrap();
    }
    for namespace in [NS_A, NS_B] {
        let found = store.search(&namespace, &[1.0, 0.0], 100).await.unwrap();
        assert_eq!(found.len() as u64, KEYS, "one entry for each key");
    }
}

async fn expired_entries_do_not_crowd_out_live_ones(store: &impl VectorStore, time: &TestClock) {
    for id in 1..=30u8 {
        let angle = f32::from(id) * 0.01;
        let mut item = entry(id, NS_A, vec![angle.cos(), angle.sin()]);
        if id <= 20 {
            item.ttl = Some(Duration::from_secs(10));
        }
        store.upsert(item).await.unwrap();
    }

    time.set(1_100);
    let found = store.search(&NS_A, &[1.0, 0.0], 5).await.unwrap();
    let ids: Vec<_> = found.iter().map(|c| c.entry.id.0).collect();
    assert_eq!(ids, [21, 22, 23, 24, 25]);
}

/// Checks two stores that share one server.
#[cfg(any(feature = "pgvector", feature = "redis"))]
pub async fn shared_by_two(first: &impl VectorStore, second: &impl VectorStore) {
    let stored = full_entry(1);
    first.upsert(stored.clone()).await.unwrap();
    // Reports that arrive together all count.
    let report = async |store: &dyn VectorStore| {
        for _ in 0..20 {
            let recorded = store.record_feedback(&TENANT, stored.id, WRONG).await;
            assert!(recorded.unwrap());
        }
    };
    tokio::join!(report(first), report(second));
    let found = second.get_exact(&NS_A, &stored.key_hash).await.unwrap();
    assert_eq!(found.unwrap().evidence[0].wrong, 40);
}

/// What a [`Link`] does with traffic.
#[cfg(any(feature = "pgvector", feature = "redis"))]
#[derive(Debug, Clone, Copy, PartialEq)]
enum Traffic {
    Flows,
    /// Connections stay open, but nothing arrives.
    Stops,
    /// Connections close, also new ones.
    Breaks,
}

/// Stands between a store and its server, so that a test can break the network.
#[cfg(any(feature = "pgvector", feature = "redis"))]
pub struct Link {
    /// Where the store connects to.
    pub port: u16,
    traffic: tokio::sync::watch::Sender<Traffic>,
}

#[cfg(any(feature = "pgvector", feature = "redis"))]
impl Link {
    /// Opens a link to a server on this machine.
    pub async fn to(server: u16) -> Self {
        use tokio::net::{TcpListener, TcpStream};
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (traffic, watch) = tokio::sync::watch::channel(Traffic::Flows);
        tokio::spawn(async move {
            while let Ok((mut client, _)) = listener.accept().await {
                let mut watch = watch.clone();
                tokio::spawn(async move {
                    let server = TcpStream::connect(("127.0.0.1", server)).await;
                    let mut server = server.unwrap();
                    let copy = tokio::io::copy_bidirectional(&mut client, &mut server);
                    tokio::pin!(copy);
                    loop {
                        let traffic = *watch.borrow_and_update();
                        tokio::select! {
                            _ = &mut copy, if traffic == Traffic::Flows => return,
                            _ = std::future::ready(()), if traffic == Traffic::Breaks => return,
                            changed = watch.changed() => if changed.is_err() { return },
                        }
                    }
                });
            }
        });
        Self { port, traffic }
    }
}

/// Checks that every call ends when the server cannot be reached, and that the
/// store works again by itself once it can.
#[cfg(any(feature = "pgvector", feature = "redis"))]
pub async fn outlasts_a_broken_network(store: &impl VectorStore, link: &Link) {
    use tokio::time::{sleep, timeout};
    const PATIENCE: Duration = Duration::from_secs(15);
    let stored = entry(1, NS_A, vec![1.0, 0.0]);
    store.upsert(stored.clone()).await.unwrap();
    let version = || DeleteFilter {
        version: Some("none".into()),
        ..Default::default()
    };
    for traffic in [Traffic::Stops, Traffic::Breaks] {
        link.traffic.send_replace(traffic);
        let ended = tokio::join!(
            timeout(PATIENCE, store.get_exact(&NS_A, &stored.key_hash)),
            timeout(PATIENCE, store.search(&NS_A, &[1.0, 0.0], 5)),
            timeout(PATIENCE, store.upsert(stored.clone())),
            timeout(PATIENCE, store.delete(version())),
            timeout(PATIENCE, store.record_feedback(&TENANT, stored.id, WRONG)),
            timeout(PATIENCE, store.purge_expired()),
        );
        let failed = [
            ("get_exact", ended.0.map(|done| done.is_err())),
            ("search", ended.1.map(|done| done.is_err())),
            ("upsert", ended.2.map(|done| done.is_err())),
            ("delete", ended.3.map(|done| done.is_err())),
            ("record_feedback", ended.4.map(|done| done.is_err())),
            ("purge_expired", ended.5.map(|done| done.is_err())),
        ];
        let expected = failed.each_ref().map(|(call, _)| (*call, Ok(true)));
        assert_eq!(
            failed, expected,
            "traffic {traffic:?}: Err is a call that hangs"
        );

        link.traffic.send_replace(Traffic::Flows);
        let recovered = timeout(PATIENCE, async {
            loop {
                match store.get_exact(&NS_A, &stored.key_hash).await {
                    Ok(found) => return found,
                    Err(_) => sleep(Duration::from_millis(100)).await,
                }
            }
        });
        let found = recovered.await.expect("it reconnects by itself");
        assert_eq!(found.map(|entry| entry.id), Some(stored.id), "{traffic:?}");
        store.upsert(stored.clone()).await.unwrap();
    }
}

#[cfg(any(feature = "pgvector", feature = "redis", feature = "sqlite"))]
async fn every_field_is_kept(store: &impl VectorStore) {
    let stored = full_entry(1);
    store.upsert(stored.clone()).await.unwrap();
    let exact = store.get_exact(&NS_A, &stored.key_hash).await.unwrap();
    assert_eq!(exact, Some(stored.clone()));
    let found = store.search(&NS_A, &[0.6, -0.8], 1).await.unwrap();
    assert_eq!(found[0].entry, stored);
    assert!((found[0].score - 1.0).abs() < 1e-5, "{}", found[0].score);

    for tag in ["tag, 9", "tag", "ünï-{code}|*", "*"] {
        let filter = DeleteFilter {
            tag: Some(tag.into()),
            ..Default::default()
        };
        assert_eq!(store.delete(filter).await.unwrap(), 0, "{tag}");
    }
    let filter = DeleteFilter {
        tag: stored.tags.last().cloned(),
        version: stored.version,
        ..Default::default()
    };
    assert_eq!(store.delete(filter).await.unwrap(), 1);
}

async fn exact_is_scoped_to_namespace(store: &impl VectorStore) {
    let stored = entry(1, NS_A, vec![1.0, 0.0]);
    store.upsert(stored.clone()).await.unwrap();

    assert_eq!(
        store.get_exact(&NS_A, &stored.key_hash).await.unwrap(),
        Some(stored.clone())
    );
    assert_eq!(
        store.get_exact(&NS_B, &stored.key_hash).await.unwrap(),
        None
    );
    assert_eq!(store.get_exact(&NS_A, &[9; 32]).await.unwrap(), None);
}

async fn upsert_replaces_by_key_hash(store: &impl VectorStore) {
    let first = entry(1, NS_A, vec![1.0, 0.0]);
    let mut second = entry(2, NS_A, vec![0.0, 1.0]);
    second.key_hash = first.key_hash;
    store.upsert(first.clone()).await.unwrap();
    store.upsert(second.clone()).await.unwrap();

    assert_eq!(
        store.get_exact(&NS_A, &first.key_hash).await.unwrap(),
        Some(second)
    );
    assert_eq!(store.search(&NS_A, &[1.0, 0.0], 5).await.unwrap().len(), 1);
    let recorded = store.record_feedback(&TENANT, first.id, WRONG).await;
    assert!(!recorded.unwrap(), "the replaced entry is gone");
}

async fn search_is_scoped_ordered_and_limited(store: &impl VectorStore) {
    store.upsert(entry(1, NS_A, vec![1.0, 0.0])).await.unwrap();
    store.upsert(entry(2, NS_A, vec![0.0, 1.0])).await.unwrap();
    store.upsert(entry(3, NS_A, vec![0.6, 0.8])).await.unwrap();
    store.upsert(entry(4, NS_B, vec![1.0, 0.0])).await.unwrap();

    let found = store.search(&NS_A, &[0.0, 1.0], 2).await.unwrap();
    let ids: Vec<_> = found.iter().map(|c| c.entry.id).collect();
    assert_eq!(ids, [EntryId(2), EntryId(3)]);
    assert!(found[0].score > found[1].score);

    let empty = Namespace([3; 32]);
    assert!(
        store
            .search(&empty, &[1.0, 0.0], 5)
            .await
            .unwrap()
            .is_empty()
    );
}

async fn search_rejects_dimension_mismatch(store: &impl VectorStore) {
    store.upsert(entry(1, NS_A, vec![1.0, 0.0])).await.unwrap();
    assert!(store.search(&NS_A, &[1.0, 0.0, 0.0], 5).await.is_err());
}

async fn delete_by_each_field<S: VectorStore>(make: &impl AsyncFn(Clock) -> S) {
    let tagged = |store_entry: &mut CacheEntry| {
        store_entry.tags = vec!["tag".into()];
        store_entry.version = Some("v1".into());
        store_entry.created_at = at(500);
    };
    let filters = [
        DeleteFilter {
            namespace: Some(NS_B),
            ..Default::default()
        },
        DeleteFilter {
            tag: Some("tag".into()),
            ..Default::default()
        },
        DeleteFilter {
            version: Some("v1".into()),
            ..Default::default()
        },
        DeleteFilter {
            created_before: Some(at(600)),
            ..Default::default()
        },
    ];

    for filter in filters {
        let store = make(TestClock::new().1).await;
        let kept = entry(1, NS_A, vec![1.0, 0.0]);
        let mut removed = entry(2, NS_B, vec![1.0, 0.0]);
        tagged(&mut removed);
        store.upsert(kept.clone()).await.unwrap();
        store.upsert(removed.clone()).await.unwrap();

        assert_eq!(store.delete(filter.clone()).await.unwrap(), 1, "{filter:?}");
        assert_eq!(
            store.get_exact(&NS_B, &removed.key_hash).await.unwrap(),
            None
        );
        assert!(
            store
                .get_exact(&NS_A, &kept.key_hash)
                .await
                .unwrap()
                .is_some()
        );
    }

    let store = make(TestClock::new().1).await;
    let mut both = entry(1, NS_A, vec![1.0, 0.0]);
    tagged(&mut both);
    store.upsert(both).await.unwrap();
    let mismatch = DeleteFilter {
        namespace: Some(NS_B),
        tag: Some("tag".into()),
        ..Default::default()
    };
    assert_eq!(store.delete(mismatch).await.unwrap(), 0);
}

async fn empty_delete_filter_matches_nothing(store: &impl VectorStore) {
    store.upsert(entry(1, NS_A, vec![1.0, 0.0])).await.unwrap();
    assert_eq!(store.delete(DeleteFilter::default()).await.unwrap(), 0);
}

async fn feedback_accumulates_by_level(store: &impl VectorStore) {
    let stored = entry(1, NS_A, vec![1.0, 0.0]);
    store.upsert(stored.clone()).await.unwrap();
    for feedback in [CORRECT, WRONG, CORRECT] {
        let recorded = store.record_feedback(&TENANT, stored.id, feedback).await;
        assert!(recorded.unwrap());
    }

    let expected = [
        Evidence {
            level: 91,
            correct: 0,
            wrong: 1,
        },
        Evidence {
            level: 95,
            correct: 2,
            wrong: 0,
        },
    ];
    let exact = store.get_exact(&NS_A, &stored.key_hash).await.unwrap();
    assert_eq!(exact.unwrap().evidence, expected);
    let found = store.search(&NS_A, &[1.0, 0.0], 1).await.unwrap();
    assert_eq!(found[0].entry.evidence, expected);

    store.upsert(stored.clone()).await.unwrap();
    let replaced = store.get_exact(&NS_A, &stored.key_hash).await.unwrap();
    assert!(
        replaced.unwrap().evidence.is_empty(),
        "evidence about a replaced response must not carry over"
    );
}

async fn feedback_is_scoped_to_the_tenant(store: &impl VectorStore) {
    let stored = entry(1, NS_A, vec![1.0, 0.0]);
    store.upsert(stored.clone()).await.unwrap();

    let unknown = store.record_feedback(&TENANT, EntryId(99), WRONG).await;
    assert!(!unknown.unwrap());
    let foreign = store.record_feedback(&OTHER_TENANT, stored.id, WRONG).await;
    assert!(!foreign.unwrap());

    let found = store.get_exact(&NS_A, &stored.key_hash).await.unwrap();
    assert!(found.unwrap().evidence.is_empty());
}

async fn purge_removes_only_expired_entries(store: &impl VectorStore, time: &TestClock) {
    let mut expiring = entry(1, NS_A, vec![1.0, 0.0]);
    expiring.ttl = Some(Duration::from_secs(10));
    let mut endless = entry(2, NS_A, vec![1.0, 0.0]);
    endless.ttl = Some(Duration::MAX);
    store.upsert(expiring).await.unwrap();
    store.upsert(endless.clone()).await.unwrap();
    store.upsert(entry(3, NS_B, vec![1.0, 0.0])).await.unwrap();
    assert_eq!(store.purge_expired().await.unwrap(), 0);

    time.set(1_010);
    assert_eq!(store.purge_expired().await.unwrap(), 1);
    assert_eq!(store.purge_expired().await.unwrap(), 0);
    let found = store.search(&NS_A, &[1.0, 0.0], 5).await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].entry.id, endless.id);
}

async fn expired_entries_are_never_returned(store: &impl VectorStore, time: &TestClock) {
    let mut expiring = entry(1, NS_A, vec![1.0, 0.0]);
    expiring.ttl = Some(Duration::from_secs(10));
    store.upsert(expiring.clone()).await.unwrap();
    store.upsert(entry(2, NS_A, vec![1.0, 0.0])).await.unwrap();

    time.set(1_009);
    assert!(
        store
            .get_exact(&NS_A, &expiring.key_hash)
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(store.search(&NS_A, &[1.0, 0.0], 5).await.unwrap().len(), 2);

    time.set(1_010);
    assert_eq!(
        store.get_exact(&NS_A, &expiring.key_hash).await.unwrap(),
        None
    );
    let found = store.search(&NS_A, &[1.0, 0.0], 5).await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].entry.id, EntryId(2));
}
