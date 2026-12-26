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
pub async fn run<S: VectorStore>(make: impl AsyncFn(Clock) -> S) {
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
