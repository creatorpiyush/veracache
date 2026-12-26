//! Counters and latency histograms, in Prometheus text format.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{Value, json};
use veracache::{
    CacheEntry, Candidate, Decision, DeleteFilter, Embedder, EntryId, Feedback, Namespace, Result,
    VectorStore,
};

/// Upper bounds in seconds. The targets are 0.5 ms for an exact lookup, 3 and
/// 10 ms for a semantic one, and 15 ms for a local embedding.
const BUCKETS: [f64; 12] = [
    0.000_1, 0.000_5, 0.001, 0.003, 0.005, 0.01, 0.015, 0.05, 0.1, 0.5, 1.0, 5.0,
];

#[derive(Default)]
struct Histogram {
    buckets: [AtomicU64; BUCKETS.len()],
    count: AtomicU64,
    micros: AtomicU64,
}

impl Histogram {
    fn observe(&self, elapsed: Duration) {
        let seconds = elapsed.as_secs_f64();
        if let Some(bucket) = BUCKETS.iter().position(|bound| seconds <= *bound) {
            self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.micros.fetch_add(micros, Ordering::Relaxed);
    }

    fn write(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut total = 0;
        for (bound, bucket) in BUCKETS.iter().zip(&self.buckets) {
            total += bucket.load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {total}");
        }
        let count = self.count.load(Ordering::Relaxed);
        let sum = self.micros.load(Ordering::Relaxed) as f64 / 1e6;
        let _ = writeln!(
            out,
            "{name}_bucket{{le=\"+Inf\"}} {count}\n{name}_sum {sum}\n{name}_count {count}"
        );
    }
}

/// How a cacheable-endpoint request was answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Served {
    ExactHit,
    SemanticHit,
    Miss,
    Bypass,
}

/// Everything the proxy counts. Totals start at zero with the process.
#[derive(Default)]
pub struct Metrics {
    served: [AtomicU64; 4],
    timeouts: AtomicU64,
    guard_rejects: Mutex<BTreeMap<&'static str, u64>>,
    lookup: Histogram,
    embed: Histogram,
    store: Histogram,
}

impl Metrics {
    pub fn served(&self, how: Served) {
        self.served[how as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn timed_out(&self) {
        self.timeouts.fetch_add(1, Ordering::Relaxed);
    }

    pub fn looked_up(&self, decision: &Decision, elapsed: Duration) {
        self.lookup.observe(elapsed);
        let rejects = decision.candidates.iter().flat_map(|c| &c.rejects);
        let mut counts = self
            .guard_rejects
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for reject in rejects {
            *counts.entry(reject.guard).or_default() += 1;
        }
    }

    fn count(&self, how: Served) -> u64 {
        self.served[how as usize].load(Ordering::Relaxed)
    }

    /// Totals as JSON. `errors` and `refusals` come from the cache.
    pub fn json(&self, errors: u64, refusals: u64) -> Value {
        let exact = self.count(Served::ExactHit);
        let semantic = self.count(Served::SemanticHit);
        let misses = self.count(Served::Miss);
        let lookups = exact + semantic + misses;
        let rejects = self
            .guard_rejects
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        json!({
            "exact_hits": exact,
            "semantic_hits": semantic,
            "misses": misses,
            "bypasses": self.count(Served::Bypass),
            "hit_rate": if lookups == 0 { 0.0 } else { (exact + semantic) as f64 / lookups as f64 },
            "guard_rejects": rejects,
            "language_refusals": refusals,
            "errors": errors + self.timeouts.load(Ordering::Relaxed),
        })
    }

    /// Totals in Prometheus text format.
    pub fn prometheus(&self, errors: u64, refusals: u64) -> String {
        let mut out = String::from(
            "# HELP veracache_requests_total Requests to cached endpoints, by result.\n\
             # TYPE veracache_requests_total counter\n",
        );
        for (how, result, kind) in [
            (Served::ExactHit, "hit", "exact"),
            (Served::SemanticHit, "hit", "semantic"),
            (Served::Miss, "miss", ""),
            (Served::Bypass, "bypass", ""),
        ] {
            let count = self.count(how);
            let _ = writeln!(
                out,
                "veracache_requests_total{{result=\"{result}\",kind=\"{kind}\"}} {count}"
            );
        }
        out.push_str(
            "# HELP veracache_guard_rejects_total Candidates rejected, by guard.\n\
             # TYPE veracache_guard_rejects_total counter\n",
        );
        let rejects = self
            .guard_rejects
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        for (guard, count) in rejects {
            let _ = writeln!(
                out,
                "veracache_guard_rejects_total{{guard=\"{guard}\"}} {count}"
            );
        }
        let errors = errors + self.timeouts.load(Ordering::Relaxed);
        let _ = write!(
            out,
            "# HELP veracache_language_refusals_total Lookups limited to exact matches because the language is not supported.\n\
             # TYPE veracache_language_refusals_total counter\n\
             veracache_language_refusals_total {refusals}\n\
             # HELP veracache_errors_total Cache failures that were served as misses.\n\
             # TYPE veracache_errors_total counter\n\
             veracache_errors_total {errors}\n"
        );
        self.lookup.write(
            &mut out,
            "veracache_lookup_seconds",
            "Time to decide a lookup, embedding included.",
        );
        self.embed.write(
            &mut out,
            "veracache_embed_seconds",
            "Time to embed a prompt that was not already in memory.",
        );
        self.store.write(
            &mut out,
            "veracache_store_seconds",
            "Time for one read or write on the store.",
        );
        out
    }
}

/// Wraps an embedder or store and times its calls.
pub struct Timed<T: ?Sized> {
    pub metrics: Arc<Metrics>,
    pub inner: Arc<T>,
}

#[async_trait]
impl Embedder for Timed<dyn Embedder> {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn dim(&self) -> usize {
        self.inner.dim()
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let started = Instant::now();
        let vectors = self.inner.embed(texts).await;
        self.metrics.embed.observe(started.elapsed());
        vectors
    }
}

impl Timed<dyn VectorStore> {
    async fn time<R>(&self, call: impl Future<Output = R>) -> R {
        let started = Instant::now();
        let result = call.await;
        self.metrics.store.observe(started.elapsed());
        result
    }
}

#[async_trait]
impl VectorStore for Timed<dyn VectorStore> {
    async fn upsert(&self, entry: CacheEntry) -> Result<()> {
        self.time(self.inner.upsert(entry)).await
    }

    async fn search(&self, ns: &Namespace, vector: &[f32], k: usize) -> Result<Vec<Candidate>> {
        self.time(self.inner.search(ns, vector, k)).await
    }

    async fn get_exact(&self, ns: &Namespace, key_hash: &[u8; 32]) -> Result<Option<CacheEntry>> {
        self.time(self.inner.get_exact(ns, key_hash)).await
    }

    async fn delete(&self, filter: DeleteFilter) -> Result<u64> {
        self.inner.delete(filter).await
    }

    async fn record_feedback(
        &self,
        tenant_hash: &[u8; 32],
        id: EntryId,
        fb: Feedback,
    ) -> Result<bool> {
        self.inner.record_feedback(tenant_hash, id, fb).await
    }

    async fn purge_expired(&self) -> Result<u64> {
        self.inner.purge_expired().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_buckets_are_cumulative() {
        let histogram = Histogram::default();
        for micros in [50, 400, 400, 9_000_000] {
            histogram.observe(Duration::from_micros(micros));
        }
        let mut out = String::new();
        histogram.write(&mut out, "x", "help");
        assert!(out.contains("x_bucket{le=\"0.0001\"} 1\n"), "{out}");
        assert!(out.contains("x_bucket{le=\"0.0005\"} 3\n"), "{out}");
        assert!(out.contains("x_bucket{le=\"5\"} 3\n"), "{out}");
        assert!(out.contains("x_bucket{le=\"+Inf\"} 4\n"), "{out}");
        assert!(out.contains("x_sum 9.00085\n"), "{out}");
    }
}
