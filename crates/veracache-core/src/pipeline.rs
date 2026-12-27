use std::collections::{BTreeSet, HashMap};
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use serde_json::Value;

use crate::context::is_system;
use crate::{
    Adaptive, Analyzed, Analyzer, CacheEntry, ChatMessage, ContextMode, DeleteFilter, Embedder,
    EntryId, Error, Feedback, Guard, LanguageCheck, Namespace, NamespaceParts, RejectReason,
    ResponseMeta, Result, VectorStore, context_fingerprint, differing_passages, fold_variants,
    key_hash, normalize, tenant_hash,
};

/// Lookup settings.
#[derive(Debug, Clone, Copy)]
pub struct CacheConfig {
    /// Minimum similarity for a semantic hit.
    pub threshold: f32,
    /// Candidates fetched from vector search.
    pub k: usize,
    /// How prior conversation turns affect caching.
    pub context_mode: ContextMode,
    /// Stores prompt text and guard features. Without them guards cannot run,
    /// so entries only serve exact matches unless `unguarded` is also set.
    pub store_text: bool,
    /// Lets entries stored without text match by similarity alone. This gives
    /// up the protection guards provide. Entries stored with text are still
    /// guarded.
    pub unguarded: bool,
    /// Learns a threshold for each entry from feedback. `None` keeps the
    /// configured thresholds.
    pub adaptive: Option<Adaptive>,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            threshold: 0.88,
            k: 5,
            context_mode: ContextMode::default(),
            store_text: true,
            unguarded: false,
            adaptive: None,
        }
    }
}

/// What identifies a request to the cache.
#[derive(Debug, Clone, Copy)]
pub struct CacheRequest<'a> {
    /// Tenant or user scope.
    pub tenant: &'a str,
    /// Model name.
    pub model: &'a str,
    /// Conversation, ending in the user message.
    pub messages: &'a [ChatMessage],
    /// Tools or function schema. `Value::Null` when absent.
    pub tools: &'a Value,
    /// Response format. `Value::Null` when absent.
    pub response_format: &'a Value,
    /// User-supplied cache version tag.
    pub version_tag: &'a str,
    /// Route, which selects its guards. Take it from server configuration,
    /// never from client input, or a client could turn guards off.
    pub route: &'a str,
}

/// Per-lookup settings. Each one can only make a lookup stricter, so it is safe
/// to fill them in from client input.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LookupOptions {
    /// Skips semantic search.
    pub exact_only: bool,
    /// Raises the threshold. A value below the configured one has no effect.
    pub min_threshold: Option<f32>,
}

/// Optional settings for a stored response.
#[derive(Debug, Clone, Default)]
pub struct SetOptions {
    /// Time to live. `None` means no expiry.
    pub ttl: Option<Duration>,
    /// Invalidation tags.
    pub tags: Vec<String>,
    /// Invalidation version.
    pub version: Option<String>,
}

/// A cached response accepted for a request.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// The stored entry.
    pub entry: CacheEntry,
    /// Similarity to the query, as in [`CandidateTrace::score`]. 1.0 for an exact hit.
    pub score: f32,
    /// Whether the hit came from the exact path.
    pub exact: bool,
}

/// The result of [`Cache::decide_with`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lookup {
    /// How the decision was reached.
    pub decision: Decision,
    /// The entry to serve. `None` means call upstream.
    pub hit: Option<Hit>,
    /// On a miss with adaptive thresholds, the entries that passed every guard
    /// and were only not similar enough. Compare their responses with
    /// upstream's and report each result through [`Cache::feedback`]. Without
    /// such reports a threshold never relaxes.
    pub near_misses: Vec<Hit>,
}

/// What one candidate went through during a lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateTrace {
    /// The candidate's entry.
    pub id: EntryId,
    /// Similarity to the query. If guards ran, it is the lowest one among the whole
    /// prompts and the [passages](differing_passages) in which they differ.
    pub score: f32,
    /// Similarity this candidate needed.
    pub threshold: f32,
    /// Every guard rejection. Empty if guards did not run or all passed.
    pub rejects: Vec<RejectReason>,
    /// Whether this candidate became the hit.
    pub accepted: bool,
}

/// How a lookup ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The conversation is not cacheable.
    Bypassed,
    /// The exact path hit, so no guard ran.
    ExactHit,
    /// A candidate passed the threshold and every guard.
    SemanticHit,
    /// Nothing survived.
    Miss,
    /// A cache failure, turned into a miss.
    Failed(String),
    /// The query's language is not supported, so only the exact path ran.
    /// No setting relaxes this: supporting a language means shipping its
    /// analyzer.
    Unsupported(LanguageCheck),
}

/// The record of one lookup. Holds no response bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    /// Similarity threshold, before anything learned for one entry.
    pub threshold: f32,
    /// Candidates from vector search, best score first.
    pub candidates: Vec<CandidateTrace>,
    /// How the lookup ended.
    pub outcome: Outcome,
}

struct Key {
    namespace: Namespace,
    key_hash: [u8; 32],
    normalized: String,
}

/// The lookup pipeline. A cache failure is a miss, never a failed request.
pub struct Cache {
    embedder: Arc<dyn Embedder>,
    store: Arc<dyn VectorStore>,
    analyzer: Arc<dyn Analyzer>,
    guards: Vec<Arc<dyn Guard>>,
    route_guards: HashMap<String, Vec<Arc<dyn Guard>>>,
    route_thresholds: HashMap<String, f32>,
    config: CacheConfig,
    errors: AtomicU64,
    language_refusals: AtomicU64,
}

impl Cache {
    /// Creates a cache from its parts.
    pub fn new(
        embedder: Arc<dyn Embedder>,
        store: Arc<dyn VectorStore>,
        analyzer: Arc<dyn Analyzer>,
        guards: Vec<Arc<dyn Guard>>,
        config: CacheConfig,
    ) -> Self {
        Self {
            embedder,
            store,
            analyzer,
            guards,
            route_guards: HashMap::new(),
            route_thresholds: HashMap::new(),
            config,
            errors: AtomicU64::new(0),
            language_refusals: AtomicU64::new(0),
        }
    }

    /// Replaces the guards for one route. Other routes keep the default list,
    /// so an unknown route is never less guarded than the default.
    pub fn with_route_guards(
        mut self,
        route: impl Into<String>,
        guards: Vec<Arc<dyn Guard>>,
    ) -> Self {
        self.route_guards.insert(route.into(), guards);
        self
    }

    /// Replaces the threshold for one route.
    pub fn with_route_threshold(mut self, route: impl Into<String>, threshold: f32) -> Self {
        self.route_thresholds.insert(route.into(), threshold);
        self
    }

    /// Looks up a request. `None` means call upstream.
    pub async fn get(&self, request: &CacheRequest<'_>) -> Option<Hit> {
        self.decide(request).await.1
    }

    /// Looks up a request and reports how the decision was reached.
    pub async fn decide(&self, request: &CacheRequest<'_>) -> (Decision, Option<Hit>) {
        let lookup = self.decide_with(request, LookupOptions::default()).await;
        (lookup.decision, lookup.hit)
    }

    /// Like [`Cache::decide`], with settings for this lookup only.
    pub async fn decide_with(&self, request: &CacheRequest<'_>, options: LookupOptions) -> Lookup {
        let lookup = self.run(request, options).await;
        let decision = &lookup.decision;
        tracing::debug!(
            target: "veracache::decision",
            threshold = decision.threshold,
            outcome = ?decision.outcome,
            candidates = ?decision.candidates,
            "lookup",
        );
        lookup
    }

    async fn run(&self, request: &CacheRequest<'_>, options: LookupOptions) -> Lookup {
        let configured = self.route_thresholds.get(request.route);
        let configured = *configured.unwrap_or(&self.config.threshold);
        let mut lookup = Lookup {
            decision: Decision {
                threshold: at_least(configured, options),
                candidates: Vec::new(),
                outcome: Outcome::Bypassed,
            },
            hit: None,
            near_misses: Vec::new(),
        };
        let Some(key) = self.key(request) else {
            return lookup;
        };
        let searched = self.search(&key, request.route, configured, options, &mut lookup);
        if let Err(error) = searched.await {
            self.errors.fetch_add(1, Ordering::Relaxed);
            lookup.decision.outcome = Outcome::Failed(error.to_string());
        }
        lookup
    }

    /// Stores an upstream response. Uncacheable conversations are skipped.
    pub async fn set(
        &self,
        request: &CacheRequest<'_>,
        response: Vec<u8>,
        response_meta: ResponseMeta,
        options: SetOptions,
    ) {
        let Some(key) = self.key(request) else {
            return;
        };
        if self
            .store_entry(key, request.tenant, response, response_meta, options)
            .await
            .is_err()
        {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records whether an entry's response was correct for a query that scored
    /// `feedback.score` against it. Returns false if `tenant` has no such entry.
    pub async fn feedback(&self, tenant: &str, id: EntryId, feedback: Feedback) -> Result<bool> {
        self.store
            .record_feedback(&tenant_hash(tenant), id, feedback)
            .await
    }

    /// Deletes matching entries and returns how many were removed.
    pub async fn delete(&self, filter: DeleteFilter) -> Result<u64> {
        self.store.delete(filter).await
    }

    /// Deletes expired entries to reclaim space, and returns how many.
    pub async fn purge_expired(&self) -> Result<u64> {
        self.store.purge_expired().await
    }

    /// Counts failures that were turned into misses or skipped stores.
    pub fn error_count(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    /// The id an entry stored for `request` has, so callers can tie candidates
    /// in a decision record back to their own records. `None` if the request
    /// is not cacheable.
    pub fn entry_id(&self, request: &CacheRequest<'_>) -> Option<EntryId> {
        self.key(request).map(|key| entry_id(&key))
    }

    /// Counts lookups whose query language was unsupported, so only the exact
    /// path ran.
    pub fn language_refusals(&self) -> u64 {
        self.language_refusals.load(Ordering::Relaxed)
    }

    fn key(&self, request: &CacheRequest<'_>) -> Option<Key> {
        let context = context_fingerprint(request.messages, self.config.context_mode)?;
        let prompt = request.messages.iter().rev().find(|m| !is_system(m))?;
        let system_prompt = request
            .messages
            .iter()
            .filter(|m| is_system(m))
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        let namespace = NamespaceParts {
            tenant: request.tenant,
            model: request.model,
            embedder_id: self.embedder.id(),
            system_prompt: &system_prompt,
            tools: request.tools,
            response_format: request.response_format,
            context_fingerprint: &context,
            version_tag: request.version_tag,
        }
        .build();
        let normalized = normalize(&prompt.content);
        Some(Key {
            namespace,
            key_hash: key_hash(&normalized),
            normalized,
        })
    }

    async fn search(
        &self,
        key: &Key,
        route: &str,
        configured: f32,
        options: LookupOptions,
        lookup: &mut Lookup,
    ) -> Result<()> {
        let decision = &mut lookup.decision;
        if let Some(entry) = self.store.get_exact(&key.namespace, &key.key_hash).await? {
            decision.outcome = Outcome::ExactHit;
            lookup.hit = Some(Hit {
                entry,
                score: 1.0,
                exact: true,
            });
            return Ok(());
        }
        decision.outcome = Outcome::Miss;
        if options.exact_only {
            return Ok(());
        }

        let query = self.analyzer.analyze(&key.normalized)?;
        if !query.language.is_supported() {
            self.language_refusals.fetch_add(1, Ordering::Relaxed);
            decision.outcome = Outcome::Unsupported(query.language);
            return Ok(());
        }
        let guards = self.route_guards.get(route).unwrap_or(&self.guards);
        let vector = self
            .embed(slice::from_ref(&key.normalized))
            .await?
            .remove(0);
        let candidates = self
            .store
            .search(&key.namespace, &vector, self.config.k)
            .await?;

        // Everything that needs no embedding comes first, so that one call can embed all
        // passages. To a remote embedder, each call is a round trip.
        let mut checked = Vec::new();
        let mut open = true;
        for candidate in candidates {
            // Most specific first: the entry's own, then its route's, then the
            // global one. A caller can only raise it.
            let learned = self.config.adaptive.map_or(configured, |adaptive| {
                adaptive.threshold(configured, &candidate.entry.evidence)
            });
            let threshold = at_least(learned, options);
            let near = self
                .config
                .adaptive
                .map_or(0.0..0.0, |adaptive| adaptive.floor..learned);
            // None if it was not checked. Such a candidate never passes.
            let mut rejects = None;
            let mut passages = Vec::new();
            if open && (near.contains(&candidate.score) || candidate.score >= threshold) {
                let mut reasons = self.rejects(&query, &candidate.entry, guards);
                if let (true, Some(text)) = (reasons.is_empty(), &candidate.entry.prompt_text) {
                    (passages, reasons) = self.passages(&key.normalized, text, guards)?;
                }
                // The first sure hit ends the search.
                open = candidate.score < threshold || !reasons.is_empty() || !passages.is_empty();
                rejects = Some(reasons);
            }
            checked.push((candidate, threshold, near, rejects, passages));
        }

        let texts = checked.iter().flat_map(|(.., passages)| passages.concat());
        let texts = Vec::from_iter(texts.collect::<BTreeSet<_>>());
        if !texts.is_empty() {
            let vectors = self.embed(&texts).await?;
            let vectors: HashMap<_, _> = texts.iter().zip(vectors).collect();
            for (candidate, .., passages) in &mut checked {
                for [query, stored] in &*passages {
                    let pairs = vectors[query].iter().zip(&vectors[stored]);
                    let similarity = pairs.map(|(a, b)| a * b).sum();
                    candidate.score = candidate.score.min(similarity);
                }
            }
            checked.sort_by(|(a, ..), (b, ..)| b.score.total_cmp(&a.score));
        }

        for (candidate, threshold, near, rejects, _) in checked {
            let passed = lookup.hit.is_none() && rejects.as_ref().is_some_and(Vec::is_empty);
            let accepted = passed && candidate.score >= threshold;
            decision.candidates.push(CandidateTrace {
                id: candidate.entry.id,
                score: candidate.score,
                threshold,
                rejects: rejects.unwrap_or_default(),
                accepted,
            });
            let found = Hit {
                entry: candidate.entry,
                score: candidate.score,
                exact: false,
            };
            if accepted {
                decision.outcome = Outcome::SemanticHit;
                lookup.hit = Some(found);
                // There will be no upstream answer to compare them with.
                lookup.near_misses.clear();
            } else if passed && near.contains(&found.score) {
                lookup.near_misses.push(found);
            }
        }
        Ok(())
    }

    // A candidate that cannot be checked is rejected, never assumed safe. All
    // guards run, so the record shows every reason and not only the first.
    fn rejects(
        &self,
        query: &Analyzed,
        entry: &CacheEntry,
        guards: &[Arc<dyn Guard>],
    ) -> Vec<RejectReason> {
        let Some(features) = &entry.analyzed else {
            return vec![RejectReason::new("features", "missing")];
        };
        if features.feature_version != self.analyzer.feature_version() {
            return vec![RejectReason::new("features", "version mismatch")];
        }
        // Guards extract nothing from a language they don't cover, so they
        // would pass it. The entry is still there for exact hits.
        if !features.language.is_supported() {
            return vec![RejectReason::new("language", features.language.to_string())];
        }
        if entry.prompt_text.is_none() {
            return match self.config.unguarded {
                true => Vec::new(),
                false => vec![RejectReason::new("features", "stored without text")],
            };
        }
        conflicts(query, features, guards)
    }

    /// Finds the passages in which two prompts differ, because a text that both share
    /// makes any two prompts similar. Returns those that are left to compare by similarity,
    /// or else the reasons against a hit.
    fn passages(
        &self,
        query: &str,
        stored: &str,
        guards: &[Arc<dyn Guard>],
    ) -> Result<(Vec<[String; 2]>, Vec<RejectReason>)> {
        let mut passages = match differing_passages(query, stored) {
            Ok(passages) => passages,
            Err(reason) => return Ok((Vec::new(), vec![reason])),
        };
        let mut rejects = Vec::new();
        for [query, stored] in &passages {
            let query = self.analyzer.analyze(query)?;
            rejects.extend(conflicts(&query, &self.analyzer.analyze(stored)?, guards));
        }
        if !rejects.is_empty() {
            passages.clear();
        }
        Ok((passages, rejects))
    }

    async fn store_entry(
        &self,
        key: Key,
        tenant: &str,
        response: Vec<u8>,
        response_meta: ResponseMeta,
        options: SetOptions,
    ) -> Result<()> {
        let mut analyzed = self.analyzer.analyze(&key.normalized)?;
        let embedding = self
            .embed(slice::from_ref(&key.normalized))
            .await?
            .remove(0);
        let mut prompt_text = Some(key.normalized.clone());
        if !self.config.store_text {
            prompt_text = None;
            // The language check holds no prompt text, and is needed to keep
            // unsupported languages out of semantic matches.
            analyzed = Analyzed {
                feature_version: analyzed.feature_version,
                language: analyzed.language,
                ..Analyzed::default()
            };
        }
        self.store
            .upsert(CacheEntry {
                id: entry_id(&key),
                namespace: key.namespace,
                tenant_hash: tenant_hash(tenant),
                key_hash: key.key_hash,
                prompt_text,
                analyzed: Some(analyzed),
                embedding,
                response,
                response_meta,
                created_at: SystemTime::now(),
                ttl: options.ttl,
                tags: options.tags,
                version: options.version,
                evidence: Vec::new(),
            })
            .await
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        // To a model, all words in wide or bold letters are the same unknown word.
        let texts: Vec<String> = texts.iter().map(|text| fold_variants(text)).collect();
        let vectors = self.embedder.embed(&texts).await?;
        let dim = self.embedder.dim();
        if vectors.len() != texts.len() || vectors.iter().any(|vector| vector.len() != dim) {
            return Err(Error::Embed("unexpected embedding shape".into()));
        }
        vectors.into_iter().map(unit_vector).collect()
    }
}

/// Why two texts must not share an answer. Guards extract nothing from a language they
/// don't cover, so they would pass it.
fn conflicts(query: &Analyzed, stored: &Analyzed, guards: &[Arc<dyn Guard>]) -> Vec<RejectReason> {
    for side in [query, stored] {
        if !side.language.is_supported() {
            return vec![RejectReason::new("language", side.language.to_string())];
        }
    }
    let conflicts = guards
        .iter()
        .filter_map(|guard| guard.check(query, stored).err());
    conflicts.collect()
}

// f32::max ignores NaN, so a NaN from a caller changes nothing.
fn at_least(threshold: f32, options: LookupOptions) -> f32 {
    threshold.max(options.min_threshold.unwrap_or(threshold))
}

// Stored vectors are normalized so that dot product is cosine similarity.
fn unit_vector(mut vector: Vec<f32>) -> Result<Vec<f32>> {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_normal() {
        return Err(Error::Embed("vector cannot be normalized".into()));
    }
    vector.iter_mut().for_each(|x| *x /= norm);
    Ok(vector)
}

fn entry_id(key: &Key) -> EntryId {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&key.namespace.0);
    hasher.update(&key.key_hash);
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    EntryId(u128::from_le_bytes(id))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    use async_trait::async_trait;
    use serde_json::json;

    use super::*;
    use crate::{Candidate, DeleteFilter, Evidence, Feedback};

    #[derive(Default)]
    struct FakeEmbedder {
        calls: AtomicU64,
        reply: Mutex<Option<Vec<Vec<f32>>>>,
        /// Vectors for texts that contain a word. The first match counts.
        by_word: Mutex<Vec<(&'static str, Vec<f32>)>>,
    }

    #[async_trait]
    impl Embedder for FakeEmbedder {
        fn id(&self) -> &str {
            "fake"
        }

        fn dim(&self) -> usize {
            2
        }

        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(reply) = self.reply.lock().unwrap().clone() {
                return Ok(reply);
            }
            let by_word = self.by_word.lock().unwrap();
            let vector = |text: &String| {
                let known = by_word.iter().find(|(word, _)| text.contains(word));
                known.map_or(vec![3.0, 4.0], |(_, vector)| vector.clone())
            };
            Ok(texts.iter().map(vector).collect())
        }
    }

    /// Search returns every entry in the namespace with a scripted score.
    #[derive(Default)]
    struct FakeStore {
        entries: Mutex<Vec<CacheEntry>>,
        score: Mutex<f32>,
        last_k: Mutex<usize>,
    }

    impl FakeStore {
        fn only_entry(&self) -> CacheEntry {
            let entries = self.entries.lock().unwrap();
            assert_eq!(entries.len(), 1);
            entries[0].clone()
        }

        fn last_entry(&self) -> CacheEntry {
            self.entries.lock().unwrap().last().unwrap().clone()
        }
    }

    #[async_trait]
    impl VectorStore for FakeStore {
        async fn upsert(&self, entry: CacheEntry) -> Result<()> {
            self.entries.lock().unwrap().push(entry);
            Ok(())
        }

        async fn search(&self, ns: &Namespace, _: &[f32], k: usize) -> Result<Vec<Candidate>> {
            *self.last_k.lock().unwrap() = k;
            let score = *self.score.lock().unwrap();
            let entries = self.entries.lock().unwrap();
            Ok(entries
                .iter()
                .filter(|entry| entry.namespace == *ns)
                .map(|entry| Candidate {
                    entry: entry.clone(),
                    score,
                })
                .collect())
        }

        async fn get_exact(&self, ns: &Namespace, key: &[u8; 32]) -> Result<Option<CacheEntry>> {
            let entries = self.entries.lock().unwrap();
            Ok(entries
                .iter()
                .find(|entry| entry.namespace == *ns && entry.key_hash == *key)
                .cloned())
        }

        async fn delete(&self, _: DeleteFilter) -> Result<u64> {
            unimplemented!()
        }

        async fn record_feedback(&self, _: &[u8; 32], _: EntryId, _: Feedback) -> Result<bool> {
            unimplemented!()
        }

        async fn purge_expired(&self) -> Result<u64> {
            unimplemented!()
        }
    }

    #[derive(Default)]
    struct FakeAnalyzer {
        calls: AtomicU64,
        failing: AtomicBool,
        version: AtomicU32,
    }

    impl Analyzer for FakeAnalyzer {
        fn feature_version(&self) -> u32 {
            self.version.load(Ordering::SeqCst)
        }

        fn analyze(&self, text: &str) -> Result<Analyzed> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.failing.load(Ordering::SeqCst) {
                return Err(Error::Analyze("broken".into()));
            }
            // "foreign" in a prompt stands in for a language guards don't cover. A
            // long text around "mixed" hides that it is one, too.
            let is_short = text.split(' ').count() < 10;
            let language = if text.contains("foreign") || is_short && text.contains("mixed") {
                LanguageCheck::NonLatinScript
            } else {
                LanguageCheck::Supported
            };
            Ok(Analyzed {
                text: text.into(),
                feature_version: self.feature_version(),
                language,
                ..Analyzed::default()
            })
        }
    }

    /// Vetoes candidates whose text contains `word`, and records its calls.
    struct VetoWord {
        word: &'static str,
        seen: Mutex<Vec<(String, String)>>,
    }

    impl VetoWord {
        fn new(word: &'static str) -> Arc<Self> {
            Arc::new(Self {
                word,
                seen: Mutex::default(),
            })
        }
    }

    impl Guard for VetoWord {
        fn name(&self) -> &'static str {
            "veto_word"
        }

        fn check(
            &self,
            query: &Analyzed,
            candidate: &Analyzed,
        ) -> std::result::Result<(), RejectReason> {
            let pair = (query.text.clone(), candidate.text.clone());
            self.seen.lock().unwrap().push(pair);
            if candidate.text.contains(self.word) {
                return Err(RejectReason::new(self.name(), self.word));
            }
            Ok(())
        }
    }

    struct Harness {
        cache: Cache,
        embedder: Arc<FakeEmbedder>,
        store: Arc<FakeStore>,
        analyzer: Arc<FakeAnalyzer>,
    }

    impl Harness {
        fn new(config: CacheConfig) -> Self {
            Self::guarded(config, Vec::new())
        }

        fn guarded(config: CacheConfig, guards: Vec<Arc<dyn Guard>>) -> Self {
            let embedder = Arc::new(FakeEmbedder::default());
            let store = Arc::new(FakeStore::default());
            let analyzer = Arc::new(FakeAnalyzer::default());
            let cache = Cache::new(
                embedder.clone(),
                store.clone(),
                analyzer.clone(),
                guards,
                config,
            );
            Self {
                cache,
                embedder,
                store,
                analyzer,
            }
        }

        fn analyze_calls(&self) -> u64 {
            self.analyzer.calls.load(Ordering::SeqCst)
        }

        fn embed_calls(&self) -> u64 {
            self.embedder.calls.load(Ordering::SeqCst)
        }

        fn reply_with(&self, vectors: Vec<Vec<f32>>) {
            *self.embedder.reply.lock().unwrap() = Some(vectors);
        }

        async fn set(&self, request: &CacheRequest<'_>) {
            self.cache
                .set(
                    request,
                    b"answer".to_vec(),
                    ResponseMeta::default(),
                    SetOptions::default(),
                )
                .await;
        }
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    fn request<'a>(messages: &'a [ChatMessage]) -> CacheRequest<'a> {
        CacheRequest {
            tenant: "tenant",
            model: "model",
            messages,
            tools: &Value::Null,
            response_format: &Value::Null,
            version_tag: "",
            route: "",
        }
    }

    #[test]
    fn default_config_matches_the_spec() {
        let config = CacheConfig::default();
        assert_eq!(config.threshold, 0.88);
        assert_eq!(config.k, 5);
        assert_eq!(config.context_mode, ContextMode::SingleTurn);
    }

    #[tokio::test]
    async fn exact_hit_makes_no_embed_call() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "hello")];
        harness.set(&request(&messages)).await;
        assert_eq!(harness.embed_calls(), 1);

        let hit = harness.cache.get(&request(&messages)).await.unwrap();

        assert!(hit.exact);
        assert_eq!(hit.score, 1.0);
        assert_eq!(harness.embed_calls(), 1);
    }

    #[tokio::test]
    async fn case_difference_is_not_an_exact_hit() {
        let harness = Harness::new(CacheConfig::default());
        let stored = [msg("user", "Turkey")];
        harness.set(&request(&stored)).await;
        *harness.store.score.lock().unwrap() = 0.95;

        let query = [msg("user", "turkey")];
        let hit = harness.cache.get(&request(&query)).await.unwrap();

        assert!(!hit.exact);
        assert_eq!(hit.score, 0.95);
        assert_eq!(harness.embed_calls(), 2);
    }

    #[tokio::test]
    async fn threshold_is_inclusive() {
        let harness = Harness::new(CacheConfig {
            threshold: 0.8,
            ..CacheConfig::default()
        });
        let stored = [msg("user", "stored")];
        let query = [msg("user", "query")];
        harness.set(&request(&stored)).await;

        *harness.store.score.lock().unwrap() = 0.8;
        assert!(harness.cache.get(&request(&query)).await.is_some());

        *harness.store.score.lock().unwrap() = 0.799_999;
        assert_eq!(harness.cache.get(&request(&query)).await, None);
    }

    #[tokio::test]
    async fn searches_with_the_configured_k() {
        let harness = Harness::new(CacheConfig {
            k: 7,
            ..CacheConfig::default()
        });
        let query = [msg("user", "query")];
        harness.cache.get(&request(&query)).await;
        assert_eq!(*harness.store.last_k.lock().unwrap(), 7);
    }

    #[tokio::test]
    async fn bad_embeddings_are_counted_misses() {
        let bad_replies = [
            vec![],
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![vec![1.0, 0.0, 0.0]],
            vec![vec![0.0, 0.0]],
            vec![vec![f32::NAN, 1.0]],
            vec![vec![f32::INFINITY, 1.0]],
        ];
        for (i, reply) in bad_replies.into_iter().enumerate() {
            let harness = Harness::new(CacheConfig::default());
            harness.reply_with(reply);
            let messages = [msg("user", "query")];

            assert_eq!(harness.cache.get(&request(&messages)).await, None, "{i}");
            assert_eq!(harness.cache.error_count(), 1, "{i}");

            harness.set(&request(&messages)).await;
            assert_eq!(harness.cache.error_count(), 2, "{i}");
            assert!(harness.store.entries.lock().unwrap().is_empty(), "{i}");
        }
    }

    #[tokio::test]
    async fn stored_vectors_are_unit_length() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "hello")];
        harness.set(&request(&messages)).await;
        assert_eq!(harness.store.only_entry().embedding, [0.6, 0.8]);
    }

    #[tokio::test]
    async fn set_stores_what_it_was_given() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "  hello\n world ")];
        let meta = ResponseMeta {
            model: "model".into(),
            finish_reason: "stop".into(),
            prompt_tokens: Some(3),
            completion_tokens: Some(4),
        };
        let options = SetOptions {
            ttl: Some(Duration::from_secs(60)),
            tags: vec!["tag".into()],
            version: Some("v1".into()),
        };

        let before = SystemTime::now();
        harness
            .cache
            .set(
                &request(&messages),
                b"answer".to_vec(),
                meta.clone(),
                options,
            )
            .await;

        let entry = harness.store.only_entry();
        assert_eq!(entry.prompt_text.as_deref(), Some("hello world"));
        assert_eq!(entry.key_hash, key_hash("hello world"));
        assert_eq!(entry.response, b"answer");
        assert_eq!(entry.response_meta, meta);
        assert_eq!(entry.ttl, Some(Duration::from_secs(60)));
        assert_eq!(entry.tags, ["tag"]);
        assert_eq!(entry.version.as_deref(), Some("v1"));
        assert!(entry.created_at >= before);
        assert_eq!(entry.tenant_hash, tenant_hash("tenant"));
        assert!(entry.evidence.is_empty());
    }

    #[tokio::test]
    async fn exact_only_lookups_skip_semantic_search() {
        let harness = Harness::new(CacheConfig::default());
        let stored = [msg("user", "hello")];
        harness.set(&request(&stored)).await;
        *harness.store.score.lock().unwrap() = 1.0;
        let options = LookupOptions {
            exact_only: true,
            ..LookupOptions::default()
        };

        let query = [msg("user", "hi")];
        let Lookup { decision, hit, .. } =
            harness.cache.decide_with(&request(&query), options).await;
        assert_eq!((decision.outcome, hit), (Outcome::Miss, None));
        assert_eq!(harness.embed_calls(), 1, "only the store embedded");

        let decision = harness
            .cache
            .decide_with(&request(&stored), options)
            .await
            .decision;
        assert_eq!(decision.outcome, Outcome::ExactHit);
    }

    #[tokio::test]
    async fn a_caller_can_only_raise_the_threshold() {
        let harness = Harness::new(CacheConfig::default());
        harness.set(&request(&[msg("user", "hello")])).await;
        *harness.store.score.lock().unwrap() = 0.90;
        let query = [msg("user", "hi")];
        let cases = [
            (None, 0.88, true),
            (Some(0.5), 0.88, true),
            (Some(-1.0), 0.88, true),
            (Some(f32::NAN), 0.88, true),
            (Some(0.95), 0.95, false),
        ];
        for (min_threshold, applied, hits) in cases {
            let options = LookupOptions {
                min_threshold,
                ..LookupOptions::default()
            };
            let Lookup { decision, hit, .. } =
                harness.cache.decide_with(&request(&query), options).await;
            assert_eq!(decision.threshold, applied, "{min_threshold:?}");
            assert_eq!(hit.is_some(), hits, "{min_threshold:?}");
        }
    }

    #[tokio::test]
    async fn no_text_mode_stores_no_text_and_matches_exactly() {
        let harness = Harness::new(CacheConfig {
            store_text: false,
            ..CacheConfig::default()
        });
        let stored = [msg("user", "secret words")];
        harness.set(&request(&stored)).await;
        let entry = harness.store.only_entry();
        assert_eq!(entry.prompt_text, None);
        assert_eq!(entry.analyzed.unwrap().text, "");
        *harness.store.score.lock().unwrap() = 0.99;

        assert!(harness.cache.get(&request(&stored)).await.is_some());
        let query = [msg("user", "hi")];
        let (decision, hit) = harness.cache.decide(&request(&query)).await;
        assert_eq!(hit, None);
        assert_eq!(
            decision.candidates[0].rejects[0].detail,
            "stored without text"
        );
    }

    #[tokio::test]
    async fn unguarded_matching_is_only_for_entries_without_text() {
        let config = |store_text| CacheConfig {
            store_text,
            unguarded: true,
            ..CacheConfig::default()
        };
        let query = [msg("user", "hi")];
        for (store_text, prompt, hits) in [
            (false, "veto me", true),
            (true, "veto me", false),
            // No setting relaxes the language check.
            (false, "foreign words", false),
        ] {
            let guard: Arc<dyn Guard> = VetoWord::new("veto");
            let harness = Harness::guarded(config(store_text), vec![guard]);
            harness.set(&request(&[msg("user", prompt)])).await;
            *harness.store.score.lock().unwrap() = 0.99;
            let hit = harness.cache.get(&request(&query)).await;
            assert_eq!(hit.is_some(), hits, "{store_text} {prompt}");
        }
    }

    #[tokio::test]
    async fn a_route_threshold_replaces_the_global_one() {
        let mut harness = Harness::new(CacheConfig::default());
        harness.cache = harness
            .cache
            .with_route_threshold("strict", 0.95)
            .with_route_threshold("loose", 0.80);
        harness.set(&request(&[msg("user", "hello")])).await;
        *harness.store.score.lock().unwrap() = 0.90;

        let query = [msg("user", "hi")];
        for (route, applied, hits) in [
            ("", 0.88, true),
            ("strict", 0.95, false),
            ("loose", 0.80, true),
        ] {
            let request = CacheRequest {
                route,
                ..request(&query)
            };
            let (decision, hit) = harness.cache.decide(&request).await;
            assert_eq!(decision.threshold, applied, "{route}");
            assert_eq!(hit.is_some(), hits, "{route}");
        }
    }

    fn adaptive() -> CacheConfig {
        CacheConfig {
            adaptive: Some(Adaptive {
                target_error: 0.05,
                floor: 0.80,
            }),
            ..CacheConfig::default()
        }
    }

    #[tokio::test]
    async fn an_entrys_learned_threshold_comes_before_its_routes() {
        let mut harness = Harness::new(adaptive());
        harness.cache = harness.cache.with_route_threshold("strict", 0.95);
        harness.set(&request(&[msg("user", "hello")])).await;
        let query = [msg("user", "hi")];
        for (route, (level, correct, wrong), score, threshold, hits) in [
            ("", (90, 0, 1), 0.90, 0.91, false),
            ("", (85, 100, 0), 0.86, 0.85, true),
            ("strict", (94, 200, 0), 0.94, 0.94, true),
        ] {
            harness.store.entries.lock().unwrap()[0].evidence = vec![Evidence {
                level,
                correct,
                wrong,
            }];
            *harness.store.score.lock().unwrap() = score;
            let request = CacheRequest {
                route,
                ..request(&query)
            };
            let (decision, hit) = harness.cache.decide(&request).await;
            assert_eq!(decision.candidates[0].threshold, threshold, "{score}");
            assert_eq!(hit.is_some(), hits, "{score}");

            let options = LookupOptions {
                min_threshold: Some(0.99),
                ..LookupOptions::default()
            };
            let strict = harness.cache.decide_with(&request, options).await;
            assert_eq!(strict.hit, None, "a caller can still ask for more");
        }
    }

    #[tokio::test]
    async fn near_misses_pass_every_guard_but_not_the_threshold() {
        let near_misses = async |config, score| {
            let harness = Harness::guarded(config, vec![VetoWord::new("blocked")]);
            stored_with_score(&harness, &["blocked one", "safe two"]).await;
            *harness.store.score.lock().unwrap() = score;
            let query = [msg("user", "query")];
            let options = LookupOptions::default();
            let lookup = harness.cache.decide_with(&request(&query), options).await;
            let near = lookup.near_misses.into_iter();
            near.map(|near| near.entry.prompt_text.unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(near_misses(adaptive(), 0.85).await, ["safe two"]);
        assert!(near_misses(adaptive(), 0.79).await.is_empty(), "too far");
        assert!(near_misses(adaptive(), 0.90).await.is_empty(), "a hit");
        let off = CacheConfig::default();
        assert!(near_misses(off, 0.85).await.is_empty());
    }

    // Each entry learns its own threshold, so the next one can be a hit.
    #[tokio::test]
    async fn a_near_miss_does_not_end_the_search() {
        let harness = Harness::new(adaptive());
        stored_with_score(&harness, &["one", "two"]).await;
        harness.store.entries.lock().unwrap()[1].evidence = vec![Evidence {
            level: 85,
            correct: 100,
            wrong: 0,
        }];
        *harness.store.score.lock().unwrap() = 0.86;
        let query = [msg("user", "query")];
        let options = LookupOptions::default();
        let lookup = harness.cache.decide_with(&request(&query), options).await;
        assert_eq!(lookup.hit.unwrap().entry.prompt_text.unwrap(), "two");
        assert!(lookup.near_misses.is_empty(), "no answer to compare with");
    }

    #[tokio::test]
    async fn entry_id_is_stable_for_the_same_key_only() {
        let harness = Harness::new(CacheConfig::default());
        let (one, two) = ([msg("user", "one")], [msg("user", "two")]);

        harness.set(&request(&one)).await;
        let first = harness.store.last_entry();
        harness.set(&request(&one)).await;
        assert_eq!(harness.store.last_entry().id, first.id);

        harness.set(&request(&two)).await;
        assert_ne!(harness.store.last_entry().id, first.id);

        let other_tenant = CacheRequest {
            tenant: "other",
            ..request(&one)
        };
        harness.set(&other_tenant).await;
        assert_ne!(harness.store.last_entry().id, first.id);
    }

    #[tokio::test]
    async fn entry_id_names_the_entry_a_request_stores() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "  hello\n world ")];
        harness.set(&request(&messages)).await;
        let stored = harness.store.only_entry();

        assert_eq!(harness.cache.entry_id(&request(&messages)), Some(stored.id));
        let follow_up = [msg("user", "a"), msg("assistant", "b"), msg("user", "c")];
        assert_eq!(harness.cache.entry_id(&request(&follow_up)), None);
    }

    #[tokio::test]
    async fn every_request_field_isolates_the_namespace() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "hello")];
        let (tools, format) = (json!(["tool"]), json!({"type": "json_object"}));
        let base = request(&messages);
        let variants = [
            base,
            CacheRequest {
                tenant: "x",
                ..base
            },
            CacheRequest { model: "x", ..base },
            CacheRequest {
                tools: &tools,
                ..base
            },
            CacheRequest {
                response_format: &format,
                ..base
            },
            CacheRequest {
                version_tag: "v2",
                ..base
            },
        ];

        let mut namespaces = Vec::new();
        for variant in &variants {
            harness.set(variant).await;
            namespaces.push(harness.store.last_entry().namespace);
        }
        for (i, a) in namespaces.iter().enumerate() {
            for b in &namespaces[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    async fn namespace_of(messages: &[ChatMessage]) -> Namespace {
        let harness = Harness::new(CacheConfig::default());
        harness.set(&request(messages)).await;
        harness.store.only_entry().namespace
    }

    #[tokio::test]
    async fn system_prompt_is_part_of_the_namespace() {
        let plain = namespace_of(&[msg("user", "hi")]).await;
        let system = namespace_of(&[msg("system", "be brief"), msg("user", "hi")]).await;
        let other = namespace_of(&[msg("system", "be long"), msg("user", "hi")]).await;
        assert_ne!(plain, system);
        assert_ne!(system, other);
    }

    #[tokio::test]
    async fn developer_role_counts_as_system() {
        assert_eq!(
            namespace_of(&[msg("system", "be brief"), msg("user", "hi")]).await,
            namespace_of(&[msg("developer", "be brief"), msg("user", "hi")]).await,
        );
    }

    #[tokio::test]
    async fn all_system_messages_count_in_order() {
        let (a, b) = (msg("system", "a"), msg("system", "b"));
        let user = msg("user", "hi");
        assert_ne!(
            namespace_of(&[a.clone(), b.clone(), user.clone()]).await,
            namespace_of(&[b, a, user]).await,
        );
    }

    #[tokio::test]
    async fn prompt_is_the_last_user_message_not_a_trailing_system_message() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "the question"), msg("system", "trailing")];
        harness.set(&request(&messages)).await;

        let entry = harness.store.only_entry();
        assert_eq!(entry.prompt_text.as_deref(), Some("the question"));
    }

    fn loose() -> CacheConfig {
        CacheConfig {
            threshold: 0.5,
            ..CacheConfig::default()
        }
    }

    async fn stored_with_score(harness: &Harness, prompts: &[&str]) {
        *harness.store.score.lock().unwrap() = 0.9;
        for prompt in prompts {
            let messages = [msg("user", prompt)];
            harness.set(&request(&messages)).await;
        }
    }

    #[tokio::test]
    async fn set_stores_analyzed_features() {
        let harness = Harness::new(CacheConfig::default());
        harness.analyzer.version.store(3, Ordering::SeqCst);
        let messages = [msg("user", "  hello\n world ")];
        harness.set(&request(&messages)).await;

        let analyzed = harness.store.only_entry().analyzed.unwrap();
        assert_eq!(analyzed.text, "hello world");
        assert_eq!(analyzed.feature_version, 3);
    }

    #[tokio::test]
    async fn a_candidate_passing_all_guards_is_a_hit() {
        let harness = Harness::guarded(loose(), vec![VetoWord::new("x"), VetoWord::new("y")]);
        stored_with_score(&harness, &["stored"]).await;

        let query = [msg("user", "query")];
        assert!(harness.cache.get(&request(&query)).await.is_some());
    }

    #[tokio::test]
    async fn one_veto_rejects_the_candidate() {
        let pass = VetoWord::new("nothing");
        let veto = VetoWord::new("stored");
        let harness = Harness::guarded(loose(), vec![pass, veto]);
        stored_with_score(&harness, &["stored"]).await;

        let query = [msg("user", "query")];
        assert_eq!(harness.cache.get(&request(&query)).await, None);
        assert_eq!(harness.cache.error_count(), 0);
    }

    #[tokio::test]
    async fn a_veto_moves_on_to_the_next_candidate() {
        let harness = Harness::guarded(loose(), vec![VetoWord::new("blocked")]);
        stored_with_score(&harness, &["blocked one", "safe two"]).await;

        let query = [msg("user", "query")];
        let hit = harness.cache.get(&request(&query)).await.unwrap();
        assert_eq!(hit.entry.prompt_text.as_deref(), Some("safe two"));
    }

    #[tokio::test]
    async fn a_guard_left_off_a_route_does_not_veto_there() {
        let mut harness = Harness::guarded(loose(), vec![VetoWord::new("stored")]);
        harness.cache = harness.cache.with_route_guards("/open", Vec::new());
        stored_with_score(&harness, &["stored"]).await;

        let query = [msg("user", "query")];
        let open = CacheRequest {
            route: "/open",
            ..request(&query)
        };
        assert!(harness.cache.get(&open).await.is_some());
        assert_eq!(harness.cache.get(&request(&query)).await, None);
    }

    #[tokio::test]
    async fn a_route_can_add_a_guard_the_default_lacks() {
        let mut harness = Harness::guarded(loose(), Vec::new());
        let strict: Vec<Arc<dyn Guard>> = vec![VetoWord::new("stored")];
        harness.cache = harness.cache.with_route_guards("/strict", strict);
        stored_with_score(&harness, &["stored"]).await;

        let query = [msg("user", "query")];
        let vetoed = CacheRequest {
            route: "/strict",
            ..request(&query)
        };
        assert_eq!(harness.cache.get(&vetoed).await, None);
        assert!(harness.cache.get(&request(&query)).await.is_some());
    }

    #[tokio::test]
    async fn an_unknown_route_keeps_the_default_guards() {
        let mut harness = Harness::guarded(loose(), vec![VetoWord::new("stored")]);
        harness.cache = harness.cache.with_route_guards("/open", Vec::new());
        stored_with_score(&harness, &["stored"]).await;

        let query = [msg("user", "query")];
        let unknown = CacheRequest {
            route: "/other",
            ..request(&query)
        };
        assert_eq!(harness.cache.get(&unknown).await, None);
    }

    #[tokio::test]
    async fn guards_see_the_query_and_candidate_features() {
        let guard = VetoWord::new("nothing");
        let harness = Harness::guarded(loose(), vec![guard.clone()]);
        stored_with_score(&harness, &["stored"]).await;

        let query = [msg("user", "query")];
        harness.cache.get(&request(&query)).await;

        let seen = guard.seen.lock().unwrap();
        assert_eq!(*seen, [("query".to_string(), "stored".to_string())]);
    }

    #[tokio::test]
    async fn candidates_below_threshold_are_not_guarded() {
        let guard = VetoWord::new("nothing");
        let harness = Harness::guarded(loose(), vec![guard.clone()]);
        stored_with_score(&harness, &["stored"]).await;
        *harness.store.score.lock().unwrap() = 0.1;

        let query = [msg("user", "query")];
        assert_eq!(harness.cache.get(&request(&query)).await, None);
        assert!(guard.seen.lock().unwrap().is_empty());
    }

    const TEXT: &str = "The old mill by the river was a quiet place. Farmers met there after \
        work and talked about the weather.";

    /// Stores a question about [`TEXT`], then asks another one. Vector search scores 0.97.
    async fn ask_about_text(harness: &Harness, stored: &str, query: &str) -> Lookup {
        stored_with_score(harness, &[&format!("{TEXT} {stored}")]).await;
        *harness.store.score.lock().unwrap() = 0.97;
        let query = [msg("user", &format!("{TEXT} {query}"))];
        let options = LookupOptions::default();
        harness.cache.decide_with(&request(&query), options).await
    }

    // The bug: a long text that both share makes any two questions about it similar.
    #[tokio::test]
    async fn two_questions_about_one_text_are_not_similar() {
        let harness = Harness::new(CacheConfig::default());
        *harness.embedder.by_word.lock().unwrap() =
            vec![("Who built", vec![1.0, 0.0]), ("Why did", vec![0.6, 0.8])];
        let lookup = ask_about_text(&harness, "Who built it?", "Why did they leave?").await;

        assert_eq!((lookup.decision.outcome, lookup.hit), (Outcome::Miss, None));
        let candidate = &lookup.decision.candidates[0];
        assert!((candidate.score - 0.6).abs() < 1e-6, "{}", candidate.score);
        assert!(candidate.rejects.is_empty());
    }

    #[tokio::test]
    async fn one_question_about_one_text_is_a_hit() {
        let harness = Harness::new(CacheConfig::default());
        *harness.embedder.by_word.lock().unwrap() = vec![
            ("Who built", vec![1.0, 0.0]),
            ("the builder", vec![0.96, 0.28]),
        ];
        let lookup = ask_about_text(&harness, "Who built it?", "Who was the builder?").await;

        assert_eq!(lookup.decision.outcome, Outcome::SemanticHit);
        // The lowest score counts, also for feedback about this hit.
        let score = lookup.hit.unwrap().score;
        assert!((score - 0.96).abs() < 1e-6, "{score}");
    }

    // The text can hold the words that a guard looks for, on both sides.
    #[tokio::test]
    async fn guards_check_the_passages_that_differ() {
        let guard = VetoWord::new("nothing");
        let harness = Harness::guarded(CacheConfig::default(), vec![guard.clone()]);
        let lookup = ask_about_text(&harness, "Is it old?", "Is it not old?").await;
        assert_eq!(lookup.decision.outcome, Outcome::SemanticHit);
        let seen = guard.seen.lock().unwrap();
        let passages = ("Is it not old?".to_string(), "Is it old?".to_string());
        assert_eq!((seen.len(), &seen[1]), (2, &passages));
    }

    // Guards find nothing in such a question, so they would let it pass.
    #[tokio::test]
    async fn an_english_text_does_not_cover_for_a_foreign_question() {
        let harness = Harness::new(CacheConfig::default());
        let lookup = ask_about_text(&harness, "Who built it?", "Who built it, mixed?").await;
        assert_eq!(lookup.decision.outcome, Outcome::Miss);
        assert_eq!(lookup.decision.candidates[0].rejects[0].guard, "language");
        assert_eq!(harness.embed_calls(), 2, "none after a conflict");
    }

    #[tokio::test]
    async fn the_least_similar_passage_decides() {
        let ask = |built: &str, old: &str| format!("Who {built} it? {TEXT} Is it {old}?");
        for word in ["built", "old"] {
            let harness = Harness::new(CacheConfig::default());
            *harness.embedder.by_word.lock().unwrap() = vec![(word, vec![1.0, 0.0])];
            let lookup = ask_about_text(&harness, &ask("built", "old"), &ask("made", "new")).await;
            assert_eq!(lookup.decision.outcome, Outcome::Miss, "{word}");
            let score = lookup.decision.candidates[0].score;
            assert!((score - 0.6).abs() < 1e-6, "{word}: {score}");
        }
    }

    #[tokio::test]
    async fn more_text_on_one_side_is_a_rejection() {
        let harness = Harness::new(CacheConfig::default());
        let lookup = ask_about_text(&harness, "Who built it?", "Who built it? In French.").await;
        assert_eq!(lookup.decision.outcome, Outcome::Miss);
        assert_eq!(
            lookup.decision.candidates[0].rejects,
            [RejectReason::new("passage", "text on one side only")]
        );
    }

    #[tokio::test]
    async fn passages_that_cannot_be_embedded_are_a_counted_miss() {
        let harness = Harness::new(CacheConfig::default());
        let zero = vec![0.0, 0.0];
        *harness.embedder.by_word.lock().unwrap() = vec![(TEXT, vec![1.0, 0.0]), ("Why", zero)];
        let lookup = ask_about_text(&harness, "Who built it?", "Why did they leave?").await;
        assert!(matches!(lookup.decision.outcome, Outcome::Failed(_)));
        assert_eq!(harness.cache.error_count(), 1);
    }

    #[tokio::test]
    async fn only_long_prompts_need_a_second_embedding() {
        let harness = Harness::new(CacheConfig::default());
        stored_with_score(&harness, &["How do I change the oil?"]).await;
        let query = [msg("user", "How can I change the oil?")];
        assert!(harness.cache.get(&request(&query)).await.is_some());
        assert_eq!(harness.embed_calls(), 2, "one for each prompt");

        let harness = Harness::new(CacheConfig::default());
        ask_about_text(&harness, "Who built it?", "Who made it?").await;
        assert_eq!(harness.embed_calls(), 3, "one more for both passages");
        ask_about_text(&harness, "Who owns it?", "Who made it?").await;
        assert_eq!(harness.embed_calls(), 6, "none for an entry after the hit");
    }

    // The vector search compares whole prompts, so its order says little here.
    #[tokio::test]
    async fn the_most_similar_question_wins() {
        let harness = Harness::new(CacheConfig::default());
        *harness.embedder.by_word.lock().unwrap() = vec![
            ("Who built", vec![1.0, 0.0]),
            ("Who made", vec![0.75, 0.6614]),
            ("the builder", vec![0.96, 0.28]),
        ];
        stored_with_score(&harness, &[&format!("{TEXT} Who made it?")]).await;
        let lookup = ask_about_text(&harness, "Who built it?", "Who was the builder?").await;
        let hit = lookup.hit.unwrap();
        assert!(hit.entry.prompt_text.unwrap().ends_with("Who built it?"));
        let scores = lookup.decision.candidates.iter().map(|c| c.score);
        let scores: Vec<_> = scores.map(|score| (score * 100.0).round()).collect();
        assert_eq!(scores, [96.0, 91.0], "best score first");
    }

    // To a remote embedder, each call is a round trip.
    #[tokio::test]
    async fn one_call_embeds_the_passages_of_all_candidates() {
        let harness = Harness::new(CacheConfig::default());
        *harness.embedder.by_word.lock().unwrap() = vec![("Why", vec![1.0, 0.0])];
        let stored = ["Who built it?", "Who made it?"].map(|question| format!("{TEXT} {question}"));
        stored_with_score(&harness, &[&stored[0], &stored[1]]).await;
        let lookup = ask_about_text(&harness, "Is it old?", "Why did they leave?").await;
        assert_eq!(lookup.decision.outcome, Outcome::Miss);
        assert_eq!(lookup.decision.candidates.len(), 3);
        assert_eq!(harness.embed_calls(), 3 + 2, "two for the lookup");
    }

    #[tokio::test]
    async fn near_misses_are_judged_by_their_passages() {
        for (similarity, near) in [(0.8, 1), (0.6, 0)] {
            let harness = Harness::new(adaptive());
            let other = vec![similarity, (1.0f32 - similarity * similarity).sqrt()];
            *harness.embedder.by_word.lock().unwrap() =
                vec![("Who built", vec![1.0, 0.0]), ("Who made", other)];
            let lookup = ask_about_text(&harness, "Who built it?", "Who made it?").await;
            assert_eq!(lookup.decision.outcome, Outcome::Miss, "{similarity}");
            assert_eq!(lookup.near_misses.len(), near, "{similarity}");
        }
    }

    #[tokio::test]
    async fn exact_hits_skip_analysis_and_guards() {
        let guard = VetoWord::new("stored");
        let harness = Harness::guarded(loose(), vec![guard.clone()]);
        stored_with_score(&harness, &["stored"]).await;
        let analyzed = harness.analyze_calls();

        let same = [msg("user", "stored")];
        let hit = harness.cache.get(&request(&same)).await.unwrap();

        assert!(hit.exact);
        assert_eq!(harness.analyze_calls(), analyzed);
        assert!(guard.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn query_analyzer_failure_is_a_counted_miss() {
        let harness = Harness::guarded(loose(), Vec::new());
        stored_with_score(&harness, &["stored"]).await;
        let embeds = harness.embed_calls();

        harness.analyzer.failing.store(true, Ordering::SeqCst);
        let query = [msg("user", "query")];

        assert_eq!(harness.cache.get(&request(&query)).await, None);
        assert_eq!(harness.cache.error_count(), 1);
        assert_eq!(harness.embed_calls(), embeds);
    }

    #[tokio::test]
    async fn store_analyzer_failure_stores_nothing() {
        let harness = Harness::new(CacheConfig::default());
        harness.analyzer.failing.store(true, Ordering::SeqCst);
        let messages = [msg("user", "hello")];

        harness.set(&request(&messages)).await;

        assert!(harness.store.entries.lock().unwrap().is_empty());
        assert_eq!(harness.cache.error_count(), 1);
    }

    #[tokio::test]
    async fn candidate_without_features_is_rejected() {
        let harness = Harness::guarded(loose(), Vec::new());
        stored_with_score(&harness, &["stored"]).await;
        harness.store.entries.lock().unwrap()[0].analyzed = None;

        let query = [msg("user", "query")];
        assert_eq!(harness.cache.get(&request(&query)).await, None);
    }

    #[tokio::test]
    async fn candidate_with_old_feature_version_is_rejected() {
        let harness = Harness::guarded(loose(), Vec::new());
        stored_with_score(&harness, &["stored"]).await;

        harness.analyzer.version.store(1, Ordering::SeqCst);

        let query = [msg("user", "query")];
        assert_eq!(harness.cache.get(&request(&query)).await, None);
    }

    #[tokio::test]
    async fn decision_records_a_rejected_then_an_accepted_candidate() {
        let harness = Harness::guarded(loose(), vec![VetoWord::new("blocked")]);
        stored_with_score(&harness, &["blocked one", "safe two"]).await;
        let ids: Vec<_> = harness
            .store
            .entries
            .lock()
            .unwrap()
            .iter()
            .map(|e| e.id)
            .collect();

        let query = [msg("user", "query")];
        let (decision, hit) = harness.cache.decide(&request(&query)).await;

        assert_eq!(hit.unwrap().entry.id, ids[1]);
        assert_eq!(
            decision,
            Decision {
                threshold: 0.5,
                candidates: vec![
                    CandidateTrace {
                        id: ids[0],
                        score: 0.9,
                        threshold: decision.threshold,
                        rejects: vec![RejectReason::new("veto_word", "blocked")],
                        accepted: false,
                    },
                    CandidateTrace {
                        id: ids[1],
                        score: 0.9,
                        threshold: decision.threshold,
                        rejects: Vec::new(),
                        accepted: true,
                    },
                ],
                outcome: Outcome::SemanticHit,
            }
        );
    }

    #[tokio::test]
    async fn guards_check_every_candidate_up_to_the_first_hit() {
        let guard = VetoWord::new("blocked");
        let harness = Harness::guarded(loose(), vec![guard.clone()]);
        let stored = ["blocked one", "blocked two", "safe three", "safe four"];
        stored_with_score(&harness, &stored).await;

        let query = [msg("user", "query")];
        let hit = harness.cache.get(&request(&query)).await.unwrap();

        assert_eq!(hit.entry.prompt_text.unwrap(), "safe three");
        assert_eq!(guard.seen.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn decision_lists_every_guard_that_rejected() {
        let guards: Vec<Arc<dyn Guard>> = vec![VetoWord::new("one"), VetoWord::new("two")];
        let harness = Harness::guarded(loose(), guards);
        stored_with_score(&harness, &["one two"]).await;

        let query = [msg("user", "query")];
        let (decision, _) = harness.cache.decide(&request(&query)).await;

        assert_eq!(decision.outcome, Outcome::Miss);
        assert_eq!(
            decision.candidates[0].rejects,
            [
                RejectReason::new("veto_word", "one"),
                RejectReason::new("veto_word", "two"),
            ]
        );
    }

    #[tokio::test]
    async fn decision_records_a_candidate_below_threshold_unguarded() {
        let harness = Harness::guarded(loose(), vec![VetoWord::new("stored")]);
        stored_with_score(&harness, &["stored"]).await;
        *harness.store.score.lock().unwrap() = 0.1;

        let query = [msg("user", "query")];
        let (decision, _) = harness.cache.decide(&request(&query)).await;

        let trace = &decision.candidates[0];
        assert_eq!((trace.score, trace.accepted), (0.1, false));
        assert!(trace.rejects.is_empty());
        assert_eq!(decision.outcome, Outcome::Miss);
    }

    #[tokio::test]
    async fn decision_names_why_a_candidate_could_not_be_checked() {
        let harness = Harness::guarded(loose(), Vec::new());
        stored_with_score(&harness, &["stored"]).await;
        harness.store.entries.lock().unwrap()[0].analyzed = None;

        let query = [msg("user", "query")];
        let (decision, _) = harness.cache.decide(&request(&query)).await;
        assert_eq!(decision.candidates[0].rejects[0].guard, "features");

        stored_with_score(&harness, &["stored"]).await;
        harness.store.entries.lock().unwrap().remove(0);
        harness.analyzer.version.store(1, Ordering::SeqCst);
        let (decision, _) = harness.cache.decide(&request(&query)).await;
        assert_eq!(decision.candidates[0].rejects[0].detail, "version mismatch");
    }

    #[tokio::test]
    async fn decision_records_exact_bypassed_and_failed_lookups() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "hello")];
        harness.set(&request(&messages)).await;
        let (decision, _) = harness.cache.decide(&request(&messages)).await;
        assert_eq!(decision.outcome, Outcome::ExactHit);

        let multi = [msg("user", "a"), msg("assistant", "b"), msg("user", "c")];
        let (decision, _) = harness.cache.decide(&request(&multi)).await;
        assert_eq!(decision.outcome, Outcome::Bypassed);

        harness.analyzer.failing.store(true, Ordering::SeqCst);
        let query = [msg("user", "query")];
        let (decision, hit) = harness.cache.decide(&request(&query)).await;
        assert!(matches!(decision.outcome, Outcome::Failed(_)));
        assert_eq!(hit, None);
    }

    #[tokio::test]
    async fn uncacheable_conversations_touch_nothing() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [
            msg("user", "first"),
            msg("assistant", "reply"),
            msg("user", "second"),
        ];

        assert_eq!(harness.cache.get(&request(&messages)).await, None);
        harness.set(&request(&messages)).await;

        assert_eq!(harness.embed_calls(), 0);
        assert!(harness.store.entries.lock().unwrap().is_empty());
        assert_eq!(harness.cache.error_count(), 0);
    }

    #[tokio::test]
    async fn unsupported_query_skips_semantic_lookup() {
        let harness = Harness::new(CacheConfig::default());
        harness.set(&request(&[msg("user", "hello")])).await;
        *harness.store.score.lock().unwrap() = 0.99;
        assert_eq!(harness.embed_calls(), 1);

        let query = [msg("user", "foreign hello")];
        let (decision, hit) = harness.cache.decide(&request(&query)).await;

        assert_eq!(hit, None);
        assert_eq!(harness.embed_calls(), 1);
        assert_eq!(
            decision.outcome,
            Outcome::Unsupported(LanguageCheck::NonLatinScript)
        );
        assert!(decision.candidates.is_empty());
        assert_eq!(harness.cache.language_refusals(), 1);
        assert_eq!(harness.cache.error_count(), 0);
    }

    #[tokio::test]
    async fn unsupported_candidate_is_rejected() {
        let harness = Harness::new(CacheConfig::default());
        harness
            .set(&request(&[msg("user", "foreign stored")]))
            .await;
        *harness.store.score.lock().unwrap() = 0.99;

        let query = [msg("user", "query")];
        let (decision, hit) = harness.cache.decide(&request(&query)).await;

        assert_eq!(hit, None);
        assert_eq!(decision.outcome, Outcome::Miss);
        assert_eq!(
            decision.candidates[0].rejects,
            [RejectReason::new("language", "non-Latin script")]
        );
        assert_eq!(harness.cache.language_refusals(), 0);
    }

    #[tokio::test]
    async fn unsupported_prompt_still_gets_exact_hits() {
        let harness = Harness::new(CacheConfig::default());
        let messages = [msg("user", "foreign hello")];
        harness.set(&request(&messages)).await;

        let hit = harness.cache.get(&request(&messages)).await.unwrap();

        assert!(hit.exact);
        assert_eq!(harness.cache.language_refusals(), 0);
    }

    // An analyzer that never ran the language check must not allow semantic hits.
    #[tokio::test]
    async fn unchecked_language_is_refused() {
        let harness = Harness::new(CacheConfig::default());
        harness.set(&request(&[msg("user", "hello")])).await;
        *harness.store.score.lock().unwrap() = 0.99;
        let mut entry = harness.store.only_entry();
        entry.analyzed.as_mut().unwrap().language = LanguageCheck::NotChecked;
        *harness.store.entries.lock().unwrap() = vec![entry];

        let query = [msg("user", "query")];
        let (decision, hit) = harness.cache.decide(&request(&query)).await;

        assert_eq!(hit, None);
        assert_eq!(decision.candidates[0].rejects[0].guard, "language");
    }
}
