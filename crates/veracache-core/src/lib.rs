//! Types, traits, and lookup pipeline for veracache.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod adaptive;
mod context;
mod error;
mod namespace;
mod normalize;
mod passages;
mod pipeline;
mod traits;
mod types;

pub use adaptive::Adaptive;
pub use context::{ChatMessage, ContextMode, context_fingerprint};
pub use error::{Error, Result};
pub use namespace::{NAMESPACE_FORMAT_VERSION, NamespaceParts};
pub use normalize::{fold_variants, key_hash, normalize};
pub use passages::differing_passages;
pub use pipeline::{
    Cache, CacheConfig, CacheRequest, CandidateTrace, Decision, Hit, Lookup, LookupOptions,
    Outcome, SetOptions,
};
pub use traits::{Analyzer, Embedder, Guard, Reranker, VectorStore};
pub use types::{
    Analyzed, CacheEntry, Candidate, DeleteFilter, EntryId, Evidence, Feedback, LanguageCheck,
    Namespace, RejectReason, ResponseMeta, tenant_hash,
};
