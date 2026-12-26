/** The settings under `[cache]` in the proxy's config, with the same names. */
export interface Options {
  /** Minimum similarity for a semantic hit. Default 0.88. */
  threshold?: number;
  /** Candidates fetched from vector search. Default 5. */
  k?: number;
  /** Earlier messages that must also match. 0, the default, caches only conversations with one user message. */
  prior_turns?: number;
  /** Default: bge-small-en-v1.5 in this process, downloaded on first use. */
  embedder?:
    | { kind: "local"; model_cache?: string }
    | { kind: "remote"; base_url: string; api_key?: string; model: string; dim: number };
  /** Default: in memory, at most 100,000 entries. */
  store?:
    | { kind: "memory"; max_entries?: number }
    | { kind: "sqlite"; path: string; max_entries?: number }
    | { kind: "redis"; url: string }
    | { kind: "pgvector"; url: string };
  /** False keeps prompts out of the store, and then only exact matches hit. Default true. */
  store_prompt_text?: boolean;
  /** With `store_prompt_text` false, also hit on similarity alone. This can serve wrong answers. */
  allow_unguarded_hits?: boolean;
  /** Overrides by route. */
  routes?: Record<
    string,
    { threshold?: number; disabled_guards?: string[]; max_length_ratio?: number }
  >;
}

/** An OpenAI chat message. */
export interface Message {
  role: string;
  content?: unknown;
  [field: string]: unknown;
}

/** Everything that decides the answer. A hit needs all of it to match, except the prompt's wording. */
export type Request = {
  /** Who may see the answer. Entries are never shared between tenants. */
  tenant: string;
  model: string;
  tools?: unknown;
  /** Put anything else that changes the answer here too, such as `max_tokens`. */
  response_format?: unknown;
  /** Change it when your source data changes, to stop using older entries. */
  version?: string;
  /** Selects the overrides in `Options.routes`. Default: the model. */
  route?: string;
  /** Raises the threshold for this lookup. It cannot lower it. */
  min_threshold?: number;
  /** Allows only a hit on the same text. */
  exact_only?: boolean;
} & ({ prompt: string; messages?: undefined } | { messages: Message[]; prompt?: undefined });

export interface Hit {
  /** The string passed to `set`. */
  response: string;
  /** Similarity to the stored prompt, 1 for the same text. */
  score: number;
  /** Whether the text is the same after normalization. */
  exact: boolean;
  /** Pass this to `feedback`. */
  entry_id: string;
}

export class SemanticCache {
  private constructor();

  static create(options?: Options): Promise<SemanticCache>;

  /** Null on a miss, on a cache failure, and for a prompt that is not only text. */
  get(request: Request): Promise<Hit | null>;

  /** Store only complete answers, never errors. */
  set(
    request: Request,
    response: string,
    options?: { ttl_secs?: number; tags?: string[] },
  ): Promise<void>;

  /** Reports whether a hit was right. False if the tenant has no such entry. */
  feedback(report: {
    tenant: string;
    entry_id: string;
    correct: boolean;
    /** The hit's score. */
    score?: number;
  }): Promise<boolean>;

  /** Deletes the entries that match every given field, and counts them. */
  delete(filter: { tag?: string; version?: string; older_than_secs?: number }): Promise<number>;

  /** Frees the space of expired entries, which are never served. Call it now and then. */
  purgeExpired(): Promise<number>;

  /** Failures so far, such as an embedder that is down. Each became a miss. */
  readonly errorCount: number;
}
