import type { LanguageModelV4Middleware } from "@ai-sdk/provider";
import type { SemanticCache } from "./index.js";

/**
 * Caches a model's text answers, for `wrapLanguageModel` in the Vercel AI SDK.
 *
 * A hit has `providerMetadata.veracache` with its `entry_id` and `score`. Not
 * cached: a temperature above `max_temperature`, a forced tool choice, images
 * and files, conversations with earlier turns, and answers that call a tool or
 * are cut short.
 */
export function cacheMiddleware(options: {
  cache: SemanticCache;
  /** Who may see the cached answers. Wrap the model once for each tenant. */
  tenant: string;
  /** Change it when your source data changes, to stop using older entries. */
  version?: string;
  /** Selects the overrides in the cache's `routes`. Default: the model id. */
  route?: string;
  ttl_secs?: number;
  tags?: string[];
  /** Default 0.3. */
  max_temperature?: number;
}): LanguageModelV4Middleware;
