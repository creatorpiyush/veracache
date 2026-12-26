"""Semantic cache for LLMs where a hit must be proven safe, not just similar.

    cache = await SemanticCache.create()
    request = {"tenant": user_id, "model": model, "prompt": question}
    hit = await cache.get(request)
    if hit is None:
        answer = await ask_llm(question)
        await cache.set(request, answer)
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ._native import NativeCache

__all__ = ["Hit", "SemanticCache"]


@dataclass(frozen=True)
class Hit:
    """A stored response that is safe to serve."""

    response: str
    """The string passed to ``set``."""
    score: float
    """Similarity to the stored prompt, 1.0 for the same text."""
    exact: bool
    """Whether the text is the same after normalization."""
    entry_id: str
    """Pass this to ``feedback``."""


class SemanticCache:
    """A cache for LLM answers. Create one with ``await SemanticCache.create()``.

    A request is a dict with ``tenant`` (who may see the answer), ``model``,
    and either ``prompt`` or ``messages`` in the OpenAI format. It can also
    have ``tools``, ``response_format``, ``version``, ``route``,
    ``min_threshold``, and ``exact_only``. A hit needs all of it to match,
    except the prompt's wording. Put anything else that changes the answer,
    such as ``max_tokens``, in ``response_format``.
    """

    # The native calls block without the interpreter lock, so each one runs in
    # asyncio's thread pool.

    def __init__(self, native: NativeCache) -> None:
        self._native = native

    @classmethod
    async def create(cls, **settings: Any) -> SemanticCache:
        """Builds a cache.

        The settings are the ones under ``[cache]`` in the proxy's config, with
        the same names, such as ``threshold=0.9`` or
        ``store={"kind": "sqlite", "path": "cache.db"}``. The default embedder
        downloads its model on first use.
        """
        return cls(await asyncio.to_thread(NativeCache, json.dumps(settings)))

    async def get(self, request: dict[str, Any]) -> Hit | None:
        """Looks a request up.

        Returns ``None`` on a miss, on a cache failure, and for a prompt that
        is not only text.
        """
        hit = await asyncio.to_thread(self._native.get, json.dumps(request))
        return None if hit is None else Hit(**json.loads(hit))

    async def set(
        self,
        request: dict[str, Any],
        response: str,
        *,
        ttl_secs: int | None = None,
        tags: Sequence[str] = (),
    ) -> None:
        """Stores a response. Store only complete answers, never errors."""
        options = json.dumps({"ttl_secs": ttl_secs, "tags": list(tags)})
        await asyncio.to_thread(self._native.set, json.dumps(request), response, options)

    async def feedback(
        self, *, tenant: str, entry_id: str, correct: bool, score: float | None = None
    ) -> bool:
        """Reports whether a hit was right, with the hit's score.

        Returns ``False`` if the tenant has no such entry.
        """
        report = {"tenant": tenant, "entry_id": entry_id, "correct": correct, "score": score}
        return await asyncio.to_thread(self._native.feedback, json.dumps(report))

    async def delete(
        self,
        *,
        tag: str | None = None,
        version: str | None = None,
        older_than_secs: int | None = None,
    ) -> int:
        """Deletes the entries that match every given field, and counts them."""
        fields = {"tag": tag, "version": version, "older_than_secs": older_than_secs}
        return await asyncio.to_thread(self._native.delete, json.dumps(fields))

    async def purge_expired(self) -> int:
        """Frees the space of expired entries, which are never served."""
        return await asyncio.to_thread(self._native.purge_expired)

    @property
    def error_count(self) -> int:
        """Failures so far, such as an embedder that is down. Each became a miss."""
        return self._native.error_count
