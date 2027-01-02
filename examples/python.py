"""The Python package in your own code.

See README.md in this folder for how to run it.
"""

import asyncio

from veracache import SemanticCache


async def ask_llm(question):
    """Stands in for your call to a model."""
    return "Paris" if "France" in question else "Berlin"


async def main():
    cache = await SemanticCache.create()
    for prompt in [
        "What is the capital of France?",
        "What's the capital city of France?",
        "What is the capital of Germany?",
    ]:
        # Entries are never shared between tenants, so name who may see the answer.
        request = {"tenant": "user-1", "model": "gpt-4o-mini", "prompt": prompt}
        hit = await cache.get(request)
        if hit is not None:
            print(f"HIT   {prompt} -> {hit.response} (score {hit.score:.3f})")
        else:
            answer = await ask_llm(prompt)
            await cache.set(request, answer, ttl_secs=3600)
            print(f"MISS  {prompt} -> {answer}")


asyncio.run(main())
