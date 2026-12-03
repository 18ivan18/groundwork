import pytest

from groundwork.db.pool import Pool
from groundwork.qa.cache import AnswerCache, cache_key

pytestmark = pytest.mark.db


def key_for(groups: list[str], generation: int = 1) -> str:
    return cache_key(
        groups=groups,
        question="What is the travel allowance?",
        index_id=1,
        generation=generation,
        prompt_version="answer/v4",
        model="test-model",
        top_k=6,
    )


async def hits(pool: Pool, key: str) -> int:
    async with pool.connection() as connection:
        cursor = await connection.execute("SELECT hits FROM answer_cache WHERE key = %s", (key,))
        row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def test_a_missing_key_is_a_miss(pool: Pool) -> None:
    assert await AnswerCache(pool).get(key_for(["everyone"])) is None


async def test_a_stored_response_comes_back_and_counts_its_hits(pool: Pool) -> None:
    cache = AnswerCache(pool)
    key = key_for(["everyone"])
    response = {"answer": "EUR 40 a day [1].", "sources": [{"id": 1, "title": "Travel"}]}

    await cache.put(key, response)

    assert await cache.get(key) == response
    assert await cache.get(key) == response
    assert await hits(pool, key) == 2


async def test_putting_a_key_again_replaces_the_response(pool: Pool) -> None:
    cache = AnswerCache(pool)
    key = key_for(["everyone"])
    await cache.put(key, {"answer": "old"})
    await cache.get(key)

    await cache.put(key, {"answer": "new"})

    assert await cache.get(key) == {"answer": "new"}
    assert await hits(pool, key) == 2


async def test_alice_cannot_get_hanas_cached_answer(pool: Pool) -> None:
    cache = AnswerCache(pool)
    await cache.put(key_for(["everyone", "hr"]), {"answer": "hana's answer"})

    assert await cache.get(key_for(["everyone", "engineering"])) is None


async def test_publishing_the_index_misses_the_old_answer(pool: Pool) -> None:
    cache = AnswerCache(pool)
    await cache.put(key_for(["everyone"], generation=1), {"answer": "before"})

    assert await cache.get(key_for(["everyone"], generation=2)) is None
