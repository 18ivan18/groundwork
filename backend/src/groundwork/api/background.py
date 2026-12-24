"""Work that must finish even when the client that asked for it has gone."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing

# The event loop keeps only weak references to its tasks.
_running: set[asyncio.Task[None]] = set()


def detached[T](steps: AsyncGenerator[T]) -> AsyncGenerator[T]:
    """Start `steps` now, in their own task, and return a reader of them. Closing the reader, or
    never reading, does not stop the work."""
    queue: asyncio.Queue[tuple[T] | Exception | None] = asyncio.Queue()

    async def work() -> None:
        try:
            async with aclosing(steps) as each:
                async for step in each:
                    queue.put_nowait((step,))
        except Exception as error:
            queue.put_nowait(error)
        finally:
            queue.put_nowait(None)

    async def read() -> AsyncGenerator[T]:
        while (item := await queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item[0]

    task = asyncio.create_task(work())
    _running.add(task)
    task.add_done_callback(_running.discard)
    return read()
