"""Send one tiny request to each model in conf/models.yaml whose provider has a key. This calls
real, possibly paid APIs.

Run from backend/: uv run python scripts/llm_smoke.py [--model groq-large]
"""

import argparse
import asyncio
import sys
import time

from groundwork.config import Settings
from groundwork.llm.base import LLMError, Message
from groundwork.llm.resilient import ResilientLLM, RetryPolicy
from groundwork.llm.routing import build_router, load_models


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="One model's name in conf/models.yaml.")
    args = parser.parse_args()

    settings = Settings()
    config = load_models(settings.models_file)
    names = [args.model] if args.model else list(config.models)
    # Every model on its own, as a one-model chain with one attempt.
    single = config.model_copy(
        update={"tasks": {}, "retry": config.retry.model_copy(update={"max_attempts": 1})}
    )
    failed = False
    for name in names:
        router = build_router(single.model_copy(update={"tasks": {"answer": [name]}}), settings)
        llm: ResilientLLM | None = router.tasks.get("answer")
        if llm is None:
            print(f"{name}: skipped, no API key")
            continue
        llm = ResilientLLM("smoke", llm.chain, retry=RetryPolicy(max_attempts=1))
        started = time.perf_counter()
        try:
            reply = await llm.complete(
                "Reply with exactly one word.",
                [Message("user", "What is the opposite of 'up'?")],
                max_tokens=settings.llm_max_tokens,
            )
        except LLMError as error:
            print(f"{name}: FAILED: {error}")
            failed = True
            continue
        elapsed = time.perf_counter() - started
        usage = reply.usage
        cost = f", ${usage.cost_usd:.6f}" if usage.cost_usd is not None else ""
        print(
            f"{name} ({reply.model}): {reply.text!r} in {elapsed:.1f}s "
            f"({usage.input_tokens} in, {usage.output_tokens} out{cost})"
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
