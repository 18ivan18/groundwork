"""What a call cost, from the prices in conf/models.yaml."""

from dataclasses import dataclass, replace

from groundwork.llm.base import Usage

PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens. Cache prices default to the input price, for providers
    that bill cached tokens like any other (or do not cache)."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None

    def cost(self, usage: Usage) -> float | None:
        """None when the provider did not report the input or output tokens: a cost that leaves
        them out would look complete and be too low."""
        if usage.input_tokens is None or usage.output_tokens is None:
            return None
        cache_read = self.input if self.cache_read is None else self.cache_read
        cache_write = self.input if self.cache_write is None else self.cache_write
        dollars = (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_read_tokens * cache_read
            + usage.cache_write_tokens * cache_write
        )
        return dollars / PER_MILLION


def priced(usage: Usage, price: Price | None) -> Usage:
    return usage if price is None else replace(usage, cost_usd=price.cost(usage))


def add_usage(a: Usage, b: Usage) -> Usage:
    """Two calls' usage together. A count or cost missing from either is missing from the sum."""

    def plus[T: (int, float)](x: T | None, y: T | None) -> T | None:
        return None if x is None or y is None else x + y

    return Usage(
        input_tokens=plus(a.input_tokens, b.input_tokens),
        output_tokens=plus(a.output_tokens, b.output_tokens),
        cache_read_tokens=a.cache_read_tokens + b.cache_read_tokens,
        cache_write_tokens=a.cache_write_tokens + b.cache_write_tokens,
        cost_usd=plus(a.cost_usd, b.cost_usd),
    )
