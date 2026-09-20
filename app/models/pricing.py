"""Token pricing, used to report cost per task in the trace.

Prices are USD per million tokens and inevitably drift. `estimate_cost` returns
0.0 for unknown models rather than guessing, and the observability layer reports
tokens regardless - so an out-of-date table degrades one metric, not the trace.
"""

from __future__ import annotations

# (input $/MTok, output $/MTok). Keys are matched by longest prefix.
PRICING: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-fable-5": (10.00, 50.00),
    # OpenAI
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
    # Google - Gemini 3.x
    # Source: https://ai.google.dev/gemini-api/docs/pricing (checked 2026-09-10).
    # The 3.6/3.7/3.8 flash tier carries promotional pricing through
    # 2026-12-31; it doubles to (1.50, 7.50) on 2027-01-01. Update then, or
    # cost reporting will understate spend by 2x.
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.7-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-pro": (2.00, 12.00),
    # Google - Gemini 2.x
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
    "text-embedding-004": (0.0, 0.0),
}


def rates_for(model: str) -> tuple[float, float] | None:
    """Longest-prefix match so dated snapshots inherit their family's price."""
    best: tuple[str, tuple[float, float]] | None = None
    for key, value in PRICING.items():
        if model.startswith(key) and (best is None or len(key) > len(best[0])):
            best = (key, value)
    return best[1] if best else None


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = rates_for(model)
    if rates is None:
        return 0.0
    inp, out = rates
    return round((input_tokens * inp + output_tokens * out) / 1_000_000, 8)
