"""Compressor module for reducing token count in LLM conversations."""

from __future__ import annotations

import re
from typing import Any


class Compressor:
    """Compresses conversation messages by removing redundancy and reducing token usage.

    Strategies:
        - "summarize": Replace older messages with a summary placeholder.
        - "dedup": Remove near-duplicate consecutive messages.
        - "trim": Strip whitespace, filler words, and collapse repeated punctuation.
    """

    DEFAULT_FILLER = re.compile(
        r"\b(um|uh|like|you know|basically|actually|literally|just|really)\b",
        re.IGNORECASE,
    )
    REPEATED_PUNCT = re.compile(r"([.!?])\1{2,}")
    EXCESS_WHITESPACE = re.compile(r"[ \t]+")

    def __init__(self, strategy: str = "trim") -> None:
        if strategy not in ("summarize", "dedup", "trim"):
            raise ValueError(f"Unknown strategy: {strategy!r}")
        self.strategy = strategy

    def compress(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Compress a list of messages using the configured strategy."""
        handler = getattr(self, f"_compress_{self.strategy}")
        return handler(messages)

    # -- strategies --------------------------------------------------------

    def _compress_trim(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        return [self._trim_message(m) for m in messages]

    def _compress_dedup(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if not messages:
            return []
        result = [messages[0]]
        for msg in messages[1:]:
            prev = result[-1]
            if msg.get("role") == prev.get("role") and self._similarity(
                msg.get("content", ""), prev.get("content", "")
            ) > 0.85:
                continue
            result.append(msg)
        return result

    def _compress_summarize(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        if len(messages) <= 4:
            return list(messages)
        kept = messages[-4:]
        n_summarized = len(messages) - 4
        summary = {
            "role": "system",
            "content": f"[Summary of {n_summarized} earlier message(s) omitted for brevity]",
        }
        return [summary] + kept

    # -- helpers -----------------------------------------------------------

    def _trim_message(self, msg: dict[str, str]) -> dict[str, str]:
        content = msg.get("content", "")
        content = self.DEFAULT_FILLER.sub("", content)
        content = self.REPEATED_PUNCT.sub(r"\1", content)
        content = self.EXCESS_WHITESPACE.sub(" ", content).strip()
        return {**msg, "content": content}

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        """Compute a simple Jaccard similarity between two strings."""
        if not a and not b:
            return 1.0
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a and not words_b:
            return 1.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    def token_estimate(self, messages: list[dict[str, str]]) -> int:
        """Rough token estimate (≈ 4 chars per token)."""
        return sum(len(m.get("content", "")) for m in messages) // 4

    def stats(
        self, original: list[dict[str, str]], compressed: list[dict[str, str]]
    ) -> dict[str, Any]:
        """Return compression statistics."""
        orig_tokens = self.token_estimate(original)
        comp_tokens = self.token_estimate(compressed)
        return {
            "original_messages": len(original),
            "compressed_messages": len(compressed),
            "original_tokens": orig_tokens,
            "compressed_tokens": comp_tokens,
            "reduction_pct": round(
                (1 - comp_tokens / orig_tokens) * 100, 1
            )
            if orig_tokens
            else 0.0,
        }
