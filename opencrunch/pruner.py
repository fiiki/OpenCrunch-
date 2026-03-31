"""Pruner module for removing low-value messages from conversations."""

from __future__ import annotations

import re
from typing import Any


class Pruner:
    """Removes low-value messages based on configurable scoring rules.

    Each message receives a relevance score (0.0–1.0). Messages below
    the threshold are dropped.
    """

    # Patterns that indicate low-value content
    LOW_VALUE_PATTERNS = [
        re.compile(r"^(ok|okay|sure|yes|no|thanks|thank you|got it|k|yep|nope)\.?$", re.IGNORECASE),
        re.compile(r"^\.{1,3}$"),
        re.compile(r"^\s*$"),
    ]

    # Patterns that indicate high-value content
    HIGH_VALUE_PATTERNS = [
        re.compile(r"(def |class |import |function |const |let |var )", re.IGNORECASE),
        re.compile(r"```"),
        re.compile(r"(error|exception|traceback|bug|fix)", re.IGNORECASE),
        re.compile(r"\?$"),
    ]

    def __init__(self, threshold: float = 0.3, preserve_roles: list[str] | None = None) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}")
        self.threshold = threshold
        self.preserve_roles = set(preserve_roles or ["system"])

    def score(self, message: dict[str, str]) -> float:
        """Score a message's relevance from 0.0 (irrelevant) to 1.0 (critical)."""
        content = message.get("content", "")
        role = message.get("role", "")

        if role in self.preserve_roles:
            return 1.0

        if not content.strip():
            return 0.0

        score = 0.5  # base score

        # Penalize short, low-value messages
        for pattern in self.LOW_VALUE_PATTERNS:
            if pattern.match(content.strip()):
                score -= 0.3

        # Reward high-value content
        for pattern in self.HIGH_VALUE_PATTERNS:
            if pattern.search(content):
                score += 0.15

        # Length bonus — longer messages tend to carry more information
        word_count = len(content.split())
        if word_count > 20:
            score += 0.1
        elif word_count < 3:
            score -= 0.1

        return max(0.0, min(1.0, score))

    def prune(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Remove messages scoring below the threshold."""
        return [m for m in messages if self.score(m) >= self.threshold]

    def prune_with_scores(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, Any]]:
        """Return messages with their scores, dropping those below threshold."""
        results = []
        for m in messages:
            s = self.score(m)
            if s >= self.threshold:
                results.append({**m, "_score": round(s, 3)})
        return results

    def stats(
        self,
        original: list[dict[str, str]],
        pruned: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Return pruning statistics."""
        return {
            "original_count": len(original),
            "pruned_count": len(pruned),
            "removed": len(original) - len(pruned),
            "removal_pct": round(
                (1 - len(pruned) / len(original)) * 100, 1
            )
            if original
            else 0.0,
        }
