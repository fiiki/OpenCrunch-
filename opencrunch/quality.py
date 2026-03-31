"""Quality scorer for evaluating conversation compression fidelity."""

from __future__ import annotations

import math
from typing import Any


class QualityScorer:
    """Measures how well a compressed conversation preserves the original meaning.

    Metrics:
        - coverage: fraction of original key-terms retained
        - coherence: structural integrity (role ordering, no orphaned replies)
        - information_density: ratio of unique terms to total words
    """

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = weights or {
            "coverage": 0.5,
            "coherence": 0.3,
            "information_density": 0.2,
        }
        total = sum(self.weights.values())
        if not math.isclose(total, 1.0, rel_tol=1e-3):
            raise ValueError(f"Weights must sum to 1.0, got {total}")

    def coverage(
        self,
        original: list[dict[str, str]],
        compressed: list[dict[str, str]],
    ) -> float:
        """Fraction of original key-terms that appear in the compressed version."""
        orig_terms = self._extract_terms(original)
        comp_terms = self._extract_terms(compressed)
        if not orig_terms:
            return 1.0
        return len(orig_terms & comp_terms) / len(orig_terms)

    def coherence(self, messages: list[dict[str, str]]) -> float:
        """Score structural integrity of the conversation (0.0–1.0)."""
        if len(messages) <= 1:
            return 1.0

        score = 1.0
        penalty_per = 1.0 / len(messages)

        for i in range(1, len(messages)):
            curr_role = messages[i].get("role", "")
            prev_role = messages[i - 1].get("role", "")
            # Penalize consecutive messages from the same non-system role
            if curr_role == prev_role and curr_role != "system":
                score -= penalty_per
            # Penalize empty messages
            if not messages[i].get("content", "").strip():
                score -= penalty_per

        return max(0.0, min(1.0, score))

    def information_density(self, messages: list[dict[str, str]]) -> float:
        """Ratio of unique terms to total word count (higher = denser)."""
        all_words: list[str] = []
        for m in messages:
            all_words.extend(m.get("content", "").lower().split())
        if not all_words:
            return 0.0
        return len(set(all_words)) / len(all_words)

    def score(
        self,
        original: list[dict[str, str]],
        compressed: list[dict[str, str]],
    ) -> float:
        """Compute a weighted quality score (0.0–1.0)."""
        metrics = {
            "coverage": self.coverage(original, compressed),
            "coherence": self.coherence(compressed),
            "information_density": self.information_density(compressed),
        }
        return sum(self.weights[k] * metrics[k] for k in self.weights)

    def report(
        self,
        original: list[dict[str, str]],
        compressed: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Full quality report with individual metrics and final score."""
        metrics = {
            "coverage": round(self.coverage(original, compressed), 3),
            "coherence": round(self.coherence(compressed), 3),
            "information_density": round(self.information_density(compressed), 3),
        }
        metrics["overall"] = round(
            sum(self.weights[k] * metrics[k] for k in self.weights), 3
        )
        return metrics

    @staticmethod
    def _extract_terms(messages: list[dict[str, str]]) -> set[str]:
        """Extract significant terms (length >= 4) from messages."""
        terms: set[str] = set()
        for m in messages:
            for word in m.get("content", "").lower().split():
                cleaned = word.strip(".,!?;:\"'()[]{}").lower()
                if len(cleaned) >= 4:
                    terms.add(cleaned)
        return terms
