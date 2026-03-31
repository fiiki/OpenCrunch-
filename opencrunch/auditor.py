"""Auditor module for tracking and reporting compression operations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AuditRecord:
    """A single audit record for a compression operation."""

    timestamp: float
    strategy: str
    original_messages: int
    result_messages: int
    original_tokens: int
    result_tokens: int
    quality_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def reduction_pct(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return round((1 - self.result_tokens / self.original_tokens) * 100, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "strategy": self.strategy,
            "original_messages": self.original_messages,
            "result_messages": self.result_messages,
            "original_tokens": self.original_tokens,
            "result_tokens": self.result_tokens,
            "reduction_pct": self.reduction_pct,
            "quality_score": self.quality_score,
            "metadata": self.metadata,
        }


class Auditor:
    """Tracks compression operations and provides aggregate reporting."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    def record(
        self,
        strategy: str,
        original: list[dict[str, str]],
        result: list[dict[str, str]],
        quality_score: float | None = None,
        **metadata: Any,
    ) -> AuditRecord:
        """Record a compression operation."""
        entry = AuditRecord(
            timestamp=time.time(),
            strategy=strategy,
            original_messages=len(original),
            result_messages=len(result),
            original_tokens=self._estimate_tokens(original),
            result_tokens=self._estimate_tokens(result),
            quality_score=quality_score,
            metadata=metadata,
        )
        self._records.append(entry)
        return entry

    @property
    def records(self) -> list[AuditRecord]:
        return list(self._records)

    def summary(self) -> dict[str, Any]:
        """Aggregate summary across all recorded operations."""
        if not self._records:
            return {"total_operations": 0}

        total_orig = sum(r.original_tokens for r in self._records)
        total_result = sum(r.result_tokens for r in self._records)
        quality_scores = [r.quality_score for r in self._records if r.quality_score is not None]

        return {
            "total_operations": len(self._records),
            "total_original_tokens": total_orig,
            "total_result_tokens": total_result,
            "total_tokens_saved": total_orig - total_result,
            "avg_reduction_pct": round(
                sum(r.reduction_pct for r in self._records) / len(self._records), 1
            ),
            "avg_quality_score": round(
                sum(quality_scores) / len(quality_scores), 3
            )
            if quality_scores
            else None,
            "strategies_used": list({r.strategy for r in self._records}),
        }

    def clear(self) -> None:
        """Clear all records."""
        self._records.clear()

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, str]]) -> int:
        return sum(len(m.get("content", "")) for m in messages) // 4
