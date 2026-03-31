"""Base wrapper providing compression pipeline for any LLM API."""

from __future__ import annotations

from typing import Any

from opencrunch.compressor import Compressor
from opencrunch.pruner import Pruner
from opencrunch.quality import QualityScorer
from opencrunch.auditor import Auditor


class BaseWrapper:
    """Base class for LLM API wrappers with automatic context compression.

    Subclasses implement ``_send()`` to call their specific API.
    The wrapper automatically compresses the conversation before sending.
    """

    def __init__(
        self,
        strategy: str = "trim",
        prune_threshold: float = 0.3,
        auto_compress: bool = True,
    ) -> None:
        self.compressor = Compressor(strategy=strategy)
        self.pruner = Pruner(threshold=prune_threshold)
        self.quality_scorer = QualityScorer()
        self.auditor = Auditor()
        self.auto_compress = auto_compress

    def prepare(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Run the full compression pipeline on messages."""
        if not self.auto_compress:
            return list(messages)

        compressed = self.compressor.compress(messages)
        pruned = self.pruner.prune(compressed)

        quality = self.quality_scorer.score(messages, pruned)
        self.auditor.record(
            strategy=self.compressor.strategy,
            original=messages,
            result=pruned,
            quality_score=quality,
        )
        return pruned

    def send(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        """Compress messages and send to the LLM API."""
        prepared = self.prepare(messages)
        return self._send(prepared, **kwargs)

    def _send(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        """Subclasses must implement the actual API call."""
        raise NotImplementedError("Subclasses must implement _send()")

    def get_audit_summary(self) -> dict[str, Any]:
        """Return audit summary for all operations through this wrapper."""
        return self.auditor.summary()
