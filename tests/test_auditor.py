"""Tests for the Auditor module."""

import pytest
from opencrunch.auditor import Auditor, AuditRecord


@pytest.fixture
def sample_original():
    return [
        {"role": "user", "content": "Hello, how are you doing today?"},
        {"role": "assistant", "content": "I'm doing great, thanks for asking!"},
        {"role": "user", "content": "Can you help me with something?"},
    ]


@pytest.fixture
def sample_result():
    return [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "Great, thanks!"},
    ]


class TestAuditRecord:
    def test_reduction_pct(self):
        record = AuditRecord(
            timestamp=0.0,
            strategy="trim",
            original_messages=3,
            result_messages=2,
            original_tokens=100,
            result_tokens=60,
        )
        assert record.reduction_pct == 40.0

    def test_reduction_pct_zero_tokens(self):
        record = AuditRecord(
            timestamp=0.0,
            strategy="trim",
            original_messages=0,
            result_messages=0,
            original_tokens=0,
            result_tokens=0,
        )
        assert record.reduction_pct == 0.0

    def test_to_dict(self):
        record = AuditRecord(
            timestamp=1.0,
            strategy="dedup",
            original_messages=5,
            result_messages=3,
            original_tokens=200,
            result_tokens=120,
            quality_score=0.85,
        )
        d = record.to_dict()
        assert d["strategy"] == "dedup"
        assert d["quality_score"] == 0.85
        assert d["reduction_pct"] == 40.0


class TestAuditor:
    def test_record_creates_entry(self, sample_original, sample_result):
        auditor = Auditor()
        entry = auditor.record("trim", sample_original, sample_result, quality_score=0.9)
        assert isinstance(entry, AuditRecord)
        assert entry.strategy == "trim"
        assert len(auditor.records) == 1

    def test_multiple_records(self, sample_original, sample_result):
        auditor = Auditor()
        auditor.record("trim", sample_original, sample_result)
        auditor.record("dedup", sample_original, sample_result)
        assert len(auditor.records) == 2

    def test_summary_empty(self):
        auditor = Auditor()
        summary = auditor.summary()
        assert summary["total_operations"] == 0

    def test_summary_with_records(self, sample_original, sample_result):
        auditor = Auditor()
        auditor.record("trim", sample_original, sample_result, quality_score=0.9)
        auditor.record("dedup", sample_original, sample_result, quality_score=0.8)
        summary = auditor.summary()
        assert summary["total_operations"] == 2
        assert summary["avg_quality_score"] == 0.85
        assert "trim" in summary["strategies_used"]
        assert "dedup" in summary["strategies_used"]

    def test_clear(self, sample_original, sample_result):
        auditor = Auditor()
        auditor.record("trim", sample_original, sample_result)
        auditor.clear()
        assert len(auditor.records) == 0
