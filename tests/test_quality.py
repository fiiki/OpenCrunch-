"""Tests for the QualityScorer module."""

import pytest
from opencrunch.quality import QualityScorer


@pytest.fixture
def original():
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain Python decorators in detail."},
        {"role": "assistant", "content": "Decorators are a powerful feature in Python that allow you to modify function behavior."},
        {"role": "user", "content": "Can you show an example?"},
        {"role": "assistant", "content": "Here is an example using functools.wraps to create a timing decorator."},
    ]


@pytest.fixture
def compressed(original):
    # Simulates keeping only the last 3 messages
    return original[-3:]


class TestQualityScorerInit:
    def test_default_weights_sum_to_one(self):
        q = QualityScorer()
        assert abs(sum(q.weights.values()) - 1.0) < 0.01

    def test_invalid_weights_raise(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            QualityScorer(weights={"coverage": 0.5, "coherence": 0.5, "information_density": 0.5})


class TestCoverage:
    def test_identical_messages_full_coverage(self, original):
        q = QualityScorer()
        assert q.coverage(original, original) == 1.0

    def test_empty_compressed_zero_coverage(self, original):
        q = QualityScorer()
        assert q.coverage(original, []) == 0.0

    def test_partial_coverage(self, original, compressed):
        q = QualityScorer()
        cov = q.coverage(original, compressed)
        assert 0.0 < cov < 1.0


class TestCoherence:
    def test_well_structured_conversation(self):
        q = QualityScorer()
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ]
        assert q.coherence(msgs) == 1.0

    def test_consecutive_same_role_penalized(self):
        q = QualityScorer()
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": "Are you there?"},
            {"role": "user", "content": "Hello??"},
        ]
        assert q.coherence(msgs) < 1.0

    def test_single_message_is_coherent(self):
        q = QualityScorer()
        assert q.coherence([{"role": "user", "content": "Hi"}]) == 1.0


class TestInformationDensity:
    def test_all_unique_words(self):
        q = QualityScorer()
        msgs = [{"role": "user", "content": "alpha beta gamma delta"}]
        assert q.information_density(msgs) == 1.0

    def test_repeated_words_lower_density(self):
        q = QualityScorer()
        msgs = [{"role": "user", "content": "the the the the same same"}]
        density = q.information_density(msgs)
        assert density < 1.0

    def test_empty_messages(self):
        q = QualityScorer()
        assert q.information_density([]) == 0.0


class TestOverallScore:
    def test_score_between_zero_and_one(self, original, compressed):
        q = QualityScorer()
        score = q.score(original, compressed)
        assert 0.0 <= score <= 1.0

    def test_report_has_all_keys(self, original, compressed):
        q = QualityScorer()
        report = q.report(original, compressed)
        assert "coverage" in report
        assert "coherence" in report
        assert "information_density" in report
        assert "overall" in report
