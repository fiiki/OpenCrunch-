"""Tests for the Compressor module."""

import pytest
from opencrunch.compressor import Compressor


@pytest.fixture
def messages():
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, um, I basically need, like, some help."},
        {"role": "assistant", "content": "Sure! How can I help you today?"},
        {"role": "user", "content": "Can you explain Python decorators?"},
        {"role": "assistant", "content": "Decorators are functions that modify other functions..."},
        {"role": "user", "content": "ok"},
        {"role": "user", "content": "thanks!!!!!!"},
    ]


class TestCompressorInit:
    def test_valid_strategies(self):
        for s in ("trim", "dedup", "summarize"):
            c = Compressor(strategy=s)
            assert c.strategy == s

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            Compressor(strategy="invalid")


class TestTrimStrategy:
    def test_removes_filler_words(self):
        c = Compressor(strategy="trim")
        msgs = [{"role": "user", "content": "I um basically just need help"}]
        result = c.compress(msgs)
        content = result[0]["content"]
        assert "um" not in content.split()
        assert "basically" not in content.split()

    def test_collapses_repeated_punctuation(self):
        c = Compressor(strategy="trim")
        msgs = [{"role": "user", "content": "Thanks!!!!"}]
        result = c.compress(msgs)
        assert result[0]["content"] == "Thanks!"

    def test_strips_excess_whitespace(self):
        c = Compressor(strategy="trim")
        msgs = [{"role": "user", "content": "hello    world"}]
        result = c.compress(msgs)
        assert result[0]["content"] == "hello world"

    def test_preserves_role(self):
        c = Compressor(strategy="trim")
        msgs = [{"role": "assistant", "content": "Hello!"}]
        result = c.compress(msgs)
        assert result[0]["role"] == "assistant"


class TestDedupStrategy:
    def test_removes_near_duplicates(self):
        c = Compressor(strategy="dedup")
        msgs = [
            {"role": "user", "content": "I need help understanding how Python decorators work in practice for my project today"},
            {"role": "user", "content": "I need help understanding how Python decorators work in practice for my big project today"},
        ]
        result = c.compress(msgs)
        assert len(result) == 1

    def test_keeps_different_messages(self):
        c = Compressor(strategy="dedup")
        msgs = [
            {"role": "user", "content": "Hello there"},
            {"role": "assistant", "content": "Hi! How can I help?"},
        ]
        result = c.compress(msgs)
        assert len(result) == 2

    def test_empty_list(self):
        c = Compressor(strategy="dedup")
        assert c.compress([]) == []


class TestSummarizeStrategy:
    def test_short_conversation_unchanged(self):
        c = Compressor(strategy="summarize")
        msgs = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        result = c.compress(msgs)
        assert len(result) == 2

    def test_long_conversation_summarized(self, messages):
        c = Compressor(strategy="summarize")
        result = c.compress(messages)
        assert len(result) == 5  # 1 summary + 4 kept
        assert result[0]["role"] == "system"
        assert "Summary" in result[0]["content"]


class TestStats:
    def test_stats_returns_expected_keys(self, messages):
        c = Compressor(strategy="trim")
        compressed = c.compress(messages)
        stats = c.stats(messages, compressed)
        assert "original_messages" in stats
        assert "compressed_messages" in stats
        assert "reduction_pct" in stats

    def test_token_estimate(self):
        c = Compressor()
        msgs = [{"role": "user", "content": "a" * 100}]
        assert c.token_estimate(msgs) == 25
