"""Tests for the Pruner module."""

import pytest
from opencrunch.pruner import Pruner


@pytest.fixture
def mixed_messages():
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Can you help me write a Python function to sort a list?"},
        {"role": "assistant", "content": "```python\ndef sort_list(items):\n    return sorted(items)\n```"},
        {"role": "user", "content": "ok"},
        {"role": "user", "content": "thanks"},
        {"role": "user", "content": ""},
        {"role": "user", "content": "How does the sorted() function handle custom objects?"},
    ]


class TestPrunerInit:
    def test_valid_threshold(self):
        p = Pruner(threshold=0.5)
        assert p.threshold == 0.5

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            Pruner(threshold=1.5)

    def test_preserve_roles_default(self):
        p = Pruner()
        assert "system" in p.preserve_roles


class TestScoring:
    def test_system_messages_score_high(self):
        p = Pruner()
        msg = {"role": "system", "content": "You are helpful."}
        assert p.score(msg) == 1.0

    def test_empty_content_scores_zero(self):
        p = Pruner()
        msg = {"role": "user", "content": ""}
        assert p.score(msg) == 0.0

    def test_low_value_messages_score_low(self):
        p = Pruner()
        for content in ["ok", "sure", "thanks", "yep", "k"]:
            msg = {"role": "user", "content": content}
            assert p.score(msg) < 0.4, f"'{content}' scored too high"

    def test_code_content_scores_high(self):
        p = Pruner()
        msg = {"role": "assistant", "content": "def my_function():\n    return 42"}
        assert p.score(msg) >= 0.5

    def test_question_scores_higher(self):
        p = Pruner()
        msg = {"role": "user", "content": "How does this work?"}
        assert p.score(msg) >= 0.5


class TestPruning:
    def test_removes_low_value_messages(self, mixed_messages):
        p = Pruner(threshold=0.3)
        result = p.prune(mixed_messages)
        contents = [m.get("content", "") for m in result]
        assert "" not in contents
        assert "ok" not in contents

    def test_preserves_system_messages(self, mixed_messages):
        p = Pruner(threshold=0.9)
        result = p.prune(mixed_messages)
        system_msgs = [m for m in result if m["role"] == "system"]
        assert len(system_msgs) == 1

    def test_prune_with_scores_includes_score(self, mixed_messages):
        p = Pruner(threshold=0.3)
        result = p.prune_with_scores(mixed_messages)
        for m in result:
            assert "_score" in m
            assert m["_score"] >= 0.3


class TestStats:
    def test_stats_returns_expected_keys(self, mixed_messages):
        p = Pruner()
        pruned = p.prune(mixed_messages)
        stats = p.stats(mixed_messages, pruned)
        assert "original_count" in stats
        assert "pruned_count" in stats
        assert "removed" in stats
        assert "removal_pct" in stats
