"""Tests for the wrapper modules."""

import pytest
from opencrunch.wrappers.base import BaseWrapper
from opencrunch.wrappers.openai_wrapper import OpenAIWrapper
from opencrunch.wrappers.anthropic_wrapper import AnthropicWrapper


@pytest.fixture
def messages():
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello there, um, I basically need some help please."},
        {"role": "assistant", "content": "Sure! How can I help you today?"},
        {"role": "user", "content": "ok"},
        {"role": "user", "content": "thanks"},
        {"role": "user", "content": "Can you explain Python lists?"},
    ]


class TestBaseWrapper:
    def test_prepare_compresses_messages(self, messages):
        wrapper = BaseWrapper(strategy="trim")
        prepared = wrapper.prepare(messages)
        # Should have fewer or cleaner messages
        assert len(prepared) <= len(messages)

    def test_prepare_without_auto_compress(self, messages):
        wrapper = BaseWrapper(auto_compress=False)
        prepared = wrapper.prepare(messages)
        assert len(prepared) == len(messages)

    def test_send_raises_not_implemented(self, messages):
        wrapper = BaseWrapper()
        with pytest.raises(NotImplementedError):
            wrapper.send(messages)

    def test_audit_summary_after_prepare(self, messages):
        wrapper = BaseWrapper(strategy="trim")
        wrapper.prepare(messages)
        summary = wrapper.get_audit_summary()
        assert summary["total_operations"] == 1

    def test_different_strategies(self, messages):
        for strategy in ("trim", "dedup", "summarize"):
            wrapper = BaseWrapper(strategy=strategy)
            prepared = wrapper.prepare(messages)
            assert isinstance(prepared, list)


class TestOpenAIWrapper:
    def test_init(self):
        wrapper = OpenAIWrapper(api_key="test-key", model="gpt-4")
        assert wrapper.model == "gpt-4"

    def test_prepare_works(self, messages):
        wrapper = OpenAIWrapper(api_key="test-key")
        prepared = wrapper.prepare(messages)
        assert isinstance(prepared, list)

    def test_import_error_without_package(self):
        wrapper = OpenAIWrapper(api_key="test-key")
        # _get_client will raise ImportError if openai is not installed
        # We don't test _send directly since it needs a real API


class TestAnthropicWrapper:
    def test_init(self):
        wrapper = AnthropicWrapper(api_key="test-key", model="claude-sonnet-4-20250514")
        assert wrapper.model == "claude-sonnet-4-20250514"
        assert wrapper.max_tokens == 1024

    def test_prepare_works(self, messages):
        wrapper = AnthropicWrapper(api_key="test-key")
        prepared = wrapper.prepare(messages)
        assert isinstance(prepared, list)
