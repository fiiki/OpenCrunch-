"""Anthropic API wrapper with automatic context compression."""

from __future__ import annotations

from typing import Any

from opencrunch.wrappers.base import BaseWrapper


class AnthropicWrapper(BaseWrapper):
    """Wraps the Anthropic Messages API with transparent compression.

    Usage::

        from opencrunch.wrappers import AnthropicWrapper

        wrapper = AnthropicWrapper(api_key="sk-ant-...", model="claude-sonnet-4-20250514")
        response = wrapper.send(messages)
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
        strategy: str = "trim",
        prune_threshold: float = 0.3,
        auto_compress: bool = True,
        **client_kwargs: Any,
    ) -> None:
        super().__init__(
            strategy=strategy,
            prune_threshold=prune_threshold,
            auto_compress=auto_compress,
        )
        self.model = model
        self.max_tokens = max_tokens
        self._client: Any = None
        self._api_key = api_key
        self._client_kwargs = client_kwargs

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from anthropic import Anthropic
            except ImportError:
                raise ImportError(
                    "anthropic package is required: pip install anthropic"
                )
            self._client = Anthropic(api_key=self._api_key, **self._client_kwargs)
        return self._client

    def _send(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        """Send compressed messages via the Anthropic API."""
        client = self._get_client()

        # Separate system message from conversation messages
        system_msg = None
        conversation = []
        for m in messages:
            if m.get("role") == "system":
                system_msg = m.get("content", "")
            else:
                conversation.append(m)

        create_kwargs: dict[str, Any] = {
            "model": kwargs.pop("model", self.model),
            "max_tokens": kwargs.pop("max_tokens", self.max_tokens),
            "messages": conversation,
            **kwargs,
        }
        if system_msg:
            create_kwargs["system"] = system_msg

        return client.messages.create(**create_kwargs)
