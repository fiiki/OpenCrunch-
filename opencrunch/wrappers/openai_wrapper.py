"""OpenAI API wrapper with automatic context compression."""

from __future__ import annotations

from typing import Any

from opencrunch.wrappers.base import BaseWrapper


class OpenAIWrapper(BaseWrapper):
    """Wraps the OpenAI ChatCompletion API with transparent compression.

    Usage::

        from opencrunch.wrappers import OpenAIWrapper

        wrapper = OpenAIWrapper(api_key="sk-...", model="gpt-4")
        response = wrapper.send(messages)
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4",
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
        self._client: Any = None
        self._api_key = api_key
        self._client_kwargs = client_kwargs

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "openai package is required: pip install openai"
                )
            self._client = OpenAI(api_key=self._api_key, **self._client_kwargs)
        return self._client

    def _send(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        """Send compressed messages via the OpenAI API."""
        client = self._get_client()
        return client.chat.completions.create(
            model=kwargs.pop("model", self.model),
            messages=messages,
            **kwargs,
        )
