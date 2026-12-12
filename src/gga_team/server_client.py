"""Localhost vLLM / SGLang / llama.cpp OpenAI-compatible HTTP client."""
from __future__ import annotations

import asyncio
import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class ServerConfig:
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "default"
    api_key: str = "EMPTY"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 256
    connect_timeout_s: float = 1.5
    request_timeout_s: float = 4.0


class LocalLLMClient:
    """Zero-dependency HTTP client for local OpenAI-compatible inference servers."""

    def __init__(self, config: ServerConfig | None = None) -> None:
        self.config = config or ServerConfig()

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

    def health_check(self, timeout_s: float | None = None) -> bool:
        """Check whether the localhost server responds on /models."""
        if not self.config.enabled:
            return False
        url = f"{self.config.base_url.rstrip('/')}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        timeout = self.config.connect_timeout_s if timeout_s is None else timeout_s
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    @staticmethod
    def encode_image_data_url(jpeg_bytes: bytes) -> str:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def build_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: bytes | None = None,
    ) -> list[dict[str, Any]]:
        """Build an OpenAI chat-completions payload with optional JPEG image."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if image_jpeg:
            content: Any = [
                {"type": "text", "text": user_prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": self.encode_image_data_url(image_jpeg)},
                },
            ]
        else:
            content = user_prompt
        messages.append({"role": "user", "content": content})
        return messages

    def chat_completion_sync(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> str | None:
        """Synchronous /chat/completions call returning assistant text or None on failure."""
        if not self.config.enabled:
            return None
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        timeout = self.config.request_timeout_s if timeout_s is None else timeout_s
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return None
        choices = body.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        content = message.get("content")
        return content if isinstance(content, str) else None

    async def chat_completion_async(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> str | None:
        """Async wrapper around chat_completion_sync for background Coach tasks."""
        return await asyncio.to_thread(
            self.chat_completion_sync,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
