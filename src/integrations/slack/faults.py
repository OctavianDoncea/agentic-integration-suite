"""Fault injection for the real Slack client, for watching reconciliation work."""

from __future__ import annotations
import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)
_already_lost: set[tuple[str, str]] = set()

def reset() -> None:
    _already_lost.clear()

class LostResponseClient:
    """Wraps a real Slack client and drops the response to each message's first post."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def chat_postMessage(self, *, channel: str, text: str) -> Any:
        response = await self._inner.chat_postMessage(channel=channel, text=text)
        marker = (channel, text)

        if marker not in _already_lost:
            _already_lost.add(marker)
            logger.warning('Fault injection: delivered a Slack post and dropped its response.')
            raise asyncio.TimeoutError()

        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)