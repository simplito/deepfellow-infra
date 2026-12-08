# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Ollama library catalog client."""

import aiohttp

from server.utils.logger import logger

_CATALOG_URL = "https://ollama.com/api/tags"
_CATALOG_TIMEOUT = 15


def bytes_to_human(size_bytes: int) -> str:
    """Convert byte count to a human-readable string like '8.6 GB'."""
    gb = size_bytes / 1_000_000_000
    return f"{gb:.1f} GB"


class OllamaCatalogError(Exception):
    """The Ollama library API could not be read."""


class OllamaCatalogClient:
    """Fetches trending models from the Ollama library API."""

    async def fetch_trending(self) -> list[dict[str, str | int]]:
        """Fetch trending models from https://ollama.com/api/tags.

        Returns a list of dicts with keys: id, size, hash.
        Models with size=0 (cloud-hosted) are skipped.
        Raises OllamaCatalogError when the library cannot be reached, does not answer 200, or answers with a body that is not JSON.
        """
        try:
            timeout = aiohttp.ClientTimeout(total=_CATALOG_TIMEOUT)
            async with aiohttp.ClientSession() as session, session.get(_CATALOG_URL, timeout=timeout) as resp:
                status = resp.status
                data = await resp.json() if status == 200 else {}
        except Exception as exc:
            logger.exception("Ollama catalog fetch error")
            msg = f"Cannot read the Ollama library at {_CATALOG_URL}: {str(exc) or type(exc).__name__}"
            raise OllamaCatalogError(msg) from exc
        if status != 200:
            logger.warning("Ollama catalog fetch failed: HTTP %s", status)
            msg = f"The Ollama library at {_CATALOG_URL} answered HTTP {status}"
            raise OllamaCatalogError(msg)

        models: list[dict[str, str | int]] = []
        for entry in data.get("models", []):
            size_bytes: int = entry.get("size", 0)
            if size_bytes == 0:
                continue
            name: str = entry.get("name", "")
            if not name:
                continue
            digest: str = entry.get("digest", "")
            models.append({"id": name, "size": bytes_to_human(size_bytes), "hash": digest})
        return models
