# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""A catalog refresh of the `ollama` service when the Ollama library cannot be read."""

from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from server.services.base2_service import Instance, InstanceConfig
from server.services.ollama_service import OllamaModel, OllamaService
from server.utils.ollama_catalog import OllamaCatalogError

_EARLIER_ID = "earlier-model:7b"


def _make_service() -> OllamaService:
    svc = object.__new__(OllamaService)
    svc._dynamic_models = {  # pyright: ignore[reportPrivateUsage]
        _EARLIER_ID: OllamaModel(id=_EARLIER_ID, size="4.0 GB", type="llm", hash="abc", context=0),
    }
    svc.instances_info = {"default": Instance(None, None, {}, InstanceConfig())}
    svc.models = {}
    svc.load_default_models("default")
    return svc


@pytest.fixture
def library() -> Iterator[MagicMock]:
    with patch("server.services.ollama_service.OllamaCatalogClient") as client_cls:
        yield client_cls.return_value


@pytest.mark.asyncio
async def test_refresh_catalog_unreadable_library_raises_502(library: MagicMock) -> None:
    library.fetch_trending = AsyncMock(side_effect=OllamaCatalogError("Cannot read the Ollama library"))
    svc = _make_service()

    with pytest.raises(HTTPException) as exc_info:
        await svc.refresh_catalog()

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "Cannot read the Ollama library"


@pytest.mark.asyncio
async def test_refresh_catalog_unreadable_library_leaves_catalog_unchanged(library: MagicMock) -> None:
    library.fetch_trending = AsyncMock(side_effect=OllamaCatalogError("Cannot read the Ollama library"))
    svc = _make_service()
    models_before = dict(svc.models["default"])

    with pytest.raises(HTTPException):
        await svc.refresh_catalog()

    assert list(svc._dynamic_models) == [_EARLIER_ID]  # pyright: ignore[reportPrivateUsage]
    assert svc.models["default"] == models_before
