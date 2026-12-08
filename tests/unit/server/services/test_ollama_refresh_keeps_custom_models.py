# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Custom models of the `ollama` service across a catalog refresh."""

from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from server.services.base2_service import Instance, InstanceConfig
from server.services.ollama_service import OllamaModel, OllamaService

_CUSTOM_ID = "my-test-model"
_CUSTOM_MODEL_ID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def _make_service() -> OllamaService:
    svc = object.__new__(OllamaService)
    svc._dynamic_models = {}  # pyright: ignore[reportPrivateUsage]
    svc.instances_info = {"default": Instance(None, None, {}, InstanceConfig())}
    svc.models = {}
    svc.load_default_models("default")
    svc.models["default"][_CUSTOM_ID] = OllamaModel(
        id=_CUSTOM_ID,
        size="1 GB",
        type="embedding",
        hash=_CUSTOM_ID,
        context=None,
        custom=_CUSTOM_MODEL_ID,
    )
    return svc


@pytest.fixture
def library() -> Iterator[MagicMock]:
    with patch("server.services.ollama_service.OllamaCatalogClient") as client_cls:
        yield client_cls.return_value


@pytest.mark.asyncio
async def test_refresh_catalog_keeps_custom_model_that_is_not_installed(library: MagicMock) -> None:
    library.fetch_trending = AsyncMock(return_value=[{"id": "new-model:7b", "size": "4.0 GB", "hash": "abc"}])
    svc = _make_service()

    result = await (await svc.refresh_catalog()).wait()

    assert result.added == 1
    assert "new-model:7b" in svc.models["default"]
    assert svc.models["default"][_CUSTOM_ID].custom == _CUSTOM_MODEL_ID


@pytest.mark.asyncio
async def test_refresh_catalog_keeps_custom_model_when_library_lists_its_id(library: MagicMock) -> None:
    library.fetch_trending = AsyncMock(return_value=[{"id": _CUSTOM_ID, "size": "2.0 GB", "hash": "def"}])
    svc = _make_service()

    await (await svc.refresh_catalog()).wait()

    model = svc.models["default"][_CUSTOM_ID]
    assert model.custom == _CUSTOM_MODEL_ID
    assert model.type == "embedding"
