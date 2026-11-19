# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for POST /admin/services/{id}/catalog/refresh endpoint."""

import asyncio
import time
from collections.abc import Generator
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from starlette.testclient import TestClient

import server.api.services as services_module
from server.api.services import refresh_catalog, router
from server.core.dependencies import auth_admin, get_services_manager
from server.models.services import CatalogRefreshOut
from server.utils.core import PromiseWithProgress, Stream, StreamChunk

SERVICE_ID = "ollama"


@pytest.fixture(autouse=True)
def clear_cache() -> None:
    services_module.catalog_refresh_cache.clear()


@pytest.fixture
def services_manager() -> MagicMock:
    manager = MagicMock()

    async def _refresh_catalog(*_args: object, **_kwargs: object) -> PromiseWithProgress[CatalogRefreshOut, object]:
        return PromiseWithProgress(value=CatalogRefreshOut(added=10, total=700))

    manager.refresh_catalog = AsyncMock(side_effect=_refresh_catalog)
    return manager


@pytest.fixture(scope="module")
def shared_app() -> FastAPI:
    # Route registration is the slow part of building the app, so do it once per module.
    # Tests must not use this directly; they go through `app`, which isolates `dependency_overrides`.
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture
def app(shared_app: FastAPI) -> Generator[FastAPI]:
    """Shared app with no dependency overrides; overrides set by the test are cleared on teardown."""
    shared_app.dependency_overrides.clear()
    yield shared_app
    shared_app.dependency_overrides.clear()


@pytest.fixture
def client(app: FastAPI, services_manager: MagicMock) -> TestClient:
    app.dependency_overrides[get_services_manager] = lambda: services_manager
    app.dependency_overrides[auth_admin] = lambda: "admin"
    return TestClient(app)


def test_refresh_catalog_success_returns_counts(client: TestClient, services_manager: MagicMock) -> None:
    response = client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    assert response.status_code == 200
    data = response.json()
    assert data["added"] == 10
    assert data["total"] == 700


def test_refresh_catalog_cache_hit_skips_fetch(client: TestClient, services_manager: MagicMock) -> None:
    client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    assert services_manager.refresh_catalog.call_count == 1


def test_refresh_catalog_cache_hit_returns_same_counts(client: TestClient, services_manager: MagicMock) -> None:
    client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    response = client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    data = response.json()
    assert data["added"] == 10
    assert data["total"] == 700


def test_refresh_catalog_force_bypasses_cache(client: TestClient, services_manager: MagicMock) -> None:
    client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh?force=true")
    assert services_manager.refresh_catalog.call_count == 2


def test_refresh_catalog_cache_expires(client: TestClient, services_manager: MagicMock) -> None:
    client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    added, total, _ = services_module.catalog_refresh_cache[SERVICE_ID]
    services_module.catalog_refresh_cache[SERVICE_ID] = (added, total, time.monotonic() - (6 * 3600 + 1))

    client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    assert services_manager.refresh_catalog.call_count == 2


def test_refresh_catalog_upstream_error_returns_502(client: TestClient, services_manager: MagicMock) -> None:
    services_manager.refresh_catalog = AsyncMock(side_effect=HTTPException(502, "Upstream unavailable"))
    response = client.post(f"/admin/services/{SERVICE_ID}/catalog/refresh")
    assert response.status_code == 502


def test_refresh_catalog_unsupported_service_returns_405(client: TestClient, services_manager: MagicMock) -> None:
    services_manager.refresh_catalog = AsyncMock(side_effect=HTTPException(405, "Not supported"))
    response = client.post("/admin/services/vllm/catalog/refresh")
    assert response.status_code == 405


@pytest.mark.asyncio
async def test_refresh_catalog_streaming_updates_cache_once_done() -> None:
    """A streaming (background-job) refresh, as used by vLLM/llama.cpp, still populates the cache."""
    services_module.catalog_refresh_cache.clear()

    async def fetch_func(_stream: Stream[StreamChunk]) -> CatalogRefreshOut:
        return CatalogRefreshOut(added=3, total=50)

    async def _refresh_catalog(*_args: object, **_kwargs: object) -> PromiseWithProgress[CatalogRefreshOut, StreamChunk]:
        return PromiseWithProgress(func=fetch_func)

    manager = MagicMock()
    manager.refresh_catalog = AsyncMock(side_effect=_refresh_catalog)

    response = await refresh_catalog("vllm", manager, "admin", False)

    async for _chunk in response.body_iterator:  # pyright: ignore[reportAttributeAccessIssue]
        pass
    await asyncio.sleep(0)

    assert services_module.catalog_refresh_cache["vllm"][:2] == (3, 50)
