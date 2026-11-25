# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for AdapterRegistryDownloader."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from fastapi import HTTPException
from multidict import CIMultiDict, CIMultiDictProxy

from server.utils.core import DownloadedPacket, HttpClientError, PreDownloadPacket, SuccessDownloadPacket
from server.utils.model_downloader import AdapterRegistryDownloader


@pytest.fixture
def downloader() -> AdapterRegistryDownloader:
    return AdapterRegistryDownloader(secret="test-secret")


@pytest.fixture
def downloader_no_secret() -> AdapterRegistryDownloader:
    return AdapterRegistryDownloader(secret="")


async def _fake_download_file(url: str, file_path: Path, headers: dict[str, str]):
    """Simulate download_file by creating a non-empty file and yielding packets."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(b"fake-adapter-data")
    yield PreDownloadPacket(17)
    yield DownloadedPacket(17)


@pytest.mark.asyncio
async def test_download_passes_url_through(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify the URL is passed to download_file as-is."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"

    captured_url = None

    async def capture_download(url: str, file_path: Path, headers: dict[str, str]):
        nonlocal captured_url
        captured_url = url
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"data")
        yield PreDownloadPacket(4)

    with patch("server.utils.model_downloader.download_file", side_effect=capture_download):
        async for _ in downloader.download("http://registry.local:5000/pirate-llama/adapter.gguf", model_dir, temp_dir):
            pass

    assert captured_url == "http://registry.local:5000/pirate-llama/adapter.gguf"


@pytest.mark.asyncio
async def test_download_yields_packets_and_success(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify the download yields PreDownloadPacket, DownloadedPacket, and SuccessDownloadPacket."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"

    with patch("server.utils.model_downloader.download_file", side_effect=_fake_download_file):
        packets = [p async for p in downloader.download("http://registry.local:5000/my-model/adapter.gguf", model_dir, temp_dir)]

    assert isinstance(packets[0], PreDownloadPacket)
    assert isinstance(packets[1], DownloadedPacket)
    assert isinstance(packets[-1], SuccessDownloadPacket)
    assert packets[-1].local_path == model_dir / "adapter.gguf"
    assert (model_dir / "adapter.gguf").exists()


@pytest.mark.asyncio
async def test_download_uses_custom_filename(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify the filename parameter overrides the default adapter.gguf."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"
    url = "http://registry.local:5000/my-model/adapter.gguf"

    with patch("server.utils.model_downloader.download_file", side_effect=_fake_download_file):
        packets = [p async for p in downloader.download(url, model_dir, temp_dir, "custom.gguf")]

    success = packets[-1]
    assert isinstance(success, SuccessDownloadPacket)
    assert success.local_path == model_dir / "custom.gguf"
    assert success.filename == "custom.gguf"


@pytest.mark.asyncio
async def test_download_skips_if_file_exists(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify download is skipped when the target file already exists."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "adapter.gguf").write_bytes(b"existing")
    temp_dir = tmp_path / "temp"
    mock_download = AsyncMock()

    with patch("server.utils.model_downloader.download_file", mock_download):
        packets = [p async for p in downloader.download("http://registry.local:5000/my-model/adapter.gguf", model_dir, temp_dir)]

    assert mock_download.call_count == 0
    assert len(packets) == 1
    assert isinstance(packets[0], SuccessDownloadPacket)


@pytest.mark.asyncio
async def test_download_passes_bearer_headers(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify Bearer token headers are passed to download_file."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"
    captured_headers = None

    async def capture_headers(url: str, file_path: Path, headers: dict[str, str]):
        nonlocal captured_headers
        captured_headers = headers
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"data")
        yield PreDownloadPacket(4)

    with patch("server.utils.model_downloader.download_file", side_effect=capture_headers):
        async for _ in downloader.download("http://registry.local:5000/my-model/adapter.gguf", model_dir, temp_dir):
            pass

    assert captured_headers == {"Authorization": "Bearer test-secret"}


@pytest.mark.asyncio
async def test_download_no_secret_sends_empty_headers(downloader_no_secret: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify empty headers are sent when no secret is configured."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"

    captured_headers = None

    async def capture_headers(url: str, file_path: Path, headers: dict[str, str]):
        nonlocal captured_headers
        captured_headers = headers
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"data")
        yield PreDownloadPacket(4)

    with patch("server.utils.model_downloader.download_file", side_effect=capture_headers):
        async for _ in downloader_no_secret.download("http://registry.local:5000/my-model/adapter.gguf", model_dir, temp_dir):
            pass

    assert captured_headers == {}


@pytest.mark.asyncio
async def test_download_handles_401_error(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify HttpClientError with 401 is converted to HTTPException with friendly message."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"

    async def fail_download(url: str, file_path: Path, headers: dict[str, str]):
        raise HttpClientError(message="401 Unauthorized", status_code=401, headers=CIMultiDictProxy(CIMultiDict()), body="401")
        yield  # make it an async generator

    with patch("server.utils.model_downloader.download_file", side_effect=fail_download), pytest.raises(HTTPException) as exc_info:
        async for _ in downloader.download("http://registry.local:5000/my-model/adapter.gguf", model_dir, temp_dir):
            pass

    assert exc_info.value.status_code == 500
    assert "Adapter registry authentication failed" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_download_cleans_temp_on_error(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """Verify temp files are cleaned up when download fails."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"

    async def fail_after_write(url: str, file_path: Path, headers: dict[str, str]):
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"partial")
        raise HttpClientError(message="500 Server Error", status_code=500, headers=CIMultiDictProxy(CIMultiDict()), body="error")
        yield  # make it an async generator

    with patch("server.utils.model_downloader.download_file", side_effect=fail_after_write), pytest.raises(HTTPException):
        async for _ in downloader.download("http://registry.local:5000/my-model/adapter.gguf", model_dir, temp_dir):
            pass

    # Temp dir should have no leftover files
    if temp_dir.exists():
        assert list(temp_dir.iterdir()) == []


@pytest.mark.parametrize(
    "url",
    ["http://registry.local:5000/my-model/adapter.gguf", "https://huggingface.co/model"],
)
def test_check_url_always_false(downloader: AdapterRegistryDownloader, url: str) -> None:
    assert downloader.check_url(url) is False


@pytest.mark.asyncio
async def test_download_interrupted_raises_502_and_removes_partial_file(downloader: AdapterRegistryDownloader, tmp_path: Path) -> None:
    """A connection cut mid-download answers 502 without the URL and leaves no partial file behind."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    temp_dir = tmp_path / "temp"

    async def cut_download(url: str, file_path: Path, headers: dict[str, str]):
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"partial")
        raise aiohttp.ClientPayloadError("Response payload is not completed")
        yield  # make it an async generator

    with patch("server.utils.model_downloader.download_file", side_effect=cut_download), pytest.raises(HTTPException) as exc_info:
        async for _ in downloader.download("http://registry.local:5000/pirate-llama/adapter.gguf", model_dir, temp_dir):
            pass

    assert exc_info.value.status_code == 502
    assert "registry.local" not in str(exc_info.value.detail)
    assert list(temp_dir.iterdir()) == []
    assert list(model_dir.iterdir()) == []
