# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for scripts/utils/hf_common.py."""

import json
import re
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from multidict import CIMultiDict

from scripts.utils.hf_common import HfErrorKind, classify_hf_error, get_model_detail_cached, get_range_with_retry


def _make_mock_session(json_data: object) -> MagicMock:
    mock_resp = AsyncMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = AsyncMock(return_value=json_data)
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_session = MagicMock()
    mock_session.get = MagicMock(return_value=mock_resp)
    return mock_session


@pytest.mark.asyncio
async def test_no_cache_dir_always_hits_network() -> None:
    session = _make_mock_session({"siblings": ["a"]})

    await get_model_detail_cached(session, "org/model")
    await get_model_detail_cached(session, "org/model")

    assert session.get.call_count == 2


@pytest.mark.asyncio
async def test_cache_miss_writes_cache_file(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["a"]})

    result = await get_model_detail_cached(session, "org/model", cache_dir=tmp_path)

    assert result == {"siblings": ["a"]}
    cached = json.loads((tmp_path / "org--model.json").read_text())
    assert cached["data"] == {"siblings": ["a"]}


@pytest.mark.asyncio
async def test_cache_hit_avoids_second_network_call(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["a"]})

    first = await get_model_detail_cached(session, "org/model", cache_dir=tmp_path)
    second = await get_model_detail_cached(session, "org/model", cache_dir=tmp_path)

    assert first == second
    assert session.get.call_count == 1


@pytest.mark.asyncio
async def test_cache_shared_across_independent_sessions(tmp_path: Path) -> None:
    """The whole point: a second script invocation (fresh session, no in-memory state) reuses the first's fetch."""
    first_session = _make_mock_session({"siblings": ["a"]})
    second_session = _make_mock_session({"siblings": ["a"]})

    await get_model_detail_cached(first_session, "org/model", cache_dir=tmp_path)
    result = await get_model_detail_cached(second_session, "org/model", cache_dir=tmp_path)

    assert result == {"siblings": ["a"]}
    second_session.get.assert_not_called()


@pytest.mark.asyncio
async def test_expired_cache_entry_refetches(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["fresh"]})
    cache_file = tmp_path / "org--model.json"
    cache_file.write_text(json.dumps({"fetched_at": 0.0, "data": {"siblings": ["stale"]}}))

    result = await get_model_detail_cached(session, "org/model", cache_dir=tmp_path, ttl_seconds=900.0)

    assert result == {"siblings": ["fresh"]}
    session.get.assert_called_once()


@pytest.mark.asyncio
async def test_corrupt_cache_file_refetches(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["fresh"]})
    cache_file = tmp_path / "org--model.json"
    cache_file.write_text("not valid json")

    result = await get_model_detail_cached(session, "org/model", cache_dir=tmp_path)

    assert result == {"siblings": ["fresh"]}


@pytest.mark.asyncio
async def test_model_id_with_slash_sanitized_to_flat_filename(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": []})

    await get_model_detail_cached(session, "org/sub/model", cache_dir=tmp_path)

    assert (tmp_path / "org--sub--model.json").exists()


@pytest.mark.asyncio
async def test_different_model_ids_do_not_share_cache(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["a"]})

    await get_model_detail_cached(session, "org/model-a", cache_dir=tmp_path)
    await get_model_detail_cached(session, "org/model-b", cache_dir=tmp_path)

    assert session.get.call_count == 2


@pytest.mark.asyncio
async def test_wrong_shape_cache_file_refetches(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["fresh"]})
    (tmp_path / "org--model.json").write_text(json.dumps(["not", "a", "dict"]))

    result = await get_model_detail_cached(session, "org/model", cache_dir=tmp_path)

    assert result == {"siblings": ["fresh"]}


@pytest.mark.asyncio
async def test_fresh_cache_entry_within_ttl_is_used(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["fresh"]})
    (tmp_path / "org--model.json").write_text(json.dumps({"fetched_at": time.time() - 10, "data": {"siblings": ["cached"]}}))

    result = await get_model_detail_cached(session, "org/model", cache_dir=tmp_path, ttl_seconds=900.0)

    assert result == {"siblings": ["cached"]}
    session.get.assert_not_called()


@pytest.mark.asyncio
async def test_cache_write_failure_still_returns_data(tmp_path: Path) -> None:
    session = _make_mock_session({"siblings": ["a"]})
    blocker = tmp_path / "blocked"
    blocker.write_text("a file, so mkdir of a child dir fails")

    result = await get_model_detail_cached(session, "org/model", cache_dir=blocker / "cache")

    assert result == {"siblings": ["a"]}


def _response_error(status: int, error_code: str | None = None) -> aiohttp.ClientResponseError:
    headers = CIMultiDict({"X-Error-Code": error_code}) if error_code else None
    return aiohttp.ClientResponseError(MagicMock(), (), status=status, headers=headers)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_response_error(404), HfErrorKind.NOT_FOUND),
        (_response_error(404, "RepoNotFound"), HfErrorKind.NOT_FOUND),
        (_response_error(404, "RevisionNotFound"), HfErrorKind.REVISION_NOT_FOUND),
        (_response_error(401), HfErrorKind.NO_ACCESS),
        (_response_error(403), HfErrorKind.NO_ACCESS),
        (_response_error(401, "GatedRepo"), HfErrorKind.GATED),
        (_response_error(403, "GatedRepo"), HfErrorKind.GATED),
        (_response_error(429), HfErrorKind.UNAVAILABLE),
        (_response_error(503), HfErrorKind.UNAVAILABLE),
        (aiohttp.ClientConnectionError("boom"), HfErrorKind.UNAVAILABLE),
        (TimeoutError(), HfErrorKind.UNAVAILABLE),
        (ValueError("not an HTTP failure"), HfErrorKind.UNAVAILABLE),
    ],
    ids=(
        "404",
        "404_repo_not_found",
        "404_revision_not_found",
        "401_missing_or_private",
        "403_no_access",
        "401_gated",
        "403_gated",
        "429_rate_limited",
        "503_outage",
        "connection_error",
        "timeout",
        "non_http_error",
    ),
)
def test_classify_hf_error_maps_status_and_error_code(exc: Exception, expected: HfErrorKind) -> None:
    result = classify_hf_error(exc)

    assert result is expected


class _RangeServer:
    """Answers a range request, after the given error statuses, from a blob; `ignore_range` makes it answer 200 with the whole blob."""

    def __init__(self, blob: bytes, errors: list[int], *, ignore_range: bool = False) -> None:
        self.blob = blob
        self.errors = errors
        self.ignore_range = ignore_range
        self.requests = 0

    async def handle(self, request: web.Request) -> web.Response:
        self.requests += 1
        if self.errors:
            return web.Response(status=self.errors.pop(0), headers={"Retry-After": "0"} if len(self.errors) % 2 else {})
        if self.ignore_range:
            return web.Response(body=self.blob)
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["Range"])
        assert match
        start, end = int(match.group(1)), min(int(match.group(2)), len(self.blob) - 1)
        return web.Response(status=206, body=self.blob[start : end + 1], headers={"Content-Range": f"bytes {start}-{end}/{len(self.blob)}"})


async def _get_range(server: _RangeServer, start: int, end: int, max_retries: int = 8) -> tuple[bytes, int | None]:
    app = web.Application()
    app.router.add_get("/file", server.handle)
    async with TestServer(app) as test_server, aiohttp.ClientSession() as session:
        return await get_range_with_retry(session, str(test_server.make_url("/file")), start, end, max_retries)


@pytest.mark.asyncio
async def test_get_range_returns_the_bytes_and_the_size_of_the_whole_file() -> None:
    body, total = await _get_range(_RangeServer(bytes(range(100)), []), 10, 19)

    assert (body, total) == (bytes(range(10, 20)), 100)


@pytest.mark.asyncio
async def test_get_range_reads_only_what_was_asked_from_a_server_that_ignores_the_range() -> None:
    body, total = await _get_range(_RangeServer(bytes(range(100)), [], ignore_range=True), 0, 9)

    assert (body, total) == (bytes(range(10)), 100)


@pytest.mark.asyncio
async def test_get_range_is_shorter_when_the_file_ends_first() -> None:
    body, _ = await _get_range(_RangeServer(bytes(range(20)), [], ignore_range=True), 0, 99)

    assert body == bytes(range(20))


@pytest.mark.asyncio
async def test_get_range_retries_on_429_and_5xx_and_then_succeeds() -> None:
    server = _RangeServer(b"abcdef", [429, 503])

    with patch("asyncio.sleep", AsyncMock()) as sleep:
        body, total = await _get_range(server, 0, 5)

    assert (body, total, server.requests) == (b"abcdef", 6, 3)
    # The first answer names its delay (Retry-After), the second one gets the backoff of the second attempt.
    assert {0.0, 6.0} <= {call.args[0] for call in sleep.await_args_list}


@pytest.mark.asyncio
async def test_get_range_waits_the_backoff_when_retry_after_is_a_date() -> None:
    answers = [
        web.Response(status=429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
        web.Response(status=206, body=b"abc", headers={"Content-Range": "bytes 0-2/3"}),
    ]

    async def handle(_request: web.Request) -> web.Response:
        return answers.pop(0)

    app = web.Application()
    app.router.add_get("/file", handle)
    with patch("asyncio.sleep", AsyncMock()) as sleep:
        async with TestServer(app) as test_server, aiohttp.ClientSession() as session:
            body, total = await get_range_with_retry(session, str(test_server.make_url("/file")), 0, 2)

    assert (body, total) == (b"abc", 3)
    # The test server sleeps for zero on its own; the only wait of the client is the backoff of the first attempt.
    assert [call.args[0] for call in sleep.await_args_list if call.args[0]] == [3.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(("errors", "requests"), [([404], 1), ([429, 429, 429], 3)])
async def test_get_range_raises_on_an_answer_that_is_final_or_after_the_last_retry(errors: list[int], requests: int) -> None:
    server = _RangeServer(b"abcdef", errors)

    with patch("asyncio.sleep", AsyncMock()), pytest.raises(aiohttp.ClientResponseError):
        await _get_range(server, 0, 5, max_retries=3)

    assert server.requests == requests
