# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import asyncio
import errno
import json
import signal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from aiohttp import ClientTimeout
from aiohttp.streams import EMPTY_PAYLOAD
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from server.utils.core import (
    DownloadedPacket,
    HttpClientError,
    HttpResponse,
    OneTimeKey,
    PreDownloadPacket,
    PromiseWithProgress,
    Stream,
    StreamChunk,
    SuccessDownloadPacket,
    Utils,
    convert_promise_with_progress_to_fastapi_response,
    convert_size_to_bytes,
    download_file,
    fetch_from,
    get_cpu_architecture,
    get_os,
    load_json_registry,
    make_http_request,
    positive_context_window_or_none,
    secrets_equal,
    stream_fetch_from,
    with_legacy_key_carried_over,
    with_legacy_key_migrated,
)
from server.utils.exceptions import DockerPlatformMismatchError


@pytest.mark.asyncio
async def test_run_command_success():
    result = await Utils.run_command(["echo", "hello"])

    assert result.exit_code == 0
    assert result.stdout == "hello"


@pytest.mark.asyncio
async def test_run_command_nonzero_exit():
    result = await Utils.run_command(["false"])

    assert result.exit_code == 1


@pytest.mark.asyncio
async def test_run_command_kills_subprocess_on_cancel():
    captured_proc: asyncio.subprocess.Process | None = None
    spawned = asyncio.Event()
    real_create_subprocess_exec = asyncio.create_subprocess_exec

    async def capture_create_subprocess_exec(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        nonlocal captured_proc
        captured_proc = await real_create_subprocess_exec(*args, **kwargs)  # type: ignore[arg-type]
        spawned.set()
        return captured_proc

    with patch("asyncio.create_subprocess_exec", side_effect=capture_create_subprocess_exec):
        task = asyncio.create_task(Utils.run_command(["sleep", "5"]))
        # Once woken, run_command() has already moved on into (and is suspended in) proc.communicate().
        await asyncio.wait_for(spawned.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert captured_proc is not None
    assert captured_proc.returncode == -signal.SIGKILL


@pytest.mark.asyncio
async def test_run_command_for_success_raises_on_nonzero():
    with pytest.raises(RuntimeError):
        await Utils.run_command_for_success(["sh", "-c", "exit 2"])


@pytest.mark.asyncio
async def test_run_command_for_success_returns_on_zero():
    result = await Utils.run_command_for_success(["echo", "ok"])

    assert result.stdout == "ok"


@pytest.mark.asyncio
async def test_read_file(tmp_path: Path):
    f = tmp_path / "hello.txt"
    f.write_text("content123")

    result = await Utils.read_file(f)

    assert result == "content123"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("hello world", "hello-world"),
        ("--leading", "leading"),
        ("123start", "service-123start"),
        ("_start", "_start"),
        ("UPPER", "upper"),
        ("a!!b", "a-b"),
        ("a--b", "a-b"),
    ],
)
def test_sanitize_service_name(name: str, expected: str):
    assert Utils.sanitize_service_name(name) == expected


@pytest.mark.asyncio
async def test_ensure_model_downloaded_local_path(tmp_path: Path):
    local_file = tmp_path / "model.bin"
    local_file.write_bytes(b"data")

    packets = []
    async for packet in Utils.ensure_model_downloaded(str(local_file), model_dir=tmp_path, temp_dir=tmp_path):
        packets.append(packet)

    assert len(packets) == 1
    assert packets[0].local_path == local_file  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_ensure_model_downloaded_url_already_exists(tmp_path: Path):
    filename = "model.bin"
    (tmp_path / filename).write_bytes(b"existing")

    packets = []
    async for packet in Utils.ensure_model_downloaded("https://example.com/model.bin", model_dir=tmp_path, temp_dir=tmp_path):
        packets.append(packet)

    assert len(packets) == 1
    assert packets[0].local_path == tmp_path / filename  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_ensure_model_downloaded_url_downloads(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        path.write_bytes(b"downloaded")
        yield PreDownloadPacket(10)
        yield DownloadedPacket(10)

    with patch("server.utils.core.download_file", side_effect=fake_download):
        packets = []

        async for packet in Utils.ensure_model_downloaded(
            "https://example.com/new_model.bin",
            model_dir=tmp_path,
            temp_dir=tmp_path / "tmp",
        ):
            packets.append(packet)

    success = [p for p in packets if isinstance(p, SuccessDownloadPacket)]
    assert len(success) == 1
    assert success[0].local_path.name == "new_model.bin"


@pytest.mark.asyncio
async def test_ensure_model_downloaded_cleans_up_on_error(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial")
        yield MagicMock()
        raise RuntimeError("network error")

    with patch("server.utils.core.download_file", side_effect=fake_download), pytest.raises(RuntimeError, match="network error"):
        async for _ in Utils.ensure_model_downloaded(
            "https://example.com/fail_model.bin",
            model_dir=tmp_path,
            temp_dir=tmp_path / "tmp",
        ):
            pass


@pytest.mark.asyncio
async def test_ensure_model_downloaded_error_without_temp_file(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        raise RuntimeError("immediate error")
        yield  # required to make this an async generator

    with patch("server.utils.core.download_file", side_effect=fake_download), pytest.raises(RuntimeError, match="immediate error"):
        async for _ in Utils.ensure_model_downloaded(
            "https://example.com/fail.bin",
            model_dir=tmp_path,
            temp_dir=tmp_path / "tmp",
        ):
            pass


@pytest.mark.asyncio
async def test_ensure_model_downloaded_url_with_explicit_headers(tmp_path: Path):
    filename = "model.bin"
    (tmp_path / filename).write_bytes(b"existing")

    packets = []
    async for packet in Utils.ensure_model_downloaded(
        "https://example.com/model.bin",
        model_dir=tmp_path,
        temp_dir=tmp_path,
        headers={"Authorization": "Bearer token"},
    ):
        packets.append(packet)

    assert len(packets) == 1
    assert packets[0].local_path == tmp_path / filename  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_ensure_model_downloaded_raises_when_temp_file_missing(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        # Do NOT create the file - simulates a download that produces no output
        yield MagicMock()

    with (
        patch("server.utils.core.download_file", side_effect=fake_download),
        pytest.raises(RuntimeError, match="Downloaded file is missing"),
    ):
        async for _ in Utils.ensure_model_downloaded(
            "https://example.com/missing.bin",
            model_dir=tmp_path,
            temp_dir=tmp_path / "tmp",
        ):
            pass


@pytest.mark.asyncio
async def test_ensure_model_downloaded_raises_when_temp_file_empty(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")  # Create empty file
        yield MagicMock()

    with patch("server.utils.core.download_file", side_effect=fake_download), pytest.raises(RuntimeError, match="Downloaded file is empty"):
        async for _ in Utils.ensure_model_downloaded(
            "https://example.com/empty.bin",
            model_dir=tmp_path,
            temp_dir=tmp_path / "tmp",
        ):
            pass


def _fake_download_writing(content: bytes):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        yield DownloadedPacket(len(content))

    return fake_download


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [b"", b"downloaded"], ids=["empty", "non_empty"])
async def test_ensure_model_downloaded_saves_file_matching_expected_size(tmp_path: Path, content: bytes):
    with patch("server.utils.core.download_file", side_effect=_fake_download_writing(content)):
        packets = [
            p
            async for p in Utils.ensure_model_downloaded(
                "https://example.com/__init__.py",
                model_dir=tmp_path / "model",
                temp_dir=tmp_path / "tmp",
                expected_size=len(content),
            )
        ]

    success = [p for p in packets if isinstance(p, SuccessDownloadPacket)]
    assert len(success) == 1
    assert success[0].local_path == tmp_path / "model" / "__init__.py"
    assert success[0].local_path.read_bytes() == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected_size"), [(b"", 10), (b"short", 10), (b"downloaded", 0)], ids=["empty", "shorter", "not_empty"]
)
async def test_ensure_model_downloaded_rejects_file_not_matching_expected_size(tmp_path: Path, content: bytes, expected_size: int):
    with (
        patch("server.utils.core.download_file", side_effect=_fake_download_writing(content)),
        pytest.raises(RuntimeError, match="Downloaded file size does not match the listed size"),
    ):
        async for _ in Utils.ensure_model_downloaded(
            "https://example.com/model.bin",
            model_dir=tmp_path / "model",
            temp_dir=tmp_path / "tmp",
            expected_size=expected_size,
        ):
            pass

    assert not (tmp_path / "model" / "model.bin").exists()
    assert list((tmp_path / "tmp").iterdir()) == []


@pytest.mark.asyncio
async def test_ensure_model_downloaded_timeout_raises_504(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        raise TimeoutError("timed out")
        yield  # make it an async generator

    with patch("server.utils.core.download_file", side_effect=fake_download), pytest.raises(HTTPException) as exc_info:
        async for _ in Utils.ensure_model_downloaded(
            "https://example.com/slow.bin",
            model_dir=tmp_path,
            temp_dir=tmp_path / "tmp",
        ):
            pass

    assert exc_info.value.status_code == 504


@pytest.mark.asyncio
async def test_ensure_model_downloaded_no_space_raises_507(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        raise OSError(errno.ENOSPC, "No space left on device")
        yield  # make it an async generator

    with patch("server.utils.core.download_file", side_effect=fake_download), pytest.raises(HTTPException) as exc_info:
        async for _ in Utils.ensure_model_downloaded(
            "https://example.com/big.bin",
            model_dir=tmp_path,
            temp_dir=tmp_path / "tmp",
        ):
            pass

    assert exc_info.value.status_code == 507


@pytest.mark.parametrize(
    "error", [aiohttp.ClientPayloadError("Response payload is not completed"), aiohttp.ClientConnectionResetError("reset")]
)
@pytest.mark.asyncio
async def test_ensure_model_downloaded_interrupted_raises_502(tmp_path: Path, error: Exception):
    temp_dir = tmp_path / "tmp"

    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial")
        raise error
        yield  # make it an async generator

    with patch("server.utils.core.download_file", side_effect=fake_download), pytest.raises(HTTPException) as exc_info:
        async for _ in Utils.ensure_model_downloaded("https://example.com/big.bin", model_dir=tmp_path, temp_dir=temp_dir):
            pass

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "Download was interrupted. Try again."
    assert "example.com" not in str(exc_info.value.detail)
    assert list(temp_dir.iterdir()) == []
    assert not (tmp_path / "big.bin").exists()


@pytest.mark.asyncio
async def test_ensure_model_downloaded_server_timeout_still_raises_504(tmp_path: Path):
    async def fake_download(url: str, path: Path, headers: dict[str, str]):
        raise aiohttp.ServerTimeoutError("timed out")
        yield  # make it an async generator

    with patch("server.utils.core.download_file", side_effect=fake_download), pytest.raises(HTTPException) as exc_info:
        async for _ in Utils.ensure_model_downloaded("https://example.com/slow.bin", model_dir=tmp_path, temp_dir=tmp_path / "tmp"):
            pass

    assert exc_info.value.status_code == 504


@pytest.mark.parametrize(
    ("url", "param", "value", "expected_contains"),
    [
        ("http://x.com/path", "key", "val", "key=val"),
        ("http://x.com/path?key=existing", "key", "val", "key=existing"),
    ],
)
def test_add_url_parameter_if_missing(url: str, param: str, value: str, expected_contains: str):
    assert expected_contains in Utils.add_url_parameter_if_missing(url, param, value)


@pytest.mark.parametrize(
    ("url", "param", "value"),
    [
        ("http://x.com/path", "key", ""),
    ],
)
def test_add_url_parameter_if_missing_unchanged(url: str, param: str, value: str):
    assert Utils.add_url_parameter_if_missing(url, param, value) == url


@pytest.mark.asyncio
async def test_download_file_raises_on_non_200(tmp_path: Path):
    mock_resp = AsyncMock()
    mock_resp.status = 404
    mock_resp.text = AsyncMock(return_value="not found")
    mock_resp.headers = {}
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_session = AsyncMock()
    mock_session.get = MagicMock(return_value=mock_resp)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    with patch("server.utils.core.aiohttp.ClientSession", return_value=mock_session), pytest.raises(HttpClientError) as exc_info:
        async for _ in download_file("http://example.com/file", tmp_path / "f", {}):
            pass

    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_download_file_yields_packets(tmp_path: Path):
    chunk = b"hello world"

    async def fake_iter_any():
        yield chunk

    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.headers = {"Content-Length": str(len(chunk))}
    mock_resp.content.iter_any = fake_iter_any
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_session = AsyncMock()
    mock_session.get = MagicMock(return_value=mock_resp)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    packets = []
    with patch("server.utils.core.aiohttp.ClientSession", return_value=mock_session):
        async for packet in download_file("http://example.com/file", tmp_path / "f", {}):
            packets.append(packet)

    assert isinstance(packets[0], PreDownloadPacket)
    assert packets[0].file_bytes_size == len(chunk)
    assert isinstance(packets[1], DownloadedPacket)
    assert packets[1].downloaded_bytes_size == len(chunk)


@pytest.mark.asyncio
async def test_fetch_from():
    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.text = AsyncMock(return_value='{"ok": true}')
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_session = AsyncMock()
    mock_session.request = MagicMock(return_value=mock_resp)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    with patch("server.utils.core.aiohttp.ClientSession", return_value=mock_session):
        result = await fetch_from("http://example.com/api")

    assert result.status_code == 200
    assert result.data == '{"ok": true}'
    assert mock_session.request.call_args.kwargs["timeout"] is None


@pytest.mark.asyncio
async def test_fetch_from_passes_client_timeout_when_given():
    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.text = AsyncMock(return_value="")
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_session = AsyncMock()
    mock_session.request = MagicMock(return_value=mock_resp)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    with patch("server.utils.core.aiohttp.ClientSession", return_value=mock_session):
        await fetch_from("http://example.com/api", timeout=10)

    client_timeout = mock_session.request.call_args.kwargs["timeout"]
    assert isinstance(client_timeout, ClientTimeout)
    assert client_timeout.total == 10


@pytest.mark.asyncio
async def test_stream_fetch_from():
    async def fake_iter_chunks():
        yield (b"chunk1", False)
        yield (b"chunk2", False)

    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.content.iter_chunks = fake_iter_chunks
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)

    mock_session = AsyncMock()
    mock_session.request = MagicMock(return_value=mock_resp)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    results = []
    with patch("server.utils.core.aiohttp.ClientSession", return_value=mock_session):
        async for item in stream_fetch_from("http://example.com/stream"):
            results.append(item)

    assert len(results) == 2
    assert results[0].data == "chunk1"
    assert results[1].data == "chunk2"


@pytest.mark.parametrize(
    ("size_str", "expected"),
    [
        ("1MB", 1_000_000),
        ("1.5GB", 1_500_000_000),
        ("512KB", 512_000),
        ("1TB", 1_000_000_000_000),
        ("10B", 10),
        ("1K", 1000),
        ("badXB", None),
        ("MB", None),
        ("notanumber MB", None),
    ],
)
def test_convert_size_to_bytes(size_str: str, expected: int | None):
    assert convert_size_to_bytes(size_str) == expected


def test_with_legacy_key_carried_over_copies_legacy_key_into_new_spec():
    result = with_legacy_key_carried_over({"gpu_memory_utilization": 0.5}, {"prefix": "p"}, "gpu_memory_utilization", "gpu_priority")
    assert result == {"prefix": "p", "gpu_memory_utilization": 0.5}


def test_with_legacy_key_carried_over_fills_empty_new_spec():
    assert with_legacy_key_carried_over({"gpu_memory_utilization": 0.5}, None, "gpu_memory_utilization", "gpu_priority") == {
        "gpu_memory_utilization": 0.5
    }


def test_with_legacy_key_carried_over_keeps_new_key_when_set():
    new_spec = {"gpu_priority": 0.7}
    assert with_legacy_key_carried_over({"gpu_memory_utilization": 0.5}, new_spec, "gpu_memory_utilization", "gpu_priority") is new_spec


def test_with_legacy_key_carried_over_keeps_explicit_legacy_value():
    new_spec = {"gpu_memory_utilization": 0.2}
    assert with_legacy_key_carried_over({"gpu_memory_utilization": 0.5}, new_spec, "gpu_memory_utilization", "gpu_priority") is new_spec


def test_with_legacy_key_carried_over_passes_through_when_old_spec_lacks_legacy_key():
    new_spec = {"quantization": "fp8"}
    assert with_legacy_key_carried_over({"gpu_priority": 0.5}, new_spec, "gpu_memory_utilization", "gpu_priority") is new_spec
    assert with_legacy_key_carried_over(None, new_spec, "gpu_memory_utilization", "gpu_priority") is new_spec


def test_load_json_registry_builds_from_valid_file(tmp_path: Path):
    path = tmp_path / "registry.json"
    path.write_text('{"models": ["a", "b"]}')

    result = load_json_registry(path, "test", lambda data: data["models"], [])

    assert result == ["a", "b"]


def test_load_json_registry_missing_file_returns_default():
    result = load_json_registry(Path("/does/not/exist.json"), "test", lambda data: data["models"], [])

    assert result == []


def test_load_json_registry_invalid_json_returns_default(tmp_path: Path):
    path = tmp_path / "registry.json"
    path.write_text("not json")

    result = load_json_registry(path, "test", lambda data: data["models"], [])

    assert result == []


def test_load_json_registry_builder_error_returns_default(tmp_path: Path):
    path = tmp_path / "registry.json"
    path.write_text('{"unexpected": true}')

    def builder(data: dict[str, object]) -> list[str]:
        return data["models"]  # type: ignore[return-value]

    result = load_json_registry(path, "test", builder, [])

    assert result == []


@pytest.mark.asyncio
async def test_stream_emit_after_close_is_noop():
    stream: Stream[int] = Stream()
    stream.close()

    stream.emit(42)  # should not raise

    assert stream._history == []  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_stream_emit_notifies_subscribers():
    stream: Stream[int] = Stream()

    collected: list[int] = []

    async def consume():
        async for item in stream.as_generator():
            collected.append(item)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    stream.emit(1)

    stream.emit(2)

    stream.close()
    await task
    assert collected == [1, 2]


@pytest.mark.asyncio
async def test_stream_as_generator_replays_history():
    stream: Stream[str] = Stream()
    stream.emit("a")
    stream.emit("b")
    stream.close()

    collected = []
    async for item in stream.as_generator():
        collected.append(item)

    assert collected == ["a", "b"]


@pytest.mark.asyncio
async def test_convert_promise_no_stream():
    class MyModel(BaseModel):
        value: int

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(value=MyModel(value=42))

    response = await convert_promise_with_progress_to_fastapi_response(promise)

    assert isinstance(response, JSONResponse)


@pytest.mark.asyncio
async def test_convert_promise_with_stream_ok():
    class MyModel(BaseModel):
        value: int

    async def work(stream: Stream[StreamChunk]) -> MyModel:
        chunk: StreamChunk = {"type": "progress", "stage": "install", "value": 0.5, "data": {}}
        stream.emit(chunk)
        return MyModel(value=7)

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)

    response = await convert_promise_with_progress_to_fastapi_response(promise)

    assert isinstance(response, StreamingResponse)

    chunks = []
    async for chunk in response.body_iterator:  # type: ignore[attr-defined]
        chunks.append(chunk)

    assert any("finish" in c for c in chunks)
    assert any("progress" in c for c in chunks)


@pytest.mark.asyncio
async def test_convert_promise_with_stream_error():
    class MyModel(BaseModel):
        value: int

    async def failing_work(stream: Stream[StreamChunk]) -> MyModel:
        raise HTTPException(500, "internal error")

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=failing_work)

    response = await convert_promise_with_progress_to_fastapi_response(promise)

    assert isinstance(response, StreamingResponse)

    chunks = []
    async for chunk in response.body_iterator:  # type: ignore[attr-defined]
        chunks.append(chunk)

    assert any('"error"' in c for c in chunks)


@pytest.mark.asyncio
async def test_convert_promise_with_stream_platform_mismatch_finishes_with_the_short_message() -> None:
    message = "The docker image img:1 cannot run on this host. Container web-search failed to start."

    async def failing_work(_stream: Stream[StreamChunk]) -> BaseModel:
        raise DockerPlatformMismatchError(message)

    promise: PromiseWithProgress[BaseModel, StreamChunk] = PromiseWithProgress(func=failing_work)

    response = await convert_promise_with_progress_to_fastapi_response(promise)

    assert isinstance(response, StreamingResponse)
    chunks = [chunk async for chunk in response.body_iterator]
    last = chunks[-1]
    assert isinstance(last, str)
    assert json.loads(last.removeprefix("data: ")) == {"type": "finish", "status": "error", "details": message}


@pytest.mark.asyncio
async def test_convert_promise_stream_completes_cleanly_when_cancelled():
    class MyModel(BaseModel):
        value: int

    started = asyncio.Event()
    release = asyncio.Event()

    async def work(_stream: Stream[StreamChunk]) -> MyModel:
        started.set()
        await release.wait()
        return MyModel(value=1)

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)
    response = await convert_promise_with_progress_to_fastapi_response(promise)
    assert isinstance(response, StreamingResponse)

    await started.wait()
    promise.cancel()

    chunks = []
    async for chunk in response.body_iterator:  # type: ignore[attr-defined]
        chunks.append(chunk)

    assert not any('"error"' in c for c in chunks)


@pytest.mark.asyncio
async def test_cancel_propagates_through_chain():
    class MyModel(BaseModel):
        value: int

    started = asyncio.Event()
    release = asyncio.Event()

    async def work(_stream: Stream[StreamChunk]) -> MyModel:
        started.set()
        await release.wait()
        return MyModel(value=1)

    async def step(model: MyModel) -> MyModel:
        return MyModel(value=model.value + 1)

    parent: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)
    child = parent.next(step, lambda _e: None)

    await started.wait()

    parent.cancel()
    await asyncio.gather(*parent.tasks(), return_exceptions=True)

    assert parent.task.done()
    assert child.task.done()
    assert parent._future.cancelled()  # pyright: ignore[reportPrivateUsage]
    assert child._future.cancelled()  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(asyncio.CancelledError):
        await child.wait()


@pytest.mark.asyncio
async def test_next_invokes_on_error_when_func_raises():
    """A failure inside the chained callback (e.g. a save() after a successful install) must still
    trigger on_error, or state like an "installing" flag is left set forever (DFINFRA-279)."""

    class MyModel(BaseModel):
        value: int

    async def work(_stream: Stream[StreamChunk]) -> MyModel:
        return MyModel(value=1)

    async def failing_step(_model: MyModel) -> MyModel:
        raise RuntimeError("save failed")

    on_error = MagicMock()

    parent: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)
    child = parent.next(failing_step, on_error)

    with pytest.raises(RuntimeError, match="save failed"):
        await child.wait()

    on_error.assert_called_once()
    assert isinstance(on_error.call_args.args[0], RuntimeError)


@pytest.mark.parametrize(
    ("machine", "expected"),
    [
        ("x86_64", "amd64"),
        ("AMD64", "amd64"),
        ("aarch64", "arm64"),
        ("arm64", "arm64"),
        ("armv7l", "arm"),
        ("ppc64le", "ppc64le"),
        ("s390x", "s390x"),
        ("riscv64", "unknown"),
    ],
)
def test_get_cpu_architecture(machine: str, expected: str):
    with patch("server.utils.core.platform.machine", return_value=machine):
        assert get_cpu_architecture() == expected


def test_get_os():
    with patch("server.utils.core.platform.system", return_value="Linux"):
        assert get_os() == "linux"

    with patch("server.utils.core.platform.system", return_value="Darwin"):
        assert get_os() == "darwin"


@pytest.mark.asyncio
async def test_http_response_as_streaming_response():
    mock_client_response = MagicMock()
    mock_client_response.content_type = "application/json"
    mock_client_response.status = 200
    mock_client_response.headers = {"Content-Type": "application/json", "X-Custom": "value"}

    async def gen():
        yield b"body"

    http_response = HttpResponse(response=mock_client_response, content=gen(), session=MagicMock())
    streaming = http_response.as_streaming_response(allowed_response_headers=["Content-Type"])

    assert isinstance(streaming, StreamingResponse)
    assert streaming.status_code == 200
    assert streaming.headers.get("content-type", "").startswith("application/json")
    assert "x-custom" not in streaming.headers


@pytest.mark.asyncio
async def test_http_response_discard_releases_response_and_closes_session():
    async def gen():
        yield b"unread"

    mock_client_response = MagicMock()
    mock_client_response.release = AsyncMock()
    mock_session = MagicMock()
    mock_session.close = AsyncMock()

    http_response = HttpResponse(response=mock_client_response, content=gen(), session=mock_session)
    await http_response.discard()

    mock_client_response.release.assert_awaited_once()
    mock_session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_make_http_request_success():
    async def fake_iter_any():
        yield b"response body"

    mock_resp = MagicMock()
    mock_resp.content_type = "text/plain"
    mock_resp.status = 200
    mock_resp.headers = {}
    mock_resp.content.iter_any = fake_iter_any
    mock_resp.release = AsyncMock()

    mock_session = MagicMock()
    mock_session.request = AsyncMock(return_value=mock_resp)
    mock_session.close = AsyncMock()

    with patch("server.utils.core.ClientSession", return_value=mock_session):
        result = await make_http_request("http://example.com/")

    assert isinstance(result, HttpResponse)

    chunks = []
    async for chunk in result.content:
        chunks.append(chunk)

    assert b"response body" in chunks


@pytest.mark.asyncio
async def test_make_http_request_uses_default_timeout_when_not_given():
    mock_resp = MagicMock()
    mock_resp.content_type = "text/plain"
    mock_resp.status = 200
    mock_resp.headers = {}
    mock_resp.release = AsyncMock()

    mock_session = MagicMock()
    mock_session.request = AsyncMock(return_value=mock_resp)
    mock_session.close = AsyncMock()

    with patch("server.utils.core.ClientSession", return_value=mock_session):
        await make_http_request("http://example.com/")

    assert mock_session.request.call_args.kwargs["timeout"] == ClientTimeout(total=300, sock_connect=30)


@pytest.mark.asyncio
async def test_make_http_request_passes_timeout_when_given():
    mock_resp = MagicMock()
    mock_resp.content_type = "text/plain"
    mock_resp.status = 200
    mock_resp.headers = {}
    mock_resp.release = AsyncMock()

    mock_session = MagicMock()
    mock_session.request = AsyncMock(return_value=mock_resp)
    mock_session.close = AsyncMock()

    timeout = ClientTimeout(total=None, sock_read=1800)
    with patch("server.utils.core.ClientSession", return_value=mock_session):
        await make_http_request("http://example.com/", timeout=timeout)

    assert mock_session.request.call_args.kwargs["timeout"] is timeout


@pytest.mark.asyncio
async def test_make_http_request_repeated_bodiless_responses_terminate():
    """Regression: aiohttp's shared EMPTY_PAYLOAD must end the body stream on every bodiless response, not only the first."""

    async def collect_body(limit: int = 10) -> list[bytes]:
        mock_resp = MagicMock()
        mock_resp.content_type = "text/plain"
        mock_resp.status = 204
        mock_resp.headers = {}
        mock_resp.content = EMPTY_PAYLOAD
        mock_resp.release = AsyncMock()

        mock_session = MagicMock()
        mock_session.request = AsyncMock(return_value=mock_resp)
        mock_session.close = AsyncMock()

        with patch("server.utils.core.ClientSession", return_value=mock_session):
            result = await make_http_request("http://example.com/", method="DELETE")

        chunks = list[bytes]()
        async for chunk in result.content:
            chunks.append(chunk)
            if len(chunks) >= limit:
                break
        await result.content.aclose()
        return chunks

    assert await collect_body() == []
    assert await collect_body() == []


@pytest.mark.asyncio
async def test_make_http_request_raises_and_cleans_up():
    mock_session = MagicMock()
    mock_session.request = AsyncMock(side_effect=ConnectionError("refused"))
    mock_session.close = AsyncMock()

    with patch("server.utils.core.ClientSession", return_value=mock_session), pytest.raises(ConnectionError):
        await make_http_request("http://example.com/")

    mock_session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_make_http_request_releases_response_when_exception_after_response_set():
    mock_resp = MagicMock()
    mock_resp.release = AsyncMock()

    mock_session = MagicMock()
    mock_session.request = AsyncMock(return_value=mock_resp)
    mock_session.close = AsyncMock()

    with (
        patch("server.utils.core.ClientSession", return_value=mock_session),
        patch("server.utils.core.HttpResponse", side_effect=RuntimeError("constructor error")),
        pytest.raises(RuntimeError, match="constructor error"),
    ):
        await make_http_request("http://example.com/")

    mock_resp.release.assert_awaited_once()
    mock_session.close.assert_awaited_once()


def test_one_time_key_valid():
    otk = OneTimeKey()
    key = otk.key
    assert otk.check(key) is True
    assert otk._key is None  # type: ignore[attr-defined]


@pytest.mark.parametrize("provided", ["wrong-key", "", "a" * 64, "ł" * 32])
def test_one_time_key_invalid(provided: str):
    otk = OneTimeKey()
    key = otk.key
    assert otk.check(provided) is False
    assert otk._key == key  # type: ignore[attr-defined]


@pytest.mark.parametrize("provided", ["", "some-key"])
def test_one_time_key_returns_false_when_no_key_generated(provided: str):
    otk = OneTimeKey()
    assert otk.check(provided) is False


@pytest.mark.parametrize(
    ("provided", "expected", "result"),
    [
        ("secret", "secret", True),
        ("", "", True),
        ("zażółć", "zażółć", True),
        ("secret", "secreT", False),
        ("secret", "secret-longer", False),
        ("", "secret", False),
        ("secret", "", False),
        ("sécret", "secret", False),
    ],
)
def test_secrets_equal(provided: str, expected: str, result: bool):
    assert secrets_equal(provided, expected) is result


def test_one_time_key_consumed_after_correct_check():
    otk = OneTimeKey()
    key = otk.key
    otk.check(key)
    assert otk.check(key) is False


def test_one_time_key_generates_new_key_each_time():
    otk = OneTimeKey()
    key1 = otk.key
    key2 = otk.key
    assert key1 != key2


@pytest.mark.asyncio
async def test_cancel_value_promise_no_task_and_done_future():
    """cancel() on a value-based promise — covers 442->444 (no task) and 444->446 (future already done)."""

    class MyModel(BaseModel):
        value: int

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(value=MyModel(value=1))
    promise.cancel()  # should not raise


@pytest.mark.asyncio
async def test_promise_cancelled_error_cancels_future_when_not_done():
    """CancelledError in the task body cancels _future when it is not yet done — covers line 420."""

    class MyModel(BaseModel):
        value: int

    async def work(_stream: Stream[StreamChunk]) -> MyModel:
        await asyncio.sleep(10)
        return MyModel(value=1)

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)
    await asyncio.sleep(0)

    # Cancel only the task directly — future is NOT yet cancelled, so line 420 will execute
    promise.task.cancel()
    await asyncio.gather(promise.task, return_exceptions=True)

    assert promise._future.cancelled()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_promise_future_already_done_when_func_succeeds():
    """Future is already done when func returns — covers branch 414->426."""

    class MyModel(BaseModel):
        value: int

    barrier = asyncio.Event()

    async def work(_stream: Stream[StreamChunk]) -> MyModel:
        await barrier.wait()
        return MyModel(value=1)

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)
    await asyncio.sleep(0)

    promise._future.set_result(MyModel(value=99))  # pyright: ignore[reportPrivateUsage]
    barrier.set()

    await asyncio.gather(promise.task, return_exceptions=True)

    result = await promise.wait()
    assert result.value == 99


@pytest.mark.asyncio
async def test_promise_future_already_done_when_func_raises():
    """Future is already done when func raises an exception — covers branch 423->426."""

    class MyModel(BaseModel):
        value: int

    barrier = asyncio.Event()

    async def work(_stream: Stream[StreamChunk]) -> MyModel:
        await barrier.wait()
        raise ValueError("late error")

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)
    await asyncio.sleep(0)

    promise._future.set_result(MyModel(value=99))  # pyright: ignore[reportPrivateUsage]
    barrier.set()

    await asyncio.gather(promise.task, return_exceptions=True)

    result = await promise.wait()
    assert result.value == 99


@pytest.mark.asyncio
async def test_sse_generator_reraises_cancellation_when_task_cancelling():
    """SSE generator re-raises CancelledError when the current consumer task is being cancelled — covers line 498."""

    class MyModel(BaseModel):
        value: int

    started = asyncio.Event()

    async def work(_stream: Stream[StreamChunk]) -> MyModel:
        started.set()
        await asyncio.sleep(100)
        return MyModel(value=1)

    promise: PromiseWithProgress[MyModel, StreamChunk] = PromiseWithProgress(func=work)
    response = await convert_promise_with_progress_to_fastapi_response(promise)
    assert isinstance(response, StreamingResponse)

    await started.wait()

    async def consume() -> None:
        async for _ in response.body_iterator:  # type: ignore[attr-defined]
            pass

    consumer_task = asyncio.create_task(consume())
    await asyncio.sleep(0)

    consumer_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer_task

    promise.cancel()
    await asyncio.gather(*promise.tasks(), return_exceptions=True)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (8192, 8192),
        (1, 1),
        (0, None),
        (-1, None),
        (None, None),
    ],
)
def test_positive_context_window_or_none(value: int | None, expected: int | None) -> None:
    """A zero or negative window is an unknown window, not a small one."""
    assert positive_context_window_or_none(value) == expected


def test_with_legacy_key_migrated_renames_old_key() -> None:
    assert with_legacy_key_migrated({"alias": "x", "other": 1}, "alias", "rename") == {"rename": "x", "other": 1}


def test_with_legacy_key_migrated_leaves_new_key_alone_when_already_present() -> None:
    assert with_legacy_key_migrated({"rename": "x", "alias": "y"}, "alias", "rename") == {"rename": "x", "alias": "y"}


def test_with_legacy_key_migrated_leaves_spec_alone_when_old_key_absent() -> None:
    assert with_legacy_key_migrated({"other": 1}, "alias", "rename") == {"other": 1}


def test_with_legacy_key_migrated_handles_none_and_empty_spec() -> None:
    assert with_legacy_key_migrated(None, "alias", "rename") is None
    assert with_legacy_key_migrated({}, "alias", "rename") == {}
