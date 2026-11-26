# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Utils module."""

import asyncio
import contextlib
import errno
import json
import platform
import re
import secrets
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict
from urllib.parse import parse_qs, quote, urlencode, urlparse, urlunparse
from uuid import uuid4

import aiofiles
import aiohttp
from aiohttp import ClientResponse, ClientSession, ClientTimeout, FormData, Payload
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from multidict import CIMultiDictProxy
from pydantic import BaseModel, ValidationError

from server.models.common import JsonSerializable
from server.utils.logger import logger

# Used by make_http_request only when a caller passes no timeout at all (e.g. the mesh websocket's
# HTTP call) - proxy paths always pass an explicit timeout, so they never fall back to this. Mirrors
# aiohttp's own ClientSession default (aiohttp.client.DEFAULT_TIMEOUT), spelled out explicitly so
# that behavior doesn't depend on omitting the timeout kwarg entirely.
_FALLBACK_HTTP_TIMEOUT = ClientTimeout(total=300, sock_connect=30)


class HttpClientError(Exception):
    def __init__(self, message: str, status_code: int, headers: CIMultiDictProxy[str], body: str):
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers
        self.body = body


class CommandFailedError(RuntimeError):
    """Raised by `Utils.run_command_for_success` when a command exits with a non-zero code."""

    def __init__(self, exit_code: int, cmd: list[str], stdout: str, stderr: str):
        super().__init__("Invalid exit code for command", (exit_code, cmd, stdout, stderr))
        self.exit_code = exit_code
        self.cmd = cmd
        self.stdout = stdout
        self.stderr = stderr


class CommandResult(NamedTuple):
    exit_code: int
    stdout: str
    stderr: str


class CommandResult2(NamedTuple):
    stdout: str
    stderr: str


class DownloadPacket:
    pass


@dataclass
class PreDownloadPacket(DownloadPacket):
    file_bytes_size: int
    type: str = "predownload"


@dataclass
class DownloadedPacket(DownloadPacket):
    downloaded_bytes_size: int
    type: str = "downloading"


@dataclass
class SuccessDownloadPacket(DownloadPacket):
    local_path: Path
    filename: str = ""
    success: bool = True
    type: str = "finish"


class Utils:
    @staticmethod
    async def run_command(cmd: list[str]) -> CommandResult:
        """Run given command."""
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await proc.communicate()
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise

        return CommandResult(
            exit_code=proc.returncode or 0,
            stdout=stdout.decode().strip(),
            stderr=stderr.decode().strip(),
        )

    @staticmethod
    async def run_command_for_success(cmd: list[str]) -> CommandResult2:
        """Run given command and if the exit code is not 0 raise and exception."""
        result = await Utils.run_command(cmd)
        if result.exit_code != 0:
            raise CommandFailedError(result.exit_code, cmd, result.stdout, result.stderr)
        return CommandResult2(stdout=result.stdout, stderr=result.stderr)

    @staticmethod
    def join_url(a: str, b: str) -> str:
        """Join two strings into one url."""
        aa = a[:-1] if a.endswith("/") else a
        bb = b[1:] if b.startswith("/") else b
        return f"{aa}/{bb}"

    @staticmethod
    def join_versioned_url(base_url: str, version: str, *path_segments: str) -> str:
        """Join a user-supplied base URL with an API version segment and further path segments.

        Users commonly copy a provider's documented base URL including its version segment
        (e.g. Ollama's OpenAI-compatible endpoint is documented as `http://host:11434/v1`), so a
        `base_url` that already ends with `version` is treated as already-versioned instead of
        appending it a second time.
        """
        base = base_url.rstrip("/")
        version = version.strip("/")
        if base != version and not base.endswith(f"/{version}"):
            base = Utils.join_url(base, version)
        for segment in path_segments:
            base = Utils.join_url(base, segment)
        return base

    @staticmethod
    def save_file(file_path: Path, file_content: str) -> None:
        """Save given content under given path."""
        with file_path.open("w", encoding="utf-8") as f:
            f.write(file_content)

    @staticmethod
    async def read_file(file_path: Path) -> str:
        """Save given content under given path."""
        async with aiofiles.open(file_path) as f:
            return await f.read()

    @staticmethod
    def sanitize_service_name(name: str) -> str:
        """Convert model name to valid Docker service name."""
        name = re.sub(r"[^a-zA-Z0-9_-]", "-", name)
        name = re.sub(r"-+", "-", name)
        name = name.strip("-")
        if name and not name[0].isalpha() and name[0] != "_":
            name = f"service-{name}"
        return name.lower()

    @staticmethod
    def str_encode(text: str, safe: str = "") -> str:
        """Encode string for url."""
        return quote(text, safe=safe)

    @staticmethod
    def create_bearer_header(key: str) -> dict[str, str]:
        """Create bearer header."""
        return {"Authorization": f"Bearer {key}"} if key else {}

    @staticmethod
    async def ensure_model_downloaded(
        model_url: str,
        model_dir: Path,
        temp_dir: Path,
        filename: str | None = None,
        headers: dict[str, str] | None = None,
        *,
        expected_size: int | None = None,
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model if it's a URL, return (local_path, filename)."""
        if headers is None:
            headers = {}

        if not model_url.startswith("https://"):
            # Already a local path
            local_path = Path(model_url)
            yield SuccessDownloadPacket(local_path, filename or "")

        else:
            # Get filename from URL (last part after /)
            filename_out = filename if filename is not None else model_url.split("/")[-1].split("?")[0]
            dir = model_dir
            local_path = dir / filename_out

            if not local_path.exists():
                logger.info(f"Downloading {filename_out}...")
                temp_path = temp_dir / str(uuid4())
                temp_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    async for download_packet in download_file(model_url, temp_path, headers):
                        yield download_packet

                except Exception as e:
                    msg = f"Exception while downloading {model_url} to {temp_path}"
                    logger.exception(msg)
                    temp_path.unlink(missing_ok=True)
                    if (http_error := download_error_to_http(e)) is not None:
                        raise http_error from e
                    raise

                # Validate the downloaded file
                if not temp_path.exists():
                    raise RuntimeError("Downloaded file is missing", temp_path)

                downloaded_size = temp_path.stat().st_size
                if expected_size is None and downloaded_size == 0:
                    temp_path.unlink()
                    raise RuntimeError("Downloaded file is empty", temp_path)

                if expected_size is not None and downloaded_size != expected_size:
                    temp_path.unlink()
                    raise RuntimeError("Downloaded file size does not match the listed size", temp_path, expected_size, downloaded_size)

                local_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path.rename(local_path)

                logger.info(f"Successfully downloaded {filename_out} ({local_path.stat().st_size} bytes)")

            yield SuccessDownloadPacket(local_path, filename_out)

    @staticmethod
    def add_url_parameter_if_missing(url: str, param_name: str, param_value: str) -> str:
        """Check parameter existance in a URL's query string and adds it if it doesn't."""
        if param_value:
            parsed_url = urlparse(url)
            query_params = parse_qs(parsed_url.query, keep_blank_values=True)
            if param_name not in query_params:
                query_params[param_name] = [param_value]
                new_query = urlencode(query_params, doseq=True)
                return urlunparse(parsed_url._replace(query=new_query))

        return url


class FetchResult(BaseModel):
    status_code: int
    data: str


def download_error_to_http(e: BaseException) -> HTTPException | None:
    """Map a failed download to its HTTP answer: 504 timeout, 507 full disk, 502 connection cut by the host; None for anything else.

    The message carries no URL or paths: those stay in the server log.
    """
    if isinstance(e, TimeoutError):  # Checked first: aiohttp's ServerTimeoutError is also a ClientConnectionError.
        return HTTPException(504, "Download timed out")
    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
        return HTTPException(507, "Not enough disk space to download model")
    if isinstance(e, aiohttp.ClientConnectionError | aiohttp.ClientPayloadError):
        return HTTPException(502, "Download was interrupted. Try again.")
    return None


async def download_file(url: str, file_path: Path, headers: dict[str, str]) -> AsyncGenerator[DownloadPacket]:
    """Download file from given url and save it under given path.

    First return max file size, then return downloaded bytes.
    """
    async with aiohttp.ClientSession() as session, session.get(url, headers=headers, timeout=ClientTimeout(3600)) as response:
        if response.status != 200:
            body = await response.text()
            msg = f"Cannot download file from {url} get status code {response.status}, {body}"
            raise HttpClientError(message=msg, status_code=response.status, headers=response.headers, body=body)

        content_length = response.headers.get("Content-Length")
        max_size = int(content_length) if content_length else 0
        yield PreDownloadPacket(max_size)

        async with aiofiles.open(file_path, "wb") as f:
            async for chunk in response.content.iter_any():
                downloaded_bytes_size = len(chunk)
                await f.write(chunk)
                yield DownloadedPacket(downloaded_bytes_size)


async def fetch_from(url: str, method: str = "GET", data: JsonSerializable | None = None, timeout: int | None = None) -> FetchResult:
    """Make HTTP request to host on given port."""
    async with (
        aiohttp.ClientSession() as session,
        session.request(method, url, json=data, timeout=ClientTimeout(timeout) if timeout is not None else None) as response,
    ):
        return FetchResult(status_code=response.status, data=await response.text())


async def stream_fetch_from(
    url: str, method: str = "GET", data: JsonSerializable | None = None, timeout: int = 120
) -> AsyncGenerator[FetchResult]:
    """Make stream HTTP request to host on given port."""
    async with aiohttp.ClientSession() as session, session.request(method, url, json=data, timeout=ClientTimeout(timeout)) as response:
        async for chunk in response.content.iter_chunks():
            yield FetchResult(status_code=response.status, data=chunk[0].decode())


def positive_context_window_or_none(value: int | None) -> int | None:
    """Return a context window only when it could actually be one.

    Windows reach us from model files, remote peers and admin forms, none of which guarantee a sane
    number. A zero or negative window is not a smaller window, it is an unknown one, and reporting it
    as a number makes consumers size their requests against it. `ModelProps` rejects such values, so
    normalise here rather than failing an install over a blank form field.
    """
    return value if value is not None and value > 0 else None


def normalize_name(s: str) -> str:
    """Normalize name."""
    result: list[str] = []
    for ch in s.lower():
        if ch.isalnum():
            result.append(ch)
        else:
            result.append("_")
    return "".join(result)


def format_pydantic_errors(exc: ValidationError) -> list[dict[str, str]]:
    """Convert a Pydantic ValidationError's detailed errors into a user-friendly list of dictionaries."""
    formatted_errors: list[dict[str, str]] = []
    for error in exc.errors():
        formatted_errors.append({"field": str(error["loc"][0]), "message": error["msg"]})
    return formatted_errors


def try_parse_pydantic[T](cls: type[T], data: Any) -> T:  # noqa: ANN401
    """Try parse pydantic, if it fails raise HTTPException with details."""
    try:
        return cls(**data)
    except Exception as e:
        raise HTTPException(400, format_pydantic_errors(e) if isinstance(e, ValidationError) else "Unknown") from e


def with_legacy_key_carried_over(
    old_spec: dict[str, Any] | None, new_spec: dict[str, Any] | None, legacy_key: str, new_key: str
) -> dict[str, Any] | None:
    """Carry `legacy_key` from `old_spec` into `new_spec` when the new spec sets neither it nor `new_key`.

    Lets a value persisted under a field's old name survive an edit made through a form that no longer
    renders that field, instead of being silently dropped (or reinterpreted under the new field's meaning).
    """
    if not old_spec or legacy_key not in old_spec:
        return new_spec
    if new_spec and (legacy_key in new_spec or new_key in new_spec):
        return new_spec
    return {**(new_spec or {}), legacy_key: old_spec[legacy_key]}


def with_legacy_key_migrated(spec: dict[str, Any] | None, old_key: str, new_key: str) -> dict[str, Any] | None:
    """Return `spec` with `old_key` renamed to `new_key`, so a value persisted under a field's old name still surfaces under the new one."""
    if not spec or old_key not in spec or new_key in spec:
        return spec
    return {**{k: v for k, v in spec.items() if k != old_key}, new_key: spec[old_key]}


def convert_size_to_bytes(size_str: str) -> None | int:
    """Convert a string representation of a size (e.g., "46MB", "1.2GB", "512K") into an integer number of bytes.

    Args:
        size_str (str): The size string to convert.

    Returns:
        int: The size in bytes, or None if the format is invalid.
    """
    # 1. Clean and standardize the string
    size_cleaned: str = size_str.strip().upper().replace(" ", "")

    # 2. Define the multipliers for Kilo, Mega, Giga, and Tera bytes
    multipliers = {
        "B": 1,
        "K": 1000,
        "KB": 1000,
        "M": 1000**2,
        "MB": 1000**2,
        "G": 1000**3,
        "GB": 1000**3,
        "T": 1000**4,
        "TB": 1000**4,
    }

    # 3. Find the unit in the string
    unit = None
    number_str = ""

    # Iterate backwards to find the unit (e.g., 'MB') and separate the number
    for u in sorted(multipliers.keys(), key=len, reverse=True):
        if size_cleaned.endswith(u):
            unit = u
            # The number part is everything before the unit
            number_str = size_cleaned[: -len(u)]
            break

    if not unit or not number_str:
        # If no recognizable unit is found, or the number part is empty
        return None

    # 4. Convert the number part to a float and multiply
    try:
        number = float(number_str)
        multiplier = multipliers.get(unit, 1)  # Default to 1 if something went wrong

        # Calculate the final byte count. Use int() to get a whole number.
        return int(number * multiplier)

    except ValueError:
        # Handle cases where the number part (number_str) isn't a valid float
        return None


def load_json_registry[T](path: Path, registry_name: str, builder: Callable[[Any], T], default: T) -> T:
    """Read, parse and build a bundled static registry file (e.g. ``static/ollama-min.json``).

    These files ship with the app, so a missing/corrupt one is a packaging defect, not a runtime
    condition to recover from gracefully — but it should still degrade the one dependent service to an
    empty registry instead of crashing the whole server at import time. Any failure (missing file,
    invalid JSON, unexpected shape) is logged and swallowed.
    """
    try:
        with path.open(encoding="utf-8") as f:
            data = json.loads(f.read())
        return builder(data)
    except Exception:
        logger.exception(f"Failed to load {registry_name} registry from {path}")
        return default


class StreamChunkFinish(TypedDict):
    type: Literal["finish"]
    status: Literal["ok", "error"]
    details: Any


class StreamChunkProgress(TypedDict):
    type: Literal["progress"]
    stage: Literal["install", "download"]
    value: float
    data: dict[str, Any]


type StreamChunk = StreamChunkFinish | StreamChunkProgress


class Stream[T]:
    def __init__(self):
        self._history: list[T] = []
        self._subscribers: list[asyncio.Queue[T | None]] = []
        self._closed = False

    def emit(self, data: T) -> None:
        """Emit event."""
        if self._closed:
            return
        self._history.append(data)
        for q in self._subscribers:
            q.put_nowait(data)

    def close(self) -> None:
        """Close stream."""
        if not self._closed:
            self._closed = True
            for q in self._subscribers:
                q.put_nowait(None)

    async def as_generator(self) -> AsyncGenerator[T]:
        """Convert to generator."""
        q: asyncio.Queue[T | None] = asyncio.Queue()
        self._subscribers.append(q)
        try:
            for item in self._history:
                yield item
            if self._closed:
                return
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item
        finally:
            with contextlib.suppress(Exception):
                self._subscribers.remove(q)


class PromiseWithProgress[T, U]:
    def __init__(self, value: T | None = None, func: Callable[[Stream[U]], Awaitable[T]] | None = None):
        self._future = asyncio.get_running_loop().create_future()
        self.progress = Stream[U]()
        # Promises chained via ``next`` so cancel() can tear down the whole chain, not just this link.
        self._children: list[PromiseWithProgress[Any, U]] = []

        if value is not None:
            self.has_stream = False
            self._future.set_result(value)

        if func is not None:
            self.has_stream = True

            async def the_func() -> None:
                try:
                    result = await func(self.progress)
                    if not self._future.done():
                        self._future.set_result(result)
                except asyncio.CancelledError:
                    # Finalize the future as cancelled so awaiters (e.g. chained promises or the SSE
                    # response generator) unwind instead of blocking forever on a never-set future.
                    if not self._future.done():
                        self._future.cancel()
                    raise
                except Exception as e:
                    if not self._future.done():
                        self._future.set_exception(e)
                finally:
                    self.progress.close()

            self.task = asyncio.create_task(the_func())

    async def wait(self) -> T:
        """Wait for the result."""
        return await self._future

    def cancel(self) -> None:
        """Cancel the running work and fail any awaiters of this promise.

        Cancelling the future as well as the task ensures chained promises (created via ``next``)
        that are blocked on ``wait`` unwind instead of being left as orphaned pending tasks. The
        cancellation propagates down the whole chain so every linked task/future is torn down.
        """
        task = getattr(self, "task", None)
        if task is not None:
            task.cancel()
        if not self._future.done():
            self._future.cancel()
        for child in self._children:
            child.cancel()

    def tasks(self) -> list["asyncio.Task[None]"]:
        """Return this promise's task and those of every chained promise, for awaiting after cancel()."""
        collected = [task] if (task := getattr(self, "task", None)) is not None else []
        for child in self._children:
            collected.extend(child.tasks())
        return collected

    def next[Z](self, func: Callable[[T], Awaitable[Z]], on_error: Callable[[Exception], None]) -> "PromiseWithProgress[Z, U]":
        """Add next step."""

        async def the_func(_stream: Stream[U]) -> Z:
            try:
                res = await self.wait()
                return await func(res)
            except Exception as e:
                with contextlib.suppress(Exception):
                    on_error(e)
                raise

        promise = PromiseWithProgress[Z, U](func=the_func)
        promise.progress = self.progress
        self._children.append(promise)
        return promise


def is_own_cancellation() -> bool:
    """Whether the running task's own cancellation caused the CancelledError just caught.

    True: someone asked this task itself to stop (client disconnect, shutdown) - it must propagate.
    False: something this task awaited was cancelled by an unrelated caller - safe to treat as a
    normal, recoverable outcome instead.
    """
    current = asyncio.current_task()
    return current is not None and bool(current.cancelling())


async def convert_promise_with_progress_to_fastapi_response(promise: PromiseWithProgress[BaseModel, StreamChunk]) -> Response:
    """Convert to StreamingResult."""
    if not promise.has_stream:
        model = await promise.wait()
        return JSONResponse(model.model_dump())

    async def generator() -> AsyncGenerator[str]:
        try:
            async for data in promise.progress.as_generator():
                yield "data: " + json.dumps(data) + "\n\n"
            result = await promise.wait()
            chunk: StreamChunk = {
                "type": "finish",
                "status": "ok",
                "details": result.model_dump(),
            }
            yield "data: " + json.dumps(chunk) + "\n\n"
        except asyncio.CancelledError:
            # The awaited promise was cancelled (e.g. the install was cancelled), which surfaces here as
            # a CancelledError. Finish the SSE stream cleanly so the ASGI response completes instead of
            # raising ("ASGI callable returned without completing response"). If the response task itself
            # is being cancelled (client disconnect / shutdown), propagate so cancellation is honoured.
            if is_own_cancellation():
                raise
            return
        except Exception as e:
            logger.exception("Error during generator")
            details = f"{e.status_code} {e.detail}" if isinstance(e, HTTPException) else (str(e.args[0]) if e.args else "<unknown>")
            chunk: StreamChunk = {
                "type": "finish",
                "status": "error",
                "details": details,
            }
            yield "data: " + json.dumps(chunk) + "\n\n"

    return StreamingResponse(content=generator(), media_type="text/event-stream")


def get_os() -> str:
    """Return os."""
    return platform.system().lower()


def get_cpu_architecture() -> str:
    """Return cpu architecture."""
    base_architecture_type = platform.machine().lower()

    architecture = "unknown"

    if base_architecture_type in ["x86_64", "amd64", "i386", "x86"]:
        architecture = "amd64"
    elif base_architecture_type in ["aarch64", "arm64"]:
        architecture = "arm64"
    elif base_architecture_type.startswith("arm"):
        architecture = "arm"
    elif base_architecture_type.startswith("ppc64le"):
        architecture = "ppc64le"
    elif base_architecture_type.startswith("s390x"):
        architecture = "s390x"

    return architecture


class HttpResponse:
    def __init__(self, response: ClientResponse, content: AsyncGenerator[bytes], session: ClientSession):
        self.response = response
        self.content = content
        self._session = session

    def as_streaming_response(self, allowed_response_headers: list[str] | None = None) -> StreamingResponse:
        """Return as StreamingResponse."""
        allowed_response_headers = allowed_response_headers or []
        response_headers = {k: v for k, v in dict(self.response.headers).items() if k in allowed_response_headers}
        return StreamingResponse(
            self.content, media_type=self.response.content_type, status_code=self.response.status, headers=response_headers
        )

    async def discard(self) -> None:
        """Release the response and close its session without ever consuming `content`.

        `content`'s own release+close (in its `finally`) only runs once the generator has started
        iterating — closing it before that is a no-op, so a response that's discarded unread (e.g.
        after a 401-triggered reauth retry) must be cleaned up through this method instead.
        """
        await self.response.release()
        await self._session.close()


async def make_http_request(
    url: str,
    method: str = "GET",
    data: AsyncGenerator[bytes] | bytes | FormData | Payload | None = None,
    headers: dict[str, str] | None = None,
    timeout: ClientTimeout | None = None,
) -> HttpResponse:
    """Make HTTP request to given url."""
    logger.debug("HTTP request: %s %s", method, url)
    headers = headers or {}
    session = ClientSession()
    response = None
    try:
        response = await session.request(method=method, url=url, data=data, headers=headers, timeout=timeout or _FALLBACK_HTTP_TIMEOUT)

        async def generator() -> AsyncGenerator[bytes]:
            try:
                async for chunk in response.content.iter_any():
                    yield chunk
            finally:
                await response.release()
                await session.close()

        return HttpResponse(response=response, content=generator(), session=session)

    except Exception:
        if response is not None:
            await response.release()
        await session.close()
        raise


def secrets_equal(provided: str, expected: str) -> bool:
    """Compare secrets in constant time (UTF-8 encoded, so non-ASCII input is safe)."""
    return secrets.compare_digest(provided.encode(), expected.encode())


class OneTimeKey:
    """Generate new key every time. If key is correct then remove it."""

    _key: str | None

    def __init__(self) -> None:
        self._key: str | None = None

    @property
    def key(self) -> str:
        """Return new key."""
        self._key = uuid4().hex
        return self._key

    def check(self, input_key: str) -> bool:
        """Check is key is correct.

        Remove key if correct.
        """
        if self._key is None:
            return False

        if secrets_equal(input_key, self._key):
            self._key = None
            return True

        return False
