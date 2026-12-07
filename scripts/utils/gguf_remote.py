# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Read the header of a remote GGUF file, shared by the catalogue builds of llama.cpp and Ollama."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

import aiohttp

from scripts.utils.hf_common import get_range_with_retry
from server.utils.files import GgufHeader, GgufTruncatedError, parse_gguf_header

FACTS_CONCURRENCY = 4  # parallel header reads: each one is several MiB
MAX_CONSECUTIVE_HEADER_FAILURES = 5  # header reads that fail in a row mean the network or a rate limit, so the build stops
# The tensor table follows the tokenizer arrays, so a header is 6-15 MiB; a longer one is read again with a bigger chunk.
HEADER_READ_SIZES = (16 * 2**20, 32 * 2**20, 64 * 2**20)


class HeaderFetchError(Exception):
    """The first bytes of a file could not be fetched (network, rate limit, no size stated), which says nothing about the file itself."""


async def read_gguf_header(session: aiohttp.ClientSession, url: str, *, strict_client_errors: bool = False) -> GgufHeader | None:
    """Read the header of a remote GGUF file from its first bytes, or `None` when the file has none.

    Only the first bytes are fetched (a range request), never the file; a header longer than the chunk is read again with a bigger one.
    Raises `HeaderFetchError` when the bytes could not be fetched (network, rate limit, a server error), so that the caller does not take
    it for a file without a header; a client error such as a gated repository (401) is an answer, and the file has none.

    A registry that has no gated files (Ollama's) passes `strict_client_errors`: there a 401 or 403 is a block (a firewall, a challenge, an
    expired link), which says nothing about the file, so only a 404 is an answer and any other client error raises `HeaderFetchError`.
    """
    for read_size in HEADER_READ_SIZES:
        try:
            data, total = await get_range_with_retry(session, url, 0, read_size - 1)
        except aiohttp.ClientResponseError as exc:
            if exc.status == 429 or exc.status >= 500 or (strict_client_errors and exc.status != 404):
                msg = f"The header of {url} could not be fetched: HTTP {exc.status}"
                raise HeaderFetchError(msg) from exc
            return None  # a gated, private or removed file (401, 403, 404): the server answered, and there is nothing to read
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            msg = f"The header of {url} could not be fetched: {exc!r}"
            raise HeaderFetchError(msg) from exc
        if total is None:
            msg = f"The header of {url} could not be read: the server does not state the size of the file"
            raise HeaderFetchError(msg)
        try:
            return parse_gguf_header(data, total)
        except GgufTruncatedError:
            if len(data) >= total:
                return None
        except ValueError:
            return None
    return None


type Read[T] = T | Literal["none", "failed"]


async def read_each[Item, Result](
    items: Sequence[Item],
    read: Callable[[Item], Awaitable[Result | None]],
    describe: Callable[[Item], str],
    log: Callable[[str], None],
) -> tuple[list[Read[Result]], bool]:
    """Read each item, `FACTS_CONCURRENCY` at a time, and return one result per item and whether it stopped early.

    The result is what `read` returned, `"none"` for an item that has none, or `"failed"` when its header could not be fetched or read,
    or was left unread. It stops reading when `MAX_CONSECUTIVE_HEADER_FAILURES` fetches fail in a row: the network or a rate limit is
    down, and going on would only wait for every remaining item in turn.
    """
    sem = asyncio.Semaphore(FACTS_CONCURRENCY)
    failed_in_a_row = 0
    stopped = asyncio.Event()

    async def read_one(item: Item) -> Read[Result]:
        nonlocal failed_in_a_row
        async with sem:
            if stopped.is_set():
                return "failed"
            try:
                result = await read(item)
            except HeaderFetchError as exc:
                failed_in_a_row += 1
                log(f"Warning: {exc}")
                if failed_in_a_row >= MAX_CONSECUTIVE_HEADER_FAILURES:
                    stopped.set()
                return "failed"
            except Exception as exc:  # one malformed file must not end a build that runs for minutes
                failed_in_a_row = 0
                log(f"Warning: the header of {describe(item)} could not be read: {exc!r}")
                return "failed"
            failed_in_a_row = 0
            return result if result is not None else "none"

    results = await asyncio.gather(*[read_one(item) for item in items])
    return results, stopped.is_set()
