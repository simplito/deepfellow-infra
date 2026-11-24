# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Get llama.cpp (GGUF) models info.

Uses the HuggingFace Hub API (no API key required for public data).
Outputs a llamacpp-min.json compatible JSON to stdout.
"""

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import aiohttp

from scripts.utils.hf_common import (
    DEFAULT_MODEL_DETAIL_CACHE_DIR,
    HF_API,
    get_json_with_retry,
    get_model_detail_cached,
    get_range_with_retry,
    is_embedding,
    is_gguf,
)
from server.models.registries import GgufFileFacts, GgufStructure, LlamacppRegistry, LlamacppRegistryEntry
from server.services.llamacpp_estimate import VALIDATED_ARCHITECTURES
from server.utils.files import GgufTruncatedError, parse_gguf_header
from server.utils.gguf_facts import summarize_gguf

# ruff: noqa: T201

CONCURRENCY = 10  # parallel file-listing fetch requests
MAX_FETCH_FAILURE_RATE = 0.1  # abort instead of writing a possibly-degraded registry above this failure rate
FACTS_CONCURRENCY = 4  # parallel header reads: each one is several MiB
MAX_CONSECUTIVE_HEADER_FAILURES = 5  # header reads that fail in a row mean the network or a rate limit, so the build stops
# The tensor table follows the tokenizer arrays, so a header is 6-15 MiB; a longer one is read again with a bigger chunk.
HEADER_READ_SIZES = (16 * 2**20, 32 * 2**20, 64 * 2**20)
SPLIT_GGUF_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
QUANT_RE = re.compile(r"(?:^|[-_.])((?:i?q\d+(?:_[a-z0-9]+)*|f16|f32|bf16))\.gguf$", re.IGNORECASE)

NON_LLM_KEYWORDS = ("diffusion", "flux", "wan2", "video", "image", "tts", "whisper", "asr", "ocr", "vae", "audio")


def is_llm(model: dict[str, Any]) -> bool:
    """Filter out non-chat GGUF repos (image/video diffusion, TTS, ASR, OCR, ...) by name heuristic.

    "GGUF" search results aren't limited to servable chat models — image/video diffusion pipelines
    (Flux, Wan, Qwen-Image), speech models (Whisper, TTS, ASR), and OCR models are commonly
    packaged as GGUF too, but llama.cpp's chat completions endpoint can't serve any of them.
    Deliberately excludes "imatrix": that's a calibrated-quant technique many legitimate chat LLM
    repos advertise in their name (e.g. `...-Heretic-NEO-CODE-Imatrix-MAX-GGUF`), not a model kind.
    """
    name = model.get("id", "").lower()
    return not any(kw in name for kw in NON_LLM_KEYWORDS)


def fmt_size(n: int) -> str:
    """Format byte count as a human-readable string.

    Uses decimal (1000-based) units to match `convert_size_to_bytes` in server/utils/core.py,
    which decodes "GB"/"MB"/etc. as powers of 1000, not 1024.
    """
    size: float = n
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000:
            return f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} PB"


def fmt_size_compact(size_str: str) -> str:
    """Convert '2.0 GB' to '2.0GB'."""
    if size_str == "N/A":
        return size_str
    parts = size_str.split()
    if len(parts) == 2:
        return f"{float(parts[0]):.1f}{parts[1]}"
    return size_str


def is_split_gguf_file(filename: str) -> bool:
    """Return True for a multi-part GGUF shard (e.g. `model-00001-of-00005.gguf`)."""
    return bool(SPLIT_GGUF_RE.search(filename))


def is_mmproj_file(filename: str) -> bool:
    """Return True for a multimodal vision-projector companion file (e.g. `mmproj-F16.gguf`, `Bonsai-27B-mmproj-Q8_0.gguf`).

    These aren't standalone loadable models — they only pair with a separate base-model GGUF —
    so they'd otherwise show up in the model list as unusable, incomplete entries. Repos commonly
    prefix the filename with the model name, so `mmproj` isn't necessarily the first token.
    """
    return "mmproj" in filename.lower()


def is_gguf_file(filename: str) -> bool:
    """Return True if filename is a usable, standalone (non-split, non-mmproj) `.gguf` file.

    Excludes files nested in a subdirectory (e.g. `unet/Model-Q4_K_M.gguf`, `text_encoders/...`):
    that layout is used by multi-component diffusion/video pipelines (ComfyUI-style exports),
    never by a flat, directly-servable llama.cpp LLM checkpoint.
    """
    return filename.lower().endswith(".gguf") and "/" not in filename and not is_split_gguf_file(filename) and not is_mmproj_file(filename)


def sanitized_stem(filename: str) -> str:
    """Sanitize a GGUF filename's stem into a dash-separated suffix (e.g. `Model.Q8_0.gguf` -> `model-q8-0`)."""
    stem = re.sub(r"\.gguf$", "", filename, flags=re.IGNORECASE)
    return stem.lower().replace("_", "-").replace(".", "-")


def quant_suffix(filename: str) -> str:
    """Extract a dash-separated quant suffix from a GGUF filename (e.g. `Q4_K_M.gguf` -> `q4-k-m`).

    Falls back to a sanitized version of the whole filename stem when no recognized quant token
    is found, so every emitted entry still gets a distinguishing suffix.
    """
    match = QUANT_RE.search(filename)
    if match:
        return match.group(1).lower().replace("_", "-")
    return sanitized_stem(filename)


async def fetch_popular_gguf_models(session: aiohttp.ClientSession, sort: str, limit: int) -> list[dict[str, Any]]:
    """Fetch popular GGUF repos from HuggingFace API sorted by the given criterion."""
    params = {
        "search": "GGUF",
        "sort": sort,
        "direction": "-1",
        "limit": str(limit),
        "cardData": "true",
    }
    return await get_json_with_retry(session, f"{HF_API}/models", params)


async def collect_gguf_models(session: aiohttp.ClientSession, active: dict[str, int]) -> list[dict[str, Any]]:
    """Fetch and deduplicate GGUF repos across all sort combinations."""
    fetch_tasks = [fetch_popular_gguf_models(session, sort, limit) for sort, limit in active.items()]
    results = await asyncio.gather(*fetch_tasks)
    seen: set[str] = set()
    models: list[dict[str, Any]] = []
    for batch in results:
        for m in batch:
            mid = m["id"]
            if mid not in seen and is_gguf(m) and is_llm(m) and not is_embedding(m):
                seen.add(mid)
                models.append(m)
    return models


async def fetch_model_files(
    session: aiohttp.ClientSession, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None
) -> list[dict[str, Any]] | None:
    """Return the repo's file listing (siblings), or None if the fetch itself failed.

    `None` is deliberately distinct from an empty list: a repo can legitimately have no usable
    GGUF file (empty list), whereas a network error, exhausted rate-limit retries, or a malformed
    response means the repo was never actually checked — callers must not conflate the two.

    `cache_dir` is forwarded to `get_model_detail_cached` - see its docstring for why caching is
    opt-in rather than on by default.
    """
    async with sem:
        try:
            data = await get_model_detail_cached(session, model_id, cache_dir=cache_dir)
            return data.get("siblings", [])
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            print(f"Warning: failed to fetch file listing for {model_id}: {exc}", file=sys.stderr)
            return None


def split_fetch_results(
    models: list[dict[str, Any]], file_lists: list[list[dict[str, Any]] | None]
) -> tuple[list[LlamacppRegistryEntry], int, int]:
    """Split per-repo fetch results into built entries, plus counts of failed and empty-dropped repos."""
    entries: list[LlamacppRegistryEntry] = []
    dropped = 0
    failed = 0
    for m, siblings in zip(models, file_lists, strict=True):
        if siblings is None:
            failed += 1
            continue
        model_entries = build_entries(m["id"], siblings)
        if not model_entries:
            dropped += 1
            continue
        entries.extend(model_entries)
    return entries, failed, dropped


def build_entries(model_id: str, siblings: list[dict[str, Any]]) -> list[LlamacppRegistryEntry]:
    """Build one registry entry per non-split, non-mmproj `.gguf` file in `siblings`.

    Two files in the same repo can share a quant suffix (e.g. a base and an "-MTP-" variant both
    ending in `Q4_K_M`) — when that happens, both fall back to their full sanitized filename stem
    so neither entry silently overwrites the other once loaded into a name-keyed dict.

    Entries are built as `LlamacppRegistryEntry` (the same Pydantic model `llamacpp_service.py`
    validates the registry file against) so a field rename on either side is caught by pyright
    instead of silently drifting between the writer and the reader.
    """
    files = [f for f in siblings if is_gguf_file(f.get("rfilename", ""))]
    suffixes = [quant_suffix(f.get("rfilename", "")) for f in files]
    suffix_counts = Counter(suffixes)

    # Presence-only catalog hint: a companion mmproj GGUF anywhere in the same repo listing means
    # every base model file from this repo *could* be loaded with it for vision - but llama.cpp
    # installs never download or wire up the mmproj file today, so this is only carried as
    # `has_mmproj`, never as `supports_vision` (which must stay None: a wrong "vision supported"
    # guess is worse than an unknown).
    has_mmproj = any(is_mmproj_file(f.get("rfilename", "")) for f in siblings)

    entries: list[LlamacppRegistryEntry] = []
    for f, suffix in zip(files, suffixes, strict=True):
        filename = f.get("rfilename", "")
        if suffix_counts[suffix] > 1:
            suffix = sanitized_stem(filename)
        size = f.get("size")
        entries.append(
            LlamacppRegistryEntry(
                name=f"{model_id}-{suffix}",
                url=f"https://huggingface.co/{model_id}/resolve/main/{filename}",
                size=fmt_size_compact(fmt_size(size)) if size else "N/A",
                supports_vision=None,
                has_mmproj=has_mmproj or None,
            )
        )
    return entries


class DegradedFetchError(Exception):
    """Raised when the HuggingFace file-listing fetch failure rate exceeds MAX_FETCH_FAILURE_RATE."""


async def fetch_llamacpp_entries(
    session: aiohttp.ClientSession,
    top_by_downloads: int,
    top_by_likes: int,
    top_by_trending: int,
    log: Callable[[str], None],
) -> list[LlamacppRegistryEntry]:
    """Fetch, filter, and build the full list of llama.cpp registry entries from HuggingFace.

    Shared by the CLI's `main()` and the server's in-process runtime refresh. Raises
    `DegradedFetchError` instead of writing a possibly-degraded registry when more than
    `MAX_FETCH_FAILURE_RATE` of the repo file-listing fetches failed.
    """
    active = {
        k: v
        for k, v in {
            "downloads": top_by_downloads,
            "likes": top_by_likes,
            "trendingScore": top_by_trending,
        }.items()
        if v > 0
    }
    if not active:
        raise ValueError("Specify at least one of: top_by_downloads, top_by_likes, top_by_trending")

    label = {"downloads": "downloads", "likes": "likes", "trendingScore": "trending"}
    summary = ", ".join(f"top {n} by {label[s]}" for s, n in active.items())
    log(f"Fetching GGUF models from HuggingFace ({summary})...\n")

    models = await collect_gguf_models(session, active)

    log(f"Fetching file listings for {len(models)} unique repos concurrently (max {CONCURRENCY} at a time)...")
    sem = asyncio.Semaphore(CONCURRENCY)
    file_lists = await asyncio.gather(*[fetch_model_files(session, m["id"], sem, cache_dir=DEFAULT_MODEL_DETAIL_CACHE_DIR) for m in models])

    entries, failed, dropped = split_fetch_results(models, file_lists)

    if failed:
        log(f"Failed to fetch file listing for {failed} repo(s) (network/rate-limit/malformed response) — excluded, not counted as empty.")
    if dropped:
        log(f"Dropped {dropped} repo(s) with no usable (non-split) .gguf file.")

    failure_rate = failed / len(models) if models else 0.0
    if failure_rate > MAX_FETCH_FAILURE_RATE:
        msg = (
            f"{failed}/{len(models)} repo file-listing fetches failed ({failure_rate:.0%}, exceeds "
            f"{MAX_FETCH_FAILURE_RATE:.0%} threshold) — refusing to write a possibly-degraded registry."
        )
        raise DegradedFetchError(msg)

    entries.sort(key=lambda e: e.name.casefold())
    return entries


def preserve_jinja_flags(entries: list[LlamacppRegistryEntry], existing_registry: dict[str, Any]) -> None:
    """Copy the `jinja` flag forward from matching URLs in an existing registry dict, mutating entries in place.

    Whether a GGUF repo needs `--jinja` isn't derivable from the HuggingFace API response — it's set
    by hand after observing a model's chat template misbehave without it — so a refresh must not
    silently drop flags a maintainer (or a prior refresh) already set for URLs that still appear.
    """
    existing_entries = [LlamacppRegistryEntry.model_validate(e) for e in existing_registry.get("llms", [])]
    jinja_urls = {e.url for e in existing_entries if e.jinja}
    for entry in entries:
        if entry.url in jinja_urls:
            entry.jinja = True


def size_label(size_bytes: int) -> str:
    """Return the `size` a registry entry gets for a file of that many bytes."""
    return fmt_size_compact(fmt_size(size_bytes))


class HeaderFetchError(Exception):
    """The first bytes of a file could not be fetched (network, rate limit, no size stated), which says nothing about the file itself."""


async def read_gguf_facts(session: aiohttp.ClientSession, url: str) -> tuple[GgufStructure, GgufFileFacts] | None:
    """Read the structure and the tensor sizes of a remote GGUF file from its first bytes, or `None` when the file has none.

    Only the first bytes are fetched (a range request), never the file; a header longer than the chunk is read again with a bigger one.
    Raises `HeaderFetchError` when the bytes could not be fetched (network, rate limit, a server error), so that the caller does not take
    it for a file without facts; a client error such as a gated repository (401) is an answer, and the file has none.
    """
    for read_size in HEADER_READ_SIZES:
        try:
            data, total = await get_range_with_retry(session, url, 0, read_size - 1)
        except aiohttp.ClientResponseError as exc:
            if exc.status == 429 or exc.status >= 500:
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
            header = parse_gguf_header(data, total)
        except GgufTruncatedError:
            if len(data) >= total:
                return None
            continue
        except ValueError:
            return None
        return summarize_gguf(header)
    return None


def kept_facts(entry: LlamacppRegistryEntry, known: dict[str, LlamacppRegistryEntry], existing: LlamacppRegistry) -> GgufFileFacts | None:
    """Return the stored facts of an entry whose URL and file size did not change, or `None` when it has to be read.

    The size is compared as the rounded label of the entry (`4.9GB`), not in bytes: a file re-uploaded under the same URL with a size that
    rounds to the same label keeps its old facts, which the catalogue accepts (design.md, Risks).
    """
    old = known.get(entry.url)
    if old is None or old.facts is None or size_label(old.facts.file_bytes) != entry.size or entry.repo_id not in existing.structures:
        return None
    return old.facts


def kept_unavailable(entry: LlamacppRegistryEntry, known: dict[str, LlamacppRegistryEntry]) -> bool:
    """Return whether an earlier build read the header of this file (same URL, same size label) and found no facts in it."""
    old = known.get(entry.url)
    return old is not None and old.facts_unavailable and old.facts is None and old.size == entry.size


def preserve_facts(entries: list[LlamacppRegistryEntry], existing_registry: dict[str, Any]) -> None:
    """Copy the facts forward from matching entries (same URL, same file size) of an existing registry dict, mutating entries in place.

    The runtime catalogue refresh and `--skip-facts` use this and read no header: an entry they add has no facts until a release ships
    them. An entry that an earlier build found to have none keeps that mark.
    """
    existing = LlamacppRegistry.model_validate(existing_registry)
    known = {e.url: e for e in existing.llms}
    for entry in entries:
        entry.facts = kept_facts(entry, known, existing)
        entry.facts_unavailable = entry.facts is None and kept_unavailable(entry, known)


FileSummary = tuple[LlamacppRegistryEntry, GgufStructure, GgufFileFacts]


def most_common_structure(candidates: list[GgufStructure]) -> GgufStructure:
    """Return the structure that most files of a repository have, so a draft model beside the real one does not become its structure.

    On a tie the structure of a validated architecture wins, then the one that came first.
    """
    groups: dict[str, list[GgufStructure]] = {}
    for structure in candidates:
        groups.setdefault(structure.model_dump_json(), []).append(structure)
    return max(groups.values(), key=lambda group: (len(group), group[0].arch in VALIDATED_ARCHITECTURES))[0]


def assign_facts(summaries: list[FileSummary], log: Callable[[str], None]) -> tuple[dict[str, GgufStructure], int]:
    """Give each entry its facts when its structure is the most common one of its repository.

    Returns the structure of each repository and the number of entries left without facts.
    """
    by_repo: dict[str, list[FileSummary]] = {}
    for summary in summaries:
        by_repo.setdefault(summary[0].repo_id or "", []).append(summary)
    structures: dict[str, GgufStructure] = {}
    left_out = 0
    for repo, items in by_repo.items():
        structures[repo] = most_common_structure([structure for _, structure, _ in items])
        for entry, structure, facts in items:
            if structure == structures[repo]:
                entry.facts = facts
            else:
                left_out += 1
                entry.facts_unavailable = True
                log(f"Warning: {entry.name} has another structure than most of {repo}; no facts stored for it.")
    return structures, left_out


type HeaderRead = tuple[GgufStructure, GgufFileFacts] | Literal["none", "failed"]


class HeadersStoppedError(Exception):
    """`MAX_CONSECUTIVE_HEADER_FAILURES` header fetches failed in a row, so the build stopped reading; it carries what was read."""

    def __init__(self, message: str, structures: dict[str, GgufStructure]) -> None:
        super().__init__(message)
        self.structures = structures


async def read_headers(
    session: aiohttp.ClientSession, entries: list[LlamacppRegistryEntry], log: Callable[[str], None]
) -> tuple[list[HeaderRead], bool]:
    """Read the header of each entry, `FACTS_CONCURRENCY` at a time, and return one result per entry and whether it stopped early.

    The result is the summary, `"none"` for a file that has no facts, or `"failed"` when its header could not be fetched or read, or was
    left unread. It stops reading when `MAX_CONSECUTIVE_HEADER_FAILURES` fetches fail in a row: the network or a rate limit is down, and
    going on would only wait for every remaining file in turn.
    """
    sem = asyncio.Semaphore(FACTS_CONCURRENCY)
    failed_in_a_row = 0
    stopped = asyncio.Event()

    async def read(entry: LlamacppRegistryEntry) -> HeaderRead:
        nonlocal failed_in_a_row
        async with sem:
            if stopped.is_set():
                return "failed"
            try:
                summary = await read_gguf_facts(session, entry.url)
            except HeaderFetchError as exc:
                failed_in_a_row += 1
                log(f"Warning: {exc}")
                if failed_in_a_row >= MAX_CONSECUTIVE_HEADER_FAILURES:
                    stopped.set()
                return "failed"
            except Exception as exc:  # one malformed file must not end a build that runs for minutes
                failed_in_a_row = 0
                log(f"Warning: the header of {entry.url} could not be read: {exc!r}")
                return "failed"
            failed_in_a_row = 0
            return summary if summary is not None else "none"

    results = await asyncio.gather(*[read(e) for e in entries])
    return results, stopped.is_set()


async def attach_facts(
    session: aiohttp.ClientSession,
    entries: list[LlamacppRegistryEntry],
    existing: LlamacppRegistry,
    log: Callable[[str], None],
    *,
    retry_missing: bool = False,
) -> dict[str, GgufStructure]:
    """Give each entry the tensor sizes of its file and return the structure of each repository.

    An entry whose URL and file size are unchanged keeps the facts of the existing registry and its header is not read again; the
    others are read once. The structure of a repository is the one most of its files have; an entry whose header has no facts, or
    whose structure is another one, gets none and is marked so, and is not read again while its size stays the same (`retry_missing`
    reads it again). A header that could not be fetched is not marked. When the reading stops early (`read_headers`), the facts read so
    far are applied and `HeadersStoppedError` carries the structures, so that the caller can write them before it reports the stop.
    """
    known = {e.url: e for e in existing.llms}
    summaries: list[FileSummary] = []
    to_read: list[LlamacppRegistryEntry] = []
    skipped = 0
    for entry in entries:
        if entry.repo_id is None:
            continue
        if facts := kept_facts(entry, known, existing):
            summaries.append((entry, existing.structures[entry.repo_id], facts))
        elif not retry_missing and kept_unavailable(entry, known):
            entry.facts_unavailable = True
            skipped += 1
        else:
            to_read.append(entry)
    note = f" {skipped} file(s) known to have no facts are not read again (--retry-missing reads them)." if skipped else ""
    log(f"Reading the header of {len(to_read)} new or changed file(s); the facts of {len(summaries)} are kept.{note}")
    results, stopped = await read_headers(session, to_read, log)
    unreadable = 0
    for entry, result in zip(to_read, results, strict=True):
        if isinstance(result, str):
            unreadable += 1
            entry.facts_unavailable = result == "none"
        else:
            summaries.append((entry, *result))
    structures, left_out = assign_facts(summaries, log)
    if failed := unreadable + left_out:
        log(f"No facts for {failed} file(s): the header could not be read, or the structure differs from the one of its repository.")
    if stopped:
        pending = sum(1 for result in results if result == "failed")
        msg = (
            f"{MAX_CONSECUTIVE_HEADER_FAILURES} GGUF header reads failed in a row (network or rate limit), so the reading stopped. "
            f"The facts read so far are written; {pending} file(s) are still to read, run it again to read them."
        )
        raise HeadersStoppedError(msg, structures)
    return structures


async def main(
    top_by_downloads: int,
    top_by_likes: int,
    top_by_trending: int,
    raw: bool,
    output: str | None = None,
    read_facts: bool = False,
    retry_missing: bool = False,
) -> None:
    """Fetch GGUF models from HuggingFace and print (or write) a llamacpp-min.json compatible registry.

    With `read_facts` (and `output`) the facts of every new or changed file are read from its header, see `attach_facts`; without it
    the facts already stored are kept. `retry_missing` reads again the files that an earlier build found to have no facts.
    """

    def log(msg: str) -> None:
        if not raw:
            print(msg, file=sys.stderr)

    if top_by_downloads <= 0 and top_by_likes <= 0 and top_by_trending <= 0:
        print("Specify at least one of: --top-by-downloads, --top-by-likes, --top-by-trending", file=sys.stderr)
        return

    output_path = Path(output) if output is not None else None
    registry: dict[str, Any] = (
        json.loads(output_path.read_text(encoding="utf-8")) if output_path is not None and output_path.exists() else {}
    )

    stopped: HeadersStoppedError | None = None
    async with aiohttp.ClientSession() as session:
        try:
            entries = await fetch_llamacpp_entries(session, top_by_downloads, top_by_likes, top_by_trending, log)
            if output_path is not None:
                preserve_jinja_flags(entries, registry)
                if read_facts:
                    try:
                        structures = await attach_facts(
                            session, entries, LlamacppRegistry.model_validate(registry), log, retry_missing=retry_missing
                        )
                    except HeadersStoppedError as exc:
                        stopped, structures = exc, exc.structures
                    registry["structures"] = {repo: structures[repo].model_dump() for repo in sorted(structures)}
                else:
                    preserve_facts(entries, registry)
        except DegradedFetchError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

    if output_path is None:
        print(json.dumps({"llms": [e.model_dump() for e in entries]}, indent=4))
        return

    registry["llms"] = [e.model_dump() for e in entries]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(registry, indent=4), encoding="utf-8")
    log(f"Written {len(entries)} llms to {output_path}")
    if stopped is not None:
        print(f"Error: {stopped}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Scrape popular GGUF models from HuggingFace")
    p.add_argument("--top-by-downloads", type=int, default=0, metavar="N", help="Fetch top N models sorted by downloads")
    p.add_argument("--top-by-likes", type=int, default=0, metavar="N", help="Fetch top N models sorted by likes")
    p.add_argument("--top-by-trending", type=int, default=0, metavar="N", help="Fetch top N models sorted by trending score")
    p.add_argument("--raw", action="store_true", help="Output JSON only, suppress progress messages")
    p.add_argument("--output", default=None, metavar="PATH", help="Write into PATH, merging into its existing keys, instead of stdout")
    p.add_argument(
        "--skip-facts",
        action="store_true",
        help="With --output: do not read the GGUF headers of new or changed files (the memory estimate needs them); the stored facts stay",
    )
    p.add_argument(
        "--retry-missing",
        action="store_true",
        help="With --output: read again the files an earlier build found to have no facts (after a change of the header parser)",
    )
    args = p.parse_args()
    asyncio.run(
        main(
            args.top_by_downloads,
            args.top_by_likes,
            args.top_by_trending,
            args.raw,
            args.output,
            read_facts=not args.skip_facts,
            retry_missing=args.retry_missing,
        )
    )
