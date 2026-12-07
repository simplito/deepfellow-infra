#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Scrapes Ollama library pages and produces static/ollama-min.json.

Usage:
    python3 scripts/get-ollama-models.py [--cache] [--clear-cache] [--output PATH] [--concurrency N]

    --cache          Re-use previously downloaded HTML files from ./ollama/
    --clear-cache    Delete ./ollama/ cache directory and exit
    --output         Output path (default: static/ollama-min.json)
    --concurrency    Max parallel requests (default: 20)
    --skip-facts     Do not read the GGUF header of new or changed models (the memory estimate needs it); the stored facts stay
    --retry-missing  Read again the models an earlier build found to have no facts
"""

import argparse
import asyncio
import json
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import aiofiles
import aiohttp

from scripts.utils.gguf_remote import MAX_CONSECUTIVE_HEADER_FAILURES, HeaderFetchError, Read, read_each, read_gguf_header
from scripts.utils.hf_common import get_json_with_retry
from server.models.registries import GgufStructure, OllamaFileFacts
from server.utils.ollama_facts import summarize_ollama

# ruff: noqa: T201


CACHE_DIR = Path("./ollama")
BASE_URL = "https://ollama.com"
REGISTRY_URL = "https://registry.ollama.ai"
HEADERS = {"User-Agent": "Mozilla/5.0"}
MODEL_LAYER_MEDIA_TYPE = "application/vnd.ollama.image.model"
PROJECTOR_LAYER_MEDIA_TYPE = "application/vnd.ollama.image.projector"
DRAFT_LAYER_MEDIA_TYPE = "application/vnd.ollama.image.draft"
MANIFEST_ACCEPT = "application/vnd.docker.distribution.manifest.v2+json"

Category = Literal["embeddings", "llms", "txt2img", "decision"]


class ModelInfo(TypedDict):
    name: str
    capabilities: list[str]


class ModelEntry(TypedDict):
    name: str
    size: str
    hash: str
    context: int | None
    modelfile: NotRequired[str]
    # What the memory estimate reads from the model: the structure and the sizes (see `OllamaFileFacts`), as dumped by the models.
    structure: NotRequired[dict[str, Any]]
    facts: NotRequired[dict[str, Any]]
    # Set when the model has no facts (not a GGUF model, or no header to read): it is not read again while its hash stays the same.
    facts_unavailable: NotRequired[bool]


_SIZE_RE = re.compile(r"^[\d.]+\s*[KMGT]?B$", re.IGNORECASE)


def extract_size(raw: str) -> str:
    """Strip nested HTML from a scraped size cell and validate it looks like a size string.

    The library page renders a "usage slot" widget instead of plain size text for some
    cloud-hosted models, so the naive capture can contain raw markup instead of e.g. "8.6GB".
    """
    text = re.sub(r"<[^>]+>", "", raw).strip()
    return text if _SIZE_RE.match(text) else ""


def format_size(size: int) -> str:
    """Format a byte count the way ollama.com does: one decimal below 10, whole numbers above (e.g. "9.5GB", "834MB")."""
    value = float(size)
    units = ["B", "KB", "MB", "GB", "TB"]
    index = 0
    while round(value) >= 1000 and index < len(units) - 1:
        value /= 1000
        index += 1
    unit = units[index]
    if round(value, 1) < 10:
        return f"{value:.1f}{unit}"
    return f"{round(value)}{unit}"


def manifest_url(name: str) -> str:
    """Return the registry manifest URL for a model name such as "nimble", "nimble:9b" or "user/model:tag"."""
    path, _, tag = name.partition(":")
    if "/" not in path:
        path = f"library/{path}"
    return f"{REGISTRY_URL}/v2/{path}/manifests/{tag or 'latest'}"


def blob_url(name: str, digest: str) -> str:
    """Return the registry URL of a blob of a model name such as "nimble", "nimble:9b" or "user/model:tag"."""
    path = name.partition(":")[0]
    if "/" not in path:
        path = f"library/{path}"
    return f"{REGISTRY_URL}/v2/{path}/blobs/{digest}"


def size_from_manifest(manifest: str) -> str:
    """Return the download size of a registry manifest, or "" when it has no model weights (e.g. a cloud model)."""
    layers: list[dict[str, Any]] = json.loads(manifest).get("layers", [])
    if not any(layer.get("mediaType") == MODEL_LAYER_MEDIA_TYPE for layer in layers):
        return ""
    return format_size(sum(int(layer.get("size", 0)) for layer in layers))


class MinJson(TypedDict):
    embeddings: list[ModelEntry]
    llms: list[ModelEntry]
    txt2img: list[ModelEntry]
    decision: list[ModelEntry]


class ExtraSpecExtra(TypedDict):
    llms: list[str]
    embeddings: list[str]
    txt2img: list[str]


class ExtraSpec(TypedDict):
    extra: ExtraSpecExtra
    pickTags: dict[str, list[str]]


async def fetch(session: aiohttp.ClientSession, url: str) -> str:
    """Fetch URL and return response text."""
    async with session.get(url, headers=HEADERS) as resp:
        resp.raise_for_status()
        return await resp.text()


async def fetch_cached(
    session: aiohttp.ClientSession,
    url: str,
    cache_path: Path,
    use_cache: bool,
) -> str:
    """Fetch URL, reading from cache_path if use_cache is set and the file exists."""
    if use_cache and cache_path.exists():
        async with aiofiles.open(cache_path, encoding="utf-8") as f:
            return await f.read()
    html = await fetch(session, url)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(cache_path, "w", encoding="utf-8") as f:
        await f.write(html)
    return html


async def fetch_with_fallback(
    session: aiohttp.ClientSession,
    url_candidates: list[str],
    cache_path: Path,
    use_cache: bool,
) -> str:
    """Try URL candidates in order; on 404 advance to the next candidate. Caches the first success."""
    if use_cache and cache_path.exists():
        async with aiofiles.open(cache_path, encoding="utf-8") as f:
            return await f.read()
    last_exc: Exception | None = None
    for i, url in enumerate(url_candidates):
        try:
            return await fetch_cached(session, url, cache_path, False)
        except aiohttp.ClientResponseError as exc:
            last_exc = exc
            if exc.status == 404 and i < len(url_candidates) - 1:
                continue
            raise
    raise last_exc  # type: ignore[misc]


def find_all_between(text: str, attr: str, open_tag: str, close_tag: str) -> list[str]:
    """Find every VALUE in <... attr ...>VALUE</close_tag>."""
    results = []
    pos = 0
    while True:
        idx = text.find(attr, pos)
        if idx == -1:
            break
        open_idx = text.find(open_tag, idx)
        if open_idx == -1:
            break
        open_idx += len(open_tag)
        close_idx = text.find(close_tag, open_idx)
        if close_idx == -1:
            break
        results.append(text[open_idx:close_idx].strip())
        pos = close_idx + len(close_tag)
    return results


def parse_library(html: str) -> list[ModelInfo]:
    """Parse the Ollama library page and return a list of models with capabilities."""
    models: list[ModelInfo] = []
    for li_match in re.finditer(r'<li\s*class="flex items-baseline border-b border-neutral-200 py-6">(.*?)</li>', html, re.DOTALL):
        li = li_match.group(1)
        name_m = re.search(r'href="/(?:library/)?([^"]+)"', li)
        if not name_m:
            continue
        capabilities = find_all_between(li, "text-indigo-600", ">", "<")
        models.append({"name": name_m.group(1), "capabilities": capabilities})
    return models


def parse_context(raw: str | None) -> int | None:
    """Convert context strings like '128K', '2048' to int."""
    if not raw:
        return None
    raw = raw.strip()
    if not raw:
        return None
    multiplier = 1
    if raw.endswith("K"):
        multiplier = 1024
        raw = raw[:-1]
    elif raw.endswith("M"):
        multiplier = 1024 * 1024
        raw = raw[:-1]
    try:
        return int(float(raw) * multiplier)
    except ValueError:
        return None


def skip_suffixes(name: str) -> bool:
    """Skip models with specifed suffixes."""
    skip_parts = (
        ":cloud",
        "-cloud",
        # "-alpha",
        # ":alpha",
        # ":beta",
        # "-beta",
        # ":e2b",
        # "e2b-",
        # ":e4b",
        # "e4b-",
        # ":a4b",
        # "a4b-",
        # "q2_",
        # "q3_",
        # "q4_",
        # "q5_",
        # "q6_",
        # "q8_",
        # "bf16",
        # "fp16",
        # "-text",
        # "-base",
        # "-uncensored",
        # "-it",
        # "-v",
        # ":v",
        # "-instruct"
    )
    skip_regex = re.compile("|".join(re.escape(p) for p in skip_parts))
    return bool(skip_regex.search(name))


def deduplicate_by_hash(entries: list[ModelEntry]) -> list[ModelEntry]:
    """For entries sharing the same non-empty hash, keep only the shortest-named one.

    Entries with and without ':' are deduplicated independently and always coexist.
    """
    no_hash: list[ModelEntry] = []
    by_hash_with_colon: dict[str, ModelEntry] = {}
    by_hash_no_colon: dict[str, ModelEntry] = {}
    for entry in entries:
        h = entry["hash"]
        name = entry["name"]
        if not h:
            no_hash.append(entry)
        elif ":" not in name:
            if h not in by_hash_no_colon or len(name) < len(by_hash_no_colon[h]["name"]):
                by_hash_no_colon[h] = entry
        elif h not in by_hash_with_colon or len(name) < len(by_hash_with_colon[h]["name"]):
            by_hash_with_colon[h] = entry
    return no_hash + list(by_hash_no_colon.values()) + list(by_hash_with_colon.values())


def parse_model_page(html: str, only_tags: list[str] | None, namespace: str | None = None) -> list[ModelEntry]:
    """Parse the model's main page and return entries (hashes not yet populated).

    The name is the pull command of the row ("antoniprzybylik/pllum:12b", "qwen:7b"), which keeps the namespace of
    community models. A row without it falls back to the shown tag, prefixed with ``namespace`` when given.
    """
    parts = html.split("group px-4 py-3")[1:]
    entries: list[ModelEntry] = []
    for part in parts:
        tag_m = re.search(r"<(.*?)block(.*?)>(.*?)<", part)
        if not tag_m:
            continue
        col_spans = re.findall(r"<p[^>]*col-span-2[^>]*>(.*?)</p>", part, re.DOTALL)
        command_m = re.search(r'class="command hidden"\s+value="([^"]+)"', part)
        shown_name = f"{namespace + '/' if namespace else ''}{tag_m.group(3).strip()}"
        full_name = (command_m.group(1).strip() if command_m else shown_name).removesuffix(":latest")
        if skip_suffixes(full_name.rpartition("/")[2]):
            continue
        if only_tags and full_name not in only_tags:
            continue
        entries.append(
            {
                "name": full_name,
                "size": extract_size(col_spans[0]) if col_spans else "",
                "hash": "",
                "context": parse_context(col_spans[1].strip() if len(col_spans) > 1 else None),
            }
        )
    return entries


def parse_tags_hashes(html: str) -> dict[str, str]:
    """Parse a model tags page and return a name → hash mapping."""
    hash_map: dict[str, str] = {}
    parts = html.split("group px-4 py-3")[1:]
    for part in parts:
        tag_m = re.search(r'href="/(?:library/)?([^"]+)"', part)
        hash_m = re.search(r"<span[^>]*font-mono[^>]*>(.*?)</span>", part, re.DOTALL)
        if not tag_m or not hash_m:
            continue
        name = tag_m.group(1).removesuffix(":latest")
        hash_map[name] = hash_m.group(1).strip()
    return hash_map


def capability_to_category(capabilities: list[str]) -> Category:
    """Map a model's capability list to an output category key."""
    caps_lower = [c.lower() for c in capabilities]
    if "decision" in caps_lower:
        return "decision"
    if any("embed" in c for c in caps_lower):
        return "embeddings"
    if any(c in ("image generation", "text-to-image", "txt2img", "image") for c in caps_lower):
        return "txt2img"
    return "llms"


def guess_category(name: str) -> Category:
    """Guess category from model name when library page capabilities are unavailable."""
    lower = name.lower()
    if any(k in lower for k in ("embed", "minilm", "e5-")):
        return "embeddings"
    if any(k in lower for k in ("flux", "diffus", "txt2img", "text-to-image")):
        return "txt2img"
    return "llms"


def parse_tags_full(html: str) -> list[ModelEntry]:
    """Parse a model tags page and return all entries with full info (no filtering)."""
    parts = html.split("group px-4 py-3")[1:]
    entries: list[ModelEntry] = []
    for part in parts:
        tag_m = re.search(r'href="/(?:library/)?([^"]+)"', part)
        if not tag_m:
            continue
        col_spans = re.findall(r"<p[^>]*col-span-2[^>]*>(.*?)</p>", part, re.DOTALL)
        hash_m = re.search(r"<span[^>]*font-mono[^>]*>(.*?)</span>", part, re.DOTALL)
        name = tag_m.group(1).removesuffix(":latest")
        entries.append(
            {
                "name": name,
                "size": extract_size(col_spans[0]) if col_spans else "",
                "hash": hash_m.group(1).strip() if hash_m else "",
                "context": parse_context(col_spans[1].strip() if len(col_spans) > 1 else None),
            }
        )
    return entries


async def fill_sizes_from_manifests(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    entries: list[ModelEntry],
    use_cache: bool,
) -> list[ModelEntry]:
    """Fill sizes the library pages leave empty from the registry manifest.

    ollama.com shows a size range ("9.3GB - 9.5GB") for a tag that resolves to a different variant per platform. The
    registry serves the manifest Ollama pulls on Linux, so the sum of its layers is the size Infra downloads.
    """
    for entry in entries:
        if entry["size"]:
            continue
        name = entry["name"]
        cache_path = CACHE_DIR / "manifests" / f"{name.replace('/', '_').replace(':', '_')}.json"
        async with semaphore:
            try:
                entry["size"] = size_from_manifest(await fetch_cached(session, manifest_url(name), cache_path, use_cache))
            except Exception as exc:
                print(f"  {name} manifest - failed: {exc}", file=sys.stderr)
    return entries


async def fetch_model_tags(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    model: ModelInfo,
    use_cache: bool,
    pick_tags: dict[str, list[str]],
) -> tuple[Category, str, list[ModelEntry]]:
    """Fetch model page and tags page, merge hashes, return entries."""
    name = model["name"]
    category = capability_to_category(model["capabilities"])
    model_cache = CACHE_DIR / "models" / f"{name.replace('/', '_')}.html"
    tags_cache = CACHE_DIR / "models" / f"{name.replace('/', '_')}-tags.html"
    async with semaphore:
        try:
            model_html = await fetch_cached(session, f"{BASE_URL}/library/{name}", model_cache, use_cache)
            tags_html = await fetch_cached(session, f"{BASE_URL}/library/{name}/tags", tags_cache, use_cache)
        except Exception as exc:
            print(f"  {name} - failed: {exc}", file=sys.stderr)
            return category, name, []
    only_tags = pick_tags.get(name)
    entries = parse_model_page(model_html, only_tags, name.rpartition("/")[0] or None)
    hash_map = parse_tags_hashes(tags_html)
    for entry in entries:
        entry["hash"] = hash_map.get(entry["name"], "")
    return category, name, await fill_sizes_from_manifests(session, semaphore, deduplicate_by_hash(entries), use_cache)


async def fetch_extra_model(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    spec: str,
    category: Category,
    use_cache: bool,
    pick_tags: dict[str, list[str]],
) -> tuple[Category, str, list[ModelEntry]]:
    """Fetch an extra model by spec ('name' or 'namespace/name' or 'name:tag').

    Tries BASE_URL/library/{model_path} first; falls back to BASE_URL/{model_path} on 404.
    """
    if ":" in spec:
        model_path, specific_tag = spec.rsplit(":", 1)
    else:
        model_path, specific_tag = spec, None

    tags_candidates = [f"{BASE_URL}/library/{model_path}/tags", f"{BASE_URL}/{model_path}/tags"]
    tags_cache = CACHE_DIR / "models" / f"{model_path.replace('/', '_')}-tags.html"

    async with semaphore:
        try:
            tags_html = await fetch_with_fallback(session, tags_candidates, tags_cache, use_cache)
        except Exception as exc:
            print(f"  {spec} (extra) - failed: {exc}", file=sys.stderr)
            return category, model_path, []

        model_html = ""
        if not specific_tag:
            model_candidates = [f"{BASE_URL}/library/{model_path}", f"{BASE_URL}/{model_path}"]
            model_cache = CACHE_DIR / "models" / f"{model_path.replace('/', '_')}.html"
            try:
                model_html = await fetch_with_fallback(session, model_candidates, model_cache, use_cache)
            except Exception as exc:
                print(f"  {spec} (extra) model page - failed: {exc}", file=sys.stderr)
                return category, model_path, []

    if specific_tag:
        full_name = f"{model_path}:{specific_tag}"
        matched = [e for e in parse_tags_full(tags_html) if e["name"] == full_name]
        return category, model_path, await fill_sizes_from_manifests(session, semaphore, matched, use_cache)

    only_tags = pick_tags.get(model_path)
    entries = parse_model_page(model_html, only_tags, model_path.rpartition("/")[0] or None)
    hash_map = parse_tags_hashes(tags_html)
    for entry in entries:
        entry["hash"] = hash_map.get(entry["name"], "")
    return category, model_path, await fill_sizes_from_manifests(session, semaphore, deduplicate_by_hash(entries), use_cache)


async def fetch_manifest(session: aiohttp.ClientSession, name: str) -> dict[str, Any] | None:
    """Return the registry manifest of a model, or `None` when the registry has none (404: a removed tag).

    A rate limit (429) and a server error are retried with backoff, like the read of the blob. Raises `HeaderFetchError` when it could not
    be fetched (network, a rate limit or an error that outlasted the retries, any other client error: the registry has no gated models, so
    a 401 or 403 is a block), which says nothing about the model.
    """
    try:
        manifest: dict[str, Any] = await get_json_with_retry(session, manifest_url(name), {}, headers={"Accept": MANIFEST_ACCEPT})
    except aiohttp.ClientResponseError as exc:
        if exc.status == 404:
            return None
        msg = f"The manifest of {name} could not be fetched: HTTP {exc.status}"
        raise HeaderFetchError(msg) from exc
    except (aiohttp.ClientError, TimeoutError, OSError) as exc:
        msg = f"The manifest of {name} could not be fetched: {exc!r}"
        raise HeaderFetchError(msg) from exc
    return manifest


def layer_size(layers: dict[str, dict[str, Any]], media_type: str) -> int | None:
    """Return the size of the layer of that media type, or `None` when the manifest has none."""
    layer = layers.get(media_type)
    return int(layer["size"]) if layer else None


async def read_ollama_facts(session: aiohttp.ClientSession, name: str) -> tuple[GgufStructure, OllamaFileFacts] | None:
    """Read the facts of an Ollama model, or `None` when it has no GGUF model layer.

    Only the header of the model layer is fetched (a range request), never the layer; the sizes of the projector and the draft layers
    come from the manifest. Raises `HeaderFetchError` when something could not be fetched (see `read_gguf_header`, `fetch_manifest`).
    """
    manifest = await fetch_manifest(session, name)
    if manifest is None:
        return None
    layers: dict[str, dict[str, Any]] = {layer.get("mediaType", ""): layer for layer in manifest.get("layers", [])}
    model_layer = layers.get(MODEL_LAYER_MEDIA_TYPE)
    if model_layer is None:
        return None
    header = await read_gguf_header(session, blob_url(name, model_layer["digest"]), strict_client_errors=True)
    if header is None:
        return None
    return summarize_ollama(
        header,
        projector_bytes=layer_size(layers, PROJECTOR_LAYER_MEDIA_TYPE),
        draft_bytes=layer_size(layers, DRAFT_LAYER_MEDIA_TYPE),
    )


def facts_key(entry: ModelEntry) -> str:
    """Return what says that a model did not change: its hash, which names the manifest (a model without one is told by name and size)."""
    return entry["hash"] or f"{entry['name']} {entry['size']}"


def keep_known_facts(entries: list[ModelEntry], existing: list[ModelEntry], *, retry_missing: bool) -> list[ModelEntry]:
    """Give each entry the facts stored for the same hash and return the entries that are left to read.

    A tag that points at a manifest that is already known takes its facts without a read; one known to have none is marked so and left
    alone, unless `retry_missing` asks to read it again.
    """
    with_facts = {facts_key(e): e for e in existing if "facts" in e and "structure" in e}
    without_facts = {facts_key(e) for e in existing if e.get("facts_unavailable")}
    to_read: list[ModelEntry] = []
    for entry in entries:
        key = facts_key(entry)
        if known := with_facts.get(key):
            entry["structure"], entry["facts"] = known["structure"], known["facts"]
        elif key in without_facts and not retry_missing:
            entry["facts_unavailable"] = True
        else:
            to_read.append(entry)
    return to_read


class FactsStoppedError(Exception):
    """`MAX_CONSECUTIVE_HEADER_FAILURES` fetches failed in a row, so the build stopped reading; the facts read so far are applied."""


def apply_read(entry: ModelEntry, result: Read[tuple[GgufStructure, OllamaFileFacts]]) -> None:
    """Store what was read for an entry: its facts, or the mark that it has none; nothing when the header could not be fetched."""
    if isinstance(result, str):
        if result == "none":
            entry["facts_unavailable"] = True
        return
    structure, facts = result
    entry["structure"], entry["facts"] = structure.model_dump(), facts.model_dump()


async def read_facts(session: aiohttp.ClientSession, entries: list[ModelEntry], log: Callable[[str], None]) -> None:
    """Read the facts of the entries, once per hash, and give them to every entry of that hash.

    A model with no facts is marked so. A model whose header could not be fetched is not, so the next run reads it again. When the
    reading stops early (see `read_each`) the facts read so far are kept and `FactsStoppedError` is raised.
    """
    groups: dict[str, list[ModelEntry]] = {}
    for entry in entries:
        groups.setdefault(facts_key(entry), []).append(entry)
    log(f"Reading the header of {len(groups)} new or changed model(s) for {len(entries)} tag(s).")
    results, stopped = await read_each(
        [group[0] for group in groups.values()], lambda e: read_ollama_facts(session, e["name"]), lambda e: e["name"], log
    )
    for group, result in zip(groups.values(), results, strict=True):
        for entry in group:
            apply_read(entry, result)
    if without_facts := [
        entry["name"] for group, result in zip(groups.values(), results, strict=True) if result == "none" for entry in group
    ]:
        log(f"{len(without_facts)} tag(s) have no facts (no GGUF model layer, or no manifest in the registry): {', '.join(without_facts)}")
    if failed := sum(1 for result in results if result == "failed"):
        log(f"The header of {failed} model(s) could not be read; run again to read them.")
    if stopped:
        msg = (
            f"{MAX_CONSECUTIVE_HEADER_FAILURES} header reads failed in a row (network or rate limit), so the reading stopped. "
            "The facts read so far are written."
        )
        raise FactsStoppedError(msg)


async def build_min_json(use_cache: bool, concurrency: int, extra_specs: ExtraSpec) -> MinJson:
    """Scrape Ollama library and return categorized model data."""
    async with aiohttp.ClientSession() as session:
        library_html = await fetch_cached(session, f"{BASE_URL}/library", CACHE_DIR / "library.html", use_cache)
        models = parse_library(library_html)
        print(f"Found {len(models)} models in library", file=sys.stderr)

        semaphore = asyncio.Semaphore(concurrency)
        tasks = (
            [asyncio.ensure_future(fetch_model_tags(session, semaphore, model, use_cache, extra_specs["pickTags"])) for model in models]
            + [
                asyncio.ensure_future(fetch_extra_model(session, semaphore, spec, "embeddings", use_cache, extra_specs["pickTags"]))
                for spec in extra_specs["extra"]["embeddings"]
            ]
            + [
                asyncio.ensure_future(fetch_extra_model(session, semaphore, spec, "llms", use_cache, extra_specs["pickTags"]))
                for spec in extra_specs["extra"]["llms"]
            ]
            + [
                asyncio.ensure_future(fetch_extra_model(session, semaphore, spec, "txt2img", use_cache, extra_specs["pickTags"]))
                for spec in extra_specs["extra"]["txt2img"]
            ]
        )

        output: MinJson = {"embeddings": [], "llms": [], "txt2img": [], "decision": []}
        for i, done in enumerate(asyncio.as_completed(tasks), 1):
            category, name, entries = await done
            print(f"[{i}/{len(tasks)}] {name} ({category}) - {len(entries)} tags", file=sys.stderr)
            output[category].extend(entries)

    return output


async def main() -> None:
    """Parse arguments, run the scraper, and write output JSON."""
    parser = argparse.ArgumentParser(description="Generate ollama-min.json from Ollama library pages.")
    parser.add_argument("--cache", action="store_true", help="Use cached HTML files")
    parser.add_argument("--clear-cache", action="store_true", help="Delete cache directory and exit")
    parser.add_argument("--output", default="static/ollama-min.json", help="Output file path")
    parser.add_argument("--concurrency", type=int, default=20, help="Max parallel requests")
    parser.add_argument(
        "--extra",
        default=Path(__file__).resolve().parent / "extra_models.json",
        metavar="FILE",
        help="File with extra model specs to include (one per line, '#' for comments)",
    )
    parser.add_argument(
        "--merge",
        default=Path(__file__).resolve().parent / "custom_models.json",
        metavar="FILE",
        help="JSON file with additional model entries to merge into the output",
    )
    parser.add_argument(
        "--skip-facts",
        action="store_true",
        help="Do not read the GGUF header of new or changed models (the memory estimate needs it); the stored facts stay",
    )
    parser.add_argument("--retry-missing", action="store_true", help="Read again the models an earlier build found to have no facts")
    args = parser.parse_args()

    if args.clear_cache:
        if CACHE_DIR.exists():
            shutil.rmtree(CACHE_DIR)
            print(f"Removed {CACHE_DIR}", file=sys.stderr)
        else:
            print(f"Cache directory {CACHE_DIR} does not exist", file=sys.stderr)
        return

    extra_specs: ExtraSpec = {"extra": {"embeddings": [], "llms": [], "txt2img": []}, "pickTags": {}}
    if args.extra and Path(args.extra).exists():
        async with aiofiles.open(args.extra, encoding="utf-8") as f:
            content = await f.read()
        extra_specs = json.loads(content)
        print(
            f"Extra models: {len(extra_specs['extra']['embeddings'])}, {len(extra_specs['extra']['llms'])}, "
            f"{len(extra_specs['extra']['txt2img'])} specs from {args.extra}",
            file=sys.stderr,
        )

    data: MinJson = await build_min_json(use_cache=args.cache, concurrency=args.concurrency, extra_specs=extra_specs)

    if args.merge and Path(args.merge).exists():
        merge_path = Path(args.merge)
        merge_data: dict[str, list[ModelEntry]] = json.loads(merge_path.read_text(encoding="utf-8"))
        for category in ("embeddings", "llms", "txt2img", "decision"):
            data[category].extend(merge_data.get(category, []))  # type: ignore[literal-required]
        total_merged = sum(len(v) for v in merge_data.values())
        print(f"Merged {total_merged} entries from {args.merge}", file=sys.stderr)

    for entries in (data["embeddings"], data["llms"], data["txt2img"], data["decision"]):
        entries.sort(key=lambda e: e["name"].casefold())

    output_path = Path(args.output)
    existing: dict[str, list[ModelEntry]] = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {}
    stopped: FactsStoppedError | None = None
    to_read = keep_known_facts(data["llms"], existing.get("llms", []), retry_missing=args.retry_missing)
    if to_read and not args.skip_facts:
        async with aiohttp.ClientSession(headers=HEADERS) as session:
            try:
                await read_facts(session, to_read, lambda msg: print(msg, file=sys.stderr))
            except FactsStoppedError as exc:
                stopped = exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(output_path, "w", encoding="utf-8") as f:
        await f.write(json.dumps(data, indent=4))

    total = len(data["embeddings"]) + len(data["llms"]) + len(data["txt2img"]) + len(data["decision"])
    print(f"Written {total} tags to {output_path}", file=sys.stderr)
    print(f"  embeddings: {len(data['embeddings'])}", file=sys.stderr)
    print(f"  llms:       {len(data['llms'])}", file=sys.stderr)
    print(f"  txt2img:    {len(data['txt2img'])}", file=sys.stderr)
    print(f"  decision:   {len(data['decision'])}", file=sys.stderr)
    if stopped is not None:
        print(f"Error: {stopped}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
