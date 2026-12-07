# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for get_llamacpp_models.py script."""

import asyncio
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from scripts.get_llamacpp_models import (
    HeadersStoppedError,
    attach_facts,
    build_entries,
    collect_gguf_models,
    fetch_llamacpp_entries,
    fetch_model_files,
    fetch_popular_gguf_models,
    fmt_size,
    fmt_size_compact,
    get_json_with_retry,
    is_embedding,
    is_gguf,
    is_gguf_file,
    is_llm,
    is_mmproj_file,
    is_split_gguf_file,
    main,
    preserve_facts,
    quant_suffix,
    read_gguf_facts,
    size_label,
)
from scripts.utils.gguf_remote import HEADER_READ_SIZES, MAX_CONSECUTIVE_HEADER_FAILURES, HeaderFetchError, read_gguf_header
from scripts.utils.hf_common import DEFAULT_MODEL_DETAIL_CACHE_DIR
from server.models.registries import GgufFileFacts, GgufStructure, LlamacppRegistry, LlamacppRegistryEntry
from tests.unit.utils.gguf_builder import build_gguf_header


@pytest.mark.parametrize(
    ("size_bytes", "expected_output"),
    [
        (512, "512.0 B"),
        (1000, "1.0 KB"),
        (1000**3, "1.0 GB"),
        (1000**5, "1.0 PB"),
    ],
)
def test_fmt_size_variants(size_bytes: int, expected_output: str) -> None:
    assert fmt_size(size_bytes) == expected_output


@pytest.mark.parametrize(
    ("input_val", "expected"),
    [
        ("N/A", "N/A"),
        ("2.0 GB", "2.0GB"),
        ("512.0 MB", "512.0MB"),
        ("2.94 GB", "2.9GB"),
        ("2.1 GB", "2.1GB"),
        ("broken", "broken"),
    ],
)
def test_fmt_size_compact(input_val: str, expected: str) -> None:
    assert fmt_size_compact(input_val) == expected


@pytest.mark.parametrize(
    ("model_data", "expected"),
    [
        ({"id": "bartowski/Model-GGUF"}, True),
        ({"id": "org/model", "tags": ["gguf"]}, True),
        ({"id": "org/model"}, False),
        ({}, False),
        ({"id": "org/model", "tags": ["gguf"], "siblings": [{"rfilename": "model.safetensors"}, {"rfilename": "gguf/model.gguf"}]}, False),
        ({"id": "org/model", "tags": ["gguf"], "siblings": [{"rfilename": "model.safetensors.index.json"}]}, False),
        ({"id": "org/model", "tags": ["gguf"], "siblings": [{"rfilename": "pytorch_model.bin"}]}, False),
        ({"id": "org/model-GGUF", "tags": ["gguf"], "siblings": [{"rfilename": "model-Q4_K_M.gguf"}, {"rfilename": "README.md"}]}, True),
        ({"id": "org/model-GGUF", "tags": ["gguf"], "siblings": [{"rfilename": "onnx/model.safetensors"}]}, True),
    ],
    ids=[
        "gguf_in_name",
        "gguf_tag",
        "no_gguf",
        "missing_id",
        "mixed_safetensors",
        "mixed_safetensors_index",
        "mixed_pytorch_bin",
        "gguf_only_repo",
        "nested_weights_ignored",
    ],
)
def test_is_gguf(model_data: dict[str, object], expected: bool) -> None:
    assert is_gguf(model_data) is expected


@pytest.mark.parametrize(
    ("model_data", "expected"),
    [
        ({"id": "Aashraf995/KaLM-embedding-multilingual-mini-instruct-v2.5-GGUF"}, True),
        ({"id": "unsloth/bge-small-en-v1.5-GGUF"}, True),
        ({"id": "thenlper/gte-large-GGUF"}, True),
        ({"id": "unsloth/multilingual-e5-large-GGUF"}, True),
        ({"id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"}, False),
        # "e5-" is a common substring outside the intfloat family (version-ish tokens like
        # "Fable5-") and must not match without a recognized size suffix following it.
        ({"id": "GnLOLot/MiniCPM5-1B-Claude-Opus-Fable5-Thinking-GGUF"}, False),
        ({}, False),
    ],
    ids=["embed_in_name", "bge_prefix", "gte_prefix", "e5_prefix", "no_embed", "e5_substring_false_positive", "missing_id"],
)
def test_is_embedding(model_data: dict[str, object], expected: bool) -> None:
    assert is_embedding(model_data) is expected


@pytest.mark.parametrize(
    ("model_data", "expected"),
    [
        ({"id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"}, True),
        ({"id": "city96/FLUX.1-dev-gguf"}, False),
        ({"id": "city96/Qwen-Image-gguf"}, False),
        ({"id": "bullerwins/Wan2.2-I2V-A14B-GGUF"}, False),
        ({"id": "Serveurperso/Qwen3-TTS-GGUF"}, False),
        ({"id": "handy-computer/whisper-large-v3-gguf"}, False),
        ({"id": "handy-computer/Qwen3-ASR-0.6B-gguf"}, False),
        ({"id": "PaddlePaddle/PaddleOCR-VL-1.6-GGUF"}, False),
        # "imatrix" is a calibrated-quant technique, not a model kind — legitimate chat LLMs
        # advertise it in their name and must not be dropped for it.
        ({"id": "DavidAU/GLM-4.7-Flash-Uncensored-Heretic-NEO-CODE-Imatrix-MAX-GGUF"}, True),
        ({}, True),
    ],
    ids=["llm", "flux", "image", "video", "tts", "whisper", "asr", "ocr", "imatrix_not_excluded", "missing_id"],
)
def test_is_llm(model_data: dict[str, object], expected: bool) -> None:
    assert is_llm(model_data) is expected


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("model-00001-of-00005.gguf", True),
        ("model.gguf", False),
        ("model-Q4_K_M.gguf", False),
    ],
)
def test_is_split_gguf_file(filename: str, expected: bool) -> None:
    assert is_split_gguf_file(filename) is expected


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("mmproj-F16.gguf", True),
        ("mmproj-model-f16.gguf", True),
        ("model-Q4_K_M.gguf", False),
    ],
)
def test_is_mmproj_file(filename: str, expected: bool) -> None:
    assert is_mmproj_file(filename) is expected


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("model-Q4_K_M.gguf", True),
        ("model-00001-of-00005.gguf", False),
        ("config.json", False),
        ("model.safetensors", False),
        ("mmproj-F16.gguf", False),
        ("unet/Model-Q4_K_M.gguf", False),
        ("text_encoders/model.gguf", False),
    ],
)
def test_is_gguf_file(filename: str, expected: bool) -> None:
    assert is_gguf_file(filename) is expected


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "q4-k-m"),
        ("mistral-community_pixtral-12b-Q5_K_M.gguf", "q5-k-m"),
        ("model.Q8_0.gguf", "q8-0"),
        ("gemma-3-270m-it-F16.gguf", "f16"),
        ("gemma-2b.gguf", "gemma-2b"),
        ("Model-IQ3_XXS.gguf", "iq3-xxs"),
        ("model-F32.gguf", "f32"),
        ("model-BF16.gguf", "bf16"),
    ],
    ids=["q4", "q5", "q8", "f16", "no_quant_token", "i_quant", "f32", "bf16"],
)
def test_quant_suffix(filename: str, expected: str) -> None:
    assert quant_suffix(filename) == expected


def test_build_entries_one_per_quant_file() -> None:
    siblings = [
        {"rfilename": "model-Q4_K_M.gguf", "size": 1024**3},
        {"rfilename": "model-Q8_0.gguf", "size": 2 * 1024**3},
        {"rfilename": "config.json", "size": 100},
    ]

    entries = build_entries("org/model", siblings)

    names = [e.name for e in entries]
    assert names == ["org/model-q4-k-m", "org/model-q8-0"]
    assert entries[0].url == "https://huggingface.co/org/model/resolve/main/model-Q4_K_M.gguf"
    assert entries[0].size == "1.1GB"
    assert entries[1].size == "2.1GB"


def test_build_entries_skips_mmproj_files() -> None:
    siblings = [
        {"rfilename": "mmproj-F16.gguf", "size": 1024**3},
        {"rfilename": "model-Q4_K_M.gguf", "size": 1024**3},
    ]

    entries = build_entries("org/model", siblings)

    names = [e.name for e in entries]
    assert names == ["org/model-q4-k-m"]


def test_build_entries_records_mmproj_presence_as_hint_not_supports_vision() -> None:
    """A companion mmproj file is a catalog hint only - llama.cpp installs don't wire it up.

    `supports_vision` must stay None (never a wrong "vision works" guess); the presence signal
    is instead carried separately as `has_mmproj`.
    """
    siblings = [
        {"rfilename": "mmproj-F16.gguf", "size": 1024**3},
        {"rfilename": "model-Q4_K_M.gguf", "size": 1024**3},
    ]

    entries = build_entries("org/model", siblings)

    assert len(entries) == 1
    assert entries[0].supports_vision is None
    assert entries[0].has_mmproj is True


def test_build_entries_has_mmproj_none_when_no_mmproj_file() -> None:
    siblings = [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]

    entries = build_entries("org/model", siblings)

    assert len(entries) == 1
    assert entries[0].supports_vision is None
    assert entries[0].has_mmproj is None


def test_build_entries_skips_subdirectory_files() -> None:
    siblings = [
        {"rfilename": "unet/Model-Q4_K_M.gguf", "size": 1024**3},
        {"rfilename": "text_encoders/Model-F16.gguf", "size": 1024**3},
        {"rfilename": "model-Q4_K_M.gguf", "size": 1024**3},
    ]

    entries = build_entries("org/model", siblings)

    names = [e.name for e in entries]
    assert names == ["org/model-q4-k-m"]


def test_build_entries_skips_split_files() -> None:
    siblings = [
        {"rfilename": "model-00001-of-00002.gguf", "size": 1024**3},
        {"rfilename": "model-00002-of-00002.gguf", "size": 1024**3},
    ]

    entries = build_entries("org/model", siblings)

    assert entries == []


def test_build_entries_disambiguates_colliding_quant_suffixes() -> None:
    siblings = [
        {"rfilename": "Model-NEO-IQ2_M.gguf", "size": 1024**3},
        {"rfilename": "Model-NEO-MTP-IQ2_M.gguf", "size": 2 * 1024**3},
    ]

    entries = build_entries("org/model", siblings)

    names = [e.name for e in entries]
    assert names == ["org/model-model-neo-iq2-m", "org/model-model-neo-mtp-iq2-m"]
    assert len(set(names)) == 2


def test_build_entries_no_gguf_files() -> None:
    siblings = [{"rfilename": "config.json", "size": 100}]

    entries = build_entries("org/model", siblings)

    assert entries == []


def test_build_entries_missing_size_is_na() -> None:
    siblings = [{"rfilename": "model-Q4_K_M.gguf"}]

    entries = build_entries("org/model", siblings)

    assert entries[0].size == "N/A"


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
async def test_fetch_popular_gguf_models_passes_search_param() -> None:
    session = _make_mock_session([])

    await fetch_popular_gguf_models(session, "downloads", 50)

    call_kwargs = session.get.call_args
    params = call_kwargs[1]["params"]
    assert params["search"] == "GGUF"
    assert params["sort"] == "downloads"
    assert params["limit"] == "50"


@pytest.mark.asyncio
async def test_get_json_with_retry_retries_on_429_then_succeeds() -> None:
    failing_resp = AsyncMock()
    failing_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientResponseError(MagicMock(), (), status=429))
    failing_resp.headers = {}
    failing_resp.__aenter__ = AsyncMock(return_value=failing_resp)
    failing_resp.__aexit__ = AsyncMock(return_value=False)

    ok_resp = AsyncMock()
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json = AsyncMock(return_value=[{"id": "org/model-GGUF"}])
    ok_resp.__aenter__ = AsyncMock(return_value=ok_resp)
    ok_resp.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.get = MagicMock(side_effect=[failing_resp, ok_resp])

    with patch("asyncio.sleep", AsyncMock()) as mock_sleep:
        result = await get_json_with_retry(session, "https://huggingface.co/api/models", {})

    assert result == [{"id": "org/model-GGUF"}]
    assert mock_sleep.await_count == 1


def _make_failing_resp(status: int, headers: dict[str, str] | None = None) -> AsyncMock:
    resp = AsyncMock()
    resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientResponseError(MagicMock(), (), status=status))
    resp.headers = headers or {}
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    return resp


@pytest.mark.asyncio
async def test_get_json_with_retry_retries_on_5xx_then_succeeds() -> None:
    failing_resp = _make_failing_resp(503)

    ok_resp = AsyncMock()
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json = AsyncMock(return_value=[{"id": "org/model-GGUF"}])
    ok_resp.__aenter__ = AsyncMock(return_value=ok_resp)
    ok_resp.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.get = MagicMock(side_effect=[failing_resp, ok_resp])

    with patch("asyncio.sleep", AsyncMock()) as mock_sleep:
        result = await get_json_with_retry(session, "https://huggingface.co/api/models", {})

    assert result == [{"id": "org/model-GGUF"}]
    assert mock_sleep.await_count == 1


@pytest.mark.asyncio
async def test_get_json_with_retry_raises_after_exhausting_retries() -> None:
    session = MagicMock()
    session.get = MagicMock(side_effect=[_make_failing_resp(429) for _ in range(3)])

    with patch("asyncio.sleep", AsyncMock()), pytest.raises(aiohttp.ClientResponseError) as exc_info:
        await get_json_with_retry(session, "https://huggingface.co/api/models", {}, max_retries=3)

    assert exc_info.value.status == 429
    assert session.get.call_count == 3


@pytest.mark.asyncio
async def test_get_json_with_retry_raises_valueerror_on_http_date_retry_after() -> None:
    failing_resp = _make_failing_resp(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
    session = MagicMock()
    session.get = MagicMock(return_value=failing_resp)

    with pytest.raises(ValueError, match="Wed, 21 Oct 2015"):
        await get_json_with_retry(session, "https://huggingface.co/api/models", {}, max_retries=3)


@pytest.mark.asyncio
async def test_collect_gguf_models_deduplicates_and_filters() -> None:
    gguf_model = {"id": "org/model-GGUF"}
    non_gguf_model = {"id": "org/plain-model"}
    embedding_model = {"id": "org/embed-model-GGUF"}
    non_llm_model = {"id": "org/FLUX.1-dev-GGUF"}

    async def fake_fetch(session: Mock, sort: str, limit: int) -> list[dict[str, str]]:
        return [gguf_model, non_gguf_model, embedding_model, non_llm_model]

    with patch("scripts.get_llamacpp_models.fetch_popular_gguf_models", side_effect=fake_fetch):
        result = await collect_gguf_models(MagicMock(), {"downloads": 10})

    ids = [m["id"] for m in result]
    assert ids == ["org/model-GGUF"]


@pytest.mark.asyncio
async def test_collect_gguf_models_deduplicates_across_multiple_sort_keys() -> None:
    """Mirrors the justfile's real invocation, which combines --top-by-downloads and --top-by-likes."""
    shared_model = {"id": "org/shared-model-GGUF"}
    likes_only_model = {"id": "org/likes-only-model-GGUF"}

    async def fake_fetch(session: Mock, sort: str, limit: int) -> list[dict[str, str]]:
        if sort == "downloads":
            return [shared_model]
        return [shared_model, likes_only_model]

    with patch("scripts.get_llamacpp_models.fetch_popular_gguf_models", side_effect=fake_fetch):
        result = await collect_gguf_models(MagicMock(), {"downloads": 10, "likes": 10})

    ids = [m["id"] for m in result]
    assert ids == ["org/shared-model-GGUF", "org/likes-only-model-GGUF"]


@pytest.mark.asyncio
async def test_fetch_model_files_returns_siblings() -> None:
    data = {"siblings": [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]}
    session = _make_mock_session(data)
    sem = asyncio.Semaphore(1)

    siblings = await fetch_model_files(session, "org/model", sem)

    assert siblings == data["siblings"]


@pytest.mark.asyncio
async def test_fetch_model_files_returns_none_on_error(capsys: pytest.CaptureFixture[str]) -> None:
    mock_resp = AsyncMock()
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientResponseError(MagicMock(), (), status=404))
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    session = MagicMock()
    session.get = MagicMock(return_value=mock_resp)
    sem = asyncio.Semaphore(1)

    siblings = await fetch_model_files(session, "org/missing", sem)

    assert siblings is None
    assert "org/missing" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_fetch_llamacpp_entries_raises_when_no_sort_active() -> None:
    with pytest.raises(ValueError, match="Specify at least one"):
        await fetch_llamacpp_entries(MagicMock(), 0, 0, 0, log=lambda _msg: None)


@pytest.mark.asyncio
async def test_main_no_active_sort_prints_error(capsys: pytest.CaptureFixture[str]) -> None:
    await main(0, 0, 0, raw=False)

    captured = capsys.readouterr()
    assert "Specify at least one" in captured.err


@pytest.mark.asyncio
async def test_main_emits_multiple_entries_per_repo(capsys: pytest.CaptureFixture[str]) -> None:
    models = [{"id": "org/model-GGUF"}]
    files = [[{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}, {"rfilename": "model-Q8_0.gguf", "size": 2 * 1024**3}]]

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return models

    async def fake_files(session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None) -> list[dict[str, Any]]:
        return files[0]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(10, 0, 0, raw=True)

    out = capsys.readouterr().out
    data = json.loads(out)
    names = [e["name"] for e in data["llms"]]
    assert names == ["org/model-GGUF-q4-k-m", "org/model-GGUF-q8-0"]


@pytest.mark.asyncio
async def test_main_sorts_entries_case_insensitively_by_name(capsys: pytest.CaptureFixture[str]) -> None:
    # Repos are returned out of alphabetical order, and mixed case, to prove `main` re-sorts them
    # rather than preserving fetch order.
    models = [{"id": "org/Zebra-GGUF"}, {"id": "org/apple-GGUF"}, {"id": "org/Mango-GGUF"}]

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return models

    async def fake_files(session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None) -> list[dict[str, Any]]:
        return [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(10, 0, 0, raw=True)

    out = capsys.readouterr().out
    data = json.loads(out)
    names = [e["name"] for e in data["llms"]]
    assert names == ["org/apple-GGUF-q4-k-m", "org/Mango-GGUF-q4-k-m", "org/Zebra-GGUF-q4-k-m"]


@pytest.mark.asyncio
async def test_main_drops_repo_without_gguf_files(capsys: pytest.CaptureFixture[str]) -> None:
    models = [{"id": "org/model-GGUF"}]

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return models

    async def fake_files(session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None) -> list[dict[str, Any]]:
        return [{"rfilename": "config.json", "size": 100}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(10, 0, 0, raw=False)

    out = capsys.readouterr()
    data = json.loads(out.out)
    assert data["llms"] == []
    assert "Dropped 1 repo" in out.err


@pytest.mark.asyncio
async def test_main_distinguishes_failed_fetch_from_empty_repo(capsys: pytest.CaptureFixture[str]) -> None:
    # 20 repos so 1 failure (5%) stays under the 10% abort threshold.
    models = [{"id": f"org/model-ok-{i}"} for i in range(18)] + [{"id": "org/model-empty"}, {"id": "org/model-failed"}]

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return models

    async def fake_files(
        session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None
    ) -> list[dict[str, Any]] | None:
        if model_id == "org/model-empty":
            return [{"rfilename": "config.json", "size": 100}]
        if model_id == "org/model-failed":
            return None
        return [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(10, 0, 0, raw=False)

    out = capsys.readouterr()
    data = json.loads(out.out)
    assert len(data["llms"]) == 18
    assert "Failed to fetch file listing for 1 repo" in out.err
    assert "Dropped 1 repo" in out.err


@pytest.mark.asyncio
async def test_main_aborts_when_fetch_failure_rate_exceeds_threshold(capsys: pytest.CaptureFixture[str]) -> None:
    models = [{"id": f"org/model-{i}"} for i in range(10)]

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return models

    async def fake_files(
        session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None
    ) -> list[dict[str, Any]] | None:
        # 3/10 = 30% failure, above the 10% threshold.
        if model_id in ("org/model-0", "org/model-1", "org/model-2"):
            return None
        return [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
        pytest.raises(SystemExit) as exc_info,
    ):
        await main(10, 0, 0, raw=False)

    assert exc_info.value.code == 1
    assert "exceeds" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_output_writes_file_and_preserves_other_key(tmp_path: Path) -> None:
    output_path = tmp_path / "llamacpp-min.json"
    output_path.write_text(json.dumps({"other_key": ["unrelated"]}))

    models = [{"id": "org/model-GGUF"}]

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return models

    async def fake_files(session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None) -> list[dict[str, Any]]:
        return [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(10, 0, 0, raw=True, output=str(output_path))

    data = json.loads(output_path.read_text())
    assert data["llms"] == [
        {
            "name": "org/model-GGUF-q4-k-m",
            "url": "https://huggingface.co/org/model-GGUF/resolve/main/model-Q4_K_M.gguf",
            "size": "1.1GB",
            "jinja": False,
            "supports_vision": None,
            "has_mmproj": None,
        }
    ]
    assert data["other_key"] == ["unrelated"]


@pytest.mark.asyncio
async def test_main_output_preserves_jinja_flag_for_reappearing_entry(tmp_path: Path) -> None:
    output_path = tmp_path / "llamacpp-min.json"
    output_path.write_text(
        json.dumps(
            {
                "llms": [
                    {
                        "name": "org/legacy-curated-name",
                        "url": "https://huggingface.co/org/model-GGUF/resolve/main/model-Q4_K_M.gguf",
                        "size": "1GB",
                        "jinja": True,
                    }
                ]
            }
        )
    )

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return [{"id": "org/model-GGUF"}]

    async def fake_files(session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None) -> list[dict[str, Any]]:
        return [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(10, 0, 0, raw=True, output=str(output_path))

    data = json.loads(output_path.read_text())
    assert data["llms"] == [
        {
            "name": "org/model-GGUF-q4-k-m",
            "url": "https://huggingface.co/org/model-GGUF/resolve/main/model-Q4_K_M.gguf",
            "size": "1.1GB",
            "jinja": True,
            "supports_vision": None,
            "has_mmproj": None,
        }
    ]


@pytest.mark.asyncio
async def test_main_output_overwrites_llms_key(tmp_path: Path) -> None:
    output_path = tmp_path / "llamacpp-min.json"
    output_path.write_text(json.dumps({"llms": [{"name": "org/old-model", "url": "https://old", "size": "1GB"}]}))

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return [{"id": "org/new-model-GGUF"}]

    async def fake_files(session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None) -> list[dict[str, Any]]:
        return [{"rfilename": "new-model-Q4_K_M.gguf", "size": 1024**3}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(10, 0, 0, raw=True, output=str(output_path))

    data = json.loads(output_path.read_text())
    names = [e["name"] for e in data["llms"]]
    assert names == ["org/new-model-GGUF-q4-k-m"]


@pytest.mark.asyncio
async def test_main_passes_default_cache_dir_to_fetch_model_files() -> None:
    seen: list[Path | None] = []

    async def fake_collect(session: Mock, active: dict[str, int]) -> list[dict[str, str]]:
        return [{"id": "org/model-GGUF"}]

    async def fake_files(session: Mock, model_id: str, sem: asyncio.Semaphore, cache_dir: Path | None = None) -> list[dict[str, Any]]:
        seen.append(cache_dir)
        return [{"rfilename": "model-Q4_K_M.gguf", "size": 1024**3}]

    with (
        patch("scripts.get_llamacpp_models.collect_gguf_models", side_effect=fake_collect),
        patch("scripts.get_llamacpp_models.fetch_model_files", side_effect=fake_files),
        patch(
            "aiohttp.ClientSession",
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=MagicMock()), __aexit__=AsyncMock(return_value=False)),
        ),
    ):
        await main(1, 0, 0, raw=True)

    assert seen == [DEFAULT_MODEL_DETAIL_CACHE_DIR]


# --- GGUF facts read by the catalogue build -----------------------------------------------------------------------------------------------

_GGUF_METADATA: dict[str, Any] = {
    "general.architecture": "llama",
    "llama.context_length": 8192,
    "llama.embedding_length": 64,
    "llama.block_count": 1,
    "llama.attention.head_count": 4,
    "llama.attention.head_count_kv": 2,
    "tokenizer.ggml.tokens": ["a", "b", "c"],
}
_GGUF_TENSORS = [("token_embd.weight", (64, 100), 8, 6800), ("blk.0.attn_k.weight", (64, 16), 8, 1088)]


class _FakeHuggingFace:
    """Serves one GGUF file under `/org/model/resolve/main/m.gguf` with Range support and counts the requests per path."""

    def __init__(self) -> None:
        self.head, self.size = build_gguf_header(_GGUF_METADATA, _GGUF_TENSORS)
        self.blob = self.head + bytes(self.size - len(self.head))
        self.requests: list[tuple[str, str | None]] = []

    async def handle(self, request: web.Request) -> web.Response:
        self.requests.append((request.path, request.headers.get("Range")))
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers.get("Range", ""))
        if not match:
            return web.Response(body=self.blob)
        start, end = int(match.group(1)), min(int(match.group(2)), self.size - 1)
        return web.Response(status=206, body=self.blob[start : end + 1], headers={"Content-Range": f"bytes {start}-{end}/{self.size}"})


@pytest_asyncio.fixture
async def fake_hf() -> AsyncIterator[tuple[_FakeHuggingFace, str]]:
    fake = _FakeHuggingFace()
    app = web.Application()
    app.router.add_get("/huggingface.co/org/model/resolve/main/m.gguf", fake.handle)
    async with TestServer(app) as server:
        yield fake, str(server.make_url("/huggingface.co/org/model/resolve/main/m.gguf"))


def _entry(url: str, size_bytes: int, facts: GgufFileFacts | None = None) -> LlamacppRegistryEntry:
    return LlamacppRegistryEntry(name="org/model-q8-0", url=url, size=size_label(size_bytes), facts=facts)


@pytest.mark.asyncio
async def test_read_gguf_facts_reads_only_the_first_bytes(fake_hf: tuple[_FakeHuggingFace, str]) -> None:
    fake, url = fake_hf

    async with aiohttp.ClientSession() as session:
        summary = await read_gguf_facts(session, url)

    assert summary is not None
    structure, facts = summary
    assert (structure.arch, facts.file_bytes, facts.tensor_bytes) == ("llama", fake.size, 6800 + 1088)
    assert len(fake.requests) == 1
    assert fake.requests[0][1] == f"bytes=0-{HEADER_READ_SIZES[0] - 1}"


@pytest.mark.asyncio
async def test_read_gguf_facts_is_none_for_a_file_that_is_not_gguf(fake_hf: tuple[_FakeHuggingFace, str]) -> None:
    fake, url = fake_hf
    fake.blob = b"x" * 4096

    async with aiohttp.ClientSession() as session:
        assert await read_gguf_facts(session, url) is None


@pytest.mark.asyncio
async def test_attach_facts_reads_a_new_entry_once_and_an_unchanged_one_not_at_all(fake_hf: tuple[_FakeHuggingFace, str]) -> None:
    fake, url = fake_hf
    async with aiohttp.ClientSession() as session:
        first = [_entry(url, fake.size)]
        structures = await attach_facts(session, first, LlamacppRegistry(), lambda _: None)
        assert len(fake.requests) == 1
        assert first[0].facts is not None
        stored = LlamacppRegistry(llms=first, structures=structures)

        again = [_entry(url, fake.size)]
        kept = await attach_facts(session, again, stored, lambda _: None)

    assert len(fake.requests) == 1
    assert again[0].facts == first[0].facts
    assert kept == structures


@pytest.mark.asyncio
async def test_attach_facts_reads_an_entry_again_when_its_size_changed(fake_hf: tuple[_FakeHuggingFace, str]) -> None:
    fake, url = fake_hf
    async with aiohttp.ClientSession() as session:
        first = [_entry(url, fake.size)]
        structures = await attach_facts(session, first, LlamacppRegistry(), lambda _: None)
        stored = LlamacppRegistry(llms=first, structures=structures)

        changed = [_entry(url, 5 * 1000**3)]
        await attach_facts(session, changed, stored, lambda _: None)

    assert len(fake.requests) == 2
    assert changed[0].facts is not None


@pytest.mark.asyncio
async def test_attach_facts_leaves_an_entry_without_facts_when_the_header_cannot_be_read(fake_hf: tuple[_FakeHuggingFace, str]) -> None:
    fake, url = fake_hf
    fake.blob = b"x" * 4096
    entries = [_entry(url, 4096)]
    messages: list[str] = []

    async with aiohttp.ClientSession() as session:
        structures = await attach_facts(session, entries, LlamacppRegistry(), messages.append)

    assert entries[0].facts is None
    assert structures == {}
    assert any("No facts for 1" in m for m in messages)


def test_preserve_facts_copies_the_facts_of_an_unchanged_entry_only() -> None:
    url = "https://huggingface.co/org/model/resolve/main/m.gguf"
    facts = {"file_bytes": 2_000_000_000, "tensor_bytes": 1_990_000_000, "token_embd_bytes": 300_000_000, "output_tied": True}
    structure = {"arch": "llama", "context_length": 8192, "block_count": 16, "embedding_length": 2048, "head_count": 32}
    existing = {"llms": [{"name": "org/model-q8-0", "url": url, "size": "2.0GB", "facts": facts}], "structures": {"org/model": structure}}
    unchanged = LlamacppRegistryEntry(name="org/model-q8-0", url=url, size="2.0GB")
    resized = LlamacppRegistryEntry(name="org/model-q8-0", url=url, size="2.9GB")
    new = LlamacppRegistryEntry(name="org/other-q8-0", url="https://huggingface.co/org/other/resolve/main/m.gguf", size="2.0GB")

    preserve_facts([unchanged, resized, new], existing)

    assert unchanged.facts is not None
    assert unchanged.facts.file_bytes == 2_000_000_000
    assert resized.facts is None
    assert new.facts is None


@pytest.mark.asyncio
async def test_read_gguf_facts_raises_when_the_server_cannot_be_reached() -> None:
    async with aiohttp.ClientSession() as session:
        with pytest.raises(HeaderFetchError, match="could not be fetched"):
            await read_gguf_facts(session, "http://127.0.0.1:1/huggingface.co/o/m/resolve/main/m.gguf")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404])
async def test_read_gguf_facts_is_none_for_a_file_the_server_refuses_to_give(status: int) -> None:
    error = aiohttp.ClientResponseError(MagicMock(), (), status=status)

    with patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(side_effect=error)):
        assert await read_gguf_facts(MagicMock(), "https://huggingface.co/o/m/resolve/main/m.gguf") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403])
async def test_a_strict_header_read_raises_on_a_client_error_that_is_not_a_missing_file(status: int) -> None:
    error = aiohttp.ClientResponseError(MagicMock(), (), status=status)

    with (
        patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(side_effect=error)),
        pytest.raises(HeaderFetchError, match=f"HTTP {status}"),
    ):
        await read_gguf_header(MagicMock(), "https://registry.example/v2/m/blobs/sha256:abc", strict_client_errors=True)


@pytest.mark.asyncio
async def test_a_strict_header_read_is_none_for_a_missing_file() -> None:
    error = aiohttp.ClientResponseError(MagicMock(), (), status=404)

    with patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(side_effect=error)):
        assert await read_gguf_header(MagicMock(), "https://registry.example/v2/m/blobs/sha256:abc", strict_client_errors=True) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 503])
async def test_read_gguf_facts_raises_when_the_server_is_limiting_or_failing(status: int) -> None:
    error = aiohttp.ClientResponseError(MagicMock(), (), status=status)

    with (
        patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(side_effect=error)),
        pytest.raises(HeaderFetchError, match=f"HTTP {status}"),
    ):
        await read_gguf_facts(MagicMock(), "https://huggingface.co/o/m/resolve/main/m.gguf")


@pytest.mark.asyncio
async def test_read_gguf_facts_raises_when_the_size_of_the_file_is_not_stated() -> None:
    with (
        patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(return_value=(b"GGUF", None))),
        pytest.raises(HeaderFetchError, match="does not state the size"),
    ):
        await read_gguf_facts(MagicMock(), "https://huggingface.co/o/m/resolve/main/m.gguf")


@pytest.mark.asyncio
async def test_read_gguf_facts_reads_again_with_a_bigger_chunk_when_the_header_is_longer() -> None:
    head, size = build_gguf_header(_GGUF_METADATA, _GGUF_TENSORS)
    blob = head + bytes(size - len(head))
    sizes = (len(head) - 20, len(blob))

    async def read(_session: object, _url: str, _start: int, end: int) -> tuple[bytes, int]:
        return blob[: end + 1], len(blob)

    with (
        patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(side_effect=read)) as read_range,
        patch("scripts.utils.gguf_remote.HEADER_READ_SIZES", sizes),
    ):
        summary = await read_gguf_facts(MagicMock(), "https://huggingface.co/o/m/resolve/main/m.gguf")

    assert summary is not None
    assert read_range.await_count == 2


@pytest.mark.asyncio
async def test_read_gguf_facts_is_none_when_the_whole_file_is_read_and_the_header_is_still_cut() -> None:
    head, _ = build_gguf_header(_GGUF_METADATA, _GGUF_TENSORS)
    cut = head[:-20]

    with patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(return_value=(cut, len(cut)))) as read_range:
        assert await read_gguf_facts(MagicMock(), "https://huggingface.co/o/m/resolve/main/m.gguf") is None

    assert read_range.await_count == 1


@pytest.mark.asyncio
async def test_read_gguf_facts_is_none_when_the_header_is_longer_than_the_biggest_chunk() -> None:
    head, _ = build_gguf_header(_GGUF_METADATA, _GGUF_TENSORS)
    sizes = (len(head) - 20, len(head) - 10)

    async def read(_session: object, _url: str, _start: int, end: int) -> tuple[bytes, int]:
        return head[: end + 1], len(head) + 1000

    with (
        patch("scripts.utils.gguf_remote.get_range_with_retry", new=AsyncMock(side_effect=read)) as read_range,
        patch("scripts.utils.gguf_remote.HEADER_READ_SIZES", sizes),
    ):
        assert await read_gguf_facts(MagicMock(), "https://huggingface.co/o/m/resolve/main/m.gguf") is None

    assert read_range.await_count == 2


@pytest.mark.asyncio
async def test_attach_facts_skips_an_entry_that_is_not_a_file_of_a_repository_and_flags_another_structure() -> None:
    url = "https://huggingface.co/org/model/resolve/main/{}.gguf"
    other = GgufStructure(arch="llama", context_length=1, block_count=1, embedding_length=1, head_count=1)
    first = LlamacppRegistryEntry(name="a", url=url.format("a"), size="1.0GB")
    second = LlamacppRegistryEntry(name="b", url=url.format("b"), size="1.0GB")
    custom = LlamacppRegistryEntry(name="c", url="https://example.com/c.gguf", size="1.0GB")
    facts = GgufFileFacts(file_bytes=1, tensor_bytes=1, token_embd_bytes=1, output_tied=True)
    structure = GgufStructure(arch="llama", context_length=8192, block_count=1, embedding_length=64, head_count=4)
    messages: list[str] = []

    async def read(_session: object, entry_url: str) -> tuple[GgufStructure, GgufFileFacts]:
        return (structure if entry_url.endswith("a.gguf") else other), facts

    with patch("scripts.get_llamacpp_models.read_gguf_facts", new=AsyncMock(side_effect=read)):
        structures = await attach_facts(MagicMock(), [first, second, custom], LlamacppRegistry(), messages.append)

    assert structures == {"org/model": structure}
    assert (first.facts, second.facts, custom.facts) == (facts, None, None)
    assert any("another structure" in m for m in messages)


@pytest.mark.asyncio
async def test_main_with_facts_writes_the_facts_and_the_structures_of_the_repositories(tmp_path: Path) -> None:
    out = tmp_path / "llamacpp-min.json"
    entry = LlamacppRegistryEntry(name="org/model-q8-0", url="https://huggingface.co/org/model/resolve/main/m.gguf", size="1.0GB")
    facts = GgufFileFacts(file_bytes=1_000_000_000, tensor_bytes=999, token_embd_bytes=9, output_tied=True)
    structure = GgufStructure(arch="llama", context_length=8192, block_count=1, embedding_length=64, head_count=4)

    with (
        patch("scripts.get_llamacpp_models.fetch_llamacpp_entries", new=AsyncMock(return_value=[entry])),
        patch("scripts.get_llamacpp_models.read_gguf_facts", new=AsyncMock(return_value=(structure, facts))),
    ):
        await main(1, 0, 0, raw=True, output=str(out), read_facts=True)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["llms"][0]["facts"] == {"file_bytes": 1_000_000_000, "tensor_bytes": 999, "token_embd_bytes": 9, "output_tied": True}
    assert written["structures"] == {
        "org/model": {"arch": "llama", "context_length": 8192, "block_count": 1, "embedding_length": 64, "head_count": 4}
    }


def _structure(arch: str, layers: int = 1) -> GgufStructure:
    return GgufStructure(arch=arch, context_length=8192, block_count=layers, embedding_length=64, head_count=4)


_FILE_FACTS = GgufFileFacts(file_bytes=1_000_000_000, tensor_bytes=999, token_embd_bytes=9, output_tied=True)


async def _attach(
    names: dict[str, GgufStructure], existing: LlamacppRegistry | None = None
) -> tuple[list[LlamacppRegistryEntry], dict[str, GgufStructure]]:
    entries = [
        LlamacppRegistryEntry(name=name, url=f"https://huggingface.co/org/model/resolve/main/{name}.gguf", size="1.0GB") for name in names
    ]

    async def read(_session: object, url: str) -> tuple[GgufStructure, GgufFileFacts]:
        return names[url.rsplit("/", 1)[1].removesuffix(".gguf")], _FILE_FACTS

    with patch("scripts.get_llamacpp_models.read_gguf_facts", new=AsyncMock(side_effect=read)):
        return entries, await attach_facts(MagicMock(), entries, existing or LlamacppRegistry(), lambda _: None)


@pytest.mark.asyncio
async def test_the_structure_of_a_repository_is_the_one_most_of_its_files_have() -> None:
    draft, real = _structure("eagle3"), _structure("gpt-oss", 24)

    entries, structures = await _attach({"a-draft": draft, "b": real, "c": real})

    assert structures == {"org/model": real}
    assert [e.facts is not None for e in entries] == [False, True, True]


@pytest.mark.asyncio
async def test_a_tie_between_structures_goes_to_the_validated_architecture() -> None:
    unknown, validated = _structure("unvalidated-arch"), _structure("llama")

    entries, structures = await _attach({"a": unknown, "b": validated})

    assert structures == {"org/model": validated}
    assert [e.facts is not None for e in entries] == [False, True]


@pytest.mark.asyncio
async def test_a_kept_entry_takes_part_in_the_vote_and_loses_its_facts_when_outvoted() -> None:
    old, new = _structure("llama", 1), _structure("llama", 2)
    url = "https://huggingface.co/org/model/resolve/main/a.gguf"
    stored = LlamacppRegistry(
        llms=[LlamacppRegistryEntry(name="a", url=url, size="1.0GB", facts=_FILE_FACTS)], structures={"org/model": old}
    )

    entries, structures = await _attach({"a": old, "b": new, "c": new}, existing=stored)

    assert structures == {"org/model": new}
    assert [e.facts is not None for e in entries] == [False, True, True]


def _entries(count: int) -> list[LlamacppRegistryEntry]:
    return [
        LlamacppRegistryEntry(name=f"org/m{i}-q8-0", url=f"https://huggingface.co/org/m{i}/resolve/main/m.gguf", size="1.0GB")
        for i in range(count)
    ]


@pytest.mark.asyncio
async def test_attach_facts_marks_a_file_without_facts_and_reads_it_again_only_when_its_size_changes_or_on_request(
    fake_hf: tuple[_FakeHuggingFace, str],
) -> None:
    fake, url = fake_hf
    fake.blob = b"x" * 4096
    messages: list[str] = []
    async with aiohttp.ClientSession() as session:
        first = [_entry(url, 4096)]
        structures = await attach_facts(session, first, LlamacppRegistry(), lambda _: None)
        assert (first[0].facts, first[0].facts_unavailable, len(fake.requests)) == (None, True, 1)
        stored = LlamacppRegistry(llms=first, structures=structures)

        again = [_entry(url, 4096)]
        await attach_facts(session, again, stored, messages.append)
        assert (again[0].facts_unavailable, len(fake.requests)) == (True, 1)

        resized = [_entry(url, 5 * 1000**3)]
        await attach_facts(session, resized, stored, lambda _: None)
        assert len(fake.requests) == 2

        forced = [_entry(url, 4096)]
        await attach_facts(session, forced, stored, lambda _: None, retry_missing=True)

    assert len(fake.requests) == 3
    assert any("1 file(s) known to have no facts are not read again" in m for m in messages)


@pytest.mark.asyncio
async def test_attach_facts_does_not_mark_a_header_that_could_not_be_fetched() -> None:
    entries = _entries(1)
    messages: list[str] = []

    with patch("scripts.get_llamacpp_models.read_gguf_facts", new=AsyncMock(side_effect=HeaderFetchError("no route"))):
        structures = await attach_facts(MagicMock(), entries, LlamacppRegistry(), messages.append)

    assert (entries[0].facts, entries[0].facts_unavailable, structures) == (None, False, {})
    assert any("no route" in m for m in messages)


@pytest.mark.asyncio
async def test_attach_facts_stops_when_five_header_reads_fail_in_a_row() -> None:
    read = AsyncMock(side_effect=HeaderFetchError("rate limited"))

    with (
        patch("scripts.get_llamacpp_models.read_gguf_facts", new=read),
        pytest.raises(HeadersStoppedError, match=f"{MAX_CONSECUTIVE_HEADER_FAILURES} GGUF header reads failed in a row") as stopped,
    ):
        await attach_facts(MagicMock(), _entries(12), LlamacppRegistry(), lambda _: None)

    assert read.await_count == MAX_CONSECUTIVE_HEADER_FAILURES
    assert stopped.value.structures == {}
    assert "12 file(s) are still to read" in str(stopped.value)


@pytest.mark.asyncio
async def test_a_header_that_is_read_resets_the_count_of_failures_in_a_row() -> None:
    entries = _entries(9)
    failure = HeaderFetchError("rate limited")
    read = AsyncMock(side_effect=[failure] * 4 + [None] + [failure] * 4)

    with patch("scripts.get_llamacpp_models.read_gguf_facts", new=read):
        await attach_facts(MagicMock(), entries, LlamacppRegistry(), lambda _: None)

    assert [e.facts_unavailable for e in entries] == [False] * 4 + [True] + [False] * 4


@pytest.mark.asyncio
async def test_attach_facts_goes_on_when_one_file_raises_and_does_not_count_it_as_a_network_failure() -> None:
    entries = _entries(7)
    messages: list[str] = []
    read = AsyncMock(side_effect=[ZeroDivisionError("boom")] * 6 + [None])

    with patch("scripts.get_llamacpp_models.read_gguf_facts", new=read):
        await attach_facts(MagicMock(), entries, LlamacppRegistry(), messages.append)

    assert [e.facts_unavailable for e in entries] == [False] * 6 + [True]
    assert any(entries[0].url in m and "boom" in m for m in messages)


def test_preserve_facts_keeps_the_mark_of_a_file_without_facts_while_its_size_stays() -> None:
    url = "https://huggingface.co/org/model/resolve/main/m.gguf"
    existing = {"llms": [{"name": "org/model-q8-0", "url": url, "size": "2.0GB", "facts_unavailable": True}]}
    same = LlamacppRegistryEntry(name="org/model-q8-0", url=url, size="2.0GB")
    resized = LlamacppRegistryEntry(name="org/model-q8-0", url=url, size="2.9GB")

    preserve_facts([same, resized], existing)

    assert (same.facts_unavailable, resized.facts_unavailable) == (True, False)


@pytest.mark.asyncio
async def test_main_without_reading_facts_keeps_the_stored_ones(tmp_path: Path) -> None:
    out = tmp_path / "llamacpp-min.json"
    url = "https://huggingface.co/org/model/resolve/main/m.gguf"
    facts = {"file_bytes": 1_000_000_000, "tensor_bytes": 999, "token_embd_bytes": 9, "output_tied": True}
    structure = {"arch": "llama", "context_length": 8192, "block_count": 1, "embedding_length": 64, "head_count": 4}
    out.write_text(
        json.dumps(
            {"llms": [{"name": "org/model-q8-0", "url": url, "size": "1.0GB", "facts": facts}], "structures": {"org/model": structure}}
        )
    )
    entry = LlamacppRegistryEntry(name="org/model-q8-0", url=url, size="1.0GB")

    with (
        patch("scripts.get_llamacpp_models.fetch_llamacpp_entries", new=AsyncMock(return_value=[entry])),
        patch("scripts.get_llamacpp_models.read_gguf_facts", new=AsyncMock()) as read,
    ):
        await main(1, 0, 0, raw=True, output=str(out), read_facts=False)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["llms"][0]["facts"] == facts
    assert written["structures"] == {"org/model": structure}
    read.assert_not_awaited()


@pytest.mark.asyncio
async def test_main_writes_what_was_read_and_exits_with_an_error_when_the_header_reads_keep_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "llamacpp-min.json"
    facts = GgufFileFacts(file_bytes=1_000_000_000, tensor_bytes=999, token_embd_bytes=9, output_tied=True)
    structure = GgufStructure(arch="llama", context_length=8192, block_count=1, embedding_length=64, head_count=4)
    reads = [(structure, facts)] + [HeaderFetchError("down")] * MAX_CONSECUTIVE_HEADER_FAILURES

    with (
        patch("scripts.get_llamacpp_models.fetch_llamacpp_entries", new=AsyncMock(return_value=_entries(8))),
        patch("scripts.get_llamacpp_models.read_gguf_facts", new=AsyncMock(side_effect=reads)),
        pytest.raises(SystemExit) as exit_info,
    ):
        await main(1, 0, 0, raw=True, output=str(out), read_facts=True)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert exit_info.value.code == 1
    assert [bool(e.get("facts")) for e in written["llms"]] == [True] + [False] * 7
    assert list(written["structures"]) == ["org/m0"]
    assert "GGUF header reads failed in a row" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_passes_retry_missing_to_the_facts_reading(tmp_path: Path) -> None:
    out = tmp_path / "llamacpp-min.json"

    with (
        patch("scripts.get_llamacpp_models.fetch_llamacpp_entries", new=AsyncMock(return_value=_entries(1))),
        patch("scripts.get_llamacpp_models.attach_facts", new=AsyncMock(return_value={})) as attach,
    ):
        await main(1, 0, 0, raw=True, output=str(out), read_facts=True, retry_missing=True)

    assert attach.await_args is not None
    assert attach.await_args.kwargs == {"retry_missing": True}
