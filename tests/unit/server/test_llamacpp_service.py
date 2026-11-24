# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from server.models.registries import GgufFileFacts, GgufStructure
from server.services.llamacpp_estimate import estimate_llamacpp
from server.services.llamacpp_service import LlamacppModel, LLamacppOptions, LLamacppService
from server.utils.hardware import AmdGpuInfo, HardwarePartInfo, IntelGpuInfo, NvidiaGpuInfo


@pytest.mark.parametrize(
    ("mib", "expected"),
    [
        (0.0, None),
        (4096.0, 4.0),
        (8192.0, 8.0),
        (512.5, round(512.5 / 1024, 2)),
    ],
)
def test_mib_to_gib(mib: float, expected: float | None):
    result = LLamacppService.mib_to_gib(mib)

    assert result == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "CUDA0 model buffer size = 4200.50 MiB\nCUDA0 KV buffer size = 512.00 MiB\nCUDA0 compute buffer size = 200.00 MiB\n",
            4912.5,
        ),
        (
            "CUDA0 model buffer size = 4000.00 MiB\nCUDA1 model buffer size = 4000.00 MiB\nCUDA0 KV buffer size = 256.00 MiB\nCUDA1 KV buffer size = 256.00 MiB\n",  # noqa: E501
            8512.0,
        ),
        ("", 0.0),
        ("some unrelated log output\nno matching lines here\n", 0.0),
    ],
)
def test_parse_llamacpp_vram_mib(raw: str, expected: float):
    result = LLamacppService._parse_llamacpp_vram_mib(raw)  # pyright: ignore[reportPrivateUsage]

    assert result == expected


_STRUCTURE = GgufStructure(arch="llama", context_length=8192, block_count=4, embedding_length=256, head_count=8, head_count_kv=2)
_FACTS = GgufFileFacts(file_bytes=110 * 2**20, tensor_bytes=100 * 2**20, token_embd_bytes=20 * 2**20, output_tied=True)


def _make_service_with_catalogue_model(
    model: LlamacppModel | None = None, options: LLamacppOptions | None = None, *, gpu: bool = True
) -> LLamacppService:
    installed_info = MagicMock()
    installed_info.models = {}
    installed_info.parsed_options = options or LLamacppOptions()
    svc = object.__new__(LLamacppService)
    svc.models = {
        "inst": {
            "my-model": model
            or LlamacppModel(url="https://huggingface.co/o/m/resolve/main/m.gguf", size="1GB", structure=_STRUCTURE, facts=_FACTS)
        }
    }
    svc.get_instance_installed_info = MagicMock(return_value=installed_info)
    svc.get_specified_hardware_parts = MagicMock(return_value=[NvidiaGpuInfo(name="RTX", vram="16GB", id=0)] if gpu else [MagicMock()])
    return svc


def test_get_catalog_estimate_is_the_profile_figure_of_the_stored_facts() -> None:
    svc = _make_service_with_catalogue_model()

    result = svc._get_catalog_estimate("inst", "my-model")  # pyright: ignore[reportPrivateUsage]

    assert result == estimate_llamacpp(_STRUCTURE, _FACTS, on_gpu=True).gib
    assert result is not None


def test_get_catalog_estimate_on_a_cpu_instance_is_the_cpu_figure() -> None:
    svc = _make_service_with_catalogue_model(gpu=False)

    result = svc._get_catalog_estimate("inst", "my-model")  # pyright: ignore[reportPrivateUsage]

    assert result == estimate_llamacpp(_STRUCTURE, _FACTS, on_gpu=False).gib


def test_get_catalog_estimate_ignores_the_settings_of_the_instance() -> None:
    default = _make_service_with_catalogue_model()
    changed = _make_service_with_catalogue_model(options=LLamacppOptions(kv_cache_type="q8_0", num_parallel=4))

    assert changed._get_catalog_estimate("inst", "my-model") == default._get_catalog_estimate("inst", "my-model")  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "model",
    [
        LlamacppModel(url="https://example.com/m.gguf", size="1GB", custom="my-model", structure=_STRUCTURE, facts=_FACTS),
        LlamacppModel(url="https://huggingface.co/o/m/resolve/main/m.gguf", size="1GB", structure=_STRUCTURE),
        LlamacppModel(url="https://huggingface.co/o/m/resolve/main/m.gguf", size="1GB", facts=_FACTS),
        LlamacppModel(url="https://huggingface.co/o/m/resolve/main/m.gguf", size="1GB"),
    ],
    ids=["custom model", "no facts", "no structure", "neither"],
)
def test_get_catalog_estimate_is_none_without_facts_or_for_a_custom_model(model: LlamacppModel) -> None:
    assert _make_service_with_catalogue_model(model)._get_catalog_estimate("inst", "my-model") is None  # pyright: ignore[reportPrivateUsage]


def test_get_catalog_estimate_of_an_unknown_model_is_none() -> None:
    assert _make_service_with_catalogue_model()._get_catalog_estimate("inst", "missing-model") is None  # pyright: ignore[reportPrivateUsage]


@patch("server.services.llamacpp_service.logger")
@patch("server.services.llamacpp_service.estimate_llamacpp")
def test_an_entry_whose_estimate_raises_is_built_without_figures_and_logs_it(mock_estimate: MagicMock, mock_logger: MagicMock) -> None:
    mock_estimate.side_effect = TypeError("broken")
    url = "https://huggingface.co/o/m/resolve/main/m.gguf"

    model = LlamacppModel(url=url, size="1GB", structure=_STRUCTURE, facts=_FACTS)

    assert (model.estimate_gib(on_gpu=True), model.estimate_gib(on_gpu=False)) == (None, None)
    assert mock_logger.debug.call_count == 2
    assert mock_logger.warning.call_count == 0
    assert url in mock_logger.debug.call_args.args
    assert mock_logger.debug.call_args.kwargs == {"exc_info": True}


def _make_service_with_container(container_name: str) -> LLamacppService:
    model_info = MagicMock()
    model_info.docker.container_name = container_name
    installed_info = MagicMock()
    installed_info.models = {"my-model": model_info}
    svc = object.__new__(LLamacppService)
    svc.get_instance_installed_info = MagicMock(return_value=installed_info)
    svc._log_cache = {}  # pyright: ignore[reportPrivateUsage]
    return svc


@pytest.mark.asyncio
async def test_get_vram_from_logs_returns_value():
    svc = _make_service_with_container("my-container")
    raw = "CUDA0 model buffer size = 4096.00 MiB\n"

    with patch.object(svc, "_get_docker_logs", new=AsyncMock(return_value=raw)):
        result = await svc._get_vram_from_logs("inst", "my-model")  # pyright: ignore[reportPrivateUsage]

    assert result == 4.0


@pytest.mark.asyncio
async def test_get_vram_from_logs_unknown_model_returns_none():
    installed_info = MagicMock()
    installed_info.models = {}
    svc = object.__new__(LLamacppService)
    svc.get_instance_installed_info = MagicMock(return_value=installed_info)
    svc._log_cache = {}  # pyright: ignore[reportPrivateUsage]

    result = await svc._get_vram_from_logs("inst", "missing-model")  # pyright: ignore[reportPrivateUsage]

    assert result is None


@pytest.mark.asyncio
async def test_get_vram_from_logs_no_container_returns_none():
    svc = _make_service_with_container("")

    result = await svc._get_vram_from_logs("inst", "my-model")  # pyright: ignore[reportPrivateUsage]

    assert result is None


@pytest.mark.asyncio
async def test_get_vram_from_logs_command_error_returns_none():
    svc = _make_service_with_container("my-container")

    with patch.object(svc, "_get_docker_logs", new=AsyncMock(side_effect=RuntimeError("docker error"))):
        result = await svc._get_vram_from_logs("inst", "my-model")  # pyright: ignore[reportPrivateUsage]

    assert result is None


@pytest.mark.asyncio
@patch("server.services.base2_service.Utils", new_callable=MagicMock)
async def test_get_docker_logs_cache_hit_skips_run_command(mock_utils: MagicMock):
    mock_utils.run_command = AsyncMock(return_value=MagicMock(stdout="log", stderr=""))

    svc = object.__new__(LLamacppService)
    svc._log_cache = {"my-container": (time.monotonic(), "cached log", 8.0)}  # pyright: ignore[reportPrivateUsage]

    result = await svc._get_docker_logs("my-container")  # pyright: ignore[reportPrivateUsage]

    assert result == "cached log"
    mock_utils.run_command.assert_not_called()


@pytest.mark.asyncio
@patch("server.services.base2_service.Utils", new_callable=MagicMock)
async def test_get_docker_logs_cache_miss_calls_run_command(mock_utils: MagicMock):
    mock_result = MagicMock()
    mock_result.stdout = "fresh log"
    mock_result.stderr = ""
    mock_utils.run_command = AsyncMock(return_value=mock_result)

    svc = object.__new__(LLamacppService)
    svc._log_cache = {}  # pyright: ignore[reportPrivateUsage]

    result = await svc._get_docker_logs("my-container")  # pyright: ignore[reportPrivateUsage]

    assert result == "fresh log"
    mock_utils.run_command.assert_called_once()


@pytest.mark.asyncio
@patch("server.services.base2_service.Utils", new_callable=MagicMock)
async def test_get_docker_logs_cache_expired_calls_run_command(mock_utils: MagicMock):
    mock_result = MagicMock()
    mock_result.stdout = "new log"
    mock_result.stderr = ""
    mock_utils.run_command = AsyncMock(return_value=mock_result)

    svc = object.__new__(LLamacppService)
    svc._log_cache = {"my-container": (time.monotonic() - 100, "stale log", 8.0)}  # pyright: ignore[reportPrivateUsage]

    result = await svc._get_docker_logs("my-container")  # pyright: ignore[reportPrivateUsage]

    assert result == "new log"
    mock_utils.run_command.assert_called_once()


def test_get_catalog_estimate_is_none_when_the_hardware_of_the_instance_cannot_be_told() -> None:
    svc = _make_service_with_catalogue_model()
    svc.get_instance_installed_info = MagicMock(side_effect=KeyError("inst"))

    assert svc._instance_runs_on_gpu("inst") is None  # pyright: ignore[reportPrivateUsage]
    assert svc._get_catalog_estimate("inst", "my-model") is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([MagicMock()], False),
        ([NvidiaGpuInfo(name="RTX", vram="16GB", id=0)], True),
        ([NvidiaGpuInfo(name="RTX", vram="16GB", id=0), NvidiaGpuInfo(name="RTX", vram="16GB", id=1)], True),
        ([IntelGpuInfo(name="Arc", vram="16GB", id=0)], None),
        ([AmdGpuInfo(name="RX", vram="16GB")], None),
        ([NvidiaGpuInfo(name="RTX", vram="16GB", id=0), IntelGpuInfo(name="Arc", vram="16GB", id=0)], None),
    ],
)
def test_only_an_instance_on_nvidia_cards_or_on_a_cpu_gets_a_figure(parts: list[HardwarePartInfo], expected: bool | None) -> None:
    svc = _make_service_with_catalogue_model()
    svc.get_specified_hardware_parts = MagicMock(return_value=parts)

    assert svc._instance_runs_on_gpu("inst") is expected  # pyright: ignore[reportPrivateUsage]
    assert (svc._get_catalog_estimate("inst", "my-model") is None) is (expected is None)  # pyright: ignore[reportPrivateUsage]


def test_the_figures_of_a_catalogue_entry_are_worked_out_when_it_is_built() -> None:
    with patch("server.services.llamacpp_service.estimate_llamacpp", wraps=estimate_llamacpp) as estimate:
        model = LlamacppModel(url="https://huggingface.co/o/m/resolve/main/m.gguf", size="1GB", structure=_STRUCTURE, facts=_FACTS)
        gpu, cpu = model.estimate_gib(on_gpu=True), model.estimate_gib(on_gpu=False)

    assert estimate.call_count == 2
    assert gpu is not None
    assert cpu is not None
    assert gpu > cpu


def test_an_entry_without_facts_and_a_custom_model_are_built_without_figures() -> None:
    url = "https://huggingface.co/o/m/resolve/main/m.gguf"

    assert LlamacppModel(url=url, size="1GB").estimate_gib(on_gpu=True) is None
    assert LlamacppModel(url=url, size="1GB", custom="m", structure=_STRUCTURE, facts=_FACTS).estimate_gib(on_gpu=False) is None
