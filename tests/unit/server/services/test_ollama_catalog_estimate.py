# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The memory estimate of an Ollama catalogue model: from the facts stored with its entry, and nothing is fetched to work it out."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from server.docker import DockerOptions
from server.models.models import InstallModelIn, ListModelsFilters
from server.models.services import InstallServiceIn
from server.services.ollama_estimate import estimate_ollama, host_cpu_family
from server.services.ollama_service import (
    InstalledInfo,
    LoadedModelInfo,
    ModelInstalledInfo,
    OllamaModel,
    OllamaOptions,
    OllamaService,
    _read_models,  # pyright: ignore[reportPrivateUsage]
)
from server.utils.hardware import CpuInfo, HardwarePartInfo, IntelGpuInfo, NvidiaGpuInfo
from tests.unit.utils.vram_validation import load_ollama_set

_TAG = "llama3.2:1b"
_NVIDIA = [NvidiaGpuInfo(name="RTX 5070 Ti", vram="16 GB", id=0)]
_ROW = next(r for r in load_ollama_set().rows if r.model == _TAG and r.group == "gpu-fit")


@pytest.fixture(autouse=True)
def x86_host() -> Iterator[None]:
    """The figure of a CPU depends on the host: the tests run as on an x86 host unless they say otherwise."""
    with patch("server.services.ollama_estimate.platform.machine", return_value="x86_64"):
        yield


@pytest.fixture
def svc(tmp_path: Path) -> OllamaService:
    config = MagicMock()
    config.ollama_vram_overhead_factor = 1.0
    config.get_storage_services_dir.return_value = tmp_path
    service = OllamaService(
        config=config,
        endpoint_registry=MagicMock(),
        service_provider=MagicMock(),
        model_downloader=MagicMock(),
        docker_service=MagicMock(),
        hardware=MagicMock(gpus=[], total_vram_gb=16.0, cpu=CpuInfo(model="cpu", avx512=True)),
        services_manager=MagicMock(),
    )
    docker = object.__new__(DockerOptions)
    docker.container_name = "ollama-default"
    docker.name = "ollama"
    service.instances_info["default"].installed = InstalledInfo(
        instance_name="default",
        docker=docker,
        models={},
        options=InstallServiceIn(spec={}),
        parsed_options=OllamaOptions(),
        container_host="localhost",
        container_port=11434,
        docker_exposed_port=11434,
        base_url="http://localhost:11434",
    )
    service.models["default"][_TAG] = OllamaModel(
        id=_TAG, size="1.3GB", type="llm", hash="abc", context=131072, structure=_ROW.structure, facts=_ROW.facts
    )
    return service


def _hardware(svc: OllamaService, parts: Sequence[HardwarePartInfo]) -> Any:
    return patch.object(svc, "get_specified_hardware_parts", return_value=parts)


def _figure(*, on_gpu: bool, host_cpu: str = "x86_64+avx512", factor: float = 1.0, context: int = 4096) -> float:
    gib = estimate_ollama(_ROW.structure, _ROW.facts, on_gpu=on_gpu, host_cpu=host_cpu, context=context).gib
    assert gib is not None
    return round(gib * factor, 2)


def _listed(result: Any, model_id: str = _TAG) -> float | None:
    return next(m for m in result.list if m.id == model_id).vram_estimate_gb


def _install(svc: OllamaService, model_id: str = _TAG, internal_name: str | None = None) -> None:
    info = svc.get_instance_installed_info("default")
    info.models[model_id] = ModelInstalledInfo(
        id=model_id,
        registered_name=model_id,
        type="llm",
        options=InstallModelIn(spec={}),
        registration_id="reg-1",
        internal_name=internal_name,
    )


@pytest.mark.asyncio
async def test_a_model_that_is_not_pulled_is_listed_with_the_estimate_of_its_facts_and_nothing_is_fetched(svc: OllamaService) -> None:
    with (
        _hardware(svc, _NVIDIA),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
        patch("server.services.ollama_service.fetch_from", new_callable=AsyncMock) as mock_fetch,
    ):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) == _figure(on_gpu=True)
    assert abs(_listed(result) * 1024 - _ROW.measured_mib) <= 250  # type: ignore[operator]
    mock_fetch.assert_not_called()


@pytest.mark.asyncio
async def test_the_single_model_read_of_a_model_that_is_not_pulled_has_the_estimate_and_is_not_loaded(svc: OllamaService) -> None:
    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        model = await svc.get_model("default", _TAG)

    assert (model.vram_estimate_gb, model.is_loaded) == (_figure(on_gpu=True), False)


@pytest.mark.asyncio
async def test_the_estimate_is_there_when_the_instance_does_not_answer(svc: OllamaService) -> None:
    _install(svc)

    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value=None):
        result = await svc.list_models("default", ListModelsFilters())
        model = await svc.get_model("default", _TAG)

    assert _listed(result) == model.vram_estimate_gb == _figure(on_gpu=True)


@pytest.mark.asyncio
async def test_a_cpu_instance_gets_the_cpu_figure(svc: OllamaService) -> None:
    with (
        _hardware(svc, [CpuInfo(model="cpu", avx512=True)]),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
    ):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) == _figure(on_gpu=False)
    assert _figure(on_gpu=False) != _figure(on_gpu=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("machine", "avx512", "host_cpu"),
    [("x86_64", True, "x86_64+avx512"), ("x86_64", False, "x86_64"), ("aarch64", False, "aarch64"), ("arm64", False, "aarch64")],
)
async def test_the_cpu_figure_follows_the_host_through_the_repacked_token_table(
    svc: OllamaService, machine: str, avx512: bool, host_cpu: str
) -> None:
    cast("MagicMock", svc.hardware).cpu = CpuInfo(model="cpu", avx512=avx512)

    with (
        _hardware(svc, [CpuInfo(model="cpu", avx512=avx512)]),
        patch("server.services.ollama_estimate.platform.machine", return_value=machine),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
    ):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) == _figure(on_gpu=False, host_cpu=host_cpu)
    # a tied Q8_0 table of a number of rows divisible by 4 is repacked on arm64 only
    assert (_figure(on_gpu=False, host_cpu="aarch64") > _figure(on_gpu=False, host_cpu="x86_64")) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("avx512", "avx2"), [(True, True), (False, True), (False, False)])
async def test_the_cpu_family_of_the_host_is_told_from_its_avx512_and_avx2_flags(svc: OllamaService, avx512: bool, avx2: bool) -> None:
    cpu = CpuInfo(model="cpu", avx512=avx512, avx2=avx2)
    cast("MagicMock", svc.hardware).cpu = cpu

    with (
        _hardware(svc, [cpu]),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
        patch("server.services.ollama_service.host_cpu_family", wraps=host_cpu_family) as family,
    ):
        await svc.list_models("default", ListModelsFilters())

    family.assert_called_with(avx512=avx512, avx2=avx2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parts",
    [
        pytest.param([IntelGpuInfo(name="Arc", vram=None, id=0)], id="a_gpu_of_another_make"),
        pytest.param([*_NVIDIA, IntelGpuInfo(name="Arc", vram=None, id=1)], id="a_mixed_set_of_gpus"),
    ],
)
async def test_an_instance_on_a_gpu_that_is_not_nvidia_gets_no_figure(svc: OllamaService, parts: list[HardwarePartInfo]) -> None:
    with _hardware(svc, parts), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) is None


def _options(svc: OllamaService, **options: Any) -> None:
    svc.get_instance_installed_info("default").parsed_options = OllamaOptions(**options)


def _gpus(vram: str, count: int = 1) -> list[HardwarePartInfo]:
    return [NvidiaGpuInfo(name="GPU", vram=vram, id=i) for i in range(count)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parts", "context"),
    [
        pytest.param(_gpus("16 GB"), 4096, id="16_gib_is_4096"),
        pytest.param(_gpus("22 GB"), 4096, id="22_gib_is_4096"),
        pytest.param(_gpus("23 GB"), 32768, id="23_gib_is_32768"),
        pytest.param(_gpus("24 GB"), 32768, id="24_gib_is_32768"),
        pytest.param(_gpus("16 GB", 2), 32768, id="two_cards_of_16_gib_are_32_gib"),
        pytest.param(_gpus("46 GB"), 32768, id="46_gib_is_32768"),
    ],
)
async def test_an_instance_without_a_context_of_its_own_starts_at_the_default_ollama_takes_from_the_vram_of_its_gpus(
    svc: OllamaService, parts: list[HardwarePartInfo], context: int
) -> None:
    with _hardware(svc, parts), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) == _figure(on_gpu=True, context=context)


@pytest.mark.asyncio
@pytest.mark.parametrize("vram", ["47 GB", "48 GB", "300 GB"])
async def test_an_instance_on_gpus_where_ollama_starts_at_262144_tokens_gets_no_figure(svc: OllamaService, vram: str) -> None:
    with _hardware(svc, _gpus(vram)), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) is None


@pytest.mark.asyncio
async def test_a_cpu_instance_on_a_host_with_a_big_gpu_starts_at_4096_whatever_the_vram_of_the_host(svc: OllamaService) -> None:
    cast("MagicMock", svc.hardware).total_vram_gb = 48.0
    svc.default_context_length = svc.get_default_context_value()

    with (
        _hardware(svc, [CpuInfo(model="cpu", avx512=True)]),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
    ):
        result = await svc.list_models("default", ListModelsFilters())

    assert svc.default_context_length != 4096
    assert _listed(result) == _figure(on_gpu=False, context=4096)


@pytest.mark.asyncio
async def test_an_instance_on_one_card_of_a_host_with_more_vram_starts_at_4096(svc: OllamaService) -> None:
    cast("MagicMock", svc.hardware).total_vram_gb = 32.0
    svc.default_context_length = svc.get_default_context_value()

    with _hardware(svc, _gpus("16 GB")), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert svc.default_context_length == 32768
    assert _listed(result) == _figure(on_gpu=True, context=4096)


@pytest.mark.asyncio
async def test_an_instance_with_a_context_of_its_own_gets_the_figure_of_that_context_and_not_a_remembered_one(svc: OllamaService) -> None:
    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        default = _listed(await svc.list_models("default", ListModelsFilters()))
        _options(svc, context_length=8192)
        longer = _listed(await svc.list_models("default", ListModelsFilters()))

    assert default == _figure(on_gpu=True)
    assert longer == _figure(on_gpu=True, context=8192)
    assert default != longer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"context_length": 40000}, id="a_context_above_the_measured_ones"),
        pytest.param({"num_parallel": 2}, id="parallel_requests"),
        pytest.param({"num_parallel": 0}, id="parallel_requests_left_to_ollama"),
        pytest.param({"kv_cache_type": "q8_0"}, id="a_q8_0_kv_cache"),
        pytest.param({"kv_cache_type": "q4_0"}, id="a_q4_0_kv_cache"),
        pytest.param({"is_flash_attention": False}, id="flash_attention_off"),
    ],
)
async def test_an_instance_set_up_beyond_what_was_measured_gets_no_figure(svc: OllamaService, options: dict[str, Any]) -> None:
    _options(svc, **options)

    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"num_parallel": 1}, id="one_parallel_request"),
        pytest.param({"kv_cache_type": "f16"}, id="the_f16_kv_cache"),
        pytest.param({"is_flash_attention": True}, id="flash_attention_on"),
        pytest.param({"context_length": 4096}, id="the_default_context_set_by_hand"),
    ],
)
async def test_an_instance_that_sets_what_was_measured_keeps_the_figure(svc: OllamaService, options: dict[str, Any]) -> None:
    _options(svc, **options)

    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) == _figure(on_gpu=True)


def test_an_instance_whose_options_cannot_be_read_gets_no_figure(svc: OllamaService) -> None:
    with patch.object(svc, "get_instance_installed_info", side_effect=RuntimeError("not installed")):
        assert svc._catalog_estimate("default", _TAG) is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_a_model_with_no_facts_gets_no_figure(svc: OllamaService) -> None:
    svc.models["default"]["custom:1b"] = OllamaModel(id="custom:1b", size="1GB", type="llm", hash="x", context=4096)

    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result, "custom:1b") is None


@pytest.mark.asyncio
async def test_an_entry_added_by_a_refresh_has_no_facts_and_the_refresh_reads_no_header(svc: OllamaService) -> None:
    entry = {"id": "new-model:7b", "size": "4.1 GB", "hash": "sha256:abc123"}
    with (
        patch("server.services.ollama_service.OllamaCatalogClient") as mock_cls,
        patch("server.utils.ollama_registry.OllamaRegistryClient") as mock_registry,
        patch("server.services.ollama_service.fetch_from", new_callable=AsyncMock) as mock_fetch,
    ):
        mock_cls.return_value.fetch_trending = AsyncMock(return_value=[entry])
        known = svc.models["default"][_TAG]
        await (await svc.refresh_catalog()).wait()
    svc.models["default"][_TAG] = known  # the refresh rebuilds the models of the instance from the catalogue, which has no such entry here
    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result, "new-model:7b") is None
    assert _listed(result) == _figure(on_gpu=True)  # a known entry keeps its facts through the refresh
    mock_registry.assert_not_called()
    mock_fetch.assert_not_called()


@pytest.mark.asyncio
async def test_the_overhead_factor_of_the_configuration_still_scales_the_estimate(svc: OllamaService) -> None:
    svc.config.ollama_vram_overhead_factor = 1.1

    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) == _figure(on_gpu=True, factor=1.1)


@pytest.mark.asyncio
async def test_a_failing_estimate_leaves_the_field_empty_and_does_not_break_the_listing(svc: OllamaService) -> None:
    with (
        _hardware(svc, _NVIDIA),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
        patch("server.services.ollama_service.estimate_ollama", side_effect=ValueError("broken facts")),
    ):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) is None


@pytest.mark.asyncio
async def test_an_instance_whose_hardware_cannot_be_told_gets_no_figure(svc: OllamaService) -> None:
    with (
        patch.object(svc, "get_specified_hardware_parts", side_effect=RuntimeError("no hardware")),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
    ):
        result = await svc.list_models("default", ListModelsFilters())

    assert _listed(result) is None


@pytest.mark.asyncio
async def test_the_estimate_is_worked_out_once_per_model_and_hardware(svc: OllamaService) -> None:
    with (
        _hardware(svc, _NVIDIA),
        patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}),
        patch("server.services.ollama_service.estimate_ollama", wraps=estimate_ollama) as spy,
    ):
        await svc.list_models("default", ListModelsFilters())
        after_first = spy.call_count
        await svc.list_models("default", ListModelsFilters())

    assert after_first == sum(1 for m in svc.models["default"].values() if m.facts is not None)
    assert spy.call_count == after_first


@pytest.mark.asyncio
async def test_a_loaded_model_keeps_the_value_ollama_measured(svc: OllamaService) -> None:
    _install(svc)

    with (
        _hardware(svc, _NVIDIA),
        patch.object(
            svc, "_get_loaded_models", new_callable=AsyncMock, return_value={_TAG: LoadedModelInfo(context_length=4096, vram_gb=1.7)}
        ),
    ):
        result = await svc.list_models("default", ListModelsFilters())
        model = await svc.get_model("default", _TAG)

    assert _listed(result) == model.vram_estimate_gb == 1.7
    assert (model.is_loaded, svc._vram_cache[("default", _TAG)]) == (True, 1.7)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_a_loaded_model_without_a_measurement_gets_the_estimate_and_it_is_remembered(svc: OllamaService) -> None:
    _install(svc)

    with (
        _hardware(svc, _NVIDIA),
        patch.object(
            svc, "_get_loaded_models", new_callable=AsyncMock, return_value={_TAG: LoadedModelInfo(context_length=4096, vram_gb=None)}
        ),
    ):
        model = await svc.get_model("default", _TAG)

    assert (model.is_loaded, model.vram_estimate_gb) == (True, _figure(on_gpu=True))
    assert svc._vram_cache[("default", _TAG)] == _figure(on_gpu=True)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_a_loaded_model_without_a_measurement_keeps_the_value_remembered_before(svc: OllamaService) -> None:
    _install(svc)
    svc._vram_cache[("default", _TAG)] = 4.7  # pyright: ignore[reportPrivateUsage]

    with (
        _hardware(svc, _NVIDIA),
        patch.object(
            svc, "_get_loaded_models", new_callable=AsyncMock, return_value={_TAG: LoadedModelInfo(context_length=4096, vram_gb=None)}
        ),
    ):
        model = await svc.get_model("default", _TAG)

    assert (model.is_loaded, model.vram_estimate_gb) == (True, 4.7)


@pytest.mark.asyncio
async def test_a_loaded_model_without_a_measurement_or_facts_gets_no_figure_and_nothing_is_remembered(svc: OllamaService) -> None:
    svc.models["default"]["custom:1b"] = OllamaModel(id="custom:1b", size="1GB", type="llm", hash="x", context=4096)
    _install(svc, "custom:1b")

    with (
        _hardware(svc, _NVIDIA),
        patch.object(
            svc,
            "_get_loaded_models",
            new_callable=AsyncMock,
            return_value={"custom:1b": LoadedModelInfo(context_length=4096, vram_gb=None)},
        ),
    ):
        model = await svc.get_model("default", "custom:1b")

    assert (model.is_loaded, model.vram_estimate_gb) == (True, None)
    assert ("default", "custom:1b") not in svc._vram_cache  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_a_model_that_was_unloaded_drops_the_remembered_value_and_gets_the_estimate(svc: OllamaService) -> None:
    _install(svc)
    svc._vram_cache[("default", _TAG)] = 9.9  # pyright: ignore[reportPrivateUsage]

    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value={}):
        model = await svc.get_model("default", _TAG)

    assert (model.is_loaded, model.vram_estimate_gb) == (False, _figure(on_gpu=True))
    assert ("default", _TAG) not in svc._vram_cache  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_a_model_installed_under_another_internal_name_is_looked_up_by_that_name_in_ps(svc: OllamaService) -> None:
    _install(svc, internal_name="llama3.2:1b-customcontextlength")
    loaded = {"llama3.2:1b-customcontextlength": LoadedModelInfo(context_length=8192, vram_gb=2.5)}

    with _hardware(svc, _NVIDIA), patch.object(svc, "_get_loaded_models", new_callable=AsyncMock, return_value=loaded):
        model = await svc.get_model("default", _TAG)

    assert (model.is_loaded, model.vram_estimate_gb) == (True, 2.5)


def test_the_shipped_catalogue_entries_load_with_or_without_facts() -> None:
    models = _read_models()

    assert models
    assert all(m.facts is None or m.structure is not None for m in models.values())
