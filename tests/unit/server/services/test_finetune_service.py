# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import asyncio
import json
import shutil
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import aiohttp
import pytest
from fastapi import HTTPException
from multidict import CIMultiDict, CIMultiDictProxy
from pydantic import SecretStr
from yarl import URL

from server.models.models import InstallModelIn, ListModelsFilters, UninstallModelIn
from server.models.services import InstallServiceIn, UninstallServiceIn
from server.services.base2_service import CustomModel, Instance, InstanceConfig, ModelConfig
from server.services.finetune_service import (
    DownloadedInfo,
    FinetuneModel,
    FinetuneOptions,
    FinetuneService,
    InstalledInfo,
    ModelInstalledInfo,
)
from server.utils.core import DownloadedPacket, Stream, StreamChunk, StreamChunkProgress
from server.utils.exceptions import OpenAIHTTPException


@pytest.fixture
def deps() -> dict[str, Any]:
    docker_svc = MagicMock()
    docker_svc.get_docker_subnet.return_value = "172.20.0.0/16"
    docker_svc.get_isolation_warnings = AsyncMock(return_value=[])
    docker_svc.get_docker_container_name.side_effect = lambda name: f"df-{name}"  # pyright: ignore[reportUnknownLambdaType]
    docker_svc.get_user_for_docker = AsyncMock(return_value=None)
    config = MagicMock()
    config.standard_proxy_timeout_seconds = 300
    config.adapter_registry_secret = SecretStr("test-secret")
    service_provider = MagicMock()
    service_provider.add_warning = AsyncMock()
    return {
        "config": config,
        "endpoint_registry": MagicMock(),
        "service_provider": service_provider,
        "model_downloader": MagicMock(),
        "docker_service": docker_svc,
        "hardware": MagicMock(gpus=[]),
        "services_manager": MagicMock(),
    }


@pytest.fixture
def svc(deps: dict[str, Any]) -> FinetuneService:
    return FinetuneService(**deps)


def _make_installed_info(base_url: str = "http://172.20.0.1:8333") -> InstalledInfo:
    docker = MagicMock()
    docker.container_name = "df-finetune"
    return InstalledInfo(
        docker=docker,
        models={},
        options=InstallServiceIn(spec={}),
        parsed_options=FinetuneOptions(),
        container_host="172.20.0.1",
        container_port=8333,
        docker_exposed_port=8333,
        registration_id="reg-1",
        base_url=base_url,
    )


def _mock_adapter_registry_session_cls(status: int, json_data: dict[str, Any] | None = None) -> MagicMock:
    """Build a mock `aiohttp.ClientSession` class whose `session.get(url)` yields a mock response."""
    mock_response = AsyncMock()
    mock_response.status = status
    mock_response.raise_for_status = MagicMock()
    mock_response.json = AsyncMock(return_value=json_data or {})
    mock_response.__aenter__ = AsyncMock(return_value=mock_response)
    mock_response.__aexit__ = AsyncMock(return_value=False)

    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.get = MagicMock(return_value=mock_response)

    return MagicMock(return_value=mock_session)


def _mock_jobs_session_cls(*pages: dict[str, Any]) -> MagicMock:
    """Build a mock `aiohttp.ClientSession` class whose `session.get` yields the job list pages in order, then empty ones."""

    def make_response(page: dict[str, Any]) -> AsyncMock:
        response = AsyncMock()
        response.raise_for_status = MagicMock()
        response.json = AsyncMock(return_value=page)
        response.__aenter__ = AsyncMock(return_value=response)
        response.__aexit__ = AsyncMock(return_value=False)
        return response

    queue = list(pages)
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.get = MagicMock(side_effect=lambda *_args, **_kwargs: make_response(queue.pop(0) if queue else {"data": []}))  # pyright: ignore[reportUnknownLambdaType]
    return MagicMock(return_value=mock_session)


def _jobs_page(*jobs: tuple[str, str] | tuple[str, str, str], has_more: bool = False) -> dict[str, Any]:
    """A job list page; a job is `(id, model)` or `(id, model, status)`."""
    data = [{"id": job[0], "model": job[1], **({"status": job[2]} if len(job) == 3 else {})} for job in jobs]
    return {"object": "list", "data": data, "has_more": has_more}


@pytest.mark.asyncio
async def test_load_service_strips_any_persisted_model_entry(svc: FinetuneService) -> None:
    """A `services.json` written before the single-step install refactor may still list a
    per-model entry for deepfellow-finetune; it must not resurface as a "failed to load" warning."""
    raw_config = {
        "instances": {
            "default": {
                "options": {"spec": {"hardware": "GPU"}},
                "models": [{"model_id": "deepfellow-finetune", "options": {"spec": {}}}],
            }
        }
    }

    with patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()) as mock_super_load:
        await svc.load_service(raw_config)

    loaded_config = mock_super_load.call_args.args[0]
    assert loaded_config["instances"]["default"]["models"] == []


@pytest.mark.asyncio
async def test_load_service_keeps_persisted_base_models(svc: FinetuneService) -> None:
    base_model = {"model_id": "Qwen/Qwen2.5-7B", "options": {"spec": {}}}
    raw_config = {"instances": {"default": {"options": {"spec": {}}, "models": [base_model]}}}

    with patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()) as mock_super_load:
        await svc.load_service(raw_config)

    assert mock_super_load.call_args.args[0]["instances"]["default"]["models"] == [base_model]


@pytest.mark.asyncio
async def test_load_service_without_instances_key_still_calls_super(svc: FinetuneService) -> None:
    raw_config: dict[str, Any] = {}

    with patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()) as mock_super_load:
        await svc.load_service(raw_config)

    assert mock_super_load.call_count == 1
    assert mock_super_load.call_args == call(raw_config)


@pytest.mark.asyncio
async def test_load_service_skips_non_dict_instance_entries(svc: FinetuneService) -> None:
    raw_config = {"instances": {"default": "not-a-dict"}}

    with patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()) as mock_super_load:
        await svc.load_service(raw_config)

    loaded_config = mock_super_load.call_args.args[0]
    assert loaded_config["instances"]["default"] == "not-a-dict"


def test_get_type(svc: FinetuneService) -> None:
    assert svc.get_type() == "finetune"


def test_get_description_not_empty(svc: FinetuneService) -> None:
    assert svc.get_description()


def test_get_size(svc: FinetuneService) -> None:
    assert svc.get_size() == "8.56GB"


def test_get_spec_contains_hardware_and_prefix_fields(svc: FinetuneService) -> None:
    field_names = [f.name for f in svc.get_spec().fields]
    assert "hardware" in field_names
    assert "prefix" in field_names
    assert "proxy_timeout_seconds" in field_names


def test_get_custom_model_spec_asks_for_hugging_face_id(svc: FinetuneService) -> None:
    spec = svc.get_custom_model_spec()

    assert spec is not None
    assert [f.name for f in spec.fields] == ["id", "size"]


def test_get_installed_base_url_when_not_installed_returns_none(svc: FinetuneService) -> None:
    assert svc.get_installed_base_url() is None


def test_get_installed_base_url_when_installed_returns_url(svc: FinetuneService) -> None:
    svc.instances_info["default"].installed = _make_installed_info("http://172.20.0.1:8333")

    assert svc.get_installed_base_url() == "http://172.20.0.1:8333"


def test_get_installed_base_url_prefers_default_instance(svc: FinetuneService) -> None:
    svc.instances_info["second"] = Instance(_make_installed_info("http://172.20.0.2:8333"), None, {}, InstanceConfig())
    svc.instances_info["default"].installed = _make_installed_info("http://172.20.0.1:8333")

    assert svc.get_installed_base_url() == "http://172.20.0.1:8333"


def test_get_installed_base_url_falls_back_to_non_default_instance(svc: FinetuneService) -> None:
    """The adapters directory is shared, so a vLLM adapter install must work with only a non-default instance."""
    svc.instances_info["second"] = Instance(_make_installed_info("http://172.20.0.2:8333"), None, {}, InstanceConfig())

    assert svc.get_installed_base_url() == "http://172.20.0.2:8333"


def test_get_installed_base_url_for_explicit_instance_does_not_fall_back(svc: FinetuneService) -> None:
    svc.instances_info["second"] = Instance(_make_installed_info("http://172.20.0.2:8333"), None, {}, InstanceConfig())

    assert svc.get_installed_base_url("default") is None


@pytest.mark.asyncio
async def test_list_adapters_raises_409_when_not_installed(svc: FinetuneService) -> None:
    with pytest.raises(HTTPException) as exc:
        await svc.list_adapters()

    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_list_adapters_returns_parsed_response(svc: FinetuneService) -> None:
    svc.instances_info["default"].installed = _make_installed_info("http://172.20.0.1:8333")
    payload = {
        "object": "list",
        "data": [
            {
                "id": "pirate-0c571d9a",
                "object": "model",
                "created": 1777548607,
                "owned_by": "deepfellow",
                "base_model": "meta-llama/llama-3.1-8b-instruct",
                "formats": ["safetensors", "gguf"],
                "lora": {"rank": 16, "alpha": 32},
                "gguf": {"format": "f16", "file": "adapter.gguf"},
            }
        ],
    }
    mock_session_cls = _mock_adapter_registry_session_cls(200, payload)

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        result = await svc.list_adapters()

    assert len(result.data) == 1
    assert result.data[0].id == "pirate-0c571d9a"
    assert result.data[0].base_model == "meta-llama/llama-3.1-8b-instruct"
    mock_session_cls.return_value.get.assert_called_once_with("http://172.20.0.1:8333/v1/adapters")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [aiohttp.ClientConnectionError("connection refused"), TimeoutError()],
    ids=["unreachable", "timeout"],
)
async def test_list_adapters_raises_503_when_container_unavailable(svc: FinetuneService, error: Exception) -> None:
    svc.instances_info["default"].installed = _make_installed_info("http://172.20.0.1:8333")
    mock_session_cls = MagicMock()
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.get = MagicMock(side_effect=error)
    mock_session_cls.return_value = mock_session

    with (
        patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls),
        pytest.raises(HTTPException) as exc,
    ):
        await svc.list_adapters()

    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_list_adapters_raises_502_when_container_returns_error_status(svc: FinetuneService) -> None:
    svc.instances_info["default"].installed = _make_installed_info("http://172.20.0.1:8333")
    mock_session_cls = _mock_adapter_registry_session_cls(401)
    mock_response = mock_session_cls.return_value.get.return_value
    mock_response.raise_for_status = MagicMock(
        side_effect=aiohttp.ClientResponseError(request_info=MagicMock(), history=(), status=401, message="Unauthorized")
    )

    with (
        patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls),
        pytest.raises(HTTPException) as exc,
    ):
        await svc.list_adapters()

    assert exc.value.status_code == 502
    assert "HTTP 401" in exc.value.detail


def test_get_docker_options_returns_installed_container(svc: FinetuneService) -> None:
    installed = _make_installed_info()
    svc.instances_info["default"].installed = installed

    assert svc.get_docker_options("default", None) is installed.docker


def test_get_docker_options_rejects_model_id(svc: FinetuneService) -> None:
    svc.instances_info["default"].installed = _make_installed_info()

    with pytest.raises(HTTPException) as exc:
        svc.get_docker_options("default", "some-model")

    assert exc.value.status_code == 400


def test_service_has_docker_returns_true(svc: FinetuneService) -> None:
    assert svc.service_has_docker() is True


@pytest.mark.asyncio
async def test_stop_instance_no_installed_is_noop(svc: FinetuneService, deps: dict[str, Any]) -> None:
    deps["docker_service"].stop_docker = AsyncMock()

    await svc.stop_instance("default")

    assert deps["docker_service"].stop_docker.call_count == 0


@pytest.mark.asyncio
async def test_stop_instance_with_installed_stops_container(svc: FinetuneService, deps: dict[str, Any]) -> None:
    installed = _make_installed_info()
    svc.instances_info["default"].installed = installed
    deps["docker_service"].stop_docker = AsyncMock()

    await svc.stop_instance("default")

    assert deps["docker_service"].stop_docker.call_count == 1
    assert deps["docker_service"].stop_docker.call_args == call(installed.docker)


def test_get_installed_info_when_not_installed_returns_false(svc: FinetuneService) -> None:
    assert svc.get_installed_info("default") is False


def test_generate_instance_config_without_info(svc: FinetuneService) -> None:
    config = svc._generate_instance_config("default", None, None)  # pyright: ignore[reportPrivateUsage]

    assert config.options is None
    assert config.models == []
    assert config.registration_id is None


def test_generate_instance_config_with_info_without_models(svc: FinetuneService) -> None:
    installed = _make_installed_info()

    config = svc._generate_instance_config("default", installed, None)  # pyright: ignore[reportPrivateUsage]

    assert config.options == installed.options
    assert config.models == []
    assert config.container_name == "df-finetune"
    assert config.registration_id == "reg-1"


def test_load_download_info(svc: FinetuneService) -> None:
    info = svc._load_download_info({"model_path": "/models/hub/models--a--b"})  # pyright: ignore[reportPrivateUsage]

    assert info.model_path == "/models/hub/models--a--b"


def _mock_install_deps(deps: dict[str, Any]) -> None:
    deps["docker_service"].get_image_warnings = AsyncMock(return_value=[])
    deps["docker_service"].is_docker_image_pulled = AsyncMock(return_value=True)
    deps["docker_service"].install_and_run_docker = AsyncMock(return_value=(20000, True, False))
    deps["docker_service"].get_container_host.return_value = "172.20.0.1"
    deps["docker_service"].get_container_port.return_value = 8333
    deps["endpoint_registry"].register_custom_endpoint_as_proxy.return_value = "reg-1"


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_creates_container_in_one_step(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """Installing the service must create and start the container directly - no separate per-model install step."""
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)

    promise = await svc._install_instance("default", InstallServiceIn(spec={"prefix": "deepfellow-finetune"}))  # pyright: ignore[reportPrivateUsage]
    result = await promise.wait()

    assert isinstance(result, InstalledInfo)
    assert svc.service_downloaded is True
    assert deps["docker_service"].install_and_run_docker.call_count == 1
    docker_options = deps["docker_service"].install_and_run_docker.call_args.args[0]
    assert docker_options.image_port == 8333
    assert docker_options.name == "finetune"
    assert docker_options.container_name == "df-finetune"
    assert docker_options.image == "hub.simplito.com/deepfellow/deepfellow-finetune:0.0.20"
    assert docker_options.volumes == [
        f"{tmp_path}/models:/workspace/models",
        f"{tmp_path}/adapters:/workspace/adapters",
        f"{tmp_path}/finetune/configs:/workspace/configs",
        f"{tmp_path}/finetune/data:/workspace/data",
        f"{tmp_path}/finetune/db:/data",
    ]
    assert docker_options.env_vars["DFFT_DB_PATH"] == "/data/worker.db"
    assert (tmp_path / "models" / "hub").is_dir()
    assert (tmp_path / "adapters").is_dir()
    registered_options = deps["endpoint_registry"].register_custom_endpoint_as_proxy.call_args.kwargs["options"]
    assert registered_options.read_timeout_seconds == 300


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_runs_container_offline_without_hugging_face_token(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """Infra downloads base models, so the container must not reach the Hub nor receive the token."""
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    await promise.wait()

    env_vars = deps["docker_service"].install_and_run_docker.call_args.args[0].env_vars
    assert env_vars["HF_HUB_OFFLINE"] == "1"
    assert "HF_TOKEN" not in env_vars


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_authenticates_worker_with_adapter_registry_secret(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """df-finetune >= 0.0.19 refuses to start without DFFT_TOKEN; the proxy drops the client's Authorization, so it must send the token."""
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    await promise.wait()

    docker_options = deps["docker_service"].install_and_run_docker.call_args.args[0]
    assert docker_options.env_vars["DFFT_TOKEN"] == "test-secret"
    assert "DFFT_ALLOW_NOAUTH" not in docker_options.env_vars
    registered_options = deps["endpoint_registry"].register_custom_endpoint_as_proxy.call_args.kwargs["options"]
    assert registered_options.headers == {"Authorization": "Bearer test-secret"}


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_runs_worker_unauthenticated_without_adapter_registry_secret(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """Without a secret there's no token to give the worker, so it must be told to accept unauthenticated requests or it won't start."""
    mock_get_working_dir.return_value = tmp_path
    deps["config"].adapter_registry_secret = SecretStr("")
    _mock_install_deps(deps)

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    await promise.wait()

    docker_options = deps["docker_service"].install_and_run_docker.call_args.args[0]
    assert docker_options.env_vars["DFFT_ALLOW_NOAUTH"] == "1"
    assert "DFFT_TOKEN" not in docker_options.env_vars
    registered_options = deps["endpoint_registry"].register_custom_endpoint_as_proxy.call_args.kwargs["options"]
    assert registered_options.headers == {}


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_runs_as_infra_user_and_precreates_instance_dirs(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """The image runs as uid 1000; bind-mounted dirs created by the docker daemon would be root-owned and unwritable."""
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)
    deps["docker_service"].get_user_for_docker = AsyncMock(return_value="1234:1234")

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    await promise.wait()

    docker_options = deps["docker_service"].install_and_run_docker.call_args.args[0]
    assert docker_options.user == "1234:1234"
    for subdir in ("configs", "data", "db"):
        assert (tmp_path / "finetune" / subdir).is_dir()


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_uses_container_name_override_when_given(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)

    promise = await svc._install_instance("default", InstallServiceIn(spec={}), "pinned-name")  # pyright: ignore[reportPrivateUsage]
    await promise.wait()

    docker_options = deps["docker_service"].install_and_run_docker.call_args.args[0]
    assert docker_options.container_name == "pinned-name"


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_second_instance_gets_own_container_and_shares_models_and_adapters(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """A non-default instance must not collide with the default one on container name or per-instance state."""
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)
    svc.instances_info["second"] = Instance(None, None, {}, InstanceConfig())

    promise = await svc._install_instance("second", InstallServiceIn(spec={"prefix": "finetune-second"}))  # pyright: ignore[reportPrivateUsage]
    await promise.wait()

    docker_options = deps["docker_service"].install_and_run_docker.call_args.args[0]
    assert docker_options.name == "finetune-second"
    assert docker_options.container_name == "df-finetune-second"
    assert docker_options.volumes == [
        f"{tmp_path}/models:/workspace/models",
        f"{tmp_path}/adapters:/workspace/adapters",
        f"{tmp_path}/finetune-second/configs:/workspace/configs",
        f"{tmp_path}/finetune-second/data:/workspace/data",
        f"{tmp_path}/finetune-second/db:/data",
    ]
    deps["docker_service"].get_container_host.assert_called_once_with("172.20.0.0/16", docker_options)


@pytest.mark.asyncio
async def test_install_instance_raises_400_when_prefix_used_by_another_instance(svc: FinetuneService, deps: dict[str, Any]) -> None:
    """Each instance has its own job database, so two instances must not share one proxy prefix."""
    svc.instances_info["default"].installed = _make_installed_info()
    _mock_install_deps(deps)

    with pytest.raises(HTTPException) as exc:
        await svc._install_instance("second", InstallServiceIn(spec={"prefix": "deepfellow-finetune"}))  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400
    assert deps["docker_service"].install_and_run_docker.call_count == 0


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_reinstall_instance_keeps_its_own_prefix(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    svc.instances_info["default"].installed = _make_installed_info()
    _mock_install_deps(deps)

    promise = await svc._install_instance("default", InstallServiceIn(spec={"prefix": "deepfellow-finetune"}))  # pyright: ignore[reportPrivateUsage]
    await promise.wait()

    assert deps["docker_service"].install_and_run_docker.call_count == 1


@pytest.mark.asyncio
async def test_uninstall_instance_tears_down_container(svc: FinetuneService, deps: dict[str, Any]) -> None:
    installed = _make_installed_info()
    svc.instances_info["default"].installed = installed
    deps["docker_service"].uninstall_docker = AsyncMock()

    await svc._uninstall_instance("default", UninstallServiceIn(purge=False))  # pyright: ignore[reportPrivateUsage]

    assert svc.instances_info["default"].installed is None
    assert deps["docker_service"].uninstall_docker.call_count == 1
    assert deps["docker_service"].uninstall_docker.call_args == call(installed.docker)
    assert deps["endpoint_registry"].unregister_custom_endpoint.call_count == 1


@pytest.mark.asyncio
async def test_uninstall_instance_with_purge_removes_image(svc: FinetuneService, deps: dict[str, Any]) -> None:
    svc.instances_info["default"].installed = _make_installed_info()
    deps["docker_service"].uninstall_docker = AsyncMock()
    deps["docker_service"].remove_image = AsyncMock()
    svc._clear_working_dir = AsyncMock()  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    await svc._uninstall_instance("default", UninstallServiceIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert svc.service_downloaded is False
    deps["docker_service"].remove_image.assert_called_once_with("hub.simplito.com/deepfellow/deepfellow-finetune:0.0.20")


@pytest.mark.asyncio
async def test_uninstall_instance_when_not_installed_skips_teardown(svc: FinetuneService, deps: dict[str, Any]) -> None:
    deps["docker_service"].uninstall_docker = AsyncMock()

    await svc._uninstall_instance("default", UninstallServiceIn(purge=False))  # pyright: ignore[reportPrivateUsage]

    assert svc.instances_info["default"].installed is None
    assert deps["docker_service"].uninstall_docker.call_count == 0
    assert deps["endpoint_registry"].unregister_custom_endpoint.call_count == 0


@pytest.mark.asyncio
async def test_uninstall_instance_with_purge_keeps_image_when_other_instance_still_installed(
    svc: FinetuneService, deps: dict[str, Any]
) -> None:
    svc.instances_info["default"].installed = _make_installed_info()
    svc.instances_info["other"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    deps["docker_service"].uninstall_docker = AsyncMock()
    deps["docker_service"].remove_image = AsyncMock()
    svc._clear_working_dir = AsyncMock()  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    await svc._uninstall_instance("default", UninstallServiceIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert deps["docker_service"].remove_image.call_count == 0
    assert svc._clear_working_dir.call_count == 0  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    assert svc.instances_info["default"].installed is None


@pytest.mark.asyncio
async def test_uninstall_instance_with_purge_deletes_non_default_instance(svc: FinetuneService, deps: dict[str, Any]) -> None:
    svc.instances_info["other"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    deps["docker_service"].uninstall_docker = AsyncMock()
    deps["docker_service"].remove_image = AsyncMock()
    svc._clear_working_dir = AsyncMock()  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    await svc._uninstall_instance("other", UninstallServiceIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert "other" not in svc.instances_info


def _add_base_model(svc: FinetuneService, model_id: str = "Qwen/Qwen2.5-7B") -> None:
    svc._add_custom_model("default", CustomModel(id="c1", data={"id": model_id, "size": "15 GB"}))  # pyright: ignore[reportPrivateUsage]


def test_add_custom_model_registers_base_model(svc: FinetuneService) -> None:
    _add_base_model(svc)

    assert svc.models["default"] == {"Qwen/Qwen2.5-7B": FinetuneModel(size="15 GB", custom="c1")}


@pytest.mark.parametrize("model_id", ["", "a/b/c", "a b", "owner/na?me", "a--b/c", "../x", "owner/.."])
def test_add_custom_model_rejects_invalid_hugging_face_id(svc: FinetuneService, model_id: str) -> None:
    with pytest.raises(HTTPException) as exc:
        _add_base_model(svc, model_id)

    assert exc.value.status_code == 400
    assert svc.models.get("default", {}) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", ["", ".", "..", "-x/y", "owner/.hidden", "ówner/name"])
async def test_validate_custom_model_rejects_a_malformed_id_before_any_hub_call(svc: FinetuneService, model_id: str) -> None:
    with pytest.raises(HTTPException) as exc:
        await svc._validate_custom_model({"id": model_id})  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_update_custom_model_size_only_works_while_the_model_is_installed(svc: FinetuneService) -> None:
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    svc.instances_info["default"].installed.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())  # type: ignore[union-attr]
    model = CustomModel(id="c1", data={"id": "Qwen/Qwen2.5-7B", "size": "15 GB"})

    await svc._update_custom_model("default", model, {"id": "Qwen/Qwen2.5-7B", "size": "16 GB"})  # pyright: ignore[reportPrivateUsage]

    assert svc.models["default"]["Qwen/Qwen2.5-7B"] == FinetuneModel(size="16 GB", custom="c1")


@pytest.mark.asyncio
async def test_update_custom_model_with_a_new_id_rebuilds_the_base_model(svc: FinetuneService) -> None:
    _add_base_model(svc)
    model = CustomModel(id="c1", data={"id": "Qwen/Qwen2.5-7B", "size": "15 GB"})

    await svc._update_custom_model("default", model, {"id": "Qwen/Qwen2.5-0.5B", "size": "1 GB"})  # pyright: ignore[reportPrivateUsage]

    assert svc.models["default"] == {"Qwen/Qwen2.5-0.5B": FinetuneModel(size="1 GB", custom="c1")}


def test_add_custom_model_rejects_duplicate_id(svc: FinetuneService) -> None:
    _add_base_model(svc)

    with pytest.raises(HTTPException) as exc:
        _add_base_model(svc)

    assert exc.value.status_code == 400


def test_remove_custom_model_rejects_installed_model(svc: FinetuneService) -> None:
    _add_base_model(svc)
    installed = _make_installed_info()
    installed.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())

    with pytest.raises(HTTPException) as exc:
        svc._remove_custom_model("default", CustomModel(id="c1", data={"id": "Qwen/Qwen2.5-7B"}))  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_list_models_lists_added_base_models_with_install_state(svc: FinetuneService) -> None:
    _add_base_model(svc)
    _add_base_model(svc, "Qwen/Qwen2.5-0.5B")
    installed = _make_installed_info()
    installed.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())

    everything = await svc.list_models("default", ListModelsFilters())
    only_installed = await svc.list_models("default", ListModelsFilters(installed=True))

    assert [m.id for m in everything.list] == ["Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-0.5B"]
    assert [m.id for m in only_installed.list] == ["Qwen/Qwen2.5-7B"]
    assert everything.list[0].type == "finetune"
    assert everything.list[0].has_docker is False


@pytest.mark.asyncio
async def test_get_model_raises_400_for_unknown_model(svc: FinetuneService) -> None:
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())

    with pytest.raises(HTTPException) as exc:
        await svc.get_model("default", "unknown/model")

    assert exc.value.status_code == 400


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_model_downloads_into_shared_hub_cache(mock_get_working_dir: MagicMock, svc: FinetuneService, tmp_path: Path) -> None:
    """The model lands in the HF cache layout the container reads (`HF_HOME/hub/models--<org>--<name>`)."""
    mock_get_working_dir.return_value = tmp_path
    _add_base_model(svc)
    installed = _make_installed_info()
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())
    download = _download_laying_out(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B")

    with patch.object(FinetuneService, "_download_model_or_set_progress", download):
        promise = await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())  # pyright: ignore[reportPrivateUsage]
        result = await promise.wait()

    model_dir = tmp_path / "models" / "hub" / "models--Qwen--Qwen2.5-7B"
    assert result.details == "Installed"
    assert download.call_args.args[-1] == model_dir
    assert "Qwen/Qwen2.5-7B" in installed.models
    assert svc.models_downloaded["Qwen/Qwen2.5-7B"] == DownloadedInfo(model_path=str(model_dir))


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_model_removes_files_of_a_fresh_install_that_fails(
    mock_get_working_dir: MagicMock, svc: FinetuneService, tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    model_dir = tmp_path / "models" / "hub" / "models--Qwen--Qwen2.5-7B"

    async def failing_download(*_: Any) -> None:
        (model_dir / "blobs").mkdir(parents=True)
        raise HTTPException(502, "boom")

    with patch.object(FinetuneService, "_download_model_or_set_progress", AsyncMock(side_effect=failing_download)):
        promise = await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(HTTPException):
            await promise.wait()

    assert not model_dir.exists()


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_model_removes_files_of_a_fresh_install_that_is_not_a_loadable_checkpoint(
    mock_get_working_dir: MagicMock, svc: FinetuneService, tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    model_dir = tmp_path / "models" / "hub" / "models--Qwen--Qwen2.5-7B"

    async def download_without_weights(*_: Any) -> None:
        (model_dir / "blobs").mkdir(parents=True)

    with patch.object(FinetuneService, "_download_model_or_set_progress", AsyncMock(side_effect=download_without_weights)):
        promise = await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(HTTPException) as exc:
            await promise.wait()

    assert exc.value.status_code == 400
    assert not model_dir.exists()


@pytest.mark.asyncio
async def test_discard_failed_download_keeps_files_another_instance_is_installing(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = tmp_path / "models--Qwen--Qwen2.5-7B"
    model_dir.mkdir()
    svc._installing.add(("other", "Qwen/Qwen2.5-7B"))  # pyright: ignore[reportPrivateUsage]

    await svc._discard_failed_download(("default", "Qwen/Qwen2.5-7B"), "Qwen/Qwen2.5-7B", model_dir, fresh=True)  # pyright: ignore[reportPrivateUsage]

    assert model_dir.exists()


@pytest.mark.asyncio
async def test_install_model_raises_400_for_unknown_model(svc: FinetuneService) -> None:
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())

    with pytest.raises(HTTPException) as exc:
        await svc._install_model("default", "unknown/model", InstallModelIn())  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_install_model_raises_400_when_service_not_installed(svc: FinetuneService) -> None:
    _add_base_model(svc)

    with pytest.raises(HTTPException) as exc:
        await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400


def _setup_downloaded_model(svc: FinetuneService, tmp_path: Path) -> Path:
    model_dir = tmp_path / "models--Qwen--Qwen2.5-7B"
    model_dir.mkdir()
    installed = _make_installed_info()
    installed.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())
    svc.models_downloaded["Qwen/Qwen2.5-7B"] = DownloadedInfo(model_path=str(model_dir))
    return model_dir


@pytest.mark.asyncio
async def test_uninstall_model_without_purge_keeps_download(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=False))  # pyright: ignore[reportPrivateUsage]

    assert svc.get_instance_installed_info("default").models == {}
    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_deletes_download(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    mock_session_cls = _mock_jobs_session_cls(_jobs_page(("ftjob-1", "other/model")))

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert not model_dir.exists()
    assert svc.models_downloaded == {}
    assert mock_session_cls.return_value.get.call_count == 1
    assert mock_session_cls.return_value.get.call_args.args == ("http://172.20.0.1:8333/v1/fine_tuning/jobs",)


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_a_job_uses(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    mock_session_cls = _mock_jobs_session_cls(_jobs_page(("ftjob-1", "Qwen/Qwen2.5-7B")))

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_tolerates_download_purged_while_checking_jobs(svc: FinetuneService, tmp_path: Path) -> None:
    _setup_downloaded_model(svc, tmp_path)

    async def purge_meanwhile(*_args: Any, **_kwargs: Any) -> bool:
        svc.models_downloaded.clear()
        return False

    with patch.object(FinetuneService, "_is_base_model_used_by_jobs", side_effect=purge_meanwhile):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert svc.models_downloaded == {}


@pytest.mark.asyncio
async def test_install_model_during_purge_is_refused_as_retryable(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    _add_base_model(svc)
    install_errors: list[HTTPException] = []

    async def install_meanwhile(*_args: Any, **_kwargs: Any) -> bool:
        with pytest.raises(HTTPException) as exc:
            await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())  # pyright: ignore[reportPrivateUsage]
        install_errors.append(exc.value)
        return False

    with patch.object(FinetuneService, "_is_base_model_used_by_jobs", side_effect=install_meanwhile):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert [e.status_code for e in install_errors] == [503]
    assert "removed" in str(install_errors[0].detail)
    assert install_errors[0].headers is not None
    assert "Retry-After" in install_errors[0].headers
    assert not model_dir.exists()
    assert "Qwen/Qwen2.5-7B" not in svc.get_instance_installed_info("default").models
    assert svc._purging == set()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_releases_the_model_when_the_jobs_check_fails(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)

    with (
        patch.object(FinetuneService, "_is_base_model_used_by_jobs", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError),
    ):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert svc._purging == set()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_skips_a_model_already_being_purged(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc._purging.add("Qwen/Qwen2.5-7B")  # pyright: ignore[reportPrivateUsage]

    with patch.object(FinetuneService, "_is_base_model_used_by_jobs") as jobs_check:
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    jobs_check.assert_not_called()
    assert model_dir.is_dir()


@pytest.mark.asyncio
async def test_jobs_check_tolerates_an_instance_installed_while_awaiting(svc: FinetuneService, tmp_path: Path) -> None:
    _setup_downloaded_model(svc, tmp_path)
    mock_session_cls = _mock_jobs_session_cls()
    session = mock_session_cls.return_value
    original_get = session.get.side_effect

    def get_and_install(*args: Any, **kwargs: Any) -> Any:
        svc.instances_info.setdefault("late", Instance(None, None, {}, InstanceConfig()))
        return original_get(*args, **kwargs)

    session.get.side_effect = get_and_install

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        result = await svc._is_base_model_used_by_jobs("Qwen/Qwen2.5-7B", skip_instance=None)  # pyright: ignore[reportPrivateUsage]

    assert result is False
    assert "late" in svc.instances_info


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_follows_the_pages_of_the_job_list(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    mock_session_cls = _mock_jobs_session_cls(
        _jobs_page(("ftjob-2", "other/model"), has_more=True), _jobs_page(("ftjob-1", "Qwen/Qwen2.5-7B"))
    )

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert mock_session_cls.return_value.get.call_args_list[1].kwargs["params"]["after"] == "ftjob-2"


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_when_the_job_list_repeats_its_page(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    page = _jobs_page(("ftjob-2", "other/model"), has_more=True)
    mock_session_cls = _mock_jobs_session_cls(page, page, page)

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded
    assert mock_session_cls.return_value.get.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [aiohttp.ClientConnectionError("connection refused"), TimeoutError()],
    ids=["unreachable", "timeout"],
)
async def test_uninstall_model_with_purge_keeps_download_when_jobs_cannot_be_checked(
    svc: FinetuneService, tmp_path: Path, error: Exception
) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    mock_session_cls = _mock_jobs_session_cls()
    mock_session_cls.return_value.get = MagicMock(side_effect=error)

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_another_instance_is_restoring(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc.instances_info["other"] = Instance(None, None, {}, InstanceConfig())
    svc._restoring["other"] = InstanceConfig(models=[ModelConfig(model_id="Qwen/Qwen2.5-7B", options=InstallModelIn())])  # pyright: ignore[reportPrivateUsage]

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_ignores_finished_jobs(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    finished = _jobs_page(("ftjob-1", "Qwen/Qwen2.5-7B", "succeeded"), ("ftjob-2", "Qwen/Qwen2.5-7B", "failed"))
    mock_session_cls = _mock_jobs_session_cls(finished)

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert not model_dir.exists()
    assert svc.models_downloaded == {}


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_does_not_log_the_secret_when_the_jobs_check_gets_an_http_error(
    svc: FinetuneService, tmp_path: Path
) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    request_info = aiohttp.RequestInfo(
        url=URL("http://172.20.0.1:8333/v1/fine_tuning/jobs"),
        method="GET",
        headers=CIMultiDictProxy(CIMultiDict({"Authorization": "Bearer test-secret"})),
    )
    mock_session_cls = _mock_jobs_session_cls()
    mock_session_cls.return_value.get = MagicMock(
        side_effect=aiohttp.ClientResponseError(request_info, (), status=401, message="Unauthorized")
    )

    with (
        patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls),
        patch("server.services.finetune_service.logger") as mock_logger,
    ):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    logged = " ".join(str(c) for c in mock_logger.warning.call_args_list)
    assert "test-secret" not in logged
    assert "HTTP 401: Unauthorized" in logged
    assert model_dir.is_dir()


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_warns_when_a_job_keeps_the_download(
    svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    _setup_downloaded_model(svc, tmp_path)
    mock_session_cls = _mock_jobs_session_cls(_jobs_page(("ftjob-1", "Qwen/Qwen2.5-7B", "running")))

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    warning = deps["service_provider"].add_warning.await_args
    assert warning.args[0] == svc.get_type()
    assert "Qwen/Qwen2.5-7B" in warning.args[1]
    assert "job" in warning.args[1]
    assert warning.kwargs == {"model_id": "Qwen/Qwen2.5-7B"}


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_warns_when_another_instance_keeps_the_download(
    svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    other = _make_installed_info()
    other.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())
    svc.instances_info["other"] = Instance(other, None, {}, InstanceConfig())

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "another instance has it installed" in deps["service_provider"].add_warning.await_args.args[1]


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_survives_a_failure_to_record_the_warning(
    svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc._installing.add(("other", "Qwen/Qwen2.5-7B"))  # pyright: ignore[reportPrivateUsage]
    deps["service_provider"].add_warning = AsyncMock(side_effect=OSError("disk full"))

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" not in svc.get_instance_installed_info("default").models


@pytest.mark.asyncio
async def test_uninstall_model_without_purge_does_not_warn(svc: FinetuneService, deps: dict[str, Any], tmp_path: Path) -> None:
    _setup_downloaded_model(svc, tmp_path)
    svc._installing.add(("other", "Qwen/Qwen2.5-7B"))  # pyright: ignore[reportPrivateUsage]

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=False))  # pyright: ignore[reportPrivateUsage]

    deps["service_provider"].add_warning.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", ["restoring", "installing_instance", "installing_model"])
async def test_uninstall_instance_with_purge_keeps_shared_dir_while_another_instance_needs_it(
    svc: FinetuneService, deps: dict[str, Any], busy: str
) -> None:
    svc.instances_info["default"].installed = _make_installed_info()
    svc.instances_info["other"] = Instance(None, MagicMock() if busy == "installing_instance" else None, {}, InstanceConfig())
    if busy == "restoring":
        svc._restoring["other"] = InstanceConfig()  # pyright: ignore[reportPrivateUsage]
    if busy == "installing_model":
        svc._installing.add(("other", "Qwen/Qwen2.5-7B"))  # pyright: ignore[reportPrivateUsage]
    deps["docker_service"].uninstall_docker = AsyncMock()
    deps["docker_service"].remove_image = AsyncMock()
    svc._clear_working_dir = AsyncMock()  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    await svc._uninstall_instance("default", UninstallServiceIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert svc._clear_working_dir.call_count == 0  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    assert deps["docker_service"].remove_image.call_count == 0


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_another_instance_failed_to_load(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc.instances_info["other"] = Instance(None, None, {}, InstanceConfig())
    svc._failed_models["other"] = {"Qwen/Qwen2.5-7B"}  # pyright: ignore[reportPrivateUsage]

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_uninstall_instance_with_purge_deletes_models_without_asking_its_own_container(
    svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    deps["docker_service"].uninstall_docker = AsyncMock()
    deps["docker_service"].remove_image = AsyncMock()
    svc._clear_working_dir = AsyncMock()  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    mock_session_cls = _mock_jobs_session_cls()

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_instance("default", UninstallServiceIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert not model_dir.exists()
    assert mock_session_cls.return_value.get.call_count == 0


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_used_by_other_instance(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    other = _make_installed_info()
    other.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())
    svc.instances_info["other"] = Instance(other, None, {}, InstanceConfig())

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_install_model_returns_already_installed_when_model_in_info(svc: FinetuneService) -> None:
    _add_base_model(svc)
    installed = _make_installed_info()
    installed.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())

    promise = await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())  # pyright: ignore[reportPrivateUsage]
    result = await promise.wait()

    assert result.details == "Already installed"


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_another_instance_is_installing(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc._installing.add(("other", "Qwen/Qwen2.5-7B"))  # pyright: ignore[reportPrivateUsage]

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_while_another_instance_is_updating(
    svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc.instances_info["other"] = Instance(None, MagicMock(), {}, InstanceConfig())

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded
    assert "another instance is being installed or updated" in deps["service_provider"].add_warning.await_args.args[1]


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_keeps_download_in_progress(svc: FinetuneService, tmp_path: Path) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc.models_download_progress["Qwen/Qwen2.5-7B"] = MagicMock()

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert "Qwen/Qwen2.5-7B" in svc.models_downloaded


@pytest.mark.asyncio
async def test_uninstall_model_with_purge_tolerates_never_downloaded_model(svc: FinetuneService) -> None:
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())

    await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert svc.models_downloaded == {}


@pytest.mark.asyncio
async def test_get_model_returns_added_base_model(svc: FinetuneService) -> None:
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())

    result = await svc.get_model("default", "Qwen/Qwen2.5-7B")

    assert result.id == "Qwen/Qwen2.5-7B"
    assert result.custom == "c1"
    assert result.installed is False


@pytest.mark.asyncio
async def test_list_models_raises_404_for_unknown_instance(svc: FinetuneService) -> None:
    with pytest.raises(HTTPException) as exc:
        await svc.list_models("nope", ListModelsFilters())

    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_list_models_skips_instances_that_were_not_asked_for(svc: FinetuneService) -> None:
    _add_base_model(svc)
    svc.instances_info["other"] = Instance(None, None, {}, InstanceConfig())
    svc.models["other"] = {"a/b": FinetuneModel(size="1 GB")}

    result = await svc.list_models("other", ListModelsFilters())

    assert [m.id for m in result.list] == ["a/b"]


def test_restore_model_definition_brings_back_the_base_model(svc: FinetuneService) -> None:
    svc._restore_model_definition("second", "a/b", {"size": "1 GB", "custom": "c9"})  # pyright: ignore[reportPrivateUsage]

    assert svc.models["second"] == {"a/b": FinetuneModel(size="1 GB", custom="c9")}


def test_generate_instance_config_persists_installed_base_models_with_definition(svc: FinetuneService) -> None:
    _add_base_model(svc)
    installed = _make_installed_info()
    installed.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())

    config = svc._generate_instance_config("default", installed, None)  # pyright: ignore[reportPrivateUsage]

    assert [(m.model_id, m.definition) for m in config.models or []] == [("Qwen/Qwen2.5-7B", {"size": "15 GB", "custom": "c1"})]


@pytest.mark.asyncio
async def test_resolve_custom_model_size_uses_hugging_face(svc: FinetuneService) -> None:
    with patch("server.services.finetune_service.fetch_huggingface_model_size", new=AsyncMock(return_value="2.0 GB")) as fetch:
        size = await svc._resolve_custom_model_size({"id": "a/b"})  # pyright: ignore[reportPrivateUsage]

    assert size == "2.0 GB"
    assert fetch.call_args.args == ("a/b",)


@pytest.mark.asyncio
async def test_resolve_custom_model_size_returns_none_on_failure(svc: FinetuneService) -> None:
    with patch("server.services.finetune_service.fetch_huggingface_model_size", new=AsyncMock(side_effect=Exception("fail"))):
        size = await svc._resolve_custom_model_size({"id": "a/b"})  # pyright: ignore[reportPrivateUsage]

    assert size is None


def test_remove_custom_model_forgets_base_model(svc: FinetuneService) -> None:
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())

    svc._remove_custom_model("default", CustomModel(id="c1", data={"id": "Qwen/Qwen2.5-7B"}))  # pyright: ignore[reportPrivateUsage]

    assert svc.models["default"] == {}


def test_remove_custom_model_rejects_model_being_installed(svc: FinetuneService) -> None:
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    svc._installing.add(("default", "Qwen/Qwen2.5-7B"))  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(HTTPException) as exc:
        svc._remove_custom_model("default", CustomModel(id="c1", data={"id": "Qwen/Qwen2.5-7B"}))  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400
    assert "Qwen/Qwen2.5-7B" in svc.models["default"]


def test_remove_custom_model_tolerates_model_that_failed_to_register(svc: FinetuneService) -> None:
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())

    svc._remove_custom_model("default", CustomModel(id="c1", data={"id": "Qwen/Qwen2.5-7B"}))  # pyright: ignore[reportPrivateUsage]

    assert svc.models.get("default", {}) == {}


def test_add_custom_model_creates_missing_instance_catalog(svc: FinetuneService) -> None:
    svc._add_custom_model("second", CustomModel(id="c1", data={"id": "a/b"}))  # pyright: ignore[reportPrivateUsage]

    assert svc.models["second"] == {"a/b": FinetuneModel(size="unknown", custom="c1")}


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_uninstall_instance_uninstalls_its_base_models(mock_get_working_dir: MagicMock, svc: FinetuneService, tmp_path: Path) -> None:
    mock_get_working_dir.return_value = tmp_path
    model_dir = _setup_downloaded_model(svc, tmp_path)
    svc.docker_service.uninstall_docker = AsyncMock()  # pyright: ignore[reportAttributeAccessIssue]

    await svc._uninstall_instance("default", UninstallServiceIn(purge=False))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.is_dir()
    assert svc.instances_info["default"].installed is None


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_creates_catalog_for_new_instance(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)

    await svc._install_instance("fresh", InstallServiceIn(spec={"prefix": "finetune-fresh"}))  # pyright: ignore[reportPrivateUsage]

    assert svc.models["fresh"] == {}


@pytest.mark.asyncio
async def test_download_model_emits_final_progress(svc: FinetuneService, deps: dict[str, Any]) -> None:
    stream = MagicMock()

    async def packets(*args: object, **kwargs: object):  # type: ignore[misc]
        yield DownloadedPacket(downloaded_bytes_size=1000)

    deps["model_downloader"].hugging_face_repo_with_blobs_downloader.download.return_value = packets()

    await svc._download_model(stream, FinetuneModel(size="1 GB"), "a/b", Path("/tmp"))  # pyright: ignore[reportPrivateUsage]

    assert stream.emit.call_args_list[-1].args[0]["value"] == 1
    download = deps["model_downloader"].hugging_face_repo_with_blobs_downloader.download
    assert download.call_args == call("a/b", Path("/tmp"), safetensors_only=True)


@pytest.mark.asyncio
async def test_download_model_removes_incomplete_leftovers_once_downloaded(
    svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """A leftover of the container's interrupted download would make the model look incomplete on every load."""
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "oid1").write_bytes(b"x")
    (tmp_path / "blobs" / "oid2.incomplete").write_bytes(b"x")

    async def packets(*args: object, **kwargs: object):  # type: ignore[misc]
        yield DownloadedPacket(downloaded_bytes_size=1)

    deps["model_downloader"].hugging_face_repo_with_blobs_downloader.download.return_value = packets()

    await svc._download_model(MagicMock(), FinetuneModel(size="1 GB"), "a/b", tmp_path)  # pyright: ignore[reportPrivateUsage]

    assert sorted(p.name for p in (tmp_path / "blobs").iterdir()) == ["oid1"]


@pytest.mark.asyncio
async def test_download_model_keeps_incomplete_leftovers_when_the_download_fails(
    svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "oid2.incomplete").write_bytes(b"x")

    async def packets(*args: object, **kwargs: object):  # type: ignore[misc]
        raise HTTPException(502, "Hub down")
        yield

    deps["model_downloader"].hugging_face_repo_with_blobs_downloader.download.return_value = packets()

    with pytest.raises(HTTPException):
        await svc._download_model(MagicMock(), FinetuneModel(size="1 GB"), "a/b", tmp_path)  # pyright: ignore[reportPrivateUsage]

    assert (tmp_path / "blobs" / "oid2.incomplete").exists()


@pytest.mark.asyncio
async def test_download_model_or_set_progress_cleans_up_after_download(svc: FinetuneService) -> None:
    with patch.object(svc, "_download_model", new_callable=AsyncMock) as download:
        await svc._download_model_or_set_progress(MagicMock(), FinetuneModel(size="1 GB"), "a/b", Path("/tmp"))  # pyright: ignore[reportPrivateUsage]

    assert download.call_count == 1
    assert svc.models_download_progress == {}


def _join_download(svc: FinetuneService, *chunks: StreamChunkProgress) -> None:
    """Put another install's download of `a/b` in progress; like the real one, it is unregistered before its stream ends."""

    async def as_generator() -> AsyncGenerator[StreamChunkProgress]:
        del svc.models_download_progress["a/b"]
        for chunk in chunks:
            yield chunk

    svc.models_download_progress["a/b"] = SimpleNamespace(as_generator=as_generator)  # type: ignore[assignment]


@pytest.mark.asyncio
async def test_download_model_or_set_progress_forwards_a_download_already_in_progress(svc: FinetuneService) -> None:
    chunk = StreamChunkProgress(type="progress", stage="download", value=0.5, data={})
    _join_download(svc, chunk)
    output = MagicMock()

    with patch.object(svc, "_download_model", new_callable=AsyncMock):
        await svc._download_model_or_set_progress(output, FinetuneModel(size="1 GB"), "a/b", Path("/tmp"))  # pyright: ignore[reportPrivateUsage]

    assert output.emit.call_args_list == [call(chunk)]


@pytest.mark.asyncio
async def test_download_model_or_set_progress_stops_forwarding_at_a_non_download_chunk(svc: FinetuneService) -> None:
    _join_download(
        svc,
        StreamChunkProgress(type="progress", stage="install", value=1, data={}),
        StreamChunkProgress(type="progress", stage="download", value=1, data={}),
    )
    output = MagicMock()

    with patch.object(svc, "_download_model", new_callable=AsyncMock):
        await svc._download_model_or_set_progress(output, FinetuneModel(size="1 GB"), "a/b", Path("/tmp"))  # pyright: ignore[reportPrivateUsage]

    assert output.emit.call_count == 0


@pytest.mark.asyncio
async def test_download_model_or_set_progress_downloads_itself_once_the_joined_download_ends(svc: FinetuneService) -> None:
    """The joined stream ends the same way when that download failed, so the model must not be taken as downloaded."""
    _join_download(svc)
    output = MagicMock()
    model = FinetuneModel(size="1 GB")

    with patch.object(svc, "_download_model", new_callable=AsyncMock) as download:
        await svc._download_model_or_set_progress(output, model, "a/b", Path("/tmp"))  # pyright: ignore[reportPrivateUsage]

    assert download.call_args_list == [call(output, model, "a/b", Path("/tmp"))]
    assert svc.models_download_progress == {}


@pytest.mark.asyncio
async def test_download_model_or_set_progress_skips_the_hub_when_the_joined_download_left_a_complete_model(svc: FinetuneService) -> None:
    _join_download(svc)
    svc.models_downloaded["a/b"] = DownloadedInfo(model_path="/tmp")
    model = FinetuneModel(size="1 GB")

    with (
        patch.object(FinetuneService, "_is_cached_model_complete", return_value=True),
        patch.object(svc, "_download_model", new_callable=AsyncMock) as download,
    ):
        await svc._download_model_or_set_progress(MagicMock(), model, "a/b", Path("/tmp"))  # pyright: ignore[reportPrivateUsage]

    download.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["validating_files", "paused", "queued", "running"])
async def test_uninstall_model_with_purge_keeps_download_for_a_job_in_any_unfinished_status(
    svc: FinetuneService, tmp_path: Path, status: str
) -> None:
    model_dir = _setup_downloaded_model(svc, tmp_path)
    mock_session_cls = _mock_jobs_session_cls(_jobs_page(("ftjob-1", "Qwen/Qwen2.5-7B", status)))

    with patch("server.services.finetune_service.aiohttp.ClientSession", mock_session_cls):
        await svc._uninstall_model("default", "Qwen/Qwen2.5-7B", UninstallModelIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert model_dir.exists()


def _job_request(body: bytes, method: str = "POST") -> MagicMock:
    async def stream() -> AsyncGenerator[bytes]:
        yield body

    request = MagicMock()
    request.method = method
    request.stream = MagicMock(side_effect=stream)
    return request


def _install_with_base_model(svc: FinetuneService) -> None:
    installed = _make_installed_info()
    installed.models["Qwen/Qwen2.5-7B"] = ModelInstalledInfo(id="Qwen/Qwen2.5-7B", options=InstallModelIn())
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())


@pytest.mark.asyncio
async def test_job_with_installed_base_model_goes_through_with_its_body(svc: FinetuneService) -> None:
    _install_with_base_model(svc)
    body = b'{"model": "Qwen/Qwen2.5-7B", "training_file": "f"}'

    result = await svc._reject_job_for_missing_base_model("default", _job_request(body), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert result == body


@pytest.mark.asyncio
async def test_job_with_deeply_nested_body_goes_through_for_the_container_to_judge(svc: FinetuneService) -> None:
    _install_with_base_model(svc)
    body = b"[" * 100_000 + b"]" * 100_000

    result = await svc._reject_job_for_missing_base_model("default", _job_request(body), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert result == body


@pytest.mark.asyncio
async def test_job_with_missing_base_model_is_refused_with_400(svc: FinetuneService) -> None:
    _install_with_base_model(svc)

    with pytest.raises(HTTPException) as exc:
        await svc._reject_job_for_missing_base_model(  # pyright: ignore[reportPrivateUsage]
            "default", _job_request(b'{"model": "meta-llama/Llama-3.1-8B"}'), "v1/fine_tuning/jobs/"
        )

    assert isinstance(exc.value, OpenAIHTTPException)
    assert exc.value.status_code == 400
    assert exc.value.param == "model"
    assert exc.value.code == "model_not_found"
    assert "meta-llama/Llama-3.1-8B" in exc.value.detail
    assert "install" in exc.value.detail


@pytest.mark.asyncio
async def test_job_for_base_model_being_installed_gets_retryable_503(svc: FinetuneService) -> None:
    _install_with_base_model(svc)
    svc._installing.add(("default", "a/b"))  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(HTTPException) as exc:
        await svc._reject_job_for_missing_base_model("default", _job_request(b'{"model": "a/b"}'), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 503
    assert exc.value.headers is not None
    assert "Retry-After" in exc.value.headers


@pytest.mark.asyncio
async def test_job_for_persisted_base_model_still_loading_after_start_gets_retryable_503(svc: FinetuneService) -> None:
    _install_with_base_model(svc)
    svc._restoring["default"] = InstanceConfig(models=[ModelConfig(model_id="a/b", options=InstallModelIn())])  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(HTTPException) as exc:
        await svc._reject_job_for_missing_base_model("default", _job_request(b'{"model": "a/b"}'), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_job_for_model_not_among_the_ones_still_loading_is_refused_with_400(svc: FinetuneService) -> None:
    _install_with_base_model(svc)
    svc._restoring["default"] = InstanceConfig(models=[ModelConfig(model_id="other/model", options=InstallModelIn())])  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(HTTPException) as exc:
        await svc._reject_job_for_missing_base_model("default", _job_request(b'{"model": "a/b"}'), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_job_for_missing_model_while_instance_is_installing_gets_retryable_503(svc: FinetuneService) -> None:
    _install_with_base_model(svc)
    svc.instances_info["default"].installing = MagicMock()

    with pytest.raises(HTTPException) as exc:
        await svc._reject_job_for_missing_base_model("default", _job_request(b'{"model": "a/b"}'), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_job_before_install_is_recorded_gets_retryable_503_while_restoring(svc: FinetuneService) -> None:
    svc.instances_info["default"] = Instance(None, None, {}, InstanceConfig())
    svc._restoring["default"] = InstanceConfig()  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(HTTPException) as exc:
        await svc._reject_job_for_missing_base_model("default", _job_request(b'{"model": "a/b"}'), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_job_body_over_the_cap_is_refused_with_413(svc: FinetuneService) -> None:
    _install_with_base_model(svc)

    with pytest.raises(HTTPException) as exc:
        await svc._reject_job_for_missing_base_model(  # pyright: ignore[reportPrivateUsage]
            "default", _job_request(b"x" * (1024 * 1024 + 1)), "v1/fine_tuning/jobs"
        )

    assert exc.value.status_code == 413


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "sub_path"),
    [("GET", "v1/fine_tuning/jobs"), ("POST", "v1/fine_tuning/jobs/job-1/cancel"), ("POST", "v1/files")],
)
async def test_requests_other_than_job_creation_are_not_looked_into(svc: FinetuneService, method: str, sub_path: str) -> None:
    request = _job_request(b"{}", method)

    result = await svc._reject_job_for_missing_base_model("default", request, sub_path)  # pyright: ignore[reportPrivateUsage]

    assert result is None
    assert request.stream.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b'{"model": 5}', b"{}"])
async def test_job_the_proxy_cannot_read_is_left_for_the_container_to_judge(svc: FinetuneService, body: bytes) -> None:
    _install_with_base_model(svc)

    result = await svc._reject_job_for_missing_base_model("default", _job_request(body), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert result == body


@pytest.mark.asyncio
async def test_job_for_instance_that_is_not_installed_goes_through(svc: FinetuneService) -> None:
    body = b'{"model": "a/b"}'

    result = await svc._reject_job_for_missing_base_model("default", _job_request(body), "v1/fine_tuning/jobs")  # pyright: ignore[reportPrivateUsage]

    assert result == body


def _make_cached_model(
    hub: Path,
    dirname: str,
    *,
    config: bool = True,
    tokenizer: str | None = "tokenizer.json",
    weights: str | None = "model.safetensors",
    ref: str | None = "sha1",
    size: int = 10,
) -> Path:
    """Lay out a HuggingFace cache dir the way the blobs downloader and `from_pretrained` do (snapshot files are symlinks to blobs)."""
    model_dir = hub / dirname
    (model_dir / "blobs").mkdir(parents=True)
    snapshot = model_dir / "snapshots" / "sha1"
    snapshot.mkdir(parents=True)
    if ref is not None:
        (model_dir / "refs").mkdir()
        (model_dir / "refs" / "main").write_text(ref)
    names = [name for name in ("config.json" if config else None, tokenizer, weights) if name]
    for index, name in enumerate(names):
        (model_dir / "blobs" / f"oid{index}").write_bytes(b"x" * size)
        (snapshot / name).symlink_to(f"../../blobs/oid{index}")
    return model_dir


def _download_laying_out(hub: Path, dirname: str, **cached_model: Any) -> AsyncMock:
    """Mock `_download_model_or_set_progress` that leaves the model's cache dir as `_make_cached_model` lays it out."""

    async def download(*_: Any) -> None:
        shutil.rmtree(hub / dirname, ignore_errors=True)
        _make_cached_model(hub, dirname, **cached_model)

    return AsyncMock(side_effect=download)


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_adopts_complete_models_found_in_the_cache(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)
    model_dir = _make_cached_model(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B", size=500_000_000)
    svc.instances_info["default"] = Instance(None, None, {}, InstanceConfig())
    svc._base_models_to_adopt = {"default"}  # pyright: ignore[reportPrivateUsage]

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    installed = await promise.wait()

    assert set(installed.models) == {"Qwen/Qwen2.5-7B"}
    assert svc.models["default"]["Qwen/Qwen2.5-7B"].size == "1.5 GB"
    assert svc.models_downloaded["Qwen/Qwen2.5-7B"] == DownloadedInfo(model_path=str(model_dir))
    custom = svc.instances_info["default"].config.custom
    assert custom is not None
    assert [c.data for c in custom] == [{"id": "Qwen/Qwen2.5-7B", "size": "1.5 GB"}]
    assert svc.models["default"]["Qwen/Qwen2.5-7B"].custom == custom[0].id


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_leaves_models_the_catalog_already_knows_to_be_installed_by_hand(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)
    _make_cached_model(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B")
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(None, None, {}, InstanceConfig())
    svc._base_models_to_adopt = {"default"}  # pyright: ignore[reportPrivateUsage]

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    installed = await promise.wait()

    assert installed.models == {}
    assert svc.models_downloaded == {}
    assert svc.instances_info["default"].config.custom is None


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_skips_a_cached_model_whose_id_is_not_a_valid_model_id(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)
    hub = tmp_path / "models" / "hub"
    _make_cached_model(hub, "models--bad name--x")
    _make_cached_model(hub, "models--Qwen--Qwen2.5-7B")
    svc.instances_info["default"] = Instance(None, None, {}, InstanceConfig())
    svc._base_models_to_adopt = {"default"}  # pyright: ignore[reportPrivateUsage]

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    installed = await promise.wait()

    assert set(installed.models) == {"Qwen/Qwen2.5-7B"}


@pytest.mark.asyncio
async def test_download_model_or_set_progress_retries_when_the_joined_download_fails(svc: FinetuneService) -> None:
    """The first download fails; the install that joined it must download the model itself and succeed."""
    started = asyncio.Event()
    release = asyncio.Event()
    attempts = 0

    async def download(*_: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            started.set()
            await release.wait()
            raise RuntimeError("download failed")

    model = FinetuneModel(size="1 GB")
    with patch.object(svc, "_download_model", side_effect=download):
        first_stream: Stream[StreamChunk] = Stream()
        first = asyncio.create_task(svc._download_model_or_set_progress(first_stream, model, "a/b", Path("/tmp")))  # pyright: ignore[reportPrivateUsage]
        await started.wait()
        waiter = asyncio.create_task(svc._download_model_or_set_progress(Stream(), model, "a/b", Path("/tmp")))  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(0)
        release.set()
        # The failed download closes its stream, as `_install_model` does when it raises
        with pytest.raises(RuntimeError):
            await first
        first_stream.close()
        await asyncio.wait_for(waiter, timeout=5)

    assert attempts == 2
    assert svc.models_download_progress == {}


@pytest.mark.parametrize(
    "dirname",
    ["models--a--b--c", "models----name", "models--owner--", "models--"],
)
def test_find_cached_base_models_skips_dirs_whose_model_id_is_ambiguous(svc: FinetuneService, tmp_path: Path, dirname: str) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_cached_model(tmp_path / "models" / "hub", dirname)

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "layout",
    [
        {"config": False},
        {"tokenizer": None},
        {"weights": None},
        {"weights": "generation_config.json"},
        {"weights": "model-00001-of-00004.safetensors"},
        {"weights": "pytorch_model-00001-of-00002.bin"},
        {"ref": None},
        {"ref": "missing-sha"},
    ],
)
def test_find_cached_base_models_skips_incomplete_models(svc: FinetuneService, tmp_path: Path, layout: dict[str, Any]) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_cached_model(tmp_path / "models" / "hub", "models--a--b", **layout)

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_accepts_a_model_id_without_an_owner(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_cached_model(tmp_path / "models" / "hub", "models--gpt2")

        assert [model_id for model_id, _, _ in svc._find_cached_base_models()] == ["gpt2"]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("weights", ["training_args.bin", "adapter_model.safetensors", "optimizer.bin"])
def test_find_cached_base_models_skips_a_model_with_only_non_model_weight_files(svc: FinetuneService, tmp_path: Path, weights: str) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_cached_model(tmp_path / "models" / "hub", "models--a--b", weights=weights)

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_ignores_other_cache_entries(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        hub = tmp_path / "models" / "hub"
        (hub / "datasets--a--b").mkdir(parents=True)
        _make_cached_model(hub, "models--a--b", weights="pytorch_model.bin")

        assert [model_id for model_id, _, _ in svc._find_cached_base_models()] == ["a/b"]  # pyright: ignore[reportPrivateUsage]


def _make_sharded_model(
    tmp_path: Path, *, shards_present: list[str], weight_map: Any = None, index_name: str = "model.safetensors.index.json"
) -> Path:
    model_dir = _make_cached_model(tmp_path / "models" / "hub", "models--a--b", weights=None)
    snapshot = model_dir / "snapshots" / "sha1"
    index = {"weight_map": weight_map if weight_map is not None else {"w1": "s1.safetensors", "w2": "s2.safetensors"}}
    (snapshot / index_name).write_text(json.dumps(index))
    for shard in shards_present:
        (snapshot / shard).write_bytes(b"x")
    return model_dir


def test_find_cached_base_models_accepts_a_sharded_model_with_every_shard(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_sharded_model(tmp_path, shards_present=["s1.safetensors", "s2.safetensors"])

        assert [model_id for model_id, _, _ in svc._find_cached_base_models()] == ["a/b"]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("shards_present", "weight_map"),
    [(["s1.safetensors"], None), ([], {}), ([], "not-a-dict")],
)
def test_find_cached_base_models_skips_a_sharded_model_with_a_shard_missing_or_bad_index(
    svc: FinetuneService, tmp_path: Path, shards_present: list[str], weight_map: Any
) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_sharded_model(tmp_path, shards_present=shards_present, weight_map=weight_map)

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("stray", ["training_args.bin", "adapter_model.safetensors"])
def test_find_cached_base_models_skips_a_sharded_model_with_a_shard_missing_next_to_a_non_model_weight_file(
    svc: FinetuneService, tmp_path: Path, stray: str
) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_sharded_model(tmp_path, shards_present=["s1.safetensors", stray])

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_skips_a_model_with_an_unreadable_index(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        model_dir = _make_sharded_model(tmp_path, shards_present=[])
        (model_dir / "snapshots" / "sha1" / "model.safetensors.index.json").write_text("{broken")

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_accepts_a_model_with_only_a_tokenizer_config(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_cached_model(tmp_path / "models" / "hub", "models--a--b", tokenizer="tokenizer_config.json")

        assert [model_id for model_id, _, _ in svc._find_cached_base_models()] == ["a/b"]  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_skips_a_model_with_a_blob_still_downloading(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        model_dir = _make_cached_model(tmp_path / "models" / "hub", "models--a--b")
        (model_dir / "blobs" / "oid9.incomplete").write_bytes(b"x")

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_checks_the_shards_of_a_pytorch_bin_index(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_sharded_model(
            tmp_path, shards_present=["s1.bin"], weight_map={"w1": "s1.bin", "w2": "s2.bin"}, index_name="pytorch_model.bin.index.json"
        )

        assert svc._find_cached_base_models() == []  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_accepts_single_file_weights_next_to_an_index_of_another_format(
    svc: FinetuneService, tmp_path: Path
) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        model_dir = _make_cached_model(tmp_path / "models" / "hub", "models--a--b")
        index = {"weight_map": {"w1": "pytorch_model-00001-of-00002.bin"}}
        (model_dir / "snapshots" / "sha1" / "pytorch_model.bin.index.json").write_text(json.dumps(index))

        assert [model_id for model_id, _, _ in svc._find_cached_base_models()] == ["a/b"]  # pyright: ignore[reportPrivateUsage]


def test_find_cached_base_models_accepts_a_complete_pytorch_bin_index(svc: FinetuneService, tmp_path: Path) -> None:
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        _make_sharded_model(
            tmp_path,
            shards_present=["s1.bin", "s2.bin"],
            weight_map={"w1": "s1.bin", "w2": "s2.bin"},
            index_name="pytorch_model.bin.index.json",
        )

        assert [model_id for model_id, _, _ in svc._find_cached_base_models()] == ["a/b"]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_does_not_adopt_cached_models_when_instance_is_not_pending(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    """A restart, an update or a new instance must not pick up what other instances installed or what was uninstalled."""
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)
    _make_cached_model(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B")
    svc.instances_info["default"] = Instance(None, None, {}, InstanceConfig())

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    installed = await promise.wait()

    assert installed.models == {}
    assert svc.models["default"] == {}
    assert svc.instances_info["default"].config.custom is None


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_instance_adopts_cached_models_only_once(
    mock_get_working_dir: MagicMock, svc: FinetuneService, deps: dict[str, Any], tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    _mock_install_deps(deps)
    hub = tmp_path / "models" / "hub"
    _make_cached_model(hub, "models--Qwen--Qwen2.5-7B")
    svc.instances_info["default"] = Instance(None, None, {}, InstanceConfig())
    svc._base_models_to_adopt = {"default"}  # pyright: ignore[reportPrivateUsage]
    await (await svc._install_instance("default", InstallServiceIn(spec={}))).wait()  # pyright: ignore[reportPrivateUsage]
    _make_cached_model(hub, "models--other--model")

    installed = await (await svc._install_instance("default", InstallServiceIn(spec={}))).wait()  # pyright: ignore[reportPrivateUsage]

    assert installed.models == {}
    assert set(svc.models["default"]) == {"Qwen/Qwen2.5-7B"}
    assert svc._base_models_to_adopt == set()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_load_service_marks_every_instance_of_a_config_from_before_infra_downloaded_models(svc: FinetuneService) -> None:
    raw_config = {"instances": {"default": {"options": {"spec": {}}}, "second": {"options": {"spec": {}}}}}

    with patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()):
        await svc.load_service(raw_config)

    assert svc._base_models_to_adopt == {"default", "second"}  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_load_service_does_not_mark_instances_without_options_of_a_config_from_before_infra_downloaded_models(
    svc: FinetuneService,
) -> None:
    """An instance with no options isn't loaded, so it would stay marked and adopt the whole cache on a later fresh install."""
    raw_config = {"instances": {"default": {}, "second": {"options": {"spec": {}}}, "third": {"options": None}}}

    with patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()):
        await svc.load_service(raw_config)

    assert svc._base_models_to_adopt == {"second"}  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_load_service_keeps_the_persisted_instances_to_adopt(svc: FinetuneService) -> None:
    raw_config = {"instances": {"default": {"options": {"spec": {}}}, "second": {"options": {"spec": {}}}}, "base_models_to_adopt": []}

    with patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()):
        await svc.load_service(raw_config)

    assert svc._base_models_to_adopt == set()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_load_service_saves_once_instances_adopted_their_models(svc: FinetuneService) -> None:
    raw_config = {"instances": {"default": {"options": {"spec": {}}}}}

    async def adopt(_config: Any) -> None:
        svc._base_models_to_adopt.discard("default")  # pyright: ignore[reportPrivateUsage]

    with (
        patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock(side_effect=adopt)),
        patch.object(FinetuneService, "_save", new=AsyncMock()) as save,
    ):
        await svc.load_service(raw_config)

    assert save.await_count == 1


@pytest.mark.asyncio
async def test_load_service_warns_instead_of_failing_when_saving_the_adopted_models_fails(
    svc: FinetuneService, deps: dict[str, Any]
) -> None:
    raw_config = {"instances": {"default": {"options": {"spec": {}}}}}

    async def adopt(_config: Any) -> None:
        svc._base_models_to_adopt.discard("default")  # pyright: ignore[reportPrivateUsage]

    with (
        patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock(side_effect=adopt)),
        patch.object(FinetuneService, "_save", new=AsyncMock(side_effect=OSError("disk full"))),
    ):
        await svc.load_service(raw_config)

    warning = deps["service_provider"].add_warning.await_args
    assert warning.kwargs["instance"] == "default"
    assert "disk full" in warning.args[1]


@pytest.mark.asyncio
async def test_load_service_survives_a_failure_to_record_the_unsaved_adoption_warning(svc: FinetuneService, deps: dict[str, Any]) -> None:
    deps["service_provider"].add_warning = AsyncMock(side_effect=RuntimeError("db down"))

    async def adopt(_config: Any) -> None:
        svc._base_models_to_adopt.discard("default")  # pyright: ignore[reportPrivateUsage]

    with (
        patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock(side_effect=adopt)),
        patch.object(FinetuneService, "_save", new=AsyncMock(side_effect=OSError("disk full"))),
    ):
        await svc.load_service({"instances": {"default": {"options": {"spec": {}}}}})

    assert deps["service_provider"].add_warning.await_count == 1


@pytest.mark.asyncio
async def test_load_service_does_not_save_when_nothing_was_adopted(svc: FinetuneService) -> None:
    with (
        patch("server.services.base2_service.Base2Service.load_service", new=AsyncMock()),
        patch.object(FinetuneService, "_save", new=AsyncMock()) as save,
    ):
        await svc.load_service({"instances": {"default": {"options": {"spec": {}}}}, "base_models_to_adopt": ["default"]})

    assert save.await_count == 0


def test_service_config_persists_the_instances_still_to_adopt(svc: FinetuneService) -> None:
    svc._base_models_to_adopt = {"second", "default"}  # pyright: ignore[reportPrivateUsage]

    dumped = svc.service_config({}).model_dump()

    assert dumped["base_models_to_adopt"] == ["default", "second"]


@pytest.mark.asyncio
async def test_uninstall_instance_with_purge_forgets_it_has_models_to_adopt(svc: FinetuneService, deps: dict[str, Any]) -> None:
    svc.instances_info["second"] = Instance(None, None, {}, InstanceConfig())
    svc._base_models_to_adopt = {"second"}  # pyright: ignore[reportPrivateUsage]
    deps["docker_service"].remove_image = AsyncMock()

    with patch.object(FinetuneService, "_clear_working_dir", new=AsyncMock()):
        await svc._uninstall_instance("second", UninstallServiceIn(purge=True))  # pyright: ignore[reportPrivateUsage]

    assert svc._base_models_to_adopt == set()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_model_skips_the_hub_for_a_complete_downloaded_model(
    mock_get_working_dir: MagicMock, svc: FinetuneService, tmp_path: Path
) -> None:
    """Reloading an installed model on start must work while the Hub is unreachable."""
    mock_get_working_dir.return_value = tmp_path
    model_dir = _make_cached_model(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B")
    _add_base_model(svc)
    installed = _make_installed_info()
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())
    svc.models_downloaded["Qwen/Qwen2.5-7B"] = DownloadedInfo(model_path=str(model_dir))
    download = AsyncMock()

    with patch.object(FinetuneService, "_download_model_or_set_progress", download):
        await (await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())).wait()  # pyright: ignore[reportPrivateUsage]

    assert download.call_count == 0
    assert "Qwen/Qwen2.5-7B" in installed.models


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_model_downloads_a_downloaded_model_whose_files_are_incomplete(
    mock_get_working_dir: MagicMock, svc: FinetuneService, tmp_path: Path
) -> None:
    mock_get_working_dir.return_value = tmp_path
    model_dir = _make_cached_model(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B", weights=None)
    _add_base_model(svc)
    svc.instances_info["default"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    svc.models_downloaded["Qwen/Qwen2.5-7B"] = DownloadedInfo(model_path=str(model_dir))
    download = _download_laying_out(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B")

    with patch.object(FinetuneService, "_download_model_or_set_progress", download):
        await (await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())).wait()  # pyright: ignore[reportPrivateUsage]

    assert download.call_count == 1


@pytest.mark.asyncio
@patch.object(FinetuneService, "_get_working_dir")
async def test_install_model_fails_when_the_downloaded_model_is_not_loadable(
    mock_get_working_dir: MagicMock, svc: FinetuneService, tmp_path: Path
) -> None:
    """A model every start would find incomplete (and download again) fails its install instead."""
    mock_get_working_dir.return_value = tmp_path
    _add_base_model(svc)
    installed = _make_installed_info()
    svc.instances_info["default"] = Instance(installed, None, {}, InstanceConfig())
    download = _download_laying_out(tmp_path / "models" / "hub", "models--Qwen--Qwen2.5-7B", weights="consolidated.safetensors")

    with patch.object(FinetuneService, "_download_model_or_set_progress", download), pytest.raises(HTTPException) as exc:
        await (await svc._install_model("default", "Qwen/Qwen2.5-7B", InstallModelIn())).wait()  # pyright: ignore[reportPrivateUsage]

    assert exc.value.status_code == 400
    assert "config.json" in exc.value.detail
    assert "Qwen/Qwen2.5-7B" not in installed.models
    assert "Qwen/Qwen2.5-7B" not in svc.models_downloaded
    assert ("default", "Qwen/Qwen2.5-7B") not in svc._installing  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def lifecycle(deps: dict[str, Any], tmp_path: Path) -> Any:
    """Mocks for running the real install/update/uninstall/load flows; registration returns the id it was given."""
    _mock_install_deps(deps)
    deps["docker_service"].uninstall_docker = AsyncMock()
    deps["endpoint_registry"].register_custom_endpoint_as_proxy.side_effect = lambda **kwargs: kwargs["registration_options"].id  # pyright: ignore[reportUnknownLambdaType, reportUnknownMemberType]
    provider = deps["service_provider"]
    provider.save_service_config = AsyncMock()
    provider.add_warning = AsyncMock()
    provider.dismiss_warnings_matching = AsyncMock()
    provider.dismiss_warnings_matching_any = AsyncMock()
    provider.dismiss_warnings_for_instance = AsyncMock()
    with patch.object(FinetuneService, "_get_working_dir", return_value=tmp_path):
        yield


def _registered_ids(deps: dict[str, Any]) -> list[str]:
    calls = deps["endpoint_registry"].register_custom_endpoint_as_proxy.call_args_list
    return [c.kwargs["registration_options"].id for c in calls]


def _persisted_instance(registration_id: str | None) -> dict[str, Any]:
    return {
        "options": {"stream": False, "ignore_warnings": False, "spec": {"prefix": "deepfellow-finetune"}},
        "models": [],
        "custom": None,
        "container_name": "df-finetune",
        "registration_id": registration_id,
    }


def _installed_registration_id(svc: FinetuneService, instance: str = "default") -> str:
    installed = svc.instances_info[instance].installed
    assert installed is not None
    return installed.registration_id


@pytest.mark.asyncio
async def test_install_instance_registers_under_pinned_id(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    svc._pinned_registration_ids["default"] = "stable-id"  # pyright: ignore[reportPrivateUsage]

    promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
    result = await promise.wait()

    assert _registered_ids(deps) == ["stable-id"]
    assert result.registration_id == "stable-id"


@pytest.mark.asyncio
async def test_install_instance_without_pin_registers_under_new_id(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    for _ in range(2):
        promise = await svc._install_instance("default", InstallServiceIn(spec={}))  # pyright: ignore[reportPrivateUsage]
        await promise.wait()

    first, second = _registered_ids(deps)
    assert uuid.UUID(first) != uuid.UUID(second)


@pytest.mark.asyncio
async def test_install_instance_with_persisted_id_reuses_it(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    config = InstanceConfig.model_validate(_persisted_instance("stable-id"))
    assert config.options is not None

    promise = await svc.install_instance("default", config.options, config, save=False)
    await promise.wait()

    assert _registered_ids(deps) == ["stable-id"]
    assert _installed_registration_id(svc) == "stable-id"


@pytest.mark.asyncio
async def test_install_instance_without_persisted_id_gets_new_id(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    config = InstanceConfig.model_validate(_persisted_instance(None))
    assert config.options is not None

    promise = await svc.install_instance("default", config.options, config, save=False)
    await promise.wait()

    assert uuid.UUID(_installed_registration_id(svc))


@pytest.mark.asyncio
async def test_user_install_drops_earlier_pin(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    svc._pinned_registration_ids["default"] = "stale-id"  # pyright: ignore[reportPrivateUsage]

    promise = await svc.install_instance("default", InstallServiceIn(spec={}))
    await promise.wait()

    assert _installed_registration_id(svc) != "stale-id"
    assert "default" not in svc._pinned_registration_ids  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_install_instance_failure_drops_pin_from_config(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    svc.instances_info["other"] = Instance(_make_installed_info(), None, {}, InstanceConfig())
    config = InstanceConfig.model_validate(_persisted_instance("stable-id"))
    assert config.options is not None

    with pytest.raises(HTTPException):
        await svc.install_instance("default", config.options, config)

    assert "default" not in svc._pinned_registration_ids  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_install_instance_on_installed_instance_keeps_pin(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    svc.instances_info["default"].installed = _make_installed_info()
    svc._pinned_registration_ids["default"] = "stable-id"  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(HTTPException) as exc:
        await svc.install_instance("default", InstallServiceIn(spec={}))

    assert exc.value.status_code == 400
    assert svc._pinned_registration_ids["default"] == "stable-id"  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_update_instance_keeps_registration_id_despite_concurrent_install(
    svc: FinetuneService, deps: dict[str, Any], lifecycle: None
) -> None:
    promise = await svc.install_instance("default", InstallServiceIn(spec={}))
    await promise.wait()
    original = _installed_registration_id(svc)
    rejections: list[int] = []

    async def _concurrent_install(*_: Any, **__: Any) -> None:
        try:
            await svc.install_instance("default", InstallServiceIn(spec={}))
        except HTTPException as e:
            rejections.append(e.status_code)

    deps["docker_service"].uninstall_docker.side_effect = _concurrent_install

    promise = await svc.update_instance("default", InstallServiceIn(spec={"hardware": False}))
    await promise.wait()

    assert rejections == [400]
    assert _registered_ids(deps) == [original, original]
    assert _installed_registration_id(svc) == original


@pytest.mark.asyncio
async def test_rollback_after_failed_update_keeps_registration_id_despite_concurrent_install(
    svc: FinetuneService, deps: dict[str, Any], lifecycle: None
) -> None:
    promise = await svc.install_instance("default", InstallServiceIn(spec={}))
    await promise.wait()
    original = _installed_registration_id(svc)
    rejections: list[int] = []

    async def _install_and_run_docker(*_: Any, **__: Any) -> tuple[int, bool, bool]:
        if rejections:
            return (20000, True, False)
        try:
            await svc.install_instance("default", InstallServiceIn(spec={}))
        except HTTPException as e:
            rejections.append(e.status_code)
        raise RuntimeError("container failed")

    deps["docker_service"].install_and_run_docker.side_effect = _install_and_run_docker

    promise = await svc.update_instance("default", InstallServiceIn(spec={"hardware": False}))
    with pytest.raises(RuntimeError):
        await promise.wait()

    assert rejections == [400]
    assert _registered_ids(deps) == [original, original]
    assert _installed_registration_id(svc) == original


@pytest.mark.asyncio
async def test_update_instance_keeps_registration_id(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    promise = await svc.install_instance("default", InstallServiceIn(spec={}))
    await promise.wait()
    original = _installed_registration_id(svc)

    promise = await svc.update_instance("default", InstallServiceIn(spec={"hardware": False}))
    await promise.wait()

    assert _registered_ids(deps) == [original, original]
    assert _installed_registration_id(svc) == original


@pytest.mark.asyncio
async def test_rollback_after_failed_update_keeps_registration_id(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    promise = await svc.install_instance("default", InstallServiceIn(spec={}))
    await promise.wait()
    original = _installed_registration_id(svc)
    deps["docker_service"].install_and_run_docker.side_effect = [RuntimeError("container failed"), (20000, True, False)]

    promise = await svc.update_instance("default", InstallServiceIn(spec={"hardware": False}))
    with pytest.raises(RuntimeError):
        await promise.wait()

    assert _installed_registration_id(svc) == original
    assert _registered_ids(deps) == [original, original]


@pytest.mark.asyncio
async def test_uninstall_then_install_gets_new_registration_id(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    promise = await svc.install_instance("default", InstallServiceIn(spec={}))
    await promise.wait()
    original = _installed_registration_id(svc)

    await svc.uninstall_instance("default", UninstallServiceIn(purge=False))
    promise = await svc.install_instance("default", InstallServiceIn(spec={}))
    await promise.wait()

    assert _installed_registration_id(svc) != original


@pytest.mark.asyncio
async def test_load_service_reuses_persisted_registration_id(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    await svc.load_service({"instances": {"default": _persisted_instance("stable-id")}, "base_models_to_adopt": []})

    assert _registered_ids(deps) == ["stable-id"]
    assert _installed_registration_id(svc) == "stable-id"
    deps["service_provider"].save_service_config.assert_not_called()


@pytest.mark.asyncio
async def test_load_service_backfills_registration_id_for_legacy_config(
    svc: FinetuneService, deps: dict[str, Any], lifecycle: None
) -> None:
    await svc.load_service({"instances": {"default": _persisted_instance(None)}, "base_models_to_adopt": []})

    registration_id = _installed_registration_id(svc)
    deps["service_provider"].save_service_config.assert_awaited_once()
    saved = deps["service_provider"].save_service_config.await_args.args[1]
    assert saved["instances"]["default"]["registration_id"] == registration_id


@pytest.mark.asyncio
async def test_load_service_warns_when_registration_id_backfill_fails(svc: FinetuneService, deps: dict[str, Any], lifecycle: None) -> None:
    deps["service_provider"].save_service_config.side_effect = OSError("disk full")

    await svc.load_service({"instances": {"default": _persisted_instance(None)}, "base_models_to_adopt": []})

    assert svc.instances_info["default"].installed is not None
    warning = deps["service_provider"].add_warning.await_args
    assert warning.kwargs["instance"] == "default"
    assert "X-DF-Route" in warning.args[1]
    assert "disk full" in warning.args[1]


@pytest.mark.asyncio
async def test_isolating_finetune_is_accepted_because_infra_downloads_its_models(svc: FinetuneService, deps: dict[str, Any]) -> None:
    deps["docker_service"].get_isolation_warnings = AsyncMock(return_value=[])

    await svc._verify_container_isolation(False, False)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_finetune_with_internet_access_is_not_warned_about_the_internet(svc: FinetuneService, deps: dict[str, Any]) -> None:
    deps["docker_service"].get_isolation_warnings = AsyncMock(return_value=["old docker"])

    await svc._verify_container_isolation(True, False)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_update_instance_rejects_isolation_before_uninstalling(svc: FinetuneService, deps: dict[str, Any]) -> None:
    """The isolation warning must come while the container still runs, not after the update has torn it down."""
    deps["docker_service"].get_isolation_warnings = AsyncMock(return_value=["old docker"])
    installed = _make_installed_info()
    svc.instances_info["default"].installed = installed

    with (
        patch.object(svc, "_uninstall_instance", new_callable=AsyncMock) as mock_uninstall_instance,  # pyright: ignore[reportPrivateUsage]
        pytest.raises(HTTPException) as exc_info,
    ):
        await svc.update_instance("default", InstallServiceIn(spec={"container_internet_access": False}))

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {"warnings": ["old docker"]}
    assert mock_uninstall_instance.call_count == 0
    assert svc.instances_info["default"].installed is installed
