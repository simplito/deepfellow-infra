# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import asyncio
import re
import subprocess
from collections.abc import Generator
from contextlib import ExitStack
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from server.config import ConfigError
from server.lifecycle import _reconnect_isolated_network, check_subnet, lifespan  # pyright: ignore[reportPrivateUsage]
from server.lifecycle import logger as lifecycle_logger
from server.utils.exceptions import AppStartError
from server.utils.sentry import SentryManager


@pytest.fixture(name="subnet")
def subnet_fixture() -> str:
    return "subnet"


def test_check_subnet_invalid_name() -> None:
    subnet = ";@#$%^"

    with pytest.raises(AppStartError, match="Invalid subnet name"):
        check_subnet(subnet)


@patch("server.lifecycle.subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 0))
def test_check_subnet_subprocess_timeout(mock_subprocess_run: Mock, subnet: str) -> None:
    with pytest.raises(
        subprocess.CalledProcessError,
        match=re.escape("Command '['docker', 'network', 'inspect', 'subnet']' returned non-zero exit status 124."),
    ):
        check_subnet(subnet)


@patch("server.lifecycle.subprocess.run")
def test_check_subnet_subprocess_other_error(mock_subprocess_run: Mock, subnet: str) -> None:
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(999, ["docker", "network", "inspect", subnet], "output", "error msg")

    with pytest.raises(
        subprocess.CalledProcessError,
        match=re.escape("Command '['docker', 'network', 'inspect', 'subnet']' returned non-zero exit status 999."),
    ):
        check_subnet(subnet)


@patch("server.lifecycle.subprocess.run")
def test_check_subnet_subprocess_success(mock_subprocess_run: Mock, subnet: str) -> None:
    result = check_subnet(subnet)

    assert result is None
    assert mock_subprocess_run.call_count == 1
    assert mock_subprocess_run.call_args == mock.call(["docker", "network", "inspect", subnet], capture_output=True, check=True, timeout=10)


@patch("server.lifecycle.subprocess.run")
def test_check_subnet_network_not_found(mock_subprocess_run: Mock, subnet: str) -> None:
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(1, ["docker", "network", "inspect", subnet])

    with pytest.raises(AppStartError, match="does not exist"):
        check_subnet(subnet)


SERVICE_CLASSES = [
    "ClaudeService",
    "CustomService",
    "GoogleAIService",
    "LLamacppService",
    "McpService",
    "OllamaExternalService",
    "OllamaService",
    "OpenAIService",
    "RerankService",
    "SpeachesAIService",
    "StableDiffusionService",
    "VllmService",
]

_BASE_PATCHES = [
    "server.lifecycle.load_config",
    "server.lifecycle.load_dynamic_config",
    "server.lifecycle.OtlpLoggingManager",
    "server.lifecycle.Hardware",
    "server.lifecycle.MetricsRegistry",
    "server.lifecycle.TaskManager",
    "server.lifecycle.ServiceProvider",
    "server.lifecycle.ParentInfra",
    "server.lifecycle.ParentInfraGroup",
    "server.lifecycle.ServicesManager",
    "server.lifecycle.ModelTester",
    "server.lifecycle.EndpointRegistry",
    "server.lifecycle.InfraWebsocketServer",
    "server.lifecycle.MetricsService",
    "server.lifecycle.ApplicationContext",
    "server.lifecycle.PortService",
    "server.lifecycle.create_docker_service",
    "server.lifecycle.ModelDownloader",
    "server.lifecycle.sentry",
    *[f"server.lifecycle.{cls}" for cls in SERVICE_CLASSES],
]


def _make_config(*, docker_subnet: str = "", stop_on_shutdown: bool = False, otel_logging_enabled: bool = False) -> MagicMock:
    cfg = MagicMock()
    cfg.docker_subnet = docker_subnet
    cfg.otel_logging_enabled = otel_logging_enabled
    cfg.is_stop_containers_on_shutdown_enabled.return_value = stop_on_shutdown
    return cfg


def _fake_add_task_safe(coro: Any, *_args: Any) -> "asyncio.Future[Any]":
    """Stand in for `TaskManager.add_task_safe`: close the coroutine instead of leaving it never awaited."""
    if asyncio.iscoroutine(coro):
        coro.close()
    return asyncio.get_running_loop().create_future()


def _apply_base_patches(active_patches: dict[str, Mock], *, config: MagicMock | None = None) -> MagicMock:
    cfg = config or _make_config()
    active_patches["server.lifecycle.load_config"].return_value = cfg

    hw = active_patches["server.lifecycle.Hardware"].return_value
    hw.init_async = AsyncMock()

    docker = active_patches["server.lifecycle.create_docker_service"]
    docker.return_value = AsyncMock()
    docker.side_effect = None

    ctx = active_patches["server.lifecycle.ApplicationContext"].return_value
    ctx.load_services = AsyncMock()

    task_mgr = active_patches["server.lifecycle.TaskManager"].return_value
    task_mgr.add_task_safe = MagicMock(side_effect=_fake_add_task_safe)

    parent = active_patches["server.lifecycle.ParentInfra"].return_value
    parent.run = MagicMock(return_value=MagicMock())

    svc_mgr = active_patches["server.lifecycle.ServicesManager"].return_value
    svc_mgr.stop_all_services = AsyncMock()
    svc_mgr.drain_warning_tasks = AsyncMock()
    svc_mgr.cancel_pending_installs = AsyncMock()
    svc_mgr.resolve_platform_compatibility = AsyncMock()

    otlp_logging = active_patches["server.lifecycle.OtlpLoggingManager"].return_value
    otlp_logging.close = AsyncMock()

    sentry = active_patches["server.lifecycle.sentry"]
    sentry.reconfigure = AsyncMock()
    sentry.shutdown = AsyncMock()

    return cfg


@pytest.fixture
def app() -> FastAPI:
    return FastAPI()


@pytest.fixture
def base_mocks() -> Generator[dict[str, Mock]]:
    with ExitStack() as stack:
        mocks = {t: stack.enter_context(patch(t)) for t in _BASE_PATCHES}
        mocks["logger.exception"] = stack.enter_context(patch.object(lifecycle_logger, "exception"))
        yield mocks
        # A guarded shutdown step swallows its error, so make a silently failing step fail the test.
        assert mocks["logger.exception"].call_count == 0


@pytest.mark.asyncio
async def test_lifespan_calls_setup_otlp_logging_when_enabled(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _make_config(otel_logging_enabled=True)
    _apply_base_patches(base_mocks, config=cfg)

    async with lifespan(app):
        pass

    otlp_logging = base_mocks["server.lifecycle.OtlpLoggingManager"].return_value
    assert otlp_logging.setup.call_count == 1
    assert otlp_logging.setup.call_args == call(cfg)
    assert app.state.otlp_logging is otlp_logging


@pytest.mark.asyncio
async def test_lifespan_skips_setup_otlp_logging_when_disabled(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _make_config(otel_logging_enabled=False)
    _apply_base_patches(base_mocks, config=cfg)

    async with lifespan(app):
        pass

    otlp_logging = base_mocks["server.lifecycle.OtlpLoggingManager"].return_value
    assert otlp_logging.setup.call_count == 0


@pytest.mark.asyncio
async def test_lifespan_shuts_down_tracer_on_exit(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _make_config()
    _apply_base_patches(base_mocks, config=cfg)

    with patch("server.lifecycle.tracer") as mock_tracer:
        mock_tracer.close = AsyncMock()
        async with lifespan(app):
            pass

        assert mock_tracer.close.call_count == 1


@pytest.mark.asyncio
async def test_lifespan_tears_down_otlp_logging_on_exit(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _make_config(otel_logging_enabled=True)
    _apply_base_patches(base_mocks, config=cfg)

    async with lifespan(app):
        pass

    otlp_logging = base_mocks["server.lifecycle.OtlpLoggingManager"].return_value
    assert otlp_logging.close.call_count == 1


@pytest.mark.asyncio
async def test_lifespan_shutdown_continues_after_a_step_fails(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _make_config()
    _apply_base_patches(base_mocks, config=cfg)
    otlp_logging = base_mocks["server.lifecycle.OtlpLoggingManager"].return_value
    otlp_logging.close = AsyncMock(side_effect=RuntimeError("boom"))
    sentry = base_mocks["server.lifecycle.sentry"]

    with patch("server.lifecycle.tracer") as mock_tracer:
        mock_tracer.close = AsyncMock()
        async with lifespan(app):
            pass

        assert mock_tracer.close.call_count == 1
    assert otlp_logging.close.call_count == 1
    assert sentry.shutdown.call_count == 1
    log_exception = base_mocks["logger.exception"]
    assert log_exception.call_args_list == [call("Shutdown step '%s' failed, continuing", "OTLP logging")]
    log_exception.reset_mock()


@pytest.mark.asyncio
async def test_lifespan_calls_check_subnet_when_set(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _make_config(docker_subnet="my-net")
    _apply_base_patches(base_mocks, config=cfg)

    with patch("server.lifecycle.check_subnet") as mock_check_subnet:
        async with lifespan(app):
            pass

        assert mock_check_subnet.call_count == 1
        assert mock_check_subnet.call_args == call("my-net")


@pytest.mark.asyncio
async def test_lifespan_skips_check_subnet_when_empty(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    _apply_base_patches(base_mocks)

    with patch("server.lifecycle.check_subnet") as mock_check_subnet:
        async with lifespan(app):
            pass

        assert mock_check_subnet.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised_exception",
    [
        ConfigError("bad config"),
        RuntimeError("unexpected"),
    ],
    ids=["config_error", "generic_exception"],
)
async def test_lifespan_exit_on_exceptions(app: FastAPI, base_mocks: dict[str, Mock], raised_exception: Exception) -> None:
    base_mocks["server.lifecycle.load_config"].side_effect = raised_exception

    with patch("server.lifecycle.os._exit", side_effect=SystemExit(1)) as mock_exit:
        with pytest.raises(SystemExit):
            async with lifespan(app):
                pass

        assert mock_exit.call_count == 1
        assert mock_exit.call_args[0][0] == 1


@pytest.mark.asyncio
async def test_lifespan_reports_config_json_error_instead_of_env_hint(
    app: FastAPI, base_mocks: dict[str, Mock], caplog: pytest.LogCaptureFixture
) -> None:
    _apply_base_patches(base_mocks)
    base_mocks["server.lifecycle.load_dynamic_config"].side_effect = ConfigError("config.json is not valid JSON: boom")

    with (
        patch("server.lifecycle.os._exit", side_effect=SystemExit(1)),
        caplog.at_level("ERROR", logger="uvicorn"),
        pytest.raises(SystemExit),
    ):
        async with lifespan(app):
            pass

    assert "config.json is not valid JSON: boom" in caplog.text
    assert "Have you created the .env file" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_on_shutdown", "expected_call_count"),
    [
        (True, 1),
        (False, 0),
    ],
)
async def test_lifespan_shutdown_behavior(
    app: FastAPI, base_mocks: dict[str, Mock], stop_on_shutdown: bool, expected_call_count: int
) -> None:
    cfg = _make_config(stop_on_shutdown=stop_on_shutdown)
    _apply_base_patches(base_mocks, config=cfg)
    svc_mgr = base_mocks["server.lifecycle.ServicesManager"].return_value

    async with lifespan(app):
        pass

    assert svc_mgr.stop_all_services.call_count == expected_call_count


@pytest.mark.asyncio
async def test_lifespan_sets_up_sentry_with_loaded_config(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _apply_base_patches(base_mocks)

    async with lifespan(app):
        pass

    mock_sentry = base_mocks["server.lifecycle.sentry"]
    assert mock_sentry.reconfigure.call_count == 1
    assert mock_sentry.reconfigure.call_args == call(cfg)


@pytest.mark.asyncio
async def test_lifespan_registers_service_secrets_with_sentry(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    _apply_base_patches(base_mocks)

    async with lifespan(app):
        pass

    svc_mgr = base_mocks["server.lifecycle.ServicesManager"].return_value
    mock_sentry = base_mocks["server.lifecycle.sentry"]
    assert mock_sentry.register_secret_source.call_args_list == [call(svc_mgr.secret_values)]


@pytest.mark.asyncio
@patch("server.lifecycle.logger")
async def test_lifespan_starts_when_sentry_setup_fails(mock_logger: MagicMock, app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    _apply_base_patches(base_mocks)
    base_mocks["server.lifecycle.sentry"].reconfigure.side_effect = RuntimeError("sentry down")

    with patch("server.lifecycle.os._exit") as mock_exit:
        async with lifespan(app):
            pass

    assert mock_exit.call_count == 0
    assert mock_logger.warning.call_count == 1
    assert mock_logger.warning.call_args == call("Sentry error tracking could not be set up and is off", exc_info=True)


@pytest.mark.asyncio
@patch("server.utils.sentry.sentry_sdk.init")
async def test_lifespan_starts_with_malformed_sentry_dsn(mock_init: MagicMock, app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    cfg = _make_config()
    cfg.sentry_enabled = True
    cfg.sentry_dsn = SecretStr("not-a-dsn")
    _apply_base_patches(base_mocks, config=cfg)
    manager = SentryManager()

    with patch("server.lifecycle.sentry", manager), patch("server.lifecycle.os._exit") as mock_exit:
        async with lifespan(app):
            is_active = manager.is_active

    assert mock_exit.call_count == 0
    assert mock_init.call_count == 0
    assert is_active is False


@pytest.mark.asyncio
async def test_lifespan_shuts_down_sentry_on_exit(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    _apply_base_patches(base_mocks)

    async with lifespan(app):
        pass

    assert base_mocks["server.lifecycle.sentry"].shutdown.call_count == 1


@pytest.mark.asyncio
async def test_lifespan_shutdown_cancels_loading_before_stopping_services(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    _apply_base_patches(base_mocks, config=_make_config(stop_on_shutdown=True))
    svc_mgr = base_mocks["server.lifecycle.ServicesManager"].return_value
    task_mgr = base_mocks["server.lifecycle.TaskManager"].return_value
    order: list[str] = []
    svc_mgr.cancel_pending_installs.side_effect = lambda: order.append("cancel installs")
    svc_mgr.stop_all_services.side_effect = lambda: order.append("stop services")
    tasks: list[asyncio.Future[None]] = []

    def add_task_safe(coro: Any, *_args: Any) -> asyncio.Future[None]:
        if asyncio.iscoroutine(coro):
            coro.close()
        tasks.append(asyncio.get_running_loop().create_future())
        return tasks[-1]

    task_mgr.add_task_safe.side_effect = add_task_safe

    async with lifespan(app):
        pass

    assert order == ["cancel installs", "stop services"]
    assert tasks[0].cancelled()


@pytest.mark.asyncio
async def test_lifespan_reattaches_infra_to_the_isolated_network(app: FastAPI, base_mocks: dict[str, Mock]) -> None:
    _apply_base_patches(base_mocks)
    docker_service = base_mocks["server.lifecycle.create_docker_service"].return_value

    async with lifespan(app):
        pass

    assert docker_service.reconnect_to_isolated_network.await_count == 1


@pytest.mark.asyncio
async def test_reconnect_isolated_network_failure_does_not_block_startup() -> None:
    docker_service = Mock()
    docker_service.reconnect_to_isolated_network = AsyncMock(side_effect=RuntimeError("docker down"))

    with patch("server.lifecycle.logger") as mock_logger:
        await _reconnect_isolated_network(docker_service)

    assert "re-attached" in mock_logger.warning.call_args.args[0]
