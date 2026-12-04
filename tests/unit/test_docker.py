# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import asyncio
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
import yaml
from aiodocker import DockerError
from fastapi import HTTPException

import server.docker as docker_mod
from server.docker import (
    ContainerStatus,
    DockerImageNameInfo,
    DockerNotInstalledError,
    DockerOptions,
    DockerPath,
    DockerService,
    _container_attached_to_network,  # type: ignore[reportPrivateUsage]
    _container_command_matches,  # type: ignore[reportPrivateUsage]
    _container_env_matches,  # type: ignore[reportPrivateUsage]
    _container_gpu_matches,  # type: ignore[reportPrivateUsage]
    _container_restart_policy_matches,  # type: ignore[reportPrivateUsage]
    _container_shm_size_matches,  # type: ignore[reportPrivateUsage]
    _container_user_matches,  # type: ignore[reportPrivateUsage]
    _container_volumes_match,  # type: ignore[reportPrivateUsage]
    _diagnose_gpu_error,  # type: ignore[reportPrivateUsage]
    _extract_error_excerpt,  # type: ignore[reportPrivateUsage]
    _extract_published_host_port,  # type: ignore[reportPrivateUsage]
    _is_container_name_conflict,  # type: ignore[reportPrivateUsage]
    _matches_for_adoption,  # type: ignore[reportPrivateUsage]
    _parse_bind_volume,  # type: ignore[reportPrivateUsage]
    _parse_byte_size,  # type: ignore[reportPrivateUsage]
    _strip_tag_keep_digest,  # type: ignore[reportPrivateUsage]
    create_docker_service,
    get_docker_auths,
    normalize_docker_platform,
)
from server.utils.core import CommandResult, CommandResult2
from server.utils.exceptions import (
    AppError,
    DockerComposeStartError,
    DockerImageAuthorizationError,
    DockerImageDoesNotExistError,
    DockerPlatformMismatchError,
)
from server.utils.hardware import IntelGpuInfo, NvidiaGpuInfo


def make_result(exit_code: int = 0, stdout: str = "", stderr: str = "") -> CommandResult:
    return CommandResult(exit_code=exit_code, stdout=stdout, stderr=stderr)


def make_result2(stdout: str = "", stderr: str = "") -> CommandResult2:
    return CommandResult2(stdout=stdout, stderr=stderr)


def _make_docker_mock(images_mock: MagicMock | None = None) -> tuple[MagicMock, MagicMock]:
    """Return (docker_cm, docker_instance) with async context manager set up."""
    instance = MagicMock()
    if images_mock is not None:
        instance.images = images_mock
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm, instance


_REAL_PLATFORM_MISMATCH = DockerService._platform_mismatch  # type: ignore[reportPrivateUsage]


@pytest.fixture(autouse=True)
def no_platform_mismatch():
    with patch.object(DockerService, "_platform_mismatch", new_callable=AsyncMock, return_value=None):
        yield


@pytest.fixture
def docker_service(tmp_path: Path) -> DockerService:
    config = MagicMock()
    config.compose_prefix = ""
    config.container_name_prefix = ""
    config.container_name_suffix = ""
    config.docker_subnet = ""
    config.get_storage_dir.return_value = tmp_path
    port_service = MagicMock()
    with patch("server.docker.get_docker_auths", return_value={}):
        return DockerService(
            config=config,
            port_service=port_service,
            docker_compose_cmd="docker compose",
            has_gpu_support=True,
            os="linux",
            architecture="amd64",
            is_rootless=False,
            host_platform="linux/amd64",
        )


DEFAULT_ADOPTION_IMAGE_ID = "sha256:" + "a" * 64


def _opts(
    name: str = "mymodel",
    image: str = "ubuntu:latest",
    image_port: int = 8080,
    container_name: str | None = None,
    **kwargs: Any,
) -> DockerOptions:
    return DockerOptions(name=name, container_name=container_name, image=image, image_port=image_port, **kwargs)


@pytest.mark.parametrize(
    ("platform_str", "expectation"),
    [
        ("linux/amd64", "linux/amd64"),
        ("linux/x86_64", "linux/amd64"),
        ("linux/arm64/v8", "linux/arm64/v8"),
        ("linux/arm64", "linux/arm64/v8"),
        ("linux/aarch64/v8", "linux/arm64/v8"),
        ("linux/aarch64", "linux/arm64/v8"),
        ("linux/armhf", "linux/arm/v7"),
        ("linux/armhf/v7", "linux/arm/v7"),
        ("linux/armv7l", "linux/arm/v7"),
        ("linux/armv7", "linux/arm/v7"),
        ("linux/arm", "linux/arm/v7"),
        ("linux/arm/v7", "linux/arm/v7"),
        ("linux/arm/v6", "linux/arm/v6"),
        ("linux/arm/v5", "linux/arm/v5"),
        ("linux/i386", "linux/386"),
        ("linux/386", "linux/386"),
        ("linux/arm64/v9", "linux/arm64/v9"),
        ("linux/fake", "linux/fake"),
        ("linux/fake/v1", "linux/fake/v1"),
    ],
)
def test_normalize_docker_platform(platform_str: str, expectation: str):
    result = normalize_docker_platform(platform_str)

    assert result == expectation


@pytest.mark.parametrize(
    ("full_image", "expected_registry", "expected_namespace", "expected_image_name"),
    [
        # Official Docker Hub image (one part)
        ("python", "docker.io", "library", "python"),
        # Docker Hub image with namespace (two parts)
        ("bitnami/redis", "docker.io", "bitnami", "redis"),
        # Third-party registry (three parts)
        ("ghcr.io/username/image", "ghcr.io", "username", "image"),
        # Registry with a port
        ("localhost:5000/my-app", "localhost:5000", "library", "my-app"),
        # Deeply nested namespace (e.g., AWS ECR or GitLab)
        ("123456789.dkr.ecr.us-east-1.amazonaws.com/org/team/app", "123456789.dkr.ecr.us-east-1.amazonaws.com", "org/team", "app"),
        # Registry with namespace and image
        ("my-reg.internal/dev-team/api-server", "my-reg.internal", "dev-team", "api-server"),
    ],
)
def test_docker_image_name_info_parse(full_image: str, expected_registry: str, expected_namespace: str, expected_image_name: str):
    """Test that various image strings are correctly parsed into components."""
    info = DockerImageNameInfo.parse(full_image)

    assert info.registry == expected_registry
    assert info.namespace == expected_namespace
    assert info.image_name == expected_image_name


@pytest.mark.parametrize(
    ("image", "digest", "expected"),
    [
        # plain name — digest appended with single @
        ("ubuntu", "sha256:abc", "ubuntu@sha256:abc"),
        # tagged image — digest appended after tag
        ("ubuntu:22.04", "sha256:abc", "ubuntu:22.04@sha256:abc"),
        # already-digested image — old digest replaced, no double @@
        (
            "ghcr.io/org/img@sha256:oldhash",
            "sha256:newhash",
            "ghcr.io/org/img@sha256:newhash",
        ),
        # no digest — image unchanged
        ("ubuntu", None, "ubuntu"),
    ],
)
def test_replace_image_digest(image: str, digest: str | None, expected: str):
    svc: DockerService = object.__new__(DockerService)
    result = svc.replace_image_digest(image, digest)
    assert result == expected
    if digest:
        assert "@@" not in result


def test_docker_image_name_info_is_frozen():
    """Verify that the dataclass is indeed frozen (immutable)."""
    info = DockerImageNameInfo.parse("alpine")

    with pytest.raises(Exception):  # dataclasses.FrozenInstanceError  # noqa: B017, PT011
        info.image_name = "ubuntu"  # type: ignore


def test_get_docker_auths_missing_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    assert get_docker_auths() == {}


def test_get_docker_auths_valid_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    docker_dir = tmp_path / ".docker"
    docker_dir.mkdir()
    config = {"auths": {"registry.example.com": {"auth": "token123"}}}
    (docker_dir / "config.json").write_text(json.dumps(config))

    result = get_docker_auths()

    assert result == {"registry.example.com": "token123"}


def test_get_docker_auths_filters_missing_auth_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    docker_dir = tmp_path / ".docker"
    docker_dir.mkdir()
    config = {"auths": {"registry.example.com": {}}}
    (docker_dir / "config.json").write_text(json.dumps(config))

    result = get_docker_auths()

    assert result == {}


def test_get_docker_auths_malformed_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    docker_dir = tmp_path / ".docker"
    docker_dir.mkdir()
    (docker_dir / "config.json").write_text("not json {{{")

    result = get_docker_auths()

    assert result == {}


def test_docker_service_init_stores_auths() -> None:
    config = MagicMock()
    port_service = MagicMock()
    fake_auths = {"reg.example.com": "mytoken"}

    with patch("server.docker.get_docker_auths", return_value=fake_auths):
        svc = DockerService(
            config=config,
            port_service=port_service,
            docker_compose_cmd="docker compose",
            has_gpu_support=False,
            os="linux",
            architecture="amd64",
            is_rootless=False,
            host_platform="linux/amd64",
        )

    assert svc.auths == fake_auths


@pytest.mark.parametrize(
    ("manifest", "expected"),
    [
        ({"layers": [{"size": 100}, {"size": 200}, {"size": 300}]}, 600),
        ({}, 0),
        ({"layers": [{"size": 100}, {}]}, 100),
    ],
    ids=["sums_layers", "no_layers_key", "missing_size_treated_as_zero"],
)
def test_calculate_total_layer_size(docker_service: DockerService, manifest: dict[str, Any], expected: int) -> None:
    assert docker_service.calculate_total_layer_size(manifest) == expected


@pytest.mark.parametrize(
    ("manifest", "expected"),
    [
        pytest.param({}, None, id="no_manifests"),
        pytest.param(
            {"manifests": [{"digest": "sha256:abc"}]},
            "sha256:abc",
            id="single_manifest",
        ),
        pytest.param(
            {
                "manifests": [
                    {"digest": "sha256:wrong", "platform": {"os": "windows", "architecture": "amd64"}},
                    {"digest": "sha256:right", "platform": {"os": "linux", "architecture": "amd64"}},
                ]
            },
            "sha256:right",
            id="exact_os_and_arch_match",
        ),
        pytest.param(
            {
                "manifests": [
                    {"digest": "sha256:arch-match", "platform": {"os": "windows", "architecture": "amd64"}},
                    {"digest": "sha256:no-match", "platform": {"os": "windows", "architecture": "arm64"}},
                ]
            },
            "sha256:arch-match",
            id="architecture_only_match",
        ),
        pytest.param(
            {
                "manifests": [
                    {"digest": "sha256:unknown", "platform": {"os": "unknown", "architecture": "unknown"}},
                    {"digest": "sha256:arm", "platform": {"os": "linux", "architecture": "arm64"}},
                ]
            },
            "sha256:unknown",
            id="unknown_unknown_fallback",
        ),
        pytest.param(
            {
                "manifests": [
                    {"digest": "sha256:first", "platform": {"os": "freebsd", "architecture": "riscv64"}},
                    {"digest": "sha256:second", "platform": {"os": "plan9", "architecture": "mips"}},
                ]
            },
            "sha256:first",
            id="first_manifest_last_fallback",
        ),
    ],
)
def test_get_platform_digest(docker_service: DockerService, manifest: dict[str, list[dict[str, str]]], expected: str | None) -> None:
    assert docker_service.get_platform_digest(manifest) == expected


def test_replace_image_digest_appends_digest(docker_service: DockerService) -> None:
    result = docker_service.replace_image_digest("ubuntu:latest", "sha256:abc")

    assert result == "ubuntu:latest@sha256:abc"


def test_replace_image_digest_strips_old_sha(docker_service: DockerService) -> None:
    result = docker_service.replace_image_digest("ubuntu:latest@sha256:old", "sha256:new")

    assert result.endswith("@sha256:new")
    assert "sha256:old" not in result


def test_replace_image_digest_none_returns_original(docker_service: DockerService) -> None:
    result = docker_service.replace_image_digest("ubuntu:latest", None)

    assert result == "ubuntu:latest"


@pytest.mark.asyncio
async def test_get_user_for_docker_rootless(tmp_path: Path) -> None:
    config = MagicMock()
    config.get_storage_dir.return_value = tmp_path

    with patch("server.docker.get_docker_auths", return_value={}):
        svc = DockerService(
            config=config,
            port_service=MagicMock(),
            docker_compose_cmd="docker compose",
            has_gpu_support=False,
            os="linux",
            architecture="amd64",
            is_rootless=True,
            host_platform="linux/amd64",
        )

    assert await svc.get_user_for_docker() == "0:0"


@pytest.mark.asyncio
async def test_get_user_for_docker_non_rootless(docker_service: DockerService) -> None:
    result = await docker_service.get_user_for_docker()

    assert result == f"{os.getuid()}:{os.getgid()}"


@pytest.mark.asyncio
async def test_start_docker_compose_command_contains_keywords(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"

    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=0)

        await docker_service.start_docker_compose(compose_file)

    cmd = mock_run.call_args[0][0]
    for kw in ["up", "-d", "--wait"]:
        assert kw in cmd


@pytest.mark.asyncio
async def test_stop_docker_compose_command_contains_keywords(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"

    with patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result2()
        await docker_service.stop_docker_compose(compose_file)

    cmd = mock_run.call_args[0][0]
    for kw in ["down", "--remove-orphans"]:
        assert kw in cmd


@pytest.mark.asyncio
async def test_restart_docker_compose_command_contains_keywords(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}")
    options = _opts()

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run,
    ):
        mock_run.return_value = make_result2()
        await docker_service.restart_docker_compose(options)

    cmd = mock_run.call_args[0][0]
    assert "restart" in cmd


@pytest.mark.asyncio
async def test_restart_docker_compose_falls_back_to_container_when_file_missing(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "missing.yaml"
    options = _opts(container_name="my-container")

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "_restart_container", new_callable=AsyncMock) as mock_restart_container,
    ):
        await docker_service.restart_docker_compose(options)

    assert mock_run.call_count == 0
    mock_restart_container.assert_called_once_with("my-container")


@pytest.mark.asyncio
async def test_restart_docker_compose_raises_when_no_file_and_no_container_name(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "missing.yaml"
    options = _opts()  # container_name=None

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        pytest.raises(HTTPException) as exc_info,
    ):
        await docker_service.restart_docker_compose(options)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_stop_docker_calls_stop_compose_when_file_exists(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}")
    options = _opts()

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock) as mock_stop,
    ):
        await docker_service.stop_docker(options)

    assert mock_stop.call_count == 1
    assert mock_stop.call_args == call(compose_file)


@pytest.mark.asyncio
async def test_stop_docker_does_not_call_stop_compose_when_file_missing(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    compose_file = tmp_path / "missing.yaml"
    options = _opts()  # container_name=None: no compose file and no way to identify the container

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock) as mock_stop,
        patch.object(docker_service, "_stop_and_remove_container", new_callable=AsyncMock) as mock_stop_and_remove,
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        await docker_service.stop_docker(options)

    assert mock_stop.call_count == 0
    mock_stop_and_remove.assert_not_called()
    assert any(record.levelname == "WARNING" and "mymodel" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_stop_docker_falls_back_to_container_when_file_missing(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "missing.yaml"
    options = _opts(container_name="my-container")

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock) as mock_stop,
        patch.object(docker_service, "_stop_and_remove_container", new_callable=AsyncMock) as mock_stop_and_remove,
    ):
        await docker_service.stop_docker(options)

    assert mock_stop.call_count == 0
    mock_stop_and_remove.assert_called_once_with("my-container")


@pytest.mark.asyncio
async def test_get_docker_compose_logs_returns_stdout(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    with patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result2(stdout="log output")

        result = await docker_service.get_docker_compose_logs(compose_file)

    assert result == "log output"


@pytest.mark.asyncio
async def test_run_command_docker_compose_calls_exec_and_returns_stdout(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    with patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result2(stdout="exec output")

        result = await docker_service.run_command_docker_compose(compose_file, "myservice", ["echo", "hello world"])

    assert result == "exec output"
    cmd = mock_run.call_args[0][0]
    assert cmd[-4:] == ["exec", "myservice", "echo", "hello world"]


@pytest.mark.asyncio
async def test_is_docker_compose_running_returns_false_when_file_missing(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "missing.yaml"

    result = await docker_service.is_docker_compose_running(compose_file, "myservice")

    assert result is False


@pytest.mark.asyncio
async def test_is_docker_compose_running_returns_true_when_service_in_output(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}")
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=0, stdout="myservice\nother")

        result = await docker_service.is_docker_compose_running(compose_file, "myservice")

    assert result is True


@pytest.mark.asyncio
async def test_is_docker_compose_running_returns_false_when_service_not_in_output(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}")
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=0, stdout="other-service")

        result = await docker_service.is_docker_compose_running(compose_file, "myservice")

    assert result is False


@pytest.mark.asyncio
async def test_is_docker_compose_running_returns_false_on_exception(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}")
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.side_effect = RuntimeError("command failed")

        result = await docker_service.is_docker_compose_running(compose_file, "myservice")

    assert result is False


@pytest.mark.asyncio
async def test_is_docker_image_pulled_returns_true_when_found(docker_service: DockerService) -> None:
    images = MagicMock()
    images.get = AsyncMock(return_value=MagicMock())
    cm, _ = _make_docker_mock(images)

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.is_docker_image_pulled("ubuntu:latest")

    assert result is True


@pytest.mark.asyncio
async def test_is_docker_image_pulled_returns_false_on_404(docker_service: DockerService) -> None:
    images = MagicMock()
    images.get = AsyncMock(side_effect=DockerError(status=404, message="not found"))
    cm, _ = _make_docker_mock(images)

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.is_docker_image_pulled("ubuntu:latest")

    assert result is False


@pytest.mark.asyncio
async def test_remove_image_calls_delete_with_force(docker_service: DockerService) -> None:
    images = MagicMock()
    images.delete = AsyncMock()
    cm, _ = _make_docker_mock(images)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service.remove_image("ubuntu:latest")

    assert images.delete.call_count == 1
    assert images.delete.call_args == call("ubuntu:latest", force=True)


@pytest.mark.asyncio
async def test_remove_image_ignores_404(docker_service: DockerService) -> None:
    images = MagicMock()
    images.delete = AsyncMock(side_effect=DockerError(status=404, message="not found"))
    cm, _ = _make_docker_mock(images)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service.remove_image("ubuntu:latest")  # should not raise


def _mock_container_show(inspect_data: dict[str, Any], resolved_image_id: str = DEFAULT_ADOPTION_IMAGE_ID) -> tuple[MagicMock, MagicMock]:
    """Return (docker_cm, container_mock) with `.containers.container(name).show()` wired to return inspect_data.

    Also wires `.images.inspect(...)` to resolve to *resolved_image_id*, since adoption resolves the
    configured image's current local ID to compare against the live container's fixed image ID.
    """
    cm, instance = _make_docker_mock()
    container = MagicMock()
    container.show = AsyncMock(return_value=inspect_data)
    instance.containers = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(return_value={"Id": resolved_image_id})
    return cm, instance.containers.container


@pytest.mark.asyncio
async def test_get_container_status_running_and_healthy(docker_service: DockerService) -> None:
    cm, container_fn = _mock_container_show({"State": {"Status": "running", "Health": {"Status": "healthy"}}, "RestartCount": 0})

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.get_container_status("mymodel")

    assert result == ContainerStatus(exists=True, state="running", health="healthy", restart_count=0)
    container_fn.assert_called_once_with("mymodel")


@pytest.mark.asyncio
async def test_get_container_status_exited(docker_service: DockerService) -> None:
    cm, _ = _mock_container_show({"State": {"Status": "exited"}, "RestartCount": 2})

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.get_container_status("mymodel")

    assert result == ContainerStatus(exists=True, state="exited", health="", restart_count=2)


@pytest.mark.asyncio
async def test_get_container_status_exited_with_exit_code_and_oom_kill(docker_service: DockerService) -> None:
    cm, _ = _mock_container_show({"State": {"Status": "exited", "ExitCode": 137, "OOMKilled": True}, "RestartCount": 1})

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.get_container_status("mymodel")

    assert result == ContainerStatus(exists=True, state="exited", health="", restart_count=1, exit_code=137, oom_killed=True)


@pytest.mark.asyncio
async def test_get_container_status_restarting(docker_service: DockerService) -> None:
    cm, _ = _mock_container_show({"State": {"Status": "restarting"}, "RestartCount": 5})

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.get_container_status("mymodel")

    assert result == ContainerStatus(exists=True, state="restarting", health="", restart_count=5)


@pytest.mark.asyncio
async def test_get_container_status_running_but_unhealthy(docker_service: DockerService) -> None:
    cm, _ = _mock_container_show({"State": {"Status": "running", "Health": {"Status": "unhealthy"}}, "RestartCount": 0})

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.get_container_status("mymodel")

    assert result == ContainerStatus(exists=True, state="running", health="unhealthy", restart_count=0)


@pytest.mark.asyncio
async def test_get_container_status_missing_container_returns_not_exists(docker_service: DockerService) -> None:
    instance = MagicMock()
    instance.containers = MagicMock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=DockerError(status=404, message="no such container"))
    instance.containers.container = MagicMock(return_value=container)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.get_container_status("mymodel")

    assert result == ContainerStatus(exists=False, state="", health="", restart_count=0)


@pytest.mark.asyncio
async def test_get_container_status_reraises_non_404_docker_error(docker_service: DockerService) -> None:
    instance = MagicMock()
    instance.containers = MagicMock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=DockerError(status=500, message="server error"))
    instance.containers.container = MagicMock(return_value=container)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service.get_container_status("mymodel")


@pytest.mark.asyncio
async def test_remove_image_reraises_non_404(docker_service: DockerService) -> None:
    images = MagicMock()
    images.delete = AsyncMock(side_effect=DockerError(status=500, message="server error"))
    cm, _ = _make_docker_mock(images)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service.remove_image("ubuntu:latest")


@pytest.mark.asyncio
async def test_stop_and_remove_container_stops_and_deletes(docker_service: DockerService) -> None:
    container = MagicMock()
    container.stop = AsyncMock()
    container.delete = AsyncMock()
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service._stop_and_remove_container("mymodel")  # type: ignore[reportPrivateUsage]

    instance.containers.container.assert_called_once_with("mymodel")
    container.stop.assert_called_once()
    container.delete.assert_called_once_with(force=True)


@pytest.mark.asyncio
async def test_stop_and_remove_container_tolerates_404_on_stop(docker_service: DockerService) -> None:
    container = MagicMock()
    container.stop = AsyncMock(side_effect=DockerError(status=404, message="no such container"))
    container.delete = AsyncMock()
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service._stop_and_remove_container("mymodel")  # type: ignore[reportPrivateUsage]  # should not raise

    container.delete.assert_not_called()


@pytest.mark.asyncio
async def test_stop_and_remove_container_tolerates_404_on_delete(docker_service: DockerService) -> None:
    container = MagicMock()
    container.stop = AsyncMock()
    container.delete = AsyncMock(side_effect=DockerError(status=404, message="no such container"))
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service._stop_and_remove_container("mymodel")  # type: ignore[reportPrivateUsage]  # should not raise


@pytest.mark.asyncio
async def test_stop_and_remove_container_reraises_non_404_on_stop(docker_service: DockerService) -> None:
    container = MagicMock()
    container.stop = AsyncMock(side_effect=DockerError(status=500, message="server error"))
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service._stop_and_remove_container("mymodel")  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_stop_and_remove_container_reraises_non_404_on_delete(docker_service: DockerService) -> None:
    container = MagicMock()
    container.stop = AsyncMock()
    container.delete = AsyncMock(side_effect=DockerError(status=500, message="server error"))
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service._stop_and_remove_container("mymodel")  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_restart_container_calls_restart(docker_service: DockerService) -> None:
    container = MagicMock()
    container.restart = AsyncMock()
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service._restart_container("mymodel")  # type: ignore[reportPrivateUsage]

    instance.containers.container.assert_called_once_with("mymodel")
    container.restart.assert_called_once()


@pytest.mark.asyncio
async def test_restart_container_raises_http_exception_on_404(docker_service: DockerService) -> None:
    container = MagicMock()
    container.restart = AsyncMock(side_effect=DockerError(status=404, message="no such container"))
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(HTTPException) as exc_info:
        await docker_service._restart_container("mymodel")  # type: ignore[reportPrivateUsage]

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_restart_container_reraises_non_404_docker_error(docker_service: DockerService) -> None:
    container = MagicMock()
    container.restart = AsyncMock(side_effect=DockerError(status=500, message="server error"))
    instance = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    cm, _ = _make_docker_mock()
    cm.__aenter__ = AsyncMock(return_value=instance)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service._restart_container("mymodel")  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_is_docker_compose_healthy_false_when_file_missing(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "missing.yaml"

    result = await docker_service.is_docker_compose_healthy(compose_file, "myservice")

    assert result is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_code", "container_json", "expected"),
    [
        pytest.param(1, None, False, id="nonzero_exit"),
        pytest.param(0, {"Health": "healthy", "State": "running"}, True, id="healthy"),
        pytest.param(0, {"Health": "unhealthy", "State": "running"}, False, id="unhealthy"),
        pytest.param(0, {"Health": "", "State": "running"}, True, id="running_no_healthcheck"),
        pytest.param(0, {"Health": "", "State": "exited"}, False, id="state_stopped"),
    ],
)
async def test_is_docker_compose_healthy_cases(
    docker_service: DockerService,
    tmp_path: Path,
    exit_code: int,
    container_json: dict[str, str] | None,
    expected: bool,
) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}")
    stdout = json.dumps(container_json) if container_json is not None else ""
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=exit_code, stdout=stdout)

        result = await docker_service.is_docker_compose_healthy(compose_file, "myservice")

    assert result is expected


@pytest.mark.asyncio
async def test_is_docker_compose_healthy_exception(
    docker_service: DockerService,
    tmp_path: Path,
) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}")
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.side_effect = RuntimeError("unexpected")

        result = await docker_service.is_docker_compose_healthy(compose_file, "myservice")

    assert result is False


@pytest.mark.asyncio
async def test_generate_docker_compose_content_basic_port(docker_service: DockerService) -> None:
    options = _opts(image_port=8080)

    result = await docker_service.generate_docker_compose_content(options, 12345)

    service = result["services"]["mymodel"]
    assert service["ports"] == ["127.0.0.1:12345:8080"]  # pyright: ignore[reportTypedDictNotRequiredAccess]


_DOLLAR_ESCAPE_CASES = (
    pytest.param("pa$word", "pa$$word", id="single-dollar"),
    pytest.param("pa${word}x", "pa$${word}x", id="braced-reference"),
    pytest.param("ab$$cd", "ab$$$$cd", id="already-doubled"),
    pytest.param("end$", "end$$", id="trailing-dollar"),
    pytest.param("bad${", "bad$${", id="unterminated-brace"),
    pytest.param("plain", "plain", id="no-dollar"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), _DOLLAR_ESCAPE_CASES)
async def test_generate_docker_compose_content_escapes_dollar_signs_in_env(
    docker_service: DockerService, value: str, expected: str
) -> None:
    options = _opts(env_vars={"KEY": value})

    result = await docker_service.generate_docker_compose_content(options, 12345)

    written = yaml.safe_load(yaml.dump(result, default_flow_style=False, sort_keys=False))
    assert written["services"]["mymodel"]["environment"] == {"KEY": expected}
    assert options.env_vars == {"KEY": value}


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), _DOLLAR_ESCAPE_CASES)
async def test_generate_docker_compose_content_escapes_dollar_signs_in_healthcheck(
    docker_service: DockerService, value: str, expected: str
) -> None:
    options = _opts(healthcheck={"test": value, "interval": "30s"})

    result = await docker_service.generate_docker_compose_content(options, 12345)

    written = yaml.safe_load(yaml.dump(result, default_flow_style=False, sort_keys=False))
    assert written["services"]["mymodel"]["healthcheck"] == {"test": expected, "interval": "30s"}
    assert options.healthcheck == {"test": value, "interval": "30s"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), _DOLLAR_ESCAPE_CASES)
async def test_generate_docker_compose_content_escapes_dollar_signs_in_string_command(
    docker_service: DockerService, value: str, expected: str
) -> None:
    options = _opts(command=f"serve --password {value}")

    result = await docker_service.generate_docker_compose_content(options, 12345)

    written = yaml.safe_load(yaml.dump(result, default_flow_style=False, sort_keys=False))
    assert written["services"]["mymodel"]["command"] == f"serve --password {expected}"
    assert options.command == f"serve --password {value}"


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), _DOLLAR_ESCAPE_CASES)
async def test_generate_docker_compose_content_escapes_dollar_signs_in_list_command(
    docker_service: DockerService, value: str, expected: str
) -> None:
    options = _opts(command=["sh", "-c", value])

    result = await docker_service.generate_docker_compose_content(options, 12345)

    written = yaml.safe_load(yaml.dump(result, default_flow_style=False, sort_keys=False))
    assert written["services"]["mymodel"]["command"] == ["sh", "-c", expected]
    assert options.command == ["sh", "-c", value]


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), _DOLLAR_ESCAPE_CASES)
async def test_generate_docker_compose_content_escapes_dollar_signs_in_entrypoint(
    docker_service: DockerService, value: str, expected: str
) -> None:
    options = _opts(entrypoint=value)

    result = await docker_service.generate_docker_compose_content(options, 12345)

    written = yaml.safe_load(yaml.dump(result, default_flow_style=False, sort_keys=False))
    assert written["services"]["mymodel"]["entrypoint"] == expected
    assert options.entrypoint == value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(4, "4", id="int"),
        pytest.param(True, "true", id="true"),
        pytest.param(False, "false", id="false"),
        pytest.param(0.5, "0.5", id="float"),
        pytest.param("1$", "1$", id="str"),
    ],
)
def test_docker_options_stringifies_env_values(value: object, expected: str) -> None:
    options = _opts(env_vars={"KEY": value})

    assert options.env_vars == {"KEY": expected}


def test_docker_options_drops_none_env_values() -> None:
    options = _opts(env_vars={"UNSET": None, "SET": 2})

    assert options.env_vars == {"SET": "2"}


def test_docker_options_normalizes_assigned_env_vars() -> None:
    options = _opts()

    options.env_vars = {"WORKERS": 4, "UNSET": None}

    assert options.env_vars == {"WORKERS": "4"}


@pytest.mark.asyncio
async def test_generate_docker_compose_content_escapes_non_str_env_values(docker_service: DockerService) -> None:
    options = _opts(env_vars={"WORKERS": 4, "PRICE": "1$", "UNSET": None})

    result = await docker_service.generate_docker_compose_content(options, 12345)

    assert result["services"]["mymodel"]["environment"] == {"WORKERS": "4", "PRICE": "1$$"}  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert _container_env_matches(["WORKERS=4", "PRICE=1$"], options.env_vars) is True


@pytest.mark.asyncio
async def test_generate_docker_compose_content_escapes_dollar_signs_in_every_env_key(docker_service: DockerService) -> None:
    options = _opts(env_vars={"A": "a$a", "B": "b$b", "C": "plain"})

    result = await docker_service.generate_docker_compose_content(options, 12345)

    assert result["services"]["mymodel"]["environment"] == {"A": "a$$a", "B": "b$$b", "C": "plain"}  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_subnet_mode(docker_service: DockerService) -> None:
    options = _opts(subnet="my-net")

    result = await docker_service.generate_docker_compose_content(options, None)

    service = result["services"]["mymodel"]
    assert "ports" not in service
    assert "my-net" in service["networks"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert result["networks"] == {"my-net": {"external": True}}  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_nvidia_gpu(docker_service: DockerService) -> None:
    gpu = NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)
    options = _opts(hardware=[gpu])

    result = await docker_service.generate_docker_compose_content(options, 12345)

    deploy = result["services"]["mymodel"]["deploy"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
    devices = deploy["resources"]["reservations"]["devices"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert devices[0]["driver"] == "nvidia"  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert "0" in devices[0]["device_ids"]  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_nvidia_gpu_no_support_raises(tmp_path: Path) -> None:
    config = MagicMock()
    config.get_storage_dir.return_value = tmp_path
    config.compose_prefix = ""
    with patch("server.docker.get_docker_auths", return_value={}):
        svc = DockerService(
            config=config,
            port_service=MagicMock(),
            docker_compose_cmd="docker compose",
            has_gpu_support=False,
            os="linux",
            architecture="amd64",
            is_rootless=False,
            host_platform="linux/amd64",
        )
    gpu = NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)
    options = _opts(hardware=[gpu])

    with pytest.raises(AppError):
        await svc.generate_docker_compose_content(options, 12345)


@pytest.mark.asyncio
async def test_generate_docker_compose_content_intel_gpu(docker_service: DockerService) -> None:
    gpu = IntelGpuInfo(name="Intel Arc", vram=None, id=0)
    options = _opts(hardware=[gpu])
    with patch("server.docker.Path") as mock_path_cls:
        mock_dri = MagicMock()
        mock_dri.iterdir.return_value = iter([])
        mock_path_cls.side_effect = lambda p: mock_dri if p == "/dev/dri" else Path(p)  # pyright: ignore[reportUnknownLambdaType]

        result = await docker_service.generate_docker_compose_content(options, 12345)

    assert "/dev/dri:/dev/dri" in result["services"]["mymodel"]["devices"]  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_no_port_no_subnet_raises(docker_service: DockerService) -> None:
    options = _opts()

    with pytest.raises(AppError):
        await docker_service.generate_docker_compose_content(options, None)


@pytest.mark.asyncio
async def test_generate_docker_compose_content_optional_fields(docker_service: DockerService) -> None:
    options = _opts(
        healthcheck={"test": "curl localhost"},
        command="serve",
        volumes=["/data:/data"],
        restart="always",
        shm_size="1g",
        entrypoint="/entrypoint.sh",
        user="1000:1000",
    )

    result = await docker_service.generate_docker_compose_content(options, 12345)

    service = result["services"]["mymodel"]
    assert service["healthcheck"] == {"test": "curl localhost"}  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert service["command"] == "serve"  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert service["volumes"] == ["/data:/data"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert service["restart"] == "always"  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert service["shm_size"] == "1g"  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert service["entrypoint"] == "/entrypoint.sh"  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert service["user"] == "1000:1000"  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_container_name(docker_service: DockerService) -> None:
    options = DockerOptions(name="mymodel", container_name="my-container", image="ubuntu:latest", image_port=8080)

    result = await docker_service.generate_docker_compose_content(options, 12345)

    assert result["services"]["mymodel"]["container_name"] == "my-container"  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_has_docker_compose_difference_file_missing(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "missing.yaml"
    options = _opts()

    has_diff, port = await docker_service.has_docker_compose_difference(compose_file, options)

    assert has_diff is True
    assert port is None


@pytest.mark.asyncio
async def test_has_docker_compose_difference_content_matches(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    options = _opts(image_port=8080)
    port = 12345

    content = await docker_service.generate_docker_compose_content(options, port)

    yaml_text = yaml.dump(content, default_flow_style=False, sort_keys=False)
    compose_file.write_text(yaml_text)

    has_diff, returned_port = await docker_service.has_docker_compose_difference(compose_file, options)

    assert has_diff is False
    assert returned_port == port


@pytest.mark.asyncio
async def test_has_docker_compose_difference_content_differs(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    options = _opts(image_port=8080)
    port = 12345

    content = await docker_service.generate_docker_compose_content(options, port)

    yaml_text = yaml.dump(content, default_flow_style=False, sort_keys=False)
    compose_file.write_text(yaml_text)

    changed_options = _opts(image="differentimage:latest", image_port=8080)
    has_diff, returned_port = await docker_service.has_docker_compose_difference(compose_file, changed_options)

    assert has_diff is True
    assert returned_port == port


@pytest.mark.asyncio
async def test_get_existing_or_free_port_docker_returns_existing_port(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    options = _opts(image_port=8080)
    # The method uses split(":")[0], so we need a 2-segment port format to parse successfully
    compose_yaml = yaml.dump({"services": {"mymodel": {"ports": ["11434:8080"]}}}, default_flow_style=False)
    compose_file.write_text(compose_yaml)
    docker_service.port_service.is_port_available.return_value = True  # pyright: ignore[reportAttributeAccessIssue]

    port = await docker_service.get_existing_or_free_port_docker(compose_file, options)

    assert port == 11434


@pytest.mark.asyncio
async def test_get_existing_or_free_port_docker_gets_free_port_when_taken(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    options = _opts(image_port=8080)
    compose_yaml = yaml.dump({"services": {"mymodel": {"ports": ["11434:8080"]}}}, default_flow_style=False)
    compose_file.write_text(compose_yaml)
    docker_service.port_service.is_port_available.return_value = False  # pyright: ignore[reportAttributeAccessIssue]
    docker_service.port_service.get_free_port.return_value = 22222  # pyright: ignore[reportAttributeAccessIssue]

    port = await docker_service.get_existing_or_free_port_docker(compose_file, options)

    assert port == 22222
    assert docker_service.port_service.get_free_port.call_count == 1  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_get_existing_or_free_port_docker_gets_free_port_when_no_file(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "missing.yaml"
    options = _opts()
    docker_service.port_service.get_free_port.return_value = 33333  # pyright: ignore[reportAttributeAccessIssue]

    port = await docker_service.get_existing_or_free_port_docker(compose_file, options)

    assert port == 33333
    assert docker_service.port_service.get_free_port.call_count == 1  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_create_compose_file_writes_yaml_and_returns_port(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    options = _opts(image_port=8080)
    docker_service.port_service.get_free_port.return_value = 44444  # pyright: ignore[reportAttributeAccessIssue]

    port = await docker_service.create_compose_file(compose_file, options)

    assert port == 44444
    assert compose_file.exists()
    loaded = yaml.safe_load(compose_file.read_text())
    assert "services" in loaded


@pytest.mark.asyncio
async def test_install_and_run_docker_refuses_hostname_over_limit(docker_service: DockerService) -> None:
    options = _opts(container_name="mymodel_" + "a" * 56, subnet="my-net")

    with (
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock) as mock_running,
        pytest.raises(HTTPException) as exc_info,
    ):
        await docker_service.install_and_run_docker(options)

    assert exc_info.value.status_code == 400
    assert "64 characters" in str(exc_info.value.detail)
    assert "container_name_suffix" in str(exc_info.value.detail)
    mock_running.assert_not_called()


@pytest.mark.asyncio
async def test_install_and_run_docker_refuses_unsuffixed_hostname_over_limit_without_blaming_suffix(
    docker_service: DockerService,
) -> None:
    """An unsuffixed container's hostname is its service name, so there's no suffix to shorten."""
    options = _opts(name="m" * 64, container_name="m" * 64, subnet="my-net")

    with pytest.raises(HTTPException) as exc_info:
        await docker_service.install_and_run_docker(options)

    assert "64 characters" in str(exc_info.value.detail)
    assert "container_name_suffix" not in str(exc_info.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("container_name", "subnet"),
    [("mymodel_" + "a" * 55, "my-net"), ("mymodel_" + "a" * 56, None), ("df_mymodel" + "a" * 60, "my-net")],
)
async def test_install_and_run_docker_allows_container_name_when_hostname_fits_or_unused(
    docker_service: DockerService, tmp_path: Path, container_name: str, subnet: str | None
) -> None:
    """The limit applies only to the hostname DF Infra actually connects to: without a subnet that's localhost, and a
    legacy-prefixed container is reached by its (short) service name, not its long container name."""
    options = _opts(container_name=container_name, subnet=subnet)

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=tmp_path / "compose.yaml"),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=True),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, 11434)),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        port, _, _ = await docker_service.install_and_run_docker(options)

    assert port == 11434


@pytest.mark.parametrize(
    ("content", "container_name", "expected"),
    [
        ("name: mymodel_a\nservices: {}\n", "mymodel_b", True),
        ("services: {}\n", "mymodel_b", True),
        ("name: mymodel_b\nservices: {}\n", "mymodel_b", False),
        ("name: mymodel_a\nservices: {}\n", "mymodel", True),
        ("name: mymodel_b\nservices:\n  mymodel: {}\n", "mymodel_b", True),
        ("name: mymodel_b\nservices:\n  mymodel_b: {}\n", "mymodel_b", False),
        ("services:\n  mymodel: {}\n", "mymodel", False),
        ("services: {}\n", "mymodel", False),
        ("", "mymodel_b", False),
        ("services: [unclosed\n", "mymodel_b", False),
        (None, "mymodel_b", False),
    ],
)
def test_compose_project_changed(
    docker_service: DockerService, tmp_path: Path, content: str | None, container_name: str, expected: bool
) -> None:
    compose_file = tmp_path / "compose.yaml"
    if content is not None:
        compose_file.write_text(content)

    result = docker_service._compose_project_changed(compose_file, _opts(container_name=container_name))  # pyright: ignore[reportPrivateUsage]

    assert result is expected


@pytest.mark.asyncio
async def test_install_and_run_docker_downs_previous_compose_project(docker_service: DockerService, tmp_path: Path) -> None:
    """A stopped/restart-looping container of the previous project must not be orphaned by `up` in the new one."""
    options = _opts(container_name="mymodel_b")
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("name: mymodel_a\nservices: {}\n")
    manager = MagicMock()

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, 11434)),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock) as mock_stop,
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434) as mock_create,
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value=""),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        manager.attach_mock(mock_stop, "stop")
        manager.attach_mock(mock_create, "create")
        await docker_service.install_and_run_docker(options)

    assert [c[0] for c in manager.mock_calls] == ["stop", "create"]
    mock_stop.assert_awaited_once_with(compose_file)


@pytest.mark.asyncio
async def test_install_and_run_docker_aborts_when_previous_compose_project_cannot_be_removed(
    docker_service: DockerService, tmp_path: Path
) -> None:
    """Starting the new project next to a surviving old one would leave two containers competing for the GPU."""
    options = _opts(container_name="mymodel_b")
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("name: mymodel_a\nservices: {}\n")

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, 11434)),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock, side_effect=RuntimeError("down failed")),
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock) as mock_create,
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock) as mock_start,
        pytest.raises(AppError, match="previous compose stack of 'mymodel'") as exc_info,
    ):
        await docker_service.install_and_run_docker(options)

    mock_create.assert_not_called()
    mock_start.assert_not_called()
    # A rollback may reuse this compose file for the restored container, so the user-facing error mustn't advise
    # tearing it down.
    assert "down" not in str(exc_info.value).replace("down failed", "")


@pytest.mark.asyncio
async def test_install_and_run_docker_keeps_unchanged_compose_project(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(container_name="mymodel_b")
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("name: mymodel_b\nservices: {}\n")

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, 11434)),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock) as mock_stop,
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value=""),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        await docker_service.install_and_run_docker(options)

    mock_stop.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("subnet", ["my-net", None])
async def test_install_and_run_docker_addresses_suffixed_service_by_its_written_key(
    docker_service: DockerService, tmp_path: Path, subnet: str | None
) -> None:
    """The running/health checks must target the service key actually written, and a restart must see no difference."""
    options = _opts(container_name="mymodel_abc123", subnet=subnet)
    compose_file = tmp_path / "compose.yaml"
    docker_service.port_service.get_free_port.return_value = 45678  # pyright: ignore[reportAttributeAccessIssue]

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False) as mock_running,
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value=""),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True) as mock_healthy,
    ):
        await docker_service.install_and_run_docker(options)

    written_services = yaml.safe_load(compose_file.read_text())["services"]
    assert mock_running.call_args.args[1] in written_services
    assert mock_healthy.call_args.args[1] in written_services
    assert await docker_service.has_docker_compose_difference(compose_file, options) == (False, None if subnet else 45678)


@pytest.mark.asyncio
async def test_install_and_run_docker_not_running_no_diff_port_available(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"
    docker_service.port_service.is_port_available.return_value = True  # pyright: ignore[reportAttributeAccessIssue]

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, 11434)),
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value="") as mock_start,
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434) as mock_create,
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    assert mock_start.call_count == 1
    assert mock_create.call_count == 0
    assert port == 11434
    assert restarted is True
    assert adopted is False


@pytest.mark.asyncio
async def test_install_and_run_docker_not_running_no_diff_port_taken(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"
    docker_service.port_service.is_port_available.return_value = False  # pyright: ignore[reportAttributeAccessIssue]

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, 11434)),
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=22222) as mock_create,
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value="") as mock_start,
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    assert mock_create.call_count == 1
    assert mock_start.call_count == 1
    assert port == 22222
    assert restarted is True
    assert adopted is False


@pytest.mark.asyncio
async def test_install_and_run_docker_not_running_has_difference(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, None)),
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=55555) as mock_create,
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value="") as mock_start,
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    assert mock_create.call_count == 1
    assert mock_start.call_count == 1
    assert port == 55555
    assert restarted is True
    assert adopted is False


@pytest.mark.asyncio
async def test_install_and_run_docker_running_has_difference(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=True),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, 11434)),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock) as mock_stop,
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=66666) as mock_create,
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value="") as mock_start,
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    assert mock_stop.call_count == 1
    assert mock_create.call_count == 1
    assert mock_start.call_count == 1
    assert port == 66666
    assert restarted is True
    assert adopted is False


@pytest.mark.asyncio
async def test_install_and_run_docker_running_no_difference(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=True),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, 11434)),
        patch.object(docker_service, "stop_docker_compose", new_callable=AsyncMock) as mock_stop,
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock) as mock_create,
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock) as mock_start,
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    assert mock_stop.call_count == 0
    assert mock_create.call_count == 0
    assert mock_start.call_count == 0
    assert port == 11434
    assert restarted is False
    assert adopted is False


@pytest.mark.asyncio
async def test_install_and_run_docker_unhealthy_raises_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, None)),
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, return_value=""),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=False),
        pytest.raises(AppError),
    ):
        await docker_service.install_and_run_docker(options)


@pytest.mark.asyncio
async def test_install_and_run_docker_subnet_mode_port_is_minus_one(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(subnet="my-net")
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=True),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, None)),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    assert port == -1
    assert restarted is False
    assert adopted is False


@pytest.mark.asyncio
async def test_install_and_run_docker_adoption_skips_health_check_and_reports_not_restarted(
    docker_service: DockerService, tmp_path: Path
) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, None)),
        patch.object(docker_service, "_ensure_compose_running", new_callable=AsyncMock, return_value=(None, 44444, True)),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock) as mock_healthy,
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    mock_healthy.assert_not_called()
    assert port == 44444
    assert restarted is False
    assert adopted is True


@pytest.mark.asyncio
async def test_install_and_run_docker_adoption_in_subnet_mode_returns_minus_one(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(subnet="my-net")
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, None)),
        patch.object(docker_service, "_ensure_compose_running", new_callable=AsyncMock, return_value=(None, -1, True)),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock) as mock_healthy,
    ):
        port, restarted, adopted = await docker_service.install_and_run_docker(options)

    mock_healthy.assert_not_called()
    assert port == -1
    assert restarted is False
    assert adopted is True


@pytest.mark.asyncio
async def test_install_and_run_docker_cancel_kills_up_subprocess_and_rollback_tears_down(
    docker_service: DockerService, tmp_path: Path
) -> None:
    """End-to-end kill-on-cancel proof against a real subprocess (no docker daemon required).

    Cancels `install_and_run_docker` while a fake `docker compose up -d --wait` is genuinely mid-run (proven by
    it having written its pidfile before sleeping), then asserts the real subprocess was killed - and that the
    existing rollback path's `docker compose down --remove-orphans` (stop_docker_compose) actually tears down
    a real subprocess too, rather than racing an orphaned still-running `up`.
    """
    compose_file = tmp_path / "compose.yaml"
    pid_file = tmp_path / "up.pid"
    down_log = tmp_path / "down.log"
    fake_compose = tmp_path / "fake-docker-compose.sh"
    fake_compose.write_text(
        f"""#!/bin/sh
case " $* " in
  *' up '*)
    echo $$ > {pid_file}
    exec sleep 30
    ;;
  *' down '*)
    echo down >> {down_log}
    ;;
esac
"""
    )
    fake_compose.chmod(0o755)
    docker_service.docker_compose_cmd = str(fake_compose)

    options = _opts()
    docker_service.port_service.is_port_available.return_value = True  # pyright: ignore[reportAttributeAccessIssue]

    real_create_subprocess_exec = asyncio.create_subprocess_exec
    captured_procs: list[asyncio.subprocess.Process] = []

    async def capture_create_subprocess_exec(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        proc = await real_create_subprocess_exec(*args, **kwargs)  # type: ignore[arg-type]
        captured_procs.append(proc)
        return proc

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, 18080)),
        patch("asyncio.create_subprocess_exec", side_effect=capture_create_subprocess_exec),
    ):
        task = asyncio.create_task(docker_service.install_and_run_docker(options))
        for _ in range(1000):
            # The child writes the pidfile before create_subprocess_exec returns, so also wait for the capture.
            if captured_procs and pid_file.exists():
                break
            await asyncio.sleep(0.005)
        else:
            pytest.fail("fake docker compose up never started")

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert len(captured_procs) == 1
    assert captured_procs[0].returncode is not None  # killed, not left running

    await docker_service.stop_docker_compose(compose_file)
    assert down_log.exists()
    assert down_log.read_text().strip() == "down"


@pytest.mark.asyncio
async def test_uninstall_docker_warns_when_down_fails(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Uninstall stays best-effort, but a container that survived `down` must not go unnoticed - nor lose the
    compose file a later install needs to retry removing it."""
    compose_file = tmp_path / "mymodel.yaml"
    compose_file.write_text("services: {}")

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock, return_value=make_result(1, stderr="daemon hiccup\n")),
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        await docker_service.uninstall_docker(_opts())

    assert compose_file.exists()
    assert any(record.levelname == "WARNING" and "daemon hiccup" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_uninstall_docker_runs_down_and_removes_file(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "mymodel.yaml"
    compose_file.write_text("services: {}")

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
    ):
        mock_run.return_value = make_result()

        await docker_service.uninstall_docker(options)

    assert mock_run.call_count == 1
    assert not compose_file.exists()


def test_get_docker_compose_file_path_no_prefix(docker_service: DockerService, tmp_path: Path) -> None:
    docker_service.config.compose_prefix = ""

    path = docker_service.get_docker_compose_file_path("mymodel")

    assert path.name == "mymodel.yaml"
    assert path.suffix == ".yaml"


def test_get_docker_compose_file_path_with_prefix(docker_service: DockerService, tmp_path: Path) -> None:
    docker_service.config.compose_prefix = "pf-"

    path = docker_service.get_docker_compose_file_path("mymodel")

    assert path.name == "compose.yaml"
    assert "pf-mymodel" in str(path)


@pytest.mark.parametrize(("suffix", "expected"), [("-df", "mymodel-df"), ("", "mymodel")])
def test_get_docker_container_name(docker_service: DockerService, suffix: str, expected: str) -> None:
    docker_service.config.container_name_suffix = suffix

    assert docker_service.get_docker_container_name("mymodel") == expected


def test_get_docker_container_name_legacy_prefix_takes_priority_over_suffix(docker_service: DockerService) -> None:
    docker_service.config.container_name_prefix = "df_"
    docker_service.config.container_name_suffix = "-df"

    assert docker_service.get_docker_container_name("mymodel") == "df_mymodel"


@pytest.mark.parametrize(("prefix", "suffix", "expected"), [("df_", "", "mymodel"), ("df_", "-df", "mymodel"), ("", "-df", "mymodel-df")])
def test_get_docker_container_name_without_legacy_prefix(docker_service: DockerService, prefix: str, suffix: str, expected: str) -> None:
    """A historically fixed name must stay unprefixed under the legacy prefix, but still gets the suffix without it."""
    docker_service.config.container_name_prefix = prefix
    docker_service.config.container_name_suffix = suffix

    assert docker_service.get_docker_container_name("mymodel", apply_legacy_prefix=False) == expected


@pytest.mark.parametrize(
    ("name", "container_name", "compose_prefix", "expected"),
    [
        ("ollama", None, "df_", None),
        ("ollama", "ollama", "df_", None),
        ("ollama", "df_ollama", "df_", None),
        ("deepfellow-bge-m3", "deepfellow-bge-m3", "df_", None),
        ("ollama", "ollama_abc123", "df_", "df_ollama_abc123"),
        ("ollama", "ollama_ABC", "df_", "df_ollama_abc"),
        ("ollama", "ollama_abc123", "", "ollama_abc123"),
    ],
)
def test_get_compose_project_name(
    docker_service: DockerService, name: str, container_name: str | None, compose_prefix: str, expected: str | None
) -> None:
    docker_service.config.compose_prefix = compose_prefix
    options = DockerOptions(name=name, container_name=container_name, image="ubuntu:latest", image_port=8080)

    assert docker_service.get_compose_project_name(options) == expected


@pytest.mark.parametrize(
    ("container_name", "expected"),
    [("mymodel_abc123", "mymodel_abc123"), ("mymodel", "mymodel"), ("df_mymodel", "mymodel"), (None, "mymodel")],
)
def test_service_name_follows_suffixed_container_name(container_name: str | None, expected: str) -> None:
    """The service key is a DNS alias too - a suffixed container mustn't answer to the name other instances share."""
    options = DockerOptions(name="mymodel", container_name=container_name, image="ubuntu:latest", image_port=8080)

    assert options.service_name == expected


@pytest.mark.asyncio
async def test_generate_docker_compose_content_keys_suffixed_service_by_container_name(docker_service: DockerService) -> None:
    options = DockerOptions(name="mymodel", container_name="mymodel_abc123", image="ubuntu:latest", image_port=8080, subnet="my-net")

    result = await docker_service.generate_docker_compose_content(options, None)

    assert list(result["services"]) == ["mymodel_abc123"]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_sets_project_name_for_suffixed_container(docker_service: DockerService) -> None:
    docker_service.config.compose_prefix = "df_"
    options = DockerOptions(name="mymodel", container_name="mymodel_abc123", image="ubuntu:latest", image_port=8080)

    result = await docker_service.generate_docker_compose_content(options, 12345)

    assert result["name"] == "df_mymodel_abc123"  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
@pytest.mark.parametrize("container_name", ["mymodel_abc123", "mymodel"])
async def test_written_compose_file_reports_no_difference_on_restart(
    docker_service: DockerService, tmp_path: Path, container_name: str
) -> None:
    """Restarting with unchanged options mustn't recreate the container - with or without the project `name:` key."""
    options = DockerOptions(name="mymodel", container_name=container_name, image="ubuntu:latest", image_port=8080, subnet="my-net")
    compose_file = tmp_path / "compose.yaml"
    await docker_service.create_compose_file(compose_file, options)

    has_difference, _ = await docker_service.has_docker_compose_difference(compose_file, options)

    assert has_difference is False


@pytest.mark.asyncio
async def test_generate_docker_compose_content_omits_project_name_without_suffix(docker_service: DockerService) -> None:
    docker_service.config.compose_prefix = "df_"
    options = DockerOptions(name="mymodel", container_name="mymodel", image="ubuntu:latest", image_port=8080)

    result = await docker_service.generate_docker_compose_content(options, 12345)

    assert "name" not in result


@pytest.mark.parametrize(("subnet", "expected"), [("my-net", "my-net"), ("", None)])
def test_get_docker_subnet(docker_service: DockerService, subnet: str, expected: str | None) -> None:
    docker_service.config.docker_subnet = subnet

    assert docker_service.get_docker_subnet() == expected


@pytest.mark.parametrize(
    ("subnet", "container_name", "expected"),
    [
        ("my-net", "my-container_suffix", "my-container_suffix"),
        ("my-net", None, "my-container"),
        ("my-net", "df_my-container", "my-container"),
        ("my-net", "my-container", "my-container"),
        (None, "my-container_suffix", "localhost"),
    ],
)
def test_get_container_host(docker_service: DockerService, subnet: str | None, container_name: str | None, expected: str) -> None:
    """A suffixed container name is the host, not the compose service name every DF Infra on the subnet shares; any
    other container keeps the service name it has always been reached by."""
    options = DockerOptions(name="my-container", container_name=container_name, image="ubuntu:latest", image_port=8080)

    assert docker_service.get_container_host(subnet, options) == expected


@pytest.mark.parametrize(("subnet", "expected"), [("my-net", 8080), (None, 11434)])
def test_get_container_port(docker_service: DockerService, subnet: str | None, expected: int) -> None:
    assert docker_service.get_container_port(subnet, exposed_port=11434, original_port=8080) == expected


@pytest.mark.parametrize(
    "platform_str",
    [
        "linux",
        "linux/arm64/v8/extra",
    ],
)
def test_normalize_docker_platform_invalid_format_raises(platform_str: str) -> None:
    with pytest.raises(ValueError, match="Invalid platform format"):
        normalize_docker_platform(platform_str)


def test_normalize_docker_platform_mismatched_variant_raises() -> None:
    # aarch64 maps to arm64/v8, but passing v9 conflicts
    with pytest.raises(ValueError, match="mismatched variant"):
        normalize_docker_platform("linux/aarch64/v9")


def test_normalize_docker_platform_arm_without_variant_raises() -> None:
    # ARCHES_WITH_REQUIRED_VARIANT contains 'arm', but 'arm' alone has DEFAULT_VARIANTS["arm"]="v7"
    # We need an arch in ARCHES_WITH_REQUIRED_VARIANT that has no alias and no default variant
    # 'arm64' is in ARCHES_WITH_REQUIRED_VARIANT but DEFAULT_VARIANTS has "arm64"="v8"
    # The error fires when arch_normalized is in ARCHES_WITH_REQUIRED_VARIANT and variant_normalized is None
    # That happens for a custom arch alias that maps to arm64 with variant=None and no default...
    # Actually the simplest path: patch DEFAULT_VARIANTS to remove arm64 default

    original = docker_mod.DEFAULT_VARIANTS.copy()
    docker_mod.DEFAULT_VARIANTS.pop("arm64", None)

    try:
        with pytest.raises(ValueError, match="requires a variant"):
            normalize_docker_platform("linux/arm64")
    finally:
        docker_mod.DEFAULT_VARIANTS.update(original)


def test_get_platform_digest_manifest_without_platform_key(docker_service: DockerService) -> None:
    manifest = {
        "manifests": [
            {"digest": "sha256:no-platform"},
            {"digest": "sha256:also-no-platform"},
        ]
    }

    # No platform_info on any manifest → falls through to first manifest
    result = docker_service.get_platform_digest(manifest)

    assert result == "sha256:no-platform"


@pytest.mark.asyncio
async def test_get_docker_manifest_returns_parsed_json(docker_service: DockerService) -> None:
    payload = {"manifests": [{"digest": "sha256:abc"}]}
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=0, stdout=json.dumps(payload))

        result = await docker_service.get_docker_manifest("ubuntu:latest")

    assert result == payload


@pytest.mark.asyncio
async def test_get_docker_manifest_raises_does_not_exist(docker_service: DockerService) -> None:
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=1, stderr="manifest for ubuntu not found")

        with pytest.raises(DockerImageDoesNotExistError):
            await docker_service.get_docker_manifest("ubuntu:latest")


@pytest.mark.asyncio
async def test_get_docker_manifest_raises_auth_error(docker_service: DockerService) -> None:
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=1, stderr="authorization failed")

        with pytest.raises(DockerImageAuthorizationError):
            await docker_service.get_docker_manifest("private/image")


@pytest.mark.asyncio
async def test_get_docker_manifest_raises_runtime_error_on_bad_exit(docker_service: DockerService) -> None:
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=1, stderr="some other error")

        with pytest.raises(RuntimeError):
            await docker_service.get_docker_manifest("ubuntu:latest")


@pytest.mark.asyncio
async def test_get_docker_manifest_raises_app_error_on_stderr(docker_service: DockerService) -> None:
    payload = {"manifests": []}
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=0, stdout=json.dumps(payload), stderr="some warning")

        with pytest.raises(AppError):
            await docker_service.get_docker_manifest("ubuntu:latest")


@pytest.mark.asyncio
async def test_get_docker_manifest_raises_app_error_on_invalid_json(docker_service: DockerService) -> None:
    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=0, stdout="not json {{{")

        with pytest.raises(AppError):
            await docker_service.get_docker_manifest("ubuntu:latest")


@pytest.mark.asyncio
async def test_get_docker_image_size_returns_total(docker_service: DockerService) -> None:
    platform_manifest = {"manifests": [{"digest": "sha256:platform"}]}
    layers_manifest = {"layers": [{"size": 1000}, {"size": 2000}]}

    async def fake_get_manifest(image: str) -> dict[str, Any]:
        if "@sha256:platform" in image:
            return layers_manifest
        return platform_manifest

    with patch.object(docker_service, "get_docker_manifest", side_effect=fake_get_manifest):
        size = await docker_service.get_docker_image_size("ubuntu:latest")

    assert size == 3000


@pytest.mark.asyncio
async def test_get_docker_image_size_no_digest(docker_service: DockerService) -> None:
    platform_manifest = {}  # no manifests → get_platform_digest returns None
    layers_manifest = {"layers": [{"size": 500}]}

    call_count = 0

    async def fake_get_manifest(image: str) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return layers_manifest if call_count > 1 else platform_manifest

    with patch.object(docker_service, "get_docker_manifest", side_effect=fake_get_manifest):
        size = await docker_service.get_docker_image_size("ubuntu:latest")

    assert size == 500


@pytest.mark.asyncio
async def test_get_image_platforms_from_local_inspect(docker_service: DockerService) -> None:
    image_data = [{"Os": "linux", "Architecture": "amd64"}]
    with patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result2(stdout=json.dumps(image_data))

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == ["linux/amd64"]


@pytest.mark.asyncio
async def test_get_image_platforms_empty_inspect_falls_back_to_manifest(docker_service: DockerService) -> None:
    manifest = {
        "manifests": [
            {"platform": {"os": "linux", "architecture": "amd64", "variant": ""}},
            {"platform": {"os": "unknown", "architecture": "unknown", "variant": ""}},
        ]
    }
    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=manifest),
    ):
        mock_run.side_effect = RuntimeError("not local")

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert "linux/amd64" in result


@pytest.mark.asyncio
async def test_get_image_platforms_no_arch_returns_empty(docker_service: DockerService) -> None:
    image_data = [{"Os": "linux", "Architecture": ""}]
    with patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result2(stdout=json.dumps(image_data))

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == []


@pytest.mark.asyncio
async def test_get_image_platforms_single_manifest_resolves_via_manifest_inspect(docker_service: DockerService) -> None:
    """A single-platform (non-manifest-list) image falls back to `docker manifest inspect -v`,
    since `get_docker_manifest()` (imagetools inspect) can read a manifest by digest but not a
    config blob by digest."""
    main_manifest: dict[str, Any] = {}  # no "manifests" list -> single-platform image
    inspect_output = {"Descriptor": {"platform": {"os": "linux", "architecture": "amd64"}}}

    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run_success,
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=main_manifest),
    ):
        mock_run_success.side_effect = RuntimeError("not local")
        mock_run.return_value = make_result(stdout=json.dumps(inspect_output))

        result = await docker_service.get_image_platforms("vladmandic/sdnext-cuda:latest@sha256:digest")

    assert result == ["linux/amd64"]
    mock_run.assert_awaited_once_with(["docker", "manifest", "inspect", "-v", "vladmandic/sdnext-cuda@sha256:digest"])


@pytest.mark.asyncio
async def test_get_image_platforms_single_manifest_command_failure_returns_empty(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed `docker manifest inspect -v` must be logged (with stderr), not swallowed silently -
    otherwise a missing image, a 401, a DNS blip, and a missing buildx/manifest plugin all look the
    same as "compatible", with no trace anywhere."""
    main_manifest: dict[str, Any] = {}

    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run_success,
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=main_manifest),
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        mock_run_success.side_effect = RuntimeError("not local")
        mock_run.return_value = make_result(exit_code=1, stderr="manifest unknown")

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == []
    assert "manifest unknown" in caplog.text


@pytest.mark.asyncio
async def test_get_image_platforms_single_manifest_malformed_json_returns_empty(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    main_manifest: dict[str, Any] = {}

    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run_success,
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=main_manifest),
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        mock_run_success.side_effect = RuntimeError("not local")
        mock_run.return_value = make_result(stdout="not json")

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == []
    assert "ubuntu:latest" in caplog.text


@pytest.mark.asyncio
async def test_get_image_platforms_single_manifest_empty_list_returns_empty(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    """`docker manifest inspect -v` printing an empty JSON array (`[]`) must not crash with an
    IndexError on `data[0]` - it must be treated the same as any other unparseable result."""
    main_manifest: dict[str, Any] = {}

    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run_success,
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=main_manifest),
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        mock_run_success.side_effect = RuntimeError("not local")
        mock_run.return_value = make_result(stdout="[]")

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == []
    assert "ubuntu:latest" in caplog.text


@pytest.mark.asyncio
async def test_get_image_platforms_single_manifest_no_architecture_returns_empty(docker_service: DockerService) -> None:
    main_manifest: dict[str, Any] = {}
    inspect_output = {"Descriptor": {"platform": {"os": "linux", "architecture": ""}}}

    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run_success,
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=main_manifest),
    ):
        mock_run_success.side_effect = RuntimeError("not local")
        mock_run.return_value = make_result(stdout=json.dumps(inspect_output))

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == []


@pytest.mark.asyncio
async def test_get_image_platforms_single_manifest_no_platform_returns_empty(docker_service: DockerService) -> None:
    main_manifest: dict[str, Any] = {}

    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run_success,
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=main_manifest),
    ):
        mock_run_success.side_effect = RuntimeError("not local")
        mock_run.return_value = make_result(stdout=json.dumps({"Descriptor": {}}))

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == []


@pytest.mark.asyncio
async def test_get_image_platforms_single_manifest_list_shape_uses_first_entry(docker_service: DockerService) -> None:
    """`docker manifest inspect -v` returns a JSON array (not a single object) for a multi-arch
    tag - defensively handled even though get_image_platforms() only reaches this fallback when
    the top-level imagetools inspect already reported no manifest list."""
    main_manifest: dict[str, Any] = {}
    inspect_output = [{"Descriptor": {"platform": {"os": "linux", "architecture": "arm64", "variant": "v8"}}}]

    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run_success,
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=main_manifest),
    ):
        mock_run_success.side_effect = RuntimeError("not local")
        mock_run.return_value = make_result(stdout=json.dumps(inspect_output))

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == ["linux/arm64/v8"]


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        ("repo@sha256:digest", "repo@sha256:digest"),
        ("repo:tag@sha256:digest", "repo@sha256:digest"),
        ("registry.local:5000/repo:tag@sha256:digest", "registry.local:5000/repo@sha256:digest"),
        ("registry.local:5000/repo@sha256:digest", "registry.local:5000/repo@sha256:digest"),
        ("repo:tag", "repo:tag"),
    ],
)
def test_strip_tag_keep_digest(image: str, expected: str) -> None:
    assert _strip_tag_keep_digest(image) == expected


@pytest.mark.asyncio
async def test_get_image_warnings_platform_mismatch(docker_service: DockerService) -> None:
    with patch.object(docker_service, "get_image_platforms", new_callable=AsyncMock, return_value=["linux/arm64"]):
        warnings = await docker_service.get_image_warnings("ubuntu:latest")

    assert any("platform mismatch" in w for w in warnings)


@pytest.mark.asyncio
async def test_get_image_warnings_no_warnings_when_platform_matches(docker_service: DockerService) -> None:
    with patch.object(docker_service, "get_image_platforms", new_callable=AsyncMock, return_value=["linux/amd64"]):
        warnings = await docker_service.get_image_warnings("ubuntu:latest")

    assert warnings == []


@pytest.mark.asyncio
async def test_get_image_warnings_image_does_not_exist(docker_service: DockerService) -> None:
    with patch.object(docker_service, "get_image_platforms", new_callable=AsyncMock, side_effect=DockerImageDoesNotExistError("ubuntu")):
        warnings = await docker_service.get_image_warnings("ubuntu:latest")

    assert any("does not exist" in w for w in warnings)


@pytest.mark.asyncio
async def test_get_image_warnings_authorization_error(docker_service: DockerService) -> None:
    with patch.object(
        docker_service,
        "get_image_platforms",
        new_callable=AsyncMock,
        side_effect=DockerImageAuthorizationError("private/img"),
    ):
        warnings = await docker_service.get_image_warnings("private/img:latest")

    assert any("authorization failed" in w for w in warnings)


@pytest.mark.asyncio
async def test_is_docker_image_pulled_returns_false_on_non_404_docker_error(docker_service: DockerService) -> None:
    images = MagicMock()
    images.get = AsyncMock(side_effect=DockerError(status=500, message="server error"))
    cm, _ = _make_docker_mock(images)

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service.is_docker_image_pulled("ubuntu:latest")

    assert result is False


@pytest.mark.asyncio
async def test_docker_pull_yields_progress(docker_service: DockerService) -> None:
    chunks = [
        {"id": "layer1", "status": "Downloading", "progressDetail": {"current": 500}},
        {"id": "layer1", "status": "Downloading", "progressDetail": {"current": 1000}},
        {"id": "layer2", "status": "Pull complete"},
    ]

    async def fake_pull(*args: Any, **kwargs: Any):
        for chunk in chunks:
            yield chunk

    images = MagicMock()
    images.pull = fake_pull
    cm, _ = _make_docker_mock(images)
    with patch("server.docker.Docker", return_value=cm):
        snapshots = [p.to_data() async for p in docker_service.docker_pull("ubuntu:latest", image_size=2000)]

    assert snapshots == [{"completed": 500, "total": 2000}, {"completed": 1000, "total": 2000}]


@pytest.mark.asyncio
async def test_docker_pull_omits_total_when_the_image_size_is_unknown(docker_service: DockerService) -> None:
    chunks = [
        {"id": "layer1", "status": "Downloading", "progressDetail": {"current": 500}},
        {"id": "layer1", "status": "Downloading", "progressDetail": {"current": 1000}},
    ]

    async def fake_pull(*args: Any, **kwargs: Any):
        for chunk in chunks:
            yield chunk

    images = MagicMock()
    images.pull = fake_pull
    cm, _ = _make_docker_mock(images)
    with patch("server.docker.Docker", return_value=cm):
        snapshots = [p.to_data() async for p in docker_service.docker_pull("ubuntu:latest", image_size=0)]

    assert snapshots == [{"completed": 500}, {"completed": 1000}]


@pytest.mark.asyncio
async def test_docker_pull_uses_auth_for_known_registry(docker_service: DockerService) -> None:
    docker_service.auths = {"ghcr.io": "mytoken"}
    captured_kwargs: dict[str, Any] = {}

    async def fake_pull(*args: Any, **kwargs: Any):
        captured_kwargs.update(kwargs)
        return
        yield  # make it an async generator

    images = MagicMock()
    images.pull = fake_pull
    cm, _ = _make_docker_mock(images)
    with patch("server.docker.Docker", return_value=cm):
        _ = [p async for p in docker_service.docker_pull("ghcr.io/user/image:latest", image_size=1000)]

    assert captured_kwargs.get("auth") == "mytoken"


@pytest.mark.parametrize(
    ("error", "reported"),
    [
        (DockerError(status=500, message="daemon exploded"), True),
        (DockerError(status=404, message="not found"), False),
        (DockerError(status=401, message="unauthorized"), False),
    ],
)
@pytest.mark.asyncio
async def test_docker_pull_reports_only_unexpected_failures_to_sentry(
    docker_service: DockerService, error: Exception, reported: bool
) -> None:
    async def fake_pull(*args: Any, **kwargs: Any):
        raise error
        yield  # make it an async generator

    images = MagicMock()
    images.pull = fake_pull
    cm, _ = _make_docker_mock(images)
    with (
        patch("server.docker.Docker", return_value=cm),
        patch("server.docker.capture_exception") as mock_capture,
        pytest.raises(type(error)),
    ):
        _ = [p async for p in docker_service.docker_pull("ubuntu:latest", image_size=1000)]

    assert mock_capture.call_count == int(reported)
    if reported:
        assert mock_capture.call_args.kwargs["tags"] == {"operation": "docker_pull", "image": "ubuntu:latest"}


@pytest.mark.asyncio
async def test_generate_docker_compose_content_intel_gpu_with_gids(docker_service: DockerService) -> None:
    gpu = IntelGpuInfo(name="Intel Arc", vram=None, id=0)
    options = _opts(hardware=[gpu])
    mock_dev = MagicMock()
    mock_dev.stat.return_value = MagicMock(st_gid=44)
    mock_dev.__str__ = lambda s: "/dev/dri/renderD128"  # pyright: ignore[reportAttributeAccessIssue, reportUnknownLambdaType]

    with patch("server.docker.Path") as mock_path_cls:
        mock_dri = MagicMock()
        mock_dri.iterdir.return_value = iter([mock_dev])

        def path_side_effect(p: Any) -> Any:
            if p == "/dev/dri":
                return mock_dri
            return Path(p)

        mock_path_cls.side_effect = path_side_effect
        mock_path_cls.stat = Path.stat

        with patch("server.docker.Path.stat", return_value=MagicMock(st_gid=44)):
            result = await docker_service.generate_docker_compose_content(options, 12345)

    assert "/dev/dri:/dev/dri" in result["services"]["mymodel"]["devices"]  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_has_docker_compose_difference_exception_returns_true_none(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("not: valid: yaml: [[[")  # will still parse, need generate to fail
    options = _opts()

    with patch.object(docker_service, "generate_docker_compose_content", new_callable=AsyncMock, side_effect=RuntimeError("boom")):
        has_diff, port = await docker_service.has_docker_compose_difference(compose_file, options)

    assert has_diff is True
    assert port is None


@pytest.mark.asyncio
async def test_get_existing_or_free_port_docker_no_ports_in_file(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    # Service has no ports key
    compose_yaml = yaml.dump({"services": {"mymodel": {"image": "ubuntu:latest"}}}, default_flow_style=False)
    compose_file.write_text(compose_yaml)
    docker_service.port_service.get_free_port.return_value = 55555  # pyright: ignore[reportAttributeAccessIssue]

    port = await docker_service.get_existing_or_free_port_docker(compose_file, options=_opts())

    assert port == 55555
    assert docker_service.port_service.get_free_port.call_count == 1  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_install_and_run_docker_port_none_raises_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=True),
        # has_difference=False, port=None → running no diff path, port stays None
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, None)),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
        pytest.raises(AppError),
    ):
        await docker_service.install_and_run_docker(options)


@pytest.mark.asyncio
async def test_uninstall_docker_file_not_present_skips_unlink(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    options = _opts()  # container_name=None: no compose file and no way to identify the container
    compose_file = tmp_path / "nonexistent.yaml"  # does not exist
    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "_stop_and_remove_container", new_callable=AsyncMock) as mock_stop_and_remove,
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        mock_run.return_value = make_result()

        await docker_service.uninstall_docker(options)

    assert mock_run.call_count == 0
    mock_stop_and_remove.assert_not_called()
    assert not compose_file.exists()
    assert any(record.levelname == "WARNING" and "mymodel" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_uninstall_docker_falls_back_to_container_when_file_missing(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(container_name="my-container")
    compose_file = tmp_path / "nonexistent.yaml"  # does not exist
    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "_stop_and_remove_container", new_callable=AsyncMock) as mock_stop_and_remove,
    ):
        await docker_service.uninstall_docker(options)

    assert mock_run.call_count == 0
    mock_stop_and_remove.assert_called_once_with("my-container")


@pytest.mark.asyncio
async def test_uninstall_docker_tolerates_docker_error_from_fallback(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    options = _opts(container_name="my-container")
    compose_file = tmp_path / "nonexistent.yaml"  # does not exist

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch.object(
            docker_service,
            "_stop_and_remove_container",
            new_callable=AsyncMock,
            side_effect=DockerError(status=500, message="daemon unreachable"),
        ),
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        await docker_service.uninstall_docker(options)  # must not raise: uninstall is best-effort

    assert any(record.levelname == "WARNING" and "my-container" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_uninstall_docker_with_compose_prefix_calls_rmdir(docker_service: DockerService, tmp_path: Path) -> None:
    docker_service.config.compose_prefix = "pf-"
    options = _opts()
    service_dir = tmp_path / "pf-mymodel"
    service_dir.mkdir()
    compose_file = service_dir / "compose.yaml"
    compose_file.write_text("services: {}")
    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=compose_file),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run,
    ):
        mock_run.return_value = make_result()

        await docker_service.uninstall_docker(options)

    assert not compose_file.exists()
    # parent dir should have been removed (it was empty after unlink)
    assert not service_dir.exists()


# _diagnose_gpu_error


def test_diagnose_gpu_error_toolkit_pattern_returns_toolkit_message() -> None:
    result = _diagnose_gpu_error("could not select device driver for this platform")
    assert result is not None
    assert "toolkit" in result.lower()


def test_diagnose_gpu_error_driver_pattern_returns_driver_message() -> None:
    result = _diagnose_gpu_error("failed to initialize nvml: unknown error")
    assert result is not None
    assert "driver" in result.lower()


def test_diagnose_gpu_error_cuda_requirement_names_the_cuda_version() -> None:
    result = _diagnose_gpu_error(
        "nvidia-container-cli: requirement error: unsatisfied condition: cuda>=13.0, please update your driver to a newer version"
    )
    assert result is not None
    assert "CUDA 13.0" in result
    assert "580" in result
    assert "older image version" in result
    assert "toolkit" not in result.lower()


def test_diagnose_gpu_error_cuda_requirement_other_than_13_has_no_driver_number() -> None:
    result = _diagnose_gpu_error("nvidia-container-cli: requirement error: unsatisfied condition: cuda>=12.9")
    assert result is not None
    assert "CUDA 12.9" in result
    assert "580" not in result


@pytest.mark.parametrize(
    "log",
    [
        "RuntimeError: CUDA driver version is insufficient for CUDA runtime version",
        "RuntimeError: The NVIDIA driver on your system is too old (found version 12090).",
    ],
)
def test_diagnose_gpu_error_cuda_runtime_driver_too_old(log: str) -> None:
    result = _diagnose_gpu_error(log)
    assert result is not None
    assert "a newer CUDA version" in result
    assert "older image version" in result
    assert "580" not in result


def test_diagnose_gpu_error_other_nvidia_container_cli_error_is_still_the_toolkit() -> None:
    result = _diagnose_gpu_error("nvidia-container-cli: initialization error: load library failed")
    assert result is not None
    assert "toolkit" in result.lower()


def test_diagnose_gpu_error_no_match_returns_none() -> None:
    assert _diagnose_gpu_error("container started successfully") is None


# _is_container_name_conflict


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Conflict. The container name "/ollama" is already in use by container "abc".', True),
        ("the container name is already in use", True),
        ("THE CONTAINER NAME IS ALREADY IN USE", True),
        ("container started successfully", False),
        ("port is already allocated", False),
        ("failed to bind host port 0.0.0.0:8080/tcp: address already in use", False),
        ("Error starting userland proxy: listen tcp4 0.0.0.0:8080: bind: address already in use", False),
    ],
)
def test_is_container_name_conflict_matches_collision_messages(text: str, expected: bool):
    result = _is_container_name_conflict(text)

    assert result is expected


# _matches_for_adoption and its helpers


def _adoption_inspect(
    image: str = "ubuntu:latest",
    image_id: str = DEFAULT_ADOPTION_IMAGE_ID,
    status: str = "running",
    health: str | None = None,
    env: list[str] | None = None,
    mounts: list[dict[str, Any]] | None = None,
    ports: dict[str, Any] | None = None,
    cmd: list[str] | None = None,
    entrypoint: list[str] | None = None,
    user: str = "",
    networks: dict[str, Any] | None = None,
    host_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {"Status": status}
    if health is not None:
        state["Health"] = {"Status": health}
    return {
        "Image": image_id,
        "Config": {"Image": image, "Env": env or [], "Cmd": cmd, "Entrypoint": entrypoint, "User": user},
        "State": state,
        "Mounts": mounts or [],
        "NetworkSettings": {"Ports": ports or {}, "Networks": networks or {}},
        "HostConfig": host_config or {},
    }


def _nvidia_device_request(*device_ids: str) -> dict[str, Any]:
    return {"Driver": "nvidia", "Count": -1, "DeviceIDs": list(device_ids), "Capabilities": [["gpu"]]}


def _intel_dri_device() -> dict[str, Any]:
    return {"PathOnHost": "/dev/dri", "PathInContainer": "/dev/dri", "CgroupPermissions": "rwm"}


def _bind_mount(source: str, destination: str, rw: bool = True) -> dict[str, Any]:
    return {"Type": "bind", "Source": source, "Destination": destination, "RW": rw}


def test_matches_for_adoption_success_no_healthcheck() -> None:
    options = _opts(image="ubuntu:latest", image_port=8080, env_vars={"FOO": "bar"}, volumes=["/host/data:/data"])
    inspect = _adoption_inspect(
        image="ubuntu:latest",
        env=["FOO=bar", "PATH=/usr/bin"],
        mounts=[_bind_mount("/host/data", "/data")],
        ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]},
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_success_with_healthcheck() -> None:
    options = _opts(image_port=8080, healthcheck={"test": "CMD curl -f http://localhost/health"})
    inspect = _adoption_inspect(health="healthy", ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "12345"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 12345


def test_matches_for_adoption_success_subnet_mode_skips_port_check() -> None:
    options = _opts(image_port=8080, subnet="my-net")
    inspect = _adoption_inspect(ports={}, networks={"my-net": {}})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == -1


def test_matches_for_adoption_subnet_not_attached_fails() -> None:
    options = _opts(image_port=8080, subnet="my-net")
    inspect = _adoption_inspect(ports={}, networks={"some-other-net": {}})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_isolated_accepts_container_only_on_isolated_network() -> None:
    options = _opts(image_port=8080, subnet="my-net", internet_access=False)
    inspect = _adoption_inspect(ports={}, networks={"my-net-isolated": {}})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID, "my-net-isolated") == -1


def test_matches_for_adoption_isolated_rejects_container_also_on_another_network() -> None:
    options = _opts(image_port=8080, subnet="my-net", internet_access=False)
    inspect = _adoption_inspect(ports={}, networks={"my-net-isolated": {}, "my-net": {}})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID, "my-net-isolated") is None


def test_container_attached_to_network_true_when_present() -> None:
    assert _container_attached_to_network({"my-net": {}}, "my-net") is True


def test_container_attached_to_network_false_when_absent_or_missing() -> None:
    assert _container_attached_to_network({"other-net": {}}, "my-net") is False
    assert _container_attached_to_network(None, "my-net") is False
    assert _container_attached_to_network({}, "my-net") is False


def test_matches_for_adoption_same_tag_but_different_resolved_image_id_fails() -> None:
    """A mutable tag like :latest can be repointed at a newer pull - matching on the tag name alone

    would wrongly adopt a stale orphan still running the old image content. The live container's
    actual image ID must match what the tag currently resolves to.
    """
    options = _opts(image="ubuntu:latest", image_port=8080)
    stale_image_id = "sha256:" + "b" * 64
    inspect = _adoption_inspect(
        image="ubuntu:latest", image_id=stale_image_id, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_different_tag_but_same_resolved_image_id_matches() -> None:
    """Image ID equality is what matters, not the name:tag string - e.g. the same image retagged."""
    options = _opts(image="ubuntu:latest", image_port=8080)
    inspect = _adoption_inspect(
        image="ubuntu:22.04", image_id=DEFAULT_ADOPTION_IMAGE_ID, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_not_running_fails() -> None:
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(status="exited", ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_healthcheck_configured_but_unhealthy_fails() -> None:
    options = _opts(image_port=8080, healthcheck={"test": "CMD curl -f http://localhost/health"})
    inspect = _adoption_inspect(health="unhealthy", ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_healthcheck_configured_but_health_missing_fails() -> None:
    options = _opts(image_port=8080, healthcheck={"test": "CMD curl -f http://localhost/health"})
    inspect = _adoption_inspect(ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_port_not_published_fails() -> None:
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(ports={})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_port_published_non_loopback_fails() -> None:
    """A container exposed to the whole network (0.0.0.0) isn't a match for a loopback-only install."""
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(ports={"8080/tcp": [{"HostIp": "0.0.0.0", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_env_var_missing_fails() -> None:
    options = _opts(image_port=8080, env_vars={"FOO": "bar"})
    inspect = _adoption_inspect(env=["OTHER=1"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_env_var_value_mismatch_fails() -> None:
    options = _opts(image_port=8080, env_vars={"FOO": "bar"})
    inspect = _adoption_inspect(env=["FOO=other"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_extra_container_env_is_ignored() -> None:
    options = _opts(image_port=8080, env_vars={"FOO": "bar"})
    inspect = _adoption_inspect(env=["FOO=bar", "IMAGE_DEFAULT=1"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_volume_missing_fails() -> None:
    options = _opts(image_port=8080, volumes=["/host/data:/data"])
    inspect = _adoption_inspect(mounts=[], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_volume_source_mismatch_fails() -> None:
    """A container mounting a different host directory at the same container path must not match.

    Guards against a regression that matched only by container-path + mode (ignoring the host path),
    which would let a container backed by an entirely different host directory get adopted.
    """
    options = _opts(image_port=8080, volumes=["/host/data:/data"])
    inspect = _adoption_inspect(
        mounts=[_bind_mount("/some/other/host/dir", "/data")], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_volume_mode_mismatch_fails() -> None:
    options = _opts(image_port=8080, volumes=["/host/data:/data:ro"])
    inspect = _adoption_inspect(
        mounts=[_bind_mount("/host/data", "/data", rw=True)], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_string_command_matches() -> None:
    options = _opts(image_port=8080, command="--host 0.0.0.0 --port 8080")
    inspect = _adoption_inspect(
        cmd=["--host", "0.0.0.0", "--port", "8080"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_string_command_mismatch_fails() -> None:
    options = _opts(image_port=8080, command="--host 0.0.0.0 --port 8080 --max-model-len 4096")
    inspect = _adoption_inspect(
        cmd=["--host", "0.0.0.0", "--port", "8080"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_list_command_matches() -> None:
    options = _opts(image_port=8080, command=["-c", "exec server"])
    inspect = _adoption_inspect(cmd=["-c", "exec server"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_list_command_mismatch_fails() -> None:
    options = _opts(image_port=8080, command=["-c", "exec server"])
    inspect = _adoption_inspect(cmd=["-c", "exec other"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_no_command_configured_ignores_live_cmd() -> None:
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(cmd=["anything", "at", "all"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_entrypoint_mismatch_fails() -> None:
    options = _opts(image_port=8080, entrypoint="/entrypoint.sh")
    inspect = _adoption_inspect(entrypoint=["/other-entrypoint.sh"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_entrypoint_matches() -> None:
    options = _opts(image_port=8080, entrypoint="/entrypoint.sh --flag")
    inspect = _adoption_inspect(entrypoint=["/entrypoint.sh", "--flag"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_no_entrypoint_configured_ignores_live_entrypoint() -> None:
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(entrypoint=["anything"], ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_user_mismatch_fails() -> None:
    options = _opts(image_port=8080, user="app")
    inspect = _adoption_inspect(user="root", ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_user_matches() -> None:
    options = _opts(image_port=8080, user="app")
    inspect = _adoption_inspect(user="app", ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_no_user_configured_ignores_live_user() -> None:
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(user="root", ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_shm_size_mismatch_fails() -> None:
    options = _opts(image_port=8080, shm_size="16gb")
    inspect = _adoption_inspect(host_config={"ShmSize": 8 * 1024**3}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_shm_size_matches() -> None:
    options = _opts(image_port=8080, shm_size="16gb")
    inspect = _adoption_inspect(host_config={"ShmSize": 16 * 1024**3}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_no_shm_size_configured_ignores_live_shm_size() -> None:
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(host_config={"ShmSize": 1}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_restart_policy_mismatch_fails() -> None:
    options = _opts(image_port=8080, restart="unless-stopped")
    inspect = _adoption_inspect(
        host_config={"RestartPolicy": {"Name": "no"}}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_restart_policy_matches() -> None:
    options = _opts(image_port=8080, restart="unless-stopped")
    inspect = _adoption_inspect(
        host_config={"RestartPolicy": {"Name": "unless-stopped"}}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_no_restart_policy_configured_ignores_live_restart_policy() -> None:
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(
        host_config={"RestartPolicy": {"Name": "no"}}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_gpu_count_based_request_fails() -> None:
    """A "--gpus all"-style reservation has no explicit DeviceIDs, so it can't be proven not to hold every GPU."""
    options = _opts(image_port=8080)
    all_gpus_request = {"Driver": "nvidia", "Count": -1, "DeviceIDs": None, "Capabilities": [["gpu"]]}
    inspect = _adoption_inspect(
        host_config={"DeviceRequests": [all_gpus_request]}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_container_gpu_matches_count_based_request_without_device_ids_fails() -> None:
    all_gpus_request = {"Driver": "nvidia", "Count": -1, "DeviceIDs": None, "Capabilities": [["gpu"]]}
    assert _container_gpu_matches({"DeviceRequests": [all_gpus_request]}, None) is False
    assert _container_gpu_matches({"DeviceRequests": [all_gpus_request]}, [NvidiaGpuInfo("RTX", "24 GB", 0)]) is False


def test_container_user_matches_no_configured_user_always_matches() -> None:
    assert _container_user_matches({"User": "root"}, None) is True
    assert _container_user_matches({"User": ""}, None) is True


def test_container_user_matches_compares_exact_value() -> None:
    assert _container_user_matches({"User": "app"}, "app") is True
    assert _container_user_matches({"User": "root"}, "app") is False


def test_container_shm_size_matches_no_configured_value_always_matches() -> None:
    assert _container_shm_size_matches({"ShmSize": 1}, None) is True


def test_container_shm_size_matches_unparseable_configured_value_fails() -> None:
    assert _container_shm_size_matches({"ShmSize": 1024}, "not-a-size") is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1024", 1024),
        ("16gb", 16 * 1024**3),
        ("512m", 512 * 1024**2),
        ("2kb", 2 * 1024),
        ("1.5g", int(1.5 * 1024**3)),
        ("not-a-size", None),
        ("16xb", None),
        ("", None),
    ],
)
def test_parse_byte_size(value: str, expected: int | None) -> None:
    assert _parse_byte_size(value) == expected


def test_container_restart_policy_matches_no_configured_value_always_matches() -> None:
    assert _container_restart_policy_matches({"RestartPolicy": {"Name": "always"}}, None) is True


def test_container_restart_policy_matches_ignores_retry_count_suffix() -> None:
    assert _container_restart_policy_matches({"RestartPolicy": {"Name": "on-failure"}}, "on-failure:5") is True


def test_matches_for_adoption_gpu_device_missing_fails() -> None:
    """A container adopted without a matching Nvidia device reservation could already be holding VRAM elsewhere."""
    options = _opts(image_port=8080, hardware=[NvidiaGpuInfo("RTX", "24 GB", 0)])
    inspect = _adoption_inspect(host_config={}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_gpu_device_id_mismatch_fails() -> None:
    options = _opts(image_port=8080, hardware=[NvidiaGpuInfo("RTX", "24 GB", 0)])
    inspect = _adoption_inspect(
        host_config={"DeviceRequests": [_nvidia_device_request("1")]}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_gpu_device_matches() -> None:
    options = _opts(image_port=8080, hardware=[NvidiaGpuInfo("RTX", "24 GB", 0)])
    inspect = _adoption_inspect(
        host_config={"DeviceRequests": [_nvidia_device_request("0")]}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_matches_for_adoption_gpu_unexpectedly_attached_fails() -> None:
    """No GPU configured but the live container has one reserved - the reverse mismatch must also fail."""
    options = _opts(image_port=8080)
    inspect = _adoption_inspect(
        host_config={"DeviceRequests": [_nvidia_device_request("0")]}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_intel_gpu_missing_fails() -> None:
    options = _opts(image_port=8080, hardware=[IntelGpuInfo("Intel GPU", None, 0)])
    inspect = _adoption_inspect(host_config={}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]})

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) is None


def test_matches_for_adoption_intel_gpu_matches() -> None:
    options = _opts(image_port=8080, hardware=[IntelGpuInfo("Intel GPU", None, 0)])
    inspect = _adoption_inspect(
        host_config={"Devices": [_intel_dri_device()]}, ports={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}
    )

    assert _matches_for_adoption(inspect, options, DEFAULT_ADOPTION_IMAGE_ID) == 44444


def test_container_gpu_matches_no_hardware_configured_requires_no_live_devices() -> None:
    assert _container_gpu_matches({}, None) is True
    assert _container_gpu_matches({"DeviceRequests": [_nvidia_device_request("0")]}, None) is False


def test_container_gpu_matches_nvidia_ids_compared_as_set_not_order() -> None:
    hardware = [NvidiaGpuInfo("A", None, 1), NvidiaGpuInfo("B", None, 0)]
    assert _container_gpu_matches({"DeviceRequests": [_nvidia_device_request("0", "1")]}, hardware) is True


def test_container_command_matches_no_configured_command_always_matches() -> None:
    assert _container_command_matches(["whatever"], None) is True
    assert _container_command_matches(None, None) is True


def test_container_command_matches_splits_string_command_with_shell_word_rules() -> None:
    assert _container_command_matches(["--host", "0.0.0.0"], "--host 0.0.0.0") is True
    assert _container_command_matches(["--host", "0.0.0.0"], "--host  0.0.0.0") is True


def test_container_command_matches_compares_list_command_as_is() -> None:
    assert _container_command_matches(["-c", "a && b"], ["-c", "a && b"]) is True
    assert _container_command_matches(["-c", "a && b"], ["-c", "a"]) is False


def test_container_command_matches_malformed_string_command_fails_safely() -> None:
    assert _container_command_matches(["anything"], "unterminated 'quote") is False


def test_extract_published_host_port_returns_none_when_unpublished() -> None:
    assert _extract_published_host_port({}, 8080) is None
    assert _extract_published_host_port(None, 8080) is None
    assert _extract_published_host_port({"8080/tcp": None}, 8080) is None


def test_extract_published_host_port_returns_host_port() -> None:
    assert _extract_published_host_port({"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "9999"}]}, 8080) == 9999


def test_extract_published_host_port_returns_none_for_non_numeric_host_port() -> None:
    assert _extract_published_host_port({"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "not-a-port"}]}, 8080) is None


def test_extract_published_host_port_ignores_non_loopback_binding() -> None:
    """A container published to 0.0.0.0 (reachable network-wide) isn't the same config as 127.0.0.1-only."""
    assert _extract_published_host_port({"8080/tcp": [{"HostIp": "0.0.0.0", "HostPort": "9999"}]}, 8080) is None


def test_extract_published_host_port_finds_loopback_binding_among_several() -> None:
    bindings = [{"HostIp": "0.0.0.0", "HostPort": "9999"}, {"HostIp": "127.0.0.1", "HostPort": "8888"}]
    assert _extract_published_host_port({"8080/tcp": bindings}, 8080) == 8888


def test_extract_published_host_port_keeps_looking_past_invalid_loopback_binding() -> None:
    """A malformed/empty loopback binding earlier in the list must not short-circuit the search."""
    bindings = [{"HostIp": "127.0.0.1", "HostPort": ""}, {"HostIp": "127.0.0.1", "HostPort": "8888"}]
    assert _extract_published_host_port({"8080/tcp": bindings}, 8080) == 8888

    bindings = [{"HostIp": "127.0.0.1", "HostPort": "not-a-port"}, {"HostIp": "127.0.0.1", "HostPort": "8888"}]
    assert _extract_published_host_port({"8080/tcp": bindings}, 8080) == 8888


def test_container_env_matches_ignores_extra_entries() -> None:
    assert _container_env_matches(["FOO=bar", "EXTRA=1"], {"FOO": "bar"}) is True


def test_container_env_matches_fails_on_missing_key() -> None:
    assert _container_env_matches(["OTHER=1"], {"FOO": "bar"}) is False


def test_container_env_matches_ignores_malformed_entries_without_equals_sign() -> None:
    assert _container_env_matches(["MALFORMED", "FOO=bar"], {"FOO": "bar"}) is True


def test_parse_bind_volume_parses_host_container_and_mode() -> None:
    assert _parse_bind_volume("/host:/container") == ("/host", "/container", True)
    assert _parse_bind_volume("/host:/container:ro") == ("/host", "/container", False)
    assert _parse_bind_volume("/host:/container:rw") == ("/host", "/container", True)


def test_parse_bind_volume_malformed_string_returns_none() -> None:
    assert _parse_bind_volume("/just/a/path") is None


def test_container_volumes_match_ignores_non_bind_mounts() -> None:
    """A named/anonymous volume mount must not satisfy a configured bind-mount requirement, even with matching paths."""
    mounts = [{"Type": "volume", "Source": "somevolume", "Destination": "/data"}]
    assert _container_volumes_match(mounts, ["somevolume:/data"]) is False


def test_container_volumes_match_matches_genuine_bind_mount() -> None:
    """Sibling of the above: the same Source/Destination pair on a real bind mount does satisfy the requirement."""
    mounts = [_bind_mount("somevolume", "/data")]
    assert _container_volumes_match(mounts, ["somevolume:/data"]) is True


def test_container_volumes_match_fails_on_malformed_configured_volume() -> None:
    assert _container_volumes_match([], ["/just/a/path"]) is False


# _extract_error_excerpt


def test_extract_error_excerpt_picks_error_lines_out_of_noisy_logs() -> None:
    logs = "\n".join(
        [
            "Starting container...",
            "Pulling layer 1/4",
            "Pulling layer 2/4",
            'Traceback (most recent call last): raise RuntimeError("model weights not found")',
            "Pulling layer 3/4",
        ]
    )

    result = _extract_error_excerpt(logs)

    assert "model weights not found" in result
    assert "Pulling layer" not in result


def test_extract_error_excerpt_falls_back_to_tail_snippet_when_no_error_line() -> None:
    logs = "\n".join(f"Pulling layer {i}/500" for i in range(500))

    result = _extract_error_excerpt(logs)

    assert result.endswith(logs[-500:])


def test_extract_error_excerpt_empty_logs_returns_empty() -> None:
    assert _extract_error_excerpt("") == ""


# start_docker_compose


@pytest.mark.asyncio
async def test_start_docker_compose_raises_docker_compose_start_error_on_nonzero_exit(
    docker_service: DockerService, tmp_path: Path
) -> None:
    compose_file = tmp_path / "compose.yaml"

    with patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result(exit_code=1, stdout="out", stderr="err")
        with pytest.raises(DockerComposeStartError):
            await docker_service.start_docker_compose(compose_file)


# _inspect_container_for_adoption


@pytest.mark.asyncio
async def test_inspect_container_for_adoption_missing_container_is_quiet(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    """A 404 (container doesn't exist) is the expected case - no warning-level log."""
    instance = MagicMock()
    instance.containers = MagicMock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=DockerError(status=404, message="no such container"))
    instance.containers.container = MagicMock(return_value=container)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._inspect_container_for_adoption("mymodel")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert not any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_inspect_container_for_adoption_non_404_docker_error_logs_warning(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    instance = MagicMock()
    instance.containers = MagicMock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=DockerError(status=500, message="internal server error"))
    instance.containers.container = MagicMock(return_value=container)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._inspect_container_for_adoption("mymodel")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert any(record.levelname == "WARNING" and "mymodel" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_inspect_container_for_adoption_unexpected_exception_logs_warning_and_returns_none(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    """A non-DockerError failure (e.g. daemon unreachable) still falls back gracefully, but is logged."""
    instance = MagicMock()
    instance.containers = MagicMock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=ConnectionError("connection refused"))
    instance.containers.container = MagicMock(return_value=container)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._inspect_container_for_adoption("mymodel")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert any(record.levelname == "WARNING" and "mymodel" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_inspect_container_for_adoption_non_dict_response_logs_warning_and_returns_none(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    """aiodocker's return type hint isn't runtime-enforced - a malformed response must not crash adoption."""
    instance = MagicMock()
    instance.containers = MagicMock()
    container = MagicMock()
    container.show = AsyncMock(return_value=["not", "a", "dict"])
    instance.containers.container = MagicMock(return_value=container)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._inspect_container_for_adoption("mymodel")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert any(record.levelname == "WARNING" and "mymodel" in record.message for record in caplog.records)


# _resolve_image_id_for_adoption


@pytest.mark.asyncio
async def test_resolve_image_id_for_adoption_returns_id(docker_service: DockerService) -> None:
    cm, instance = _make_docker_mock()
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(return_value={"Id": DEFAULT_ADOPTION_IMAGE_ID})

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service._resolve_image_id_for_adoption("ubuntu:latest")  # type: ignore[reportPrivateUsage]

    assert result == DEFAULT_ADOPTION_IMAGE_ID


@pytest.mark.asyncio
async def test_resolve_image_id_for_adoption_missing_image_is_quiet(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    """A 404 (image not pulled locally) is the expected case - no warning-level log."""
    cm, instance = _make_docker_mock()
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(side_effect=DockerError(status=404, message="no such image"))

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._resolve_image_id_for_adoption("ubuntu:latest")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert not any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_resolve_image_id_for_adoption_non_404_docker_error_logs_warning(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    cm, instance = _make_docker_mock()
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(side_effect=DockerError(status=500, message="internal server error"))

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._resolve_image_id_for_adoption("ubuntu:latest")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert any(record.levelname == "WARNING" and "ubuntu:latest" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_resolve_image_id_for_adoption_unexpected_exception_logs_warning_and_returns_none(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    cm, instance = _make_docker_mock()
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(side_effect=ConnectionError("connection refused"))

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._resolve_image_id_for_adoption("ubuntu:latest")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert any(record.levelname == "WARNING" and "ubuntu:latest" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_resolve_image_id_for_adoption_non_dict_response_logs_warning_and_returns_none(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    cm, instance = _make_docker_mock()
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(return_value=["not", "a", "dict"])

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("WARNING", logger="uvicorn"):
        result = await docker_service._resolve_image_id_for_adoption("ubuntu:latest")  # type: ignore[reportPrivateUsage]

    assert result is None
    assert any(record.levelname == "WARNING" and "ubuntu:latest" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_resolve_image_id_for_adoption_missing_id_field_returns_none(docker_service: DockerService) -> None:
    cm, instance = _make_docker_mock()
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(return_value={"RepoTags": ["ubuntu:latest"]})

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service._resolve_image_id_for_adoption("ubuntu:latest")  # type: ignore[reportPrivateUsage]

    assert result is None


# _try_adopt_orphaned_container


@pytest.mark.asyncio
async def test_try_adopt_orphaned_container_logs_when_found_but_not_matched(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    """A near-miss (e.g. wrong image) must not be totally silent - an operator needs a breadcrumb."""
    options = _opts(name="ollama", image="ubuntu:latest")
    options.container_name = "ollama"
    cm, _ = _mock_container_show({"Config": {"Image": "ubuntu:22.04", "Env": []}, "State": {"Status": "running"}, "Mounts": []})

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("INFO", logger="uvicorn"):
        result = await docker_service._try_adopt_orphaned_container(options)  # type: ignore[reportPrivateUsage]

    assert result is None
    assert any("ollama" in record.message and "not adopting" in record.message.lower() for record in caplog.records)


@pytest.mark.asyncio
async def test_try_adopt_orphaned_container_logs_on_successful_adoption(
    docker_service: DockerService, caplog: pytest.LogCaptureFixture
) -> None:
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    cm, _ = _mock_container_show(
        {
            "Image": DEFAULT_ADOPTION_IMAGE_ID,
            "Config": {"Image": "ubuntu:latest", "Env": []},
            "State": {"Status": "running"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
        }
    )

    with patch("server.docker.Docker", return_value=cm), caplog.at_level("INFO", logger="uvicorn"):
        result = await docker_service._try_adopt_orphaned_container(options)  # type: ignore[reportPrivateUsage]

    assert result == 44444
    assert any("ollama" in record.message and "adopting" in record.message.lower() for record in caplog.records)


@pytest.mark.asyncio
async def test_try_adopt_orphaned_container_skips_lookup_when_container_name_not_set(docker_service: DockerService) -> None:
    """Without an explicit container_name there's no reliable way to know what name Compose assigned - never guess."""
    options = _opts(name="ollama", image="ubuntu:latest")
    assert options.container_name is None

    with patch("server.docker.Docker") as mock_docker:
        result = await docker_service._try_adopt_orphaned_container(options)  # type: ignore[reportPrivateUsage]

    assert result is None
    mock_docker.assert_not_called()


@pytest.mark.asyncio
async def test_try_adopt_orphaned_container_skips_adoption_when_image_id_unresolvable(docker_service: DockerService) -> None:
    """If the configured image's current ID can't be resolved (e.g. not pulled locally), adoption

    can't be proven safe, even if the container's Config.Image name/tag string matches - a name/tag
    match alone doesn't confirm it's running the same software as what would actually be pulled/run now.
    """
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    cm, _ = _mock_container_show(
        {
            "Image": DEFAULT_ADOPTION_IMAGE_ID,
            "Config": {"Image": "ubuntu:latest", "Env": []},
            "State": {"Status": "running"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
        }
    )
    cm.__aenter__.return_value.images.inspect = AsyncMock(side_effect=DockerError(status=404, message="no such image"))

    with patch("server.docker.Docker", return_value=cm):
        result = await docker_service._try_adopt_orphaned_container(options)  # type: ignore[reportPrivateUsage]

    assert result is None


# _ensure_compose_running


@pytest.mark.asyncio
async def test_ensure_compose_running_gpu_toolkit_error_raises_actionable_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    gpu = NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)
    options = _opts(hardware=[gpu])
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", "could not select device driver"),
        ),
        pytest.raises(AppError, match="NVIDIA container toolkit"),
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert docker_service.has_gpu_support is True


@pytest.mark.asyncio
async def test_ensure_compose_running_cuda_requirement_error_names_the_cuda_version(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(hardware=[NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)])
    error = DockerComposeStartError("", "nvidia-container-cli: requirement error: unsatisfied condition: cuda>=13.0")

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, side_effect=error),
        pytest.raises(AppError, match=r"needs CUDA 13\.0") as exc_info,
    ):
        await docker_service._ensure_compose_running(tmp_path / "compose.yaml", options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert "toolkit" not in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_ensure_compose_running_gpu_unknown_error_raises_generic_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    gpu = NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)
    options = _opts(hardware=[gpu])
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("out", "unrelated error"),
        ),
        pytest.raises(AppError, match="Failed to start"),
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_ensure_compose_running_non_gpu_start_error_raises_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts()
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("out", "err"),
        ),
        pytest.raises(AppError, match="Failed to start"),
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]


_COMPOSE_START_OUTPUT = "Container web-search Creating\nContainer web-search Started\ncontainer web-search exited (255)"
_EXEC_FORMAT_LOGS = "web-search  | exec /usr/local/bin/docker-entrypoint.sh: exec format error"
_AMD64_ON_ARM64_MISMATCH = (
    "The docker image hub/web-search:1 is not compatible with the current system, platform mismatch, linux/arm64/v8 not in [linux/amd64]."
)


@pytest.fixture
def arm64_docker_service(docker_service: DockerService) -> DockerService:
    docker_service.host_platform = "linux/arm64/v8"
    return docker_service


async def _fail_compose_start(
    docker_service: DockerService, tmp_path: Path, platforms: list[str], logs: str, stdout: str = _COMPOSE_START_OUTPUT
) -> AppError:
    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(docker_service, "start_docker_compose", new_callable=AsyncMock, side_effect=DockerComposeStartError(stdout, "")),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value=logs),
        patch.object(docker_service, "get_image_platforms", new_callable=AsyncMock, return_value=platforms),
        patch.object(DockerService, "_platform_mismatch", _REAL_PLATFORM_MISMATCH),
        pytest.raises(AppError) as exc_info,
    ):
        await docker_service._ensure_compose_running(  # type: ignore[reportPrivateUsage]
            tmp_path / "compose.yaml", _opts(name="web-search", image="hub/web-search:1"), is_running=False, has_difference=True, port=None
        )
    return exc_info.value


async def _fail_compose_health(docker_service: DockerService, tmp_path: Path, platforms: list[str], logs: str) -> AppError:
    with (
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value=logs),
        patch.object(docker_service, "get_image_platforms", new_callable=AsyncMock, return_value=platforms),
        patch.object(DockerService, "_platform_mismatch", _REAL_PLATFORM_MISMATCH),
        pytest.raises(AppError) as exc_info,
    ):
        await docker_service._assert_compose_healthy(  # type: ignore[reportPrivateUsage]
            tmp_path / "compose.yaml", _opts(name="web-search", image="hub/web-search:1"), start_output=None
        )
    return exc_info.value


@pytest.mark.asyncio
async def test_ensure_compose_running_start_error_on_platform_mismatch_raises_platform_mismatch_error(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    error = await _fail_compose_start(arm64_docker_service, tmp_path, ["linux/amd64"], _EXEC_FORMAT_LOGS)

    assert isinstance(error, DockerPlatformMismatchError)
    assert str(error) == f"{_AMD64_ON_ARM64_MISMATCH} Container web-search failed to start."


@pytest.mark.asyncio
async def test_assert_compose_healthy_on_platform_mismatch_raises_platform_mismatch_error(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    error = await _fail_compose_health(arm64_docker_service, tmp_path, ["linux/amd64"], _EXEC_FORMAT_LOGS)

    assert isinstance(error, DockerPlatformMismatchError)
    assert str(error) == f"{_AMD64_ON_ARM64_MISMATCH} Container web-search failed to become healthy."


@pytest.mark.asyncio
async def test_ensure_compose_running_exec_format_error_with_matching_platforms_raises_platform_mismatch_error(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    error = await _fail_compose_start(arm64_docker_service, tmp_path, ["linux/arm64/v8"], _EXEC_FORMAT_LOGS)

    assert isinstance(error, DockerPlatformMismatchError)
    assert str(error) == (
        "The docker image hub/web-search:1 cannot run on this host: its binaries are not built for linux/arm64/v8 "
        "(exec format error). Container web-search failed to start."
    )


@pytest.mark.asyncio
async def test_ensure_compose_running_exec_format_error_in_compose_output_raises_platform_mismatch_error(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    error = await _fail_compose_start(
        arm64_docker_service, tmp_path, ["linux/arm64/v8"], "", stdout="EXEC /usr/bin/python3: EXEC FORMAT ERROR"
    )

    assert isinstance(error, DockerPlatformMismatchError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "logs",
    [
        "web-search  | exec /usr/bin/tini: exec format error",
        "web-search  | standard_init_linux.go:228: exec user process caused: exec format error",
    ],
)
async def test_ensure_compose_running_runtime_exec_format_line_raises_platform_mismatch_error(
    arm64_docker_service: DockerService, tmp_path: Path, logs: str
) -> None:
    error = await _fail_compose_start(arm64_docker_service, tmp_path, ["linux/arm64/v8"], logs)

    assert isinstance(error, DockerPlatformMismatchError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "logs",
    [
        "web-search  | OSError: [Errno 8] Exec format error: '/opt/helper'",
        "web-search  | fork/exec /opt/helper: exec format error",
        "web-search  | /bin/sh: /opt/helper: cannot execute binary file: Exec format error",
    ],
)
async def test_ensure_compose_running_exec_format_error_from_a_process_in_the_container_raises_plain_app_error(
    arm64_docker_service: DockerService, tmp_path: Path, logs: str
) -> None:
    error = await _fail_compose_start(arm64_docker_service, tmp_path, ["linux/arm64/v8"], logs)

    assert type(error) is AppError


@pytest.mark.asyncio
async def test_assert_compose_healthy_exec_format_error_from_a_process_keeps_vllm_retry_hint_in_message(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    logs = (
        "vllm  | WARNING OSError: [Errno 8] Exec format error: '/opt/helper'\n"
        "vllm  | ValueError: larger than the available KV cache memory. Based on the available memory, "
        "the estimated maximum model length is 110256."
    )

    error = await _fail_compose_health(arm64_docker_service, tmp_path, ["linux/arm64/v8"], logs)

    assert type(error) is AppError
    assert "the estimated maximum model length is 110256" in str(error)


@pytest.mark.asyncio
async def test_assert_compose_healthy_exec_format_error_with_matching_platforms_raises_platform_mismatch_error(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    error = await _fail_compose_health(arm64_docker_service, tmp_path, ["linux/arm64/v8"], _EXEC_FORMAT_LOGS)

    assert isinstance(error, DockerPlatformMismatchError)
    assert "hub/web-search:1" in str(error)
    assert "linux/arm64/v8" in str(error)
    assert str(error).endswith("Container web-search failed to become healthy.")


@pytest.mark.asyncio
async def test_ensure_compose_running_unrelated_failure_with_matching_platforms_raises_plain_app_error(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    error = await _fail_compose_start(arm64_docker_service, tmp_path, ["linux/arm64/v8"], "web-search  | Error: port in use")

    assert type(error) is AppError
    assert str(error).startswith("Failed to start web-search:")


@pytest.mark.asyncio
async def test_assert_compose_healthy_unrelated_failure_with_matching_platforms_raises_plain_app_error(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    error = await _fail_compose_health(arm64_docker_service, tmp_path, ["linux/arm64/v8"], "web-search  | Error: port in use")

    assert type(error) is AppError
    assert str(error).startswith("Container web-search failed to become healthy")


@pytest.mark.asyncio
@pytest.mark.parametrize("platforms", [["linux/amd64"], ["linux/arm64/v8"]])
async def test_ensure_compose_running_platform_failure_keeps_compose_output_out_of_message_but_logs_it(
    arm64_docker_service: DockerService, tmp_path: Path, platforms: list[str]
) -> None:
    with patch("server.docker.logger") as mock_logger:
        error = await _fail_compose_start(arm64_docker_service, tmp_path, platforms, _EXEC_FORMAT_LOGS)

    assert "Container web-search Creating" not in str(error)
    assert _EXEC_FORMAT_LOGS not in str(error)
    mock_logger.exception.assert_not_called()
    logged = mock_logger.error.call_args.args
    assert logged[1] == "web-search"
    assert _COMPOSE_START_OUTPUT in logged[2]
    assert _EXEC_FORMAT_LOGS in logged[2]


@pytest.mark.asyncio
async def test_ensure_compose_running_platform_failure_logs_output_even_without_compose_logs(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    with patch("server.docker.logger") as mock_logger:
        await _fail_compose_start(arm64_docker_service, tmp_path, ["linux/amd64"], "")

    assert _COMPOSE_START_OUTPUT in mock_logger.error.call_args.args[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("platforms", [["linux/amd64"], ["linux/arm64/v8"]])
async def test_assert_compose_healthy_platform_failure_keeps_compose_output_out_of_message_but_logs_it(
    arm64_docker_service: DockerService, tmp_path: Path, platforms: list[str]
) -> None:
    with patch("server.docker.logger") as mock_logger:
        error = await _fail_compose_health(arm64_docker_service, tmp_path, platforms, _EXEC_FORMAT_LOGS)

    assert _EXEC_FORMAT_LOGS not in str(error)
    logged = mock_logger.error.call_args.args
    assert logged[1] == "web-search"
    assert _EXEC_FORMAT_LOGS in logged[2]


@pytest.mark.asyncio
async def test_assert_compose_healthy_known_mismatch_logs_output_even_without_compose_logs(
    arm64_docker_service: DockerService, tmp_path: Path
) -> None:
    with patch("server.docker.logger") as mock_logger:
        error = await _fail_compose_health(arm64_docker_service, tmp_path, ["linux/amd64"], "")

    assert isinstance(error, DockerPlatformMismatchError)
    mock_logger.error.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("platforms", "expected_mismatch"),
    [(["linux/arm64"], True), (["linux/amd64", "linux/arm64"], False), ([], False)],
)
async def test_platform_mismatch_compares_image_platforms_with_host(
    docker_service: DockerService, platforms: list[str], expected_mismatch: bool
) -> None:
    with (
        patch.object(docker_service, "get_image_platforms", new_callable=AsyncMock, return_value=platforms),
        patch.object(DockerService, "_platform_mismatch", _REAL_PLATFORM_MISMATCH),
    ):
        mismatch = await docker_service._platform_mismatch("img:1")  # type: ignore[reportPrivateUsage]

    assert (mismatch is not None) is expected_mismatch


@pytest.mark.asyncio
async def test_platform_mismatch_is_none_when_platforms_cannot_be_determined(docker_service: DockerService) -> None:
    with (
        patch.object(docker_service, "get_image_platforms", new_callable=AsyncMock, side_effect=RuntimeError("no docker")),
        patch.object(DockerService, "_platform_mismatch", _REAL_PLATFORM_MISMATCH),
    ):
        assert await docker_service._platform_mismatch("img:1") is None  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_docker_pull_does_not_report_platform_mismatch_to_sentry(docker_service: DockerService) -> None:
    async def fake_pull(*args: Any, **kwargs: Any):
        raise DockerError(status=500, message="no matching manifest for linux/arm64")
        yield  # make it an async generator

    images = MagicMock()
    images.pull = fake_pull
    cm, _ = _make_docker_mock(images)
    with (
        patch("server.docker.Docker", return_value=cm),
        patch("server.docker.capture_exception") as mock_capture,
        patch.object(DockerService, "_platform_mismatch", new_callable=AsyncMock, return_value="platform mismatch"),
        pytest.raises(DockerError),
    ):
        _ = [p async for p in docker_service.docker_pull("ubuntu:latest", image_size=1000)]

    assert mock_capture.call_count == 0


@pytest.mark.asyncio
async def test_ensure_compose_running_name_conflict_raises_http_409(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(name="ollama")
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        # The reason adoption doesn't succeed is covered by other tests (mismatched image,
        # container not found, etc.); this test only cares that a failed adoption surfaces as a 409
        # with the container name in the detail, so it stubs adoption directly instead of exercising
        # a real Docker connection.
        patch.object(docker_service, "_try_adopt_orphaned_container", new_callable=AsyncMock, return_value=None),
        pytest.raises(HTTPException) as exc_info,
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert exc_info.value.status_code == 409
    assert "ollama" in exc_info.value.detail


@pytest.mark.asyncio
async def test_ensure_compose_running_name_conflict_phrase_in_logs_only_is_not_treated_as_conflict(
    docker_service: DockerService, tmp_path: Path
) -> None:
    """A container log line like "port is already in use" must not be mistaken for a name collision."""
    options = _opts(name="ollama")
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("out", "err"),
        ),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value="port is already in use"),
        # If the routing logic ever mistook this for a name conflict it would try to adopt, which
        # means touching Docker — fail loudly on that instead of silently depending on there being
        # no real daemon reachable in the test environment.
        patch("server.docker.Docker", side_effect=AssertionError("adoption path must not be reached for a non-conflict error")),
        pytest.raises(AppError, match="Failed to start"),
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_ensure_compose_running_adopts_matching_orphan_and_removes_written_compose_file(
    docker_service: DockerService, tmp_path: Path
) -> None:
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    async def _write_compose_file(path: Path, _opts: DockerOptions) -> int:
        path.write_text("stub")
        return 11434

    cm, _ = _mock_container_show(
        {
            "Image": DEFAULT_ADOPTION_IMAGE_ID,
            "Config": {"Image": "ubuntu:latest", "Env": []},
            "State": {"Status": "running"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
        }
    )

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, side_effect=_write_compose_file),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
    ):
        start_output, port, adopted = await docker_service._ensure_compose_running(  # type: ignore[reportPrivateUsage]
            compose_file, options, is_running=False, has_difference=True, port=None
        )

    assert start_output is None
    assert port == 44444
    assert adopted is True
    assert not compose_file.exists()
    docker_service.port_service.release_port.assert_called_once_with(11434)  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_ensure_compose_running_adoption_same_port_does_not_release_it(docker_service: DockerService, tmp_path: Path) -> None:
    """The reserved port must only be released when adoption ends up using a *different* one."""
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    async def _write_compose_file(path: Path, _opts: DockerOptions) -> int:
        path.write_text("stub")
        return 44444

    cm, _ = _mock_container_show(
        {
            "Image": DEFAULT_ADOPTION_IMAGE_ID,
            "Config": {"Image": "ubuntu:latest", "Env": []},
            "State": {"Status": "running"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
        }
    )

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, side_effect=_write_compose_file),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
    ):
        _, port, adopted = await docker_service._ensure_compose_running(  # type: ignore[reportPrivateUsage]
            compose_file, options, is_running=False, has_difference=True, port=None
        )

    assert port == 44444
    assert adopted is True
    docker_service.port_service.release_port.assert_not_called()  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_ensure_compose_running_adoption_reverification_catches_crash_and_raises_app_error(
    docker_service: DockerService, tmp_path: Path
) -> None:
    """The match decision is based on one inspect snapshot; if the container crashes before adoption is
    committed, a fresh re-inspect right before commit must catch it instead of silently registering a
    dead container as adopted."""
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    healthy_inspect = {
        "Image": DEFAULT_ADOPTION_IMAGE_ID,
        "Config": {"Image": "ubuntu:latest", "Env": []},
        "State": {"Status": "running"},
        "Mounts": [],
        "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
    }
    crashed_inspect = {**healthy_inspect, "State": {"Status": "exited"}}

    cm, instance = _make_docker_mock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=[healthy_inspect, crashed_inspect])
    instance.containers = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(return_value={"Id": DEFAULT_ADOPTION_IMAGE_ID})

    async def _write_compose_file(path: Path, _opts: DockerOptions) -> int:
        path.write_text("stub")
        return 11434

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, side_effect=_write_compose_file),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock, return_value=make_result(stdout="crash logs")),
        pytest.raises(AppError, match="no longer healthy"),
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    # A failed re-verification must not delete the compose file this attempt wrote - same as any other failed start.
    assert compose_file.exists()


@pytest.mark.asyncio
async def test_ensure_compose_running_adoption_reverification_inspect_failure_raises_app_error(
    docker_service: DockerService, tmp_path: Path
) -> None:
    """If the container disappears (or the daemon errors) between the match decision and the
    re-verification inspect, that must surface as a failed install too, not a silent adoption."""
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    healthy_inspect = {
        "Image": DEFAULT_ADOPTION_IMAGE_ID,
        "Config": {"Image": "ubuntu:latest", "Env": []},
        "State": {"Status": "running"},
        "Mounts": [],
        "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
    }

    cm, instance = _make_docker_mock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=[healthy_inspect, DockerError(status=404, message="no such container")])
    instance.containers = MagicMock()
    instance.containers.container = MagicMock(return_value=container)
    instance.images = MagicMock()
    instance.images.inspect = AsyncMock(return_value={"Id": DEFAULT_ADOPTION_IMAGE_ID})

    async def _write_compose_file(path: Path, _opts: DockerOptions) -> int:
        path.write_text("stub")
        return 11434

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, side_effect=_write_compose_file),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
        pytest.raises(AppError, match="could not be re-confirmed healthy"),
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert compose_file.exists()


@pytest.mark.asyncio
async def test_ensure_compose_running_adoption_survives_compose_file_unlink_failure(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failure to remove the stale compose file (e.g. permission denied) must not crash a successful adoption."""
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    compose_file.mkdir()  # unlink() on a directory raises IsADirectoryError, a plain OSError
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    cm, _ = _mock_container_show(
        {
            "Image": DEFAULT_ADOPTION_IMAGE_ID,
            "Config": {"Image": "ubuntu:latest", "Env": []},
            "State": {"Status": "running"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
        }
    )

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
        caplog.at_level("WARNING", logger="uvicorn"),
    ):
        start_output, port, adopted = await docker_service._ensure_compose_running(  # type: ignore[reportPrivateUsage]
            compose_file, options, is_running=False, has_difference=True, port=None
        )

    assert start_output is None
    assert port == 44444
    assert adopted is True
    assert compose_file.is_dir()  # unlink failed, so the (bogus) directory is still there
    assert any(record.levelname == "WARNING" and "ollama" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_ensure_compose_running_adoption_keeps_preexisting_compose_file_untouched(
    docker_service: DockerService, tmp_path: Path
) -> None:
    """A conflict on the no-create_compose_file branch must not delete a compose file it didn't write."""
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("preexisting")
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'
    docker_service.port_service.is_port_available.return_value = True  # pyright: ignore[reportAttributeAccessIssue]

    cm, _ = _mock_container_show(
        {
            "Image": DEFAULT_ADOPTION_IMAGE_ID,
            "Config": {"Image": "ubuntu:latest", "Env": []},
            "State": {"Status": "running"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
        }
    )

    with (
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
    ):
        start_output, port, adopted = await docker_service._ensure_compose_running(  # type: ignore[reportPrivateUsage]
            compose_file, options, is_running=False, has_difference=False, port=11434
        )

    assert start_output is None
    assert port == 44444
    assert adopted is True
    assert compose_file.read_text() == "preexisting"


@pytest.mark.asyncio
async def test_ensure_compose_running_non_matching_orphan_still_raises_http_409(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(name="ollama", image="ubuntu:latest", image_port=8080)
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    cm, _ = _mock_container_show(
        {
            "Image": "sha256:" + "c" * 64,  # different resolved image id -> no match
            "Config": {"Image": "ubuntu:latest", "Env": []},
            "State": {"Status": "running"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "44444"}]}},
        }
    )

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
        pytest.raises(HTTPException) as exc_info,
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_ensure_compose_running_inspect_failure_falls_back_to_http_409(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(name="ollama")
    options.container_name = "ollama"
    compose_file = tmp_path / "compose.yaml"
    stderr = 'Conflict. The container name "/ollama" is already in use by container "abc123".'

    instance = MagicMock()
    instance.containers = MagicMock()
    container = MagicMock()
    container.show = AsyncMock(side_effect=DockerError(status=404, message="no such container"))
    instance.containers.container = MagicMock(return_value=container)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("", stderr),
        ),
        patch("server.docker.Docker", return_value=cm),
        pytest.raises(HTTPException) as exc_info,
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_ensure_compose_running_short_message_but_logs_full_output(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    options = _opts(name="ollama")
    compose_file = tmp_path / "compose.yaml"
    long_logs = "x" * 10_000

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("out", "err"),
        ),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value=long_logs),
        caplog.at_level("ERROR", logger="uvicorn"),
        pytest.raises(AppError, match="Failed to start") as exc_info,
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert len(str(exc_info.value)) < len(long_logs)
    assert long_logs in caplog.text


@pytest.mark.asyncio
async def test_ensure_compose_running_bounds_pathologically_large_logs_in_server_log(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A runaway container (e.g. a stuck download progress stream) must not flood the server log."""
    options = _opts(name="ollama")
    compose_file = tmp_path / "compose.yaml"
    huge_logs = "x" * 100_000

    with (
        patch.object(docker_service, "create_compose_file", new_callable=AsyncMock, return_value=11434),
        patch.object(
            docker_service,
            "start_docker_compose",
            new_callable=AsyncMock,
            side_effect=DockerComposeStartError("out", "err"),
        ),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value=huge_logs),
        caplog.at_level("ERROR", logger="uvicorn"),
        pytest.raises(AppError, match="Failed to start"),
    ):
        await docker_service._ensure_compose_running(compose_file, options, is_running=False, has_difference=True, port=None)  # type: ignore[reportPrivateUsage]

    assert huge_logs not in caplog.text
    assert len(caplog.text) < len(huge_logs)


# _assert_compose_healthy


@pytest.mark.asyncio
async def test_assert_compose_healthy_gpu_error_in_logs_raises_actionable_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    gpu = NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)
    options = _opts(hardware=[gpu])
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value="could not select device driver"),
        pytest.raises(AppError, match="NVIDIA container toolkit"),
    ):
        await docker_service._assert_compose_healthy(compose_file, options, start_output=None)  # type: ignore[reportPrivateUsage]

    assert docker_service.has_gpu_support is True


@pytest.mark.asyncio
async def test_assert_compose_healthy_driver_too_old_in_logs_raises_cuda_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(hardware=[NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)])
    logs = "RuntimeError: CUDA driver version is insufficient for CUDA runtime version"

    with (
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value=logs),
        pytest.raises(AppError, match="needs a newer CUDA version"),
    ):
        await docker_service._assert_compose_healthy(tmp_path / "compose.yaml", options, start_output=None)  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_assert_compose_healthy_gpu_no_known_error_raises_generic_app_error(docker_service: DockerService, tmp_path: Path) -> None:
    gpu = NvidiaGpuInfo(name="RTX 3090", vram="24 GB", id=0)
    options = _opts(hardware=[gpu])
    compose_file = tmp_path / "compose.yaml"

    with (
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value="unrelated output"),
        pytest.raises(AppError, match="failed to become healthy"),
    ):
        await docker_service._assert_compose_healthy(compose_file, options, start_output=None)  # type: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_assert_compose_healthy_short_message_but_logs_full_output(
    docker_service: DockerService, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    options = _opts(name="ollama")
    compose_file = tmp_path / "compose.yaml"
    long_logs = "x" * 10_000

    with (
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=False),
        patch.object(docker_service, "get_docker_compose_logs", new_callable=AsyncMock, return_value=long_logs),
        caplog.at_level("ERROR", logger="uvicorn"),
        pytest.raises(AppError, match="failed to become healthy") as exc_info,
    ):
        await docker_service._assert_compose_healthy(compose_file, options, start_output=None)  # type: ignore[reportPrivateUsage]

    assert len(str(exc_info.value)) < len(long_logs)
    assert long_logs in caplog.text


def test_get_docker_compose_dir_creates_dir_when_missing(tmp_path: Path) -> None:
    config = MagicMock()
    config.compose_prefix = ""
    config.container_name_suffix = ""
    config.docker_subnet = ""
    # Point to a storage dir that does NOT yet have a "config" subdir
    storage = tmp_path / "storage"
    storage.mkdir()
    config.get_storage_dir.return_value = storage

    with patch("server.docker.get_docker_auths", return_value={}):
        svc = DockerService(
            config=config,
            port_service=MagicMock(),
            docker_compose_cmd="docker compose",
            has_gpu_support=False,
            os="linux",
            architecture="amd64",
            is_rootless=False,
            host_platform="linux/amd64",
        )

    result = svc.get_docker_compose_dir()

    assert result.is_dir()
    assert result == storage / "config"


def test_get_docker_compose_file_path_with_prefix_creates_dir(tmp_path: Path) -> None:
    config = MagicMock()
    config.compose_prefix = "df-"
    config.container_name_suffix = ""
    config.docker_subnet = ""
    config.get_storage_dir.return_value = tmp_path
    with patch("server.docker.get_docker_auths", return_value={}):
        svc = DockerService(
            config=config,
            port_service=MagicMock(),
            docker_compose_cmd="docker compose",
            has_gpu_support=False,
            os="linux",
            architecture="amd64",
            is_rootless=False,
            host_platform="linux/amd64",
        )

    path = svc.get_docker_compose_file_path("mymodel")

    assert path.name == "compose.yaml"
    assert path.parent.is_dir()
    assert "df-mymodel" in str(path)


@pytest.mark.asyncio
async def test_create_docker_service_docker_compose_plugin(tmp_path: Path) -> None:
    config = MagicMock()
    config.get_storage_dir.return_value = tmp_path
    port_service = MagicMock()

    with (
        patch("server.docker.shutil.which", return_value="/usr/bin/docker"),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_cmd,
        patch("server.docker.get_docker_auths", return_value={}),
        patch("server.docker.get_os", return_value="linux"),
        patch("server.docker.get_cpu_architecture", return_value="amd64"),
        patch("server.docker.platform.machine", return_value="x86_64"),
    ):
        # docker compose version → success; gpu support → fail; docker info → rootless
        mock_cmd.side_effect = [
            make_result(exit_code=0, stdout="Docker Compose version v2"),  # compose version
            make_result(exit_code=1),  # gpu check
            make_result(exit_code=0, stdout="rootless"),  # docker info
        ]

        svc = await create_docker_service(port_service, config)

    assert svc.docker_compose_cmd == "docker compose"
    assert svc.is_rootless is True
    assert svc.has_gpu_support is False


@pytest.mark.asyncio
async def test_create_docker_service_falls_back_to_docker_compose_binary(tmp_path: Path) -> None:
    config = MagicMock()
    config.get_storage_dir.return_value = tmp_path
    port_service = MagicMock()

    def which_side_effect(cmd: str) -> str | None:
        return "/usr/bin/docker-compose" if cmd == "docker-compose" else ("/usr/bin/docker" if cmd == "docker" else None)

    with (
        patch("server.docker.shutil.which", side_effect=which_side_effect),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_cmd,
        patch("server.docker.get_docker_auths", return_value={}),
        patch("server.docker.get_os", return_value="linux"),
        patch("server.docker.get_cpu_architecture", return_value="amd64"),
        patch("server.docker.platform.machine", return_value="x86_64"),
    ):
        mock_cmd.side_effect = [
            make_result(exit_code=1),  # docker compose plugin not available
            make_result(exit_code=1),  # gpu check
            make_result(exit_code=0, stdout=""),  # docker info (not rootless)
        ]

        svc = await create_docker_service(port_service, config)

    assert svc.docker_compose_cmd == "docker-compose"


def test_docker_path_add_combines_paths() -> None:
    dp = DockerPath(local_path=Path("/local/base"), docker_path=Path("/docker/base"))

    result = dp.add(Path("sub/dir"))
    assert result.local_path == Path("/local/base/sub/dir")
    assert result.docker_path == Path("/docker/base/sub/dir")


@pytest.mark.asyncio
async def test_get_image_platforms_empty_image_data_returns_empty(docker_service: DockerService) -> None:
    with patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = make_result2(stdout="[]")  # valid JSON but empty list

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert result == []


@pytest.mark.asyncio
async def test_get_existing_or_free_port_docker_exception_in_parse_gets_free_port(docker_service: DockerService, tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("{bad yaml [[[")
    docker_service.port_service.get_free_port.return_value = 77777  # pyright: ignore[reportAttributeAccessIssue]

    with patch("server.docker.yaml.safe_load", side_effect=Exception("parse error")):
        port = await docker_service.get_existing_or_free_port_docker(compose_file, _opts())

    assert port == 77777


@pytest.mark.asyncio
async def test_create_docker_service_raises_when_docker_not_installed(tmp_path: Path) -> None:
    config = MagicMock()
    port_service = MagicMock()

    with (
        patch("server.docker.shutil.which", return_value=None),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock),
        pytest.raises(DockerNotInstalledError),
    ):
        await create_docker_service(port_service, config)


def test_calculate_total_layer_size_skips_non_int_size(docker_service: DockerService) -> None:
    manifest = {"layers": [{"size": 100}, {"size": "not-an-int"}, {"size": 200}]}

    assert docker_service.calculate_total_layer_size(manifest) == 300


@pytest.mark.asyncio
async def test_get_image_platforms_manifest_entry_without_platform_key_skipped(docker_service: DockerService) -> None:
    manifest = {
        "manifests": [
            {"digest": "sha256:no-platform"},  # no "platform" key
            {"platform": {"os": "linux", "architecture": "amd64", "variant": ""}},
        ]
    }
    with (
        patch("server.docker.Utils.run_command_for_success", new_callable=AsyncMock) as mock_run,
        patch.object(docker_service, "get_docker_manifest", new_callable=AsyncMock, return_value=manifest),
    ):
        mock_run.side_effect = RuntimeError("not local")

        result = await docker_service.get_image_platforms("ubuntu:latest")

    assert "linux/amd64" in result
    assert len(result) == 1


def test_get_docker_compose_dir_existing_dir_skips_mkdir(docker_service: DockerService, tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()

    result = docker_service.get_docker_compose_dir()

    assert result == config_dir
    assert result.is_dir()


def test_get_docker_compose_file_path_with_prefix_existing_dir_skips_mkdir(docker_service: DockerService, tmp_path: Path) -> None:
    docker_service.config.compose_prefix = "pf-"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    existing_dir = config_dir / "pf-mymodel"
    existing_dir.mkdir()

    path = docker_service.get_docker_compose_file_path("mymodel")

    assert path.name == "compose.yaml"
    assert path.parent == existing_dir


@pytest.mark.asyncio
async def test_create_docker_service_raises_when_compose_not_available(tmp_path: Path) -> None:
    config = MagicMock()
    port_service = MagicMock()

    def which_side_effect(cmd: str) -> str | None:
        return "/usr/bin/docker" if cmd == "docker" else None

    with (
        patch("server.docker.shutil.which", side_effect=which_side_effect),
        patch("server.docker.Utils.run_command", new_callable=AsyncMock) as mock_cmd,
    ):
        mock_cmd.return_value = make_result(exit_code=1)  # docker compose version fails

        with pytest.raises(DockerNotInstalledError):
            await create_docker_service(port_service, config)


class _AsyncLineIterator:
    """Async iterator over a list of byte lines for mocking asyncio StreamReader."""

    def __init__(self, lines: list[bytes]) -> None:
        self._iter = iter(lines)

    def __aiter__(self) -> "_AsyncLineIterator":
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration from None


@pytest.mark.asyncio
async def test_build_image_calls_docker_build_with_correct_args(docker_service: DockerService, tmp_path: Path) -> None:
    """build_image shells out to 'docker build -t <tag> <dir>'."""
    mock_proc = MagicMock()
    mock_proc.stdout = _AsyncLineIterator([b"Step 1/3 : FROM node:lts-slim\n"])
    mock_proc.wait = AsyncMock()
    mock_proc.returncode = 0

    with patch("server.docker.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc) as mock_exec:
        stream = MagicMock()
        stream.emit = MagicMock()
        await docker_service.build_image(tmp_path, "my-tag:latest", stream)  # type: ignore[arg-type]

    mock_exec.assert_called_once_with(
        "docker",
        "build",
        "-t",
        "my-tag:latest",
        str(tmp_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )


@pytest.mark.asyncio
async def test_build_image_emits_log_lines_as_progress(docker_service: DockerService, tmp_path: Path) -> None:
    """build_image emits each build output line as a progress chunk."""
    mock_proc = MagicMock()
    mock_proc.stdout = _AsyncLineIterator([b"Step 1/2\n", b"Step 2/2\n"])
    mock_proc.wait = AsyncMock()
    mock_proc.returncode = 0

    with patch("server.docker.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc):
        stream = MagicMock()
        stream.emit = MagicMock()
        await docker_service.build_image(tmp_path, "tag:latest", stream)  # type: ignore[arg-type]

    assert stream.emit.call_count == 2
    first_call_arg = stream.emit.call_args_list[0][0][0]
    assert first_call_arg["type"] == "progress"
    assert first_call_arg["stage"] == "install"
    assert "log" in first_call_arg["data"]


@pytest.mark.asyncio
async def test_build_image_raises_on_nonzero_exit(docker_service: DockerService, tmp_path: Path) -> None:
    """build_image raises RuntimeError when docker build exits non-zero."""
    mock_proc = MagicMock()
    mock_proc.stdout = _AsyncLineIterator([b"error: build failed\n"])
    mock_proc.wait = AsyncMock()
    mock_proc.returncode = 1

    with patch("server.docker.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc):
        stream = MagicMock()
        stream.emit = MagicMock()
        with pytest.raises(RuntimeError, match="docker build failed"):
            await docker_service.build_image(tmp_path, "tag:latest", stream)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_build_image_timeout_raises_runtime_error(docker_service: DockerService, tmp_path: Path) -> None:
    """build_image kills the process and raises RuntimeError when docker build times out."""
    mock_proc = MagicMock()
    mock_proc.stdout = _AsyncLineIterator([])
    mock_proc.wait = AsyncMock(side_effect=[TimeoutError, None])
    mock_proc.kill = MagicMock()

    with patch("server.docker.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc):
        stream = MagicMock()
        stream.emit = MagicMock()
        with pytest.raises(RuntimeError, match="timed out"):
            await docker_service.build_image(tmp_path, "tag:latest", stream)  # type: ignore[arg-type]

    mock_proc.kill.assert_called_once()


@pytest.mark.asyncio
async def test_build_image_raises_runtime_error_when_stdout_is_none(docker_service: DockerService, tmp_path: Path) -> None:
    """build_image raises RuntimeError immediately when the subprocess has no stdout pipe."""
    mock_proc = MagicMock()
    mock_proc.stdout = None

    with patch("server.docker.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc):
        stream = MagicMock()
        with pytest.raises(RuntimeError, match="no stdout"):
            await docker_service.build_image(tmp_path, "tag:latest", stream)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_build_image_kills_process_when_stdout_iteration_raises(docker_service: DockerService, tmp_path: Path) -> None:
    """build_image kills the process and re-raises when an error occurs while reading stdout."""

    async def _broken_stream():
        raise RuntimeError("broken pipe")
        yield  # makes it an async generator

    mock_proc = MagicMock()
    mock_proc.stdout = _broken_stream()
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock()

    with patch("server.docker.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc):
        stream = MagicMock()
        with pytest.raises(RuntimeError, match="broken pipe"):
            await docker_service.build_image(tmp_path, "tag:latest", stream)  # type: ignore[arg-type]

    mock_proc.kill.assert_called_once()
    mock_proc.wait.assert_called_once()


@pytest.mark.asyncio
async def test_get_local_docker_image_size_returns_size(docker_service: DockerService) -> None:
    mock_result = MagicMock()
    mock_result.stdout = "123456789\n"

    with patch("server.docker.Utils.run_command_for_success", new=AsyncMock(return_value=mock_result)):
        result = await docker_service.get_local_docker_image_size("ubuntu:latest")

    assert result == 123456789


@pytest.mark.asyncio
async def test_get_local_docker_image_size_returns_none_on_exception(docker_service: DockerService) -> None:
    with patch("server.docker.Utils.run_command_for_success", new=AsyncMock(side_effect=RuntimeError("not found"))):
        result = await docker_service.get_local_docker_image_size("nonexistent:image")

    assert result is None


@pytest.mark.asyncio
async def test_generate_docker_compose_content_without_internet_uses_isolated_network(docker_service: DockerService) -> None:
    options = _opts(subnet="my-net", internet_access=False)

    result = await docker_service.generate_docker_compose_content(options, None)

    assert result["services"]["mymodel"]["networks"] == ["my-net-isolated"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert result["networks"] == {"my-net-isolated": {"external": True}}  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_with_internet_is_unchanged(docker_service: DockerService) -> None:
    """The default keeps the pre-existing compose file byte for byte, so installed containers are not recreated."""
    explicit = await docker_service.generate_docker_compose_content(_opts(subnet="my-net", internet_access=True), None)
    default = await docker_service.generate_docker_compose_content(_opts(subnet="my-net"), None)

    assert explicit == default
    assert default["networks"] == {"my-net": {"external": True}}  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.asyncio
async def test_generate_docker_compose_content_without_internet_and_subnet_keeps_published_port(docker_service: DockerService) -> None:
    result = await docker_service.generate_docker_compose_content(_opts(internet_access=False), 12345)

    service = result["services"]["mymodel"]
    assert service["ports"] == ["127.0.0.1:12345:8080"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert "networks" not in service


def test_get_isolated_network_name_ignores_container_name_suffix(docker_service: DockerService) -> None:
    docker_service.config.container_name_suffix = "_b"

    assert docker_service.get_isolated_network_name("my-net") == "my-net-isolated"


def _isolated_network_docker(existing: MagicMock | None) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Return (docker_cm, networks, network): *existing* is what networks.get returns, None means a 404."""
    networks = MagicMock()
    created = MagicMock()
    created.connect = AsyncMock()
    networks.create = AsyncMock(return_value=created)
    networks.get = AsyncMock(return_value=existing) if existing is not None else AsyncMock(side_effect=DockerError(404, "no such network"))
    cm, instance = _make_docker_mock()
    instance.networks = networks
    instance.containers.container.return_value.show = AsyncMock(return_value={"NetworkSettings": {"Networks": {}}})
    return cm, networks, existing if existing is not None else created


def _existing_network(*, internal: bool) -> MagicMock:
    network = MagicMock()
    network.show = AsyncMock(return_value={"Internal": internal})
    network.connect = AsyncMock()
    return network


_IPV6_GATEWAY_MODE_REJECTION = "failed to parse com.docker.network.bridge.gateway_mode_ipv6 value: isolated (unknown gateway mode isolated)"
_ADDRESS_POOLS_EXHAUSTED = "all predefined address pools have been fully subnetted"


@pytest.mark.asyncio
async def test_ensure_isolated_network_creates_internal_network_and_attaches_infra(docker_service: DockerService) -> None:
    cm, networks, network = _isolated_network_docker(None)

    with patch("server.docker.Docker", return_value=cm), patch("server.docker.socket.gethostname", return_value="infra-1"):
        name = await docker_service.ensure_isolated_network("my-net")

    assert name == "my-net-isolated"
    assert networks.create.await_args.args[0]["Internal"] is True
    assert networks.create.await_args.args[0]["Name"] == "my-net-isolated"
    network.connect.assert_awaited_once_with({"Container": "infra-1"})


@pytest.mark.asyncio
async def test_ensure_isolated_network_hides_the_host_gateway_on_docker_28(docker_service: DockerService) -> None:
    cm, networks, _ = _isolated_network_docker(None)

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(28, 0, 1))),
    ):
        await docker_service.ensure_isolated_network("my-net")

    options = networks.create.await_args.args[0]["Options"]
    assert options["com.docker.network.bridge.gateway_mode_ipv4"] == "isolated"
    assert options["com.docker.network.bridge.gateway_mode_ipv6"] == "isolated"


@pytest.mark.asyncio
async def test_ensure_isolated_network_retries_with_ipv4_isolation_only_when_the_daemon_rejects_ipv6(docker_service: DockerService) -> None:
    cm, networks, network = _isolated_network_docker(None)
    sent: list[dict[str, object]] = []

    async def create(config: dict[str, object]) -> MagicMock:
        sent.append(dict(config))
        if "com.docker.network.bridge.gateway_mode_ipv6" in config["Options"]:  # type: ignore[operator]
            raise DockerError(status=400, message=_IPV6_GATEWAY_MODE_REJECTION)
        return network

    networks.create = AsyncMock(side_effect=create)

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(28, 0, 0))),
    ):
        name = await docker_service.ensure_isolated_network("my-net")

    assert name == "my-net-isolated"
    assert sent[-1]["Options"] == {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"}
    network.connect.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [_IPV6_GATEWAY_MODE_REJECTION, "gateway mode 'isolated' can only be used for an internal network"])
async def test_ensure_isolated_network_fails_instead_of_creating_it_without_gateway_isolation(
    docker_service: DockerService, message: str
) -> None:
    cm, networks, network = _isolated_network_docker(None)
    networks.create = AsyncMock(side_effect=DockerError(status=400, message=message))

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(28, 0, 0))),
        pytest.raises(AppError, match="rejected the gateway isolation") as exc,
    ):
        await docker_service.ensure_isolated_network("my-net")

    assert message in str(exc.value)
    assert networks.create.await_count == 2
    assert all("Options" in call.args[0] for call in networks.create.call_args_list)
    network.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_isolated_network_fails_with_dockers_message_when_it_is_not_about_the_gateway_mode(
    docker_service: DockerService,
) -> None:
    cm, networks, network = _isolated_network_docker(None)
    networks.create = AsyncMock(side_effect=DockerError(status=400, message=_ADDRESS_POOLS_EXHAUSTED))

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(28, 0, 0))),
        pytest.raises(AppError, match=_ADDRESS_POOLS_EXHAUSTED) as exc,
    ):
        await docker_service.ensure_isolated_network("my-net")

    assert "gateway isolation" not in str(exc.value)
    assert "Upgrade Docker" not in str(exc.value)
    networks.create.assert_awaited_once()
    network.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_isolated_network_fails_with_dockers_message_when_the_ipv4_only_retry_fails_for_another_reason(
    docker_service: DockerService,
) -> None:
    cm, networks, network = _isolated_network_docker(None)
    networks.create = AsyncMock(
        side_effect=[
            DockerError(status=400, message=_IPV6_GATEWAY_MODE_REJECTION),
            DockerError(status=400, message=_ADDRESS_POOLS_EXHAUSTED),
        ]
    )

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(28, 0, 0))),
        pytest.raises(AppError, match=_ADDRESS_POOLS_EXHAUSTED) as exc,
    ):
        await docker_service.ensure_isolated_network("my-net")

    assert "gateway isolation" not in str(exc.value)
    assert networks.create.await_count == 2
    network.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_isolated_network_does_not_downgrade_on_a_transient_daemon_error(docker_service: DockerService) -> None:
    cm, networks, _ = _isolated_network_docker(None)
    networks.create = AsyncMock(side_effect=DockerError(status=500, message="try again"))

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(28, 0, 0))),
        pytest.raises(DockerError),
    ):
        await docker_service.ensure_isolated_network("my-net")

    networks.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_isolated_network_omits_gateway_mode_on_older_docker(docker_service: DockerService) -> None:
    cm, networks, _ = _isolated_network_docker(None)

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(27, 5, 1))),
    ):
        await docker_service.ensure_isolated_network("my-net")

    assert "Options" not in networks.create.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(("version", "warns"), [((28, 0, 0), False), ((29, 9, 2), False), ((27, 5, 1), True), (None, True)])
async def test_get_isolation_warnings_depends_on_docker_version(
    docker_service: DockerService, version: tuple[int, ...] | None, warns: bool
) -> None:
    with patch.object(docker_service, "get_server_version", AsyncMock(return_value=version)):
        warnings = await docker_service.get_isolation_warnings()

    assert bool(warnings) is warns


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "cve"),
    [
        ((27, 5, 1), False),
        ((26, 0, 0), False),
        ((25, 0, 5), False),
        ((25, 0, 4), True),
        ((24, 0, 9), True),
        ((23, 0, 11), False),
        ((23, 0, 10), True),
        ((20, 10, 0), True),
    ],
)
async def test_get_isolation_warnings_mentions_the_internal_dns_leak_on_unpatched_docker(
    docker_service: DockerService, version: tuple[int, ...], cve: bool
) -> None:
    with patch.object(docker_service, "get_server_version", AsyncMock(return_value=version)):
        warnings = await docker_service.get_isolation_warnings()

    assert any("CVE-2024-29018" in w for w in warnings) is cve


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "warns"), [("isolated", False), (None, True), ("nat", True)])
async def test_get_isolation_warnings_judges_an_existing_network_by_its_gateway_mode(
    docker_service: DockerService, mode: str | None, warns: bool
) -> None:
    """A network created on an old daemon stays reachable from the host after a docker upgrade, so the daemon version can't decide."""
    options = {} if mode is None else {"com.docker.network.bridge.gateway_mode_ipv4": mode}
    network = _existing_network(internal=True)
    network.show = AsyncMock(return_value={"Name": "my-net-isolated", "Internal": True, "Options": options})
    cm, _, _ = _isolated_network_docker(network)

    with (
        patch("server.docker.Docker", return_value=cm),
        patch.object(docker_service, "get_docker_subnet", return_value="my-net"),
        patch.object(docker_service, "get_server_version", AsyncMock(return_value=(29, 0, 0))),
    ):
        warnings = await docker_service.get_isolation_warnings()

    assert bool(warnings) is warns


@pytest.mark.asyncio
@pytest.mark.parametrize(("raw", "expected"), [("29.9.2", (29, 9, 2)), ("28.0", (28, 0, 0)), ("27.3.1-ce", (27, 3, 1)), ("", None)])
async def test_get_server_version_parses_daemon_version(docker_service: DockerService, raw: str, expected: tuple[int, ...] | None) -> None:
    cm, _, _ = _isolated_network_docker(None)
    cm.__aenter__.return_value.version = AsyncMock(return_value={"Version": raw})

    with patch("server.docker.Docker", return_value=cm):
        assert await docker_service.get_server_version() == expected


@pytest.mark.asyncio
async def test_ensure_isolated_network_gives_infra_its_aliases_from_the_subnet(docker_service: DockerService) -> None:
    cm, _, network = _isolated_network_docker(None)
    show = {"NetworkSettings": {"Networks": {"my-net": {"Aliases": ["infra", "abc123def456"]}}}}
    cm.__aenter__.return_value.containers.container.return_value.show = AsyncMock(return_value=show)

    with patch("server.docker.Docker", return_value=cm), patch("server.docker.socket.gethostname", return_value="abc123def456"):
        await docker_service.ensure_isolated_network("my-net")

    network.connect.assert_awaited_once_with({"Container": "abc123def456", "EndpointConfig": {"Aliases": ["infra"]}})


@pytest.mark.asyncio
async def test_ensure_isolated_network_attaches_infra_without_aliases_when_it_cannot_be_inspected(docker_service: DockerService) -> None:
    cm, _, network = _isolated_network_docker(None)
    cm.__aenter__.return_value.containers.container.return_value.show = AsyncMock(side_effect=DockerError(404, "no such container"))

    with patch("server.docker.Docker", return_value=cm), patch("server.docker.socket.gethostname", return_value="infra-1"):
        await docker_service.ensure_isolated_network("my-net")

    network.connect.assert_awaited_once_with({"Container": "infra-1"})


@pytest.mark.asyncio
async def test_ensure_isolated_network_reuses_existing_network(docker_service: DockerService) -> None:
    existing = _existing_network(internal=True)
    cm, networks, _ = _isolated_network_docker(existing)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service.ensure_isolated_network("my-net")

    networks.create.assert_not_awaited()
    existing.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_isolated_network_rejects_non_internal_network_of_same_name(docker_service: DockerService) -> None:
    cm, _, _ = _isolated_network_docker(_existing_network(internal=False))

    with patch("server.docker.Docker", return_value=cm), pytest.raises(AppError, match="not internal"):
        await docker_service.ensure_isolated_network("my-net")


@pytest.mark.asyncio
async def test_ensure_isolated_network_is_idempotent_when_infra_is_already_attached(docker_service: DockerService) -> None:
    existing = _existing_network(internal=True)
    existing.connect = AsyncMock(side_effect=DockerError(403, "endpoint with name infra already exists in network my-net-isolated"))
    cm, _, _ = _isolated_network_docker(existing)

    with patch("server.docker.Docker", return_value=cm):
        assert await docker_service.ensure_isolated_network("my-net") == "my-net-isolated"


@pytest.mark.asyncio
async def test_ensure_isolated_network_uses_the_network_created_concurrently_on_conflict(docker_service: DockerService) -> None:
    created_elsewhere = _existing_network(internal=True)
    cm, networks, _ = _isolated_network_docker(None)
    networks.get = AsyncMock(side_effect=[DockerError(404, "no such network"), created_elsewhere])
    networks.create = AsyncMock(side_effect=DockerError(409, "network with name my-net-isolated already exists"))

    with patch("server.docker.Docker", return_value=cm):
        assert await docker_service.ensure_isolated_network("my-net") == "my-net-isolated"

    created_elsewhere.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_isolated_network_reraises_conflict_when_network_still_missing(docker_service: DockerService) -> None:
    cm, networks, _ = _isolated_network_docker(None)
    networks.get = AsyncMock(side_effect=DockerError(404, "no such network"))
    networks.create = AsyncMock(side_effect=DockerError(409, "network with name my-net-isolated already exists"))

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError) as exc:
        await docker_service.ensure_isolated_network("my-net")

    assert exc.value.status == 409


@pytest.mark.asyncio
async def test_ensure_isolated_network_reraises_other_create_errors(docker_service: DockerService) -> None:
    cm, networks, _ = _isolated_network_docker(None)
    networks.get = AsyncMock(side_effect=DockerError(404, "no such network"))
    networks.create = AsyncMock(side_effect=DockerError(500, "boom"))

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError) as exc:
        await docker_service.ensure_isolated_network("my-net")

    assert exc.value.status == 500


@pytest.mark.asyncio
async def test_ensure_isolated_network_explains_unknown_infra_container(docker_service: DockerService) -> None:
    existing = _existing_network(internal=True)
    existing.connect = AsyncMock(side_effect=DockerError(404, "No such container: custom-host"))
    cm, _, _ = _isolated_network_docker(existing)

    with (
        patch("server.docker.Docker", return_value=cm),
        patch("server.docker.socket.gethostname", return_value="custom-host"),
        pytest.raises(AppError, match="default hostname"),
    ):
        await docker_service.ensure_isolated_network("my-net")


@pytest.mark.asyncio
async def test_ensure_isolated_network_propagates_other_connect_errors(docker_service: DockerService) -> None:
    existing = _existing_network(internal=True)
    existing.connect = AsyncMock(side_effect=DockerError(500, "boom"))
    cm, _, _ = _isolated_network_docker(existing)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service.ensure_isolated_network("my-net")


@pytest.mark.asyncio
async def test_reconnect_to_isolated_network_reattaches_infra(docker_service: DockerService) -> None:
    docker_service.config.docker_subnet = "my-net"
    existing = _existing_network(internal=True)
    cm, _, _ = _isolated_network_docker(existing)

    with patch("server.docker.Docker", return_value=cm), patch("server.docker.socket.gethostname", return_value="infra-2"):
        await docker_service.reconnect_to_isolated_network()

    existing.connect.assert_awaited_once_with({"Container": "infra-2"})


@pytest.mark.asyncio
async def test_reconnect_to_isolated_network_refuses_a_network_that_is_not_internal(docker_service: DockerService) -> None:
    docker_service.config.docker_subnet = "my-net"
    existing = _existing_network(internal=False)
    cm, _, _ = _isolated_network_docker(existing)

    with patch("server.docker.Docker", return_value=cm), pytest.raises(AppError, match="not internal"):
        await docker_service.reconnect_to_isolated_network()

    existing.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconnect_to_isolated_network_does_nothing_without_the_network(docker_service: DockerService) -> None:
    docker_service.config.docker_subnet = "my-net"
    cm, networks, _ = _isolated_network_docker(None)

    with patch("server.docker.Docker", return_value=cm):
        await docker_service.reconnect_to_isolated_network()

    networks.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconnect_to_isolated_network_does_nothing_without_subnet(docker_service: DockerService) -> None:
    with patch("server.docker.Docker") as docker_cls:
        await docker_service.reconnect_to_isolated_network()

    docker_cls.assert_not_called()


@pytest.mark.asyncio
async def test_install_and_run_docker_prepares_isolated_network_before_start(docker_service: DockerService, tmp_path: Path) -> None:
    options = _opts(subnet="my-net", internet_access=False)

    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=tmp_path / "compose.yaml"),
        patch.object(docker_service, "ensure_isolated_network", new_callable=AsyncMock) as ensure,
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=True),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, None)),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        await docker_service.install_and_run_docker(options)

    ensure.assert_awaited_once_with("my-net")


@pytest.mark.asyncio
async def test_install_and_run_docker_with_internet_does_not_touch_isolated_network(docker_service: DockerService, tmp_path: Path) -> None:
    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=tmp_path / "compose.yaml"),
        patch.object(docker_service, "ensure_isolated_network", new_callable=AsyncMock) as ensure,
        patch.object(docker_service, "is_docker_compose_running", new_callable=AsyncMock, return_value=True),
        patch.object(docker_service, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(False, None)),
        patch.object(docker_service, "is_docker_compose_healthy", new_callable=AsyncMock, return_value=True),
    ):
        await docker_service.install_and_run_docker(_opts(subnet="my-net"))

    ensure.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_and_run_docker_without_internet_and_subnet_raises(docker_service: DockerService, tmp_path: Path) -> None:
    with (
        patch.object(docker_service, "get_docker_compose_file_path", return_value=tmp_path / "compose.yaml"),
        patch.object(docker_service, "ensure_isolated_network", new_callable=AsyncMock) as ensure,
        pytest.raises(AppError, match="DF_DOCKER_SUBNET"),
    ):
        await docker_service.install_and_run_docker(_opts(internet_access=False))

    ensure.assert_not_awaited()


def test_matches_for_adoption_requires_attachment_to_the_given_network() -> None:
    options = _opts(subnet="my-net", internet_access=False)
    inspect_data = {
        "Image": "sha256:abc",
        "State": {"Status": "running"},
        "Config": {"Env": []},
        "HostConfig": {},
        "NetworkSettings": {"Networks": {"my-net": {}}},
    }

    assert docker_mod._matches_for_adoption(inspect_data, options, "sha256:abc", "my-net-isolated") is None  # pyright: ignore[reportPrivateUsage]
    inspect_data["NetworkSettings"] = {"Networks": {"my-net-isolated": {}}}
    assert docker_mod._matches_for_adoption(inspect_data, options, "sha256:abc", "my-net-isolated") == -1  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_ensure_isolated_network_propagates_lookup_errors_other_than_not_found(docker_service: DockerService) -> None:
    cm, instance = _make_docker_mock()
    instance.networks.get = AsyncMock(side_effect=DockerError(500, "daemon error"))

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service.ensure_isolated_network("my-net")

    instance.networks.create.assert_not_called()


@pytest.mark.asyncio
async def test_reconnect_to_isolated_network_propagates_lookup_errors_other_than_not_found(docker_service: DockerService) -> None:
    docker_service.config.docker_subnet = "my-net"
    cm, instance = _make_docker_mock()
    instance.networks.get = AsyncMock(side_effect=DockerError(500, "daemon error"))

    with patch("server.docker.Docker", return_value=cm), pytest.raises(DockerError):
        await docker_service.reconnect_to_isolated_network()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [DockerError(500, "daemon error"), RuntimeError("boom")])
async def test_get_existing_isolated_network_details_returns_none_when_inspect_fails(
    docker_service: DockerService, error: Exception
) -> None:
    docker_service.config.docker_subnet = "my-net"
    cm, instance = _make_docker_mock()
    instance.networks.get = AsyncMock(side_effect=error)

    with patch("server.docker.Docker", return_value=cm):
        assert await docker_service._get_existing_isolated_network_details() is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_get_existing_isolated_network_details_returns_none_without_warning_when_not_found(
    docker_service: DockerService,
) -> None:
    docker_service.config.docker_subnet = "my-net"
    cm, instance = _make_docker_mock()
    instance.networks.get = AsyncMock(side_effect=DockerError(status=404, message="network not found"))

    with patch("server.docker.Docker", return_value=cm), patch("server.docker.logger") as mock_logger:
        assert await docker_service._get_existing_isolated_network_details() is None  # pyright: ignore[reportPrivateUsage]

    mock_logger.warning.assert_not_called()
