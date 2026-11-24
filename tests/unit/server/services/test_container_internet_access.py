# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The `container_internet_access` install option that every local service offers."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from server.docker import DockerOptions
from server.models.models import InstallModelIn
from server.models.services import InstallServiceIn
from server.services.base2_service import (
    Base2Service,
    apply_container_internet_access,
    container_internet_access_field,
    container_internet_access_model_field,
    parse_container_internet_access,
)
from server.services.finetune_service import FinetuneOptions, FinetuneService
from server.services.llamacpp_service import LLamacppOptions, LLamacppService
from server.services.ollama_service import OllamaOptions, OllamaService
from server.services.rerank_service import RerankOptions, RerankService
from server.services.sglang_service import SglangOptions, SglangService
from server.services.speaches_ai_service import SpeachesAIOptions, SpeachesAIService
from server.services.stable_diffusion_service import SDOptions, StableDiffusionService
from server.services.vllm_service import VllmOptions, VllmService

# (options model, service, default of a fresh install)
_SERVICES: list[tuple[type[BaseModel], type[Base2Service[Any, Any]], bool]] = [
    (OllamaOptions, OllamaService, False),
    (LLamacppOptions, LLamacppService, False),
    (VllmOptions, VllmService, False),
    (SglangOptions, SglangService, False),
    (SpeachesAIOptions, SpeachesAIService, False),
    (SDOptions, StableDiffusionService, True),
    (RerankOptions, RerankService, False),
    (FinetuneOptions, FinetuneService, False),
]


@pytest.mark.parametrize(("value", "expected"), [(None, True), ("", True), ("true", True), (True, True), ("false", False), (False, False)])
def test_parse_container_internet_access(value: object, expected: bool) -> None:
    assert parse_container_internet_access({"container_internet_access": value}) is expected


def test_parse_container_internet_access_without_the_key_keeps_internet() -> None:
    """A spec saved before the option existed describes a container that has internet access."""
    assert parse_container_internet_access({}) is True
    assert parse_container_internet_access(None) is True


@pytest.mark.parametrize("default", [True, False])
def test_field_preset_follows_default(default: bool) -> None:
    field = container_internet_access_field(default=default)

    assert (field.type, field.name, field.default) == ("bool", "container_internet_access", "true" if default else "false")


@pytest.mark.parametrize(("options", "service", "default"), _SERVICES, ids=lambda x: getattr(x, "__name__", str(x)))
def test_service_offers_the_option_with_its_default(options: type[BaseModel], service: type[Base2Service[Any, Any]], default: bool) -> None:
    assert service._container_internet_access_default is default  # pyright: ignore[reportPrivateUsage]
    instance = object.__new__(service)
    instance.hardware = MagicMock(gpus=[])
    instance.docker_service = MagicMock()
    spec = instance.get_spec()
    field = next(f for f in spec.fields if f.name == "container_internet_access")
    assert field.default == ("true" if default else "false")
    assert options.model_fields["container_internet_access"].default is True


@pytest.mark.parametrize(("options", "service", "default"), _SERVICES, ids=lambda x: getattr(x, "__name__", str(x)))
def test_options_without_the_choice_keep_internet(options: type[BaseModel], service: type[Base2Service[Any, Any]], default: bool) -> None:
    assert options.model_validate({}).container_internet_access is True  # pyright: ignore[reportAttributeAccessIssue]
    assert options.model_validate({"container_internet_access": "false"}).container_internet_access is False  # pyright: ignore[reportAttributeAccessIssue]


def _docker_options(**kwargs: Any) -> DockerOptions:
    return DockerOptions(name="m", container_name=None, image="img:1", image_port=80, **kwargs)


@pytest.mark.parametrize(("spec", "expected"), [(None, True), ({}, True), ({"container_internet_access": "false"}, False)])
def test_apply_container_internet_access_sets_the_chosen_value(spec: dict[str, Any] | None, expected: bool) -> None:
    assert apply_container_internet_access(_docker_options(), spec).internet_access is expected


def test_apply_container_internet_access_does_not_mutate_the_shared_options() -> None:
    shared = _docker_options()

    result = apply_container_internet_access(shared, {"container_internet_access": "false"})

    assert result is not shared
    assert shared.internet_access is True


def test_apply_container_internet_access_returns_same_object_when_nothing_changes() -> None:
    shared = _docker_options()

    assert apply_container_internet_access(shared, {}) is shared


def test_model_field_follows_default() -> None:
    assert container_internet_access_model_field(default=True).default == "true"
    assert container_internet_access_model_field(default=False).default == "false"


@pytest.mark.parametrize("value", ["disabled", "none", "f"])
def test_parse_container_internet_access_rejects_unrecognised_values(value: str) -> None:
    """A typo in a security toggle must not silently grant internet access."""
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_container_internet_access({"container_internet_access": value})


@pytest.mark.parametrize(("options", "service", "default"), _SERVICES, ids=lambda x: getattr(x, "__name__", str(x)))
def test_form_default_keeps_internet_without_docker_subnet(
    options: type[BaseModel], service: type[Base2Service[Any, Any]], default: bool
) -> None:
    """Isolation needs DF_DOCKER_SUBNET, so without one the preset must be on or a default install would be rejected."""
    instance = object.__new__(service)
    instance.hardware = MagicMock(gpus=[])
    instance.docker_service = MagicMock()
    instance.docker_service.get_docker_subnet.return_value = None

    field = next(f for f in instance.get_spec().fields if f.name == "container_internet_access")

    assert field.default == "true"


def test_with_previous_internet_access_keeps_choice_of_an_edited_model() -> None:
    """An API edit that leaves the option out must not turn the internet back on."""
    service = MagicMock()
    old = InstallModelIn(spec={"container_internet_access": False})
    new = InstallModelIn(spec={"prefix": "x"})

    assert Base2Service._with_previous_internet_access(service, new, old).spec == {"prefix": "x", "container_internet_access": False}  # pyright: ignore[reportPrivateUsage,reportUnknownMemberType]
    explicit = InstallModelIn(spec={"container_internet_access": True})
    assert Base2Service._with_previous_internet_access(service, explicit, old) is explicit  # pyright: ignore[reportPrivateUsage,reportUnknownMemberType]


def _legacy_service(subnet: str | None, spec: dict[str, Any], *, restored: bool) -> dict[str, Any]:
    instance = object.__new__(OllamaService)
    instance.docker_service = MagicMock()
    instance.docker_service.get_docker_subnet.return_value = subnet
    options = InstallServiceIn(spec=spec)
    return instance._with_internet_access_default(options, restored=restored).spec  # pyright: ignore[reportPrivateUsage]


def test_restored_ollama_offline_mode_stays_isolated_after_upgrade() -> None:
    """`mode: offline` was the only isolation request before the option existed; an upgrade must not give internet back."""
    spec = _legacy_service("my-net", {"mode": "offline"}, restored=True)

    assert spec["container_internet_access"] is False


@pytest.mark.parametrize("spec", [{}, {"mode": "online"}])
def test_restored_ollama_without_offline_mode_keeps_internet(spec: dict[str, Any]) -> None:
    assert _legacy_service("my-net", spec, restored=True)["container_internet_access"] is True


def test_restored_ollama_offline_mode_without_docker_subnet_keeps_internet() -> None:
    """Without DF_DOCKER_SUBNET isolation is impossible, and rejecting a saved config would block startup."""
    assert _legacy_service(None, {"mode": "offline"}, restored=True)["container_internet_access"] is True


def test_fresh_ollama_install_maps_the_removed_mode() -> None:
    assert _legacy_service("my-net", {"mode": "offline"}, restored=False)["container_internet_access"] is False
    assert _legacy_service("my-net", {"mode": "online"}, restored=False)["container_internet_access"] is True


def test_restored_ollama_offline_mode_without_docker_subnet_keeps_infra_downloading() -> None:
    spec = _legacy_service(None, {"mode": "offline"}, restored=True)

    assert OllamaOptions.model_validate(spec).offline is True
    assert OllamaOptions.model_validate({"container_internet_access": True}).offline is False


def test_restored_service_without_legacy_isolation_keeps_internet() -> None:
    """A service whose old spec never asked for isolation (no override) keeps internet after an upgrade."""
    instance = object.__new__(VllmService)
    instance.docker_service = MagicMock()
    instance.docker_service.get_docker_subnet.return_value = "my-net"

    assert instance._legacy_container_internet_access({"mode": "offline"}) is None  # pyright: ignore[reportPrivateUsage]
    assert instance._with_internet_access_default(InstallServiceIn(spec={}), restored=True).spec["container_internet_access"] is True  # pyright: ignore[reportPrivateUsage]


def test_ollama_offline_mode_is_dropped_once_a_docker_subnet_makes_the_option_usable() -> None:
    """A leftover `mode: offline` must not outlive an explicit `container_internet_access: true`."""
    spec = _legacy_service("my-net", {"mode": "offline", "container_internet_access": True}, restored=False)

    assert "mode" not in spec
    assert OllamaOptions.model_validate(spec).offline is False


def test_restored_ollama_offline_mode_is_dropped_when_a_docker_subnet_exists() -> None:
    spec = _legacy_service("my-net", {"mode": "offline"}, restored=True)

    assert spec["container_internet_access"] is False
    assert "mode" not in spec


def test_restored_ollama_offline_mode_is_kept_without_a_docker_subnet() -> None:
    assert _legacy_service(None, {"mode": "offline"}, restored=True)["mode"] == "offline"


def test_ollama_update_drops_a_leftover_offline_mode_when_internet_is_turned_on() -> None:
    instance = object.__new__(OllamaService)
    instance.docker_service = MagicMock()
    instance.docker_service.get_docker_subnet.return_value = "my-net"
    options = InstallServiceIn(spec={"mode": "offline", "container_internet_access": True})

    spec = instance._without_stale_legacy_internet_field(options).spec  # pyright: ignore[reportPrivateUsage]

    assert OllamaOptions.model_validate(spec).offline is False
